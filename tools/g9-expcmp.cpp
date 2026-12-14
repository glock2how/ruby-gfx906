// g9-expcmp: numerical comparison of same-name tensors between two GGUF files (original vs requanted).
// Dequantizes both sides with ggml reference traits in chunks, accumulates corr/rmse/std-ratio/maxdiff.
// usage: g9-expcmp ORIG.gguf PROMO.gguf [--all | substring-filter]
// Offsets in both files are treated as data-relative (data base = align(hdr_end+desc_size, 32)).
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>
#include <omp.h>

static void rd(std::FILE * f, void * p, size_t n) { if (n && std::fread(p, 1, n, f) != n) { fprintf(stderr, "short read\n"); exit(1); } }
static std::string rstr(std::FILE * f) { uint64_t n; rd(f, &n, 8); std::string s(n, '\0'); rd(f, &s[0], n); return s; }
static void skip_val(std::FILE * f, uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: { uint8_t b; rd(f, &b, 1); break; }
        case 2: case 3: { uint16_t b; rd(f, &b, 2); break; }
        case 4: case 5: case 6: { uint32_t b; rd(f, &b, 4); break; }
        case 8: { rstr(f); break; }
        case 9: { uint32_t et; rd(f, &et, 4); uint64_t n; rd(f, &n, 8); for (uint64_t i = 0; i < n; ++i) skip_val(f, et); break; }
        case 10: case 11: case 12: { uint64_t b; rd(f, &b, 8); break; }
        default: exit(1);
    }
}
struct Tensor { std::string name; std::vector<uint64_t> dims; uint32_t type; uint64_t offset; };
struct Parsed { std::vector<Tensor> ts; uint64_t data_off; };

static Parsed parse(const char * path) {
    std::FILE * f = std::fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    char magic[4]; rd(f, magic, 4);
    if (std::memcmp(magic, "GGUF", 4)) { fprintf(stderr, "not GGUF: %s\n", path); exit(1); }
    uint32_t ver; rd(f, &ver, 4);
    uint64_t ntch, nkv; rd(f, &ntch, 8); rd(f, &nkv, 8);
    long meta_start = std::ftell(f);
    for (uint64_t i = 0; i < nkv; ++i) { rstr(f); uint32_t t; rd(f, &t, 4); skip_val(f, t); }
    long meta_end = std::ftell(f);
    std::vector<Tensor> ts(ntch);
    for (auto & t : ts) {
        t.name = rstr(f);
        uint32_t nd; rd(f, &nd, 4);
        t.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) rd(f, &t.dims[d], 8);
        rd(f, &t.type, 4); rd(f, &t.offset, 8);
    }
    long hdr_end = std::ftell(f);
    std::fclose(f);
    // desc_size recompute
    uint64_t desc = 0;
    for (auto & t : ts) desc += 8 + t.name.size() + 4 + 8 * t.dims.size() + 4 + 8;
    Parsed p; p.ts = std::move(ts);
    p.data_off = ((uint64_t) hdr_end + 31) / 32 * 32;   // hdr_end already includes descriptor bytes
    (void) meta_start; (void) meta_end;
    return p;
}

static uint64_t params(const Tensor & t) { uint64_t n = 1; for (auto d : t.dims) n *= d; return n; }

struct Acc { double n = 0, sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0, sdd = 0, mx = 0; int bad = 0; };

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, NULL);
    if (argc < 3) { fprintf(stderr, "usage: %s ORIG GGUF PROMO.gguf [--all|substr]\n", argv[0]); return 1; }
    bool all = false; std::string filt;
    for (int i = 3; i < argc; ++i) { if (!std::strcmp(argv[i], "--all")) all = true; else filt = argv[i]; }
    Parsed A = parse(argv[1]), B = parse(argv[2]);
    std::vector<size_t> ia, ib;
    for (size_t i = 0; i < A.ts.size(); ++i) {
        const Tensor & t = A.ts[i];
        bool is_exp = t.name.find("_exps.weight") != std::string::npos && t.name.find("shexp") == std::string::npos;
        if (!all && !is_exp) continue;
        if (!filt.empty() && t.name.find(filt) == std::string::npos) continue;
        for (size_t j = 0; j < B.ts.size(); ++j) if (B.ts[j].name == t.name) { ia.push_back(i); ib.push_back(j); break; }
    }
    if (ia.empty()) { fprintf(stderr, "no matching tensors\n"); return 1; }
    std::vector<Acc> accs(ia.size());
    #pragma omp parallel for schedule(dynamic)
    for (size_t k = 0; k < ia.size(); ++k) {
        const Tensor & ta = A.ts[ia[k]], & tb = B.ts[ib[k]];
        std::FILE * fa = std::fopen(argv[1], "rb"), * fb = std::fopen(argv[2], "rb");
        if (!fa || !fb) { fprintf(stderr, "open fail\n"); continue; }
        int64_t K = ta.dims[0];
        uint64_t rows = params(ta) / K;
        const struct ggml_type_traits * SA = ggml_get_type_traits((ggml_type) ta.type), * SB = ggml_get_type_traits((ggml_type) tb.type);
        uint64_t rsa = K * SA->type_size / SA->blck_size, rsb = K * SB->type_size / SB->blck_size;
        uint64_t rpc = std::max<uint64_t>(1, (4u << 20) / K);
        std::vector<uint8_t> ba(rpc * rsa), bb(rpc * rsb);
        std::vector<float> xa(rpc * K), xb(rpc * K);
        std::fseek(fa, A.data_off + ta.offset, SEEK_SET);
        std::fseek(fb, B.data_off + tb.offset, SEEK_SET);
        Acc & ac = accs[k];
        uint64_t done = 0;
        while (done < rows) {
            uint64_t cr = std::min<uint64_t>(rpc, rows - done);
            rd(fa, ba.data(), cr * rsa); rd(fb, bb.data(), cr * rsb);
            for (uint64_t r = 0; r < cr; ++r) {
                SA->to_float(ba.data() + r * rsa, xa.data() + r * K, K);
                SB->to_float(bb.data() + r * rsb, xb.data() + r * K, K);
                for (int64_t e = 0; e < K; ++e) {
                    float x = xa[r * K + e], y = xb[r * K + e];
                    if (!std::isfinite(x) || !std::isfinite(y)) { ac.bad++; continue; }
                    ac.n += 1; ac.sa += x; ac.sb += y; ac.saa += (double) x * x; ac.sbb += (double) y * y;
                    ac.sab += (double) x * y; double d = x - y; ac.sdd += d * d;
                    double ad = std::fabs(d); if (ad > ac.mx) ac.mx = ad;
                }
            }
            done += cr;
        }
        std::fclose(fa); std::fclose(fb);
    }
    printf("%-42s %-9s -> %-9s %6sG  corr     rmse     std_b/a  maxdiff  bad\n", "tensor", "typeA", "typeB", "", "", "", "", "");
    int nbad = 0;
    for (size_t k = 0; k < ia.size(); ++k) {
        const Acc & c = accs[k];
        if (c.n < 1) { printf("%-42s (no data)\n", A.ts[ia[k]].name.c_str()); nbad++; continue; }
        double ma = c.sa / c.n, mb = c.sb / c.n;
        double va = c.saa / c.n - ma * ma, vb = c.sbb / c.n - mb * mb;
        double cov = c.sab / c.n - ma * mb;
        double corr = (va > 0 && vb > 0) ? cov / std::sqrt(va * vb) : 0;
        double rmse = std::sqrt(c.sdd / c.n);
        double ratio = (va > 0) ? std::sqrt(vb / va) : 0;
        const Tensor & ta = A.ts[ia[k]], & tb = B.ts[ib[k]];
        bool ok = corr > 0.99 && ratio > 0.7 && ratio < 1.4;
        printf("%-42s %-9s -> %-9s %6.2fG  %+.4f  %.5f  %6.3f  %.4f  %d%s\n",
               ta.name.c_str(), ggml_type_name((ggml_type) ta.type), ggml_type_name((ggml_type) tb.type),
               params(ta) / 1e9, corr, rmse, ratio, c.mx, c.bad, ok ? "" : "   <<< BAD");
        if (!ok) nbad++;
    }
    printf("total %zu, bad %d\n", ia.size(), nbad);
    return 0;
}