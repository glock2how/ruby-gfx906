// g9-requant: offline GGUF expert-tensor promotion — dequantize low-bit expert tensors and re-quantize
// them into a finer type, rewriting the file. Engine code untouched; the result is a plain GGUF.
// usage: g9-requant IN.gguf OUT.gguf TARGET_TYPE [--from iq2_s,iq2_xs,...]
// Rows are dims[0] long (the engine's K convention); metadata and all other tensors are copied verbatim.
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <set>
#include <algorithm>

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
        default: fprintf(stderr, "unknown meta type %u\n", t); exit(1);
    }
}

struct Tensor { std::string name; std::vector<uint64_t> dims; uint32_t type; uint64_t offset; };
struct Out { Tensor t; uint64_t off; uint64_t bytes; };

static uint64_t params(const Tensor & t) { uint64_t n = 1; for (auto d : t.dims) n *= d; return n; }
static uint64_t nbytes(const Tensor & t, uint32_t ty) {
    const struct ggml_type_traits * T = ggml_get_type_traits((ggml_type) ty);
    return params(t) * T->type_size / T->blck_size;
}
static uint64_t desc_len(const Tensor & t) { return 8 + t.name.size() + 4 + 8 * t.dims.size() + 4 + 8; }

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, NULL);
    setvbuf(stderr, nullptr, _IONBF, NULL);
    if (argc < 4) { fprintf(stderr, "usage: %s IN.gguf OUT.gguf TARGET_TYPE [--from t1,t2,...]\n", argv[0]); return 1; }
    const char * in_path = argv[1], * out_path = argv[2], * tgt_name = argv[3];
    std::set<std::string> from = { "iq2_s", "iq2_xs", "iq2_xxs", "iq1_m", "iq1_s" };
    for (int i = 4; i < argc; ++i)
        if (!std::strcmp(argv[i], "--from") && i + 1 < argc) {
            from.clear(); std::string s(argv[++i]); size_t pos = 0;
            while (pos < s.size()) { size_t c = s.find(',', pos); if (c == std::string::npos) c = s.size(); from.insert(s.substr(pos, c - pos)); pos = c + 1; }
        }
    ggml_type tgt = GGML_TYPE_COUNT;
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) if (!std::strcmp(tgt_name, ggml_type_name((ggml_type) t))) { tgt = (ggml_type) t; break; }
    if (tgt == GGML_TYPE_COUNT) { fprintf(stderr, "unknown target type %s\n", tgt_name); return 1; }
    const struct ggml_type_traits * TT = ggml_get_type_traits(tgt);
    if (!TT->is_quantized || !TT->from_float_ref) { fprintf(stderr, "target %s is not a quantizable block type\n", tgt_name); return 1; }
    ggml_quantize_init(tgt);   // IQ lattices / tables must be ready before from_float_ref

    std::FILE * fi = std::fopen(in_path, "rb");
    if (!fi) { perror(in_path); return 1; }
    char magic[4]; rd(fi, magic, 4);
    if (std::memcmp(magic, "GGUF", 4)) { fprintf(stderr, "not a GGUF\n"); return 1; }
    uint32_t ver; rd(fi, &ver, 4);
    uint64_t ntch, nkv; rd(fi, &ntch, 8); rd(fi, &nkv, 8);
    long meta_start = std::ftell(fi);
    for (uint64_t i = 0; i < nkv; ++i) { rstr(fi); uint32_t t; rd(fi, &t, 4); skip_val(fi, t); }
    long meta_end = std::ftell(fi);
    std::vector<Tensor> ts(ntch);
    for (auto & t : ts) {
        t.name = rstr(fi);
        uint32_t nd; rd(fi, &nd, 4);
        t.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) rd(fi, &t.dims[d], 8);
        rd(fi, &t.type, 4); rd(fi, &t.offset, 8);
        if (t.type >= GGML_TYPE_COUNT || nd < 1) { fprintf(stderr, "bad tensor desc %s: type %u nd %u\n", t.name.c_str(), t.type, nd); return 1; }
    }
    long hdr_end = std::ftell(fi);

    std::vector<char> conv(ntch, 0);
    uint64_t n_conv = 0, bytes_in = 0, bytes_out = 0;
    for (size_t i = 0; i < ntch; ++i) {
        const Tensor & t = ts[i];
        if (t.name.find("_exps.weight") == std::string::npos || t.name.find("shexp") != std::string::npos) continue;
        const char * nm = ggml_type_name((ggml_type) t.type);
        if (!nm || !from.count(nm)) continue;
        if (t.dims[0] % TT->blck_size || t.dims[0] % ggml_get_type_traits((ggml_type) t.type)->blck_size) {
            fprintf(stderr, "skip %s: dims[0]=%llu not a multiple of block sizes\n", t.name.c_str(), (unsigned long long) t.dims[0]);
            continue;
        }
        conv[i] = 1; ++n_conv;
        bytes_in += nbytes(t, t.type); bytes_out += nbytes(t, (uint32_t) tgt);
    }
    printf("converting %llu/%llu tensors to %s: %.2f GB -> %.2f GB\n",
           (unsigned long long) n_conv, (unsigned long long) ntch, tgt_name, bytes_in / 1e9, bytes_out / 1e9);
    if (!n_conv) { fprintf(stderr, "nothing to convert\n"); return 1; }

    std::FILE * fo = std::fopen(out_path, "wb");
    if (!fo) { perror(out_path); return 1; }
    std::fwrite("GGUF", 4, 1, fo); std::fwrite(&ver, 4, 1, fo); std::fwrite(&ntch, 8, 1, fo); std::fwrite(&nkv, 8, 1, fo);
    {
        std::fseek(fi, meta_start, SEEK_SET);
        std::vector<char> mb(meta_end - meta_start);
        rd(fi, mb.data(), mb.size());
        std::fwrite(mb.data(), 1, mb.size(), fo);
    }

    // descriptors with new types/offsets
    uint64_t desc_size = 0;
    for (size_t i = 0; i < ntch; ++i) desc_size += desc_len(ts[i]);
    const uint64_t ALIGN = 32;
    uint64_t data_start = ((uint64_t) hdr_end + desc_size + ALIGN - 1) / ALIGN * ALIGN;
    struct Buf { std::vector<char> v; void p(const void * d, size_t n) { v.insert(v.end(), (const char *) d, (const char *) d + n); } } B;
    std::vector<Out> outs(ntch);
    uint64_t cur = data_start;
    for (size_t i = 0; i < ntch; ++i) {
        Tensor t = ts[i];
        uint32_t ty = conv[i] ? (uint32_t) tgt : t.type;
        t.type = ty;
        uint64_t bytes = nbytes(t, ty);
        cur = (cur + ALIGN - 1) / ALIGN * ALIGN;
        outs[i] = { t, cur, bytes };
        cur += bytes;
        uint64_t nn = t.name.size();
        B.p(&nn, 8); B.p(t.name.data(), nn);
        uint32_t nd = t.dims.size(); B.p(&nd, 4);
        for (auto d : t.dims) B.p(&d, 8);
        B.p(&ty, 4); uint64_t off = cur - bytes; B.p(&off, 8);
    }
    if (B.v.size() != desc_size) { fprintf(stderr, "descriptor size mismatch %zu vs %llu\n", B.v.size(), (unsigned long long) desc_size); return 1; }
    std::fwrite(B.v.data(), 1, B.v.size(), fo);
    uint64_t pos = (uint64_t) hdr_end + B.v.size();
    if (pos < data_start) { std::vector<char> z(data_start - pos, 0); std::fwrite(z.data(), 1, z.size(), fo); }

    // data section
    const size_t CHUNK_EL = 4u << 20;   // floats per chunk (~16 MB)
    std::vector<float> xf; std::vector<uint8_t> yb;
    for (size_t i = 0; i < ntch; ++i) {
        const Out & o = outs[i];
        printf("[%zu/%llu] %s src=%s tgt=%s conv=%d off=%llu bytes=%llu\n", i, (unsigned long long) ntch, ts[i].name.c_str(),
               ggml_type_name((ggml_type) ts[i].type), ggml_type_name((ggml_type) o.t.type), conv[i], (unsigned long long) ts[i].offset, (unsigned long long) o.bytes);
        std::fseek(fi, ts[i].offset, SEEK_SET);
        if (!conv[i]) {
            std::vector<char> tmp(std::min<uint64_t>(o.bytes, 1u << 24));
            uint64_t left = o.bytes;
            while (left) { uint64_t c = std::min<uint64_t>(left, tmp.size()); rd(fi, tmp.data(), c); std::fwrite(tmp.data(), 1, c, fo); left -= c; }
            continue;
        }
        int64_t K = ts[i].dims[0];
        uint64_t rows = params(ts[i]) / K;
        const struct ggml_type_traits * ST = ggml_get_type_traits((ggml_type) ts[i].type);
        uint64_t row_src = K * ST->type_size / ST->blck_size, row_dst = K * TT->type_size / TT->blck_size;
        uint64_t rpc = std::max<uint64_t>(1, CHUNK_EL / K);
        xf.resize(rpc * K); yb.resize(rpc * row_dst);
        std::vector<uint8_t> sb(rpc * row_src);
        uint64_t done = 0;
        while (done < rows) {
            uint64_t cr = std::min<uint64_t>(rpc, rows - done);
            rd(fi, sb.data(), cr * row_src);
            for (uint64_t r = 0; r < cr; ++r) ST->to_float(sb.data() + r * row_src, xf.data() + r * K, K);
            for (uint64_t r = 0; r < cr * K; ++r)
                if (!std::isfinite(xf[r])) {
                    fprintf(stderr, "NON-FINITE after dequant: %s row %llu elem %llu val %g (src %s)\n",
                            ts[i].name.c_str(), (unsigned long long)(r / K), (unsigned long long)(r % K), xf[r], ggml_type_name((ggml_type) ts[i].type));
                    return 2;
                }
            for (uint64_t r = 0; r < cr; ++r) TT->from_float_ref(xf.data() + r * K, yb.data() + r * row_dst, K);
            std::fwrite(yb.data(), 1, cr * row_dst, fo);
            done += cr;
        }
        printf("  %s -> %s (%.2fG params)\n", ts[i].name.c_str(), tgt_name, params(ts[i]) / 1e9);
    }
    std::fclose(fi); std::fclose(fo);
    printf("wrote %s\n", out_path);
    return 0;
}