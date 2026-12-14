// g9-requant: offline GGUF expert-tensor promotion — dequantize low-bit expert tensors and re-quantize
// them into a finer type, rewriting the file. Engine code untouched; the result is a plain GGUF.
// usage: g9-requant IN.gguf OUT.gguf TARGET_TYPE [--from iq2_s,iq2_xs,...]
// Two passes: (1) validate every candidate by dequantizing and checking finiteness (tensors with
// non-finite values are skipped and copied verbatim), (2) write descriptors + data with final sizes.
// Rows are dims[0] long (the engine's K convention); metadata and non-converted tensors copy verbatim.
// Some writers store tensor offsets relative to the data section start - calibrated automatically.
// Validation and conversion run in parallel across tensors (OpenMP); output writing is sequential.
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
        default: fprintf(stderr, "unknown meta type %u\n", t); exit(1);
    }
}

struct Tensor { std::string name; std::vector<uint64_t> dims; uint32_t type; uint64_t offset; };
struct Out { uint32_t type; uint64_t off; uint64_t bytes; };

static uint64_t params(const Tensor & t) { uint64_t n = 1; for (auto d : t.dims) n *= d; return n; }
static uint64_t nbytes(uint64_t n, uint32_t ty) {
    const struct ggml_type_traits * T = ggml_get_type_traits((ggml_type) ty);
    return n * T->type_size / T->blck_size;
}
static uint64_t desc_len(const Tensor & t) { return 8 + t.name.size() + 4 + 8 * t.dims.size() + 4 + 8; }

static const size_t CHUNK_EL = 4u << 20;   // floats per chunk (~16 MB)
static uint64_t g_delta = 0;              // true offset = descriptor offset + g_delta (relative-offset writers)

static uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

// dequantize one tensor in chunks from its own handle; true iff all values finite
static bool validate(const char * path, const Tensor & t) {
    std::FILE * f = std::fopen(path, "rb");
    if (!f) return false;
    int64_t K = t.dims[0];
    uint64_t rows = params(t) / K;
    const struct ggml_type_traits * ST = ggml_get_type_traits((ggml_type) t.type);
    uint64_t row_src = K * ST->type_size / ST->blck_size;
    uint64_t rpc = std::max<uint64_t>(1, CHUNK_EL / K);
    std::vector<uint8_t> sb(rpc * row_src);
    std::vector<float> xf(rpc * K);
    std::fseek(f, t.offset + g_delta, SEEK_SET);
    uint64_t done = 0;
    bool ok = true;
    while (done < rows) {
        uint64_t cr = std::min<uint64_t>(rpc, rows - done);
        rd(f, sb.data(), cr * row_src);
        for (uint64_t r = 0; r < cr && ok; ++r) {
            ST->to_float(sb.data() + r * row_src, xf.data() + r * K, K);
            for (uint64_t e = 0; e < K; ++e)
                if (!std::isfinite(xf[r * K + e])) {
                    fprintf(stderr, "SKIP %s: non-finite (%g) at row %llu elem %llu after %s dequant\n",
                            t.name.c_str(), xf[r * K + e], (unsigned long long)(done + r), (unsigned long long) e, ggml_type_name((ggml_type) t.type));
                    ok = false; break;
                }
        }
        done += cr;
        if (!ok) break;
    }
    std::fclose(f);
    return ok;
}

// calibrate g_delta: try data-section bases right after the descriptors (various alignments);
// the first base under which the first candidate tensor dequantizes finitely wins
static bool calibrate_delta(const char * path, const std::vector<Tensor> & ts, const std::vector<char> & conv, uint64_t hdr_end) {
    size_t first = ts.size();
    for (size_t i = 0; i < ts.size(); ++i) if (conv[i]) { first = i; break; }
    if (first == ts.size()) return true;
    static const uint64_t ALIGNMENTS[] = { 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 1u << 16, 1u << 20 };
    for (uint64_t a : ALIGNMENTS) {
        g_delta = align_up(hdr_end, a);
        if (validate(path, ts[first])) { printf("calibrated: data base %llu (alignment %llu)\n", (unsigned long long) g_delta, (unsigned long long) a); return true; }
    }
    fprintf(stderr, "calibration failed: no alignment gives finite dequant for %s\n", ts[first].name.c_str());
    return false;
}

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
    ggml_quantize_init(tgt);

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

    // candidates
    std::vector<char> conv(ntch, 0), good(ntch, 1);
    for (size_t i = 0; i < ntch; ++i) {
        const Tensor & t = ts[i];
        if (t.name.find("_exps.weight") == std::string::npos || t.name.find("shexp") != std::string::npos) continue;
        const char * nm = ggml_type_name((ggml_type) t.type);
        if (!nm || !from.count(nm)) continue;
        if (t.dims[0] % TT->blck_size || t.dims[0] % ggml_get_type_traits((ggml_type) t.type)->blck_size) {
            fprintf(stderr, "skip %s: dims[0]=%llu not a multiple of block sizes\n", t.name.c_str(), (unsigned long long) t.dims[0]);
            continue;
        }
        conv[i] = 1;
    }
    // calibration + validation (parallel over tensors)
    if (!calibrate_delta(in_path, ts, conv, (uint64_t) hdr_end)) return 1;
    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < ntch; ++i) if (conv[i]) good[i] = validate(in_path, ts[i]) ? 1 : 0;
    int n_conv = 0, n_skip = 0;
    uint64_t bytes_in = 0, bytes_out = 0;
    for (size_t i = 0; i < ntch; ++i) if (conv[i]) {
        ++n_conv; bytes_in += nbytes(params(ts[i]), ts[i].type);
        if (good[i]) { bytes_out += nbytes(params(ts[i]), (uint32_t) tgt); }
        else { ++n_skip; bytes_out += nbytes(params(ts[i]), ts[i].type); }
    }
    printf("candidates %d, validated %d, skipped %d: %.2f GB -> %.2f GB\n", n_conv, n_conv - n_skip, n_skip, bytes_in / 1e9, bytes_out / 1e9);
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

    // descriptors + layout: OFFESTS ARE DATA-RELATIVE (llama.cpp house style: off[0]=0,
    // loader adds the data-section base) and tensors are packed with GGML_PAD(size, 32)
    // between them - exactly what gguf.cpp's loader validates (offset == accumulated padded size).
    uint64_t desc_size = 0;
    for (size_t i = 0; i < ntch; ++i) desc_size += desc_len(ts[i]);
    const uint64_t ALIGN = 32;
    uint64_t data_start = ((uint64_t) hdr_end + ALIGN - 1) / ALIGN * ALIGN;   // hdr_end is ALREADY after descriptors
    struct Buf { std::vector<char> v; void p(const void * d, size_t n) { v.insert(v.end(), (const char *) d, (const char *) d + n); } } B;
    std::vector<Out> outs(ntch);
    uint64_t cur_rel = 0, cur_rel_total = 0;
    for (size_t i = 0; i < ntch; ++i) {
        uint32_t ty = (conv[i] && good[i]) ? (uint32_t) tgt : ts[i].type;
        uint64_t bytes = nbytes(params(ts[i]), ty);
        outs[i] = { ty, cur_rel, bytes };
        uint64_t off = cur_rel;
        cur_rel += (bytes + ALIGN - 1) / ALIGN * ALIGN;
        uint64_t nn = ts[i].name.size();
        B.p(&nn, 8); B.p(ts[i].name.data(), nn);
        uint32_t nd = ts[i].dims.size(); B.p(&nd, 4);
        for (auto d : ts[i].dims) B.p(&d, 8);
        B.p(&ty, 4); B.p(&off, 8);
    }
    cur_rel_total = cur_rel;
    if (B.v.size() != desc_size) { fprintf(stderr, "descriptor size mismatch\n"); return 1; }
    std::fwrite(B.v.data(), 1, B.v.size(), fo);
    uint64_t pos = (uint64_t) hdr_end;   // actual file position after writing descriptors
    if (pos < data_start) { std::vector<char> z(data_start - pos, 0); std::fwrite(z.data(), 1, z.size(), fo); }

    // conversion (parallel over tensors, per-thread handles, results buffered in RAM)
    std::vector<std::vector<uint8_t>> tbuf(ntch);
    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < ntch; ++i) {
        if (!(conv[i] && good[i])) continue;
        std::FILE * f = std::fopen(in_path, "rb");
        if (!f) { fprintf(stderr, "open failed %s\n", in_path); continue; }
        int64_t K = ts[i].dims[0];
        uint64_t rows = params(ts[i]) / K;
        const struct ggml_type_traits * ST = ggml_get_type_traits((ggml_type) ts[i].type);
        uint64_t row_src = K * ST->type_size / ST->blck_size, row_dst = K * TT->type_size / TT->blck_size;
        uint64_t rpc = std::max<uint64_t>(1, CHUNK_EL / K);
        std::vector<float> xf(rpc * K); std::vector<uint8_t> yb(rpc * row_dst), sb(rpc * row_src);
        std::fseek(f, ts[i].offset + g_delta, SEEK_SET);
        uint64_t done = 0;
        while (done < rows) {
            uint64_t cr = std::min<uint64_t>(rpc, rows - done);
            rd(f, sb.data(), cr * row_src);
            for (uint64_t r = 0; r < cr; ++r) ST->to_float(sb.data() + r * row_src, xf.data() + r * K, K);
            for (uint64_t r = 0; r < cr; ++r) TT->from_float_ref(xf.data() + r * K, yb.data() + r * row_dst, K);
            tbuf[i].insert(tbuf[i].end(), yb.begin(), yb.begin() + cr * row_dst);
            done += cr;
        }
        std::fclose(f);
    }
    // sequential write: pad to each tensor's relative slot, then its bytes; trailing pad at EOF
    auto zwrite = [&fo](uint64_t n) { std::vector<char> z(std::min<uint64_t>(n, 1u << 20), 0); while (n) { uint64_t c = std::min<uint64_t>(n, z.size()); std::fwrite(z.data(), 1, c, fo); n -= c; } };
    uint64_t abs_pos = data_start;
    for (size_t i = 0; i < ntch; ++i) {
        const Out & o = outs[i];
        uint64_t target = data_start + o.off;
        if (abs_pos < target) { zwrite(target - abs_pos); abs_pos = target; }
        if (conv[i] && good[i]) {
            std::fwrite(tbuf[i].data(), 1, tbuf[i].size(), fo);
            printf("  converted %s %s -> %s (%.2fG params)\n", ts[i].name.c_str(), ggml_type_name((ggml_type) ts[i].type), tgt_name, params(ts[i]) / 1e9);
        } else {
            std::fseek(fi, ts[i].offset + g_delta, SEEK_SET);
            std::vector<char> tmp(std::min<uint64_t>(o.bytes, 1u << 24));
            uint64_t left = o.bytes;
            while (left) { uint64_t c = std::min<uint64_t>(left, tmp.size()); rd(fi, tmp.data(), c); std::fwrite(tmp.data(), 1, c, fo); left -= c; }
        }
        abs_pos += o.bytes;
    }
    uint64_t want = data_start + cur_rel_total + (64ull << 20);   // trailing slack: loader compares against model-side nbytes
    if (abs_pos < want) zwrite(want - abs_pos);
    std::fclose(fi); std::fclose(fo);
    printf("wrote %s\n", out_path);
    return 0;
}