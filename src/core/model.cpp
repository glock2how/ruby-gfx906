#include "model.h"
#include "repack.h"
#include <chrono>
#include <cstring>
#include <cstdint>
#include <stdexcept>

namespace g9 {

static size_t align256(size_t n) { return (n + 255) & ~(size_t) 255; }

// bf16 -> f16 round-to-nearest-even via f32 (G9_BF16_F16 load-time folding for gfx906, which has fp16 ALUs
// but no bf16). Same 2 bytes in, same 2 bytes out; max relative rounding error ~2^-11.
static uint16_t f32_to_f16_rne(float v) {
    uint32_t u; std::memcpy(&u, &v, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int) ((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = u & 0x7FFFFFu;
    if (((u >> 23) & 0xFFu) == 0) return (uint16_t) sign;                       // zero
    if (exp >= 0x1F) return (uint16_t) (sign | 0x7C00u);                        // overflow -> inf
    if (exp <= 0) {                                                             // f16 subnormal
        man |= 0x800000u;                       // F = 1.man as an integer, value = F * 2^(e-23), e = exp - 15
        const int shift = 14 - exp;             // m in units of 2^-24: m = F * 2^(e+1) = F >> (14 - exp)
        if (shift >= 32) return (uint16_t) sign; // ...below half the least subnormal, rounds to zero
        uint32_t m = man >> shift;
        const uint32_t rest = man & ((1u << shift) - 1u), half = 1u << (shift - 1);
        if (rest > half || (rest == half && (m & 1))) ++m;
        return (uint16_t) (sign | m);
    }
    uint32_t m = man >> 13;
    const uint32_t rest = man & 0x1FFFu;
    if (rest > 0x1000u || (rest == 0x1000u && (m & 1))) ++m;
    if (m == 0x400u) { ++exp; m = 0; }                       // mantissa rounded up across a binade
    if (exp >= 0x1Fu) return (uint16_t) (sign | 0x7C00u);    // ...and that crossed the f16 range -> inf
    return (uint16_t) (sign | ((uint32_t) exp << 10) | m);
}

V4Layout weight_layout(const TensorInfo & t) {
    V4Layout L = pick_layout(t.type, t.ne[0], t.ne[1], t.ne[2] * t.ne[3]);
    // GDN alpha / beta: raw bf16 / fp32 rows for the fused k_gdn_head (qwen35.hip; gdn_ab_raw in repack.h)
    const ggml_type raw = gdn_ab_raw(t.type, t.name, t.ne[1], t.ne[2] * t.ne[3]);
    if (raw != GGML_TYPE_COUNT) L = row_layout(raw, t.ne[0], t.ne[1], 1);
    return L;
}

void Weights::load(const GGUFFile & f, const std::function<bool(const TensorInfo &)> & is_mat,
                   const std::function<bool(const TensorInfo &)> & skip, bool verbose,
                   const std::function<TensorSlice(const TensorInfo &)> & slice, int part) {
    auto t0 = std::chrono::steady_clock::now();
    struct Item { const TensorInfo * t; bool mat; V4Layout L; size_t off, bytes; bool deq = false; TensorSlice cut; TensorInfo sh; };
    std::vector<Item> items;
    size_t total = 0, stage = 0;
    for (auto & t : f.tensors()) {
        if (skip(t)) continue;
        Item it{&t, is_mat(t), {}, 0, 0};
        it.sh = t;
        if (slice) it.cut = slice(t);
        if (it.cut.dim >= 0) {
            const int d = it.cut.dim;
            const int64_t C = it.cut.chunk, blk = ggml_blck_size(t.type);
            if (d > 1 || C < 2 || C % 2 || t.ne[d] % C || (d == 0 && (C / 2) % blk))
                throw std::runtime_error("weights: cannot halve " + t.name);
            it.sh.ne[d] = t.ne[d] / 2;
        }
        {
        const TensorInfo & t = it.sh;
        static const bool bf16_as_f16 = getenv("G9_BF16_F16") != nullptr && atoi(getenv("G9_BF16_F16")) != 0;
        // Embedding/output/PLE tables stay BF16: their consumers read them through dedicated bf16-aware paths
        // (gather/logit/lookup), not the packed matvec, so folding them corrupts the model outright.
        const bool tbl = t.name.find("ssm_alpha") != std::string::npos || t.name.find("ssm_beta") != std::string::npos
                      || t.name.find("embd") != std::string::npos || t.name.find("embed") != std::string::npos
                      || t.name.find("output") != std::string::npos || t.name.find("ple.") != std::string::npos;
        // G9_FOLD_SKIP=a,b,c: extra name substrings excluded from folding (empirical bisection aid).
        static const std::string skip = getenv("G9_FOLD_SKIP") ? getenv("G9_FOLD_SKIP") : "";
        bool skipped = false;
        if (!skip.empty()) {
            size_t pos = 0;
            while (pos <= skip.size()) {
                size_t comma = skip.find(',', pos);
                std::string part = skip.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                if (!part.empty() && t.name.find(part) != std::string::npos) { skipped = true; break; }
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }
        if (bf16_as_f16 && it.mat && t.type == GGML_TYPE_BF16 && !tbl && !skipped) {
            // gfx906 has no bf16 ALU: present bf16 weight matrices as f16 (2 bytes stay 2 bytes); the packing
            // loop below folds the bits bf16->f16 RNE, and the packed-F16 matvec (G9_F16_MMV=1) then runs them
            // on native fp16 dot2. GDN alpha/beta keep their fused raw-row treatment.
            it.sh.type = GGML_TYPE_F16;
        }
        if (it.mat) {
            it.L = weight_layout(t);
            if (it.cut.dim == 1 && it.cut.full && t.ne[1] > 64) {   // the layout goes by the row count: the whole matrix's
                const V4Layout F = weight_layout(*it.t);
                const int64_t nm = t.ne[2] * t.ne[3];
                it.L = F.r4 ? row4_layout(t.type, t.ne[0], t.ne[1], nm) : F.row ? row_layout(t.type, t.ne[0], t.ne[1], nm) : v4_layout(t.type, t.ne[0], t.ne[1], nm);
            }
            if (it.cut.dim == 1 && it.cut.same) it.L.cut = 2;
            // fp32 rows of a GDN alpha / beta of another type (Q4_K, ...): dequantised by ggml at load (gdn_ab_raw)
            const ggml_type raw = gdn_ab_raw(t.type, t.name, t.ne[1], t.ne[2] * t.ne[3]);
            it.deq = raw != GGML_TYPE_COUNT && raw != t.type;
            it.bytes = it.L.bytes;
        } else {
            it.bytes = (size_t) t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3] * 4;
        }
        }
        it.off = total;
        total += align256(it.bytes) + 256;   // slack: kernels may read a full superblock past a partial one
        stage = std::max(stage, it.bytes);
        items.push_back(it);
    }
    arena_.alloc(total);
    void * host = nullptr;
    G9_CK(hipHostMalloc(&host, stage));
    uint8_t * h = (uint8_t *) host;
    std::vector<uint8_t> cutbuf;
    for (auto & it : items) {
        const TensorInfo & t = it.sh;
        const uint8_t * src = f.data(*it.t);
        if (it.cut.dim >= 0) {   // the kept half, in the file's own type
            const TensorInfo & full = *it.t;
            const size_t rb = ggml_row_size(full.type, full.ne[0]), orb = ggml_row_size(t.type, t.ne[0]);
            const int64_t nmat = full.ne[2] * full.ne[3], half = it.cut.chunk / 2;
            cutbuf.resize(orb * (size_t) (t.ne[1] * nmat));
            uint8_t * o = cutbuf.data();
            for (int64_t m = 0; m < nmat; ++m) {
                const uint8_t * mp = src + (size_t) (m * full.ne[1]) * rb;
                if (it.cut.dim == 1) {
                    for (int64_t c0 = 0; c0 < full.ne[1]; c0 += it.cut.chunk, o += (size_t) half * rb)
                        memcpy(o, mp + (size_t) (c0 + part * half) * rb, (size_t) half * rb);
                } else {
                    const size_t hb = ggml_row_size(full.type, half);
                    for (int64_t r = 0; r < full.ne[1]; ++r)
                        for (int64_t c0 = 0; c0 < full.ne[0]; c0 += it.cut.chunk, o += hb)
                            memcpy(o, mp + (size_t) r * rb + ggml_row_size(full.type, c0 + part * half), hb);
                }
            }
            src = cutbuf.data();
        }
        if (it.mat) {
            if (it.deq) ggml_get_type_traits(t.type)->to_float(src, (float *) h, t.ne[0] * t.ne[1]);
            else {
                static const bool bf16_as_f16 = getenv("G9_BF16_F16") != nullptr && atoi(getenv("G9_BF16_F16")) != 0;
                if (bf16_as_f16 && t.type == GGML_TYPE_F16 && it.t->type == GGML_TYPE_BF16) {
                    const int64_t n = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
                    std::vector<uint16_t> cvt((size_t) n);
                    const uint16_t * sp = (const uint16_t *) src;
                    for (int64_t i = 0; i < n; ++i) {
                        uint32_t u = ((uint32_t) sp[i]) << 16; float v; std::memcpy(&v, &u, 4);
                        cvt[(size_t) i] = f32_to_f16_rne(v);
                    }
                    v4_pack(it.L, (const uint8_t *) cvt.data(), h);
                } else v4_pack(it.L, src, h);
            }
        } else {
            const int64_t n = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
            if (t.type == GGML_TYPE_F32) memcpy(h, src, n * 4);
            else {
                const auto * tr = ggml_get_type_traits(t.type);
                if (!tr->to_float) throw std::runtime_error("weights: cannot convert " + t.name);
                tr->to_float(src, (float *) h, n);
            }
        }
        static const char * dumpmat = getenv("G9_DUMP_MAT");
        if (dumpmat && *dumpmat && t.name.find(dumpmat) != std::string::npos) {
            fprintf(stderr, "DUMP %s sh.type=%s orig=%s L.row=%d K=%lld N=%lld bytes=%zu first64: ",
                    t.name.c_str(), ggml_type_name(t.type), ggml_type_name(it.t->type), (int) it.L.row,
                    (long long) it.L.K, (long long) it.L.N, (size_t) it.bytes);
            for (int i = 0; i < 64 && i < (int) it.bytes; ++i) fprintf(stderr, "%02x", h[i]);
            fprintf(stderr, "\n");
        }
        uint8_t * d = arena_.as<uint8_t>() + it.off;
        G9_CK(hipMemcpy(d, h, it.bytes, hipMemcpyHostToDevice));
        if (it.mat) mats_[t.name] = DevMat{it.L, d};
        else vecs_[t.name] = (const float *) d;
    }
    G9_CK(hipHostFree(host));
    if (verbose) {
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "weights: %zu matrices + %zu arrays, %.2f GB on the device, %.1f s\n", mats_.size(), vecs_.size(), total / 1e9, s);
    }
}

void Weights::add_row_view(const std::string & src, const std::string & name, int64_t r0, int64_t n) {
    const DevMat & m = mat(src);
    if (m.L.n_mat != 1 || r0 < 0 || n < 1 || r0 + n > m.L.N) throw std::runtime_error("weights: bad row view " + name + " of " + src);
    DevMat v = m;
    v.L.N = n;
    if (m.L.row) {
        v.d = m.d + (size_t) r0 * m.L.row_bytes;
        v.L.mat_bytes = (size_t) n * m.L.row_bytes;
    } else {
        if (r0 % 64) throw std::runtime_error("weights: row view " + name + " not on a 64-row group");
        v.d = m.d + (size_t) (r0 / 64) * m.L.rg_bytes;
        v.L.n_rg = (n + 63) / 64;
        v.L.mat_bytes = (size_t) v.L.n_rg * m.L.rg_bytes;
    }
    v.L.bytes = v.L.mat_bytes;
    mats_[name] = v;
}

const DevMat * Weights::find_mat(const std::string & n) const { auto it = mats_.find(n); return it == mats_.end() ? nullptr : &it->second; }
const float * Weights::find_vec(const std::string & n) const { auto it = vecs_.find(n); return it == vecs_.end() ? nullptr : it->second; }

const DevMat & Weights::mat(const std::string & n) const {
    const DevMat * m = find_mat(n);
    if (!m) throw std::runtime_error("weights: missing matrix " + n);
    return *m;
}

const float * Weights::vec(const std::string & n) const {
    const float * v = find_vec(n);
    if (!v) throw std::runtime_error("weights: missing array " + n);
    return v;
}

void embed_row(const GGUFFile & f, const TensorInfo & emb, int64_t token, float * out) {
    if (token < 0 || token >= emb.ne[1]) throw std::runtime_error("embed: token out of range");
    const size_t rb = ggml_row_size(emb.type, emb.ne[0]);
    const uint8_t * row = f.data(emb) + (size_t) token * rb;
    if (emb.type == GGML_TYPE_F32) { memcpy(out, row, emb.ne[0] * 4); return; }
    ggml_get_type_traits(emb.type)->to_float(row, out, emb.ne[0]);
}

} // namespace g9
