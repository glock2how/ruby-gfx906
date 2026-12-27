// DFlash-2 block drafter for NemoChonk-Nano-95B-A7B (TensorFold/NemoChonk-Nano-95B-A7B-DFlash2).
//   - 5 non-causal layers over T=16 rows [anchor, MASK x 15], E=3072, F=12288, NH=24, NKV=8, HD=128 (GQA=3).
//   - Layers 0..3: sliding window 4096 with NeoX RoPE (theta=10000); Layer 4: full attention with NO RoPE.
//   - Dynamic grouped 4-tap convolution (KC=4, GS=16, NG=192, NPROJ=1536) around attention & FFN.
//   - Low-rank bilinear candidate selector (RK=256, TOP=32): codebooks stay in HOST RAM (0 MB VRAM!),
//     greedy / sampled lattice walk runs on CPU in ~15 us.
//   - Total MI50 VRAM: ~0.60 GiB (Q4_K layers via k_gl_w4 + BF16 conv_proj via k_bf16_v4 + rings + scratch).
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "device.h"
#include "gguf_file.h"
#include "mv.h"

namespace g9 {

class Weights;

namespace nc_dfl2 {

constexpr int T       = 16;             // diffusion block size (1 anchor + 15 MASK)
constexpr int P       = T - 1;          // max draft positions per block
constexpr int E       = 3072;           // hidden size
constexpr int F       = 12288;          // SwiGLU FFN size
constexpr int NL      = 5;              // transformer layers (0..3 SWA+RoPE, 4 Full+NoPE)
constexpr int NH      = 24;             // query heads
constexpr int NKV     = 8;              // KV heads
constexpr int HD      = 128;            // head dim
constexpr int GQA     = NH / NKV;       // 3
constexpr int WIN     = 4096;           // sliding window (layers 0..3)
constexpr int CAP_SWA = WIN + 256;      // SWA ring capacity (4352 rows, 71.3 MB total for layers 0..3)
constexpr int KC      = 4;              // dynamic conv taps
constexpr int GS      = 16;             // conv group size
constexpr int NG      = E / GS;         // 192 groups
constexpr int NPROJ   = 2 * KC * NG;    // 1536 conv_proj output rows
constexpr int RK      = 256;            // candidate selector rank
constexpr int TOP     = 32;             // candidate selector top-k
constexpr int NTAP    = 5;              // target layers tapped [0, 10, 19, 29, 39]
constexpr int TW      = NTAP * E;       // 15360 floats per tap row
constexpr int NSPL    = 16;             // attention split-K slices
constexpr int ING     = 64;             // ingest rows per chunk
constexpr int NSEG    = 128;            // top-k pass-1 blocks (<= 2048 logits/block -> 8 KiB LDS, 0.05 ms!)

} // namespace nc_dfl2

struct NemoDFlash2Ctx {
    DevBuf ring_swa;    // f16 [4][NKV][2][CAP_SWA][HD]
    DevBuf ring_full;   // f16 [1][NKV][2][cap_full][HD]
    int cap_full = 0;
    int lo_swa = 0, lo_full = 0, hi = 0;
    void reset() { lo_swa = lo_full = hi = 0; }
    int n_past() const { return hi; }
    static size_t swa_bytes() {
        return (size_t) 4 * nc_dfl2::NKV * 2 * nc_dfl2::CAP_SWA * nc_dfl2::HD * 2;
    }
    static size_t full_bytes(int cap) {
        return (size_t) 1 * nc_dfl2::NKV * 2 * (size_t) cap * nc_dfl2::HD * 2;
    }
};

struct NemoDFlash2Target {
    std::function<void(int32_t id, float * row)> embed;
    // Project `rows` (<= P) normed hidden states [rows][E] (f32 + q8_1) to `n_vocab_out` logits [rows][ld].
    std::function<void(const float * h, const void * hq8, int rows, float * logits, int64_t ld, int n_vocab_out, hipStream_t st)> lm_head;
};

class NemoDFlash2 {
public:
    struct Opts {
        int n_max = 7;          // max drafts per cycle (1..15; default 7 matches NemoChonk::NMAX-1)
        int cap_full = 16384;   // layer 4 full-attention ring cap (64 MB @ 16384)
        int draft_vocab = 0;    // 0: full target vocab, >0: shortlist prefix (e.g. 131072 or 65536)
        float p_min = 0.0f;     // stop greedy walk if selector confidence < p_min (0: disabled)
    };

    NemoDFlash2(const std::string & path, int64_t n_vocab, NemoDFlash2Target tgt, hipStream_t st, Opts o);
    ~NemoDFlash2();
    NemoDFlash2(const NemoDFlash2 &) = delete;
    NemoDFlash2 & operator=(const NemoDFlash2 &) = delete;

    const int * taps() const { return taps_; }
    int mask_token() const { return mask_tok_; }
    int n_max() const { return opt_.n_max; }
    int cap_full() const { return opt_.cap_full; }
    int draft_vocab() const { return draft_vocab_; }
    void set_draft_vocab(int nv);
    size_t weight_bytes() const;
    static size_t estimate_vram_bytes(size_t gguf_bytes, int64_t n_vocab, int cap_full);

    // Ingest n target tap rows [n][TW] fp32 on device at positions pos0 .. pos0+n-1.
    void ingest(NemoDFlash2Ctx & ctx, const float * taps_dev, int n, int pos0);
    static void trim(NemoDFlash2Ctx & ctx, int n_keep);

    // Queue one DFlash-2 forward pass at `pos` with anchor token `id_last`, projecting `n_draft` (1..n_max) head rows.
    void draft_queue(NemoDFlash2Ctx & ctx, int32_t id_last, int pos, int n_draft = -1);

    // Wait for stream and run greedy selector lattice walk (~15 us on CPU). Returns number of draft tokens written.
    int draft_finish_greedy(int32_t * out, float * conf = nullptr, float p_min = -1.0f);

    // Wait for stream and sample `n_draft` tokens from the selector's top-32 lattice distributions, returning
    // per-step candidate ids [k][TOP] and normalized probabilities [k][TOP] for exact lossless rejection sampling.
    int draft_finish_sampled(int32_t * out, int32_t * cand_ids_out, float * cand_probs_out,
                             float temp, float top_p, float min_p, int top_k, uint64_t & rng_state);

    int draft_greedy(NemoDFlash2Ctx & ctx, int32_t id_last, int pos, int n_draft,
                     int32_t * out, float * conf = nullptr, float p_min = -1.0f) {
        draft_queue(ctx, id_last, pos, n_draft);
        return draft_finish_greedy(out, conf, p_min);
    }

private:
    void mvq(const std::string & name, const void * q8, int K, float * out, int nt);
    void mvq_n(const std::string * names, int nw, const void * q8, int K, float * const * out, int nt);
    void smv(const std::string & name, const float * x, float * out, int nt);
    void ingest_rows(NemoDFlash2Ctx & ctx, const float * taps_dev, int n, int pos0);
    const DevMat & M(const std::string & n) const;
    const float * V(const std::string & n) const;

    struct SmallDev { int64_t K = 0, N = 0; const uint16_t * bf = nullptr; };
    struct Prof;
    std::unique_ptr<Prof> prof_;
    void pmark(int cat);

    NemoDFlash2Target tgt_;
    Opts opt_;
    hipStream_t st_ = nullptr;
    int64_t n_vocab_ = 0;
    int draft_vocab_ = 0;
    int mask_tok_ = 999;
    float eps_ = 1e-6f;
    float rope_base_ = 10000.0f;
    int taps_[nc_dfl2::NTAP] = {0, 10, 19, 29, 39};
    bool swa_layer_[nc_dfl2::NL] = {true, true, true, true, false};
    bool rope_layer_[nc_dfl2::NL] = {true, true, true, true, false};

    std::unique_ptr<Weights> w_;          // F32 norms (+ Q8_0 fallback mats if not Q4_K)
    std::map<std::string, DevMat> qm_;    // Q4_K / Q8_0 matrices in v4 layout
    DevBuf q_arena_;
    bool w4_ = false;
    DevBuf w4y_;

    std::map<std::string, SmallDev> sm_;  // BF16 repacked conv_proj + selector_hidden
    DevBuf sm_arena_, smvp_, cbase_;

    // Host-RAM BF16 selector codebooks (0 MB VRAM!)
    std::vector<uint16_t> sel_pred_, sel_succ_;

    // GPU scratch
    DevBuf x_, xn_, qa_, qb_, dyn_, q_, k_, v_, part_, g_, u_, mrow_;
    DevBuf fq_, fo_, fk_, fv_;
    DevBuf logits_, cand_, cval_, gate_;

    // Pinned host staging
    float * erow_h_ = nullptr;
    float * gate_h_ = nullptr;
    int32_t * cand_h_ = nullptr;
    float * cval_h_ = nullptr;
    int32_t last_anchor_ = -1;
    int pending_n_ = 0;
};

} // namespace g9
