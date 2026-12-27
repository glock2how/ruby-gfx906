// NemoChonk-Nano-95B-A7B (arch "nemochonk") single-MI50 inference engine:
//   - 3-stream hyper-connections (hc_mult = 3) with pre-attention hc_moe_read shortcut
//   - 32 Gated DeltaProduct (GDP, Householder rank 3, 24 heads, dk=128, dv=64) recurrent layers
//   - 8 NoPE sparse MQA layers (16Q / 1KV x 256) with Lightning Indexer (4 heads x 128, top-2048)
//   - 4 dense ReLU(clamp=16)^2 FFN layers + 28 Latent MoE layers (512 experts, top-10, latent=768)
//   - Clean-room SpillMoe hybrid HBM2/Host-RAM expert offloading (0% R4 bloat, 0 GTT) + HIP Graphs
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "ckpt.h"
#include "config.h"
#include "device.h"
#include "dgraph.h"
#include "gemm.h"
#include "gguf_file.h"
#include "model.h"
#include "spill_moe.h"

namespace g9 {

struct NemoChonkOptions {
    int n_ctx = 32768;
    int prefill_chunk = 0;     // 0: auto (2048 for n_ctx>=65536 -> 300K in 295.6s!, 1536 for >=8192, 1024 else); G9_PCHUNK overrides
    bool all_logits = false;   // g9-kld: keep logits for every token in a prefill chunk
    int spill_pct = -1;        // -1: auto-fit HBM2 from device_free_bytes(); 0..100: explicit % experts in RAM
    bool load_mtp = false;     // load blk.40 nextn MTP head from mtp_path (or built-in if present)
    std::string mtp_path;      // path to separate mtp-NemoChonk-*.gguf
    int mtp_vocab = 0;         // initial draft vocab cap (0: full)
    size_t extra_vram_reserve = 0; // extra VRAM reserved for external drafter (e.g. DFlash-2)
};

class NemoChonk {
public:
    NemoChonk(const GGUFFile & f, const NemoChonkConfig & c, const NemoChonkOptions & o);
    ~NemoChonk();

    const NemoChonkConfig & cfg() const { return c_; }
    int n_vocab() const { return c_.n_vocab; }
    int n_ctx() const { return o_.n_ctx; }
    int n_past() const { return n_past_; }
    int pchunk() const { return T_; }
    hipStream_t stream() const { return st_; }

    // MTP head accessors (same contract as Qwen35 for SpecCtl / SuffixIndex / LookupCtl)
    int mtp_vocab = 0;         // reduced draft vocab per cycle (0: full)
    bool has_mtp() const { return mtp_on_; }
    int h_width() const { return c_.n_embd; }
    int mtp_nlog() const { return mtp_nlog_; }
    const float * h_n(int i) const { return h_n_.as<float>() + (size_t) i * c_.n_embd; }
    float * hpend() const { return hpend_.as<float>(); }
    float * hcat() const { return hcat_.as<float>(); }
    const float * mtp_h() const { return mtp_h_.as<float>(); }
    hipEvent_t prof_lm = nullptr;

    void reset();
    void set_n_past(int n) { n_past_ = n; }
    void seed_bench_depth(int depth); // Benchmark-only: populate KV/IDX with non-uniform values and set n_past_=depth
    void set_promote(bool on) { if (spill_) spill_->set_promote(on); }
    std::vector<StateRegion> state_regions() const;

    // Single-token decode (uses HIP Graph when eligible)
    const float * decode(int token);
    // Multi-token decode/verify (1..8 tokens) without committing recurrent state until commit(a)
    void forward_n(const int32_t * toks, int n);
    void commit(int a);
    void drop_n();
    const float * logits_n(int i) const { return logits_.as<float>() + (size_t) i * c_.n_vocab; }

    // Batched prefill (n tokens, committed in chunks of pchunk()). keep_mtp=true also populates blk.40 MTP KV cache.
    const float * prefill(const int32_t * toks, int n, float * all_logits = nullptr, bool keep_mtp = false);

    // Run blk.40 MTP head on n pairs (h_dev[i], toks[i]) at MTP KV positions pos0 .. pos0+n-1.
    // Saves last token's post-shared_head_norm state into mtp_h(). If run_lm, returns device draft logits [mtp_nlog()].
    const float * mtp(const float * h_dev, const int32_t * toks, int n, int pos0, bool run_lm);

    // DFlash-2 external block drafter hooks (post-block readout taps + target lm_head)
    void set_dflash_taps(const int * layers, int n_taps);
    void set_tap_enabled(bool on) { tap_active_ = on; }
    const float * tap_buf() const { return dtap_.as<float>(); }
    int tap_pos0() const { return tap_pos0_; }
    std::function<void(const float * taps_dev, int n, int pos0)> on_tap;
    void lm_head_raw(const float * h, const void * hq8, int rows, float * logits, int64_t ld, int n_vocab_out, hipStream_t st);

    void logits_to_host(float * out) const;
    void row_to_host(const float * row, float * out) const;
    void topk_to_host(int K, int32_t * ids, float * vals);
    void topk_rows(const float * logits_dev, int stride, int n_rows, int K, int32_t * ids, float * vals, int n_lim = 0);

    static constexpr int NMAX = 8;

private:
    struct Layer {
        bool recr = false;
        bool has_ffn = false;
        bool has_moe = false;
        int  ff = 0;
        // Recurrent GDP state (recr == true)
        DevBuf ssm;       // [H][dv][dk] fp32 (768 KiB)
        DevBuf conv;      // [conv_dim][3] fp32 (202 KiB)
        DevBuf ssm_bak;   // snapshot before forward_n (for fast commit/drop_n)
        DevBuf conv_bak;
        DevBuf gdp_fwd_bak; // saved pre-conv [NMAX]*(dq+dk+dv+H+3*H) fp32 (544 KiB/layer -> 0.4 ms partial commit!)
        // Sparse MQA Q8_0 split KV + INT8 Lightning Indexer K cache (recr == false; saves 1.49 GB @ 300K + 2x sdot4 speed!)
        DevBuf kv_kq;     // [n_ctx][head_dim] int8
        DevBuf kv_ks;     // [n_ctx][head_dim/32] fp16
        DevBuf kv_vq;     // [n_ctx][head_dim] int8
        DevBuf kv_vs;     // [n_ctx][head_dim/32] fp16
        DevBuf idx_kq;    // [n_ctx][idx_dim] int8
        DevBuf idx_ks;    // [n_ctx] fp32
    };

    void run_body(int nt, int pbase, bool run_lm, bool all_log);
    void layer_gdp(int il, int nt);
    void layer_mqa_impl(int il, int nt, int pbase, const Weights & W, Layer & l);
    void layer_mqa(int il, int nt, int pbase) { layer_mqa_impl(il, nt, pbase, w_, L_[il]); }
    void layer_dense_ffn(int il, int nt);
    void layer_moe_impl(int il, int nt, const Weights & W, int ff);
    void layer_moe(int il, int nt) { layer_moe_impl(il, nt, w_, L_[il].ff); }
    void mtp_step(const float * h_dev, int n, int pos0, bool run_lm);

    void mv_w(const Weights & W, const std::string & name, const float * x_f32, const void * x_q8, int64_t K, float * out, int64_t N, int nt);
    void mv(const std::string & name, const float * x_f32, const void * x_q8, int64_t K, float * out, int64_t N, int nt) {
        mv_w(w_, name, x_f32, x_q8, K, out, N, nt);
    }
    const DevMat & M(const std::string & n) const { return w_.mat(n); }
    const float * V(const std::string & n) const { return w_.vec(n); }

    const GGUFFile & f_;
    NemoChonkConfig c_;
    NemoChonkOptions o_;
    Weights w_;
    std::shared_ptr<SpillMoe> spill_;
    const TensorInfo * emb_ = nullptr;
    hipStream_t st_ = nullptr;
    std::unique_ptr<Gemm> gemm_;

    int T_ = 1536;
    int n_past_ = 0;
    int last_n_ = 0;
    bool saving_fwd_ = false;
    std::vector<int32_t> fwd_toks_;
    std::vector<Layer> L_;

    // MTP blk.40 state (allocated only when mtp_on_ == true)
    bool mtp_on_ = false;
    int mtp_nlog_ = 0;
    int mtp_ff_ = 4096;
    int mtp_chunk_ = 512;
    GGUFFile f_mtp_;
    Weights w_mtp_;
    Layer mtp_layer_;
    DevBuf h_n_, hpend_, hcat_, mtp_h_, mtp_hin_, mtp_x_, mtp_eh_, mtp_eh_q_, mtp_h_pf_, mtp_log_;
    DGraphs dg_mtp_;

    // Device scratch
    DevBuf streams_;           // [T_][3][E] fp32
    DevBuf xn_, xshort_;       // [T_][E] fp32
    DevBuf xq_, xshort_q_;     // [T_] q8_1(E)
    DevBuf t_out_;             // [T_][E] fp32
    DevBuf q_buf_, k_buf_, v_buf_;     // GDP/MQA pre-conv projections
    DevBuf qc_buf_, kc_buf_, vc_buf_;  // GDP post-conv+SiLU projections
    DevBuf gate_buf_, alpha_buf_, beta_buf_;
    DevBuf gdp_out_, oq_;      // [T_][1536] fp32, [T_] q8_1(max(1536, 4096))
    DevBuf ao_, apart_;        // MQA output [T_][4096], split-K partials
    DevBuf idx_xn_, idx_q_, idx_k_tmp_, idx_w_, idx_scores_, idx_sel_;
    DevBuf idx_qq_, idx_qws_, idx_scores16_;  // INT8 sdot4 fused indexer + 16-bit bf16 scores (300K-ready!)
    DevBuf kv_dense_k16_, kv_dense_v16_;      // [2048][256] fp16 unpack scratch for dense MQA prefill (ctx <= 2048, 2 MB total)
    DevBuf ffn_h_, ffn_hq_;    // Dense FFN / Shared Expert hidden [T_][max_ff], q8_1
    DevBuf mlog_, mids_, mwts_;// MoE router logits, top-K ids & weights
    DevBuf lat_in_, lat_iq_, lat_out_, lat_nq_;
    DevBuf mhq_, mdn_, sh_out_;
    DevBuf logits_, tkv_, tki_;
    DevBuf dpos_;              // device [pos] for HIP Graph decode

    // DFlash-2 tap extraction state (allocated only when set_dflash_taps is called)
    bool tap_en_ = false;
    bool tap_active_ = false;
    int tap_n_ = 0;
    int tap_layers_[8] = {};
    int tap_pos0_ = 0;
    DevBuf dtap_;              // [max(T_, NMAX)][tap_n_ * E] fp32

    std::vector<float> hrow_;
    float * pin_emb_ = nullptr;
    int pin_emb_cap_ = 0;
    float * tk_host_ = nullptr;
    float * tk_mapped_ = nullptr;
    DGraphs dg_;
    const int * gpos_dev_ = nullptr;
    int gpos_nch_ = 0;
    int gpos_kv_stride_ = 0;

    // Optional G9_NEMO_PROF=1 phase timing (15 buckets: 0..10 main + 11..14 mqa_attn breakdown)
    bool prof_ = false;
    double prof_ms_[15] = {};
    int prof_steps_ = 0;
    hipEvent_t pev_a_ = nullptr, pev_b_ = nullptr;
    void prof_mark_start();
    void prof_mark_end(int bucket);
};

} // namespace g9
