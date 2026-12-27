// Clean-room hybrid GPU/CPU MoE offloading engine (SpillMoe):
//   - Hot experts live in MI50 HBM2 in compact v4 layout (G9_R4=0, 0% VRAM expansion).
//   - Cold experts live in regular pageable host RAM in raw GGUF row layout (0 bytes GTT, 0 page faults).
//   - Decode/verify (nt <= 8): HIP-Graph-safe GPU<->CPU coherent doorbell (SpillMailbox) overlaps GPU hot experts
//     + shared expert with multi-threaded x86 AVX2/AVX-VNNI ggml vec_dot on cold experts, with safety timeout.
//   - Inter-step promotion (G9_EXP_PROMOTE): updates fixed-address slot_table_dev between steps without graph re-capture.
//   - Prefill (nt > 8): hot experts run directly on GPU Mmqk; cold experts stream via double-buffered PCIe Gen4 DMA
//     staging ring + GPU k_v4_pack_batch + GPU Mmqk.
#pragma once
#include <hip/hip_runtime.h>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "device.h"
#include "moe_iq.h"
#include "mv.h"
#include "repack.h"

namespace g9 {

constexpr int SPILL_MAX_NT  = 8;
constexpr int SPILL_MAX_K   = 16;
constexpr int SPILL_MAX_DIM = 4096;

// Coherent mapped host memory shared between GPU kernels (k_spill_ring / k_spill_merge) and CPU worker pool.
struct alignas(64) SpillMailbox {
    int32_t layer_id;
    int32_t nt;
    int32_t k_dim;
    int32_t n_cold;
    int32_t cold_tok[SPILL_MAX_NT * SPILL_MAX_K];
    int32_t cold_ids[SPILL_MAX_NT * SPILL_MAX_K];
    float   cold_wts[SPILL_MAX_NT * SPILL_MAX_K];
    alignas(64) float x_in[SPILL_MAX_NT * SPILL_MAX_DIM];

    alignas(64) uint64_t ring_ticket;       // incremented by GPU k_spill_ring (release, system scope)
    alignas(64) uint64_t done_ticket;       // written by CPU coordinator (release) after out_host is ready
    alignas(64) uint32_t gpu_timeout_flag;  // set by GPU k_spill_merge if safety timeout trips

    alignas(64) float out_host[SPILL_MAX_NT * SPILL_MAX_DIM];
};

struct SpillLayerSpec {
    int layer_id = 0;
    int n_expert = 0;
    int n_hbm    = 0;        // 0..n_expert experts placed in HBM2
    int K_in     = 0;        // input/output hidden dim (2048 Qwen4, 768 NemoChonk)
    int N_ff     = 0;        // expert intermediate dim (512 Qwen4, 4096 NemoChonk)
    bool gated   = false;    // true: SwiGLU (gate+up+down), false: ReLU2 (+ clamp) (up+down)
    float clamp  = 0.0f;     // >0: clamp * tanhf(relu(x)^2 / clamp)
    ggml_type type_up   = GGML_TYPE_COUNT;
    ggml_type type_gate = GGML_TYPE_COUNT;
    ggml_type type_down = GGML_TYPE_COUNT;
    // Raw GGUF pointers (n_expert * N_out rows each). Cold experts are copied into aligned host RAM at add_layer().
    const uint8_t * raw_up   = nullptr;
    const uint8_t * raw_gate = nullptr;
    const uint8_t * raw_down = nullptr;
    // Optional initial frequency ranking (size n_expert, higher = hotter); if empty, experts 0..n_hbm-1 go to HBM2.
    std::vector<uint64_t> init_counts;
};

struct SpillStats {
    uint64_t decode_calls     = 0;
    uint64_t decode_rings     = 0;   // calls with n_cold > 0
    uint64_t hot_expert_hits  = 0;
    uint64_t cold_expert_runs = 0;
    uint64_t promotions       = 0;
    uint64_t timeouts         = 0;
    double   cpu_compute_ms   = 0.0;
    uint64_t prefill_calls    = 0;
    uint64_t prefill_dma_bytes = 0;
    double   prefill_dma_ms   = 0.0;
};

// GPU kernel entry points implemented in src/kernels/spill_ring.hip
void launch_spill_ring(SpillMailbox * box_dev, uint64_t * expected_ticket_dev, int * has_cold_dev,
                       const int * slot_table_dev, uint32_t * hit_counts_dev,
                       const int * ids_dev, const float * wts_dev, const float * x_fp32_dev,
                       int layer_id, int nt, int top_k, int k_dim, hipStream_t s);

void launch_spill_merge(SpillMailbox * box_dev, const uint64_t * expected_ticket_dev, const int * has_cold_dev,
                        float * out_dev, int64_t out_stride, int nt, int k_dim,
                        int overwrite_out, uint64_t max_spin_iters, hipStream_t s);

void launch_v4_pack_batch(const V4Layout & L, int n_mat_batch, const uint8_t * raw_dev, uint8_t * v4_dev, hipStream_t s);
void launch_v4_unpack_batch(const V4Layout & L, int n_mat_batch, const uint8_t * v4_dev, uint8_t * raw_dev, hipStream_t s);

void launch_spill_pf_act_q8(const float * up_dev, const float * gate_dev, int n_rows, int N_ff,
                            bool gated, float clamp, void * hq_dev, hipStream_t s);

void launch_spill_pf_rows(const void * x_q8_dev, const int * row_to_tok_dev, int n_rows, int n_words_per_row,
                          void * y_gathered_dev, hipStream_t s);

void launch_spill_pf_scatter(const float * down_dev, const int * slot_to_row_dev, const float * wts_dev,
                             int nt, int top_k, int K_in, float * out_dev, int64_t out_stride,
                             bool add_to_out, hipStream_t s);

class SpillMoe {
public:
    explicit SpillMoe(int n_threads = 0);
    ~SpillMoe();

    SpillMoe(const SpillMoe &) = delete;
    SpillMoe & operator=(const SpillMoe &) = delete;

    // Register and load one MoE layer (packs n_hbm experts to HBM2, copies n_expert-n_hbm cold experts to host RAM).
    void add_layer(const SpillLayerSpec & spec);

    bool has_layer(int il) const;
    int  n_layers() const { return (int) layers_.size(); }
    int  layer_hbm_count(int il) const;
    int  layer_n_expert(int il) const;
    size_t total_vram_bytes() const { return total_vram_bytes_; }
    size_t total_ram_bytes()  const { return total_ram_bytes_; }

    // Warm-start frequency profiles (G9_EXP_PROFILE)
    bool load_profile(const std::string & path, std::vector<std::vector<uint64_t>> & out_counts) const;
    bool save_profile(const std::string & path) const;

    // ---- Decode / Verify (nt <= SPILL_MAX_NT, 100% HIP-Graph safe) ----
    // Split into 3 calls so caller can overlap GPU shared expert between run_hot_gpu() and merge().
    void ring(int il, const int * ids_dev, const float * wts_dev, const float * x_fp32_dev,
              int nt, int top_k, hipStream_t s);

    void run_hot_gpu(int il, const int * ids_dev, const float * wts_dev,
                     const void * y_q8_dev, int64_t y_stride_blocks,
                     void * hq_scratch_dev, float * down_scratch_dev,
                     float * out_dev, int64_t out_stride,
                     int nt, int top_k, bool add_to_out, hipStream_t s);

    void merge(int il, float * out_dev, int64_t out_stride, int nt, bool add_to_out, hipStream_t s);

    // Convenience: ring -> run_hot_gpu -> merge
    void decode_layer(int il, const int * ids_dev, const float * wts_dev,
                      const float * x_fp32_dev, const void * y_q8_dev, int64_t y_stride_blocks,
                      void * hq_scratch_dev, float * down_scratch_dev,
                      float * out_dev, int64_t out_stride,
                      int nt, int top_k, bool add_to_out, hipStream_t s);

    // Call OUTSIDE HIP Graph after a decode step finishes on stream `s` (checks timeout + periodic LFU promotion).
    void step_done(hipStream_t s);

    // Explicitly run one promotion pass on all layers (call when stream is idle).
    void promote_all(hipStream_t s);
    // Warm-cache promotion right after prefill using accumulated prompt expert counts (zero disk I/O via GPU pack/unpack).
    void post_prefill_promote(hipStream_t s, int max_per_layer = -1);
    void set_promote(bool on) { promote_on_ = on; }

    // ---- Prefill (nt > 8, PrefillSpan PCIe Gen4 triple-buffered DMA + GPU Mmqk) ----
    // Optional async ids D2H kick right after router so GPU executes shared expert while CPU builds prefill items!
    void prefill_kick_ids(const int * ids_dev, int nz, hipStream_t s);
    void prefill_layer(int il, const int * ids_dev, const float * wts_dev,
                       const void * x_q8_dev, int nt, int top_k,
                       float * out_dev, int64_t out_stride, bool add_to_out, hipStream_t s,
                       bool ids_kicked = false);

    SpillStats stats() const;
    void print_stats() const;

private:
    struct ColdBuf {
        uint8_t * ptr = nullptr;
        size_t bytes = 0;
        ColdBuf() = default;
        ~ColdBuf();
        ColdBuf(const ColdBuf &) = delete;
        ColdBuf & operator=(const ColdBuf &) = delete;
        ColdBuf(ColdBuf && o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; o.bytes = 0; }
        ColdBuf & operator=(ColdBuf && o) noexcept;
        void alloc(size_t n);
    };

    struct Layer {
        bool valid = false;
        SpillLayerSpec spec;
        V4Layout Lu, Lg, Ld;            // HBM2 v4 layouts (n_mat = n_hbm)
        V4Layout Lu1, Lg1, Ld1;         // single-expert v4 layouts (n_mat = 1)
        size_t raw_up_bytes   = 0;      // raw GGUF bytes per expert
        size_t raw_gate_bytes = 0;
        size_t raw_down_bytes = 0;
        size_t raw_exp_bytes  = 0;      // sum of up + gate + down per expert

        DevBuf hbm_up, hbm_gate, hbm_down;
        DevMat W_up, W_gate, W_down;

        DevBuf slot_table_dev;          // [n_expert] int32: >=0 HBM2 slot, -1 cold CPU
        DevBuf hit_counts_dev;          // [n_expert] uint32: per-expert router hit counter
        std::vector<int32_t> slot_h;    // host mirror of slot_table_dev
        std::vector<int32_t> hbm_owner; // [n_hbm] expert id currently in HBM2 slot s
        std::vector<int32_t> cpu_slot;  // [n_expert] >=0 cold slot index, -1 if in HBM2
        std::vector<uint64_t> counts_h; // cumulative frequency counts

        ColdBuf cold_ram;               // contiguous 64B-aligned regular host RAM for (n_expert - n_hbm) cold experts
    };

    void start_workers(int n_threads);
    void stop_workers();
    void init_cpu_affinity();
    void pin_worker_thread(int tid) const;
    void coordinator_loop();
    void worker_loop(int tid);
    void execute_cold_job(int tid, int n_workers);
    void execute_copy_job(int tid, int n_workers);
    void parallel_copy_cold(const uint8_t * cold_base, size_t raw_exp_bytes, size_t raw_off,
                            size_t mat_bytes, const int32_t * cpu_slot, const int * exp_ids,
                            int cnt_b, uint8_t * dst_pin);
    void ensure_stage_bytes(size_t max_stage_bytes);
    void promote_layer_gpu(Layer & L, const std::vector<std::pair<int, int>> & swaps, hipStream_t s);
    void ensure_prefill_scratch(size_t max_rows, int K_in, int N_ff, bool gated, size_t max_stage_bytes, size_t max_items_ints);

    std::vector<Layer> layers_;
    size_t total_vram_bytes_ = 0;
    size_t total_ram_bytes_  = 0;

    // Coherent mailbox (host pointer + device mapped pointer)
    SpillMailbox * box_host_ = nullptr;
    SpillMailbox * box_dev_  = nullptr;
    DevBuf expected_ticket_dev_;   // 8 bytes on GPU
    DevBuf has_cold_dev_;          // 4 bytes on GPU
    DevBuf moe_dedup_dev_;         // fixed 5.1 KiB HIP-Graph-safe multi-column expert dedup table
    bool   moe_dedup_on_ = false;  // opt-in via G9_MOE_DEDUP=1 (SCR=0 version TBD)

    // Worker thread pool (with P-core affinity on hybrid CPUs)
    int n_threads_ = 8;
    int pin_mode_  = 1;            // 0: off, 1: 1-to-1 physical-first P-core pinning, 2: P-core pool mask
    std::vector<int> pin_cpus_;    // ranked allowed CPUs (physical P-cores -> HT P-cores -> E-cores)
    std::vector<int> pcore_cpus_;  // subset of allowed CPUs running at >= 90% max freq
    alignas(64) std::atomic<bool> coord_stop_{false};
    alignas(64) std::atomic<bool> stop_{false};
    std::thread coord_thread_;
    std::vector<std::thread> workers_;

    // Cache-line-isolated lock-free spin/park job dispatch + dynamic work-stealing
    std::mutex job_mtx_;
    std::condition_variable job_cv_;
    alignas(64) std::atomic<uint64_t> job_gen_{0};
    alignas(64) std::atomic<int> sleeping_workers_{0};
    alignas(64) std::atomic<int> job_kind_{0};        // 0: decode cold job, 1: prefill staging memcpy
    alignas(64) std::atomic<int> next_task1_{0};
    alignas(64) std::atomic<int> phase1_done_{0};
    alignas(64) std::atomic<int> next_task2_{0};
    alignas(64) std::atomic<int> phase2_done_{0};
    alignas(64) std::atomic<int> next_task3_{0};
    alignas(64) std::atomic<int> workers_done_{0};

    // Host->coordinator copy-job handoff (used during PrefillSpan only, never concurrent with decode)
    alignas(64) std::atomic<uint64_t> copy_req_{0};
    alignas(64) std::atomic<uint64_t> copy_done_{0};
    const uint8_t * copy_cold_base_ = nullptr;
    size_t copy_raw_exp_bytes_ = 0;
    size_t copy_raw_off_ = 0;
    size_t copy_mat_bytes_ = 0;
    const int32_t * copy_cpu_slot_ = nullptr;
    const int * copy_exp_ids_ = nullptr;
    int copy_cnt_ = 0;
    uint8_t * copy_dst_pin_ = nullptr;

    // Current decode job metadata (written by coordinator before job_gen_ release)
    int cur_layer_ = 0;
    int cur_nt_ = 0;
    int cur_n_cold_ = 0;
    int cur_n_tok_active_ = 0;
    int cur_tok_map_[SPILL_MAX_NT] = {};     // compact index -> token id
    int cur_tok_rev_[SPILL_MAX_NT] = {};     // token id -> compact index
    int cur_tok_cold_n_[SPILL_MAX_NT] = {};  // compact tok -> count of cold experts
    int cur_tok_cold_idx_[SPILL_MAX_NT][SPILL_MAX_K] = {}; // compact tok -> cold indices (strict increasing)

    // CPU scratch buffers (preallocated once for max dim across layers)
    std::vector<uint8_t> cpu_q_in_;          // [SPILL_MAX_NT][max_q_in_bytes]
    std::vector<float>   cpu_h_buf_;         // [SPILL_MAX_NT * SPILL_MAX_K][max_N_ff]
    std::vector<uint8_t> cpu_q_h_;           // [SPILL_MAX_NT * SPILL_MAX_K][max_q_h_bytes]
    size_t max_q_in_bytes_ = 0;
    size_t max_q_h_bytes_  = 0;
    int    max_N_ff_       = 0;
    int    max_K_in_       = 0;

    // Promotion settings & scratch
    bool promote_on_ = true;
    int  promote_every_ = 128;
    int  promote_max_per_layer_ = 1;
    uint64_t step_counter_ = 0;
    uint64_t max_spin_iters_ = 50000000ULL;
    std::vector<uint8_t> promo_pack_buf_;

    // PrefillSpan PCIe Gen4 triple-buffered DMA staging + GPU prefill scratch
    static constexpr int PF_RING = 3;
    hipStream_t dma_stream_ = nullptr;
    hipEvent_t  dma_ev_[PF_RING] = {nullptr, nullptr, nullptr};
    hipEvent_t  comp_ev_[PF_RING] = {nullptr, nullptr, nullptr};
    hipEvent_t  ev_ids_ready_ = nullptr, ev_ids_d2h_ = nullptr;
    uint8_t *   stage_pin_[PF_RING] = {nullptr, nullptr, nullptr};
    size_t      stage_pin_bytes_ = 0;
    int *       pf_items_pin_ = nullptr;
    size_t      pf_items_pin_cap_ = 0;
    int *       pf_ids_pin_ = nullptr;
    size_t      pf_ids_pin_cap_ = 0;
    int *       pf_row_tok_pin_ = nullptr;
    size_t      pf_row_tok_pin_cap_ = 0;
    int *       pf_slot_row_pin_ = nullptr;
    size_t      pf_slot_row_pin_cap_ = 0;
    DevBuf      stage_raw_dev_[PF_RING];
    DevBuf      stage_v4_dev_[PF_RING];
    DevBuf      pf_row_tok_dev_, pf_slot_row_dev_, pf_items_dev_;
    DevBuf      pf_yq_dev_, pf_up_dev_, pf_gate_dev_, pf_hq_dev_, pf_down_dev_;

    // Atomic stats
    std::atomic<uint64_t> st_decode_calls_{0};
    std::atomic<uint64_t> st_decode_rings_{0};
    std::atomic<uint64_t> st_hot_hits_{0};
    std::atomic<uint64_t> st_cold_runs_{0};
    std::atomic<uint64_t> st_promotions_{0};
    std::atomic<uint64_t> st_timeouts_{0};
    std::atomic<uint64_t> st_cpu_us_{0};
    std::atomic<uint64_t> st_prefill_calls_{0};
    std::atomic<uint64_t> st_prefill_dma_bytes_{0};
    std::atomic<uint64_t> st_prefill_dma_us_{0};
};

} // namespace g9
