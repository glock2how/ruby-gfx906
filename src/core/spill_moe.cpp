// Clean-room hybrid GPU/CPU MoE offloading engine (SpillMoe).
// Cold experts stay in regular pageable host RAM (0 GTT) and compute via ggml's native x86 AVX2/AVX-VNNI vec_dot.
// Prefill streams cold experts over PCIe Gen4 via double-buffered staging + GPU k_v4_pack_batch + GPU Mmqk.
#include "spill_moe.h"
#include "mmq_iq.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#include <numeric>
#include <map>
#include <stdexcept>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
static inline void cpu_relax() { _mm_pause(); }
#else
static inline void cpu_relax() { std::this_thread::yield(); }
#endif

namespace g9 {

// Run before main() / before libomp initializes its first parallel team so v4_pack() never leaves 16 spinning
// OpenMP threads competing with SpillMoe's low-latency decode worker pool.
__attribute__((constructor)) static void spill_silence_omp_spin() {
    setenv("KMP_BLOCKTIME", "0", 0);
    setenv("OMP_WAIT_POLICY", "PASSIVE", 0);
}

SpillMoe::ColdBuf::~ColdBuf() {
    if (ptr) free(ptr);
}

SpillMoe::ColdBuf & SpillMoe::ColdBuf::operator=(ColdBuf && o) noexcept {
    if (this != &o) {
        if (ptr) free(ptr);
        ptr = o.ptr;
        bytes = o.bytes;
        o.ptr = nullptr;
        o.bytes = 0;
    }
    return *this;
}

void SpillMoe::ColdBuf::alloc(size_t n) {
    if (ptr) { free(ptr); ptr = nullptr; bytes = 0; }
    if (n == 0) return;
    const size_t aligned_n = (n + 63u) & ~(size_t) 63u;
    void * p = nullptr;
    if (posix_memalign(&p, 64, aligned_n) != 0 || !p)
        throw std::runtime_error("SpillMoe: failed to allocate " + std::to_string(aligned_n) + " bytes host RAM");
    ptr = (uint8_t *) p;
    bytes = aligned_n;
}

SpillMoe::SpillMoe(int n_threads) {
    // Prevent LLVM libomp / GNU libgomp (used by v4_pack at load/promotion) from keeping 16 busy-spinning
    // threads alive for 200 ms and preempting SpillMoe's low-latency decode worker pool!
    setenv("KMP_BLOCKTIME", "0", 0);
    setenv("OMP_WAIT_POLICY", "PASSIVE", 0);
    if (auto fn = (void (*)(int)) dlsym(RTLD_DEFAULT, "kmp_set_blocktime")) fn(0);

    ggml_cpu_init();
    const int hw = (int) std::thread::hardware_concurrency();
    int env_t = getenv("G9_SPILL_THREADS") ? atoi(getenv("G9_SPILL_THREADS")) : 0;
    if (env_t > 0) n_threads_ = env_t;
    else if (n_threads > 0) n_threads_ = n_threads;
    else n_threads_ = std::max(2, std::min(8, hw >= 8 ? hw / 2 : hw));

    if (const char * p = getenv("G9_EXP_PROMOTE")) promote_on_ = atoi(p) != 0;
    if (const char * p = getenv("G9_EXP_PROMOTE_EVERY")) promote_every_ = std::max(1, atoi(p));
    if (const char * p = getenv("G9_MOE_DEDUP")) moe_dedup_on_ = atoi(p) != 0;
    if (const char * p = getenv("G9_SPILL_PIN")) pin_mode_ = atoi(p);
    if (const char * p = getenv("G9_SPILL_TIMEOUT_MS")) {
        const long ms = atol(p);
        if (ms > 0) max_spin_iters_ = (uint64_t) ms * 10000ULL;
    }

    // Allocate coherent mapped GPU<->CPU mailbox (~260 KiB pinned, zero GTT pressure)
    G9_CK(hipHostMalloc((void **) &box_host_, sizeof(SpillMailbox), hipHostMallocMapped | hipHostMallocCoherent));
    memset(box_host_, 0, sizeof(SpillMailbox));
    G9_CK(hipHostGetDevicePointer((void **) &box_dev_, box_host_, 0));

    expected_ticket_dev_.alloc(sizeof(uint64_t));
    has_cold_dev_.alloc(sizeof(int));
    moe_dedup_dev_.alloc(sizeof(MoeIqDedup));
    G9_CK(hipMemset(expected_ticket_dev_.p, 0, sizeof(uint64_t)));
    G9_CK(hipMemset(has_cold_dev_.p, 0, sizeof(int)));
    G9_CK(hipMemset(moe_dedup_dev_.p, 0, sizeof(MoeIqDedup)));

    G9_CK(hipStreamCreateWithFlags(&dma_stream_, hipStreamNonBlocking));
    for (int i = 0; i < PF_RING; ++i) {
        G9_CK(hipEventCreateWithFlags(&dma_ev_[i], hipEventDisableTiming));
        G9_CK(hipEventCreateWithFlags(&comp_ev_[i], hipEventDisableTiming));
    }
    G9_CK(hipEventCreateWithFlags(&ev_ids_ready_, hipEventDisableTiming));
    G9_CK(hipEventCreateWithFlags(&ev_ids_d2h_, hipEventDisableTiming));

    init_cpu_affinity();
    start_workers(n_threads_);
}

SpillMoe::~SpillMoe() {
    stop_workers();
    if (dma_stream_) (void) hipStreamSynchronize(dma_stream_);
    if (pf_items_pin_) { (void) hipHostFree(pf_items_pin_); pf_items_pin_ = nullptr; }
    if (pf_ids_pin_) { (void) hipHostFree(pf_ids_pin_); pf_ids_pin_ = nullptr; }
    if (pf_row_tok_pin_) { (void) hipHostFree(pf_row_tok_pin_); pf_row_tok_pin_ = nullptr; }
    if (pf_slot_row_pin_) { (void) hipHostFree(pf_slot_row_pin_); pf_slot_row_pin_ = nullptr; }
    if (ev_ids_ready_) { (void) hipEventDestroy(ev_ids_ready_); ev_ids_ready_ = nullptr; }
    if (ev_ids_d2h_) { (void) hipEventDestroy(ev_ids_d2h_); ev_ids_d2h_ = nullptr; }
    for (int i = 0; i < PF_RING; ++i) {
        if (stage_pin_[i]) { (void) hipHostFree(stage_pin_[i]); stage_pin_[i] = nullptr; }
        if (dma_ev_[i]) { (void) hipEventDestroy(dma_ev_[i]); dma_ev_[i] = nullptr; }
        if (comp_ev_[i]) { (void) hipEventDestroy(comp_ev_[i]); comp_ev_[i] = nullptr; }
    }
    if (dma_stream_) { (void) hipStreamDestroy(dma_stream_); dma_stream_ = nullptr; }
    if (box_host_) { (void) hipHostFree(box_host_); box_host_ = nullptr; box_dev_ = nullptr; }
}

static long read_sysfs_long(const char * path, long fallback) {
    FILE * f = fopen(path, "r");
    if (!f) return fallback;
    long v = fallback;
    if (fscanf(f, "%ld", &v) != 1) v = fallback;
    fclose(f);
    return v;
}

void SpillMoe::init_cpu_affinity() {
    pin_cpus_.clear();
    pcore_cpus_.clear();
    if (pin_mode_ <= 0) return;

    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return;

    struct CpuInfo {
        int cpu = 0;
        long max_freq = 0;
        int pkg = 0;
        int core = 0;
        int sib_rank = 0;
    };
    std::vector<CpuInfo> infos;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &allowed)) continue;
        char buf[160];
        CpuInfo ci;
        ci.cpu = c;
        snprintf(buf, sizeof(buf), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
        ci.max_freq = read_sysfs_long(buf, 0);
        snprintf(buf, sizeof(buf), "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", c);
        ci.pkg = (int) read_sysfs_long(buf, 0);
        snprintf(buf, sizeof(buf), "/sys/devices/system/cpu/cpu%d/topology/core_id", c);
        ci.core = (int) read_sysfs_long(buf, c);
        infos.push_back(ci);
    }
    if ((int) infos.size() <= n_threads_) {
        // Never pin all allowed CPUs so main/HIP driver threads can never be starved by spinning workers.
        return;
    }

    long top_freq = 0;
    for (const auto & ci : infos) top_freq = std::max(top_freq, ci.max_freq);

    // Assign sibling rank per (pkg, core): 0 = primary physical thread, 1+ = SMT sibling
    std::map<std::pair<int, int>, int> seen;
    for (auto & ci : infos) {
        ci.sib_rank = seen[{ci.pkg, ci.core}]++;
    }

    auto is_pcore = [&](const CpuInfo & ci) {
        return top_freq <= 0 || (ci.max_freq * 100 >= top_freq * 90);
    };
    for (const auto & ci : infos) {
        if (is_pcore(ci)) pcore_cpus_.push_back(ci.cpu);
    }

    // Rank CPUs: physical P-cores first, then P-core HT siblings, then E-cores (avoids slow E-core barrier stragglers!)
    std::sort(infos.begin(), infos.end(), [&](const CpuInfo & a, const CpuInfo & b) {
        const bool pa = is_pcore(a), pb = is_pcore(b);
        if (pa != pb) return pa > pb;
        if (a.sib_rank != b.sib_rank) return a.sib_rank < b.sib_rank;
        if (a.max_freq != b.max_freq) return a.max_freq > b.max_freq;
        return a.cpu < b.cpu;
    });
    for (const auto & ci : infos) pin_cpus_.push_back(ci.cpu);
}

void SpillMoe::pin_worker_thread(int tid) const {
    if (pin_mode_ <= 0 || pin_cpus_.empty()) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (pin_mode_ == 2 && (int) pcore_cpus_.size() > n_threads_) {
        for (int c : pcore_cpus_) CPU_SET(c, &set);
    } else if (tid >= 0 && tid < (int) pin_cpus_.size()) {
        CPU_SET(pin_cpus_[tid], &set);
    } else {
        return;
    }
    (void) pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

void SpillMoe::start_workers(int n_threads) {
    coord_stop_.store(false, std::memory_order_release);
    stop_.store(false, std::memory_order_release);
    workers_.reserve((size_t) std::max(0, n_threads - 1));
    for (int tid = 1; tid < n_threads; ++tid) {
        workers_.emplace_back(&SpillMoe::worker_loop, this, tid);
    }
    coord_thread_ = std::thread(&SpillMoe::coordinator_loop, this);
}

void SpillMoe::stop_workers() {
    if (coord_stop_.exchange(true, std::memory_order_acq_rel)) return;
    // Join coordinator FIRST while workers are still alive so coordinator can never hang waiting on workers_done_.
    if (coord_thread_.joinable()) coord_thread_.join();
    stop_.store(true, std::memory_order_release);
    job_gen_.fetch_add(1, std::memory_order_seq_cst);
    {
        std::lock_guard<std::mutex> lk(job_mtx_);
        job_cv_.notify_all();
    }
    for (auto & t : workers_) if (t.joinable()) t.join();
    workers_.clear();
}

void SpillMoe::add_layer(const SpillLayerSpec & spec) {
    if (spec.layer_id < 0 || spec.n_expert < 1 || spec.n_hbm < 0 || spec.n_hbm > spec.n_expert)
        throw std::runtime_error("SpillMoe: invalid layer spec");
    if (spec.K_in > SPILL_MAX_DIM)
        throw std::runtime_error("SpillMoe: K_in exceeds SPILL_MAX_DIM");
    if ((int) layers_.size() <= spec.layer_id) layers_.resize((size_t) spec.layer_id + 1);
    Layer & L = layers_[spec.layer_id];
    L.valid = true;
    L.spec = spec;

    L.Lu1 = v4_layout(spec.type_up, spec.K_in, spec.N_ff, 1);
    L.Ld1 = v4_layout(spec.type_down, spec.N_ff, spec.K_in, 1);
    if (spec.gated) L.Lg1 = v4_layout(spec.type_gate, spec.K_in, spec.N_ff, 1);

    L.raw_up_bytes   = ggml_row_size(spec.type_up, spec.K_in) * (size_t) spec.N_ff;
    L.raw_gate_bytes = spec.gated ? ggml_row_size(spec.type_gate, spec.K_in) * (size_t) spec.N_ff : 0;
    L.raw_down_bytes = ggml_row_size(spec.type_down, spec.N_ff) * (size_t) spec.K_in;
    L.raw_exp_bytes  = L.raw_up_bytes + L.raw_gate_bytes + L.raw_down_bytes;

    // Ensure CPU scratch buffers are big enough for this layer
    const auto * tr_u = ggml_get_type_traits_cpu(spec.type_up);
    const auto * tr_d = ggml_get_type_traits_cpu(spec.type_down);
    if (!tr_u || !tr_u->vec_dot || !tr_d || !tr_d->vec_dot)
        throw std::runtime_error("SpillMoe: ggml CPU vec_dot missing for layer quant type");
    if (spec.gated) {
        const auto * tr_g = ggml_get_type_traits_cpu(spec.type_gate);
        if (!tr_g || !tr_g->vec_dot || tr_g->vec_dot_type != tr_u->vec_dot_type)
            throw std::runtime_error("SpillMoe: incompatible gate/up CPU vec_dot_type");
    }
    const size_t q_in_b = ggml_row_size(tr_u->vec_dot_type, spec.K_in);
    const size_t q_h_b  = ggml_row_size(tr_d->vec_dot_type, spec.N_ff);
    max_q_in_bytes_ = std::max(max_q_in_bytes_, (q_in_b + 63u) & ~(size_t) 63u);
    max_q_h_bytes_  = std::max(max_q_h_bytes_,  (q_h_b  + 63u) & ~(size_t) 63u);
    max_N_ff_ = std::max(max_N_ff_, spec.N_ff);
    max_K_in_ = std::max(max_K_in_, spec.K_in);
    cpu_q_in_.resize((size_t) SPILL_MAX_NT * max_q_in_bytes_);
    cpu_h_buf_.resize((size_t) SPILL_MAX_NT * SPILL_MAX_K * (size_t) max_N_ff_);
    cpu_q_h_.resize((size_t) SPILL_MAX_NT * SPILL_MAX_K * max_q_h_bytes_);

    // Rank experts to decide initial hot (HBM2) vs cold (host RAM) placement
    std::vector<int> order(spec.n_expert);
    std::iota(order.begin(), order.end(), 0);
    L.counts_h.assign(spec.n_expert, 0);
    if ((int) spec.init_counts.size() == spec.n_expert) {
        L.counts_h = spec.init_counts;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return L.counts_h[a] > L.counts_h[b]; });
    }

    L.slot_h.assign(spec.n_expert, -1);
    L.cpu_slot.assign(spec.n_expert, -1);
    L.hbm_owner.assign(spec.n_hbm, -1);

    const int n_cold = spec.n_expert - spec.n_hbm;
    for (int s = 0; s < spec.n_hbm; ++s) {
        const int e = order[s];
        L.slot_h[e] = s;
        L.hbm_owner[s] = e;
    }
    for (int c = 0; c < n_cold; ++c) {
        const int e = order[spec.n_hbm + c];
        L.cpu_slot[e] = c;
    }

    // Allocate & pack HBM2 hot experts (compact v4, G9_R4=0)
    if (spec.n_hbm > 0) {
        L.Lu = v4_layout(spec.type_up, spec.K_in, spec.N_ff, spec.n_hbm);
        L.Ld = v4_layout(spec.type_down, spec.N_ff, spec.K_in, spec.n_hbm);
        L.hbm_up.alloc(L.Lu.bytes);
        L.hbm_down.alloc(L.Ld.bytes);
        total_vram_bytes_ += L.Lu.bytes + L.Ld.bytes;
        if (spec.gated) {
            L.Lg = v4_layout(spec.type_gate, spec.K_in, spec.N_ff, spec.n_hbm);
            L.hbm_gate.alloc(L.Lg.bytes);
            total_vram_bytes_ += L.Lg.bytes;
        }
        const size_t max_one = std::max({L.Lu1.mat_bytes, L.Ld1.mat_bytes, spec.gated ? L.Lg1.mat_bytes : (size_t) 0});
        std::vector<uint8_t> tmp(max_one);
        for (int s = 0; s < spec.n_hbm; ++s) {
            const int e = L.hbm_owner[s];
            v4_pack(L.Lu1, spec.raw_up + (size_t) e * L.raw_up_bytes, tmp.data());
            G9_CK(hipMemcpy(L.hbm_up.as<uint8_t>() + (size_t) s * L.Lu.mat_bytes, tmp.data(), L.Lu1.mat_bytes, hipMemcpyHostToDevice));
            if (spec.gated) {
                v4_pack(L.Lg1, spec.raw_gate + (size_t) e * L.raw_gate_bytes, tmp.data());
                G9_CK(hipMemcpy(L.hbm_gate.as<uint8_t>() + (size_t) s * L.Lg.mat_bytes, tmp.data(), L.Lg1.mat_bytes, hipMemcpyHostToDevice));
            }
            v4_pack(L.Ld1, spec.raw_down + (size_t) e * L.raw_down_bytes, tmp.data());
            G9_CK(hipMemcpy(L.hbm_down.as<uint8_t>() + (size_t) s * L.Ld.mat_bytes, tmp.data(), L.Ld1.mat_bytes, hipMemcpyHostToDevice));
        }
        L.W_up   = DevMat{L.Lu, L.hbm_up.as<uint8_t>()};
        L.W_down = DevMat{L.Ld, L.hbm_down.as<uint8_t>()};
        if (spec.gated) L.W_gate = DevMat{L.Lg, L.hbm_gate.as<uint8_t>()};
    }

    // Copy cold experts into contiguous 64-byte aligned regular host RAM (0 bytes GTT, zero page faults during decode).
    // Uses clean std::thread fanout instead of OpenMP so libgomp never leaves spinning zombie threads competing with SpillMoe.
    if (n_cold > 0) {
        const size_t total_cold = (size_t) n_cold * L.raw_exp_bytes;
        L.cold_ram.alloc(total_cold);
        total_ram_bytes_ += L.cold_ram.bytes;
        const int n_cp = std::min(std::max(1, n_threads_), n_cold);
        auto copy_range = [&](int c0, int c1) {
            for (int c = c0; c < c1; ++c) {
                const int e = order[spec.n_hbm + c];
                uint8_t * dst = L.cold_ram.ptr + (size_t) c * L.raw_exp_bytes;
                memcpy(dst, spec.raw_up + (size_t) e * L.raw_up_bytes, L.raw_up_bytes);
                if (spec.gated) memcpy(dst + L.raw_up_bytes, spec.raw_gate + (size_t) e * L.raw_gate_bytes, L.raw_gate_bytes);
                memcpy(dst + L.raw_up_bytes + L.raw_gate_bytes, spec.raw_down + (size_t) e * L.raw_down_bytes, L.raw_down_bytes);
            }
        };
        if (n_cp <= 1 || total_cold < (4ULL << 20)) {
            copy_range(0, n_cold);
        } else {
            std::vector<std::thread> ths;
            ths.reserve((size_t) n_cp);
            for (int t = 0; t < n_cp; ++t) {
                const int c0 = (n_cold * t) / n_cp;
                const int c1 = (n_cold * (t + 1)) / n_cp;
                ths.emplace_back(copy_range, c0, c1);
            }
            for (auto & th : ths) th.join();
        }
    }

    // Release OS page cache of raw GGUF expert mmap ranges now that hot experts are in HBM2 and cold experts are in RAM
    auto drop_mmap = [](const uint8_t * ptr, size_t len) {
        if (!ptr || len < 65536) return;
        const size_t ps = (size_t) sysconf(_SC_PAGESIZE);
        const uintptr_t p0 = ((uintptr_t) ptr + ps - 1) & ~(ps - 1);
        const uintptr_t p1 = ((uintptr_t) ptr + len) & ~(ps - 1);
        if (p1 > p0) (void) madvise((void *) p0, p1 - p0, MADV_DONTNEED);
    };
    drop_mmap(spec.raw_up,   L.raw_up_bytes   * (size_t) spec.n_expert);
    drop_mmap(spec.raw_gate, L.raw_gate_bytes * (size_t) spec.n_expert);
    drop_mmap(spec.raw_down, L.raw_down_bytes * (size_t) spec.n_expert);

    // Upload fixed-address slot_table_dev & zeroed hit_counts_dev
    L.slot_table_dev.alloc((size_t) spec.n_expert * sizeof(int32_t));
    L.hit_counts_dev.alloc((size_t) spec.n_expert * sizeof(uint32_t));
    G9_CK(hipMemcpy(L.slot_table_dev.p, L.slot_h.data(), (size_t) spec.n_expert * sizeof(int32_t), hipMemcpyHostToDevice));
    G9_CK(hipMemset(L.hit_counts_dev.p, 0, (size_t) spec.n_expert * sizeof(uint32_t)));
    total_vram_bytes_ += (size_t) spec.n_expert * 8;
}

bool SpillMoe::has_layer(int il) const {
    return il >= 0 && il < (int) layers_.size() && layers_[il].valid;
}

int SpillMoe::layer_hbm_count(int il) const {
    return has_layer(il) ? layers_[il].spec.n_hbm : 0;
}

int SpillMoe::layer_n_expert(int il) const {
    return has_layer(il) ? layers_[il].spec.n_expert : 0;
}

// ---- Coordinator & Worker Thread Pool (lock-free hot spin + dynamic atomic work-stealing) ----
void SpillMoe::coordinator_loop() {
    pin_worker_thread(0);
    uint64_t seen_ring = 0;
    uint64_t seen_copy = 0;
    auto last_active = std::chrono::steady_clock::now();
    uint32_t idle_spins = 0;
    constexpr int SPIN_US = 10000;   // stay hot 10 ms between GPU rings (< 0.5 us wakeup during active generation)

    auto wake_workers = [&]() {
        job_gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(job_mtx_);
            job_cv_.notify_all();
        }
    };

    while (!coord_stop_.load(std::memory_order_acquire)) {
        const uint64_t cur_ring = __atomic_load_n(&box_host_->ring_ticket, __ATOMIC_ACQUIRE);
        if (cur_ring > seen_ring) {
            const auto t0 = std::chrono::steady_clock::now();
            seen_ring = cur_ring;
            last_active = t0;
            idle_spins = 0;

            cur_layer_ = box_host_->layer_id;
            cur_nt_ = box_host_->nt;
            cur_n_cold_ = box_host_->n_cold;

            if (cur_layer_ >= 0 && cur_layer_ < (int) layers_.size() && layers_[cur_layer_].valid && cur_n_cold_ > 0) {
                const Layer & L = layers_[cur_layer_];
                const auto * tr_u = ggml_get_type_traits_cpu(L.spec.type_up);
                const auto * tr_au = ggml_get_type_traits_cpu(tr_u->vec_dot_type);

                // Identify unique active tokens, build strict-order cold index lists per token, and quantize x_in[tok]
                cur_n_tok_active_ = 0;
                for (int t = 0; t < cur_nt_; ++t) cur_tok_rev_[t] = -1;
                for (int i = 0; i < cur_n_cold_; ++i) {
                    const int t = box_host_->cold_tok[i];
                    if (t < 0 || t >= cur_nt_) continue;
                    int a = cur_tok_rev_[t];
                    if (a < 0) {
                        a = cur_n_tok_active_++;
                        cur_tok_rev_[t] = a;
                        cur_tok_map_[a] = t;
                        cur_tok_cold_n_[a] = 0;
                    }
                    cur_tok_cold_idx_[a][cur_tok_cold_n_[a]++] = i;
                }
                for (int t = 0; t < cur_nt_; ++t) {
                    if (cur_tok_rev_[t] < 0) {
                        memset(box_host_->out_host + (size_t) t * (size_t) L.spec.K_in, 0, (size_t) L.spec.K_in * sizeof(float));
                    }
                }
                for (int a = 0; a < cur_n_tok_active_; ++a) {
                    // Sort cold experts per token by expert id so FP32 summation order is independent of GPU atomicAdd order
                    const int m = cur_tok_cold_n_[a];
                    for (int i = 1; i < m; ++i) {
                        const int key = cur_tok_cold_idx_[a][i];
                        const int kid = box_host_->cold_ids[key];
                        int j = i - 1;
                        while (j >= 0 && box_host_->cold_ids[cur_tok_cold_idx_[a][j]] > kid) {
                            cur_tok_cold_idx_[a][j + 1] = cur_tok_cold_idx_[a][j];
                            --j;
                        }
                        cur_tok_cold_idx_[a][j + 1] = key;
                    }
                    const int t = cur_tok_map_[a];
                    tr_au->from_float(box_host_->x_in + (size_t) t * (size_t) L.spec.K_in,
                                      cpu_q_in_.data() + (size_t) a * max_q_in_bytes_, L.spec.K_in);
                }

                // Dispatch lock-free dynamic work-stealing across all n_threads_ cores
                next_task1_.store(0, std::memory_order_relaxed);
                phase1_done_.store(0, std::memory_order_relaxed);
                next_task2_.store(0, std::memory_order_relaxed);
                phase2_done_.store(0, std::memory_order_relaxed);
                next_task3_.store(0, std::memory_order_relaxed);
                workers_done_.store(0, std::memory_order_relaxed);
                job_kind_.store(0, std::memory_order_relaxed);

                if (n_threads_ > 1) wake_workers();
                execute_cold_job(0, n_threads_);
                if (n_threads_ > 1) {
                    while (workers_done_.load(std::memory_order_acquire) < n_threads_ - 1) cpu_relax();
                }
            }

            std::atomic_thread_fence(std::memory_order_release);
            __atomic_store_n(&box_host_->done_ticket, seen_ring, __ATOMIC_RELEASE);

            const auto us = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count();
            st_decode_rings_.fetch_add(1, std::memory_order_relaxed);
            st_cold_runs_.fetch_add((uint64_t) std::max(0, cur_n_cold_), std::memory_order_relaxed);
            st_cpu_us_.fetch_add(us, std::memory_order_relaxed);
            continue;
        }

        // Check if PrefillSpan requested a parallel staging memcpy (never concurrent with decode)
        const uint64_t cur_copy = copy_req_.load(std::memory_order_acquire);
        if (cur_copy > seen_copy) {
            seen_copy = cur_copy;
            last_active = std::chrono::steady_clock::now();
            idle_spins = 0;

            next_task1_.store(0, std::memory_order_relaxed);
            workers_done_.store(0, std::memory_order_relaxed);
            job_kind_.store(1, std::memory_order_relaxed);

            if (n_threads_ > 1) wake_workers();
            execute_copy_job(0, n_threads_);
            if (n_threads_ > 1) {
                while (workers_done_.load(std::memory_order_acquire) < n_threads_ - 1) cpu_relax();
            }
            copy_done_.store(seen_copy, std::memory_order_release);
            continue;
        }

        // Idle backoff: check steady_clock only once every 1024 pauses
        if ((++idle_spins & 1023u) != 0u) {
            cpu_relax();
        } else {
            const auto idle_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - last_active).count();
            if (idle_us < SPIN_US) cpu_relax();
            else std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
}

void SpillMoe::worker_loop(int tid) {
    pin_worker_thread(tid);
    uint64_t my_gen = 0;
    auto last_active = std::chrono::steady_clock::now();
    uint32_t idle_spins = 0;
    constexpr int SPIN_US = 10000;

    while (!coord_stop_.load(std::memory_order_acquire)) {
        const uint64_t g = job_gen_.load(std::memory_order_acquire);
        if (g == my_gen) {
            if ((++idle_spins & 1023u) != 0u) {
                cpu_relax();
            } else {
                const auto idle_us = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - last_active).count();
                if (idle_us < SPIN_US) {
                    cpu_relax();
                } else {
                    sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
                    {
                        std::unique_lock<std::mutex> lk(job_mtx_);
                        job_cv_.wait(lk, [&] {
                            return stop_.load(std::memory_order_acquire) ||
                                   job_gen_.load(std::memory_order_acquire) != my_gen;
                        });
                    }
                    sleeping_workers_.fetch_sub(1, std::memory_order_seq_cst);
                    last_active = std::chrono::steady_clock::now();
                    idle_spins = 0;
                }
            }
            continue;
        }
        my_gen = g;
        if (stop_.load(std::memory_order_acquire)) break;
        if (job_kind_.load(std::memory_order_relaxed) == 0) {
            execute_cold_job(tid, n_threads_);
        } else {
            execute_copy_job(tid, n_threads_);
        }
        workers_done_.fetch_add(1, std::memory_order_release);
        last_active = std::chrono::steady_clock::now();
        idle_spins = 0;
    }
}

void SpillMoe::execute_copy_job(int /*tid*/, int /*nw*/) {
    const int cnt = copy_cnt_;
    const size_t mb = copy_mat_bytes_;
    const size_t eb = copy_raw_exp_bytes_;
    const size_t ro = copy_raw_off_;
    const uint8_t * base = copy_cold_base_;
    const int32_t * cslot = copy_cpu_slot_;
    const int * eids = copy_exp_ids_;
    uint8_t * dst = copy_dst_pin_;
    for (;;) {
        const int j = next_task1_.fetch_add(1, std::memory_order_relaxed);
        if (j >= cnt) break;
        const int cs = cslot[eids[j]];
        memcpy(dst + (size_t) j * mb, base + (size_t) cs * eb + ro, mb);
    }
}

void SpillMoe::parallel_copy_cold(const uint8_t * cold_base, size_t raw_exp_bytes, size_t raw_off,
                                  size_t mat_bytes, const int32_t * cpu_slot, const int * exp_ids,
                                  int cnt_b, uint8_t * dst_pin) {
    if (cnt_b <= 0) return;
    if (cnt_b <= 1 || n_threads_ <= 1 || (size_t) cnt_b * mat_bytes < (512ULL << 10)) {
        for (int j = 0; j < cnt_b; ++j) {
            const int cs = cpu_slot[exp_ids[j]];
            memcpy(dst_pin + (size_t) j * mat_bytes, cold_base + (size_t) cs * raw_exp_bytes + raw_off, mat_bytes);
        }
        return;
    }
    copy_cold_base_ = cold_base;
    copy_raw_exp_bytes_ = raw_exp_bytes;
    copy_raw_off_ = raw_off;
    copy_mat_bytes_ = mat_bytes;
    copy_cpu_slot_ = cpu_slot;
    copy_exp_ids_ = exp_ids;
    copy_cnt_ = cnt_b;
    copy_dst_pin_ = dst_pin;
    const uint64_t ticket = copy_req_.fetch_add(1, std::memory_order_release) + 1;
    while (copy_done_.load(std::memory_order_acquire) < ticket) cpu_relax();
}

void SpillMoe::execute_cold_job(int /*tid*/, int nw) {
    const Layer & L = layers_[cur_layer_];
    const int K_in = L.spec.K_in;
    const int N_ff = L.spec.N_ff;
    const int nc = cur_n_cold_;
    const bool gated = L.spec.gated;
    const float clamp = L.spec.clamp;

    const auto * tr_u = ggml_get_type_traits_cpu(L.spec.type_up);
    const auto * tr_g = gated ? ggml_get_type_traits_cpu(L.spec.type_gate) : nullptr;
    const auto * tr_d = ggml_get_type_traits_cpu(L.spec.type_down);
    const auto * tr_ad = ggml_get_type_traits_cpu(tr_d->vec_dot_type);

    const size_t rb_u = ggml_row_size(L.spec.type_up, K_in);
    const size_t rb_g = gated ? ggml_row_size(L.spec.type_gate, K_in) : 0;
    const size_t rb_d = ggml_row_size(L.spec.type_down, N_ff);

    const int blck_ad = (int) ggml_blck_size(tr_d->vec_dot_type);
    const size_t blck_bytes_ad = ggml_type_size(tr_d->vec_dot_type);
    const int n_blks_ff = (blck_ad > 0 && (N_ff % blck_ad) == 0) ? (N_ff / blck_ad) : 0;

    // Fuse Phase 1 + Phase 2 (in-L1 float h[<=256] -> q_h) when enough whole quant blocks exist for balanced stealing.
    const bool fuse_12 = (n_blks_ff > 0) && (blck_ad <= 256) && (nc * n_blks_ff >= 4 * nw);

    if (fuse_12) {
        const int total_blks = nc * n_blks_ff;
        float h_loc[256];
        for (;;) {
            const int task = next_task1_.fetch_add(1, std::memory_order_relaxed);
            if (task >= total_blks) break;
            const int ci  = task / n_blks_ff;
            const int blk = task % n_blks_ff;
            const int r0  = blk * blck_ad;
            const int e   = box_host_->cold_ids[ci];
            const int cs  = L.cpu_slot[e];
            const int tok = box_host_->cold_tok[ci];
            const uint8_t * qx = cpu_q_in_.data() + (size_t) cur_tok_rev_[tok] * max_q_in_bytes_;
            const uint8_t * exp_base = L.cold_ram.ptr + (size_t) cs * L.raw_exp_bytes;
            const uint8_t * up_ptr = exp_base + (size_t) r0 * rb_u;
            const uint8_t * gt_ptr = gated ? (exp_base + L.raw_up_bytes + (size_t) r0 * rb_g) : nullptr;
            for (int k = 0; k < blck_ad; ++k) {
                float u_val = 0.0f;
                tr_u->vec_dot(K_in, &u_val, 0, up_ptr + (size_t) k * rb_u, 0, qx, 0, 1);
                float h_val = 0.0f;
                if (gated) {
                    float g_val = 0.0f;
                    tr_g->vec_dot(K_in, &g_val, 0, gt_ptr + (size_t) k * rb_g, 0, qx, 0, 1);
                    h_val = (g_val / (1.0f + expf(-g_val))) * u_val;
                } else {
                    const float rv = u_val > 0.0f ? (clamp > 0.0f ? clamp * tanhf(u_val / clamp) : u_val) : 0.0f;
                    h_val = rv * rv;
                }
                h_loc[k] = h_val;
            }
            tr_ad->from_float(h_loc,
                              cpu_q_h_.data() + (size_t) ci * max_q_h_bytes_ + (size_t) blk * blck_bytes_ad,
                              blck_ad);
        }
        if (nw > 1) {
            phase1_done_.fetch_add(1, std::memory_order_acq_rel);
            while (phase1_done_.load(std::memory_order_acquire) < nw) cpu_relax();
        }
    } else {
        // Fine-grained 32-row dynamic work-stealing across (nc * N_ff) -> zero E-core/P-core tail imbalance
        constexpr int UCHUNK = 32;
        const int n_uchunks = (N_ff + UCHUNK - 1) / UCHUNK;
        const int total_utasks = nc * n_uchunks;
        for (;;) {
            const int task = next_task1_.fetch_add(1, std::memory_order_relaxed);
            if (task >= total_utasks) break;
            const int ci = task / n_uchunks;
            const int r0 = (task % n_uchunks) * UCHUNK;
            const int r1 = std::min(N_ff, r0 + UCHUNK);
            const int e  = box_host_->cold_ids[ci];
            const int cs = L.cpu_slot[e];
            const int tok = box_host_->cold_tok[ci];
            const uint8_t * qx = cpu_q_in_.data() + (size_t) cur_tok_rev_[tok] * max_q_in_bytes_;
            const uint8_t * exp_base = L.cold_ram.ptr + (size_t) cs * L.raw_exp_bytes;
            float * h_dst = cpu_h_buf_.data() + (size_t) ci * (size_t) max_N_ff_;
            for (int r = r0; r < r1; ++r) {
                float u_val = 0.0f;
                tr_u->vec_dot(K_in, &u_val, 0, exp_base + (size_t) r * rb_u, 0, qx, 0, 1);
                float h_val = 0.0f;
                if (gated) {
                    float g_val = 0.0f;
                    tr_g->vec_dot(K_in, &g_val, 0, exp_base + L.raw_up_bytes + (size_t) r * rb_g, 0, qx, 0, 1);
                    h_val = (g_val / (1.0f + expf(-g_val))) * u_val;
                } else {
                    const float rv = u_val > 0.0f ? (clamp > 0.0f ? clamp * tanhf(u_val / clamp) : u_val) : 0.0f;
                    h_val = rv * rv;
                }
                h_dst[r] = h_val;
            }
        }
        if (nw > 1) {
            phase1_done_.fetch_add(1, std::memory_order_acq_rel);
            while (phase1_done_.load(std::memory_order_acquire) < nw) cpu_relax();
        }
        // Phase 2: parallel quantization of h -> q_h by block
        if (n_blks_ff > 0) {
            const int total_q = nc * n_blks_ff;
            for (;;) {
                const int task = next_task2_.fetch_add(1, std::memory_order_relaxed);
                if (task >= total_q) break;
                const int ci  = task / n_blks_ff;
                const int blk = task % n_blks_ff;
                tr_ad->from_float(cpu_h_buf_.data() + (size_t) ci * (size_t) max_N_ff_ + (size_t) blk * blck_ad,
                                  cpu_q_h_.data() + (size_t) ci * max_q_h_bytes_ + (size_t) blk * blck_bytes_ad,
                                  blck_ad);
            }
        } else {
            for (;;) {
                const int ci = next_task2_.fetch_add(1, std::memory_order_relaxed);
                if (ci >= nc) break;
                tr_ad->from_float(cpu_h_buf_.data() + (size_t) ci * (size_t) max_N_ff_,
                                  cpu_q_h_.data() + (size_t) ci * max_q_h_bytes_, N_ff);
            }
        }
        if (nw > 1) {
            phase2_done_.fetch_add(1, std::memory_order_acq_rel);
            while (phase2_done_.load(std::memory_order_acquire) < nw) cpu_relax();
        }
    }

    // ---- Phase 3: down projection + direct deterministic weighted sum into box_host_->out_host ----
    // Per (active_tok, 32-row chunk), iterate experts in strict increasing ci order -> L1-hot qh, sequential weight reads,
    // zero intermediate down buffer, zero coordinator post-reduction.
    constexpr int DCHUNK = 32;
    const int n_dchunks = (K_in + DCHUNK - 1) / DCHUNK;
    const int total_dtasks = cur_n_tok_active_ * n_dchunks;
    const size_t dn_off = L.raw_up_bytes + L.raw_gate_bytes;

    for (;;) {
        const int task = next_task3_.fetch_add(1, std::memory_order_relaxed);
        if (task >= total_dtasks) break;
        const int a  = task / n_dchunks;
        const int r0 = (task % n_dchunks) * DCHUNK;
        const int r1 = std::min(K_in, r0 + DCHUNK);
        const int nr = r1 - r0;
        const int tok = cur_tok_map_[a];
        const int m   = cur_tok_cold_n_[a];

        float acc[DCHUNK];
        for (int k = 0; k < nr; ++k) acc[k] = 0.0f;

        for (int j = 0; j < m; ++j) {
            const int ci = cur_tok_cold_idx_[a][j];
            const int e  = box_host_->cold_ids[ci];
            const int cs = L.cpu_slot[e];
            const float w = box_host_->cold_wts[ci];
            const uint8_t * qh = cpu_q_h_.data() + (size_t) ci * max_q_h_bytes_;
            const uint8_t * dn_base = L.cold_ram.ptr + (size_t) cs * L.raw_exp_bytes + dn_off + (size_t) r0 * rb_d;
            for (int k = 0; k < nr; ++k) {
                float val = 0.0f;
                tr_d->vec_dot(N_ff, &val, 0, dn_base + (size_t) k * rb_d, 0, qh, 0, 1);
                acc[k] += w * val;
            }
        }
        float * dst = box_host_->out_host + (size_t) tok * (size_t) K_in + r0;
        for (int k = 0; k < nr; ++k) dst[k] = acc[k];
    }
}

// ---- Decode / Verify (HIP-Graph safe) ----
void SpillMoe::ring(int il, const int * ids_dev, const float * wts_dev, const float * x_fp32_dev,
                    int nt, int top_k, hipStream_t s) {
    const Layer & L = layers_[il];
    if (nt > SPILL_MAX_NT || top_k > SPILL_MAX_K)
        throw std::runtime_error("SpillMoe::ring: nt or top_k exceeds mailbox capacity");
    st_decode_calls_.fetch_add(1, std::memory_order_relaxed);
    if (L.spec.n_hbm == L.spec.n_expert) {
        // 100% HBM2 fast path: never touch doorbell!
        return;
    }
    launch_spill_ring(box_dev_, expected_ticket_dev_.as<uint64_t>(), has_cold_dev_.as<int>(),
                      L.slot_table_dev.as<int>(), L.hit_counts_dev.as<uint32_t>(),
                      ids_dev, wts_dev, x_fp32_dev, il, nt, top_k, L.spec.K_in, s);
}

void SpillMoe::run_hot_gpu(int il, const int * ids_dev, const float * wts_dev,
                           const void * y_q8_dev, int64_t y_stride_blocks,
                           void * hq_scratch_dev, float * down_scratch_dev,
                           float * out_dev, int64_t out_stride,
                           int nt, int top_k, bool add_to_out, hipStream_t s) {
    const Layer & L = layers_[il];
    if (L.spec.n_hbm == 0) {
        // 0% HBM2 (100% CPU RAM): nothing for GPU to compute (merge() will write/add out_host)
        return;
    }
    const int * slots = (L.spec.n_hbm == L.spec.n_expert) ? nullptr : L.slot_table_dev.as<int>();
    const MoeAct act = L.spec.gated ? MOE_ACT_SWIGLU_Q8 : MOE_ACT_RELU2_Q8;
    MoeIqDedup * dedup = (moe_dedup_on_ && nt >= 2 && nt * top_k <= MIQ_DEDUP_MAX_G) ? moe_dedup_dev_.as<MoeIqDedup>() : nullptr;
    if (dedup) moe_iq_dedup(slots, ids_dev, nt, top_k, dedup, s);
    const bool ok1 = moe_iq_up_act(L.W_up, L.spec.gated ? &L.W_gate : nullptr, slots, ids_dev, nt, top_k,
                                   y_q8_dev, y_stride_blocks, hq_scratch_dev, nullptr, act, L.spec.clamp, s, dedup);
    if (!ok1) throw std::runtime_error("SpillMoe: moe_iq_up_act failed for layer " + std::to_string(il));
    const bool ok2 = moe_iq_down_w(L.W_down, slots, ids_dev, wts_dev, nt, top_k,
                                   hq_scratch_dev, L.spec.N_ff / QK8, out_dev, out_stride,
                                   down_scratch_dev, add_to_out, s, dedup);
    if (!ok2) throw std::runtime_error("SpillMoe: moe_iq_down_w failed for layer " + std::to_string(il));
}

void SpillMoe::merge(int il, float * out_dev, int64_t out_stride, int nt, bool add_to_out, hipStream_t s) {
    const Layer & L = layers_[il];
    if (L.spec.n_hbm == L.spec.n_expert) return;
    // If n_hbm == 0 and !add_to_out, run_hot_gpu did not initialize out_dev -> overwrite_out = 1
    const int overwrite = (L.spec.n_hbm == 0 && !add_to_out) ? 1 : 0;
    launch_spill_merge(box_dev_, expected_ticket_dev_.as<uint64_t>(), has_cold_dev_.as<int>(),
                       out_dev, out_stride, nt, L.spec.K_in, overwrite, max_spin_iters_, s);
}

void SpillMoe::decode_layer(int il, const int * ids_dev, const float * wts_dev,
                            const float * x_fp32_dev, const void * y_q8_dev, int64_t y_stride_blocks,
                            void * hq_scratch_dev, float * down_scratch_dev,
                            float * out_dev, int64_t out_stride,
                            int nt, int top_k, bool add_to_out, hipStream_t s) {
    ring(il, ids_dev, wts_dev, x_fp32_dev, nt, top_k, s);
    run_hot_gpu(il, ids_dev, wts_dev, y_q8_dev, y_stride_blocks, hq_scratch_dev, down_scratch_dev,
                out_dev, out_stride, nt, top_k, add_to_out, s);
    merge(il, out_dev, out_stride, nt, add_to_out, s);
}

// ---- Inter-step LFU Promotion (updates fixed slot_table_dev without invalidating HIP Graphs!) ----
void SpillMoe::step_done(hipStream_t s) {
    if (__atomic_load_n(&box_host_->gpu_timeout_flag, __ATOMIC_ACQUIRE) != 0) {
        __atomic_store_n(&box_host_->gpu_timeout_flag, 0u, __ATOMIC_RELEASE);
        st_timeouts_.fetch_add(1, std::memory_order_relaxed);
        fprintf(stderr, "SpillMoe WARNING: GPU doorbell safety timeout triggered!\n");
    }
    ++step_counter_;
    if (promote_on_ && promote_every_ > 0 && (step_counter_ % (uint64_t) promote_every_) == 0) {
        promote_all(s);
    }
}

void SpillMoe::ensure_stage_bytes(size_t max_stage_bytes) {
    if (max_stage_bytes > stage_pin_bytes_) {
        G9_CK(hipStreamSynchronize(dma_stream_));
        for (int i = 0; i < PF_RING; ++i) {
            if (stage_pin_[i]) { (void) hipHostFree(stage_pin_[i]); stage_pin_[i] = nullptr; }
            G9_CK(hipHostMalloc((void **) &stage_pin_[i], max_stage_bytes, hipHostMallocDefault));
            stage_raw_dev_[i].alloc(max_stage_bytes);
            stage_v4_dev_[i].alloc(max_stage_bytes + 4096);
        }
        stage_pin_bytes_ = max_stage_bytes;
    }
}

void SpillMoe::promote_layer_gpu(Layer & L, const std::vector<std::pair<int, int>> & swaps, hipStream_t s) {
    if (swaps.empty()) return;
    const bool gated = L.spec.gated;
    const size_t max_mat = std::max({L.raw_up_bytes, L.raw_gate_bytes, L.raw_down_bytes,
                                     L.Lu1.mat_bytes, L.Ld1.mat_bytes, gated ? L.Lg1.mat_bytes : (size_t) 0});
    const size_t max_chunk = std::min<size_t>(swaps.size(), 8);
    ensure_stage_bytes(max_chunk * max_mat);
    if (promo_pack_buf_.size() < max_chunk * L.raw_exp_bytes)
        promo_pack_buf_.resize(max_chunk * L.raw_exp_bytes);

    for (size_t base = 0; base < swaps.size(); base += max_chunk) {
        const size_t K = std::min(max_chunk, swaps.size() - base);

        // 1. Copy incoming cold experts out of L.cold_ram into scratch BEFORE overwriting their cold slots
        for (size_t i = 0; i < K; ++i) {
            const int best_cold = swaps[base + i].first;
            const int cs = L.cpu_slot[best_cold];
            memcpy(promo_pack_buf_.data() + i * L.raw_exp_bytes,
                   L.cold_ram.ptr + (size_t) cs * L.raw_exp_bytes, L.raw_exp_bytes);
        }

        // 2. Evict HBM2 owners -> GPU v4_unpack -> PCIe Gen4 D2H into stage_pin_[0/1/2] (ZERO disk I/O!)
        for (size_t i = 0; i < K; ++i) {
            const int sl = swaps[base + i].second;
            G9_CK(hipMemcpyAsync(stage_v4_dev_[0].as<uint8_t>() + i * L.Lu1.mat_bytes,
                                 L.hbm_up.as<uint8_t>() + (size_t) sl * L.Lu.mat_bytes,
                                 L.Lu1.mat_bytes, hipMemcpyDeviceToDevice, s));
            G9_CK(hipMemcpyAsync(stage_v4_dev_[1].as<uint8_t>() + i * L.Ld1.mat_bytes,
                                 L.hbm_down.as<uint8_t>() + (size_t) sl * L.Ld.mat_bytes,
                                 L.Ld1.mat_bytes, hipMemcpyDeviceToDevice, s));
            if (gated) {
                G9_CK(hipMemcpyAsync(stage_v4_dev_[2].as<uint8_t>() + i * L.Lg1.mat_bytes,
                                     L.hbm_gate.as<uint8_t>() + (size_t) sl * L.Lg.mat_bytes,
                                     L.Lg1.mat_bytes, hipMemcpyDeviceToDevice, s));
            }
        }
        launch_v4_unpack_batch(L.Lu1, (int) K, stage_v4_dev_[0].as<uint8_t>(), stage_raw_dev_[0].as<uint8_t>(), s);
        launch_v4_unpack_batch(L.Ld1, (int) K, stage_v4_dev_[1].as<uint8_t>(), stage_raw_dev_[1].as<uint8_t>(), s);
        if (gated) launch_v4_unpack_batch(L.Lg1, (int) K, stage_v4_dev_[2].as<uint8_t>(), stage_raw_dev_[2].as<uint8_t>(), s);

        G9_CK(hipMemcpyAsync(stage_pin_[0], stage_raw_dev_[0].p, K * L.raw_up_bytes, hipMemcpyDeviceToHost, s));
        G9_CK(hipMemcpyAsync(stage_pin_[1], stage_raw_dev_[1].p, K * L.raw_down_bytes, hipMemcpyDeviceToHost, s));
        if (gated) G9_CK(hipMemcpyAsync(stage_pin_[2], stage_raw_dev_[2].p, K * L.raw_gate_bytes, hipMemcpyDeviceToHost, s));
        G9_CK(hipStreamSynchronize(s));

        // 3. Write evicted raw experts into the freed cold_ram slots, and stage incoming cold experts into stage_pin_[0/1/2]
        for (size_t i = 0; i < K; ++i) {
            const int best_cold = swaps[base + i].first;
            const int sl = swaps[base + i].second;
            const int evict_e = L.hbm_owner[sl];
            const int cs = L.cpu_slot[best_cold];
            uint8_t * cold_dst = L.cold_ram.ptr + (size_t) cs * L.raw_exp_bytes;
            memcpy(cold_dst, stage_pin_[0] + i * L.raw_up_bytes, L.raw_up_bytes);
            if (gated) memcpy(cold_dst + L.raw_up_bytes, stage_pin_[2] + i * L.raw_gate_bytes, L.raw_gate_bytes);
            memcpy(cold_dst + L.raw_up_bytes + L.raw_gate_bytes, stage_pin_[1] + i * L.raw_down_bytes, L.raw_down_bytes);

            L.slot_h[evict_e] = -1;
            L.cpu_slot[evict_e] = cs;
            L.slot_h[best_cold] = sl;
            L.cpu_slot[best_cold] = -1;
            L.hbm_owner[sl] = best_cold;
        }
        for (size_t i = 0; i < K; ++i) {
            const uint8_t * src = promo_pack_buf_.data() + i * L.raw_exp_bytes;
            memcpy(stage_pin_[0] + i * L.raw_up_bytes, src, L.raw_up_bytes);
            if (gated) memcpy(stage_pin_[2] + i * L.raw_gate_bytes, src + L.raw_up_bytes, L.raw_gate_bytes);
            memcpy(stage_pin_[1] + i * L.raw_down_bytes, src + L.raw_up_bytes + L.raw_gate_bytes, L.raw_down_bytes);
        }

        // 4. Promote incoming cold experts -> PCIe Gen4 H2D -> GPU v4_pack -> HBM2 slots!
        G9_CK(hipMemcpyAsync(stage_raw_dev_[0].p, stage_pin_[0], K * L.raw_up_bytes, hipMemcpyHostToDevice, s));
        G9_CK(hipMemcpyAsync(stage_raw_dev_[1].p, stage_pin_[1], K * L.raw_down_bytes, hipMemcpyHostToDevice, s));
        if (gated) G9_CK(hipMemcpyAsync(stage_raw_dev_[2].p, stage_pin_[2], K * L.raw_gate_bytes, hipMemcpyHostToDevice, s));

        launch_v4_pack_batch(L.Lu1, (int) K, stage_raw_dev_[0].as<uint8_t>(), stage_v4_dev_[0].as<uint8_t>(), s);
        launch_v4_pack_batch(L.Ld1, (int) K, stage_raw_dev_[1].as<uint8_t>(), stage_v4_dev_[1].as<uint8_t>(), s);
        if (gated) launch_v4_pack_batch(L.Lg1, (int) K, stage_raw_dev_[2].as<uint8_t>(), stage_v4_dev_[2].as<uint8_t>(), s);

        for (size_t i = 0; i < K; ++i) {
            const int sl = swaps[base + i].second;
            G9_CK(hipMemcpyAsync(L.hbm_up.as<uint8_t>() + (size_t) sl * L.Lu.mat_bytes,
                                 stage_v4_dev_[0].as<uint8_t>() + i * L.Lu1.mat_bytes,
                                 L.Lu1.mat_bytes, hipMemcpyDeviceToDevice, s));
            G9_CK(hipMemcpyAsync(L.hbm_down.as<uint8_t>() + (size_t) sl * L.Ld.mat_bytes,
                                 stage_v4_dev_[1].as<uint8_t>() + i * L.Ld1.mat_bytes,
                                 L.Ld1.mat_bytes, hipMemcpyDeviceToDevice, s));
            if (gated) {
                G9_CK(hipMemcpyAsync(L.hbm_gate.as<uint8_t>() + (size_t) sl * L.Lg.mat_bytes,
                                     stage_v4_dev_[2].as<uint8_t>() + i * L.Lg1.mat_bytes,
                                     L.Lg1.mat_bytes, hipMemcpyDeviceToDevice, s));
            }
        }
        G9_CK(hipStreamSynchronize(s));
        st_promotions_.fetch_add(K, std::memory_order_relaxed);
    }
    G9_CK(hipMemcpyAsync(L.slot_table_dev.p, L.slot_h.data(), (size_t) L.spec.n_expert * sizeof(int32_t), hipMemcpyHostToDevice, s));
}

void SpillMoe::promote_all(hipStream_t s) {
    G9_CK(hipStreamSynchronize(s));
    std::vector<uint32_t> delta;
    std::vector<std::pair<int, int>> swaps;
    for (auto & L : layers_) {
        if (!L.valid || L.spec.n_hbm == 0 || L.spec.n_hbm == L.spec.n_expert) continue;
        const int NE = L.spec.n_expert;
        delta.resize(NE);
        G9_CK(hipMemcpy(delta.data(), L.hit_counts_dev.p, (size_t) NE * sizeof(uint32_t), hipMemcpyDeviceToHost));
        G9_CK(hipMemset(L.hit_counts_dev.p, 0, (size_t) NE * sizeof(uint32_t)));
        for (int e = 0; e < NE; ++e) L.counts_h[e] += delta[e];

        swaps.clear();
        std::vector<uint8_t> used_cold((size_t) NE, 0), used_slot((size_t) L.spec.n_hbm, 0);
        for (int p = 0; p < promote_max_per_layer_; ++p) {
            int best_cold = -1;
            uint64_t best_cold_c = 0;
            for (int e = 0; e < NE; ++e) {
                if (L.slot_h[e] < 0 && !used_cold[e] && L.counts_h[e] > best_cold_c) {
                    best_cold = e;
                    best_cold_c = L.counts_h[e];
                }
            }
            if (best_cold < 0) break;

            int worst_slot = -1;
            uint64_t worst_hot_c = UINT64_MAX;
            for (int sl = 0; sl < L.spec.n_hbm; ++sl) {
                if (used_slot[sl]) continue;
                const int e = L.hbm_owner[sl];
                if (L.counts_h[e] < worst_hot_c) {
                    worst_hot_c = L.counts_h[e];
                    worst_slot = sl;
                }
            }
            // Hysteresis: require cold expert to exceed coldest HBM2 expert by at least +4 hits and 1.25x
            if (worst_slot < 0 || best_cold_c < worst_hot_c + 4 || best_cold_c * 4 < worst_hot_c * 5) break;
            used_cold[best_cold] = 1;
            used_slot[worst_slot] = 1;
            swaps.emplace_back(best_cold, worst_slot);
        }
        if (!swaps.empty()) promote_layer_gpu(L, swaps, s);
    }
    G9_CK(hipStreamSynchronize(s));
}

void SpillMoe::post_prefill_promote(hipStream_t s, int max_per_layer) {
    if (!promote_on_) return;
    static const int env_max = getenv("G9_PF_PROMOTE") ? atoi(getenv("G9_PF_PROMOTE")) : 16;
    const int cap = max_per_layer >= 0 ? max_per_layer : env_max;
    if (cap <= 0) return;
    G9_CK(hipStreamSynchronize(s));
    std::vector<std::pair<int, int>> swaps;
    for (auto & L : layers_) {
        if (!L.valid || L.spec.n_hbm == 0 || L.spec.n_hbm == L.spec.n_expert) continue;
        const int NE = L.spec.n_expert;
        swaps.clear();
        std::vector<uint8_t> used_cold((size_t) NE, 0), used_slot((size_t) L.spec.n_hbm, 0);
        for (int p = 0; p < cap; ++p) {
            int best_cold = -1;
            uint64_t best_cold_c = 0;
            for (int e = 0; e < NE; ++e) {
                if (L.slot_h[e] < 0 && !used_cold[e] && L.counts_h[e] > best_cold_c) {
                    best_cold = e;
                    best_cold_c = L.counts_h[e];
                }
            }
            if (best_cold < 0) break;

            int worst_slot = -1;
            uint64_t worst_hot_c = UINT64_MAX;
            for (int sl = 0; sl < L.spec.n_hbm; ++sl) {
                if (used_slot[sl]) continue;
                const int e = L.hbm_owner[sl];
                if (L.counts_h[e] < worst_hot_c) {
                    worst_hot_c = L.counts_h[e];
                    worst_slot = sl;
                }
            }
            if (worst_slot < 0 || best_cold_c < worst_hot_c + 2 || best_cold_c * 4 < worst_hot_c * 5) break;
            used_cold[best_cold] = 1;
            used_slot[worst_slot] = 1;
            swaps.emplace_back(best_cold, worst_slot);
        }
        if (!swaps.empty()) promote_layer_gpu(L, swaps, s);
    }
    G9_CK(hipStreamSynchronize(s));
}

bool SpillMoe::load_profile(const std::string & path, std::vector<std::vector<uint64_t>> & out_counts) const {
    FILE * f = fopen(path.c_str(), "r");
    if (!f) return false;
    int il = 0, e = 0;
    unsigned long long c = 0;
    while (fscanf(f, "%d %d %llu", &il, &e, &c) == 3) {
        if (il < 0 || e < 0) continue;
        if ((int) out_counts.size() <= il) out_counts.resize((size_t) il + 1);
        if ((int) out_counts[il].size() <= e) out_counts[il].resize((size_t) e + 1, 0);
        out_counts[il][e] = (uint64_t) c;
    }
    fclose(f);
    return true;
}

bool SpillMoe::save_profile(const std::string & path) const {
    FILE * f = fopen(path.c_str(), "w");
    if (!f) return false;
    for (int il = 0; il < (int) layers_.size(); ++il) {
        if (!layers_[il].valid) continue;
        for (int e = 0; e < layers_[il].spec.n_expert; ++e) {
            if (layers_[il].counts_h[e] > 0)
                fprintf(f, "%d %d %llu\n", il, e, (unsigned long long) layers_[il].counts_h[e]);
        }
    }
    fclose(f);
    return true;
}

// ---- PrefillSpan: Hot experts on HBM2 Mmqk + Cold experts streamed via async double-buffered PCIe Gen4 DMA ----
void SpillMoe::ensure_prefill_scratch(size_t max_rows, int K_in, int N_ff, bool gated,
                                      size_t max_stage_bytes, size_t max_items_ints) {
    const size_t need_yq = max_rows * q8_bytes(K_in) + 64;
    const size_t need_up = max_rows * (size_t) N_ff * sizeof(float);
    const size_t need_hq = max_rows * q8_bytes(N_ff) + 64;
    const size_t need_dn = max_rows * (size_t) K_in * sizeof(float);
    if (pf_yq_dev_.n < need_yq) pf_yq_dev_.alloc(need_yq);
    if (pf_up_dev_.n < need_up) pf_up_dev_.alloc(need_up);
    if (gated && pf_gate_dev_.n < need_up) pf_gate_dev_.alloc(need_up);
    if (pf_hq_dev_.n < need_hq) pf_hq_dev_.alloc(need_hq);
    if (pf_down_dev_.n < need_dn) pf_down_dev_.alloc(need_dn);

    if (max_items_ints > pf_items_pin_cap_) {
        const size_t cap = std::max(max_items_ints, (size_t) 65536);
        if (pf_items_pin_) { (void) hipHostFree(pf_items_pin_); pf_items_pin_ = nullptr; }
        G9_CK(hipHostMalloc((void **) &pf_items_pin_, cap * sizeof(int), hipHostMallocDefault));
        pf_items_dev_.alloc(cap * sizeof(int));
        pf_items_pin_cap_ = cap;
    }

    ensure_stage_bytes(max_stage_bytes);
}

void SpillMoe::prefill_kick_ids(const int * ids_dev, int nz, hipStream_t s) {
    if (nz <= 0) return;
    if ((size_t) nz > pf_ids_pin_cap_) {
        const size_t cap = std::max<size_t>((size_t) nz, 16384u);
        if (pf_ids_pin_) { (void) hipHostFree(pf_ids_pin_); pf_ids_pin_ = nullptr; }
        G9_CK(hipHostMalloc((void **) &pf_ids_pin_, cap * sizeof(int), hipHostMallocDefault));
        pf_ids_pin_cap_ = cap;
    }
    G9_CK(hipEventRecord(ev_ids_ready_, s));
    G9_CK(hipStreamWaitEvent(dma_stream_, ev_ids_ready_, 0));
    G9_CK(hipMemcpyAsync(pf_ids_pin_, ids_dev, (size_t) nz * sizeof(int), hipMemcpyDeviceToHost, dma_stream_));
    G9_CK(hipEventRecord(ev_ids_d2h_, dma_stream_));
}

void SpillMoe::prefill_layer(int il, const int * ids_dev, const float * wts_dev,
                             const void * x_q8_dev, int nt, int top_k,
                             float * out_dev, int64_t out_stride, bool add_to_out, hipStream_t s,
                             bool ids_kicked) {
    Layer & L = layers_[il];
    const int NE = L.spec.n_expert;
    const int K_in = L.spec.K_in;
    const int N_ff = L.spec.N_ff;
    const bool gated = L.spec.gated;
    const int nz = nt * top_k;
    st_prefill_calls_.fetch_add(1, std::memory_order_relaxed);

    mv_set_mmq_k(true);

    // Pull router ids to host: when ids_kicked==true, wait ONLY on dma_stream_ ev_ids_d2h_ (zero stall on compute stream s!)
    if (!ids_kicked) {
        prefill_kick_ids(ids_dev, nz, s);
    }
    G9_CK(hipEventSynchronize(ev_ids_d2h_));
    const int * h_ids = pf_ids_pin_;

    std::vector<int> cnt(NE, 0);
    for (int i = 0; i < nz; ++i) {
        const int e = h_ids[i];
        if (e < 0 || e >= NE) throw std::runtime_error("SpillMoe::prefill: expert id out of range");
        ++cnt[e];
    }
    for (int e = 0; e < NE; ++e) L.counts_h[e] += (uint64_t) cnt[e];

    // Pad every active expert's row count to multiple of 8 (required by Mmqk)
    std::vector<int> off(NE + 1, 0);
    for (int e = 0; e < NE; ++e) off[e + 1] = off[e] + ((cnt[e] + 7) & ~7);
    const int n_rows = off[NE];
    if (n_rows == 0) return;

    std::vector<int> cur = off;
    std::vector<int> row_to_tok((size_t) n_rows, 0);
    std::vector<int> slot_to_row((size_t) nz, 0);
    for (int i = 0; i < nz; ++i) {
        const int e = h_ids[i];
        const int r = cur[e]++;
        row_to_tok[r] = i / top_k;
        slot_to_row[i] = r;
    }

    std::vector<int> hot_exps, cold_exps;
    hot_exps.reserve(NE);
    cold_exps.reserve(NE);
    for (int e = 0; e < NE; ++e) {
        if (cnt[e] == 0) continue;
        if (L.slot_h[e] >= 0) hot_exps.push_back(e);
        else cold_exps.push_back(e);
    }

    // Staging batch size (~16 MiB default per triple-buffered slot: hits ~16+ GB/s effective DMA+pack+MMQ)
    static const size_t stage_mb = getenv("G9_SPILL_STAGE_MB") ? (size_t) std::max(2, atoi(getenv("G9_SPILL_STAGE_MB"))) : 16u;
    const size_t max_mat_raw = std::max({L.raw_up_bytes, L.raw_gate_bytes, L.raw_down_bytes});
    const size_t max_mat_v4  = std::max({L.Lu1.mat_bytes, L.Ld1.mat_bytes, gated ? L.Lg1.mat_bytes : (size_t) 0});
    const size_t per_exp_stage = std::max(max_mat_raw, max_mat_v4);
    const int batch_exps = cold_exps.empty() ? 0 : std::max(1, std::min((int) cold_exps.size(), (int) ((stage_mb << 20) / std::max<size_t>(1, per_exp_stage))));
    const size_t stage_bytes = (size_t) batch_exps * per_exp_stage;
    const int n_batches = cold_exps.empty() ? 0 : (((int) cold_exps.size() + batch_exps - 1) / batch_exps);

    // Pre-build ALL hot and cold items into one contiguous host vector, uploaded ONCE asynchronously (zero sync stalls!)
    struct ItemSlice { int off_ints = 0; int n_items = 0; bool is_mmq = false; };
    std::vector<int> all_items;
    all_items.reserve((size_t) n_rows * 2);

    auto get_mmq_cols = [](const DevMat & d) -> int {
        const int nc_iq = mmq_iq_cols(d);
        return nc_iq > 0 ? nc_iq : mv_mmq_cols(d);
    };
    auto append_items = [&](const V4Layout & L_ref, const int * exps, int count, bool use_local_idx, bool apply_slot_host) -> ItemSlice {
        ItemSlice sl;
        if (count <= 0) return sl;
        DevMat dummy{L_ref, nullptr};
        const int nc = get_mmq_cols(dummy);
        sl.is_mmq = (nc > 0);
        const int step = sl.is_mmq ? nc : mv_q8_items_nt(dummy);
        sl.off_ints = (int) all_items.size();
        for (int j = 0; j < count; ++j) {
            const int orig_e = exps[j];
            const int mat_e = use_local_idx ? j : (apply_slot_host ? L.slot_h[orig_e] : orig_e);
            const int nr_tot = off[orig_e + 1] - off[orig_e];
            for (int r = 0; r < nr_tot; r += step) {
                if (sl.is_mmq) all_items.push_back(mat_e | (std::min(step, nr_tot - r) << 16));
                else           all_items.push_back(mat_e);
                all_items.push_back(off[orig_e] + r);
            }
        }
        sl.n_items = ((int) all_items.size() - sl.off_ints) / 2;
        return sl;
    };

    // Hot item slices (for MMQ: slot_table_dev does indirection; for mv_q8_items fallback: host maps slot_h)
    auto make_hot_slice = [&](const V4Layout & L_ref) -> ItemSlice {
        if (hot_exps.empty()) return {};
        DevMat dummy{L_ref, nullptr};
        const bool is_mmq = get_mmq_cols(dummy) > 0;
        return append_items(L_ref, hot_exps.data(), (int) hot_exps.size(), false, !is_mmq);
    };
    const ItemSlice hot_up   = make_hot_slice(L.Lu1);
    const ItemSlice hot_gate = gated ? make_hot_slice(L.Lg1) : ItemSlice{};
    const ItemSlice hot_down = make_hot_slice(L.Ld1);

    std::vector<ItemSlice> cold_up_sl((size_t) n_batches);
    std::vector<ItemSlice> cold_gate_sl((size_t) (gated ? n_batches : 0));
    std::vector<ItemSlice> cold_down_sl((size_t) n_batches);
    for (int b = 0; b < n_batches; ++b) {
        const int i0 = b * batch_exps;
        const int cnt_b = std::min(batch_exps, (int) cold_exps.size() - i0);
        cold_up_sl[b] = append_items(L.Lu1, cold_exps.data() + i0, cnt_b, true, false);
        if (gated) cold_gate_sl[b] = append_items(L.Lg1, cold_exps.data() + i0, cnt_b, true, false);
        cold_down_sl[b] = append_items(L.Ld1, cold_exps.data() + i0, cnt_b, true, false);
    }

    ensure_prefill_scratch((size_t) n_rows, K_in, N_ff, gated, stage_bytes, all_items.size());
    if (pf_row_tok_dev_.n < (size_t) n_rows * 4) pf_row_tok_dev_.alloc((size_t) n_rows * 4);
    if (pf_slot_row_dev_.n < (size_t) nz * 4) pf_slot_row_dev_.alloc((size_t) nz * 4);
    if ((size_t) n_rows > pf_row_tok_pin_cap_) {
        const size_t cap = std::max<size_t>((size_t) n_rows, 32768u);
        if (pf_row_tok_pin_) { (void) hipHostFree(pf_row_tok_pin_); pf_row_tok_pin_ = nullptr; }
        G9_CK(hipHostMalloc((void **) &pf_row_tok_pin_, cap * sizeof(int), hipHostMallocDefault));
        pf_row_tok_pin_cap_ = cap;
    }
    if ((size_t) nz > pf_slot_row_pin_cap_) {
        const size_t cap = std::max<size_t>((size_t) nz, 16384u);
        if (pf_slot_row_pin_) { (void) hipHostFree(pf_slot_row_pin_); pf_slot_row_pin_ = nullptr; }
        G9_CK(hipHostMalloc((void **) &pf_slot_row_pin_, cap * sizeof(int), hipHostMallocDefault));
        pf_slot_row_pin_cap_ = cap;
    }

    memcpy(pf_row_tok_pin_, row_to_tok.data(), (size_t) n_rows * 4);
    memcpy(pf_slot_row_pin_, slot_to_row.data(), (size_t) nz * 4);
    G9_CK(hipMemcpyAsync(pf_row_tok_dev_.p, pf_row_tok_pin_, (size_t) n_rows * 4, hipMemcpyHostToDevice, s));
    G9_CK(hipMemcpyAsync(pf_slot_row_dev_.p, pf_slot_row_pin_, (size_t) nz * 4, hipMemcpyHostToDevice, s));
    if (!all_items.empty()) {
        memcpy(pf_items_pin_, all_items.data(), all_items.size() * sizeof(int));
        G9_CK(hipMemcpyAsync(pf_items_dev_.p, pf_items_pin_, all_items.size() * sizeof(int), hipMemcpyHostToDevice, s));
    }

    launch_spill_pf_rows(x_q8_dev, pf_row_tok_dev_.as<int>(), n_rows, (int) (q8_bytes(K_in) / 4), pf_yq_dev_.p, s);

    auto run_slice = [&](const DevMat & W, const ItemSlice & sl, const int * slot_tbl,
                         const void * y_in, int64_t ys, float * y_out, int64_t os) {
        if (sl.n_items <= 0) return;
        const int * d_it = pf_items_dev_.as<int>() + sl.off_ints;
        if (sl.is_mmq) {
            const int nc_iq = mmq_iq_cols(W);
            if (nc_iq > 0) launch_mmq_iq(W, nc_iq, d_it, sl.n_items, y_in, ys, y_out, os, s, slot_tbl);
            else           mv_mmq_items_slots(W, slot_tbl, d_it, sl.n_items, y_in, ys, y_out, os, s);
        } else {
            mv_q8_items(W, d_it, sl.n_items, y_in, ys, y_out, os, s);
        }
    };

    // Triple-buffered DMA helpers: CPU memcpy (buf+1), PCIe Gen4 DMA (buf), GPU pack+MMQ (buf-1) overlap 100%!
    int ping = 0;
    if (n_batches > 0) {
        for (int i = 0; i < PF_RING; ++i) {
            G9_CK(hipEventRecord(dma_ev_[i], dma_stream_));
            G9_CK(hipEventRecord(comp_ev_[i], s));
        }
    }

    auto kickoff_dma = [&](int buf, int b, size_t raw_off_in_exp, size_t raw_mat_b) {
        const int i0 = b * batch_exps;
        const int cnt_b = std::min(batch_exps, (int) cold_exps.size() - i0);
        const size_t xfer_bytes = (size_t) cnt_b * raw_mat_b;
        // Wait only for prior DMA out of stage_pin_[buf] to finish before CPU refills stage_pin_[buf]
        G9_CK(hipEventSynchronize(dma_ev_[buf]));
        parallel_copy_cold(L.cold_ram.ptr, L.raw_exp_bytes, raw_off_in_exp, raw_mat_b,
                           L.cpu_slot.data(), cold_exps.data() + i0, cnt_b, stage_pin_[buf]);
        // GPU-side stream wait (non-blocking on CPU!) ensures stage_raw_dev_[buf] isn't overwritten before prior pack finishes
        G9_CK(hipStreamWaitEvent(dma_stream_, comp_ev_[buf], 0));
        G9_CK(hipMemcpyAsync(stage_raw_dev_[buf].p, stage_pin_[buf], xfer_bytes, hipMemcpyHostToDevice, dma_stream_));
        G9_CK(hipEventRecord(dma_ev_[buf], dma_stream_));
        st_prefill_dma_bytes_.fetch_add(xfer_bytes, std::memory_order_relaxed);
    };

    auto finish_cold_proj = [&](const V4Layout & L1, size_t raw_off_in_exp, size_t raw_mat_b,
                                const std::vector<ItemSlice> & slices,
                                const void * y_in, int64_t ys, float * y_out, int64_t os,
                                bool first_already_kicked, int first_buf,
                                bool prefetch_next_proj, size_t next_raw_off, size_t next_raw_mat_b, int & next_buf_out) {
        if (n_batches <= 0) return;
        const auto t_dma0 = std::chrono::steady_clock::now();
        int cur_buf = first_buf;
        if (!first_already_kicked) {
            cur_buf = (ping++) % PF_RING;
            kickoff_dma(cur_buf, 0, raw_off_in_exp, raw_mat_b);
        }
        for (int b = 0; b < n_batches; ++b) {
            const int i0 = b * batch_exps;
            const int cnt_b = std::min(batch_exps, (int) cold_exps.size() - i0);
            // Submit GPU compute for batch b FIRST (non-blocking!) so GPU + DMA run immediately while CPU stages batch b+1
            G9_CK(hipStreamWaitEvent(s, dma_ev_[cur_buf], 0));
            launch_v4_pack_batch(L1, cnt_b, stage_raw_dev_[cur_buf].as<uint8_t>(), stage_v4_dev_[cur_buf].as<uint8_t>(), s);
            V4Layout Lb = L1;
            Lb.n_mat = cnt_b;
            Lb.bytes = Lb.mat_bytes * (size_t) cnt_b;
            DevMat Wb{Lb, stage_v4_dev_[cur_buf].as<uint8_t>()};
            run_slice(Wb, slices[b], nullptr, y_in, ys, y_out, os);
            G9_CK(hipEventRecord(comp_ev_[cur_buf], s));

            int nxt_buf = -1;
            if (b + 1 < n_batches) {
                nxt_buf = (ping++) % PF_RING;
                kickoff_dma(nxt_buf, b + 1, raw_off_in_exp, raw_mat_b);
            } else if (prefetch_next_proj) {
                next_buf_out = (ping++) % PF_RING;
                kickoff_dma(next_buf_out, 0, next_raw_off, next_raw_mat_b);
            }
            cur_buf = nxt_buf;
        }
        const auto us = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t_dma0).count();
        st_prefill_dma_us_.fetch_add(us, std::memory_order_relaxed);
    };

    const int * slots = L.slot_table_dev.as<int>();

    // 1. UP (and GATE): kick off cold UP batch 0 DMA FIRST so it overlaps 100% with GPU hot UP + GATE!
    int up_first_buf = 0;
    if (n_batches > 0) {
        up_first_buf = (ping++) % PF_RING;
        kickoff_dma(up_first_buf, 0, 0, L.raw_up_bytes);
    }
    if (!hot_exps.empty()) {
        run_slice(L.W_up, hot_up, slots, pf_yq_dev_.p, K_in / QK8, pf_up_dev_.as<float>(), N_ff);
        if (gated) run_slice(L.W_gate, hot_gate, slots, pf_yq_dev_.p, K_in / QK8, pf_gate_dev_.as<float>(), N_ff);
    }
    int gate_first_buf = 0, dummy_buf = 0;
    if (n_batches > 0) {
        finish_cold_proj(L.Lu1, 0, L.raw_up_bytes, cold_up_sl, pf_yq_dev_.p, K_in / QK8, pf_up_dev_.as<float>(), N_ff,
                         true, up_first_buf, gated, L.raw_up_bytes, L.raw_gate_bytes, gate_first_buf);
        if (gated) {
            finish_cold_proj(L.Lg1, L.raw_up_bytes, L.raw_gate_bytes, cold_gate_sl, pf_yq_dev_.p, K_in / QK8, pf_gate_dev_.as<float>(), N_ff,
                             true, gate_first_buf, false, 0, 0, dummy_buf);
        }
    }

    // 2. Activation + q8_1 quantization on GPU
    launch_spill_pf_act_q8(pf_up_dev_.as<float>(), gated ? pf_gate_dev_.as<float>() : nullptr,
                           n_rows, N_ff, gated, L.spec.clamp, pf_hq_dev_.p, s);

    // 3. DOWN: kick off cold DOWN batch 0 DMA FIRST so it overlaps with k_spill_pf_act_q8 + GPU hot DOWN!
    int dn_first_buf = 0;
    const size_t dn_off = L.raw_up_bytes + L.raw_gate_bytes;
    if (n_batches > 0) {
        dn_first_buf = (ping++) % PF_RING;
        kickoff_dma(dn_first_buf, 0, dn_off, L.raw_down_bytes);
    }
    if (!hot_exps.empty()) {
        run_slice(L.W_down, hot_down, slots, pf_hq_dev_.p, N_ff / QK8, pf_down_dev_.as<float>(), K_in);
    }
    if (n_batches > 0) {
        finish_cold_proj(L.Ld1, dn_off, L.raw_down_bytes, cold_down_sl, pf_hq_dev_.p, N_ff / QK8, pf_down_dev_.as<float>(), K_in,
                         true, dn_first_buf, false, 0, 0, dummy_buf);
    }

    // 4. Weighted scatter back to token output
    launch_spill_pf_scatter(pf_down_dev_.as<float>(), pf_slot_row_dev_.as<int>(), wts_dev,
                            nt, top_k, K_in, out_dev, out_stride, add_to_out, s);
}

SpillStats SpillMoe::stats() const {
    SpillStats st;
    st.decode_calls      = st_decode_calls_.load(std::memory_order_relaxed);
    st.decode_rings      = st_decode_rings_.load(std::memory_order_relaxed);
    st.hot_expert_hits   = st_hot_hits_.load(std::memory_order_relaxed);
    st.cold_expert_runs  = st_cold_runs_.load(std::memory_order_relaxed);
    st.promotions        = st_promotions_.load(std::memory_order_relaxed);
    st.timeouts          = st_timeouts_.load(std::memory_order_relaxed);
    st.cpu_compute_ms    = (double) st_cpu_us_.load(std::memory_order_relaxed) * 1e-3;
    st.prefill_calls     = st_prefill_calls_.load(std::memory_order_relaxed);
    st.prefill_dma_bytes = st_prefill_dma_bytes_.load(std::memory_order_relaxed);
    st.prefill_dma_ms    = (double) st_prefill_dma_us_.load(std::memory_order_relaxed) * 1e-3;
    return st;
}

void SpillMoe::print_stats() const {
    const SpillStats st = stats();
    fprintf(stderr, "SpillMoe: VRAM=%.2f GB, HostRAM=%.2f GB (0 GTT), threads=%d | "
            "decode=%llu (rings=%llu, cold_exps=%llu, cpu=%.1f ms, %.3f ms/ring, promos=%llu, timeouts=%llu) | "
            "prefill=%llu (DMA=%.2f GB in %.1f ms = %.1f GB/s)\n",
            total_vram_bytes_ / 1e9, total_ram_bytes_ / 1e9, n_threads_,
            (unsigned long long) st.decode_calls, (unsigned long long) st.decode_rings,
            (unsigned long long) st.cold_expert_runs, st.cpu_compute_ms,
            st.decode_rings ? st.cpu_compute_ms / (double) st.decode_rings : 0.0,
            (unsigned long long) st.promotions, (unsigned long long) st.timeouts,
            (unsigned long long) st.prefill_calls, st.prefill_dma_bytes / 1e9, st.prefill_dma_ms,
            st.prefill_dma_ms > 0.0 ? (st.prefill_dma_bytes / 1e9) / (st.prefill_dma_ms * 1e-3) : 0.0);
}

} // namespace g9
