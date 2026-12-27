// GPU kernels for SpillMoe:
//   - k_spill_ring: inspects router ids against fixed slot_table_dev, counts hits, copies x_in + cold list to coherent
//     SpillMailbox and rings ring_ticket (only when n_cold > 0). 100% HIP-Graph safe!
//   - k_spill_merge: polls done_ticket with safety timeout (prevents GPU wedge), invalidates L1, merges out_host into out.
//   - k_v4_pack_batch: transposes raw GGUF expert matrices into v4 layout directly in HBM2 at ~500+ GB/s for PrefillSpan.
//   - k_spill_pf_rows / k_spill_pf_act_q8 / k_spill_pf_scatter: prefill gather, activation+q8_1, weighted scatter.
#include "spill_moe.h"
#include "common.cuh"
#include <cmath>

namespace g9 {

namespace {

// 1 block of 256 threads: inspects top_k * nt routed ids, updates hit_counts, packs cold experts into mailbox,
// copies x_in to coherent host memory and increments ring_ticket with system-scope release semantics.
__global__ void __launch_bounds__(256) k_spill_ring(
        SpillMailbox * __restrict__ box,
        uint64_t * __restrict__ expected_ticket_dev,
        int * __restrict__ has_cold_dev,
        const int * __restrict__ slot_table,
        uint32_t * __restrict__ hit_counts,
        const int * __restrict__ ids,
        const float * __restrict__ wts,
        const float * __restrict__ x_fp32,
        int layer_id, int nt, int top_k, int k_dim) {
    __shared__ int s_ncold;
    const int tid = threadIdx.x;
    if (tid == 0) s_ncold = 0;
    __syncthreads();

    const int nz = nt * top_k;
    if (tid < nz) {
        const int e = ids[tid];
        if (hit_counts) atomicAdd(&hit_counts[e], 1u);
        const int slot = slot_table[e];
        if (slot < 0) {
            const int idx = atomicAdd(&s_ncold, 1);
            if (idx < SPILL_MAX_NT * SPILL_MAX_K) {
                box->cold_tok[idx] = tid / top_k;
                box->cold_ids[idx] = e;
                box->cold_wts[idx] = wts[tid];
            }
        }
    }
    __syncthreads();

    const int nc = s_ncold;
    if (nc == 0) {
        if (tid == 0) *has_cold_dev = 0;
        return;
    }

    // Copy nt * k_dim activation floats into coherent mailbox (typically 3-12 KB -> <0.5 us over PCIe Gen4)
    const int total_f = nt * k_dim;
    for (int i = tid; i < total_f; i += 256) {
        box->x_in[i] = x_fp32[i];
    }
    if (tid == 0) {
        box->layer_id = layer_id;
        box->nt = nt;
        box->k_dim = k_dim;
        box->n_cold = nc;
        *has_cold_dev = 1;
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        const uint64_t prev = __hip_atomic_fetch_add(&box->ring_ticket, 1ULL, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        *expected_ticket_dev = prev + 1ULL;
    }
}

// 1 block of 256 threads: fast-exits if *has_cold_dev == 0; otherwise polls box->done_ticket >= *expected_ticket_dev
// with bounded spin timeout, invalidates L1, and adds/overwrites box->out_host into GPU out_dev.
__global__ void __launch_bounds__(256) k_spill_merge(
        SpillMailbox * __restrict__ box,
        const uint64_t * __restrict__ expected_ticket_dev,
        const int * __restrict__ has_cold_dev,
        float * __restrict__ out,
        int64_t out_stride,
        int nt, int k_dim,
        int overwrite_out,
        uint64_t max_spin_iters) {
    __shared__ int s_cold;
    __shared__ int s_timed_out;
    const int tid = threadIdx.x;
    if (tid == 0) {
        s_cold = *has_cold_dev;
        s_timed_out = 0;
        if (s_cold) {
            const uint64_t target = *expected_ticket_dev;
            uint64_t iters = 0;
            while (__hip_atomic_load(&box->done_ticket, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < target) {
                __builtin_amdgcn_s_sleep(2);
                if (++iters >= max_spin_iters) {
                    __hip_atomic_store(&box->gpu_timeout_flag, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_timed_out = 1;
                    break;
                }
            }
        }
    }
    __syncthreads();

    if (!s_cold) {
        if (overwrite_out) {
            const int total_f = nt * k_dim;
            for (int i = tid; i < total_f; i += 256) {
                const int t = i / k_dim, r = i % k_dim;
                out[(int64_t) t * out_stride + r] = 0.0f;
            }
        }
        return;
    }
    if (s_timed_out) return;

    __builtin_amdgcn_buffer_wbinvl1();
    const int total_f = nt * k_dim;
    for (int i = tid; i < total_f; i += 256) {
        const int t = i / k_dim, r = i % k_dim;
        const float v = box->out_host[i];
        float * dst = out + (int64_t) t * out_stride + r;
        if (overwrite_out) *dst = v;
        else *dst += v;
    }
}

// GPU v4 repacker for PrefillSpan: converts raw GGUF row-major matrices in HBM2 to v4 layout at HBM2 speed.
// Bit-for-bit identical to CPU v4_pack (src/core/repack.cpp).
// Grid: (n_rg, n_mat_batch), Block: 256 (4 waves of 64 lanes; lane = row within 64-row group).
__global__ void __launch_bounds__(256) k_v4_pack_batch(
        const uint8_t * __restrict__ src_raw,
        uint8_t * __restrict__ dst_v4,
        int N, size_t rb, int nsb_full, int W, int W_tail,
        size_t rg_bytes, size_t mat_bytes) {
    const int rg = blockIdx.x;
    const int m  = blockIdx.y;
    const int lane = threadIdx.x & 63;
    const int wgrp = threadIdx.x >> 6;
    const int row  = rg * 64 + lane;
    const int Q = W / 4;
    const int W_total = nsb_full * W + W_tail;
    const uint8_t * rsrc = (row < N) ? (src_raw + ((size_t) m * (size_t) N + (size_t) row) * rb) : nullptr;
    uint8_t * mdst = dst_v4 + (size_t) m * mat_bytes + (size_t) rg * rg_bytes;

    for (int wi = wgrp; wi < W_total; wi += 4) {
        const int sb = wi / W;
        const int w  = wi % W;
        uint32_t val = 0u;
        if (rsrc) {
            const size_t o = (size_t) wi * 4;
            if (o + 4 <= rb) {
                if (((uintptr_t) (rsrc + o) & 3u) == 0u) {
                    val = *(const uint32_t *) (rsrc + o);
                } else if (((uintptr_t) (rsrc + o) & 1u) == 0u) {
                    const uint16_t lo = *(const uint16_t *) (rsrc + o);
                    const uint16_t hi = *(const uint16_t *) (rsrc + o + 2);
                    val = (uint32_t) lo | ((uint32_t) hi << 16);
                } else {
                    val = (uint32_t) rsrc[o + 0]
                        | ((uint32_t) rsrc[o + 1] << 8)
                        | ((uint32_t) rsrc[o + 2] << 16)
                        | ((uint32_t) rsrc[o + 3] << 24);
                }
            } else {
                for (size_t b = 0; o + b < rb; ++b) val |= (uint32_t) rsrc[o + b] << (8 * b);
            }
        }
        size_t dst_off = (size_t) sb * (size_t) W * 256;
        if (sb >= nsb_full) {
            dst_off += (size_t) w * 256 + (size_t) lane * 4;
        } else if (w < 4 * Q) {
            dst_off += (size_t) (w / 4) * 1024 + (size_t) lane * 16 + (size_t) (w % 4) * 4;
        } else {
            dst_off += (size_t) Q * 1024 + (size_t) (w - 4 * Q) * 256 + (size_t) lane * 4;
        }
        *(uint32_t *) (mdst + dst_off) = val;
    }
}

// GPU v4 unpacker (exact inverse of k_v4_pack_batch): unpacks HBM2 v4 expert matrices back to raw GGUF row-major
// bytes in HBM2 so expert eviction streams over PCIe Gen4 D2H with ZERO disk I/O!
__global__ void __launch_bounds__(256) k_v4_unpack_batch(
        const uint8_t * __restrict__ src_v4,
        uint8_t * __restrict__ dst_raw,
        int N, size_t rb, int nsb_full, int W, int W_tail,
        size_t rg_bytes, size_t mat_bytes) {
    const int rg = blockIdx.x;
    const int m  = blockIdx.y;
    const int lane = threadIdx.x & 63;
    const int wgrp = threadIdx.x >> 6;
    const int row  = rg * 64 + lane;
    if (row >= N) return;
    const int Q = W / 4;
    const int W_total = nsb_full * W + W_tail;
    const uint8_t * msrc = src_v4 + (size_t) m * mat_bytes + (size_t) rg * rg_bytes;
    uint8_t * rdst = dst_raw + ((size_t) m * (size_t) N + (size_t) row) * rb;

    for (int wi = wgrp; wi < W_total; wi += 4) {
        const int sb = wi / W;
        const int w  = wi % W;
        size_t src_off = (size_t) sb * (size_t) W * 256;
        if (sb >= nsb_full) {
            src_off += (size_t) w * 256 + (size_t) lane * 4;
        } else if (w < 4 * Q) {
            src_off += (size_t) (w / 4) * 1024 + (size_t) lane * 16 + (size_t) (w % 4) * 4;
        } else {
            src_off += (size_t) Q * 1024 + (size_t) (w - 4 * Q) * 256 + (size_t) lane * 4;
        }
        const uint32_t val = *(const uint32_t *) (msrc + src_off);
        const size_t o = (size_t) wi * 4;
        if (o + 4 <= rb) {
            if (((uintptr_t) (rdst + o) & 3u) == 0u) {
                *(uint32_t *) (rdst + o) = val;
            } else if (((uintptr_t) (rdst + o) & 1u) == 0u) {
                *(uint16_t *) (rdst + o)     = (uint16_t) (val & 0xFFFFu);
                *(uint16_t *) (rdst + o + 2) = (uint16_t) (val >> 16);
            } else {
                rdst[o + 0] = (uint8_t) (val & 0xFFu);
                rdst[o + 1] = (uint8_t) ((val >> 8) & 0xFFu);
                rdst[o + 2] = (uint8_t) ((val >> 16) & 0xFFu);
                rdst[o + 3] = (uint8_t) ((val >> 24) & 0xFFu);
            }
        } else {
            for (size_t b = 0; o + b < rb; ++b) rdst[o + b] = (uint8_t) ((val >> (8 * b)) & 0xFFu);
        }
    }
}

// Gather q8_1 token rows into expert-grouped prefill order (row -> token id).
// Grid: n_rows, Block: 256.
__global__ void __launch_bounds__(256) k_spill_pf_rows(
        const uint32_t * __restrict__ src,
        const int * __restrict__ row_to_tok,
        int n_words,
        uint32_t * __restrict__ dst) {
    const int row = blockIdx.x;
    const int tok = row_to_tok[row];
    const uint32_t * s = src + (size_t) tok * (size_t) n_words;
    uint32_t * d = dst + (size_t) row * (size_t) n_words;
    for (int i = threadIdx.x; i < n_words; i += 256) d[i] = s[i];
}

// Prefill activation (ReLU2+clamp or SwiGLU) + direct quantization to block_q8_1.
// Grid: ((N_ff + 255) / 256, n_rows), Block: 256. (N_ff % 32 == 0).
__global__ void __launch_bounds__(256) k_spill_pf_act_q8(
        const float * __restrict__ up,
        const float * __restrict__ gate,
        int N_ff, int gated, float clamp,
        block_q8_1 * __restrict__ hq) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    if (col >= N_ff) return;
    const int row = blockIdx.y;
    const int64_t idx = (int64_t) row * N_ff + col;
    float v = 0.0f;
    if (gated) {
        const float g = gate[idx];
        v = (g / (1.0f + expf(-g))) * up[idx];
    } else {
        const float u = up[idx];
        const float r = u > 0.0f ? (clamp > 0.0f ? clamp * tanhf(u / clamp) : u) : 0.0f;
        v = r * r;
    }
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    int sum = (int) q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    block_q8_1 * b = hq + (int64_t) row * (N_ff / 32) + (col >> 5);
    b->qs[col & 31] = q;
    if ((col & 31) == 0) b->ds = make_half2(d, d * (float) sum);
}

// Prefill weighted scatter from expert-grouped down outputs back to token order.
// Grid: ((K_in + 255) / 256, nt), Block: 256.
__global__ void __launch_bounds__(256) k_spill_pf_scatter(
        const float * __restrict__ down,
        const int * __restrict__ slot_to_row,
        const float * __restrict__ wts,
        int top_k, int K_in,
        float * __restrict__ out, int64_t out_stride, int add_to_out) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    if (col >= K_in) return;
    const int t = blockIdx.y;
    float acc = 0.0f;
    const int base = t * top_k;
    for (int k = 0; k < top_k; ++k) {
        const int r = slot_to_row[base + k];
        acc += wts[base + k] * down[(int64_t) r * K_in + col];
    }
    float * dst = out + (int64_t) t * out_stride + col;
    if (add_to_out) *dst += acc;
    else *dst = acc;
}

} // namespace

void launch_spill_ring(SpillMailbox * box_dev, uint64_t * expected_ticket_dev, int * has_cold_dev,
                       const int * slot_table_dev, uint32_t * hit_counts_dev,
                       const int * ids_dev, const float * wts_dev, const float * x_fp32_dev,
                       int layer_id, int nt, int top_k, int k_dim, hipStream_t s) {
    k_spill_ring<<<1, 256, 0, s>>>(box_dev, expected_ticket_dev, has_cold_dev,
                                   slot_table_dev, hit_counts_dev, ids_dev, wts_dev, x_fp32_dev,
                                   layer_id, nt, top_k, k_dim);
}

void launch_spill_merge(SpillMailbox * box_dev, const uint64_t * expected_ticket_dev, const int * has_cold_dev,
                        float * out_dev, int64_t out_stride, int nt, int k_dim,
                        int overwrite_out, uint64_t max_spin_iters, hipStream_t s) {
    k_spill_merge<<<1, 256, 0, s>>>(box_dev, expected_ticket_dev, has_cold_dev,
                                    out_dev, out_stride, nt, k_dim, overwrite_out, max_spin_iters);
}

void launch_v4_pack_batch(const V4Layout & L, int n_mat_batch, const uint8_t * raw_dev, uint8_t * v4_dev, hipStream_t s) {
    if (n_mat_batch < 1) return;
    const size_t rb = (size_t) (L.K / L.blck) * (size_t) L.bs;
    k_v4_pack_batch<<<dim3((unsigned) L.n_rg, (unsigned) n_mat_batch), 256, 0, s>>>(
        raw_dev, v4_dev, (int) L.N, rb, (int) L.nsb_full, L.W, L.W_tail, L.rg_bytes, L.mat_bytes);
}

void launch_v4_unpack_batch(const V4Layout & L, int n_mat_batch, const uint8_t * v4_dev, uint8_t * raw_dev, hipStream_t s) {
    if (n_mat_batch < 1) return;
    const size_t rb = (size_t) (L.K / L.blck) * (size_t) L.bs;
    k_v4_unpack_batch<<<dim3((unsigned) L.n_rg, (unsigned) n_mat_batch), 256, 0, s>>>(
        v4_dev, raw_dev, (int) L.N, rb, (int) L.nsb_full, L.W, L.W_tail, L.rg_bytes, L.mat_bytes);
}

void launch_spill_pf_act_q8(const float * up_dev, const float * gate_dev, int n_rows, int N_ff,
                            bool gated, float clamp, void * hq_dev, hipStream_t s) {
    if (n_rows < 1) return;
    k_spill_pf_act_q8<<<dim3((unsigned) ((N_ff + 255) / 256), (unsigned) n_rows), 256, 0, s>>>(
        up_dev, gate_dev, N_ff, gated ? 1 : 0, clamp, (block_q8_1 *) hq_dev);
}

void launch_spill_pf_rows(const void * x_q8_dev, const int * row_to_tok_dev, int n_rows, int n_words_per_row,
                          void * y_gathered_dev, hipStream_t s) {
    if (n_rows < 1) return;
    k_spill_pf_rows<<<(unsigned) n_rows, 256, 0, s>>>(
        (const uint32_t *) x_q8_dev, row_to_tok_dev, n_words_per_row, (uint32_t *) y_gathered_dev);
}

void launch_spill_pf_scatter(const float * down_dev, const int * slot_to_row_dev, const float * wts_dev,
                             int nt, int top_k, int K_in, float * out_dev, int64_t out_stride,
                             bool add_to_out, hipStream_t s) {
    if (nt < 1) return;
    k_spill_pf_scatter<<<dim3((unsigned) ((K_in + 255) / 256), (unsigned) nt), 256, 0, s>>>(
        down_dev, slot_to_row_dev, wts_dev, top_k, K_in, out_dev, out_stride, add_to_out ? 1 : 0);
}

} // namespace g9
