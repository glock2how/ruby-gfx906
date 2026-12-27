// Fused slot-table-aware MoE decode/verify kernels for IQ3/IQ2 (+ IQ4_XS / Q4_K / Q5_K / Q6_K / Q3_K / Q2_K / Q8_0 / MXFP4).
// Compiled with -ffp-contract=off so every Fast<T> / block_dot<T> sum matches k_mv_fast / k_mv_q8 bit-for-bit.
#include "common.cuh"
#include "vecdotq.cuh"
#include "moe_iq.h"
#include "device.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace g9 {

namespace {

template <ggml_type T> struct QT;
#define G9_MIQ_QT(T, BLK, VD, VDR) template <> struct QT<T> { \
    static constexpr int bs = sizeof(BLK); static constexpr int qk = ggml_cuda_type_traits<T>::qk; \
    static constexpr int qi = ggml_cuda_type_traits<T>::qi; static constexpr int vdr = VDR; \
    static __device__ __forceinline__ float vd(const void * x, const block_q8_1 * y, int iqs) { return VD(x, y, 0, iqs); } };
G9_MIQ_QT(GGML_TYPE_Q8_0,    block_q8_0,    vec_dot_q8_0_q8_1,    VDR_Q8_0_Q8_1_MMVQ)
G9_MIQ_QT(GGML_TYPE_MXFP4,   block_mxfp4,   vec_dot_mxfp4_q8_1,   VDR_MXFP4_Q8_1_MMVQ)
G9_MIQ_QT(GGML_TYPE_NVFP4,   block_nvfp4,   vec_dot_nvfp4_q8_1,   VDR_NVFP4_Q8_1_MMVQ)
G9_MIQ_QT(GGML_TYPE_Q2_K,    block_q2_K,    vec_dot_q2_K_q8_1,    VDR_Q2_K_Q8_1_MMVQ)
G9_MIQ_QT(GGML_TYPE_Q3_K,    block_q3_K,    vec_dot_q3_K_q8_1,    VDR_Q3_K_Q8_1_MMVQ)
G9_MIQ_QT(GGML_TYPE_Q4_K,    block_q4_K,    vec_dot_q4_K_q8_1,    VDR_Q4_K_Q8_1_MMVQ)
G9_MIQ_QT(GGML_TYPE_Q5_K,    block_q5_K,    vec_dot_q5_K_q8_1,    VDR_Q5_K_Q8_1_MMVQ)
G9_MIQ_QT(GGML_TYPE_Q6_K,    block_q6_K,    vec_dot_q6_K_q8_1,    VDR_Q6_K_Q8_1_MMVQ)
G9_MIQ_QT(GGML_TYPE_IQ2_XXS, block_iq2_xxs, vec_dot_iq2_xxs_q8_1, VDR_IQ2_XXS_Q8_1_MMVQ)
G9_MIQ_QT(GGML_TYPE_IQ2_XS,  block_iq2_xs,  vec_dot_iq2_xs_q8_1,  VDR_IQ2_XS_Q8_1_MMVQ)
G9_MIQ_QT(GGML_TYPE_IQ2_S,   block_iq2_s,   vec_dot_iq2_s_q8_1,   VDR_IQ2_S_Q8_1_MMVQ)
G9_MIQ_QT(GGML_TYPE_IQ3_XXS, block_iq3_xxs, vec_dot_iq3_xxs_q8_1, VDR_IQ3_XXS_Q8_1_MMVQ)
G9_MIQ_QT(GGML_TYPE_IQ3_S,   block_iq3_s,   vec_dot_iq3_s_q8_1,   VDR_IQ3_S_Q8_1_MMVQ)
G9_MIQ_QT(GGML_TYPE_IQ4_NL,  block_iq4_nl,  vec_dot_iq4_nl_q8_1,  VDR_IQ4_NL_Q8_1_MMVQ)
G9_MIQ_QT(GGML_TYPE_IQ4_XS,  block_iq4_xs,  vec_dot_iq4_xs_q8_1,  VDR_IQ4_XS_Q8_1_MMVQ)
#undef G9_MIQ_QT

static constexpr int g_of(int bs) { return bs % 4 == 0 ? 1 : bs % 2 == 0 ? 2 : 4; }

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
#define GAS __attribute__((address_space(1)))

template <int W>
static __device__ __forceinline__ void load_sb(const uint8_t * sb, int lane, uint32_t (&wv)[W]) {
    constexpr int Q = W / 4, R = W % 4;
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        const u32x4 v = __builtin_nontemporal_load((const GAS u32x4 *) (sb + q * 1024) + lane);
        wv[4 * q + 0] = v.x; wv[4 * q + 1] = v.y; wv[4 * q + 2] = v.z; wv[4 * q + 3] = v.w;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) wv[4 * Q + r] = __builtin_nontemporal_load((const GAS uint32_t *) (sb + Q * 1024 + r * 256) + lane);
}

template <ggml_type T>
static __device__ __forceinline__ float block_dot(const void * x, const block_q8_1 * y) {
    float s = 0.0f;
#pragma unroll
    for (int kqs = 0; kqs < QT<T>::qi; kqs += QT<T>::vdr) s += QT<T>::vd(x, y, kqs);
    return s;
}

#define G9_FAST_HELPERS_ONLY
#include "mv_fast.inc"
#undef G9_FAST_HELPERS_ONLY

// 32-lane DPP max/sum for direct block_q8_1 quantization (bit-identical to k_quantize_q8_1)
template <int CTRL> static __device__ __forceinline__ int miq_dppi(int v) {
    return __builtin_amdgcn_update_dpp(0, v, CTRL, 0xf, 0xf, false);
}
static __device__ __forceinline__ float miq_max32(float v) {
    v = fmaxf(v, __int_as_float(miq_dppi<0xB1>(__float_as_int(v))));
    v = fmaxf(v, __int_as_float(miq_dppi<0x4E>(__float_as_int(v))));
    v = fmaxf(v, __int_as_float(miq_dppi<0x124>(__float_as_int(v))));
    v = fmaxf(v, __int_as_float(miq_dppi<0x128>(__float_as_int(v))));
    return fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F)));
}
static __device__ __forceinline__ int miq_sum32(int v) {
    v += miq_dppi<0xB1>(v);
    v += miq_dppi<0x4E>(v);
    v += miq_dppi<0x124>(v);
    v += miq_dppi<0x128>(v);
    return v + __builtin_amdgcn_ds_swizzle(v, 0x401F);
}
static __device__ __forceinline__ void miq_store_q8_1(float v, block_q8_1 * __restrict__ row, int col) {
    const float amax = miq_max32(fabsf(v));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    const int sum = miq_sum32((int) q);
    block_q8_1 * b = row + (col >> 5);
    b->qs[col & 31] = q;
    if ((col & 31) == 0) b->ds = make_half2(d, d * (float) sum);
}

// One wave's split-K partial dot product for one matrix row group (bit-identical to k_mv_fast / k_mv_q8)
template <ggml_type T>
static __device__ __forceinline__ float miq_wave_dot(const uint8_t * base, const block_q8_1 * y,
        int nsb_full, int rem, int W_tail, int wave, int S, int lane, const uint32_t * lds) {
    constexpr int BS = QT<T>::bs, G = g_of(BS), W = G * BS / 4, BPQ = QT<T>::qk / QK8_1;
    float acc = 0.0f;
    if constexpr (Fast<T>::ok) {
        const CAS int * y0 = (const CAS int *) y;
        float acc1[1] = {0.0f};
#pragma clang loop unroll(disable)
        for (int j = wave; j < nsb_full; j += S) {
            const int ju = __builtin_amdgcn_readfirstlane(j);
            fast_blocks<T, 1, 0, 0, G, BS, BPQ, W>(base + (size_t) ju * W * 256, lane, y0, 0, (int64_t) ju * G * BPQ, acc1, lds);
        }
        if (rem && wave == nsb_full % S) {
            const uint8_t * sb = base + (size_t) nsb_full * W * 256;
            fast_blocks_tail1<T, 0, G, BS, BPQ, W>(sb, lane, y0 + (int64_t) nsb_full * G * BPQ * 9, acc1[0], lds, rem, W_tail);
        }
        acc = acc1[0];
    } else {
#pragma clang loop unroll(disable)
        for (int j = wave; j < nsb_full; j += S) {
            uint32_t wv[W];
            load_sb<W>(base + (size_t) j * W * 256, lane, wv);
#pragma unroll
            for (int b = 0; b < G; ++b)
                acc += block_dot<T>((const uint8_t *) wv + b * BS, y + (int64_t) (j * G + b) * BPQ);
        }
        if (rem && wave == nsb_full % S) {
            uint32_t wv[W];
            const uint8_t * sb = base + (size_t) nsb_full * W * 256;
#pragma unroll
            for (int w = 0; w < W; ++w) wv[w] = w < W_tail ? ((const GAS uint32_t *) (sb + (size_t) w * 256))[lane] : 0u;
#pragma unroll
            for (int b = 0; b < G - 1; ++b)
                if (b < rem) acc += block_dot<T>((const uint8_t *) wv + b * BS, y + (int64_t) (nsb_full * G + b) * BPQ);
        }
    }
    return acc;
}

// ---- Multi-column grouped expert deduplication (HIP-Graph safe, 100% bit-identical to nt=1, SCR=0 <=64 VGPRs!) ----
// Loads each superblock ONCE from HBM2, then evaluates up to 4 columns using scalar Fast<T>::block with 4 scalar
// float accumulators (a0..a3) and 1 packed SGPR col4 -> zero SGPR/VGPR spill, high occupancy (WPE=3/4)!

template <ggml_type T, int BO>
static __device__ __forceinline__ void miq_fast_blk_grp4(
        const uint32_t * wv, const CAS int * y0, int64_t ys9, uint32_t col4, int cnt, int64_t yoff9,
        const uint32_t * lds, float & a0, float & a1, float & a2, float & a3) {
    a0 += Fast<T>::template block<BO>(wv, y0 + (int64_t) (col4 & 255u) * ys9 + yoff9, lds);
    if (cnt > 1) a1 += Fast<T>::template block<BO>(wv, y0 + (int64_t) ((col4 >> 8) & 255u) * ys9 + yoff9, lds);
    if (cnt > 2) a2 += Fast<T>::template block<BO>(wv, y0 + (int64_t) ((col4 >> 16) & 255u) * ys9 + yoff9, lds);
    if (cnt > 3) a3 += Fast<T>::template block<BO>(wv, y0 + (int64_t) ((col4 >> 24) & 255u) * ys9 + yoff9, lds);
}

template <ggml_type T, int B, int G, int BS, int BPQ, int W>
static __device__ __forceinline__ void miq_fast_blocks_grp4(
        const uint8_t * sb, int lane, const CAS int * y0, int64_t ys9, uint32_t col4, int cnt, int64_t yoff,
        float & a0, float & a1, float & a2, float & a3, const uint32_t * lds) {
    if constexpr (B < G) {
        uint32_t wv[W];
        load_words<W, B * BS / 4, ((B + 1) * BS + 3) / 4>(sb, lane, wv);
        miq_fast_blk_grp4<T, B * BS>(wv, y0, ys9, col4, cnt, (yoff + B * BPQ) * 9, lds, a0, a1, a2, a3);
        if constexpr (G > 1 && (T == GGML_TYPE_IQ3_XXS || T == GGML_TYPE_IQ3_S || T == GGML_TYPE_IQ2_XXS || T == GGML_TYPE_IQ2_XS || T == GGML_TYPE_IQ2_S))
            __builtin_amdgcn_sched_barrier(0);
        miq_fast_blocks_grp4<T, B + 1, G, BS, BPQ, W>(sb, lane, y0, ys9, col4, cnt, yoff, a0, a1, a2, a3, lds);
    }
}

template <ggml_type T, int B, int G, int BS, int BPQ, int W>
static __device__ __forceinline__ void miq_fast_blocks_tail_grp4(
        const uint8_t * sb, int lane, const CAS int * y0, int64_t ys9, uint32_t col4, int cnt, int64_t yoff,
        float & a0, float & a1, float & a2, float & a3, const uint32_t * lds, int rem, int W_tail) {
    if constexpr (B < G - 1) {
        if (B < rem) {
            uint32_t wv[W];
            constexpr int LO = B * BS / 4, HI = ((B + 1) * BS + 3) / 4;
#pragma unroll
            for (int w = LO; w < HI; ++w) wv[w] = w < W_tail ? ((const GAS uint32_t *) (sb + (size_t) w * 256))[lane] : 0u;
            miq_fast_blk_grp4<T, B * BS>(wv, y0, ys9, col4, cnt, (yoff + B * BPQ) * 9, lds, a0, a1, a2, a3);
            __builtin_amdgcn_sched_barrier(0);
        }
        miq_fast_blocks_tail_grp4<T, B + 1, G, BS, BPQ, W>(sb, lane, y0, ys9, col4, cnt, yoff, a0, a1, a2, a3, lds, rem, W_tail);
    }
}

template <ggml_type T>
static __device__ __forceinline__ void miq_wave_dot_grp4(
        const uint8_t * base, const block_q8_1 * y_base, int64_t y_stride, uint32_t col4, int cnt,
        int nsb_full, int rem, int W_tail, int wave, int S, int lane, const uint32_t * lds,
        float & a0, float & a1, float & a2, float & a3) {
    constexpr int BS = QT<T>::bs, G = g_of(BS), W = G * BS / 4, BPQ = QT<T>::qk / QK8_1;
    a0 = a1 = a2 = a3 = 0.0f;
    if constexpr (Fast<T>::ok) {
        const CAS int * y0 = (const CAS int *) y_base;
        const int64_t ys9 = y_stride * 9;
#pragma clang loop unroll(disable)
        for (int j = wave; j < nsb_full; j += S) {
            const int ju = __builtin_amdgcn_readfirstlane(j);
            miq_fast_blocks_grp4<T, 0, G, BS, BPQ, W>(base + (size_t) ju * W * 256, lane, y0, ys9, col4, cnt,
                                                      (int64_t) ju * G * BPQ, a0, a1, a2, a3, lds);
        }
        if (rem && wave == nsb_full % S) {
            const uint8_t * sb = base + (size_t) nsb_full * W * 256;
            miq_fast_blocks_tail_grp4<T, 0, G, BS, BPQ, W>(sb, lane, y0, ys9, col4, cnt,
                                                           (int64_t) nsb_full * G * BPQ, a0, a1, a2, a3, lds, rem, W_tail);
        }
    } else {
        const int c0 = (int) (col4 & 255u), c1 = (int) ((col4 >> 8) & 255u);
        const int c2 = (int) ((col4 >> 16) & 255u), c3 = (int) ((col4 >> 24) & 255u);
#pragma clang loop unroll(disable)
        for (int j = wave; j < nsb_full; j += S) {
            uint32_t wv[W];
            load_sb<W>(base + (size_t) j * W * 256, lane, wv);
#pragma unroll
            for (int b = 0; b < G; ++b) {
                const int64_t boff = (int64_t) (j * G + b) * BPQ;
                const uint8_t * wp = (const uint8_t *) wv + b * BS;
                a0 += block_dot<T>(wp, y_base + (int64_t) c0 * y_stride + boff);
                if (cnt > 1) a1 += block_dot<T>(wp, y_base + (int64_t) c1 * y_stride + boff);
                if (cnt > 2) a2 += block_dot<T>(wp, y_base + (int64_t) c2 * y_stride + boff);
                if (cnt > 3) a3 += block_dot<T>(wp, y_base + (int64_t) c3 * y_stride + boff);
            }
        }
        if (rem && wave == nsb_full % S) {
            uint32_t wv[W];
            const uint8_t * sb = base + (size_t) nsb_full * W * 256;
#pragma unroll
            for (int w = 0; w < W; ++w) wv[w] = w < W_tail ? ((const GAS uint32_t *) (sb + (size_t) w * 256))[lane] : 0u;
#pragma unroll
            for (int b = 0; b < G - 1; ++b) {
                if (b < rem) {
                    const int64_t boff = (int64_t) (nsb_full * G + b) * BPQ;
                    const uint8_t * wp = (const uint8_t *) wv + b * BS;
                    a0 += block_dot<T>(wp, y_base + (int64_t) c0 * y_stride + boff);
                    if (cnt > 1) a1 += block_dot<T>(wp, y_base + (int64_t) c1 * y_stride + boff);
                    if (cnt > 2) a2 += block_dot<T>(wp, y_base + (int64_t) c2 * y_stride + boff);
                    if (cnt > 3) a3 += block_dot<T>(wp, y_base + (int64_t) c3 * y_stride + boff);
                }
            }
        }
    }
}

// Single-workgroup O(nz) GPU expert grouper (< 1 us, 100% HIP-Graph safe)
__global__ void __launch_bounds__(128) k_moe_iq_dedup(
        const int * __restrict__ slot_table, const int * __restrict__ ids,
        int nt, int top_k, MoeIqDedup * __restrict__ dedup) {
    __shared__ int      s_sl[MIQ_DEDUP_MAX_G];
    __shared__ int16_t  s_map[1024];
    __shared__ int32_t  s_slot[MIQ_DEDUP_MAX_G];
    __shared__ int16_t  s_cnt[MIQ_DEDUP_MAX_G];
    __shared__ uint32_t s_zp[MIQ_DEDUP_MAX_G];
    __shared__ uint32_t s_tp[MIQ_DEDUP_MAX_G];
    __shared__ int      s_ng;

    const int tid = threadIdx.x;
    const int nz = nt * top_k;
    for (int i = tid; i < 1024; i += 128) s_map[i] = -1;
    if (tid < nz) {
        const int e = ids[tid];
        s_sl[tid] = slot_table ? slot_table[e] : e;
    }
    __syncthreads();

    if (tid == 0) {
        int ng = 0;
        int t = 0, k = 0;
        for (int z = 0; z < nz; ++z) {
            const int sl = s_sl[z];
            if (sl >= 0) {
                int g = -1;
                if (sl < 1024) {
                    g = (int) s_map[sl];
                    if (g >= 0 && s_cnt[g] >= MIQ_DEDUP_MAX_C) g = -1;
                } else {
                    for (int i = 0; i < ng; ++i) {
                        if (s_slot[i] == sl && s_cnt[i] < MIQ_DEDUP_MAX_C) { g = i; break; }
                    }
                }
                if (g < 0) {
                    g = ng++;
                    s_slot[g] = sl;
                    s_cnt[g] = 0;
                    s_zp[g] = 0u;
                    s_tp[g] = 0u;
                    if (sl < 1024) s_map[sl] = (int16_t) g;
                }
                const int c = s_cnt[g]++;
                s_zp[g] |= ((uint32_t) (z & 255)) << (8 * c);
                s_tp[g] |= ((uint32_t) (t & 255)) << (8 * c);
            }
            if (++k == top_k) { k = 0; ++t; }
        }
        s_ng = ng;
        dedup->n_grp = ng;
    }
    __syncthreads();

    if (tid < s_ng) {
        dedup->slot[tid]   = s_slot[tid];
        dedup->cnt[tid]    = (int32_t) s_cnt[tid];
        dedup->z_pack[tid] = s_zp[tid];
        dedup->t_pack[tid] = s_tp[tid];
    }
}

template <ggml_type T, bool Ok = Fast<T>::ok> struct MiqLds { static constexpr int words = 0; };
template <ggml_type T> struct MiqLds<T, true> { static constexpr int words = Fast<T>::lds_words; };

template <ggml_type T>
static __device__ __forceinline__ void miq_lds_init(uint32_t * lds) {
    if constexpr (Fast<T>::ok) {
        if constexpr (Fast<T>::lds_words > 0) Fast<T>::init(lds);
    }
}

// ---- Fused up (or gate+up) + activation + direct q8_1 quantization
// Grid: (n_rg, 1, nt * top_k), Block: 64 * S (S <= 8).
template <ggml_type T, int ACT, int WPE = (Fast<T>::ok ? (ACT == MOE_ACT_SWIGLU_Q8 ? 3 : 4) : 2)>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(WPE))) k_moe_iq_up_act(
        const uint8_t * __restrict__ Wu, const uint8_t * __restrict__ Wg, size_t mat_bytes, size_t rg_bytes,
        const int * __restrict__ slot_table, const int * __restrict__ ids, int top_k,
        const block_q8_1 * __restrict__ y_q8, int64_t y_stride,
        block_q8_1 * __restrict__ hq_out, float * __restrict__ f_out,
        int N, int nsb_full, int rem, int W_tail, float clamp) {
    const int z = blockIdx.z;
    const int e = __builtin_amdgcn_readfirstlane(ids[z]);
    const int slot = slot_table ? __builtin_amdgcn_readfirstlane(slot_table[e]) : e;
    if (slot < 0) return;   // cold expert running on CPU

    constexpr int LW = MiqLds<T>::words;
    __shared__ alignas(8) uint32_t lds[LW > 0 ? LW : 1];
    __shared__ float red_u[8][64];
    __shared__ float red_g[ACT == MOE_ACT_SWIGLU_Q8 ? 8 : 1][64];
    if constexpr (LW > 0) { miq_lds_init<T>(lds); __syncthreads(); }

    const int S = blockDim.x / 64;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const int t = z / top_k;
    const block_q8_1 * yt = y_q8 + (int64_t) t * y_stride;
    const size_t off = (size_t) slot * mat_bytes + (size_t) blockIdx.x * rg_bytes;

    const float u_part = miq_wave_dot<T>(Wu + off, yt, nsb_full, rem, W_tail, wave, S, lane, lds);
    red_u[wave][lane] = u_part;
    if constexpr (ACT == MOE_ACT_SWIGLU_Q8) {
        const float g_part = miq_wave_dot<T>(Wg + off, yt, nsb_full, rem, W_tail, wave, S, lane, lds);
        red_g[wave][lane] = g_part;
    }
    __syncthreads();

    if (wave == 0) {
        float u = 0.0f;
        for (int w = 0; w < S; ++w) u += red_u[w][lane];
        const int row = blockIdx.x * 64 + lane;
        if constexpr (ACT == MOE_ACT_NONE) {
            if (row < N) {
                if (f_out) f_out[(int64_t) z * N + row] = u;
                if (hq_out) miq_store_q8_1(u, hq_out + (int64_t) z * (N / QK8), row);
            }
        } else if constexpr (ACT == MOE_ACT_RELU2_Q8) {
            float r = u > 0.0f ? (clamp > 0.0f ? clamp * tanhf(u / clamp) : u) : 0.0f;
            const float h = r * r;
            if (row < N) miq_store_q8_1(h, hq_out + (int64_t) z * (N / QK8), row);
        } else if constexpr (ACT == MOE_ACT_SWIGLU_Q8) {
            float g = 0.0f;
            for (int w = 0; w < S; ++w) g += red_g[w][lane];
            const float h = (g / (1.0f + expf(-g))) * u;
            if (row < N) miq_store_q8_1(h, hq_out + (int64_t) z * (N / QK8), row);
        }
    }
}

// ---- Grouped multi-column up/act (nt >= 2): reads each shared HBM2 expert ONCE across up to 4 tokens (SCR=0!).
// Grid: (n_rg, 1, nt * top_k), Block: 64 * S (same S as nt=1 -> bit-identical to k_moe_iq_up_act!).
template <ggml_type T, int ACT, int WPE = (Fast<T>::ok ? (ACT == MOE_ACT_SWIGLU_Q8 ? 3 : 4) : 2)>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(WPE))) k_moe_iq_up_act_grp(
        const uint8_t * __restrict__ Wu, const uint8_t * __restrict__ Wg, size_t mat_bytes, size_t rg_bytes,
        const MoeIqDedup * __restrict__ dedup,
        const block_q8_1 * __restrict__ y_q8, int64_t y_stride,
        block_q8_1 * __restrict__ hq_out, int N, int nsb_full, int rem, int W_tail, float clamp) {
    const int g = blockIdx.z;
    if (g >= __builtin_amdgcn_readfirstlane(dedup->n_grp)) return;
    const int slot = __builtin_amdgcn_readfirstlane(dedup->slot[g]);
    const int cnt  = __builtin_amdgcn_readfirstlane(dedup->cnt[g]);
    const uint32_t t4 = __builtin_amdgcn_readfirstlane(dedup->t_pack[g]);
    const uint32_t z4 = __builtin_amdgcn_readfirstlane(dedup->z_pack[g]);

    constexpr int LW = MiqLds<T>::words;
    __shared__ alignas(8) uint32_t lds[LW > 0 ? LW : 1];
    __shared__ float red_u[8][64];
    __shared__ float red_g[ACT == MOE_ACT_SWIGLU_Q8 ? 8 : 1][64];
    if constexpr (LW > 0) { miq_lds_init<T>(lds); __syncthreads(); }

    const int S = blockDim.x / 64;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const size_t off = (size_t) slot * mat_bytes + (size_t) blockIdx.x * rg_bytes;

    float u0, u1, u2, u3;
    miq_wave_dot_grp4<T>(Wu + off, y_q8, y_stride, t4, cnt, nsb_full, rem, W_tail, wave, S, lane, lds, u0, u1, u2, u3);
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    if constexpr (ACT == MOE_ACT_SWIGLU_Q8) {
        miq_wave_dot_grp4<T>(Wg + off, y_q8, y_stride, t4, cnt, nsb_full, rem, W_tail, wave, S, lane, lds, g0, g1, g2, g3);
    }

    const int row = blockIdx.x * 64 + lane;
    auto emit_col = [&](float uv, float gv, int z, bool sync_after) {
        red_u[wave][lane] = uv;
        if constexpr (ACT == MOE_ACT_SWIGLU_Q8) red_g[wave][lane] = gv;
        __syncthreads();
        if (wave == 0) {
            float u = 0.0f;
            for (int w = 0; w < S; ++w) u += red_u[w][lane];
            if constexpr (ACT == MOE_ACT_RELU2_Q8) {
                const float r = u > 0.0f ? (clamp > 0.0f ? clamp * tanhf(u / clamp) : u) : 0.0f;
                const float h = r * r;
                if (row < N) miq_store_q8_1(h, hq_out + (int64_t) z * (N / QK8), row);
            } else if constexpr (ACT == MOE_ACT_SWIGLU_Q8) {
                float gg = 0.0f;
                for (int w = 0; w < S; ++w) gg += red_g[w][lane];
                const float h = (gg / (1.0f + expf(-gg))) * u;
                if (row < N) miq_store_q8_1(h, hq_out + (int64_t) z * (N / QK8), row);
            }
        }
        if (sync_after) __syncthreads();
    };
    emit_col(u0, g0, (int) (z4 & 255u), cnt > 1);
    if (cnt > 1) emit_col(u1, g1, (int) ((z4 >> 8) & 255u), cnt > 2);
    if (cnt > 2) emit_col(u2, g2, (int) ((z4 >> 16) & 255u), cnt > 3);
    if (cnt > 3) emit_col(u3, g3, (int) ((z4 >> 24) & 255u), false);
}

// ---- Grouped multi-column down part (nt >= 2): reads each shared HBM2 expert ONCE across up to 4 tokens (SCR=0!).
// Grid: (n_rg, 1, nt * top_k), Block: 64 * S (same S as nt=1 -> bit-identical to k_moe_iq_down_part!).
template <ggml_type T, int WPE = (Fast<T>::ok ? 4 : 2)>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(WPE))) k_moe_iq_down_part_grp(
        const uint8_t * __restrict__ Wd, size_t mat_bytes, size_t rg_bytes,
        const MoeIqDedup * __restrict__ dedup,
        const block_q8_1 * __restrict__ hq_in, int64_t hq_stride,
        float * __restrict__ scratch, int N, int nsb_full, int rem, int W_tail) {
    const int g = blockIdx.z;
    if (g >= __builtin_amdgcn_readfirstlane(dedup->n_grp)) return;
    const int slot = __builtin_amdgcn_readfirstlane(dedup->slot[g]);
    const int cnt  = __builtin_amdgcn_readfirstlane(dedup->cnt[g]);
    const uint32_t z4 = __builtin_amdgcn_readfirstlane(dedup->z_pack[g]);

    constexpr int LW = MiqLds<T>::words;
    __shared__ alignas(8) uint32_t lds[LW > 0 ? LW : 1];
    __shared__ float red[8][64];
    if constexpr (LW > 0) { miq_lds_init<T>(lds); __syncthreads(); }

    const int S = blockDim.x / 64;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const size_t off = (size_t) slot * mat_bytes + (size_t) blockIdx.x * rg_bytes;

    float a0, a1, a2, a3;
    miq_wave_dot_grp4<T>(Wd + off, hq_in, hq_stride, z4, cnt, nsb_full, rem, W_tail, wave, S, lane, lds, a0, a1, a2, a3);

    const int row = blockIdx.x * 64 + lane;
    auto emit_col = [&](float av, int z, bool sync_after) {
        red[wave][lane] = av;
        __syncthreads();
        if (wave == 0) {
            float s = 0.0f;
            for (int w = 0; w < S; ++w) s += red[w][lane];
            if (row < N) scratch[(int64_t) z * N + row] = s;
        }
        if (sync_after) __syncthreads();
    };
    emit_col(a0, (int) (z4 & 255u), cnt > 1);
    if (cnt > 1) emit_col(a1, (int) ((z4 >> 8) & 255u), cnt > 2);
    if (cnt > 2) emit_col(a2, (int) ((z4 >> 16) & 255u), cnt > 3);
    if (cnt > 3) emit_col(a3, (int) ((z4 >> 24) & 255u), false);
}

// ---- 2-step high-occupancy down projection (saturates all 60 CUs when n_rg is small, e.g. NemoChonk N=768 -> n_rg=12)
// Step 1: Grid (n_rg, top_k, nt), Block 64 * S. Skips cold experts (slot < 0).
template <ggml_type T, int WPE = (Fast<T>::ok ? 4 : 2)>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(WPE))) k_moe_iq_down_part(
        const uint8_t * __restrict__ Wd, size_t mat_bytes, size_t rg_bytes,
        const int * __restrict__ slot_table, const int * __restrict__ ids, int top_k,
        const block_q8_1 * __restrict__ hq_in, int64_t hq_stride,
        float * __restrict__ scratch, int N, int nsb_full, int rem, int W_tail) {
    const int k = blockIdx.y, t = blockIdx.z, z = t * top_k + k;
    const int e = __builtin_amdgcn_readfirstlane(ids[z]);
    const int slot = slot_table ? __builtin_amdgcn_readfirstlane(slot_table[e]) : e;
    if (slot < 0) return;   // cold expert running on CPU

    constexpr int LW = MiqLds<T>::words;
    __shared__ alignas(8) uint32_t lds[LW > 0 ? LW : 1];
    __shared__ float red[8][64];
    if constexpr (LW > 0) { miq_lds_init<T>(lds); __syncthreads(); }

    const int S = blockDim.x / 64;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const size_t off = (size_t) slot * mat_bytes + (size_t) blockIdx.x * rg_bytes;
    red[wave][lane] = miq_wave_dot<T>(Wd + off, hq_in + (int64_t) z * hq_stride, nsb_full, rem, W_tail, wave, S, lane, lds);
    __syncthreads();

    if (wave == 0) {
        float s = 0.0f;
        for (int w = 0; w < S; ++w) s += red[w][lane];
        const int row = blockIdx.x * 64 + lane;
        if (row < N) scratch[(int64_t) z * N + row] = s;
    }
}

// Step 2: Weighted sum over hot experts (slot >= 0) in deterministic k = 0..top_k-1 order.
// Grid: ((N + 255) / 256, nt), Block: 256.
__global__ void __launch_bounds__(256) k_moe_iq_reduce(
        const float * __restrict__ scratch, const int * __restrict__ slot_table,
        const int * __restrict__ ids, const float * __restrict__ wts,
        int top_k, int N, float * __restrict__ out, int64_t out_stride, int add_to_out) {
    const int row = blockIdx.x * 256 + threadIdx.x;
    if (row >= N) return;
    const int t = blockIdx.y;
    const int base_z = t * top_k;
    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int z = base_z + k;
        const int e = ids[z];
        const int slot = slot_table ? slot_table[e] : e;
        if (slot >= 0) acc += wts[z] * scratch[(int64_t) z * N + row];
    }
    float * dst = out + (int64_t) t * out_stride + row;
    if (add_to_out) *dst += acc;
    else *dst = acc;
}

// ---- Single-launch fused down + weighted reduce (zero scratch; ideal when n_rg >= 28 && nsb <= 2 && top_k <= 12)
// Grid: (n_rg, nt), Block: 64 * top_k. One wave per expert k = 0..top_k-1, sharing one LDS codebook.
template <ggml_type T>
__global__ void __launch_bounds__(768) k_moe_iq_down_fused(
        const uint8_t * __restrict__ Wd, size_t mat_bytes, size_t rg_bytes,
        const int * __restrict__ slot_table, const int * __restrict__ ids, const float * __restrict__ wts,
        int top_k, const block_q8_1 * __restrict__ hq_in, int64_t hq_stride,
        float * __restrict__ out, int64_t out_stride,
        int N, int nsb_full, int rem, int W_tail, int add_to_out) {
    constexpr int LW = MiqLds<T>::words;
    __shared__ alignas(8) uint32_t lds[LW > 0 ? LW : 1];
    __shared__ float dn[12][64];
    if constexpr (LW > 0) { miq_lds_init<T>(lds); __syncthreads(); }

    const int k = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const int t = blockIdx.y, z = t * top_k + k;
    const int e = __builtin_amdgcn_readfirstlane(ids[z]);
    const int slot = slot_table ? __builtin_amdgcn_readfirstlane(slot_table[e]) : e;
    float val = 0.0f;
    if (slot >= 0) {
        const size_t off = (size_t) slot * mat_bytes + (size_t) blockIdx.x * rg_bytes;
        val = wts[z] * miq_wave_dot<T>(Wd + off, hq_in + (int64_t) z * hq_stride, nsb_full, rem, W_tail, 0, 1, lane, lds);
    }
    dn[k][lane] = val;
    __syncthreads();

    if (k == 0) {
        float acc = 0.0f;
        for (int j = 0; j < top_k; ++j) acc += dn[j][lane];
        const int row = blockIdx.x * 64 + lane;
        if (row < N) {
            float * dst = out + (int64_t) t * out_stride + row;
            if (add_to_out) *dst += acc;
            else *dst = acc;
        }
    }
}

static int miq_waves(const V4Layout & L, int n_blocks_hint) {
    // Pick split-K waves S in [1..8] capped at nsb(), aiming for >= 480 waves across the GPU
    const int nsb = (int) std::max<int64_t>(1, L.nsb());
    int want = (480 + std::max(1, n_blocks_hint) - 1) / std::max(1, n_blocks_hint);
    want = std::max(1, std::min(8, want));
    return std::min(want, nsb);
}

#define G9_MIQ_TYPES(C) \
    C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) \
    C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) \
    C(GGML_TYPE_IQ4_XS)  C(GGML_TYPE_IQ4_NL) \
    C(GGML_TYPE_Q4_K)    C(GGML_TYPE_Q5_K)   C(GGML_TYPE_Q6_K) \
    C(GGML_TYPE_Q3_K)    C(GGML_TYPE_Q2_K) \
    C(GGML_TYPE_Q8_0)    C(GGML_TYPE_MXFP4)  C(GGML_TYPE_NVFP4)

} // namespace

bool moe_iq_supported(ggml_type t) {
    switch (t) {
#define C(T) case T: return true;
        G9_MIQ_TYPES(C)
#undef C
        default: return false;
    }
}

void moe_iq_dedup(const int * slot_table, const int * ids, int nt, int top_k,
                  MoeIqDedup * dedup_dev, hipStream_t s) {
    if (!dedup_dev || nt < 1 || top_k < 1 || nt * top_k > MIQ_DEDUP_MAX_G) return;
    k_moe_iq_dedup<<<1, 128, 0, s>>>(slot_table, ids, nt, top_k, dedup_dev);
}

bool moe_iq_up_act(const DevMat & W_up, const DevMat * W_gate,
                   const int * slot_table, const int * ids, int nt, int top_k,
                   const void * y_q8, int64_t y_stride_blocks,
                   void * hq_out, float * f_out,
                   MoeAct act, float clamp, hipStream_t s,
                   const MoeIqDedup * dedup) {
    const V4Layout & L = W_up.L;
    if (L.row || !W_up.quant() || nt < 1 || top_k < 1 || !moe_iq_supported(L.type)) return false;
    if (act == MOE_ACT_SWIGLU_Q8) {
        if (!W_gate || W_gate->L.row || W_gate->L.type != L.type || W_gate->L.K != L.K ||
            W_gate->L.N != L.N || W_gate->L.mat_bytes != L.mat_bytes || W_gate->L.rg_bytes != L.rg_bytes)
            return false;
    }
    if ((act == MOE_ACT_RELU2_Q8 || act == MOE_ACT_SWIGLU_Q8) && (!hq_out || (L.N % QK8) != 0)) return false;
    const int nz = nt * top_k;
    // Pick split-K waves S independent of nt so decode() (nt=1) and forward_n() (nt=1..8) are bit-identical!
    const int S = miq_waves(L, (int) L.n_rg * top_k);
    const dim3 grid((unsigned) L.n_rg, 1, (unsigned) nz);
    const uint8_t * wg_ptr = W_gate ? W_gate->d : nullptr;
    const block_q8_1 * yb = (const block_q8_1 *) y_q8;
    block_q8_1 * hqb = (block_q8_1 *) hq_out;
    const bool use_grp = (dedup != nullptr && nt >= 2 && nz <= MIQ_DEDUP_MAX_G && act != MOE_ACT_NONE);

    auto launch = [&](auto tag) {
        constexpr ggml_type T = decltype(tag)::value;
        if (use_grp) {
            if (act == MOE_ACT_RELU2_Q8)
                k_moe_iq_up_act_grp<T, MOE_ACT_RELU2_Q8><<<grid, 64 * S, 0, s>>>(
                    W_up.d, wg_ptr, L.mat_bytes, L.rg_bytes, dedup,
                    yb, y_stride_blocks, hqb, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, clamp);
            else
                k_moe_iq_up_act_grp<T, MOE_ACT_SWIGLU_Q8><<<grid, 64 * S, 0, s>>>(
                    W_up.d, wg_ptr, L.mat_bytes, L.rg_bytes, dedup,
                    yb, y_stride_blocks, hqb, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, clamp);
        } else if (act == MOE_ACT_NONE) {
            k_moe_iq_up_act<T, MOE_ACT_NONE><<<grid, 64 * S, 0, s>>>(
                W_up.d, wg_ptr, L.mat_bytes, L.rg_bytes, slot_table, ids, top_k,
                yb, y_stride_blocks, hqb, f_out, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, clamp);
        } else if (act == MOE_ACT_RELU2_Q8) {
            k_moe_iq_up_act<T, MOE_ACT_RELU2_Q8><<<grid, 64 * S, 0, s>>>(
                W_up.d, wg_ptr, L.mat_bytes, L.rg_bytes, slot_table, ids, top_k,
                yb, y_stride_blocks, hqb, f_out, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, clamp);
        } else {
            k_moe_iq_up_act<T, MOE_ACT_SWIGLU_Q8><<<grid, 64 * S, 0, s>>>(
                W_up.d, wg_ptr, L.mat_bytes, L.rg_bytes, slot_table, ids, top_k,
                yb, y_stride_blocks, hqb, f_out, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, clamp);
        }
    };

    switch (L.type) {
#define C(T) case T: launch(std::integral_constant<ggml_type, T>{}); return true;
        G9_MIQ_TYPES(C)
#undef C
        default: return false;
    }
}

bool moe_iq_down_w(const DevMat & W_down,
                   const int * slot_table, const int * ids, const float * wts, int nt, int top_k,
                   const void * hq_in, int64_t hq_stride_blocks,
                   float * out, int64_t out_stride,
                   float * scratch, bool add_to_out, hipStream_t s,
                   const MoeIqDedup * dedup) {
    const V4Layout & L = W_down.L;
    if (L.row || !W_down.quant() || nt < 1 || top_k < 1 || !moe_iq_supported(L.type)) return false;
    const block_q8_1 * hqb = (const block_q8_1 *) hq_in;
    // Choose fused 1-launch vs 2-step split-K deterministically by static shape (independent of nt -> bit-exact check-n)
    const bool use_fused = (!scratch && top_k <= 12) || (top_k <= 12 && L.n_rg >= 28 && L.nsb() <= 2);
    if (!use_fused && !scratch) return false;
    const int nz = nt * top_k;
    const bool use_grp = (!use_fused && dedup != nullptr && nt >= 2 && nz <= MIQ_DEDUP_MAX_G);

    auto launch = [&](auto tag) {
        constexpr ggml_type T = decltype(tag)::value;
        if (use_fused) {
            const dim3 grid((unsigned) L.n_rg, (unsigned) nt);
            k_moe_iq_down_fused<T><<<grid, 64 * top_k, 0, s>>>(
                W_down.d, L.mat_bytes, L.rg_bytes, slot_table, ids, wts, top_k,
                hqb, hq_stride_blocks, out, out_stride, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, add_to_out ? 1 : 0);
        } else {
            const int S = miq_waves(L, (int) L.n_rg * top_k);
            if (use_grp) {
                const dim3 grid((unsigned) L.n_rg, 1, (unsigned) nz);
                k_moe_iq_down_part_grp<T><<<grid, 64 * S, 0, s>>>(
                    W_down.d, L.mat_bytes, L.rg_bytes, dedup,
                    hqb, hq_stride_blocks, scratch, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail);
            } else {
                const dim3 grid((unsigned) L.n_rg, (unsigned) top_k, (unsigned) nt);
                k_moe_iq_down_part<T><<<grid, 64 * S, 0, s>>>(
                    W_down.d, L.mat_bytes, L.rg_bytes, slot_table, ids, top_k,
                    hqb, hq_stride_blocks, scratch, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail);
            }
            k_moe_iq_reduce<<<dim3((unsigned) ((L.N + 255) / 256), (unsigned) nt), 256, 0, s>>>(
                scratch, slot_table, ids, wts, top_k, (int) L.N, out, out_stride, add_to_out ? 1 : 0);
        }
    };

    switch (L.type) {
#define C(T) case T: launch(std::integral_constant<ggml_type, T>{}); return true;
        G9_MIQ_TYPES(C)
#undef C
        default: return false;
    }
}

#undef G9_MIQ_TYPES

} // namespace g9
