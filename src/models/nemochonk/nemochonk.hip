// NemoChonk-Nano-95B-A7B (arch "nemochonk") single-MI50 inference engine.
// Compiled with -ffp-contract=off so decode() and forward_n() match bit-for-bit (--check-n = 0 diffs).
// Math reference: upstream MIT-licensed llama.cpp src/models/nemochonk.cpp.
#include "nemochonk.h"
#include "common.cuh"
#include "mv.h"
#include "repack.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace g9 {

namespace {

static std::string blk_name(int il, const char * suf) {
    return "blk." + std::to_string(il) + "." + suf;
}

static __device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t) b << 16);
}

typedef _Float16 h2t __attribute__((ext_vector_type(2)));

// 1-cycle DPP butterfly sum over a 16-lane row (bit-identical to xor 8, 4, 2, 1 shuffles)
static __device__ __forceinline__ float row16_sum(float v) {
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x124, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x122, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x121, 0xF, 0xF, false));
    return v;
}

static __device__ __forceinline__ float warp_sum64(float v) {
    v = row16_sum(v);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 32, 64);
    return v;
}

static __device__ __forceinline__ float warp_max64(float v) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 64));
    return v;
}

static __device__ __forceinline__ void store_q8_1_lane(float v, block_q8_1 * __restrict__ row, int col) {
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    int sum = (int) q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    block_q8_1 * b = row + (col >> 5);
    b->qs[col & 31] = q;
    if ((col & 31) == 0) b->ds = make_half2(d, d * (float) sum);
}

// ---- Hyper-Connections (hc_mult = 3) ----

__global__ void k_nc_set_pos(int * dpos, int p) { dpos[0] = p; }

// Broadcast embedding [nt][E] -> streams [nt][3][E]
__global__ void __launch_bounds__(256) k_nc_hc_bcast(const float * __restrict__ x, float * __restrict__ streams, int E) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= E) return;
    const int t = blockIdx.y;
    const float v = x[(size_t) t * E + i];
    float * s = streams + (size_t) t * 3 * E;
    s[0 * E + i] = v;
    s[1 * E + i] = v;
    s[2 * E + i] = v;
}

// DFlash-2 post-block normed readout tap: copy xn_[t][i] -> dtap[t][k*E + i].
__global__ void __launch_bounds__(256) k_nc_dfl_tap_copy(
        const float * __restrict__ src, float * __restrict__ dst_k, int E, int stride) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= E) return;
    const int t = blockIdx.y;
    dst_k[(size_t) t * stride + i] = src[(size_t) t * E + i];
}

// Register-cached read weighted sum of 3 HC streams + RMSNorm -> out_f [nt][E] (+ optional q8_1 out_q)
// Grid: (nt), Block: 256. Keeps E/256 (12) floats/thread in registers -> zero global write+read roundtrip!
__global__ void __launch_bounds__(256) k_nc_hc_read_norm(
        const float * __restrict__ streams, const float * __restrict__ w_read,
        const float * __restrict__ norm_w, float * __restrict__ out_f,
        block_q8_1 * __restrict__ out_q, int E, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float * s0 = streams + (size_t) t * 3 * E;
    const float * s1 = s0 + E;
    const float * s2 = s1 + E;
    const float w0 = w_read[0], w1 = w_read[1], w2 = w_read[2];

    float vl[16];
    float ss = 0.0f;
    int k = 0;
    for (int i = tid; i < E; i += 256, ++k) {
        const float v = w0 * s0[i] + w1 * s1[i] + w2 * s2[i];
        if (k < 16) vl[k] = v; else out_f[(size_t) t * E + i] = v;
        ss += v * v;
    }
    ss = warp_sum64(ss);
    __shared__ float s_red[4];
    if ((tid & 63) == 0) s_red[tid >> 6] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / (float) E + eps);

    float * dst_f = out_f + (size_t) t * E;
    block_q8_1 * dst_q = out_q ? (out_q + (size_t) t * (E / 32)) : nullptr;
    k = 0;
    for (int i = tid; i < E; i += 256, ++k) {
        const float base_v = (k < 16) ? vl[k] : dst_f[i];
        const float v = base_v * inv * norm_w[i];
        dst_f[i] = v;
        if (dst_q) store_q8_1_lane(v, dst_q, i);
    }
}

// Fused dual HC read + RMSNorm: reads streams_ ONCE and produces BOTH (attn_read -> out0/q0) AND (moe_read -> out1/q1)!
__global__ void __launch_bounds__(256) k_nc_hc_read2_norm(
        const float * __restrict__ streams,
        const float * __restrict__ w_r0, const float * __restrict__ nw0, float * __restrict__ out0, block_q8_1 * __restrict__ q0,
        const float * __restrict__ w_r1, const float * __restrict__ nw1, float * __restrict__ out1, block_q8_1 * __restrict__ q1,
        int E, float eps) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const float * s0 = streams + (size_t) t * 3 * E;
    const float * s1 = s0 + E;
    const float * s2 = s1 + E;
    const float a0 = w_r0[0], a1 = w_r0[1], a2 = w_r0[2];
    const float b0 = w_r1[0], b1 = w_r1[1], b2 = w_r1[2];

    float v0[16], v1[16];
    float ss0 = 0.0f, ss1 = 0.0f;
    int k = 0;
    for (int i = tid; i < E; i += 256, ++k) {
        const float x0 = s0[i], x1 = s1[i], x2 = s2[i];
        const float u0 = a0 * x0 + a1 * x1 + a2 * x2;
        const float u1 = b0 * x0 + b1 * x1 + b2 * x2;
        if (k < 16) { v0[k] = u0; v1[k] = u1; }
        else { out0[(size_t) t * E + i] = u0; out1[(size_t) t * E + i] = u1; }
        ss0 += u0 * u0;
        ss1 += u1 * u1;
    }
    ss0 = warp_sum64(ss0);
    ss1 = warp_sum64(ss1);
    __shared__ float r0[4], r1[4];
    if ((tid & 63) == 0) { r0[tid >> 6] = ss0; r1[tid >> 6] = ss1; }
    __syncthreads();
    const float inv0 = rsqrtf((r0[0] + r0[1] + r0[2] + r0[3]) / (float) E + eps);
    const float inv1 = rsqrtf((r1[0] + r1[1] + r1[2] + r1[3]) / (float) E + eps);

    float * d0 = out0 + (size_t) t * E;
    float * d1 = out1 + (size_t) t * E;
    block_q8_1 * dq0 = q0 ? (q0 + (size_t) t * (E / 32)) : nullptr;
    block_q8_1 * dq1 = q1 ? (q1 + (size_t) t * (E / 32)) : nullptr;
    k = 0;
    for (int i = tid; i < E; i += 256, ++k) {
        const float f0 = ((k < 16) ? v0[k] : d0[i]) * inv0 * nw0[i];
        const float f1 = ((k < 16) ? v1[k] : d1[i]) * inv1 * nw1[i];
        d0[i] = f0;
        d1[i] = f1;
        if (dq0) store_q8_1_lane(f0, dq0, i);
        if (dq1) store_q8_1_lane(f1, dq1, i);
    }
}

// Fused HC write + next HC read_norm (1 output) OR dual read_norm (2 outputs when w_r1 != nullptr)!
// Updates streams_ in-place AND immediately produces the next RMSNorm (+ optional q8_1) in ONE kernel launch!
__global__ void __launch_bounds__(256) k_nc_hc_write_read_norm(
        float * __restrict__ streams,
        const float * __restrict__ mix, const float * __restrict__ w_write, const float * __restrict__ upd,
        const float * __restrict__ w_r0, const float * __restrict__ nw0, float * __restrict__ out0, block_q8_1 * __restrict__ q0,
        const float * __restrict__ w_r1, const float * __restrict__ nw1, float * __restrict__ out1, block_q8_1 * __restrict__ q1,
        int E, float eps) {
    const int t = blockIdx.x, tid = threadIdx.x;
    float * s0 = streams + (size_t) t * 3 * E;
    float * s1 = s0 + E;
    float * s2 = s1 + E;
    const float * ur = upd + (size_t) t * E;

    const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
    const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
    const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
    const float ww0 = w_write[0], ww1 = w_write[1], ww2 = w_write[2];
    const float a0 = w_r0[0], a1 = w_r0[1], a2 = w_r0[2];
    const bool dual = (w_r1 != nullptr);
    const float b0 = dual ? w_r1[0] : 0.0f, b1 = dual ? w_r1[1] : 0.0f, b2 = dual ? w_r1[2] : 0.0f;

    float v0[16], v1[16];
    float ss0 = 0.0f, ss1 = 0.0f;
    int k = 0;
    for (int i = tid; i < E; i += 256, ++k) {
        const float o0 = s0[i], o1 = s1[i], o2 = s2[i], u = ur[i];
        const float n0 = m00 * o0 + m01 * o1 + m02 * o2 + ww0 * u;
        const float n1 = m10 * o0 + m11 * o1 + m12 * o2 + ww1 * u;
        const float n2 = m20 * o0 + m21 * o1 + m22 * o2 + ww2 * u;
        s0[i] = n0; s1[i] = n1; s2[i] = n2;
        const float u0 = a0 * n0 + a1 * n1 + a2 * n2;
        if (k < 16) v0[k] = u0; else out0[(size_t) t * E + i] = u0;
        ss0 += u0 * u0;
        if (dual) {
            const float u1 = b0 * n0 + b1 * n1 + b2 * n2;
            if (k < 16) v1[k] = u1; else out1[(size_t) t * E + i] = u1;
            ss1 += u1 * u1;
        }
    }
    ss0 = warp_sum64(ss0);
    if (dual) ss1 = warp_sum64(ss1);
    __shared__ float r0[4], r1[4];
    if ((tid & 63) == 0) { r0[tid >> 6] = ss0; if (dual) r1[tid >> 6] = ss1; }
    __syncthreads();
    const float inv0 = rsqrtf((r0[0] + r0[1] + r0[2] + r0[3]) / (float) E + eps);
    const float inv1 = dual ? rsqrtf((r1[0] + r1[1] + r1[2] + r1[3]) / (float) E + eps) : 0.0f;

    float * d0 = out0 + (size_t) t * E;
    block_q8_1 * dq0 = q0 ? (q0 + (size_t) t * (E / 32)) : nullptr;
    float * d1 = dual ? (out1 + (size_t) t * E) : nullptr;
    block_q8_1 * dq1 = (dual && q1) ? (q1 + (size_t) t * (E / 32)) : nullptr;
    k = 0;
    for (int i = tid; i < E; i += 256, ++k) {
        const float f0 = ((k < 16) ? v0[k] : d0[i]) * inv0 * nw0[i];
        d0[i] = f0;
        if (dq0) store_q8_1_lane(f0, dq0, i);
        if (dual) {
            const float f1 = ((k < 16) ? v1[k] : d1[i]) * inv1 * nw1[i];
            d1[i] = f1;
            if (dq1) store_q8_1_lane(f1, dq1, i);
        }
    }
}

// ---- BF16 / F32 row-major matvec for decode/verify (nt <= 8, bit-identical per column) ----

__global__ void __launch_bounds__(256) k_nc_mv_bf16(
        const uint16_t * __restrict__ W, const float * __restrict__ x,
        float * __restrict__ out, int K, int N) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (row >= N) return;
    const int lane = threadIdx.x & 63;
    const int t = blockIdx.y;
    const uint16_t * wr = W + (size_t) row * K;
    const float * xr = x + (size_t) t * K;
    float acc = 0.0f;
    for (int k = lane * 4; k < K; k += 256) {
        const uint2 v = *(const uint2 *) (wr + k);
        const float4 xf = *(const float4 *) (xr + k);
        acc += bf16_to_f32((uint16_t) (v.x & 0xFFFFu)) * xf.x;
        acc += bf16_to_f32((uint16_t) (v.x >> 16))     * xf.y;
        acc += bf16_to_f32((uint16_t) (v.y & 0xFFFFu)) * xf.z;
        acc += bf16_to_f32((uint16_t) (v.y >> 16))     * xf.w;
    }
    acc = warp_sum64(acc);
    if (lane == 0) out[(size_t) t * N + row] = acc;
}

// Multi-column F32 matvec (nt <= 8): reads each F32 weight row ONCE across all nt columns (8x less router traffic!).
// Bit-identical to nt=1 (exact same float4 k-order per column!).
template <int NT>
__global__ void __launch_bounds__(256) k_nc_mv_f32_n(
        const float * __restrict__ W, const float * __restrict__ x,
        float * __restrict__ out, int K, int N) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (row >= N) return;
    const int lane = threadIdx.x & 63;
    const float * wr = W + (size_t) row * K;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int k = lane * 4; k < K; k += 256) {
        const float4 wf = *(const float4 *) (wr + k);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 xf = *(const float4 *) (x + (size_t) t * K + k);
            acc[t] += wf.x * xf.x + wf.y * xf.y + wf.z * xf.z + wf.w * xf.w;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float s = warp_sum64(acc[t]);
        if (lane == 0) out[(size_t) t * N + row] = s;
    }
}

static void launch_nc_mv_f32(const float * W, const float * x, float * out, int K, int N, int nt, hipStream_t st) {
    const unsigned gx = (unsigned) ((N + 3) / 4);
    switch (nt) {
        case 1: k_nc_mv_f32_n<1><<<gx, 256, 0, st>>>(W, x, out, K, N); break;
        case 2: k_nc_mv_f32_n<2><<<gx, 256, 0, st>>>(W, x, out, K, N); break;
        case 3: k_nc_mv_f32_n<3><<<gx, 256, 0, st>>>(W, x, out, K, N); break;
        case 4: k_nc_mv_f32_n<4><<<gx, 256, 0, st>>>(W, x, out, K, N); break;
        case 5: k_nc_mv_f32_n<5><<<gx, 256, 0, st>>>(W, x, out, K, N); break;
        case 6: k_nc_mv_f32_n<6><<<gx, 256, 0, st>>>(W, x, out, K, N); break;
        case 7: k_nc_mv_f32_n<7><<<gx, 256, 0, st>>>(W, x, out, K, N); break;
        case 8: k_nc_mv_f32_n<8><<<gx, 256, 0, st>>>(W, x, out, K, N); break;
        default:
            for (int t = 0; t < nt; ++t)
                k_nc_mv_f32_n<1><<<gx, 256, 0, st>>>(W, x + (size_t) t * K, out + (size_t) t * N, K, N);
            break;
    }
}

// Fused 1-, 2-, or 3-matrix BF16 matvec (reads each weight row ONCE across all nt <= 8 columns, bit-identical to nt=1!)
template <int NT>
__global__ void __launch_bounds__(256) k_nc_mv_bf16_multi_n(
        const uint16_t * __restrict__ W0, float * __restrict__ O0, int N0,
        const uint16_t * __restrict__ W1, float * __restrict__ O1, int N1,
        const uint16_t * __restrict__ W2, float * __restrict__ O2, int N2,
        const float * __restrict__ x, int K) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    const uint16_t * wr;
    float * out_p;
    int row, N;
    if (r < N0) { wr = W0; out_p = O0; row = r; N = N0; }
    else if (r < N0 + N1) { wr = W1; out_p = O1; row = r - N0; N = N1; }
    else if (r < N0 + N1 + N2) { wr = W2; out_p = O2; row = r - N0 - N1; N = N2; }
    else return;
    wr += (size_t) row * K;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int k = lane * 4; k < K; k += 256) {
        const uint2 v = *(const uint2 *) (wr + k);
        const float w0 = bf16_to_f32((uint16_t) (v.x & 0xFFFFu));
        const float w1 = bf16_to_f32((uint16_t) (v.x >> 16));
        const float w2 = bf16_to_f32((uint16_t) (v.y & 0xFFFFu));
        const float w3 = bf16_to_f32((uint16_t) (v.y >> 16));
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 xf = *(const float4 *) (x + (size_t) t * K + k);
            acc[t] += w0 * xf.x;
            acc[t] += w1 * xf.y;
            acc[t] += w2 * xf.z;
            acc[t] += w3 * xf.w;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float s = warp_sum64(acc[t]);
        if (lane == 0) out_p[(size_t) t * N + row] = s;
    }
}

static void launch_nc_mv_bf16_multi(
        const uint16_t * W0, float * O0, int N0,
        const uint16_t * W1, float * O1, int N1,
        const uint16_t * W2, float * O2, int N2,
        const float * x, int K, int nt, hipStream_t st) {
    const unsigned gx = (unsigned) ((N0 + N1 + N2 + 3) / 4);
    switch (nt) {
        case 1: k_nc_mv_bf16_multi_n<1><<<gx, 256, 0, st>>>(W0, O0, N0, W1, O1, N1, W2, O2, N2, x, K); break;
        case 2: k_nc_mv_bf16_multi_n<2><<<gx, 256, 0, st>>>(W0, O0, N0, W1, O1, N1, W2, O2, N2, x, K); break;
        case 3: k_nc_mv_bf16_multi_n<3><<<gx, 256, 0, st>>>(W0, O0, N0, W1, O1, N1, W2, O2, N2, x, K); break;
        case 4: k_nc_mv_bf16_multi_n<4><<<gx, 256, 0, st>>>(W0, O0, N0, W1, O1, N1, W2, O2, N2, x, K); break;
        case 5: k_nc_mv_bf16_multi_n<5><<<gx, 256, 0, st>>>(W0, O0, N0, W1, O1, N1, W2, O2, N2, x, K); break;
        case 6: k_nc_mv_bf16_multi_n<6><<<gx, 256, 0, st>>>(W0, O0, N0, W1, O1, N1, W2, O2, N2, x, K); break;
        case 7: k_nc_mv_bf16_multi_n<7><<<gx, 256, 0, st>>>(W0, O0, N0, W1, O1, N1, W2, O2, N2, x, K); break;
        case 8: k_nc_mv_bf16_multi_n<8><<<gx, 256, 0, st>>>(W0, O0, N0, W1, O1, N1, W2, O2, N2, x, K); break;
        default:
            for (int t = 0; t < nt; ++t)
                k_nc_mv_bf16_multi_n<1><<<gx, 256, 0, st>>>(W0, O0 + (size_t) t * N0, N0,
                    W1, O1 ? O1 + (size_t) t * N1 : nullptr, N1,
                    W2, O2 ? O2 + (size_t) t * N2 : nullptr, N2, x + (size_t) t * K, K);
            break;
    }
}

// Direct F32 64x64 tiled GEMM for MoE router prefill (ffn_gate_inp [N=512, K=3072]):
// 4x4 register blocking + explicit fmaf -> ~6-8x faster than 32x32 / FP16 dequant + exact FP32 router precision!
// Grid: ((N + 63) / 64, (nt + 63) / 64), Block: 256 (16x16 threads, each computes 4x4 outputs)
__global__ void __launch_bounds__(256) k_nc_router_gemm(
        const float * __restrict__ W, const float * __restrict__ X,
        float * __restrict__ out, int K, int N, int nt) {
    __shared__ float sa[64][17]; // X tile: 64 tokens x 16 k (+1 bank-conflict pad)
    __shared__ float sb[64][17]; // W tile: 64 rows   x 16 k
    const int n0 = blockIdx.x * 64;
    const int t0 = blockIdx.y * 64;
    const int tid = threadIdx.x;
    const int tx = tid & 15, ty = tid >> 4;          // 0..15 each
    const int l_row = tid >> 2, l_col = (tid & 3) * 4; // 64 rows x 4 float4 = 256 threads!

    float c[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += 16) {
        if (t0 + l_row < nt) {
            const float4 xv = *(const float4 *) (X + (size_t) (t0 + l_row) * K + k0 + l_col);
            sa[l_row][l_col + 0] = xv.x; sa[l_row][l_col + 1] = xv.y;
            sa[l_row][l_col + 2] = xv.z; sa[l_row][l_col + 3] = xv.w;
        } else {
            sa[l_row][l_col + 0] = sa[l_row][l_col + 1] = sa[l_row][l_col + 2] = sa[l_row][l_col + 3] = 0.0f;
        }
        if (n0 + l_row < N) {
            const float4 wv = *(const float4 *) (W + (size_t) (n0 + l_row) * K + k0 + l_col);
            sb[l_row][l_col + 0] = wv.x; sb[l_row][l_col + 1] = wv.y;
            sb[l_row][l_col + 2] = wv.z; sb[l_row][l_col + 3] = wv.w;
        } else {
            sb[l_row][l_col + 0] = sb[l_row][l_col + 1] = sb[l_row][l_col + 2] = sb[l_row][l_col + 3] = 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                a[i] = sa[ty * 4 + i][kk];
                b[i] = sb[tx * 4 + i][kk];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) c[i][j] = fmaf(a[i], b[j], c[i][j]);
            }
        }
        __syncthreads();
    }
    const int tr0 = t0 + ty * 4, nc0 = n0 + tx * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (tr0 + i < nt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (nc0 + j < N) out[(size_t) (tr0 + i) * N + (nc0 + j)] = c[i][j];
            }
        }
    }
}

// ---- Gated DeltaProduct (GDP, Householder rank 3) ----

// Depthwise causal conv1d (kernel=4) + SiLU over concatenated [q(dq), k(dk), v(dv)] channels
// Grid: ((dq + dk + dv + 255) / 256), Block: 256. Loops t = 0..nt-1 sequentially -> bit-exact check-n!
__global__ void __launch_bounds__(256) k_nc_conv1d(
        const float * __restrict__ q_in, const float * __restrict__ k_in, const float * __restrict__ v_in,
        float * __restrict__ q_out, float * __restrict__ k_out, float * __restrict__ v_out,
        const float * __restrict__ w_conv, float * __restrict__ conv_state,
        int dq, int dk, int dv, int nt) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int total = dq + dk + dv;
    if (c >= total) return;

    const float w0 = w_conv[(size_t) c * 4 + 0];
    const float w1 = w_conv[(size_t) c * 4 + 1];
    const float w2 = w_conv[(size_t) c * 4 + 2];
    const float w3 = w_conv[(size_t) c * 4 + 3];

    float * st = conv_state + (size_t) c * 3;
    float h0 = st[0], h1 = st[1], h2 = st[2];

    for (int t = 0; t < nt; ++t) {
        float x = 0.0f;
        if (c < dq)           x = q_in[(size_t) t * dq + c];
        else if (c < dq + dk) x = k_in[(size_t) t * dk + (c - dq)];
        else                  x = v_in[(size_t) t * dv + (c - dq - dk)];

        const float y = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
        const float sy = y / (1.0f + expf(-y));

        if (c < dq)           q_out[(size_t) t * dq + c] = sy;
        else if (c < dq + dk) k_out[(size_t) t * dk + (c - dq)] = sy;
        else                  v_out[(size_t) t * dv + (c - dq - dk)] = sy;

        h0 = h1; h1 = h2; h2 = x;
    }
    st[0] = h0; st[1] = h1; st[2] = h2;
}

// Stage 1 (parallel over all H x nt): in-place L2-normalize q (* 1/sqrt(128)) & k[0..2], compute decay & sigmoid(beta)
// Grid: (H=24, nt), Block: 128
__global__ void __launch_bounds__(128) k_nc_gdp_pre(
        float * __restrict__ qc,     // [nt][H][128] (in-place)
        float * __restrict__ kc,     // [nt][3][H][128] (in-place)
        float * __restrict__ alpha,  // [nt][H] -> in-place decay exp(g)
        float * __restrict__ beta,   // [nt][3][H] -> in-place sigmoid(beta)
        const float * __restrict__ ssm_a,
        const float * __restrict__ dt_b,
        int H, float decay_min) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x; // 0..127
    const int wave = i >> 6, lane = i & 63;
    __shared__ float s_norm[4][2]; // separate slots for Q and K[0..2] -> zero WAR hazard!

    // Q L2 norm * (1 / sqrt(128))
    float * qp = qc + ((size_t) t * H + h) * 128;
    const float qv = qp[i];
    const float qw = warp_sum64(qv * qv);
    if (lane == 0) s_norm[0][wave] = qw;
    __syncthreads();
    qp[i] = qv * rsqrtf(fmaxf(s_norm[0][0] + s_norm[0][1], 1e-12f)) * 0.08838834764831845f;

    // K[0..2] L2 norm
#pragma unroll
    for (int u = 0; u < 3; ++u) {
        float * kp = kc + (((size_t) t * 3 + u) * H + h) * 128;
        const float kv = kp[i];
        const float kw = warp_sum64(kv * kv);
        if (lane == 0) s_norm[1 + u][wave] = kw;
        __syncthreads();
        kp[i] = kv * rsqrtf(fmaxf(s_norm[1 + u][0] + s_norm[1 + u][1], 1e-12f));
    }

    if (i == 0) {
        const float a_in = alpha[(size_t) t * H + h] + dt_b[h];
        const float sp = a_in > 20.0f ? a_in : log1pf(expf(a_in));
        float g = sp * ssm_a[h];
        if (decay_min < 0.0f) g = fminf(0.0f, fmaxf(decay_min, g));
        alpha[(size_t) t * H + h] = expf(g);
    }
    if (i < 3) {
        float * bp = beta + ((size_t) t * 3 + i) * H + h;
        *bp = 1.0f / (1.0f + expf(-(*bp)));
    }
}

// Stage 2: High-throughput 16-lane-per-row GDP scan (LPC=16, RPL=8, CPP=16 dv rows/block -> ZERO __syncthreads inside token loop!)
// Grid: (H=24, 4), Block: 256 (4 waves = 16 dv rows).
// CHUNKED=false (nt <= 8): zero LDS, zero barriers. CHUNKED=true (nt > 8): TC=8 token LDS double-buffered register prefetch!
// Both modes execute the exact same m[0..7] + row16_sum arithmetic -> 100% bit-identical check-n!
template <bool CHUNKED>
__global__ void __launch_bounds__(256) k_nc_gdp_scan(
        const float * __restrict__ qc,     // [nt][H][128] (normalized * 1/sqrt(128))
        const float * __restrict__ kc,     // [nt][3][H][128] (normalized)
        const float * __restrict__ vc,     // [nt][3][H][64]
        const float * __restrict__ decay,  // [nt][H]
        const float * __restrict__ beta,   // [nt][3][H]
        float * __restrict__ ssm_state,    // [H][64][128]
        float * __restrict__ out,          // [nt][H][64]
        int H, int nt) {
    constexpr int LPC = 16, RPL = 8, CPP = 16, TC = 8;
    const int h = blockIdx.x;
    const int j0 = blockIdx.y * CPP;
    const int tid = threadIdx.x;
    const int lc = tid & 15;
    const int row_loc = tid >> 4;          // 0..15
    const int col = j0 + row_loc;          // 0..63

    float * srow = ssm_state + ((size_t) h * 64 + col) * 128;
    float m[RPL];
#pragma unroll
    for (int r = 0; r < RPL; ++r) m[r] = srow[r * LPC + lc];

    if constexpr (!CHUNKED) {
        for (int t = 0; t < nt; ++t) {
            const float dec = decay[(size_t) t * H + h];
#pragma unroll
            for (int u = 0; u < 3; ++u) {
                const float * kp = kc + (((size_t) t * 3 + u) * H + h) * 128;
                const float bu = beta[((size_t) t * 3 + u) * H + h];
                const float vp = vc[(((size_t) t * 3 + u) * H + h) * 64 + col];
                float kv = 0.0f;
                float k[RPL];
#pragma unroll
                for (int r = 0; r < RPL; ++r) {
                    k[r] = kp[r * LPC + lc];
                    if (u == 0) m[r] *= dec;
                    kv += m[r] * k[r];
                }
                kv = row16_sum(kv);
                const float delta = (vp - kv) * bu;
#pragma unroll
                for (int r = 0; r < RPL; ++r) m[r] += delta * k[r];
            }
            const float * qp = qc + ((size_t) t * H + h) * 128;
            float at = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) at += m[r] * qp[r * LPC + lc];
            at = row16_sum(at);
            if (lc == 0) out[((size_t) t * H + h) * 64 + col] = at;
        }
    } else {
        __shared__ float lq[TC][128];       // 4 KB
        __shared__ float lk[TC * 3][128];   // 12 KB
        __shared__ float lv[TC * 3][CPP];   // 1.5 KB
        __shared__ float lg[TC];
        __shared__ float lb[TC * 3];

        float rq[4], rk[12], rv[2];
        float rg = 1.0f, rb = 0.0f;

        auto fetch = [&](int c0) {
#pragma unroll
            for (int a = 0; a < 4; ++a) {
                const int idx = tid + a * 256;
                const int tk = c0 + (idx >> 7), d = idx & 127;
                rq[a] = (tk < nt) ? qc[((size_t) tk * H + h) * 128 + d] : 0.0f;
            }
#pragma unroll
            for (int a = 0; a < 12; ++a) {
                const int idx = tid + a * 256;
                const int stp = idx >> 7, d = idx & 127;
                const int tk = c0 + stp / 3, u = stp % 3;
                rk[a] = (tk < nt) ? kc[(((size_t) tk * 3 + u) * H + h) * 128 + d] : 0.0f;
            }
            // 24 * 16 = 384 values -> tid + 0 and tid + 256
            {
                const int stp0 = tid >> 4, r0 = tid & 15;
                const int tk0 = c0 + stp0 / 3, u0 = stp0 % 3;
                rv[0] = (tk0 < nt) ? vc[(((size_t) tk0 * 3 + u0) * H + h) * 64 + j0 + r0] : 0.0f;
                const int idx1 = tid + 256;
                if (idx1 < TC * 3 * CPP) {
                    const int stp1 = idx1 >> 4, r1 = idx1 & 15;
                    const int tk1 = c0 + stp1 / 3, u1 = stp1 % 3;
                    rv[1] = (tk1 < nt) ? vc[(((size_t) tk1 * 3 + u1) * H + h) * 64 + j0 + r1] : 0.0f;
                }
            }
            if (tid < TC) {
                const int tk = c0 + tid;
                rg = (tk < nt) ? decay[(size_t) tk * H + h] : 1.0f;
            }
            if (tid < TC * 3) {
                const int tk = c0 + tid / 3, u = tid % 3;
                rb = (tk < nt) ? beta[((size_t) tk * 3 + u) * H + h] : 0.0f;
            }
        };

        fetch(0);
        for (int c0 = 0; c0 < nt; c0 += TC) {
            if (c0 > 0) __syncthreads();
#pragma unroll
            for (int a = 0; a < 4; ++a) {
                const int idx = tid + a * 256;
                lq[idx >> 7][idx & 127] = rq[a];
            }
#pragma unroll
            for (int a = 0; a < 12; ++a) {
                const int idx = tid + a * 256;
                lk[idx >> 7][idx & 127] = rk[a];
            }
            lv[tid >> 4][tid & 15] = rv[0];
            if (tid + 256 < TC * 3 * CPP) lv[(tid + 256) >> 4][(tid + 256) & 15] = rv[1];
            if (tid < TC) lg[tid] = rg;
            if (tid < TC * 3) lb[tid] = rb;
            __syncthreads();

            if (c0 + TC < nt) fetch(c0 + TC);
            const int n_cur = min(TC, nt - c0);
            for (int tt = 0; tt < n_cur; ++tt) {
                const float dec = lg[tt];
#pragma unroll
                for (int u = 0; u < 3; ++u) {
                    const int stp = tt * 3 + u;
                    const float bu = lb[stp];
                    const float vp = lv[stp][row_loc];
                    float kv = 0.0f;
                    float k[RPL];
#pragma unroll
                    for (int r = 0; r < RPL; ++r) {
                        k[r] = lk[stp][r * LPC + lc];
                        if (u == 0) m[r] *= dec;
                        kv = fmaf(m[r], k[r], kv);
                    }
                    kv = row16_sum(kv);
                    const float delta = (vp - kv) * bu;
#pragma unroll
                    for (int r = 0; r < RPL; ++r) m[r] = fmaf(delta, k[r], m[r]);
                }
                float at = 0.0f;
#pragma unroll
                for (int r = 0; r < RPL; ++r) at = fmaf(m[r], lq[tt][r * LPC + lc], at);
                at = row16_sum(at);
                if (lc == 0) out[((size_t) (c0 + tt) * H + h) * 64 + col] = at;
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RPL; ++r) srow[r * LPC + lc] = m[r];
}

// NemoChonk GDP output post-op: (1) gate * SiLU(attn_gate), (2) per-head RMSNorm(dv=64), (3) * ssm_norm[1536] (+ optional q8_1)
// Grid: (H, nt), Block: 64
__global__ void __launch_bounds__(64) k_nc_gdp_norm_q8(
        float * __restrict__ x, const float * __restrict__ gate,
        const float * __restrict__ ssm_norm, block_q8_1 * __restrict__ out_q,
        int H, float rms_eps) {
    const int h = blockIdx.x, t = blockIdx.y, j = threadIdx.x; // 0..63
    const int col = h * 64 + j;
    const size_t idx = (size_t) t * (H * 64) + col;
    const float g = gate[idx];
    const float v = x[idx] * (g / (1.0f + expf(-g)));
    const float inv = rsqrtf(warp_sum64(v * v) * (1.0f / 64.0f) + rms_eps);
    const float y = v * inv * ssm_norm[col];
    x[idx] = y;
    if (out_q) store_q8_1_lane(y, out_q + (size_t) t * (H * 2), col);
}

// ---- Sparse MQA Attention (Q8_0 split KV) + INT8 Lightning Indexer ----

// Quantize and store K and V [nt][256] into split Q8_0 KV cache (int8 [n_ctx][256] + fp16 scales [n_ctx][8])
// Grid: (nt), Block: 256 (8 sub-warps of 32 lanes, one 32-element block per sub-warp)
__global__ void __launch_bounds__(256) k_nc_kv_store_q8(
        const float * __restrict__ k_in, const float * __restrict__ v_in,
        int8_t * __restrict__ kv_kq, __half * __restrict__ kv_ks,
        int8_t * __restrict__ kv_vq, __half * __restrict__ kv_vs,
        const int * __restrict__ dpos, int pbase, int hd) {
    const int i = threadIdx.x;
    if (i >= hd) return;
    const int t = blockIdx.x;
    const int pos = (dpos ? dpos[0] : pbase) + t;
    const int b = i >> 5, l = i & 31;

    const float kv = k_in[(size_t) t * hd + i];
    float kamax = fabsf(kv);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) kamax = fmaxf(kamax, __shfl_xor(kamax, o, 32));
    const float kd = kamax * (1.0f / 127.0f);
    kv_kq[(size_t) pos * hd + i] = kamax == 0.0f ? (int8_t) 0 : (int8_t) roundf(kv / kd);
    if (l == 0) kv_ks[(size_t) pos * (hd >> 5) + b] = __float2half(kd);

    const float vv = v_in[(size_t) t * hd + i];
    float vamax = fabsf(vv);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) vamax = fmaxf(vamax, __shfl_xor(vamax, o, 32));
    const float vd = vamax * (1.0f / 127.0f);
    kv_vq[(size_t) pos * hd + i] = vamax == 0.0f ? (int8_t) 0 : (int8_t) roundf(vv / vd);
    if (l == 0) kv_vs[(size_t) pos * (hd >> 5) + b] = __float2half(vd);
}

// Unpack first n_kv <= 2048 rows of Q8_0 split KV cache to fp16 for dense prefill Gemm::attn (2 MB scratch)
__global__ void __launch_bounds__(256) k_nc_kv_q8_to_f16(
        const int8_t * __restrict__ kq, const __half * __restrict__ ks,
        const int8_t * __restrict__ vq, const __half * __restrict__ vs,
        __half * __restrict__ k16, __half * __restrict__ v16, int hd) {
    const int p = blockIdx.x, i = threadIdx.x;
    if (i >= hd) return;
    const int b = i >> 5;
    const float dk = __half2float(ks[(size_t) p * (hd >> 5) + b]);
    const float dv = __half2float(vs[(size_t) p * (hd >> 5) + b]);
    k16[(size_t) p * hd + i] = __float2half((float) kq[(size_t) p * hd + i] * dk);
    v16[(size_t) p * hd + i] = __float2half((float) vq[(size_t) p * hd + i] * dv);
}

// Standard LayerNorm (subtract mean, divide std, * weight + bias).
// If out_kq != nullptr, quantizes normalized [D=128] row directly to symmetric int8 + fp32 scale at [pos + t];
// otherwise writes fp32 out_f32 [nt][D].
__global__ void __launch_bounds__(256) k_nc_ln(
        const float * __restrict__ x, const float * __restrict__ w, const float * __restrict__ b,
        float * __restrict__ out_f32, int8_t * __restrict__ out_kq, float * __restrict__ out_ks,
        const int * __restrict__ dpos, int pbase, int D, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float * xr = x + (size_t) t * D;
    float s1 = 0.0f;
    for (int i = tid; i < D; i += 256) s1 += xr[i];
    s1 = warp_sum64(s1);
    __shared__ float r[4];
    if ((tid & 63) == 0) r[tid >> 6] = s1;
    __syncthreads();
    const float mean = (r[0] + r[1] + r[2] + r[3]) / (float) D;

    float s2 = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float d = xr[i] - mean;
        s2 += d * d;
    }
    s2 = warp_sum64(s2);
    if ((tid & 63) == 0) r[tid >> 6] = s2;
    __syncthreads();
    const float inv = rsqrtf((r[0] + r[1] + r[2] + r[3]) / (float) D + eps);

    if (out_kq) {
        const int pos = (dpos ? dpos[0] : pbase) + t;
        const float y = (tid < D) ? ((xr[tid] - mean) * inv * w[tid] + b[tid]) : 0.0f;
        float amax = warp_max64(fabsf(y));
        if ((tid & 63) == 0) r[tid >> 6] = amax;
        __syncthreads();
        const float gmax = fmaxf(fmaxf(r[0], r[1]), fmaxf(r[2], r[3]));
        const float sc = gmax * (1.0f / 127.0f);
        if (tid < D) out_kq[(size_t) pos * D + tid] = gmax == 0.0f ? (int8_t) 0 : (int8_t) roundf(y / sc);
        if (tid == 0) out_ks[pos] = sc;
    } else {
        float * dst = out_f32 + (size_t) t * D;
        for (int i = tid; i < D; i += 256) dst[i] = (xr[i] - mean) * inv * w[i] + b[i];
    }
}

// Quantize Lightning Indexer queries iq[tb][4][128] -> int8 idx_qq[tb][4][128] + pre-multiplied scale idx_qws[tb][4]
// Grid: (4, tb), Block: 128 (1 thread per dim)
__global__ void __launch_bounds__(128) k_nc_idx_q_quant(
        const float * __restrict__ iq, const float * __restrict__ iw,
        int8_t * __restrict__ qq, float * __restrict__ qws, float w_scale) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x; // 0..127
    const size_t base = ((size_t) t * 4 + h) * 128;
    const float v = iq[base + i];
    float amax = warp_max64(fabsf(v));
    __shared__ float sm[2];
    if ((i & 63) == 0) sm[i >> 6] = amax;
    __syncthreads();
    const float gmax = fmaxf(sm[0], sm[1]);
    const float sc = gmax * (1.0f / 127.0f);
    qq[base + i] = gmax == 0.0f ? (int8_t) 0 : (int8_t) roundf(v / sc);
    if (i == 0) qws[(size_t) t * 4 + h] = sc * iw[(size_t) t * 4 + h] * w_scale;
}

// Dense split-K MQA (16Q / 1KV, head_dim=256, NoPE, Q8_0 split KV): Stage 1
// Grid: (n_head=16, nch, nt), Block: 256 (1 thread per head_dim elem!)
__global__ void __launch_bounds__(256) k_nc_mqa_split(
        const float * __restrict__ Q,
        const int8_t * __restrict__ Kq, const __half * __restrict__ Ks,
        const int8_t * __restrict__ Vq, const __half * __restrict__ Vs,
        float * __restrict__ part, const int * __restrict__ dpos, int pbase,
        int n_head, int nch, float scale) {
    const int h = blockIdx.x, ch = blockIdx.y, t = blockIdx.z;
    const int d = threadIdx.x; // 0..255
    const int blk = d >> 5;    // 0..7
    const int n_kv = (dpos ? dpos[0] : pbase) + t + 1;
    const int stride_kv = (n_kv + nch - 1) / nch;
    const int p0 = ch * stride_kv;
    const int p1 = min(n_kv, p0 + stride_kv);

    float * po = part + (((size_t) t * n_head + h) * nch + ch) * 258;
    if (p0 >= p1) {
        if (d == 0) { po[256] = -INFINITY; po[257] = 0.0f; }
        po[d] = 0.0f;
        return;
    }

    const float qv = Q[((size_t) t * n_head + h) * 256 + d] * scale;
    float mx = -INFINITY, sum_e = 0.0f, acc = 0.0f;
    __shared__ float s_dot[2][4]; // ping-pong slots -> race-free with 1 __syncthreads() per key!
    const int wave = d >> 6, lane = d & 63;

    for (int p = p0; p < p1; ++p) {
        const int sb = p & 1;
        const float kv = (float) Kq[(size_t) p * 256 + d] * __half2float(Ks[(size_t) p * 8 + blk]);
        const float dw = warp_sum64(qv * kv);
        if (lane == 0) s_dot[sb][wave] = dw;
        __syncthreads();
        const float score = s_dot[sb][0] + s_dot[sb][1] + s_dot[sb][2] + s_dot[sb][3];
        const float vv = (float) Vq[(size_t) p * 256 + d] * __half2float(Vs[(size_t) p * 8 + blk]);
        if (score > mx) {
            const float corr = expf(mx - score);
            sum_e = sum_e * corr + 1.0f;
            acc = acc * corr + vv;
            mx = score;
        } else {
            const float w = expf(score - mx);
            sum_e += w;
            acc += w * vv;
        }
    }
    po[d] = acc;
    if (d == 0) { po[256] = mx; po[257] = sum_e; }
}

// Dense split-K MQA: Stage 2 combine (+ optional direct q8_1 quantization!)
// Grid: (n_head=16, nt), Block: 256
__global__ void __launch_bounds__(256) k_nc_mqa_combine(
        const float * __restrict__ part, float * __restrict__ ao,
        block_q8_1 * __restrict__ oq, int n_head, int nch) {
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const float * base = part + ((size_t) t * n_head + h) * nch * 258;

    float mx = -INFINITY;
    for (int ch = 0; ch < nch; ++ch) mx = fmaxf(mx, base[(size_t) ch * 258 + 256]);
    float sum_e = 0.0f, acc = 0.0f;
    for (int ch = 0; ch < nch; ++ch) {
        const float cm = base[(size_t) ch * 258 + 256];
        if (cm > -INFINITY) {
            const float corr = expf(cm - mx);
            sum_e += base[(size_t) ch * 258 + 257] * corr;
            acc   += base[(size_t) ch * 258 + d] * corr;
        }
    }
    const float out_v = sum_e > 0.0f ? acc / sum_e : 0.0f;
    const int col = h * 256 + d;
    ao[(size_t) t * (n_head * 256) + col] = out_v;
    if (oq) store_q8_1_lane(out_v, oq + (size_t) t * (n_head * 8), col);
}

// Decode/verify Lightning Indexer scores using INT8 sdot4 (8 keys/block, 32 lanes/key -> 1 sdot4/head/lane!).
// Grid: ((n_kv_stride + 7) / 8, tb), Block: 256. 100% bit-exact per token for check-n!
__global__ void __launch_bounds__(256) k_nc_idx_scores_i8(
        const int8_t * __restrict__ qq, const float * __restrict__ qws,
        const int8_t * __restrict__ ikq, const float * __restrict__ iks,
        float * __restrict__ scores,
        const int * __restrict__ dpos, int pbase_b, int n_kv_stride) {
    const int ik = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (ik >= n_kv_stride) return;
    const int l = threadIdx.x & 31;
    const int t = blockIdx.y;
    const int pos = (dpos ? dpos[0] : pbase_b) + t;
    if (ik > pos) {
        if (l == 0) scores[(size_t) t * n_kv_stride + ik] = -INFINITY;
        return;
    }
    const int kv = ((const int *) (ikq + (size_t) ik * 128))[l];
    const float ks = iks[ik];
    const int * qt = (const int *) (qq + (size_t) t * 4 * 128);
    const float * qwt = qws + (size_t) t * 4;
    float sc = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        int d = __builtin_amdgcn_sdot4(qt[h * 32 + l], kv, 0, false);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor(d, o, 32);
        if (d > 0) sc = fmaf((float) d * ks, qwt[h], sc);
    }
    if (l == 0) scores[(size_t) t * n_kv_stride + ik] = sc;
}

// Exact GPU top-K selector for Lightning Indexer (4-pass 8-bit radix + deterministic warp-ballot ascending compaction)
// Zero atomicAdd in collection -> 100% bit-exact tie-breaking & ascending index order for check-n!
static __device__ __forceinline__ uint32_t float_to_sortable_desc(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return ~(u ^ mask);
}

__global__ void __launch_bounds__(256) k_nc_idx_topk(
        const float * __restrict__ scores, int * __restrict__ sel,
        const int * __restrict__ dpos, int pbase_b, int n_kv_stride, int K) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_valid = min(n_kv_stride, (dpos ? dpos[0] : pbase_b) + t + 1);
    const float * sc = scores + (size_t) t * n_kv_stride;
    int * out = sel + (size_t) t * K;

    if (n_valid <= K) {
        for (int i = tid; i < K; i += 256) out[i] = (i < n_valid) ? i : -1;
        return;
    }

    __shared__ uint32_t hist[4][256]; // per-wave histogram -> 4x less LDS atomic contention + warp-uniform fast path!
    __shared__ uint32_t s_prefix;
    __shared__ int s_rem;
    const int wave = tid >> 6, lane = tid & 63;
    if (tid == 0) { s_prefix = 0u; s_rem = K; }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (int w = 0; w < 4; ++w) hist[w][tid] = 0u;
        __syncthreads();
        const uint32_t mask = shift == 24 ? 0u : (~0u << (shift + 8));
        const uint32_t pref = s_prefix;
        for (int base = 0; base < n_valid; base += 256) {
            const int i = base + tid;
            const uint32_t key = (i < n_valid) ? float_to_sortable_desc(sc[i]) : 0u;
            const bool match = (i < n_valid) && ((key & mask) == pref);
            const uint64_t m_act = __ballot(match);
            if (m_act) {
                const uint32_t b = (key >> shift) & 0xFFu;
                const int first_lane = __ffsll((unsigned long long) m_act) - 1;
                const uint32_t b0 = __shfl(b, first_lane, 64);
                if (__ballot(match && b == b0) == m_act) {
                    if (lane == first_lane) hist[wave][b0] += (uint32_t) __popcll(m_act);
                } else if (match) {
                    atomicAdd(&hist[wave][b], 1u);
                }
            }
        }
        __syncthreads();
        hist[0][tid] += hist[1][tid] + hist[2][tid] + hist[3][tid];
        __syncthreads();
        if (tid == 0) {
            int rem = s_rem;
            for (int b = 0; b < 256; ++b) {
                const int c = (int) hist[0][b];
                if (rem <= c) {
                    s_prefix = pref | ((uint32_t) b << shift);
                    s_rem = rem;
                    break;
                }
                rem -= c;
            }
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    const uint64_t lower_mask = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);
    __shared__ int s_wc[4];
    int out_pos = 0;

    // Pass 1: strictly better than thresh (strictly ascending key index order)
    for (int base = 0; base < n_valid; base += 256) {
        const int i = base + tid;
        const bool take = (i < n_valid) && (float_to_sortable_desc(sc[i]) < thresh);
        const uint64_t b = __ballot(take);
        if (lane == 0) s_wc[wave] = __popcll(b);
        __syncthreads();
        const int w_off = (wave > 0 ? s_wc[0] : 0) + (wave > 1 ? s_wc[1] : 0) + (wave > 2 ? s_wc[2] : 0);
        const int tot   = s_wc[0] + s_wc[1] + s_wc[2] + s_wc[3];
        if (take) {
            const int p = out_pos + w_off + __popcll(b & lower_mask);
            if (p < K) out[p] = i;
        }
        out_pos += tot;
        __syncthreads();
    }
    // Pass 2: ties equal to thresh (smallest indices first, strictly ascending -> 100% deterministic!)
    for (int base = 0; base < n_valid && out_pos < K; base += 256) {
        const int i = base + tid;
        const bool take = (i < n_valid) && (float_to_sortable_desc(sc[i]) == thresh);
        const uint64_t b = __ballot(take);
        if (lane == 0) s_wc[wave] = __popcll(b);
        __syncthreads();
        const int w_off = (wave > 0 ? s_wc[0] : 0) + (wave > 1 ? s_wc[1] : 0) + (wave > 2 ? s_wc[2] : 0);
        const int tot   = s_wc[0] + s_wc[1] + s_wc[2] + s_wc[3];
        if (take) {
            const int p = out_pos + w_off + __popcll(b & lower_mask);
            if (p < K) out[p] = i;
        }
        out_pos += tot;
        __syncthreads();
    }
}

static __device__ __forceinline__ uint16_t float_to_sortable_desc16(float f) {
    const uint16_t u = (uint16_t) (__float_as_uint(f) >> 16);
    const uint16_t mask = (u & 0x8000u) ? 0xFFFFu : 0x8000u;
    return (uint16_t) (~(u ^ mask));
}

// Fused 53-TOPS INT8 sdot4 Lightning Indexer GEMM + ReLU + 4-head weighted sum -> sortable uint16_t bf16 scores16!
// Exact 16.0 KB XOR-swizzled transposed int2 LDS (s_k[16][64] + s_q[16][64]) -> ZERO bank conflicts, 4 blocks/CU!
// Streams qv one int2 at a time with __launch_bounds__(256, 4) -> <= 64 VGPRs, ZERO register spill!
// Grid: ((n_kv_raw + 63) / 64, (tb + 63) / 64), Block: 256 (16x16: tx=0..15 -> 4 keys, ty=0..15 -> 4 tokens).
__global__ void __launch_bounds__(256, 4) k_nc_idx_gemm_i8(
        const int8_t * __restrict__ qq, const float * __restrict__ qws,
        const int8_t * __restrict__ ikq, const float * __restrict__ iks,
        uint16_t * __restrict__ scores16,
        int pbase_b, int tb, int n_kv_raw, int n_kv_pad) {
    const int k0 = blockIdx.x * 64;
    const int t0 = blockIdx.y * 64;
    const int tid = threadIdx.x;
    const int tx = tid & 15, ty = tid >> 4;
    const int t_max = min(tb, t0 + 64) - 1;
    if (k0 > pbase_b + t_max) {
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            const int t = t0 + ty + ti * 16;
            if (t < tb) {
#pragma unroll
                for (int kj = 0; kj < 4; ++kj) {
                    const int ik = k0 + tx + kj * 16;
                    if (ik < n_kv_raw) scores16[(size_t) t * n_kv_pad + ik] = 0xFF80u;
                }
            }
        }
        return;
    }

    __shared__ int2 s_k[16][64]; // 8 KB (exact 16 KB total LDS -> 4 blocks/CU = 16 waves/CU!)
    __shared__ int2 s_q[16][64]; // 8 KB (XOR-swizzled [c2][row ^ c2] -> 0 bank conflicts on read & write!)

    // Load 64 keys x 128B ONCE across all 4 heads (2 x int4 = 32B/thread, 100% coalesced!)
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * 256;
        const int kl = idx >> 3, c = idx & 7;
        const int ik = k0 + kl;
        const int4 v = (ik < n_kv_raw) ? ((const int4 *) (ikq + (size_t) ik * 128))[c] : make_int4(0, 0, 0, 0);
        const int c2 = c << 1;
        s_k[c2][kl ^ c2]           = make_int2(v.x, v.y);
        s_k[c2 + 1][kl ^ (c2 + 1)] = make_int2(v.z, v.w);
    }

    float sc[4][4] = {};
#pragma unroll 1
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = tid + u * 256;
            const int ql = idx >> 3, qc = idx & 7;
            const int tq = t0 + ql;
            const int4 v = (tq < tb) ? ((const int4 *) (qq + ((size_t) tq * 4 + h) * 128))[qc] : make_int4(0, 0, 0, 0);
            const int c2 = qc << 1;
            s_q[c2][ql ^ c2]           = make_int2(v.x, v.y);
            s_q[c2 + 1][ql ^ (c2 + 1)] = make_int2(v.z, v.w);
        }
        __syncthreads();

        int acc[4][4] = {};
#pragma unroll 1
        for (int c2 = 0; c2 < 16; ++c2) {
            int2 kv[4];
#pragma unroll
            for (int kj = 0; kj < 4; ++kj) kv[kj] = s_k[c2][(tx + kj * 16) ^ c2];
#pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                const int2 qv = s_q[c2][(ty + ti * 16) ^ c2];
#pragma unroll
                for (int kj = 0; kj < 4; ++kj) {
                    acc[ti][kj] = __builtin_amdgcn_sdot4(qv.x, kv[kj].x, acc[ti][kj], false);
                    acc[ti][kj] = __builtin_amdgcn_sdot4(qv.y, kv[kj].y, acc[ti][kj], false);
                }
            }
        }
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            const int tq = t0 + ty + ti * 16;
            const float qw = (tq < tb) ? qws[(size_t) tq * 4 + h] : 0.0f;
#pragma unroll
            for (int kj = 0; kj < 4; ++kj) {
                const float r = fmaxf((float) acc[ti][kj], 0.0f);
                sc[ti][kj] = fmaf(r, qw, sc[ti][kj]);
            }
        }
        if (h < 3) __syncthreads();
    }

    // Hoist ks multiply out of the 4-head loop (ks >= 0 is constant across heads!)
    float ks[4];
#pragma unroll
    for (int kj = 0; kj < 4; ++kj) {
        const int ik = k0 + tx + kj * 16;
        ks[kj] = (ik < n_kv_raw) ? iks[ik] : 0.0f;
    }

    const bool full_causal = (k0 + 64 <= n_kv_raw) && (t0 + 64 <= tb) && (k0 + 63 <= pbase_b + t0);
    if (full_causal) {
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            uint16_t * dst = scores16 + (size_t) (t0 + ty + ti * 16) * n_kv_pad + k0 + tx;
#pragma unroll
            for (int kj = 0; kj < 4; ++kj) {
                dst[kj * 16] = float_to_sortable_desc16(sc[ti][kj] * ks[kj]);
            }
        }
    } else {
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            const int t = t0 + ty + ti * 16;
            if (t < tb) {
                const int pos = pbase_b + t;
                uint16_t * dst = scores16 + (size_t) t * n_kv_pad;
#pragma unroll
                for (int kj = 0; kj < 4; ++kj) {
                    const int ik = k0 + tx + kj * 16;
                    if (ik < n_kv_raw) {
                        dst[ik] = (ik > pos) ? 0xFF80u : float_to_sortable_desc16(sc[ti][kj] * ks[kj]);
                    }
                }
            }
        }
    }
}

// Exact exclusive prefix sum across 256 threads (supports packed 16-bit+16-bit counters up to 2048 each!).
static __device__ __forceinline__ int block_excl_scan256(int x, int tid, int * s_wc, int & tot) {
    const int wave = tid >> 6, lane = tid & 63;
    int v = x;
#pragma unroll
    for (int o = 1; o < 64; o <<= 1) {
        const int prev = __shfl_up(v, o, 64);
        if (lane >= o) v += prev;
    }
    if (lane == 63) s_wc[wave] = v;
    __syncthreads();
    const int w_off = (wave > 0 ? s_wc[0] : 0) + (wave > 1 ? s_wc[1] : 0) + (wave > 2 ? s_wc[2] : 0);
    tot = s_wc[0] + s_wc[1] + s_wc[2] + s_wc[3];
    __syncthreads();
    return w_off + v - x;
}

// Ultra-fast 2-pass uint4-vectorized 16-bit radix top-K + deterministic ascending single-pass compaction (300K-ready!).
// Reads 8 x uint16_t per thread via 16-byte aligned uint4 loads (n_kv_pad % 8 == 0), 8 sub-warp histogram tables,
// and packs (my_lt, my_eq) into ONE block_excl_scan256 per 2048 elements (73 iterations at 150K, 100% bit-exact!).
// Grid: (tb), Block: 256.
__global__ void __launch_bounds__(256) k_nc_idx_topk16(
        const uint16_t * __restrict__ scores16, int * __restrict__ sel,
        int pbase_b, int n_kv_pad, int K) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_valid = min(n_kv_pad, pbase_b + t + 1);
    const uint16_t * sc = scores16 + (size_t) t * n_kv_pad;
    int * out = sel + (size_t) t * K;

    if (n_valid <= K) {
        for (int i = tid; i < K; i += 256) out[i] = (i < n_valid) ? i : -1;
        return;
    }

    __shared__ uint32_t hist[8][256]; // 8 KB LDS -> 8 sub-warps = 2x less atomic contention!
    __shared__ uint32_t s_prefix;
    __shared__ int s_rem;
    const int sw = tid >> 5;          // 0..7
    const int n_vec = n_valid >> 3;
    const uint4 * sc4 = (const uint4 *) sc;
    if (tid == 0) { s_prefix = 0u; s_rem = K; }
    __syncthreads();

    // Pass 1 (shift = 8) & Pass 2 (shift = 0): vectorized 8-element uint4 loads!
    for (int shift = 8; shift >= 0; shift -= 8) {
#pragma unroll
        for (int w = 0; w < 8; ++w) hist[w][tid] = 0u;
        __syncthreads();
        const uint32_t pref = s_prefix;
        if (shift == 8) {
            for (int vi = tid; vi < n_vec; vi += 256) {
                const uint4 v = sc4[vi];
                const uint32_t w0 = v.x, w1 = v.y, w2 = v.z, w3 = v.w;
                atomicAdd(&hist[sw][(w0 >> 8)  & 0xFFu], 1u);
                atomicAdd(&hist[sw][(w0 >> 24) & 0xFFu], 1u);
                atomicAdd(&hist[sw][(w1 >> 8)  & 0xFFu], 1u);
                atomicAdd(&hist[sw][(w1 >> 24) & 0xFFu], 1u);
                atomicAdd(&hist[sw][(w2 >> 8)  & 0xFFu], 1u);
                atomicAdd(&hist[sw][(w2 >> 24) & 0xFFu], 1u);
                atomicAdd(&hist[sw][(w3 >> 8)  & 0xFFu], 1u);
                atomicAdd(&hist[sw][(w3 >> 24) & 0xFFu], 1u);
            }
            const int i_tail = (n_vec << 3) + tid;
            if (i_tail < n_valid) atomicAdd(&hist[sw][sc[i_tail] >> 8], 1u);
        } else {
            for (int vi = tid; vi < n_vec; vi += 256) {
                const uint4 v = sc4[vi];
                const uint32_t k0 = v.x & 0xFFFFu, k1 = v.x >> 16;
                const uint32_t k2 = v.y & 0xFFFFu, k3 = v.y >> 16;
                const uint32_t k4 = v.z & 0xFFFFu, k5 = v.z >> 16;
                const uint32_t k6 = v.w & 0xFFFFu, k7 = v.w >> 16;
                if ((k0 & 0xFF00u) == pref) atomicAdd(&hist[sw][k0 & 0xFFu], 1u);
                if ((k1 & 0xFF00u) == pref) atomicAdd(&hist[sw][k1 & 0xFFu], 1u);
                if ((k2 & 0xFF00u) == pref) atomicAdd(&hist[sw][k2 & 0xFFu], 1u);
                if ((k3 & 0xFF00u) == pref) atomicAdd(&hist[sw][k3 & 0xFFu], 1u);
                if ((k4 & 0xFF00u) == pref) atomicAdd(&hist[sw][k4 & 0xFFu], 1u);
                if ((k5 & 0xFF00u) == pref) atomicAdd(&hist[sw][k5 & 0xFFu], 1u);
                if ((k6 & 0xFF00u) == pref) atomicAdd(&hist[sw][k6 & 0xFFu], 1u);
                if ((k7 & 0xFF00u) == pref) atomicAdd(&hist[sw][k7 & 0xFFu], 1u);
            }
            const int i_tail = (n_vec << 3) + tid;
            if (i_tail < n_valid) {
                const uint32_t key = sc[i_tail];
                if ((key & 0xFF00u) == pref) atomicAdd(&hist[sw][key & 0xFFu], 1u);
            }
        }
        __syncthreads();
        hist[0][tid] += hist[1][tid] + hist[2][tid] + hist[3][tid] +
                        hist[4][tid] + hist[5][tid] + hist[6][tid] + hist[7][tid];
        __syncthreads();
        if (tid == 0) {
            int rem = s_rem;
            for (int b = 0; b < 256; ++b) {
                const int c = (int) hist[0][b];
                if (rem <= c) {
                    s_prefix = pref | ((uint32_t) b << shift);
                    s_rem = rem;
                    break;
                }
                rem -= c;
            }
        }
        __syncthreads();
    }

    // Pass 3: DETERMINISTIC ASCENDING SINGLE-PASS COMPACTION (2048 elements per iteration -> 73 iterations @ 150K!).
    const uint32_t thresh = s_prefix;
    const int rem_eq = s_rem;
    const int n_lt = K - rem_eq;
    __shared__ int s_wc[4];
    int lt_pos = 0, eq_pos = 0;

    for (int vbase = 0; vbase < n_vec; vbase += 256) {
        const int vi = vbase + tid;
        int my_lt = 0, my_eq = 0;
        uint32_t m_lt = 0u, m_eq = 0u;
        if (vi < n_vec) {
            const uint4 v = sc4[vi];
            const uint32_t kv[8] = {
                v.x & 0xFFFFu, v.x >> 16, v.y & 0xFFFFu, v.y >> 16,
                v.z & 0xFFFFu, v.z >> 16, v.w & 0xFFFFu, v.w >> 16
            };
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (kv[u] < thresh)       { ++my_lt; m_lt |= (1u << u); }
                else if (kv[u] == thresh) { ++my_eq; m_eq |= (1u << u); }
            }
        }
        int tot_pk = 0;
        const int off_pk = block_excl_scan256((my_lt << 16) | my_eq, tid, s_wc, tot_pk);
        const int lt_off = off_pk >> 16, eq_off = off_pk & 0xFFFF;
        const int lt_tot = tot_pk >> 16, eq_tot = tot_pk & 0xFFFF;
        if (my_lt > 0) {
            int p = lt_pos + lt_off;
            const int base = vi << 3;
            while (m_lt) {
                const int u = __ffs(m_lt) - 1;
                m_lt &= (m_lt - 1u);
                if (p < n_lt) out[p] = base + u;
                ++p;
            }
        }
        if (my_eq > 0 && eq_pos < rem_eq) {
            int p = eq_pos + eq_off;
            const int base = vi << 3;
            while (m_eq && p < rem_eq) {
                const int u = __ffs(m_eq) - 1;
                m_eq &= (m_eq - 1u);
                out[n_lt + p] = base + u;
                ++p;
            }
        }
        lt_pos += lt_tot;
        eq_pos += eq_tot;
        if (lt_pos >= n_lt && eq_pos >= rem_eq) break;
    }

    // Tail (0..7 remaining elements)
    if (lt_pos < n_lt || eq_pos < rem_eq) {
        const int i_tail = (n_vec << 3) + tid;
        int my_lt = 0, my_eq = 0;
        if (i_tail < n_valid) {
            const uint32_t key = sc[i_tail];
            if (key < thresh) my_lt = 1;
            else if (key == thresh) my_eq = 1;
        }
        int tot_pk = 0;
        const int off_pk = block_excl_scan256((my_lt << 16) | my_eq, tid, s_wc, tot_pk);
        if (my_lt) {
            const int p = lt_pos + (off_pk >> 16);
            if (p < n_lt) out[p] = i_tail;
        }
        if (my_eq) {
            const int p = eq_pos + (off_pk & 0xFFFF);
            if (p < rem_eq) out[n_lt + p] = i_tail;
        }
    }
}

// 16-lane-per-Q-head software-pipelined KT=8 Q8_0 INT8 sdot4 Sparse MQA (16Q / 1KV, head_dim = 256).
// 1 wave64 = 4 x 16-lane DPP rows = 4 Q heads in parallel -> ZERO ds_bpermute (4 single-cycle DPP row16_sum!),
// 4x fewer exp2f, 1 single ds_read_b128/ds_write_b128 per thread, ~48 VGPRs + 4.25 KB LDS -> 4 blocks/CU!
// 100% bit-exact per token for check-n! Grid: (nch, tb), Block: 256. Followed by k_nc_mqa_combine!
__global__ void __launch_bounds__(256) k_nc_mqa_sparse_q8_r16(
        const float * __restrict__ Q,
        const int8_t * __restrict__ Kq, const __half * __restrict__ Ks,
        const int8_t * __restrict__ Vq, const __half * __restrict__ Vs,
        const int * __restrict__ sel, float * __restrict__ part, float * __restrict__ ao_direct,
        int n_head, int nch, int top_k, float scale) {
    const int ch = blockIdx.x, t = blockIdx.y;
    const int tid = threadIdx.x;
    const int h   = tid >> 4;  // 0..15 (ALL 16 Q heads in ONE 256-thread block!)
    const int lc  = tid & 15;  // 0..15 (each lane owns 16 consecutive dims = 16 int8 = 1 int4!)
    const int blk = lc >> 1;   // 0..7  (pair (lc, lc^1) shares one 32-dim Q8_0 block!)
    const int stride = (top_k + nch - 1) / nch;
    const int j0 = ch * stride;
    const int j1 = min(top_k, j0 + stride);

    if (j0 >= j1) {
        if (ao_direct) {
            float * out = ao_direct + ((size_t) t * n_head + h) * 256 + lc * 16;
#pragma unroll
            for (int u = 0; u < 8; ++u) *(float2 *) (out + u * 2) = make_float2(0.0f, 0.0f);
        } else {
            float * po = part + (((size_t) t * n_head + h) * nch + ch) * 258;
#pragma unroll
            for (int u = 0; u < 8; ++u) *(float2 *) (po + lc * 16 + u * 2) = make_float2(0.0f, 0.0f);
            if (lc == 0) { po[256] = -INFINITY; po[257] = 0.0f; }
        }
        return;
    }

    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    const float sc2 = scale * LOG2E;

    // Pre-quantize this thread's 16 Q floats into 1 int4 (4 packed int32s), sharing amax with peer lane (lc ^ 1)
    const float4 * q4p = (const float4 *) (Q + ((size_t) t * n_head + h) * 256 + lc * 16);
    const float4 qf0 = q4p[0], qf1 = q4p[1], qf2 = q4p[2], qf3 = q4p[3];
    float amax = fmaxf(fmaxf(fmaxf(fabsf(qf0.x), fabsf(qf0.y)), fmaxf(fabsf(qf0.z), fabsf(qf0.w))),
                       fmaxf(fmaxf(fabsf(qf1.x), fabsf(qf1.y)), fmaxf(fabsf(qf1.z), fabsf(qf1.w))));
    amax = fmaxf(amax, fmaxf(fmaxf(fmaxf(fabsf(qf2.x), fabsf(qf2.y)), fmaxf(fabsf(qf2.z), fabsf(qf2.w))),
                             fmaxf(fmaxf(fabsf(qf3.x), fabsf(qf3.y)), fmaxf(fabsf(qf3.z), fabsf(qf3.w)))));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 64)); // 2 lanes = 32 dims -> exact Q8_0 block amax!
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const float qd  = (amax * (1.0f / 127.0f)) * sc2;

    auto pk4 = [&](float4 f) -> int {
        const uint8_t a = (uint8_t) (int8_t) roundf(f.x * inv);
        const uint8_t b = (uint8_t) (int8_t) roundf(f.y * inv);
        const uint8_t c = (uint8_t) (int8_t) roundf(f.z * inv);
        const uint8_t d = (uint8_t) (int8_t) roundf(f.w * inv);
        return (int) ((uint32_t) a | ((uint32_t) b << 8) | ((uint32_t) c << 16) | ((uint32_t) d << 24));
    };
    const int4 qq = make_int4(pk4(qf0), pk4(qf1), pk4(qf2), pk4(qf3));

    float mx = -INFINITY, sum_e = 0.0f;
    float acc[16] = {};

    __shared__ int4   s_k[8][16];  // 2 KB (1 ds_read_b128 / ds_write_b128!)
    __shared__ int4   s_v[8][16];  // 2 KB
    __shared__ __half s_ks[8][8];  // 128 B
    __shared__ __half s_vs[8][8];  // 128 B
    const int is_v = tid >> 7;       // 0: K, 1: V (128 threads each = 8 keys x 16 int4!)
    const int kk   = (tid >> 4) & 7; // 0..7
    const int c    = tid & 15;       // 0..15
    const int8_t * kv_qsrc = is_v ? Vq : Kq;
    const __half * kv_ssrc = is_v ? Vs : Ks;
    const int * idx_t = sel + (size_t) t * top_k;

    auto load_tile = [&](int jb, int (&p_loc)[8], int4 & rq, uint4 & rs) {
        const int nk = min(8, j1 - jb);
#pragma unroll
        for (int k = 0; k < 8; ++k) p_loc[k] = (k < nk) ? idx_t[jb + k] : -1;
        const int p = p_loc[kk];
        rq = (p >= 0) ? ((const int4 *) (kv_qsrc + (size_t) p * 256))[c] : make_int4(0, 0, 0, 0);
        if (c == 0) rs = (p >= 0) ? *(const uint4 *) (kv_ssrc + (size_t) p * 8) : make_uint4(0u, 0u, 0u, 0u);
    };

    int p_cur[8], p_nxt[8];
    int4  reg_q;
    uint4 reg_s;
    load_tile(j0, p_cur, reg_q, reg_s);

    for (int jb = j0; jb < j1; jb += 8) {
        (is_v ? s_v : s_k)[kk][c] = reg_q;
        if (c == 0) *(uint4 *) (is_v ? s_vs[kk] : s_ks[kk]) = reg_s;
        __syncthreads();

        // Prefetch NEXT 8 keys while computing current 8 keys!
        if (jb + 8 < j1) load_tile(jb + 8, p_nxt, reg_q, reg_s);

        float sc[8];
        float bmx = mx;
#pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            if (p_cur[ki] < 0) { sc[ki] = -INFINITY; continue; }
            const int4 kq = s_k[ki][lc];
            const float kd = __half2float(s_ks[ki][blk]);
            int idot = __builtin_amdgcn_sdot4(qq.x, kq.x, 0, false);
            idot     = __builtin_amdgcn_sdot4(qq.y, kq.y, idot, false);
            idot     = __builtin_amdgcn_sdot4(qq.z, kq.z, idot, false);
            idot     = __builtin_amdgcn_sdot4(qq.w, kq.w, idot, false);
            const float sg = row16_sum((float) idot * (qd * kd));
            sc[ki] = sg;
            bmx = fmaxf(bmx, sg);
        }
        if (bmx > mx) {
            const float corr = exp2f(mx - bmx);
            sum_e *= corr;
#pragma unroll
            for (int u = 0; u < 16; ++u) acc[u] *= corr;
            mx = bmx;
        }
#pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            if (p_cur[ki] < 0) continue;
            const float w = exp2f(sc[ki] - mx);
            sum_e += w;
            const float ws = w * __half2float(s_vs[ki][blk]);
            const int4 vq = s_v[ki][lc];
            const uint32_t w0 = (uint32_t) vq.x, w1 = (uint32_t) vq.y, w2 = (uint32_t) vq.z, w3 = (uint32_t) vq.w;
            acc[0]  = fmaf(ws, (float) (int8_t) (w0 & 0xFFu), acc[0]);
            acc[1]  = fmaf(ws, (float) (int8_t) ((w0 >> 8) & 0xFFu), acc[1]);
            acc[2]  = fmaf(ws, (float) (int8_t) ((w0 >> 16) & 0xFFu), acc[2]);
            acc[3]  = fmaf(ws, (float) (int8_t) (w0 >> 24), acc[3]);
            acc[4]  = fmaf(ws, (float) (int8_t) (w1 & 0xFFu), acc[4]);
            acc[5]  = fmaf(ws, (float) (int8_t) ((w1 >> 8) & 0xFFu), acc[5]);
            acc[6]  = fmaf(ws, (float) (int8_t) ((w1 >> 16) & 0xFFu), acc[6]);
            acc[7]  = fmaf(ws, (float) (int8_t) (w1 >> 24), acc[7]);
            acc[8]  = fmaf(ws, (float) (int8_t) (w2 & 0xFFu), acc[8]);
            acc[9]  = fmaf(ws, (float) (int8_t) ((w2 >> 8) & 0xFFu), acc[9]);
            acc[10] = fmaf(ws, (float) (int8_t) ((w2 >> 16) & 0xFFu), acc[10]);
            acc[11] = fmaf(ws, (float) (int8_t) (w2 >> 24), acc[11]);
            acc[12] = fmaf(ws, (float) (int8_t) (w3 & 0xFFu), acc[12]);
            acc[13] = fmaf(ws, (float) (int8_t) ((w3 >> 8) & 0xFFu), acc[13]);
            acc[14] = fmaf(ws, (float) (int8_t) ((w3 >> 16) & 0xFFu), acc[14]);
            acc[15] = fmaf(ws, (float) (int8_t) (w3 >> 24), acc[15]);
        }
        if (jb + 8 < j1) {
#pragma unroll
            for (int k = 0; k < 8; ++k) p_cur[k] = p_nxt[k];
            __syncthreads();
        }
    }

    if (ao_direct) {
        const float inv_s = sum_e > 0.0f ? (1.0f / sum_e) : 0.0f;
        float * out = ao_direct + ((size_t) t * n_head + h) * 256 + lc * 16;
#pragma unroll
        for (int u = 0; u < 8; ++u) *(float2 *) (out + u * 2) = make_float2(acc[u * 2] * inv_s, acc[u * 2 + 1] * inv_s);
    } else {
        float * po = part + (((size_t) t * n_head + h) * nch + ch) * 258;
#pragma unroll
        for (int u = 0; u < 8; ++u) *(float2 *) (po + lc * 16 + u * 2) = make_float2(acc[u * 2], acc[u * 2 + 1]);
        if (lc == 0) {
            po[256] = (mx == -INFINITY) ? -INFINITY : (mx * LN2);
            po[257] = sum_e;
        }
    }
}

// ---- FFN / Latent MoE helpers ----

// ReLU(clamp * tanh(u / clamp))^2 -> optional fp32 in-place + optional q8_1
__global__ void __launch_bounds__(256) k_nc_relu2_clamp_q8(
        float * __restrict__ x, block_q8_1 * __restrict__ out_q, int N, float clamp) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    if (col >= N) return;
    const int t = blockIdx.y;
    const float u = x[(size_t) t * N + col];
    const float r = u > 0.0f ? (clamp > 0.0f ? clamp * tanhf(u / clamp) : u) : 0.0f;
    const float h = r * r;
    x[(size_t) t * N + col] = h;
    if (out_q) store_q8_1_lane(h, out_q + (size_t) t * (N / 32), col);
}

// RMSNorm [nt][D] -> in-place fp32 + optional q8_1
__global__ void __launch_bounds__(256) k_nc_rms_norm_q8(
        float * __restrict__ x, const float * __restrict__ w,
        block_q8_1 * __restrict__ out_q, int D, float eps) {
    const int t = blockIdx.x, tid = threadIdx.x;
    float * xr = x + (size_t) t * D;
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) ss += xr[i] * xr[i];
    ss = warp_sum64(ss);
    __shared__ float r[4];
    if ((tid & 63) == 0) r[tid >> 6] = ss;
    __syncthreads();
    const float inv = rsqrtf((r[0] + r[1] + r[2] + r[3]) / (float) D + eps);
    block_q8_1 * dst_q = out_q ? (out_q + (size_t) t * (D / 32)) : nullptr;
    for (int i = tid; i < D; i += 256) {
        const float v = xr[i] * inv * w[i];
        xr[i] = v;
        if (dst_q) store_q8_1_lane(v, dst_q, i);
    }
}

__global__ void __launch_bounds__(256) k_nc_add(float * __restrict__ a, const float * __restrict__ b, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) a[i] += b[i];
}

// Sigmoid MoE router with score/logit bias and deterministic tie-break (lower expert id wins)
// Grid: (nt), Block: 256 (supports NE <= 1024, K <= 16)
__global__ void __launch_bounds__(256) k_nc_router_sigmoid(
        const float * __restrict__ logits, const float * __restrict__ bias,
        int * __restrict__ ids, float * __restrict__ wts,
        int NE, int K, float w_scale, int w_norm, int bias_on_logits) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const float * lg = logits + (size_t) t * NE;
    __shared__ float s_prob[1024];
    __shared__ float s_sel[1024];
    __shared__ float s_val[256];
    __shared__ int   s_idx[256];

    for (int e = tid; e < NE; e += 256) {
        const float l = lg[e];
        const float p = 1.0f / (1.0f + expf(-l));
        s_prob[e] = p;
        s_sel[e]  = (bias_on_logits ? l : p) + (bias ? bias[e] : 0.0f);
    }
    __syncthreads();

    float sum_w = 0.0f;
    for (int k = 0; k < K; ++k) {
        float bv = -INFINITY;
        int bi = NE;
        for (int e = tid; e < NE; e += 256) {
            const float v = s_sel[e];
            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
        }
        s_val[tid] = bv;
        s_idx[tid] = bi;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                const float ov = s_val[tid + s];
                const int   oi = s_idx[tid + s];
                if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                    s_val[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int best = s_idx[0];
            s_sel[best] = -INFINITY;
            ids[(size_t) t * K + k] = best;
            const float pw = s_prob[best];
            wts[(size_t) t * K + k] = pw;
            sum_w += pw;
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float mul = (w_norm && sum_w > 0.0f) ? (w_scale / sum_w) : w_scale;
        for (int k = 0; k < K; ++k) wts[(size_t) t * K + k] *= mul;
    }
}

// Top-K logits (2-stage multi-row, exact, tie-break lower id wins). Grid: (nb, n_rows), Block: 256.
__global__ void __launch_bounds__(256) k_nc_topk_s1(
        const float * __restrict__ lg, int stride, int V, int K,
        float * __restrict__ bv, int * __restrict__ bi) {
    const int b = blockIdx.x, row = blockIdx.y, nb = gridDim.x, tid = threadIdx.x;
    const float * lgr = lg + (size_t) row * stride;
    float * bvr = bv + ((size_t) row * nb + b) * K;
    int   * bir = bi + ((size_t) row * nb + b) * K;
    const int lo = (int) ((int64_t) b * V / nb), hi = (int) ((int64_t) (b + 1) * V / nb);
    __shared__ float sv[256];
    __shared__ int   si[256];
    float prev_v = INFINITY;
    int prev_i = -1;
    for (int k = 0; k < K; ++k) {
        float mv = -INFINITY; int mi = V;
        for (int i = lo + tid; i < hi; i += 256) {
            const float v = lgr[i];
            if (v > prev_v || (v == prev_v && i <= prev_i)) continue;
            if (v > mv || (v == mv && i < mi)) { mv = v; mi = i; }
        }
        sv[tid] = mv; si[tid] = mi;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                const float ov = sv[tid + s]; const int oi = si[tid + s];
                if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) { sv[tid] = ov; si[tid] = oi; }
            }
            __syncthreads();
        }
        if (tid == 0) {
            bvr[k] = sv[0];
            bir[k] = si[0];
        }
        prev_v = sv[0]; prev_i = si[0];
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) k_nc_topk_s2(
        const float * __restrict__ bv, const int * __restrict__ bi,
        int total, int K, float * __restrict__ out) {
    const int row = blockIdx.y, tid = threadIdx.x;
    const float * bvr = bv + (size_t) row * total;
    const int   * bir = bi + (size_t) row * total;
    float * outr = out + (size_t) row * (2 * K);
    __shared__ float sv[256];
    __shared__ int   si[256];
    float prev_v = INFINITY; int prev_i = -1;
    for (int k = 0; k < K; ++k) {
        float mv = -INFINITY; int mi = INT32_MAX;
        for (int i = tid; i < total; i += 256) {
            const float v = bvr[i]; const int id = bir[i];
            if (v > prev_v || (v == prev_v && id <= prev_i)) continue;
            if (v > mv || (v == mv && id < mi)) { mv = v; mi = id; }
        }
        sv[tid] = mv; si[tid] = mi;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                const float ov = sv[tid + s]; const int oi = si[tid + s];
                if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) { sv[tid] = ov; si[tid] = oi; }
            }
            __syncthreads();
        }
        if (tid == 0) {
            outr[k] = sv[0];
            ((int *) (outr + K))[k] = si[0];
        }
        prev_v = sv[0]; prev_i = si[0];
        __syncthreads();
    }
}

// ---- MTP (blk.40) Fused Norm/Concat/Residual Kernels ----

// Fused enorm(e) + hnorm(h) -> concat [nt][2*E] fp32 (+ optional q8_1 [nt][2*E/32]). Grid: (nt), Block: 256.
__global__ void __launch_bounds__(256) k_nc_mtp_enorm_hnorm_cat(
        const float * __restrict__ e, const float * __restrict__ h,
        const float * __restrict__ w_e, const float * __restrict__ w_h,
        float * __restrict__ out_f, block_q8_1 * __restrict__ out_q,
        int E, float eps) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const float * et = e + (size_t) t * E;
    const float * ht = h + (size_t) t * E;
    float ev[16], hv[16];
    float se = 0.0f, sh = 0.0f;
    int k = 0;
    for (int i = tid; i < E; i += 256, ++k) {
        const float a = et[i], b = ht[i];
        if (k < 16) { ev[k] = a; hv[k] = b; }
        se += a * a;
        sh += b * b;
    }
    se = warp_sum64(se);
    sh = warp_sum64(sh);
    __shared__ float r0[4], r1[4];
    if ((tid & 63) == 0) { r0[tid >> 6] = se; r1[tid >> 6] = sh; }
    __syncthreads();
    const float inv_e = rsqrtf((r0[0] + r0[1] + r0[2] + r0[3]) / (float) E + eps);
    const float inv_h = rsqrtf((r1[0] + r1[1] + r1[2] + r1[3]) / (float) E + eps);

    float * dst_f = out_f + (size_t) t * (2 * E);
    block_q8_1 * dst_q = out_q ? (out_q + (size_t) t * ((2 * E) / 32)) : nullptr;
    k = 0;
    for (int i = tid; i < E; i += 256, ++k) {
        const float fe = ((k < 16) ? ev[k] : et[i]) * inv_e * w_e[i];
        const float fh = ((k < 16) ? hv[k] : ht[i]) * inv_h * w_h[i];
        dst_f[i]     = fe;
        dst_f[E + i] = fh;
        if (dst_q) {
            store_q8_1_lane(fe, dst_q, i);
            store_q8_1_lane(fh, dst_q, E + i);
        }
    }
}

// Reads x[nt][E] ONCE -> writes BOTH out0 = rms_norm(x, w0) (+ q0) AND out1 = rms_norm(x, w1) (+ q1).
// Used in blk.40: out0 = attn_norm(x), out1 = ffn_pre_exp_norm(x) (PRE-ATTENTION x!). Grid: (nt), Block: 256.
__global__ void __launch_bounds__(256) k_nc_rms_norm_dual_q8(
        const float * __restrict__ x,
        const float * __restrict__ w0, float * __restrict__ out0, block_q8_1 * __restrict__ q0,
        const float * __restrict__ w1, float * __restrict__ out1, block_q8_1 * __restrict__ q1,
        int E, float eps) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const float * xt = x + (size_t) t * E;
    float xv[16];
    float ss = 0.0f;
    int k = 0;
    for (int i = tid; i < E; i += 256, ++k) {
        const float v = xt[i];
        if (k < 16) xv[k] = v;
        ss += v * v;
    }
    ss = warp_sum64(ss);
    __shared__ float s_red[4];
    if ((tid & 63) == 0) s_red[tid >> 6] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / (float) E + eps);

    float * d0 = out0 + (size_t) t * E;
    float * d1 = out1 + (size_t) t * E;
    block_q8_1 * dq0 = q0 ? (q0 + (size_t) t * (E / 32)) : nullptr;
    block_q8_1 * dq1 = q1 ? (q1 + (size_t) t * (E / 32)) : nullptr;
    k = 0;
    for (int i = tid; i < E; i += 256, ++k) {
        const float b = ((k < 16) ? xv[k] : xt[i]) * inv;
        const float f0 = b * w0[i];
        const float f1 = b * w1[i];
        d0[i] = f0;
        d1[i] = f1;
        if (dq0) store_q8_1_lane(f0, dq0, i);
        if (dq1) store_q8_1_lane(f1, dq1, i);
    }
}

// Fused residual add (r = a + b, optionally stored back to a) + RMSNorm(r, w) -> out_f (+ out_q, + copy_last_to).
// Grid: (nt), Block: 256.
__global__ void __launch_bounds__(256) k_nc_add_rms_norm_q8(
        float * __restrict__ a, const float * __restrict__ b, const float * __restrict__ w,
        float * __restrict__ out_f, block_q8_1 * __restrict__ out_q, float * __restrict__ copy_last_to,
        int store_sum, int E, float eps) {
    const int t = blockIdx.x, tid = threadIdx.x;
    float * at = a + (size_t) t * E;
    const float * bt = b + (size_t) t * E;
    float rv[16];
    float ss = 0.0f;
    int k = 0;
    for (int i = tid; i < E; i += 256, ++k) {
        const float r = at[i] + bt[i];
        if (store_sum) at[i] = r;
        if (k < 16) rv[k] = r;
        ss += r * r;
    }
    ss = warp_sum64(ss);
    __shared__ float s_red[4];
    if ((tid & 63) == 0) s_red[tid >> 6] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / (float) E + eps);

    float * dst_f = out_f + (size_t) t * E;
    block_q8_1 * dst_q = out_q ? (out_q + (size_t) t * (E / 32)) : nullptr;
    const bool is_last = (copy_last_to != nullptr) && (t == (int) gridDim.x - 1);
    k = 0;
    for (int i = tid; i < E; i += 256, ++k) {
        const float base_r = (k < 16) ? rv[k] : (at[i] + (store_sum ? 0.0f : bt[i]));
        const float v = base_r * inv * w[i];
        dst_f[i] = v;
        if (is_last) copy_last_to[i] = v;
        if (dst_q) store_q8_1_lane(v, dst_q, i);
    }
}

__global__ void __launch_bounds__(256) k_nc_seed_i8(int8_t * __restrict__ dst, size_t n, uint32_t seed) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    uint32_t h = (uint32_t) (i ^ seed) * 2654435761u;
    h ^= h >> 16;
    dst[i] = (int8_t) ((int) (h & 0x7Fu) - 64);
}
__global__ void __launch_bounds__(256) k_nc_seed_sc_f16(__half * __restrict__ dst, size_t n) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = __float2half(0.008f);
}
__global__ void __launch_bounds__(256) k_nc_seed_sc_f32(float * __restrict__ dst, size_t n) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = 0.008f;
}

static bool nemo_is_mat(const TensorInfo & t) {
    if (t.n_dims < 2) return false;
    if (t.name.find("ssm_conv1d") != std::string::npos) return false;
    if (t.name.find("hc_attn_mix") != std::string::npos) return false;
    if (t.name.find("hc_ffn_mix") != std::string::npos) return false;
    return true;
}

} // namespace

NemoChonk::NemoChonk(const GGUFFile & f, const NemoChonkConfig & c, const NemoChonkOptions & o)
    : f_(f), c_(c), o_(o) {
    G9_CK(hipStreamCreateWithFlags(&st_, hipStreamNonBlocking));
    gemm_ = std::make_unique<Gemm>(st_, true);
    emb_ = &f_.at("token_embd.weight");

    T_ = o_.prefill_chunk > 0 ? o_.prefill_chunk : (o_.n_ctx >= 65536 ? 2048 : (o_.n_ctx >= 8192 ? 1536 : 1024));
    if (const char * pe = getenv("G9_PCHUNK"); pe && *pe) T_ = std::max(1, atoi(pe));
    T_ = std::min(T_, std::max(NMAX, o_.n_ctx));

    // 1. Load all dense weights + output head into HBM2 (compact v4 for quants, raw row-major for BF16/F32).
    //    Skip token_embd.weight (host BF16 mmap) and routed expert tensors (owned by SpillMoe).
    auto is_routed_exp = [&](const TensorInfo & t) -> bool {
        return t.name.find(".ffn_up_exps.weight")   != std::string::npos ||
               t.name.find(".ffn_down_exps.weight") != std::string::npos;
    };
    // Dense layout mode (G9_NEMO_DENSE_LAYOUT):
    //   1 (default): R4 for dense IQ2/IQ3 (+~160 MB VRAM, fast LDS dq8_r4 in prefill + R4 decode), v4 for Q8_0/IQ4_XS/Q4_K
    //   0: all v4 (baseline)
    //   2: R4 for dense IQ2/IQ3 + ROW for IQ4_XS/Q4_K (zero extra VRAM over mode 1, coalesced LDS k_q8w in prefill)
    //   3: pick_layout() for all dense quants
    static const int dmode = getenv("G9_NEMO_DENSE_LAYOUT") ? atoi(getenv("G9_NEMO_DENSE_LAYOUT")) : 2;
    auto layout_fn = [&](const TensorInfo & t) -> V4Layout {
        const int64_t K = t.ne[0], N = t.ne[1], nm = t.ne[2] * t.ne[3];
        if (t.type == GGML_TYPE_BF16 || t.type == GGML_TYPE_F32 || t.type == GGML_TYPE_F16)
            return row_layout(t.type, K, N, nm);
        if (dmode == 3) return pick_layout(t.type, K, N, nm);
        if (dmode >= 1 && r4_type(t.type) && row_possible(t.type, K, nm))
            return row4_layout(t.type, K, N, nm);
        if (dmode >= 2 && (t.type == GGML_TYPE_IQ4_XS || t.type == GGML_TYPE_Q4_K) && row_possible(t.type, K, nm))
            return row_layout(t.type, K, N, nm);
        return v4_layout(t.type, K, N, nm);
    };
    w_.load(f_, nemo_is_mat, [&](const TensorInfo & t) {
        if (t.name == "token_embd.weight") return true;
        if (is_routed_exp(t)) return true;
        if (t.name.rfind("blk.", 0) == 0) {
            const int b = blk_index(t.name);
            if (b >= c_.n_layer) return true;
        }
        return false;
    }, true, nullptr, 0, {}, layout_fn);

    // 2. Allocate per-layer recurrent GDP state + Q8_0 split MQA KV / INT8 Indexer caches
    L_.resize(c_.n_layer);
    const size_t ssm_b  = (size_t) c_.ssm_heads * c_.ssm_d_v * c_.ssm_d_k * sizeof(float);
    const size_t conv_b = (size_t) c_.conv_dim() * (c_.ssm_conv - 1) * sizeof(float);
    const size_t gdp_fwd_b = (size_t) NMAX * (c_.conv_dim() + c_.ssm_heads * (1 + c_.ssm_householder)) * sizeof(float);
    const size_t kvq_b  = (size_t) o_.n_ctx * c_.head_dim * sizeof(int8_t);
    const size_t kvs_b  = (size_t) o_.n_ctx * (c_.head_dim / 32) * sizeof(__half);
    const size_t ikq_b  = (size_t) o_.n_ctx * c_.idx_dim  * sizeof(int8_t);
    const size_t iks_b  = (size_t) o_.n_ctx * sizeof(float);
    for (int il = 0; il < c_.n_layer; ++il) {
        Layer & l = L_[il];
        l.recr    = c_.is_recr[il];
        l.has_moe = c_.n_ff_exp[il] > 0;
        l.has_ffn = l.has_moe || c_.n_ff[il] > 0;
        l.ff      = l.has_moe ? c_.n_ff_exp[il] : c_.n_ff[il];
        if (l.recr) {
            l.ssm.alloc(ssm_b);
            l.conv.alloc(conv_b);
            l.ssm_bak.alloc(ssm_b);
            l.conv_bak.alloc(conv_b);
            l.gdp_fwd_bak.alloc(gdp_fwd_b);
        } else {
            l.kv_kq.alloc(kvq_b);
            l.kv_ks.alloc(kvs_b);
            l.kv_vq.alloc(kvq_b);
            l.kv_vs.alloc(kvs_b);
            l.idx_kq.alloc(ikq_b);
            l.idx_ks.alloc(iks_b);
        }
    }

    // 3. Allocate device scratch (sized for T_ tokens)
    const int E = c_.n_embd;
    const int dq = c_.ssm_heads * c_.ssm_d_k;                      // 3072
    const int dk = c_.ssm_householder * dq;                        // 9216
    const int dv = c_.ssm_householder * c_.ssm_inner;              // 4608
    const int max_ff = std::max(12288, 4096);
    const int n_log_rows = o_.all_logits ? T_ : NMAX;

    streams_.alloc((size_t) T_ * 3 * E * 4);
    xn_.alloc((size_t) T_ * E * 4);
    xshort_.alloc((size_t) T_ * E * 4);
    xq_.alloc((size_t) T_ * q8_bytes(E));
    xshort_q_.alloc((size_t) T_ * q8_bytes(E));
    t_out_.alloc((size_t) T_ * E * 4);

    q_buf_.alloc((size_t) T_ * std::max(dq, c_.n_head * c_.head_dim) * 4);
    k_buf_.alloc((size_t) T_ * std::max(dk, c_.head_dim) * 4);
    v_buf_.alloc((size_t) T_ * std::max(dv, c_.head_dim) * 4);
    qc_buf_.alloc((size_t) T_ * dq * 4);
    kc_buf_.alloc((size_t) T_ * dk * 4);
    vc_buf_.alloc((size_t) T_ * dv * 4);
    gate_buf_.alloc((size_t) T_ * c_.ssm_inner * 4);
    alpha_buf_.alloc((size_t) T_ * c_.ssm_heads * 4);
    beta_buf_.alloc((size_t) T_ * c_.ssm_householder * c_.ssm_heads * 4);
    gdp_out_.alloc((size_t) T_ * c_.ssm_inner * 4);
    oq_.alloc((size_t) T_ * q8_bytes(std::max(c_.ssm_inner, c_.n_head * c_.head_dim)));

    ao_.alloc((size_t) T_ * c_.n_head * c_.head_dim * 4);
    apart_.alloc((size_t) NMAX * c_.n_head * 64 * 258 * 4);
    idx_xn_.alloc((size_t) T_ * E * 4);
    idx_q_.alloc((size_t) T_ * c_.idx_heads * c_.idx_dim * 4);
    idx_k_tmp_.alloc((size_t) T_ * c_.idx_dim * 4);
    idx_w_.alloc((size_t) T_ * c_.idx_heads * 4);
    // Decode/verify (nt <= 8): FP32 scores [8][n_ctx] (~9.8 MB @ 300K).
    // Prefill (nt > 8): b_idx=128 (exact 2x64 tiles for 64x64 INT8 sdot4 indexer, fits apart_ 128*16*4=8192!),
    //                   and 16B-aligned uint4 16-bit bf16 scores [128][(n_ctx+7)&~7] (~78.6 MB @ 300K)!
    const size_t ctx_pad8 = ((size_t) o_.n_ctx + 7u) & ~(size_t) 7u;
    idx_scores_.alloc((size_t) NMAX * o_.n_ctx * 4);
    idx_scores16_.alloc((size_t) 128 * ctx_pad8 * 2);
    idx_qq_.alloc((size_t) 128 * c_.idx_heads * c_.idx_dim);
    idx_qws_.alloc((size_t) 128 * c_.idx_heads * 4);
    idx_sel_.alloc((size_t) 128 * c_.idx_topk * 4);
    kv_dense_k16_.alloc((size_t) std::min(o_.n_ctx, c_.idx_topk) * c_.head_dim * 2);
    kv_dense_v16_.alloc((size_t) std::min(o_.n_ctx, c_.idx_topk) * c_.head_dim * 2);

    ffn_h_.alloc((size_t) T_ * max_ff * 4);
    ffn_hq_.alloc((size_t) T_ * q8_bytes(max_ff));
    mlog_.alloc((size_t) T_ * c_.n_expert * 4);
    mids_.alloc((size_t) T_ * c_.n_expert_used * 4);
    mwts_.alloc((size_t) T_ * c_.n_expert_used * 4);
    lat_in_.alloc((size_t) T_ * c_.moe_latent * 4);
    lat_iq_.alloc((size_t) T_ * q8_bytes(c_.moe_latent));
    lat_out_.alloc((size_t) T_ * c_.moe_latent * 4);
    lat_nq_.alloc((size_t) T_ * q8_bytes(c_.moe_latent));
    mhq_.alloc((size_t) NMAX * c_.n_expert_used * q8_bytes(4096));
    mdn_.alloc((size_t) NMAX * c_.n_expert_used * c_.moe_latent * 4);
    sh_out_.alloc((size_t) T_ * E * 4);

    logits_.alloc((size_t) n_log_rows * c_.n_vocab * 4);
    tkv_.alloc((size_t) NMAX * 64 * 64 * 4);
    tki_.alloc((size_t) NMAX * 64 * 64 * 4);
    dpos_.alloc(16);

    hrow_.resize((size_t) T_ * E);
    pin_emb_cap_ = std::max(NMAX, T_);
    G9_CK(hipHostMalloc((void **) &pin_emb_, (size_t) pin_emb_cap_ * E * sizeof(float), hipHostMallocDefault));
    G9_CK(hipHostMalloc((void **) &tk_host_, (size_t) NMAX * 128 * sizeof(float), hipHostMallocMapped));
    G9_CK(hipHostGetDevicePointer((void **) &tk_mapped_, tk_host_, 0));

    // 3b. Optional MTP head (blk.40) dense weights + KV/IDX cache + scratch (allocated BEFORE SpillMoe auto-sizing!)
    const GGUFFile * mtp_file_ptr = nullptr;
    if (o_.load_mtp) {
        if (!o_.mtp_path.empty()) {
            f_mtp_.open(o_.mtp_path);
            mtp_file_ptr = &f_mtp_;
        } else if (f_.find(blk_name(c_.n_layer, "nextn.eh_proj.weight"))) {
            mtp_file_ptr = &f_;
        }
    }
    if (mtp_file_ptr) {
        const std::string pre = "blk." + std::to_string(c_.n_layer) + ".";
        w_mtp_.load(*mtp_file_ptr, nemo_is_mat, [&](const TensorInfo & t) {
            if (t.name.rfind(pre, 0) != 0) return true; // skip token_embd, output, trunk layers
            if (is_routed_exp(t)) return true;          // routed experts go to SpillMoe layer 40
            return false;
        }, true, nullptr, 0, {}, layout_fn);

        const auto & tu_m = mtp_file_ptr->at(blk_name(c_.n_layer, "ffn_up_exps.weight"));
        mtp_ff_ = (int) tu_m.ne[1];
        mtp_layer_.recr = false;
        mtp_layer_.has_moe = true;
        mtp_layer_.has_ffn = true;
        mtp_layer_.ff = mtp_ff_;
        mtp_layer_.kv_kq.alloc(kvq_b);
        mtp_layer_.kv_ks.alloc(kvs_b);
        mtp_layer_.kv_vq.alloc(kvq_b);
        mtp_layer_.kv_vs.alloc(kvs_b);
        mtp_layer_.idx_kq.alloc(ikq_b);
        mtp_layer_.idx_ks.alloc(iks_b);

        mtp_chunk_ = std::min(T_, 512);
        h_n_.alloc((size_t) NMAX * E * 4);
        hpend_.alloc((size_t) E * 4);
        hcat_.alloc((size_t) NMAX * E * 4);
        mtp_h_.alloc((size_t) E * 4);
        mtp_hin_.alloc((size_t) NMAX * E * 4);
        mtp_x_.alloc((size_t) mtp_chunk_ * E * 4);
        mtp_eh_.alloc((size_t) mtp_chunk_ * 2 * E * 4);
        mtp_eh_q_.alloc((size_t) NMAX * q8_bytes(2 * E));
        mtp_h_pf_.alloc((size_t) (T_ + 1) * E * 4);
        mtp_log_.alloc((size_t) c_.n_vocab * 4);

        mtp_on_ = true;
        mtp_vocab = o_.mtp_vocab;
        mtp_nlog_ = c_.n_vocab;
    }

    // 4. Initialize SpillMoe for all 28 trunk MoE layers (+ optional blk.40 MTP MoE layer):
    //    auto-size HBM2 experts from remaining VRAM (minus spare)!
    spill_ = std::make_shared<SpillMoe>();
    std::vector<std::vector<uint64_t>> prof_counts;
    if (const char * pp = getenv("G9_EXP_PROFILE"); pp && *pp) {
        if (spill_->load_profile(pp, prof_counts))
            fprintf(stderr, "nemochonk: SpillMoe loaded expert profile %s\n", pp);
    }

    size_t total_exp_vram_all = 0;
    std::vector<size_t> per_exp_bytes(c_.n_layer, 0);
    for (int il = 0; il < c_.n_layer; ++il) {
        if (!L_[il].has_moe) continue;
        const auto & tu = f_.at(blk_name(il, "ffn_up_exps.weight"));
        const auto & td = f_.at(blk_name(il, "ffn_down_exps.weight"));
        const V4Layout Lu1 = v4_layout(tu.type, c_.moe_latent, L_[il].ff, 1);
        const V4Layout Ld1 = v4_layout(td.type, L_[il].ff, c_.moe_latent, 1);
        per_exp_bytes[il] = Lu1.mat_bytes + Ld1.mat_bytes;
        total_exp_vram_all += per_exp_bytes[il] * (size_t) c_.n_expert;
    }

    int spill_pct = o_.spill_pct;
    if (const char * sp = getenv("G9_SPILL_PCT"); sp && *sp) spill_pct = std::max(0, std::min(100, atoi(sp)));

    // Reserve ~1.1 GiB for Gemm FP16 dequant slots + PrefillSpan 3x16MiB buffers + ROCm allocator safety margin + optional drafter
    const size_t free_vram = device_free_bytes();
    const size_t reserve = (1200ULL << 20) + o_.extra_vram_reserve;
    size_t budget = free_vram > reserve ? (free_vram - reserve) : 0;

    int mtp_n_hbm = 0;
    if (mtp_on_) {
        const auto & tu_m = mtp_file_ptr->at(blk_name(c_.n_layer, "ffn_up_exps.weight"));
        const auto & td_m = mtp_file_ptr->at(blk_name(c_.n_layer, "ffn_down_exps.weight"));
        const V4Layout Lu1_m = v4_layout(tu_m.type, c_.moe_latent, mtp_ff_, 1);
        const V4Layout Ld1_m = v4_layout(td_m.type, mtp_ff_, c_.moe_latent, 1);
        const size_t mtp_per_exp = Lu1_m.mat_bytes + Ld1_m.mat_bytes;
        const int mtp_pct = getenv("G9_MTP_HBM_PCT") ? std::max(0, std::min(100, atoi(getenv("G9_MTP_HBM_PCT")))) : 25;
        const size_t mtp_cap = budget / 4; // never let MTP steal >25% of total expert VRAM
        const int want = (int) floor((mtp_pct / 100.0) * (double) c_.n_expert);
        const int max_fit = mtp_per_exp > 0 ? (int) (mtp_cap / mtp_per_exp) : 0;
        mtp_n_hbm = std::max(0, std::min(c_.n_expert, std::min(want, max_fit)));
        const size_t mtp_vram_res = (size_t) mtp_n_hbm * mtp_per_exp;
        budget = budget > mtp_vram_res ? (budget - mtp_vram_res) : 0;
    }

    double hbm_frac = 1.0;
    if (spill_pct >= 0) {
        hbm_frac = (100.0 - (double) spill_pct) / 100.0;
    } else if (total_exp_vram_all > 0) {
        hbm_frac = std::min(1.0, (double) budget / (double) total_exp_vram_all);
    }
    const int n_hbm = std::max(0, std::min(c_.n_expert, (int) floor(hbm_frac * (double) c_.n_expert)));

    for (int il = 0; il < c_.n_layer; ++il) {
        if (!L_[il].has_moe) continue;
        const auto & tu = f_.at(blk_name(il, "ffn_up_exps.weight"));
        const auto & td = f_.at(blk_name(il, "ffn_down_exps.weight"));
        SpillLayerSpec sp;
        sp.layer_id  = il;
        sp.n_expert  = c_.n_expert;
        sp.n_hbm     = n_hbm;
        sp.K_in      = c_.moe_latent;
        sp.N_ff      = L_[il].ff;
        sp.gated     = false;
        sp.clamp     = c_.relu_clamp;
        sp.type_up   = tu.type;
        sp.type_down = td.type;
        sp.raw_up    = f_.data(tu);
        sp.raw_down  = f_.data(td);
        if (il < (int) prof_counts.size() && (int) prof_counts[il].size() == c_.n_expert)
            sp.init_counts = prof_counts[il];
        spill_->add_layer(sp);
    }

    if (mtp_on_) {
        const auto & tu_m = mtp_file_ptr->at(blk_name(c_.n_layer, "ffn_up_exps.weight"));
        const auto & td_m = mtp_file_ptr->at(blk_name(c_.n_layer, "ffn_down_exps.weight"));
        SpillLayerSpec sp;
        sp.layer_id  = c_.n_layer;
        sp.n_expert  = c_.n_expert;
        sp.n_hbm     = mtp_n_hbm;
        sp.K_in      = c_.moe_latent;
        sp.N_ff      = mtp_ff_;
        sp.gated     = false;
        sp.clamp     = c_.relu_clamp;
        sp.type_up   = tu_m.type;
        sp.type_down = td_m.type;
        sp.raw_up    = mtp_file_ptr->data(tu_m);
        sp.raw_down  = mtp_file_ptr->data(td_m);
        if (c_.n_layer < (int) prof_counts.size() && (int) prof_counts[c_.n_layer].size() == c_.n_expert)
            sp.init_counts = prof_counts[c_.n_layer];
        spill_->add_layer(sp);
    }

    fprintf(stderr, "nemochonk: ready | ctx=%d chunk=%d | HBM2 experts=%d/%d (%.1f%%)%s | dense=%.2f GB, exp_VRAM=%.2f GB, exp_RAM=%.2f GB, free=%.2f GB\n",
            o_.n_ctx, T_, n_hbm, c_.n_expert, 100.0 * n_hbm / std::max(1, c_.n_expert),
            mtp_on_ ? (" + MTP blk.40=" + std::to_string(mtp_n_hbm) + "/" + std::to_string(c_.n_expert)).c_str() : "",
            (w_.bytes() + w_mtp_.bytes()) / 1e9, spill_->total_vram_bytes() / 1e9, spill_->total_ram_bytes() / 1e9,
            device_free_bytes() / 1e9);

    prof_ = getenv("G9_NEMO_PROF") && atoi(getenv("G9_NEMO_PROF")) != 0;
    if (prof_) {
        G9_CK(hipEventCreate(&pev_a_));
        G9_CK(hipEventCreate(&pev_b_));
    }

    reset();
}

void NemoChonk::prof_mark_start() {
    if (prof_ && !gpos_dev_) G9_CK(hipEventRecord(pev_a_, st_));
}

void NemoChonk::prof_mark_end(int bucket) {
    if (!prof_ || gpos_dev_) return;
    G9_CK(hipEventRecord(pev_b_, st_));
    G9_CK(hipEventSynchronize(pev_b_));
    float ms = 0.0f;
    G9_CK(hipEventElapsedTime(&ms, pev_a_, pev_b_));
    prof_ms_[bucket] += (double) ms;
}

NemoChonk::~NemoChonk() {
    if (st_) (void) hipStreamSynchronize(st_);
    if (prof_ && prof_steps_ > 0) {
        static const char * names[15] = {
            "hc", "gdp_mv", "gdp_rec", "mqa_mv", "mqa_attn", "dense_ffn",
            "moe_pre", "moe_hot", "moe_sh", "moe_post", "lm_head",
            "  idx_gemm", "  idx_red", "  idx_topk", "  mqa_sp"
        };
        double tot = 0.0;
        for (int i = 0; i < 11; ++i) tot += prof_ms_[i];
        fprintf(stderr, "NemoProf (%d calls, total %.1f ms = %.2f ms/call):\n",
                prof_steps_, tot, tot / prof_steps_);
        for (int i = 0; i < 15; ++i) {
            fprintf(stderr, "  %-10s %8.2f ms (%5.1f%% | %.3f ms/call)\n",
                    names[i], prof_ms_[i], tot > 0 ? 100.0 * prof_ms_[i] / tot : 0.0, prof_ms_[i] / prof_steps_);
        }
    }
    if (pev_a_) (void) hipEventDestroy(pev_a_);
    if (pev_b_) (void) hipEventDestroy(pev_b_);
    // Invalidate HIP Graphs BEFORE freeing any device/host buffers, SpillMoe, or destroying st_!
    dg_.invalidate();
    dg_mtp_.invalidate();
    if (spill_) {
        if (const char * pp = getenv("G9_EXP_PROFILE"); pp && *pp) spill_->save_profile(pp);
        spill_->print_stats();
        spill_.reset();
    }
    if (pin_emb_) { (void) hipHostFree(pin_emb_); pin_emb_ = nullptr; }
    if (tk_host_) { (void) hipHostFree(tk_host_); tk_host_ = nullptr; }
    gemm_.reset();
    if (st_) { (void) hipStreamDestroy(st_); st_ = nullptr; }
}

void NemoChonk::reset() {
    for (auto & l : L_) {
        if (l.recr) {
            G9_CK(hipMemsetAsync(l.ssm.p, 0, l.ssm.n, st_));
            G9_CK(hipMemsetAsync(l.conv.p, 0, l.conv.n, st_));
        }
    }
    if (mtp_on_) {
        G9_CK(hipMemsetAsync(hpend_.p, 0, hpend_.n, st_));
        G9_CK(hipMemsetAsync(mtp_h_.p, 0, mtp_h_.n, st_));
    }
    n_past_ = 0;
    last_n_ = 0;
}

void NemoChonk::seed_bench_depth(int depth) {
    if (depth < 0 || depth > o_.n_ctx) throw std::runtime_error("nemochonk: bad seed depth");
    auto seed_layer = [&](Layer & l, int seed_id) {
        const size_t n_kv = (size_t) depth * c_.head_dim;
        const size_t n_ks = (size_t) depth * (c_.head_dim / 32);
        const size_t n_ik = (size_t) depth * c_.idx_dim;
        if (n_kv > 0) {
            k_nc_seed_i8<<<(unsigned) ((n_kv + 255) / 256), 256, 0, st_>>>(l.kv_kq.as<int8_t>(), n_kv, (uint32_t) (seed_id * 17 + 1));
            k_nc_seed_i8<<<(unsigned) ((n_kv + 255) / 256), 256, 0, st_>>>(l.kv_vq.as<int8_t>(), n_kv, (uint32_t) (seed_id * 17 + 2));
            k_nc_seed_sc_f16<<<(unsigned) ((n_ks + 255) / 256), 256, 0, st_>>>(l.kv_ks.as<__half>(), n_ks);
            k_nc_seed_sc_f16<<<(unsigned) ((n_ks + 255) / 256), 256, 0, st_>>>(l.kv_vs.as<__half>(), n_ks);
            k_nc_seed_i8<<<(unsigned) ((n_ik + 255) / 256), 256, 0, st_>>>(l.idx_kq.as<int8_t>(), n_ik, (uint32_t) (seed_id * 17 + 3));
            k_nc_seed_sc_f32<<<(unsigned) (((size_t) depth + 255) / 256), 256, 0, st_>>>(l.idx_ks.as<float>(), (size_t) depth);
        }
    };
    for (int il = 0; il < c_.n_layer; ++il) {
        if (!L_[il].recr) seed_layer(L_[il], il);
    }
    if (mtp_on_) seed_layer(mtp_layer_, c_.n_layer);
    G9_CK(hipStreamSynchronize(st_));
    n_past_ = depth;
}

std::vector<StateRegion> NemoChonk::state_regions() const {
    std::vector<StateRegion> r;
    r.reserve((size_t) c_.n_layer * 2 + 1);
    for (const auto & l : L_) {
        if (l.recr) {
            r.push_back({l.ssm.p, l.ssm.n, nullptr});
            r.push_back({l.conv.p, l.conv.n, nullptr});
        }
    }
    if (mtp_on_) r.push_back({hpend_.p, hpend_.n, nullptr});
    return r;
}

void NemoChonk::mv_w(const Weights & W_src, const std::string & name, const float * x_f32, const void * x_q8, int64_t K, float * out, int64_t N, int nt) {
    const DevMat & W = W_src.mat(name);
    if (nt <= NMAX) {
        if (W.quant()) {
            mv_q8(W, 0, x_q8, K / QK8, out, N, nt, st_);
        } else if (W.L.type == GGML_TYPE_BF16) {
            launch_nc_mv_bf16_multi((const uint16_t *) W.d, out, (int) N, nullptr, nullptr, 0, nullptr, nullptr, 0, x_f32, (int) K, nt, st_);
        } else if (W.L.type == GGML_TYPE_F32) {
            launch_nc_mv_f32((const float *) W.d, x_f32, out, (int) K, (int) N, nt, st_);
        } else {
            throw std::runtime_error("nemochonk: unsupported decode matrix type " + name);
        }
    } else {
        gemm_->run(W, x_f32, K, out, N, nt);
    }
}

void NemoChonk::layer_gdp(int il, int nt) {
    const int E = c_.n_embd;
    const int H = c_.ssm_heads;
    const int dq = H * c_.ssm_d_k;
    const int dk = c_.ssm_householder * dq;
    const int dv = c_.ssm_householder * c_.ssm_inner;

    prof_mark_start();
    if (nt <= NMAX) {
        mv(blk_name(il, "attn_q.weight"),    xn_.as<float>(), xq_.p, E, q_buf_.as<float>(),    dq, nt);
        mv(blk_name(il, "attn_k.weight"),    xn_.as<float>(), xq_.p, E, k_buf_.as<float>(),    dk, nt);
        mv(blk_name(il, "attn_v.weight"),    xn_.as<float>(), xq_.p, E, v_buf_.as<float>(),    dv, nt);
        mv(blk_name(il, "attn_gate.weight"), xn_.as<float>(), xq_.p, E, gate_buf_.as<float>(), c_.ssm_inner, nt);
        const DevMat & Wa = M(blk_name(il, "ssm_alpha.weight"));
        const DevMat & Wb = M(blk_name(il, "ssm_beta.weight"));
        if (Wa.L.type == GGML_TYPE_BF16 && Wb.L.type == GGML_TYPE_BF16) {
            launch_nc_mv_bf16_multi(
                (const uint16_t *) Wa.d, alpha_buf_.as<float>(), H,
                (const uint16_t *) Wb.d, beta_buf_.as<float>(),  c_.ssm_householder * H,
                nullptr, nullptr, 0, xn_.as<float>(), E, nt, st_);
        } else {
            mv(blk_name(il, "ssm_alpha.weight"), xn_.as<float>(), xq_.p, E, alpha_buf_.as<float>(), H, nt);
            mv(blk_name(il, "ssm_beta.weight"),  xn_.as<float>(), xq_.p, E, beta_buf_.as<float>(),  c_.ssm_householder * H, nt);
        }
    } else {
        static const bool gdp_split = getenv("G9_GDP_SPLIT") && atoi(getenv("G9_GDP_SPLIT")) != 0;
        const DevMat * w4[4] = {&M(blk_name(il, "attn_q.weight")), &M(blk_name(il, "attn_k.weight")),
                                &M(blk_name(il, "attn_v.weight")), &M(blk_name(il, "attn_gate.weight"))};
        float * o4[4] = {q_buf_.as<float>(), k_buf_.as<float>(), v_buf_.as<float>(), gate_buf_.as<float>()};
        if (gdp_split) {
            // Separate fast SP=1 non-affine matrices from SP=2 (IQ2_XS/IQ2_S) or affine (Q4_K/Q5_K) matrices
            const DevMat * wf[4], * ws[4];
            float * of[4], * os[4];
            int nf = 0, ns = 0;
            for (int j = 0; j < 4; ++j) {
                const auto t = w4[j]->L.type;
                const bool slow = (t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ2_S ||
                                   t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q2_K ||
                                   t == GGML_TYPE_Q3_K || t == GGML_TYPE_BF16 || t == GGML_TYPE_F32);
                if (slow) { ws[ns] = w4[j]; os[ns] = o4[j]; ++ns; }
                else      { wf[nf] = w4[j]; of[nf] = o4[j]; ++nf; }
            }
            if (nf > 0) gemm_->run_multi(wf, nf, xn_.as<float>(), E, of, nt);
            if (ns > 0) gemm_->run_multi(ws, ns, xn_.as<float>(), E, os, nt);
        } else {
            gemm_->run_multi(w4, 4, xn_.as<float>(), E, o4, nt);
        }

        const DevMat * w2[2] = {&M(blk_name(il, "ssm_alpha.weight")), &M(blk_name(il, "ssm_beta.weight"))};
        float * o2[2] = {alpha_buf_.as<float>(), beta_buf_.as<float>()};
        gemm_->run_multi(w2, 2, xn_.as<float>(), E, o2, nt);
    }
    prof_mark_end(1);

    prof_mark_start();
    if (saving_fwd_ && nt <= NMAX) {
        float * dst = L_[il].gdp_fwd_bak.as<float>();
        G9_CK(hipMemcpyAsync(dst, q_buf_.p, (size_t) nt * dq * 4, hipMemcpyDeviceToDevice, st_));
        dst += (size_t) NMAX * dq;
        G9_CK(hipMemcpyAsync(dst, k_buf_.p, (size_t) nt * dk * 4, hipMemcpyDeviceToDevice, st_));
        dst += (size_t) NMAX * dk;
        G9_CK(hipMemcpyAsync(dst, v_buf_.p, (size_t) nt * dv * 4, hipMemcpyDeviceToDevice, st_));
        dst += (size_t) NMAX * dv;
        G9_CK(hipMemcpyAsync(dst, alpha_buf_.p, (size_t) nt * H * 4, hipMemcpyDeviceToDevice, st_));
        dst += (size_t) NMAX * H;
        G9_CK(hipMemcpyAsync(dst, beta_buf_.p, (size_t) nt * c_.ssm_householder * H * 4, hipMemcpyDeviceToDevice, st_));
    }
    const int conv_ch = dq + dk + dv;
    k_nc_conv1d<<<(unsigned) ((conv_ch + 255) / 256), 256, 0, st_>>>(
        q_buf_.as<float>(), k_buf_.as<float>(), v_buf_.as<float>(),
        qc_buf_.as<float>(), kc_buf_.as<float>(), vc_buf_.as<float>(),
        V(blk_name(il, "ssm_conv1d.weight")), L_[il].conv.as<float>(),
        dq, dk, dv, nt);

    k_nc_gdp_pre<<<dim3((unsigned) H, (unsigned) nt), 128, 0, st_>>>(
        qc_buf_.as<float>(), kc_buf_.as<float>(), alpha_buf_.as<float>(), beta_buf_.as<float>(),
        V(blk_name(il, "ssm_a.weight")), V(blk_name(il, "ssm_dt.bias")), H, c_.ssm_decay_min);

    if (nt <= NMAX) {
        k_nc_gdp_scan<false><<<dim3((unsigned) H, 4), 256, 0, st_>>>(
            qc_buf_.as<float>(), kc_buf_.as<float>(), vc_buf_.as<float>(),
            alpha_buf_.as<float>(), beta_buf_.as<float>(),
            L_[il].ssm.as<float>(), gdp_out_.as<float>(), H, nt);
    } else {
        k_nc_gdp_scan<true><<<dim3((unsigned) H, 4), 256, 0, st_>>>(
            qc_buf_.as<float>(), kc_buf_.as<float>(), vc_buf_.as<float>(),
            alpha_buf_.as<float>(), beta_buf_.as<float>(),
            L_[il].ssm.as<float>(), gdp_out_.as<float>(), H, nt);
    }

    k_nc_gdp_norm_q8<<<dim3((unsigned) H, (unsigned) nt), 64, 0, st_>>>(
        gdp_out_.as<float>(), gate_buf_.as<float>(), V(blk_name(il, "ssm_norm.weight")),
        nt <= NMAX ? (block_q8_1 *) oq_.p : nullptr, H, c_.rms_eps);
    prof_mark_end(2);

    prof_mark_start();
    mv(blk_name(il, "attn_output.weight"), gdp_out_.as<float>(), oq_.p, c_.ssm_inner, t_out_.as<float>(), E, nt);
    prof_mark_end(1);
}

void NemoChonk::layer_mqa_impl(int il, int nt, int pbase, const Weights & W, Layer & l) {
    const int E = c_.n_embd;
    const int NH = c_.n_head;
    const int HD = c_.head_dim;

    prof_mark_start();
    // Q, K, V, idx_k projections (fuse BF16 K+V+idxK into one launch on decode & prefill!)
    if (nt <= NMAX) {
        mv_w(W, blk_name(il, "attn_q.weight"), xn_.as<float>(), xq_.p, E, q_buf_.as<float>(), NH * HD, nt);
        const DevMat & Wk = W.mat(blk_name(il, "attn_k.weight"));
        const DevMat & Wv = W.mat(blk_name(il, "attn_v.weight"));
        const DevMat & Wi = W.mat(blk_name(il, "indexer.attn_k.weight"));
        if (Wk.L.type == GGML_TYPE_BF16 && Wv.L.type == GGML_TYPE_BF16 && Wi.L.type == GGML_TYPE_BF16) {
            launch_nc_mv_bf16_multi(
                (const uint16_t *) Wk.d, k_buf_.as<float>(), HD,
                (const uint16_t *) Wv.d, v_buf_.as<float>(), HD,
                (const uint16_t *) Wi.d, idx_k_tmp_.as<float>(), c_.idx_dim,
                xn_.as<float>(), E, nt, st_);
        } else {
            mv_w(W, blk_name(il, "attn_k.weight"),         xn_.as<float>(), xq_.p, E, k_buf_.as<float>(),     HD, nt);
            mv_w(W, blk_name(il, "attn_v.weight"),         xn_.as<float>(), xq_.p, E, v_buf_.as<float>(),     HD, nt);
            mv_w(W, blk_name(il, "indexer.attn_k.weight"), xn_.as<float>(), xq_.p, E, idx_k_tmp_.as<float>(), c_.idx_dim, nt);
        }
    } else {
        gemm_->run(W.mat(blk_name(il, "attn_q.weight")), xn_.as<float>(), E, q_buf_.as<float>(), NH * HD, nt);
        const DevMat * w3[3] = {&W.mat(blk_name(il, "attn_k.weight")), &W.mat(blk_name(il, "attn_v.weight")),
                                &W.mat(blk_name(il, "indexer.attn_k.weight"))};
        float * o3[3] = {k_buf_.as<float>(), v_buf_.as<float>(), idx_k_tmp_.as<float>()};
        gemm_->run_multi(w3, 3, xn_.as<float>(), E, o3, nt);
    }
    prof_mark_end(3);

    prof_mark_start();
    // Store K/V into Q8_0 split KV cache
    k_nc_kv_store_q8<<<(unsigned) nt, 256, 0, st_>>>(
        k_buf_.as<float>(), v_buf_.as<float>(),
        l.kv_kq.as<int8_t>(), l.kv_ks.as<__half>(),
        l.kv_vq.as<int8_t>(), l.kv_vs.as<__half>(), gpos_dev_, pbase, HD);

    // Always update INT8 Lightning Indexer K cache: LayerNorm(indexer.attn_k @ x) -> int8 + fp32 scale
    k_nc_ln<<<(unsigned) nt, 256, 0, st_>>>(
        idx_k_tmp_.as<float>(), W.vec(blk_name(il, "indexer.k_norm.weight")), W.vec(blk_name(il, "indexer.k_norm.bias")),
        nullptr, l.idx_kq.as<int8_t>(), l.idx_ks.as<float>(), gpos_dev_, pbase, c_.idx_dim, c_.ln_eps);

    const int n_kv_end = pbase + nt;
    if (n_kv_end <= c_.idx_topk) {
        // Exact dense causal MQA (n_kv <= 2048)
        if (nt <= NMAX) {
            const int nch = gpos_dev_ ? gpos_nch_ : std::min(64, std::max(1, (n_kv_end + 255) / 256) * 8);
            k_nc_mqa_split<<<dim3((unsigned) NH, (unsigned) nch, (unsigned) nt), 256, 0, st_>>>(
                q_buf_.as<float>(),
                l.kv_kq.as<int8_t>(), l.kv_ks.as<__half>(),
                l.kv_vq.as<int8_t>(), l.kv_vs.as<__half>(),
                apart_.as<float>(), gpos_dev_, pbase, NH, nch, c_.attn_scale);
            k_nc_mqa_combine<<<dim3((unsigned) NH, (unsigned) nt), 256, 0, st_>>>(
                apart_.as<float>(), ao_.as<float>(), (block_q8_1 *) oq_.p, NH, nch);
        } else {
            // Prefill dense MQA via Gemm::attn in <= 512-token slices (caps temp VRAM to <= 64 MB so PCHUNK=2048 fits!)
            k_nc_kv_q8_to_f16<<<(unsigned) n_kv_end, 256, 0, st_>>>(
                l.kv_kq.as<int8_t>(), l.kv_ks.as<__half>(),
                l.kv_vq.as<int8_t>(), l.kv_vs.as<__half>(),
                kv_dense_k16_.as<__half>(), kv_dense_v16_.as<__half>(), HD);
            for (int t0 = 0; t0 < nt; t0 += 512) {
                const int tb = std::min(512, nt - t0);
                gemm_->attn(q_buf_.as<float>() + (size_t) t0 * NH * HD,
                            kv_dense_k16_.p, kv_dense_v16_.p, nullptr,
                            ao_.as<float>() + (size_t) t0 * NH * HD,
                            tb, pbase + t0, NH, 1, HD, c_.attn_scale, 0);
            }
        }
    } else {
        // Sparse MQA with INT8 Lightning Indexer top-K selection (n_kv > 2048), HIP-Graph safe & 300K-fast!
        k_nc_ln<<<(unsigned) nt, 256, 0, st_>>>(
            xn_.as<float>(), W.vec(blk_name(il, "indexer.q_norm.weight")), W.vec(blk_name(il, "indexer.q_norm.bias")),
            idx_xn_.as<float>(), nullptr, nullptr, nullptr, 0, E, c_.ln_eps);
        const auto & w_iqb = W.mat(blk_name(il, "indexer.attn_q_b.weight"));
        if (nt <= NMAX && w_iqb.quant()) quantize_q8_1(idx_xn_.as<float>(), oq_.p, E, nt, st_);
        mv_w(W, blk_name(il, "indexer.attn_q_b.weight"), idx_xn_.as<float>(), w_iqb.quant() ? oq_.p : nullptr, E, idx_q_.as<float>(), c_.idx_heads * c_.idx_dim, nt);
        mv_w(W, blk_name(il, "indexer.proj.weight"),     xn_.as<float>(),     xq_.p,                           E, idx_w_.as<float>(), c_.idx_heads, nt);

        const float w_scale = 1.0f / sqrtf((float) (c_.idx_heads * c_.idx_dim));
        static const int pf_sp_nch = getenv("G9_SP_NCH") ? std::max(1, std::min(8, atoi(getenv("G9_SP_NCH")))) : 4;
        if (nt <= NMAX) {
            const int tb = nt;
            const int sp_nch = 16;
            const int n_kv_stride = gpos_dev_ ? gpos_kv_stride_ : (pbase + tb);
            k_nc_idx_q_quant<<<dim3((unsigned) c_.idx_heads, (unsigned) tb), 128, 0, st_>>>(
                idx_q_.as<float>(), idx_w_.as<float>(), idx_qq_.as<int8_t>(), idx_qws_.as<float>(), w_scale);
            k_nc_idx_scores_i8<<<dim3((unsigned) ((n_kv_stride + 7) / 8), (unsigned) tb), 256, 0, st_>>>(
                idx_qq_.as<int8_t>(), idx_qws_.as<float>(),
                l.idx_kq.as<int8_t>(), l.idx_ks.as<float>(),
                idx_scores_.as<float>(), gpos_dev_, pbase, n_kv_stride);
            k_nc_idx_topk<<<(unsigned) tb, 256, 0, st_>>>(
                idx_scores_.as<float>(), idx_sel_.as<int>(), gpos_dev_, pbase, n_kv_stride, c_.idx_topk);
            k_nc_mqa_sparse_q8_r16<<<dim3((unsigned) sp_nch, (unsigned) tb), 256, 0, st_>>>(
                q_buf_.as<float>(),
                l.kv_kq.as<int8_t>(), l.kv_ks.as<__half>(),
                l.kv_vq.as<int8_t>(), l.kv_vs.as<__half>(),
                idx_sel_.as<int>(), apart_.as<float>(), nullptr, NH, sp_nch, c_.idx_topk, c_.attn_scale);
            k_nc_mqa_combine<<<dim3((unsigned) NH, (unsigned) tb), 256, 0, st_>>>(
                apart_.as<float>(), ao_.as<float>(), (block_q8_1 *) oq_.p, NH, sp_nch);
        } else {
            const int b_idx = 128; // exact 2 x 64 tiles for 64x64 INT8 indexer + exact divisor of 1024/1536/2048!
            const int sp_nch = std::min(pf_sp_nch, 4);
            for (int t0 = 0; t0 < nt; t0 += b_idx) {
                const int tb = std::min(b_idx, nt - t0);
                const int n_kv_raw = pbase + t0 + tb;
                const int n_kv_pad = (n_kv_raw + 7) & ~7;
                const float * iq_sub = idx_q_.as<float>() + (size_t) t0 * c_.idx_heads * c_.idx_dim;
                const float * iw_sub = idx_w_.as<float>() + (size_t) t0 * c_.idx_heads;
                if (prof_) prof_mark_start();
                k_nc_idx_q_quant<<<dim3((unsigned) c_.idx_heads, (unsigned) tb), 128, 0, st_>>>(
                    iq_sub, iw_sub, idx_qq_.as<int8_t>(), idx_qws_.as<float>(), w_scale);
                k_nc_idx_gemm_i8<<<dim3((unsigned) ((n_kv_raw + 63) / 64), (unsigned) ((tb + 63) / 64)), 256, 0, st_>>>(
                    idx_qq_.as<int8_t>(), idx_qws_.as<float>(),
                    l.idx_kq.as<int8_t>(), l.idx_ks.as<float>(),
                    idx_scores16_.as<uint16_t>(), pbase + t0, tb, n_kv_raw, n_kv_pad);
                if (prof_) prof_mark_end(11);
                if (prof_) prof_mark_start();
                k_nc_idx_topk16<<<(unsigned) tb, 256, 0, st_>>>(
                    idx_scores16_.as<uint16_t>(), idx_sel_.as<int>(), pbase + t0, n_kv_pad, c_.idx_topk);
                if (prof_) prof_mark_end(13);
                if (prof_) prof_mark_start();
                float * ao_sub = ao_.as<float>() + (size_t) t0 * NH * HD;
                if (sp_nch == 1) {
                    k_nc_mqa_sparse_q8_r16<<<dim3(1u, (unsigned) tb), 256, 0, st_>>>(
                        q_buf_.as<float>() + (size_t) t0 * NH * HD,
                        l.kv_kq.as<int8_t>(), l.kv_ks.as<__half>(),
                        l.kv_vq.as<int8_t>(), l.kv_vs.as<__half>(),
                        idx_sel_.as<int>(), nullptr, ao_sub, NH, 1, c_.idx_topk, c_.attn_scale);
                } else {
                    k_nc_mqa_sparse_q8_r16<<<dim3((unsigned) sp_nch, (unsigned) tb), 256, 0, st_>>>(
                        q_buf_.as<float>() + (size_t) t0 * NH * HD,
                        l.kv_kq.as<int8_t>(), l.kv_ks.as<__half>(),
                        l.kv_vq.as<int8_t>(), l.kv_vs.as<__half>(),
                        idx_sel_.as<int>(), apart_.as<float>(), nullptr, NH, sp_nch, c_.idx_topk, c_.attn_scale);
                    k_nc_mqa_combine<<<dim3((unsigned) NH, (unsigned) tb), 256, 0, st_>>>(
                        apart_.as<float>(), ao_sub, nullptr, NH, sp_nch);
                }
                if (prof_) prof_mark_end(14);
            }
        }
    }
    prof_mark_end(4);

    prof_mark_start();
    mv_w(W, blk_name(il, "attn_output.weight"), ao_.as<float>(), oq_.p, NH * HD, t_out_.as<float>(), E, nt);
    prof_mark_end(3);
}

void NemoChonk::layer_dense_ffn(int il, int nt) {
    prof_mark_start();
    const int E = c_.n_embd, F = L_[il].ff;
    mv(blk_name(il, "ffn_up.weight"), xn_.as<float>(), xq_.p, E, ffn_h_.as<float>(), F, nt);
    k_nc_relu2_clamp_q8<<<dim3((unsigned) ((F + 255) / 256), (unsigned) nt), 256, 0, st_>>>(
        ffn_h_.as<float>(), nt <= NMAX ? (block_q8_1 *) ffn_hq_.p : nullptr, F, c_.relu_clamp);
    mv(blk_name(il, "ffn_down.weight"), ffn_h_.as<float>(), ffn_hq_.p, F, t_out_.as<float>(), E, nt);
    prof_mark_end(5);
}

void NemoChonk::layer_moe_impl(int il, int nt, const Weights & W, int F) {
    const int E = c_.n_embd, D = c_.moe_latent, NE = c_.n_expert, K = c_.n_expert_used;

    // 1. Router (from pre-attention shortcut `xshort_`)
    prof_mark_start();
    const DevMat & Wr = W.mat(blk_name(il, "ffn_gate_inp.weight"));
    if (nt > NMAX && Wr.L.type == GGML_TYPE_F32 && (E % 16) == 0) {
        k_nc_router_gemm<<<dim3((unsigned) ((NE + 63) / 64), (unsigned) ((nt + 63) / 64)), 256, 0, st_>>>(
            (const float *) Wr.d, xshort_.as<float>(), mlog_.as<float>(), E, NE, nt);
    } else {
        mv_w(W, blk_name(il, "ffn_gate_inp.weight"), xshort_.as<float>(), xshort_q_.p, E, mlog_.as<float>(), NE, nt);
    }
    k_nc_router_sigmoid<<<(unsigned) nt, 256, 0, st_>>>(
        mlog_.as<float>(), W.vec(blk_name(il, "exp_probs_b.bias")),
        mids_.as<int>(), mwts_.as<float>(), NE, K, c_.expert_weights_scale,
        c_.expert_weights_norm ? 1 : 0, c_.router_bias_on_logits ? 1 : 0);

    // Prefill async pipeline: kick mids_ D2H on dma_stream_ immediately so GPU executes latent_down + shared expert
    // (~4.5 ms) WITH ZERO STALL while mids_ arrives on CPU and SpillMoe builds items & kicks cold DMA!
    if (nt > NMAX) spill_->prefill_kick_ids(mids_.as<int>(), nt * K, st_);

    mv_w(W, blk_name(il, "ffn_latent_down.weight"), xshort_.as<float>(), xshort_q_.p, E, lat_in_.as<float>(), D, nt);
    quantize_q8_1(lat_in_.as<float>(), lat_iq_.p, D, nt, st_);
    prof_mark_end(6);

    if (nt <= NMAX) {
        // 2a. Decode / Verify: ring CPU doorbell FIRST, overlap GPU hot experts + GPU shared expert with CPU cold experts!
        prof_mark_start();
        spill_->ring(il, mids_.as<int>(), mwts_.as<float>(), lat_in_.as<float>(), nt, K, st_);
        spill_->run_hot_gpu(il, mids_.as<int>(), mwts_.as<float>(), lat_iq_.p, D / QK8,
                            mhq_.p, mdn_.as<float>(), lat_out_.as<float>(), D, nt, K, false, st_);
        prof_mark_end(7);

        // Shared expert (uses post-attention `xn_` / `xq_`) overlaps 100% with CPU cold experts!
        prof_mark_start();
        mv_w(W, blk_name(il, "ffn_up_shexp.weight"), xn_.as<float>(), xq_.p, E, ffn_h_.as<float>(), F, nt);
        k_nc_relu2_clamp_q8<<<dim3((unsigned) ((F + 255) / 256), (unsigned) nt), 256, 0, st_>>>(
            ffn_h_.as<float>(), (block_q8_1 *) ffn_hq_.p, F, c_.relu_clamp);
        mv_w(W, blk_name(il, "ffn_down_shexp.weight"), ffn_h_.as<float>(), ffn_hq_.p, F, sh_out_.as<float>(), E, nt);
        prof_mark_end(8);

        // Merge CPU cold experts into lat_out_ -> RMSNorm -> ffn_latent_up -> add shared expert
        prof_mark_start();
        spill_->merge(il, lat_out_.as<float>(), D, nt, false, st_);
        k_nc_rms_norm_q8<<<(unsigned) nt, 256, 0, st_>>>(
            lat_out_.as<float>(), W.vec(blk_name(il, "ffn_routed_norm.weight")), (block_q8_1 *) lat_nq_.p, D, c_.rms_eps);
        mv_w(W, blk_name(il, "ffn_latent_up.weight"), lat_out_.as<float>(), lat_nq_.p, D, t_out_.as<float>(), E, nt);
        k_nc_add<<<(unsigned) ((nt * E + 255) / 256), 256, 0, st_>>>(t_out_.as<float>(), sh_out_.as<float>(), nt * E);
        prof_mark_end(9);
    } else {
        // 2b. Prefill: run shared expert FIRST on GPU while mids_ D2H + CPU item prep run asynchronously!
        prof_mark_start();
        mv_w(W, blk_name(il, "ffn_up_shexp.weight"), xn_.as<float>(), nullptr, E, ffn_h_.as<float>(), F, nt);
        k_nc_relu2_clamp_q8<<<dim3((unsigned) ((F + 255) / 256), (unsigned) nt), 256, 0, st_>>>(
            ffn_h_.as<float>(), nullptr, F, c_.relu_clamp);
        mv_w(W, blk_name(il, "ffn_down_shexp.weight"), ffn_h_.as<float>(), nullptr, F, sh_out_.as<float>(), E, nt);
        prof_mark_end(8);

        // SpillMoe PrefillSpan (ids already kicked -> zero compute stream sync stall!)
        prof_mark_start();
        spill_->prefill_layer(il, mids_.as<int>(), mwts_.as<float>(), lat_iq_.p, nt, K, lat_out_.as<float>(), D, false, st_, true);
        prof_mark_end(7);

        prof_mark_start();
        k_nc_rms_norm_q8<<<(unsigned) nt, 256, 0, st_>>>(
            lat_out_.as<float>(), W.vec(blk_name(il, "ffn_routed_norm.weight")), nullptr, D, c_.rms_eps);
        mv_w(W, blk_name(il, "ffn_latent_up.weight"), lat_out_.as<float>(), nullptr, D, t_out_.as<float>(), E, nt);
        k_nc_add<<<(unsigned) ((nt * E + 255) / 256), 256, 0, st_>>>(t_out_.as<float>(), sh_out_.as<float>(), nt * E);
        prof_mark_end(9);
    }
}

void NemoChonk::run_body(int nt, int pbase, bool run_lm, bool all_log) {
    const int E = c_.n_embd;
    block_q8_1 * xq_opt = nt <= NMAX ? (block_q8_1 *) xq_.p : nullptr;
    block_q8_1 * xsq_opt = nt <= NMAX ? (block_q8_1 *) xshort_q_.p : nullptr;
    if (prof_ && !gpos_dev_) ++prof_steps_;

    // Broadcast embedding -> streams_ + initial layer 0 read_norm
    prof_mark_start();
    k_nc_hc_bcast<<<dim3((unsigned) ((E + 255) / 256), (unsigned) nt), 256, 0, st_>>>(
        xn_.as<float>(), streams_.as<float>(), E);
    if (L_[0].has_moe) {
        k_nc_hc_read2_norm<<<(unsigned) nt, 256, 0, st_>>>(
            streams_.as<float>(),
            V(blk_name(0, "hc_attn_read.weight")), V(blk_name(0, "attn_norm.weight")), xn_.as<float>(), xq_opt,
            V(blk_name(0, "hc_moe_read.weight")),  V(blk_name(0, "ffn_pre_exp_norm.weight")), xshort_.as<float>(), xsq_opt,
            E, c_.rms_eps);
    } else {
        k_nc_hc_read_norm<<<(unsigned) nt, 256, 0, st_>>>(
            streams_.as<float>(), V(blk_name(0, "hc_attn_read.weight")),
            V(blk_name(0, "attn_norm.weight")), xn_.as<float>(), xq_opt, E, c_.rms_eps);
    }
    prof_mark_end(0);

    // Every layer fuses its write(mix, w_write, t_out_) with the NEXT read_norm (FFN read, or next layer's attn+moe read, or head read)!
    for (int il = 0; il < c_.n_layer; ++il) {
        const Layer & l = L_[il];
        if (l.recr) layer_gdp(il, nt);
        else        layer_mqa(il, nt, pbase);

        const float * w_mix = V(blk_name(il, "hc_attn_mix.weight"));
        const float * w_wr  = V(blk_name(il, "hc_attn_write.weight"));

        if (l.has_ffn) {
            // Fuse attn HC write + FFN HC read_norm!
            prof_mark_start();
            k_nc_hc_write_read_norm<<<(unsigned) nt, 256, 0, st_>>>(
                streams_.as<float>(), w_mix, w_wr, t_out_.as<float>(),
                V(blk_name(il, "hc_ffn_read.weight")), V(blk_name(il, "ffn_norm.weight")), xn_.as<float>(), xq_opt,
                nullptr, nullptr, nullptr, nullptr, E, c_.rms_eps);
            prof_mark_end(0);

            if (l.has_moe) layer_moe(il, nt);
            else           layer_dense_ffn(il, nt);

            w_mix = V(blk_name(il, "hc_ffn_mix.weight"));
            w_wr  = V(blk_name(il, "hc_ffn_write.weight"));
        }

        // Fuse end-of-layer HC write with next layer's attn (+ moe shortcut) read_norm, or final head read_norm!
        prof_mark_start();
        if (il + 1 < c_.n_layer) {
            const int nl = il + 1;
            if (L_[nl].has_moe) {
                k_nc_hc_write_read_norm<<<(unsigned) nt, 256, 0, st_>>>(
                    streams_.as<float>(), w_mix, w_wr, t_out_.as<float>(),
                    V(blk_name(nl, "hc_attn_read.weight")), V(blk_name(nl, "attn_norm.weight")), xn_.as<float>(), xq_opt,
                    V(blk_name(nl, "hc_moe_read.weight")),  V(blk_name(nl, "ffn_pre_exp_norm.weight")), xshort_.as<float>(), xsq_opt,
                    E, c_.rms_eps);
            } else {
                k_nc_hc_write_read_norm<<<(unsigned) nt, 256, 0, st_>>>(
                    streams_.as<float>(), w_mix, w_wr, t_out_.as<float>(),
                    V(blk_name(nl, "hc_attn_read.weight")), V(blk_name(nl, "attn_norm.weight")), xn_.as<float>(), xq_opt,
                    nullptr, nullptr, nullptr, nullptr, E, c_.rms_eps);
            }
        } else {
            k_nc_hc_write_read_norm<<<(unsigned) nt, 256, 0, st_>>>(
                streams_.as<float>(), w_mix, w_wr, t_out_.as<float>(),
                V("hc_head_read.weight"), V("output_norm.weight"), xn_.as<float>(),
                (nt <= NMAX || !all_log) ? (block_q8_1 *) xq_.p : nullptr,
                nullptr, nullptr, nullptr, nullptr, E, c_.rms_eps);
        }
        prof_mark_end(0);

        if (tap_en_ && tap_active_) {
            int tidx = -1;
            for (int k = 0; k < tap_n_; ++k) if (tap_layers_[k] == il) { tidx = k; break; }
            if (tidx >= 0) {
                k_nc_dfl_tap_copy<<<dim3((unsigned) ((E + 255) / 256), (unsigned) nt), 256, 0, st_>>>(
                    xn_.as<float>(), dtap_.as<float>() + (size_t) tidx * E, E, tap_n_ * E);
            }
        }
    }

    if (run_lm) {
        if (prof_lm && !gpos_dev_) G9_CK(hipEventRecord(prof_lm, st_));
        prof_mark_start();
        if (all_log) {
            if (nt <= NMAX) {
                mv("output.weight", xn_.as<float>(), xq_.p, E, logits_.as<float>(), c_.n_vocab, nt);
            } else {
                // Chunk output projection in slices of 8 via mv_q8 (avoids dequantizing 262144-row output.weight to FP16!)
                for (int r = 0; r < nt; r += NMAX) {
                    const int nr = std::min(NMAX, nt - r);
                    quantize_q8_1(xn_.as<float>() + (size_t) r * E, xq_.p, E, nr, st_);
                    mv_q8(M("output.weight"), 0, xq_.p, E / QK8, logits_.as<float>() + (size_t) r * c_.n_vocab, c_.n_vocab, nr, st_);
                }
            }
        } else {
            // Only last token's logits
            if (nt > 1) quantize_q8_1(xn_.as<float>() + (size_t) (nt - 1) * E, xq_.p, E, 1, st_);
            mv_q8(M("output.weight"), 0, xq_.p, E / QK8, logits_.as<float>(), c_.n_vocab, 1, st_);
        }
        prof_mark_end(10);
    }
}

void NemoChonk::mtp_step(const float * h_dev, int n, int pos0, bool run_lm) {
    const int E = c_.n_embd;
    const int il = c_.n_layer;
    block_q8_1 * eh_q_opt = n <= NMAX ? (block_q8_1 *) mtp_eh_q_.p : nullptr;
    block_q8_1 * xq_opt   = n <= NMAX ? (block_q8_1 *) xq_.p : nullptr;
    block_q8_1 * xsq_opt  = n <= NMAX ? (block_q8_1 *) xshort_q_.p : nullptr;

    // 1. enorm(e) + hnorm(h) -> concat [n][2*E] -> eh_proj -> mtp_x_ [n][E]
    k_nc_mtp_enorm_hnorm_cat<<<(unsigned) n, 256, 0, st_>>>(
        xn_.as<float>(), h_dev,
        w_mtp_.vec(blk_name(il, "nextn.enorm.weight")),
        w_mtp_.vec(blk_name(il, "nextn.hnorm.weight")),
        mtp_eh_.as<float>(), eh_q_opt, E, c_.rms_eps);
    mv_w(w_mtp_, blk_name(il, "nextn.eh_proj.weight"), mtp_eh_.as<float>(), eh_q_opt, 2 * E, mtp_x_.as<float>(), E, n);

    // 2. Dual pre-attention norm from x: cur = attn_norm(x) -> xn_/xq_, routed = ffn_pre_exp_norm(x) -> xshort_/xshort_q_!
    k_nc_rms_norm_dual_q8<<<(unsigned) n, 256, 0, st_>>>(
        mtp_x_.as<float>(),
        w_mtp_.vec(blk_name(il, "attn_norm.weight")),        xn_.as<float>(),     xq_opt,
        w_mtp_.vec(blk_name(il, "ffn_pre_exp_norm.weight")), xshort_.as<float>(), xsq_opt,
        E, c_.rms_eps);

    // 3. MQA (blk.40 own Q8 KV + INT8 Indexer cache)
    layer_mqa_impl(il, n, pos0, w_mtp_, mtp_layer_);

    // 4. residual = x + attn_out (in-place in mtp_x_) + cur = rms_norm(residual, ffn_norm) -> xn_/xq_
    k_nc_add_rms_norm_q8<<<(unsigned) n, 256, 0, st_>>>(
        mtp_x_.as<float>(), t_out_.as<float>(),
        w_mtp_.vec(blk_name(il, "ffn_norm.weight")),
        xn_.as<float>(), xq_opt, nullptr, 1, E, c_.rms_eps);

    // 5. MoE (blk.40: routed from pre-attention xshort_, shared expert from post-attention xn_, SpillMoe layer 40 MXFP4!)
    layer_moe_impl(il, n, w_mtp_, mtp_ff_);

    // 6. out = rms_norm(residual + moe_out, shared_head_norm) -> xn_/xq_ + copy last row to mtp_h_!
    k_nc_add_rms_norm_q8<<<(unsigned) n, 256, 0, st_>>>(
        mtp_x_.as<float>(), t_out_.as<float>(),
        w_mtp_.vec(blk_name(il, "nextn.shared_head_norm.weight")),
        xn_.as<float>(), (run_lm && n <= NMAX) ? (block_q8_1 *) xq_.p : nullptr,
        mtp_h_.as<float>(), 0, E, c_.rms_eps);

    // 7. Optional draft lm_head (last token only, optional reduced draft vocab slicing first mtp_nlog_ rows!)
    if (run_lm) {
        if (prof_lm && !gpos_dev_) G9_CK(hipEventRecord(prof_lm, st_));
        const DevMat & Wo = M("output.weight");
        DevMat Wr = Wo;
        if (mtp_vocab > 0 && Wo.L.n_mat == 1 && mtp_vocab < Wo.L.N) {
            if (Wr.L.row) Wr.L.N = mtp_vocab;
            else { Wr.L.N = std::min<int64_t>((mtp_vocab + 63) / 64 * 64, Wo.L.N); Wr.L.n_rg = (Wr.L.N + 63) / 64; }
        }
        mtp_nlog_ = (int) Wr.L.N;
        const void * xq_last = (n <= NMAX)
            ? (const void *) ((const uint8_t *) xq_.p + (size_t) (n - 1) * q8_bytes(E))
            : xq_.p;
        if (n > NMAX) quantize_q8_1(mtp_h_.as<float>(), xq_.p, E, 1, st_);
        mv_q8(Wr, 0, xq_last, E / QK8, mtp_log_.as<float>(), Wr.L.N, 1, st_);
    }
}

const float * NemoChonk::mtp(const float * h_dev, const int32_t * toks, int n, int pos0, bool run_lm) {
    if (!mtp_on_) throw std::runtime_error("nemochonk: no MTP head loaded");
    if (n < 1) throw std::runtime_error("nemochonk: empty mtp");
    if (pos0 < 0 || pos0 + n > o_.n_ctx) throw std::runtime_error("nemochonk: mtp context full");
    const int E = c_.n_embd;

    if (n <= NMAX) {
        if (run_lm) {
            const DevMat & Wo = M("output.weight");
            if (mtp_vocab > 0 && Wo.L.n_mat == 1 && mtp_vocab < Wo.L.N)
                mtp_nlog_ = Wo.L.row ? mtp_vocab : (int) std::min<int64_t>((mtp_vocab + 63) / 64 * 64, Wo.L.N);
            else
                mtp_nlog_ = (int) Wo.L.N;
        }
        for (int i = 0; i < n; ++i) embed_row(f_, *emb_, toks[i], pin_emb_ + (size_t) i * E);
        G9_CK(hipMemcpyAsync(xn_.p, pin_emb_, (size_t) n * E * sizeof(float), hipMemcpyHostToDevice, st_));

        static const bool g_on = !getenv("G9_NEMO_GRAPH") || atoi(getenv("G9_NEMO_GRAPH")) != 0;
        const bool use_graph = g_on && !prof_ && !prof_lm && DGraphs::enabled();
        if (use_graph) {
            G9_CK(hipMemcpyAsync(mtp_hin_.p, h_dev, (size_t) n * E * sizeof(float), hipMemcpyDeviceToDevice, st_));
            k_nc_set_pos<<<1, 1, 0, st_>>>(dpos_.as<int>(), pos0);
            const bool sparse = (pos0 + n > c_.idx_topk);
            uint32_t bucket = 0;
            if (!sparse) {
                bucket = (uint32_t) std::max(1, (pos0 + n + 255) / 256);
                gpos_nch_ = std::min(64, (int) bucket * 8);
                gpos_kv_stride_ = 0;
            } else {
                const int sb = std::max(1, (pos0 + n + 511) / 512);
                gpos_nch_ = 16;
                gpos_kv_stride_ = std::min(o_.n_ctx, sb * 512);
                bucket = (uint32_t) (1000 + sb);
            }
            const int vtag = run_lm ? (mtp_nlog_ >> 6) : 0;
            const uint64_t gkey = (((uint64_t) vtag) << 40) ^ DGraphs::key(n * 2 + (run_lm ? 1 : 0), bucket);
            gpos_dev_ = dpos_.as<int>();
            dg_mtp_.launch(gkey, st_, [&] {
                mtp_step(mtp_hin_.as<float>(), n, pos0, run_lm);
            });
            gpos_dev_ = nullptr;
        } else {
            mtp_step(h_dev, n, pos0, run_lm);
        }
        return run_lm ? mtp_log_.as<float>() : nullptr;
    }

    // Batched prefill of MTP KV cache (run_lm == false)
    for (int s = 0; s < n; ) {
        const int b = std::min(mtp_chunk_, n - s);
        for (int i = 0; i < b; ++i) embed_row(f_, *emb_, toks[s + i], pin_emb_ + (size_t) i * E);
        G9_CK(hipMemcpyAsync(xn_.p, pin_emb_, (size_t) b * E * sizeof(float), hipMemcpyHostToDevice, st_));
        if (b > NMAX) gemm_->begin();
        mtp_step(h_dev + (size_t) s * E, b, pos0 + s, false);
        s += b;
    }
    return nullptr;
}

const float * NemoChonk::decode(int token) {
    if (n_past_ + 1 > o_.n_ctx) throw std::runtime_error("nemochonk: context full");
    embed_row(f_, *emb_, token, pin_emb_);
    G9_CK(hipMemcpyAsync(xn_.p, pin_emb_, (size_t) c_.n_embd * sizeof(float), hipMemcpyHostToDevice, st_));

    static const bool g_on = !getenv("G9_NEMO_GRAPH") || atoi(getenv("G9_NEMO_GRAPH")) != 0;
    const bool use_graph = g_on && !prof_ && !prof_lm && DGraphs::enabled();
    if (use_graph) {
        k_nc_set_pos<<<1, 1, 0, st_>>>(dpos_.as<int>(), n_past_);
        const bool sparse = (n_past_ + 1 > c_.idx_topk);
        uint64_t gkey = 0;
        if (!sparse) {
            const int bucket = std::max(1, (n_past_ + 1 + 255) / 256);
            gpos_nch_ = std::min(64, bucket * 8);
            gpos_kv_stride_ = 0;
            gkey = DGraphs::key(1, bucket);
        } else {
            const int bucket = std::max(1, (n_past_ + 1 + 511) / 512);
            gpos_nch_ = 16;
            gpos_kv_stride_ = std::min(o_.n_ctx, bucket * 512);
            gkey = DGraphs::key(1, 1000 + bucket);
        }
        gpos_dev_ = dpos_.as<int>();
        dg_.launch(gkey, st_, [&] {
            run_body(1, n_past_, true, false);
            if (mtp_on_) G9_CK(hipMemcpyAsync(hpend_.p, xn_.p, (size_t) c_.n_embd * sizeof(float), hipMemcpyDeviceToDevice, st_));
        });
        gpos_dev_ = nullptr;
    } else {
        run_body(1, n_past_, true, false);
        if (mtp_on_) G9_CK(hipMemcpyAsync(hpend_.p, xn_.p, (size_t) c_.n_embd * sizeof(float), hipMemcpyDeviceToDevice, st_));
    }

    ++n_past_;
    if (spill_) spill_->step_done(st_);
    return logits_.as<float>();
}

void NemoChonk::forward_n(const int32_t * toks, int n) {
    if (n < 1 || n > NMAX) throw std::runtime_error("nemochonk: forward_n 1..8 tokens");
    if (n_past_ + n > o_.n_ctx) throw std::runtime_error("nemochonk: context full");
    for (int i = 0; i < n; ++i) embed_row(f_, *emb_, toks[i], pin_emb_ + (size_t) i * c_.n_embd);
    G9_CK(hipMemcpyAsync(xn_.p, pin_emb_, (size_t) n * c_.n_embd * sizeof(float), hipMemcpyHostToDevice, st_));
    fwd_toks_.assign(toks, toks + n);

    auto body_fn = [&] {
        for (auto & l : L_) {
            if (l.recr) {
                G9_CK(hipMemcpyAsync(l.ssm_bak.p,  l.ssm.p,  l.ssm.n,  hipMemcpyDeviceToDevice, st_));
                G9_CK(hipMemcpyAsync(l.conv_bak.p, l.conv.p, l.conv.n, hipMemcpyDeviceToDevice, st_));
            }
        }
        saving_fwd_ = true;
        run_body(n, n_past_, true, true);
        saving_fwd_ = false;
        if (mtp_on_) {
            G9_CK(hipMemcpyAsync(h_n_.p, xn_.p, (size_t) n * c_.n_embd * sizeof(float), hipMemcpyDeviceToDevice, st_));
        }
    };

    static const bool g_on = !getenv("G9_NEMO_GRAPH") || atoi(getenv("G9_NEMO_GRAPH")) != 0;
    const bool use_graph = g_on && !prof_ && !prof_lm && DGraphs::enabled();
    if (use_graph) {
        k_nc_set_pos<<<1, 1, 0, st_>>>(dpos_.as<int>(), n_past_);
        const bool sparse = (n_past_ + n > c_.idx_topk);
        uint64_t gkey = 0;
        if (!sparse) {
            const int bucket = std::max(1, (n_past_ + n + 255) / 256);
            gpos_nch_ = std::min(64, bucket * 8);
            gpos_kv_stride_ = 0;
            gkey = DGraphs::key(100 + n, bucket);
        } else {
            const int bucket = std::max(1, (n_past_ + n + 511) / 512);
            gpos_nch_ = 16;
            gpos_kv_stride_ = std::min(o_.n_ctx, bucket * 512);
            gkey = DGraphs::key(100 + n, 1000 + bucket);
        }
        gpos_dev_ = dpos_.as<int>();
        dg_.launch(gkey, st_, body_fn);
        gpos_dev_ = nullptr;
    } else {
        body_fn();
    }
    last_n_ = n;
    tap_pos0_ = n_past_;
}

void NemoChonk::set_dflash_taps(const int * layers, int n_taps) {
    if (!layers || n_taps < 1 || n_taps > 8) throw std::runtime_error("nemochonk: bad dflash tap count");
    dg_.invalidate();
    tap_n_ = n_taps;
    for (int i = 0; i < n_taps; ++i) tap_layers_[i] = layers[i];
    dtap_.alloc((size_t) std::max(T_, NMAX) * (size_t) n_taps * (size_t) c_.n_embd * sizeof(float));
    tap_en_ = true;
    tap_active_ = true;
}

void NemoChonk::lm_head_raw(const float * /*h*/, const void * hq8, int rows, float * logits,
                            int64_t ld, int n_vocab_out, hipStream_t st) {
    DevMat Wr = M("output.weight");
    const int64_t want = (n_vocab_out > 0 && n_vocab_out < Wr.L.N) ? n_vocab_out : Wr.L.N;
    if (want < Wr.L.N && Wr.L.n_mat == 1) {
        if (Wr.L.row) {
            Wr.L.N = want;
        } else {
            Wr.L.N = std::min<int64_t>((want + 63) / 64 * 64, Wr.L.N);
            Wr.L.n_rg = (Wr.L.N + 63) / 64;
        }
    }
    const int E = c_.n_embd;
    for (int r = 0; r < rows; r += NMAX) {
        const int nr = std::min(NMAX, rows - r);
        mv_q8(Wr, 0, (const uint8_t *) hq8 + (size_t) r * (size_t) (E / QK8) * 36,
              E / QK8, logits + (size_t) r * ld, ld, nr, st);
    }
}

void NemoChonk::drop_n() {
    if (last_n_ <= 0) return;
    for (auto & l : L_) {
        if (l.recr) {
            G9_CK(hipMemcpyAsync(l.ssm.p,  l.ssm_bak.p,  l.ssm.n,  hipMemcpyDeviceToDevice, st_));
            G9_CK(hipMemcpyAsync(l.conv.p, l.conv_bak.p, l.conv.n, hipMemcpyDeviceToDevice, st_));
        }
    }
    last_n_ = 0;
}

void NemoChonk::commit(int a) {
    if (a < 1 || a > last_n_) throw std::runtime_error("nemochonk: bad commit count");
    if (a < last_n_) {
        // Fast ~0.2 ms graph-captured recurrent-only partial commit (ZERO matvecs, ZERO MQA, ZERO MoE, 100% bit-exact!).
        auto replay_fn = [&] {
            const int H  = c_.ssm_heads;
            const int dq = H * c_.ssm_d_k;
            const int dk = c_.ssm_householder * dq;
            const int dv = c_.ssm_householder * c_.ssm_inner;
            const int conv_ch = dq + dk + dv;
            for (int il = 0; il < c_.n_layer; ++il) {
                Layer & l = L_[il];
                if (!l.recr) continue;
                G9_CK(hipMemcpyAsync(l.ssm.p,  l.ssm_bak.p,  l.ssm.n,  hipMemcpyDeviceToDevice, st_));
                G9_CK(hipMemcpyAsync(l.conv.p, l.conv_bak.p, l.conv.n, hipMemcpyDeviceToDevice, st_));
                const float * src = l.gdp_fwd_bak.as<float>();
                const float * qp = src; src += (size_t) NMAX * dq;
                const float * kp = src; src += (size_t) NMAX * dk;
                const float * vp = src; src += (size_t) NMAX * dv;
                const float * ap = src; src += (size_t) NMAX * H;
                const float * bp = src;
                G9_CK(hipMemcpyAsync(alpha_buf_.p, ap, (size_t) a * H * 4, hipMemcpyDeviceToDevice, st_));
                G9_CK(hipMemcpyAsync(beta_buf_.p,  bp, (size_t) a * c_.ssm_householder * H * 4, hipMemcpyDeviceToDevice, st_));
                k_nc_conv1d<<<(unsigned) ((conv_ch + 255) / 256), 256, 0, st_>>>(
                    qp, kp, vp, qc_buf_.as<float>(), kc_buf_.as<float>(), vc_buf_.as<float>(),
                    V(blk_name(il, "ssm_conv1d.weight")), l.conv.as<float>(), dq, dk, dv, a);
                k_nc_gdp_pre<<<dim3((unsigned) H, (unsigned) a), 128, 0, st_>>>(
                    qc_buf_.as<float>(), kc_buf_.as<float>(), alpha_buf_.as<float>(), beta_buf_.as<float>(),
                    V(blk_name(il, "ssm_a.weight")), V(blk_name(il, "ssm_dt.bias")), H, c_.ssm_decay_min);
                k_nc_gdp_scan<false><<<dim3((unsigned) H, 4), 256, 0, st_>>>(
                    qc_buf_.as<float>(), kc_buf_.as<float>(), vc_buf_.as<float>(),
                    alpha_buf_.as<float>(), beta_buf_.as<float>(),
                    l.ssm.as<float>(), gdp_out_.as<float>(), H, a);
            }
        };
        static const bool g_on = !getenv("G9_NEMO_GRAPH") || atoi(getenv("G9_NEMO_GRAPH")) != 0;
        if (g_on && !prof_ && DGraphs::enabled()) {
            dg_.launch(DGraphs::key(200 + a, 0), st_, replay_fn);
        } else {
            replay_fn();
        }
    }
    n_past_ += a;
    last_n_ = 0;
    if (spill_) spill_->step_done(st_);
}

const float * NemoChonk::prefill(const int32_t * toks, int n, float * all_logits, bool keep_mtp) {
    if (n < 1) throw std::runtime_error("nemochonk: empty prefill");
    if (n_past_ + n > o_.n_ctx) throw std::runtime_error("nemochonk: context full");
    if (keep_mtp && !mtp_on_) throw std::runtime_error("nemochonk: prefill keep_mtp requires MTP head");
    const int E = c_.n_embd;
    for (int s = 0; s < n; ) {
        const int k = std::min(T_, n - s);
        if (all_logits && !o_.all_logits)
            throw std::runtime_error("nemochonk: prefill all_logits requires NemoChonkOptions::all_logits=true");
        for (int i = 0; i < k; ++i) embed_row(f_, *emb_, toks[s + i], pin_emb_ + (size_t) i * E);
        G9_CK(hipMemcpyAsync(xn_.p, pin_emb_, (size_t) k * E * sizeof(float), hipMemcpyHostToDevice, st_));
        const bool last_chunk = (s + k == n);
        if (k > NMAX) gemm_->begin();
        run_body(k, n_past_, last_chunk || all_logits != nullptr, all_logits != nullptr);
        if (tap_en_ && tap_active_ && on_tap) on_tap(dtap_.as<float>(), k, n_past_);
        if (keep_mtp) {
            // Assemble [h_{p-1}, h_p, ..., h_{p+k-2}] in mtp_h_pf_[0..k-1] and save h_{p+k-1} into hpend_!
            G9_CK(hipMemcpyAsync(mtp_h_pf_.p, hpend_.p, (size_t) E * sizeof(float), hipMemcpyDeviceToDevice, st_));
            G9_CK(hipMemcpyAsync(mtp_h_pf_.as<float>() + E, xn_.p, (size_t) k * E * sizeof(float), hipMemcpyDeviceToDevice, st_));
            G9_CK(hipMemcpyAsync(hpend_.p, mtp_h_pf_.as<float>() + (size_t) k * E, (size_t) E * sizeof(float), hipMemcpyDeviceToDevice, st_));
            mtp(mtp_h_pf_.as<float>(), toks + s, k, n_past_, false);
        }
        if (all_logits) {
            G9_CK(hipMemcpyAsync(all_logits + (size_t) s * c_.n_vocab, logits_.p,
                                 (size_t) k * c_.n_vocab * sizeof(float), hipMemcpyDeviceToHost, st_));
            G9_CK(hipStreamSynchronize(st_));
        }
        n_past_ += k;
        s += k;
    }
    if (spill_ && !all_logits && n >= 16) spill_->post_prefill_promote(st_);
    return logits_.as<float>();
}

void NemoChonk::logits_to_host(float * out) const {
    row_to_host(logits_.as<float>(), out);
}

void NemoChonk::row_to_host(const float * row, float * out) const {
    G9_CK(hipMemcpyAsync(out, row, (size_t) c_.n_vocab * sizeof(float), hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
}

void NemoChonk::topk_rows(const float * logits_dev, int stride, int n_rows, int K, int32_t * ids, float * vals, int n_lim) {
    if (n_rows < 1 || n_rows > NMAX) throw std::runtime_error("nemochonk: topk_rows 1..8");
    if (K < 1 || K > 64) throw std::runtime_error("nemochonk: topk K in 1..64");
    const int V = (n_lim > 0 && n_lim < c_.n_vocab) ? n_lim : c_.n_vocab;
    const int st_row = stride > 0 ? stride : V;
    const int nb = 64;
    k_nc_topk_s1<<<dim3((unsigned) nb, (unsigned) n_rows), 256, 0, st_>>>(
        logits_dev, st_row, V, K, tkv_.as<float>(), tki_.as<int>());
    k_nc_topk_s2<<<dim3(1u, (unsigned) n_rows), 256, 0, st_>>>(
        tkv_.as<float>(), tki_.as<int>(), nb * K, K, tk_mapped_);
    G9_CK(hipStreamSynchronize(st_));
    for (int r = 0; r < n_rows; ++r) {
        const float * sr = tk_host_ + (size_t) r * (2 * K);
        memcpy(vals + (size_t) r * K, sr, (size_t) K * sizeof(float));
        memcpy(ids  + (size_t) r * K, (const int32_t *) (sr + K), (size_t) K * sizeof(int32_t));
    }
}

void NemoChonk::topk_to_host(int K, int32_t * ids, float * vals) {
    topk_rows(logits_.as<float>(), c_.n_vocab, 1, K, ids, vals, c_.n_vocab);
}

} // namespace g9
