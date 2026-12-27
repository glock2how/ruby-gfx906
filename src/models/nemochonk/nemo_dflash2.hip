// DFlash-2 block drafter for NemoChonk-Nano-95B-A7B (nemo_dflash2.h).
//   - Layers 0..3: SWA WIN=4096 + NeoX RoPE (theta=10000); Layer 4: Full attention + NO RoPE.
//   - 4-tap dynamic grouped convolution (KC=4, GS=16, NG=192, NPROJ=1536).
//   - GQA=3 attention kernel: 1 KV head shared across 3 Q heads per 384-thread workgroup (zero redundant KV loads).
//   - Q4_K layers via k_gl_w4 (gl_w4.h: 1 weight pass for all 16 columns, Q/K/V and gate/up fused).
//   - Selector codebooks live in Host RAM (0 MB VRAM); greedy & exact sampled lattice walk runs on CPU in ~15 us.
#include "nemo_dflash2.h"
#include "../muse-glimmer/gl_w4.h"
#include "model.h"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace g9 {

using namespace nc_dfl2;

static std::string B(int l, const char * s) { return "blk." + std::to_string(l) + "." + s; }

static inline float h_bf16_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

namespace {

struct block_q8_1 { __half2 ds; int8_t qs[32]; };
static_assert(sizeof(block_q8_1) == 36, "q8_1");
constexpr int PW = 2 + HD;
constexpr int EJ = E / 256; // 12 elements per thread

__device__ __forceinline__ void q8_lane(float v, block_q8_1 * y, int i) {
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    block_q8_1 * b = y + (i >> 5);
    b->qs[i & 31] = q;
    if ((i & 31) == 0) b->ds = make_half2(d, d * (float) sum);
}

__device__ __forceinline__ float wsum(float s) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    return s;
}

__device__ __forceinline__ float bsum256(float s, float * sh) {
    s = wsum(s);
    if ((threadIdx.x & 63) == 0) sh[threadIdx.x >> 6] = s;
    __syncthreads();
    return sh[0] + sh[1] + sh[2] + sh[3];
}

// 4-tap dynamic grouped convolution (side 0 = pre, side 1 = post), within a T=16 block.
__device__ __forceinline__ float conv4_elem(const float * x, const float * dyn, const float * base,
                                            int row, int side, int i) {
    const float * d = dyn + (size_t) row * NPROJ + side * KC * NG;
    const float * b = base + (size_t) side * KC * E;
    const int grp = i / GS;
    float y = (d[grp] + b[i]) * x[(size_t) row * E + i];
    if (row >= 1) y += (d[1 * NG + grp] + b[1 * E + i]) * x[(size_t) (row - 1) * E + i];
    if (row >= 2) y += (d[2 * NG + grp] + b[2 * E + i]) * x[(size_t) (row - 2) * E + i];
    if (row >= 3) y += (d[3 * NG + grp] + b[3 * E + i]) * x[(size_t) (row - 3) * E + i];
    return y;
}

__global__ void __launch_bounds__(256) k_nc_dfl_fill_mask(const float * __restrict__ m, float * __restrict__ x) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    x[(size_t) (blockIdx.y + 1) * E + i] = m[i];
}

__global__ void __launch_bounds__(256) k_nc_dfl_norm(const float * __restrict__ x, const float * __restrict__ w,
                                                     float eps, float * __restrict__ xn, block_q8_1 * __restrict__ q) {
    __shared__ float sh[4];
    const float * xr = x + (size_t) blockIdx.x * E;
    float v[EJ], s = 0.0f;
#pragma unroll
    for (int j = 0; j < EJ; ++j) { v[j] = xr[j * 256 + threadIdx.x]; s += v[j] * v[j]; }
    const float sc = rsqrtf(bsum256(s, sh) / (float) E + eps);
#pragma unroll
    for (int j = 0; j < EJ; ++j) {
        const int i = j * 256 + threadIdx.x;
        const float y = sc * v[j] * w[i];
        if (xn) xn[(size_t) blockIdx.x * E + i] = y;
        q8_lane(y, q + (size_t) blockIdx.x * (E / 32), i);
    }
}

__global__ void __launch_bounds__(256) k_nc_dfl_conv0(const float * __restrict__ xn, const float * __restrict__ dyn,
                                                      const float * __restrict__ base, block_q8_1 * __restrict__ q) {
#pragma unroll
    for (int j = 0; j < EJ; ++j) {
        const int i = j * 256 + threadIdx.x;
        q8_lane(conv4_elem(xn, dyn, base, blockIdx.x, 0, i), q + (size_t) blockIdx.x * (E / 32), i);
    }
}

__global__ void __launch_bounds__(256) k_nc_dfl_conv1(const float * __restrict__ o, const float * __restrict__ dyn,
                                                      const float * __restrict__ base, float * __restrict__ x,
                                                      const float * __restrict__ w, float eps,
                                                      float * __restrict__ xn, block_q8_1 * __restrict__ q) {
    __shared__ float sh[4];
    const int row = blockIdx.x;
    float v[EJ], s = 0.0f;
#pragma unroll
    for (int j = 0; j < EJ; ++j) {
        const int i = j * 256 + threadIdx.x;
        v[j] = x[(size_t) row * E + i] + conv4_elem(o, dyn, base, row, 1, i);
        x[(size_t) row * E + i] = v[j];
        s += v[j] * v[j];
    }
    const float sc = rsqrtf(bsum256(s, sh) / (float) E + eps);
#pragma unroll
    for (int j = 0; j < EJ; ++j) {
        const int i = j * 256 + threadIdx.x;
        const float y = sc * v[j] * w[i];
        xn[(size_t) row * E + i] = y;
        q8_lane(y, q + (size_t) row * (E / 32), i);
    }
}

__global__ void __launch_bounds__(256) k_nc_dfl_glu(const float * __restrict__ g, const float * __restrict__ u,
                                                    block_q8_1 * __restrict__ q) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const size_t a = (size_t) blockIdx.y * F + i;
    const float z = g[a];
    q8_lane((z / (1.0f + expf(-z))) * u[a], q + (size_t) blockIdx.y * (F / 32), i);
}

__device__ __forceinline__ float2 norm_maybe_rope(const float * h, const float * w, float eps,
                                                  float base, int pos, bool do_rope) {
    const int r = threadIdx.x;
    const float a = h[r], b = h[r + 64], s = rsqrtf(wsum(a * a + b * b) / (float) HD + eps);
    const float an = s * a * w[r], bn = s * b * w[r + 64];
    if (!do_rope) return make_float2(an, bn);
    float sn, cs;
    sincosf((float) pos * powf(base, -2.0f * (float) r / (float) HD), &sn, &cs);
    return make_float2(an * cs - bn * sn, bn * cs + an * sn);
}

__global__ void __launch_bounds__(64) k_nc_dfl_qk(float * __restrict__ q, const float * __restrict__ qw,
                                                  float * __restrict__ k, const float * __restrict__ kw,
                                                  float eps, float base, int pos, int do_rope) {
    const int hb = blockIdx.x, row = blockIdx.y;
    float * h = hb < NH ? q + ((size_t) row * NH + hb) * HD : k + ((size_t) row * NKV + hb - NH) * HD;
    const float2 v = norm_maybe_rope(h, hb < NH ? qw : kw, eps, base, pos + row, do_rope != 0);
    h[threadIdx.x] = v.x;
    h[threadIdx.x + 64] = v.y;
}

struct StoreArgs {
    const float * kw[NL];
    __half * ring_swa;
    __half * ring_full;
    int cap_full;
    int rope_mask; // bit l: apply RoPE on layer l
};

__global__ void __launch_bounds__(64) k_nc_dfl_store(const float * __restrict__ fk, const float * __restrict__ fv,
                                                     StoreArgs a, int pos0, float eps, float base) {
    const int l = blockIdx.x / NKV, kv = blockIdx.x % NKV, r = blockIdx.y, t = threadIdx.x, pos = pos0 + r;
    const size_t src = (((size_t) l * ING + r) * NKV + kv) * HD;
    const bool do_rope = ((a.rope_mask >> l) & 1) != 0;
    const float2 k = norm_maybe_rope(fk + src, a.kw[l], eps, base, pos, do_rope);
    __half * K = nullptr;
    __half * V = nullptr;
    if (l < 4) {
        constexpr size_t PL = (size_t) CAP_SWA * HD;
        K = a.ring_swa + ((size_t) l * NKV + kv) * 2 * PL + (size_t) (pos % CAP_SWA) * HD;
        V = K + PL;
    } else {
        const size_t PL = (size_t) a.cap_full * HD;
        K = a.ring_full + (size_t) kv * 2 * PL + (size_t) (pos % a.cap_full) * HD;
        V = K + PL;
    }
    K[t] = __float2half_rn(k.x); K[t + 64] = __float2half_rn(k.y);
    V[t] = __float2half_rn(fv[src + t]); V[t + 64] = __float2half_rn(fv[src + t + 64]);
}

struct AttnArgs {
    const __half * ring;
    int cap;
    int pos, lo, n, cks;
    int swa_win; // >0 for sliding window, 0 for full attention
};

// GQA=3 non-causal block attention: grid (NSPL, NKV), block 384 threads = 3 Q heads x 16 rows x 8 lanes.
// Threads 0..255 load 16x128 K/V tile into LDS ONCE, shared across all 3 Q heads!
__global__ void __launch_bounds__(384) k_nc_dfl_attn(const float * __restrict__ q,
                                                     const float * __restrict__ kb,
                                                     const float * __restrict__ vb,
                                                     int l_plane_off, AttnArgs a, float * __restrict__ part) {
    __shared__ float4 ks[16][HD / 4], vs[16][HD / 4];
    const int sp = blockIdx.x, kv = blockIdx.y;
    const int lo = a.lo, ns = a.n, total = ns + T, cks = a.cks, cap = a.cap;
    const int th = threadIdx.x;
    const int qi = th >> 3, g = th & 7, r = qi & 15, h_loc = qi >> 4;
    const int h = kv * GQA + h_loc;
    const size_t plane = (size_t) cap * HD;
    const __half * K = a.ring + ((size_t) l_plane_off * NKV + kv) * 2 * plane;
    const __half * Vr = K + plane;
    const float4 * qr4 = (const float4 *) (q + ((size_t) r * NH + h) * HD);
    constexpr float SC = 1.4426950408889634f / 11.313708498984761f; // log2(e) / sqrt(128)
    float4 qr[4], acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 v = qr4[8 * j + g];
        qr[j] = make_float4(v.x * SC, v.y * SC, v.z * SC, v.w * SC);
        acc[j] = make_float4(0, 0, 0, 0);
    }
    float m = -3e30f, sum = 0.0f;
    const int p_lo = sp * cks, p_hi = min(total, p_lo + cks);
    const int lt = th >> 4, lc = th & 15;
    for (int p0 = p_lo; p0 < p_hi; p0 += 16) {
        float k8[8] = {}, v8[8] = {};
        if (th < 256) {
            const int p = p0 + lt;
            if (p < p_hi) {
                if (p >= ns) {
                    const size_t o = ((size_t) (p - ns) * NKV + kv) * HD + lc * 8;
#pragma unroll
                    for (int j = 0; j < 8; ++j) { k8[j] = kb[o + j]; v8[j] = vb[o + j]; }
                } else {
                    const size_t o = (size_t) ((lo + p) % cap) * HD + lc * 8;
#pragma unroll
                    for (int j = 0; j < 8; ++j) { k8[j] = __half2float(K[o + j]); v8[j] = __half2float(Vr[o + j]); }
                }
            }
        }
        __syncthreads();
        if (th < 256) {
            ks[lt][2 * lc]     = make_float4(k8[0], k8[1], k8[2], k8[3]);
            ks[lt][2 * lc + 1] = make_float4(k8[4], k8[5], k8[6], k8[7]);
            vs[lt][2 * lc]     = make_float4(v8[0], v8[1], v8[2], v8[3]);
            vs[lt][2 * lc + 1] = make_float4(v8[4], v8[5], v8[6], v8[7]);
        }
        __syncthreads();
        float d[16], e8[8], e4[4], s[2];
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            float x = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 c = ks[k][8 * j + g];
                x += qr[j].x * c.x + qr[j].y * c.y + qr[j].z * c.z + qr[j].w * c.w;
            }
            d[k] = x;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) { const bool hi = (g & 4) != 0; e8[k] = (hi ? d[8 + k] : d[k]) + __shfl_xor(hi ? d[k] : d[8 + k], 4, 8); }
#pragma unroll
        for (int k = 0; k < 4; ++k) { const bool hi = (g & 2) != 0; e4[k] = (hi ? e8[4 + k] : e8[k]) + __shfl_xor(hi ? e8[k] : e8[4 + k], 2, 8); }
#pragma unroll
        for (int k = 0; k < 2; ++k) { const bool hi = (g & 1) != 0; s[k]  = (hi ? e4[2 + k] : e4[k]) + __shfl_xor(hi ? e4[k] : e4[2 + k], 1, 8); }
        float tm = -3e30f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int pk = p0 + 2 * g + k;
            const bool in_win = (pk >= ns) || (a.swa_win == 0) || (a.pos + r - (lo + pk) < a.swa_win);
            const bool ok = (pk < p_hi) && in_win;
            s[k] = ok ? s[k] : -3e30f;
            tm = fmaxf(tm, s[k]);
        }
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) tm = fmaxf(tm, __shfl_xor(tm, o, 8));
        const float mn = fmaxf(m, tm), corr = m < -1e30f ? 0.0f : exp2f(m - mn);
        float pw[2], ls = 0.0f;
#pragma unroll
        for (int k = 0; k < 2; ++k) { pw[k] = s[k] > -1e30f ? exp2f(s[k] - mn) : 0.0f; ls += pw[k]; }
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) ls += __shfl_xor(ls, o, 8);
        sum = sum * corr + ls;
        m = mn;
#pragma unroll
        for (int j = 0; j < 4; ++j) { acc[j].x *= corr; acc[j].y *= corr; acc[j].z *= corr; acc[j].w *= corr; }
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float w = __shfl((k & 1) ? pw[1] : pw[0], k >> 1, 8);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 c = vs[k][8 * j + g];
                acc[j].x += w * c.x; acc[j].y += w * c.y; acc[j].z += w * c.z; acc[j].w += w * c.w;
            }
        }
    }
    float * o = part + (((size_t) sp * NH + h) * T + r) * PW;
    if (g == 0) { o[0] = m; o[1] = sum; }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int b = 2 + (8 * j + g) * 4;
        o[b] = acc[j].x; o[b + 1] = acc[j].y; o[b + 2] = acc[j].z; o[b + 3] = acc[j].w;
    }
}

__global__ void __launch_bounds__(128) k_nc_dfl_merge(const float * __restrict__ part, block_q8_1 * __restrict__ q, int nsp) {
    const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    const float * Bp = part + ((size_t) h * T + r) * PW;
    constexpr size_t ST = (size_t) NH * T * PW;
    float m = -3e30f, l = 0.0f, o = 0.0f;
    for (int s = 0; s < nsp; ++s) m = fmaxf(m, Bp[s * ST]);
    for (int s = 0; s < nsp; ++s) {
        const float * p = Bp + s * ST;
        if (p[0] <= -1e30f) continue;
        const float e = exp2f(p[0] - m);
        l += p[1] * e; o += p[2 + d] * e;
    }
    q8_lane(o / l, q + (size_t) r * (NH * HD / 32), h * HD + d);
}

// 64-row coalesced BF16 small matvec (same layout as Muse Glimmer k_bf16_v4: [N/64][K/8][64][8 bf16]).
template <int S>
__global__ void __launch_bounds__(S * 64)
k_nc_bf16_v4(const uint32_t * __restrict__ Wp, const float * __restrict__ x, float * __restrict__ out,
             int N, int K, int nt, int nbk, int64_t ldo, int64_t ps) {
    typedef uint32_t bf_u4 __attribute__((ext_vector_type(4)));
    typedef float bf_f4 __attribute__((ext_vector_type(4)));
    __shared__ float red[2][S * 64];
    const int lane = threadIdx.x & 63, wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int rg = blockIdx.x, row = rg * 64 + lane;
    const int nk8 = K >> 3;
    const int b0 = blockIdx.y * nbk, b1 = min(nk8, b0 + nbk);
    const __attribute__((address_space(1))) bf_u4 * wp =
        (const __attribute__((address_space(1))) bf_u4 *) ((const bf_u4 *) Wp + (size_t) rg * nk8 * 64 + lane);
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    for (int b = b0 + wv; b < b1; b += S) {
        const bf_u4 q = __builtin_nontemporal_load(wp + (size_t) b * 64);
        const float w0 = __uint_as_float(q.x << 16), w1 = __uint_as_float(q.x & 0xFFFF0000u);
        const float w2 = __uint_as_float(q.y << 16), w3 = __uint_as_float(q.y & 0xFFFF0000u);
        const float w4 = __uint_as_float(q.z << 16), w5 = __uint_as_float(q.z & 0xFFFF0000u);
        const float w6 = __uint_as_float(q.w << 16), w7 = __uint_as_float(q.w & 0xFFFF0000u);
        const __attribute__((address_space(4))) bf_f4 * xp =
            (const __attribute__((address_space(4))) bf_f4 *) (x + (size_t) b * 8);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int tt = t < nt ? t : 0;
            const bf_f4 x0 = xp[(size_t) tt * (K / 4)];
            const bf_f4 x1 = xp[(size_t) tt * (K / 4) + 1];
            float a = acc[t];
            a = fmaf(w0, x0.x, a); a = fmaf(w1, x0.y, a); a = fmaf(w2, x0.z, a); a = fmaf(w3, x0.w, a);
            a = fmaf(w4, x1.x, a); a = fmaf(w5, x1.y, a); a = fmaf(w6, x1.z, a); a = fmaf(w7, x1.w, a);
            acc[t] = a;
        }
    }
    out += (size_t) blockIdx.y * ps;
#pragma unroll
    for (int t0 = 0; t0 < T; t0 += 2) {
        red[0][wv * 64 + lane] = acc[t0];
        red[1][wv * 64 + lane] = acc[t0 + 1];
        __syncthreads();
        if (wv == 0 && row < N) {
            if (t0 < nt) {
                float s0 = 0.0f;
#pragma unroll
                for (int v = 0; v < S; ++v) s0 += red[0][v * 64 + lane];
                out[(size_t) t0 * ldo + row] = s0;
            }
            if (t0 + 1 < nt) {
                float s1 = 0.0f;
#pragma unroll
                for (int v = 0; v < S; ++v) s1 += red[1][v * 64 + lane];
                out[(size_t) (t0 + 1) * ldo + row] = s1;
            }
        }
        if (t0 + 2 < T) __syncthreads();
    }
}

static int nc_bf16_ks(int64_t N, int64_t K, int & nbk) {
    const int nrg = (int) std::max<int64_t>(1, N / 64), nk8 = (int) (K / 8);
    int ks = std::max(1, (120 + nrg - 1) / nrg);
    ks = std::max(1, std::min(ks, std::max(1, nk8 / 8)));
    nbk = (nk8 + ks - 1) / ks;
    return (nk8 + nbk - 1) / nbk;
}

__global__ void __launch_bounds__(256) k_nc_smv_sum(const float * __restrict__ part, int ks, int N,
                                                    float * __restrict__ out, int64_t ldo) {
    const int n = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (n >= N) return;
    float s = 0.0f;
    for (int k = 0; k < ks; ++k) s += part[((size_t) k * T + t) * N + n];
    out[(size_t) t * ldo + n] = s;
}

__device__ __forceinline__ bool topk_better(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}

__device__ __forceinline__ void topk32_push(float * v, int * id, float x, int i) {
    if (!topk_better(x, i, v[TOP - 1], id[TOP - 1])) return;
    v[TOP - 1] = x; id[TOP - 1] = i;
#pragma unroll
    for (int j = TOP - 1; j > 0; --j) {
        const bool sw = topk_better(v[j], id[j], v[j - 1], id[j - 1]);
        const float tv = v[j]; const int ti = id[j];
        v[j] = sw ? v[j - 1] : tv;     id[j] = sw ? id[j - 1] : ti;
        v[j - 1] = sw ? tv : v[j - 1]; id[j - 1] = sw ? ti : id[j - 1];
    }
}

__device__ __forceinline__ void topk32_pop(float * v, int * id) {
#pragma unroll
    for (int j = 0; j < TOP - 1; ++j) { v[j] = v[j + 1]; id[j] = id[j + 1]; }
    v[TOP - 1] = -INFINITY; id[TOP - 1] = 0x7fffffff;
}

// Zero-spill LDS-cached Top-32 pass 1: grid (NSEG=128, nd), block 256 (~14 VGPRs, SCR=0, 0.04 ms for 7 x 131K!).
// Each block loads its <= 2048 logits ONCE into 8 KiB LDS, then extracts local top-32 via warp-64 shuffles.
__global__ void __launch_bounds__(256) k_nc_topk1(const float * __restrict__ logits, int64_t ld, int nv,
                                                  float * __restrict__ pv, int * __restrict__ pid) {
    __shared__ float lbuf[2048];
    __shared__ float sv[4];
    __shared__ int   si[4];
    const int row = blockIdx.y, seg = blockIdx.x, tid = threadIdx.x, lane = tid & 63, w = tid >> 6;
    const int beg = (int) ((int64_t) seg * nv / NSEG);
    const int end = (int) ((int64_t) (seg + 1) * nv / NSEG);
    const int len = end - beg; // <= 2048 for nv <= 262144
    const float * lr = logits + (size_t) row * ld + beg;
    for (int i = tid; i < len; i += 256) {
        const float xv = lr[i];
        lbuf[i] = (xv == xv) ? xv : -INFINITY;
    }
    __syncthreads();
    for (int k = 0; k < TOP; ++k) {
        float bv = -INFINITY; int bi = 0x7fffffff;
        for (int i = tid; i < len; i += 256) {
            const float xv = lbuf[i];
            if (topk_better(xv, i, bv, bi)) { bv = xv; bi = i; }
        }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, 64); const int oi = __shfl_xor(bi, o, 64);
            if (topk_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[w] = bv; si[w] = bi; }
        __syncthreads();
        if (tid == 0) {
            float cv = sv[0]; int ci = si[0];
            for (int q = 1; q < 4; ++q) if (topk_better(sv[q], si[q], cv, ci)) { cv = sv[q]; ci = si[q]; }
            const size_t o = ((size_t) row * NSEG + seg) * TOP + k;
            pv[o] = cv;
            pid[o] = (ci < len) ? (beg + ci) : 0x7fffffff;
            if (ci < len) lbuf[ci] = -INFINITY;
        }
        __syncthreads();
    }
}

// Zero-spill Top-32 pass 2: grid nd, block 256. Extracts global top-32 from NSEG * TOP (4096) candidates (~0.02 ms!).
__global__ void __launch_bounds__(256) k_nc_topk2(const float * __restrict__ pv, const int * __restrict__ pid,
                                                  int * __restrict__ cid, float * __restrict__ cval) {
    __shared__ float sv[4];
    __shared__ int   si[4];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 63, w = tid >> 6;
    constexpr int TOT = NSEG * TOP;
    const float * pvr = pv + (size_t) row * TOT;
    const int   * pir = pid + (size_t) row * TOT;
    float prev_v = INFINITY;
    int   prev_i = -1;
    for (int k = 0; k < TOP; ++k) {
        float bv = -INFINITY; int bi = 0x7fffffff;
        for (int i = tid; i < TOT; i += 256) {
            const float xv = pvr[i]; const int xi = pir[i];
            if (xv > prev_v || (xv == prev_v && xi <= prev_i)) continue;
            if (topk_better(xv, xi, bv, bi)) { bv = xv; bi = xi; }
        }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, 64); const int oi = __shfl_xor(bi, o, 64);
            if (topk_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[w] = bv; si[w] = bi; }
        __syncthreads();
        if (tid == 0) {
            float cv = sv[0]; int ci = si[0];
            for (int q = 1; q < 4; ++q) if (topk_better(sv[q], si[q], cv, ci)) { cv = sv[q]; ci = si[q]; }
            cid[row * TOP + k] = ci;
            cval[row * TOP + k] = cv;
            sv[0] = cv; si[0] = ci;
        }
        __syncthreads();
        prev_v = sv[0]; prev_i = si[0];
    }
}

} // namespace

struct NemoDFlash2::Prof {
    enum { MM, SMV, ATTN, MISC, SELH, LMH, TOPK, COPY, FC, KV, ST, NCAT };
    int every = 16;
    std::vector<hipEvent_t> ev;
    std::vector<int> cat;
    int used = 0;
    double ms[NCAT] = {}, wall = 0;
    long drafts = 0, ingests = 0, ing_rows = 0;
    std::chrono::steady_clock::time_point tq;
    ~Prof() { for (hipEvent_t e : ev) (void) hipEventDestroy(e); }
    void mark(int c, hipStream_t s) {
        if (used == (int) ev.size()) {
            hipEvent_t e; G9_CK(hipEventCreate(&e));
            ev.push_back(e); cat.push_back(-1);
        }
        cat[used] = c;
        G9_CK(hipEventRecord(ev[used], s));
        ++used;
    }
    void resolve() {
        for (int i = 1; i < used; ++i)
            if (cat[i] >= 0) {
                float t = 0; G9_CK(hipEventElapsedTime(&t, ev[i - 1], ev[i]));
                ms[cat[i]] += t;
            }
        used = 0;
    }
    void print() {
        const double d = drafts ? (double) drafts : 1.0, g = ingests ? (double) ingests : 1.0;
        const double lay = (ms[MM] + ms[SMV] + ms[ATTN] + ms[MISC]) / d;
        const double gpu = lay + (ms[SELH] + ms[LMH] + ms[TOPK] + ms[COPY]) / d;
        fprintf(stderr, "nc_dflash2 prof: %ld drafts: GPU %.2f ms (layers %.2f: q4k %.2f conv %.2f attn %.2f misc %.2f | "
                        "selh %.2f lmh %.2f topk %.2f d2h %.2f) wall %.2f ms | %ld ingests (%.1f rows): %.2f ms (fc %.2f kv %.2f st %.2f)\n",
                drafts, gpu, lay, ms[MM]/d, ms[SMV]/d, ms[ATTN]/d, ms[MISC]/d,
                ms[SELH]/d, ms[LMH]/d, ms[TOPK]/d, ms[COPY]/d, wall/d,
                ingests, ingests ? (double) ing_rows/g : 0.0, (ms[FC]+ms[KV]+ms[ST])/g, ms[FC]/g, ms[KV]/g, ms[ST]/g);
        for (double & x : ms) x = 0;
        wall = 0; drafts = ingests = ing_rows = 0;
    }
};

void NemoDFlash2::pmark(int cat) {
    if (!prof_) return;
    if (cat < 0 && prof_->used >= 2048) { G9_CK(hipStreamSynchronize(st_)); prof_->resolve(); }
    prof_->mark(cat, st_);
}

NemoDFlash2::NemoDFlash2(const std::string & path, int64_t n_vocab, NemoDFlash2Target tgt, hipStream_t st, Opts o)
    : tgt_(std::move(tgt)), opt_(o), st_(st), n_vocab_(n_vocab) {
    if (!tgt_.embed || !tgt_.lm_head) throw std::runtime_error("nc_dflash2: embed and lm_head required");
    GGUFFile f;
    f.open(path);
    auto need = [&](bool ok, const std::string & what) {
        if (!ok) throw std::runtime_error("nc_dflash2: " + path + ": " + what);
    };
    need(f.arch() == "dflash", "expected arch dflash, got " + f.arch());
    need((int) f.get_int(".block_count") == NL, "block_count != 5");
    need((int) f.get_int(".embedding_length") == E, "embedding_length != 3072");
    need((int) f.get_int(".feed_forward_length") == F, "feed_forward_length != 12288");
    need((int) f.get_int(".attention.head_count") == NH, "head_count != 24");
    need((int) f.get_int(".attention.head_count_kv") == NKV, "head_count_kv != 8");
    need((int) f.get_int(".attention.key_length") == HD, "key_length != 128");
    need((int) f.get_int(".block_size") == T, "block_size != 16");
    need((int) f.get_int(".conv_kernel_size") == KC, "conv_kernel_size != 4");
    need((int) f.get_int(".conv_group_size") == GS, "conv_group_size != 16");
    need((int) f.get_int(".selector_rank") == RK, "selector_rank != 256");
    need((int) f.get_int(".selector_top_k") == TOP, "selector_top_k != 32");

    eps_ = (float) f.get_f(".attention.layer_norm_rms_epsilon", 1e-6);
    rope_base_ = (float) f.get_f(".rope.freq_base", 10000.0);
    mask_tok_ = (int) f.get_int("tokenizer.ggml.mask_token_id", 999);
    const auto tl = f.get_int_arr(".target_layers");
    need((int) tl.size() == NTAP, "target_layers != 5");
    for (int i = 0; i < NTAP; ++i) taps_[i] = (int) tl[i];
    if (f.has(".attention.sliding_window_pattern")) {
        const auto sp = f.get_int_arr(".attention.sliding_window_pattern", NL);
        for (int l = 0; l < NL; ++l) swa_layer_[l] = (sp[l] != 0);
    }
    if (f.has(".attention.rope_pattern")) {
        const auto rp = f.get_int_arr(".attention.rope_pattern", NL);
        for (int l = 0; l < NL; ++l) rope_layer_[l] = (rp[l] != 0);
    }

    opt_.n_max = std::max(1, std::min(opt_.n_max, P));
    if (const char * e = getenv("G9_DFL_FULL_CAP"); e && atoi(e) > 0) opt_.cap_full = std::max(512, atoi(e));
    draft_vocab_ = (opt_.draft_vocab > 0 && opt_.draft_vocab < n_vocab_) ? opt_.draft_vocab : (int) n_vocab_;

    // 1. Selector codebooks -> HOST RAM (0 MB VRAM!)
    const TensorInfo & pr = f.at("selector_predecessor.weight");
    const TensorInfo & su = f.at("selector_successor.weight");
    need(pr.type == GGML_TYPE_BF16 && su.type == GGML_TYPE_BF16 && pr.ne[0] == RK && pr.ne[1] == n_vocab && su.ne[1] == n_vocab,
         "selector codebooks must be BF16 [256, n_vocab]");
    sel_pred_.resize((size_t) n_vocab * RK);
    sel_succ_.resize((size_t) n_vocab * RK);
    memcpy(sel_pred_.data(), f.data(pr), pr.nbytes);
    memcpy(sel_succ_.data(), f.data(su), su.nbytes);

    // 2. F32 norm vectors via Weights
    w_ = std::make_unique<Weights>();
    w_->load(f, [](const TensorInfo &) { return false; },
             [](const TensorInfo & t) {
                 return t.type != GGML_TYPE_F32 || t.name.find("conv_base") != std::string::npos;
             }, false);

    // 3. Quantized layer matrices (Q4_K or Q8_0) in v4 layout
    std::vector<std::pair<const TensorInfo *, V4Layout>> ql;
    size_t qtot = 0, qstage = 0;
    for (const TensorInfo & t : f.tensors()) {
        if (t.type != GGML_TYPE_Q4_K && t.type != GGML_TYPE_Q8_0) continue;
        const V4Layout L = v4_layout(t.type, t.ne[0], t.ne[1], 1);
        ql.push_back({&t, L});
        qtot += (L.bytes + 255) / 256 * 256 + 256;
        qstage = std::max(qstage, L.bytes);
    }
    q_arena_.alloc(qtot);
    uint8_t * hst = nullptr;
    G9_CK(hipHostMalloc((void **) &hst, qstage, hipHostMallocDefault));
    size_t off = 0;
    bool all_q4k = !ql.empty();
    try {
        for (auto & q : ql) {
            memset(hst, 0, q.second.bytes);
            v4_pack(q.second, f.data(*q.first), hst);
            uint8_t * d = q_arena_.as<uint8_t>() + off;
            G9_CK(hipMemcpy(d, hst, q.second.bytes, hipMemcpyHostToDevice));
            DevMat dm{q.second, d};
            all_q4k = all_q4k && gl_w4_ok(dm);
            qm_[q.first->name] = dm;
            off += (q.second.bytes + 255) / 256 * 256 + 256;
        }
    } catch (...) { (void) hipHostFree(hst); throw; }
    G9_CK(hipHostFree(hst));
    w4_ = all_q4k && !(getenv("G9_DFL_W4") && atoi(getenv("G9_DFL_W4")) == 0);
    if (w4_) w4y_.alloc(gl_w4_rec_bytes(TW, GLW4_NT));

    // 4. Small BF16 matrices (conv_proj + selector_hidden) repacked to [N/64][K/8][64][8] for k_nc_bf16_v4
    std::vector<const TensorInfo *> sml;
    size_t smtot = 0;
    for (const TensorInfo & t : f.tensors()) {
        if (t.type != GGML_TYPE_BF16) continue;
        if (t.name == "selector_predecessor.weight" || t.name == "selector_successor.weight") continue;
        need(t.ne[0] % 8 == 0 && t.ne[1] % 64 == 0, "BF16 small mat alignment: " + t.name);
        sml.push_back(&t);
        smtot += (t.nbytes + 255) / 256 * 256;
    }
    sm_arena_.alloc(smtot);
    off = 0;
    size_t smvp_bytes = 256;
    for (const TensorInfo * t : sml) {
        const int64_t K = t->ne[0], N = t->ne[1], nrg = N / 64, nk8 = K / 8;
        const uint16_t * src = (const uint16_t *) f.data(*t);
        std::vector<uint16_t> pk((size_t) K * N);
        for (int64_t rg = 0; rg < nrg; ++rg)
            for (int64_t b = 0; b < nk8; ++b)
                for (int64_t lane = 0; lane < 64; ++lane)
                    memcpy(&pk[((rg * nk8 + b) * 64 + lane) * 8], &src[(rg * 64 + lane) * K + b * 8], 16);
        uint8_t * dst = sm_arena_.as<uint8_t>() + off;
        G9_CK(hipMemcpy(dst, pk.data(), pk.size() * 2, hipMemcpyHostToDevice));
        sm_[t->name] = SmallDev{K, N, (const uint16_t *) dst};
        off += (pk.size() * 2 + 255) / 256 * 256;
        int nbk = 0;
        const int ks = nc_bf16_ks(N, K, nbk);
        if (ks > 1) smvp_bytes = std::max(smvp_bytes, (size_t) ks * T * N * 4);
    }
    smvp_.alloc(smvp_bytes);

    // 5. Conv bases [NL][attn, ffn][side=2][tap=KC][E]
    std::vector<float> cb((size_t) NL * 2 * 2 * KC * E);
    for (int l = 0; l < NL; ++l) {
        for (int k = 0; k < 2; ++k) {
            const TensorInfo & t = f.at(B(l, k ? "ffn_conv_base" : "attn_conv_base"));
            need(t.type == GGML_TYPE_F32 && t.nbytes == (size_t) 2 * KC * E * 4, "conv_base shape");
            memcpy(cb.data() + ((size_t) l * 2 + k) * 2 * KC * E, f.data(t), t.nbytes);
        }
    }
    cbase_.alloc(cb.size() * 4);
    G9_CK(hipMemcpy(cbase_.p, cb.data(), cbase_.n, hipMemcpyHostToDevice));

    // 6. GPU scratch & pinned host staging
    x_.alloc((size_t) T * E * 4); xn_.alloc((size_t) T * E * 4);
    qa_.alloc((size_t) T * (E / 32) * 36); qb_.alloc((size_t) T * (F / 32) * 36);
    dyn_.alloc((size_t) T * NPROJ * 4);
    q_.alloc((size_t) T * NH * HD * 4); k_.alloc((size_t) T * NKV * HD * 4); v_.alloc((size_t) T * NKV * HD * 4);
    part_.alloc((size_t) NSPL * NH * T * PW * 4);
    g_.alloc((size_t) T * F * 4); u_.alloc((size_t) T * F * 4); mrow_.alloc((size_t) E * 4);
    fq_.alloc((size_t) ING * (TW / 32) * 36); fo_.alloc((size_t) ING * E * 4);
    fk_.alloc((size_t) NL * ING * NKV * HD * 4); fv_.alloc((size_t) NL * ING * NKV * HD * 4);
    logits_.alloc((size_t) opt_.n_max * n_vocab_ * 4);
    cand_.alloc((size_t) opt_.n_max * NSEG * TOP * 4 * 2);
    cval_.alloc((size_t) opt_.n_max * NSEG * TOP * 4 * 2);
    gate_.alloc((size_t) opt_.n_max * RK * 4);

    G9_CK(hipHostMalloc((void **) &erow_h_, (size_t) E * 4, hipHostMallocDefault));
    G9_CK(hipHostMalloc((void **) &gate_h_, (size_t) opt_.n_max * RK * 4, hipHostMallocDefault));
    G9_CK(hipHostMalloc((void **) &cand_h_, (size_t) opt_.n_max * TOP * 4, hipHostMallocDefault));
    G9_CK(hipHostMalloc((void **) &cval_h_, (size_t) opt_.n_max * TOP * 4, hipHostMallocDefault));

    std::vector<float> mr(E);
    tgt_.embed(mask_tok_, mr.data());
    G9_CK(hipMemcpy(mrow_.p, mr.data(), (size_t) E * 4, hipMemcpyHostToDevice));

    if (const char * e = getenv("G9_DFL_PROF"); e && atoi(e) > 0) {
        prof_ = std::make_unique<Prof>();
        prof_->every = atoi(e) > 1 ? atoi(e) : 16;
    }

    fprintf(stderr, "nc_dflash2: %s: %.2f MiB VRAM weights (q=%.1f MiB %s, conv=%.1f MiB BF16) + 256 MiB HostRAM selector, "
                    "taps [%d %d %d %d %d], mask %d, n_max %d, full_cap %d, draft_vocab %d%s\n",
            path.c_str(), weight_bytes() / 1048576.0, q_arena_.n / 1048576.0, w4_ ? "k_gl_w4" : "mv_q8",
            sm_arena_.n / 1048576.0, taps_[0], taps_[1], taps_[2], taps_[3], taps_[4],
            mask_tok_, opt_.n_max, opt_.cap_full, draft_vocab_, prof_ ? " [PROF]" : "");
}

NemoDFlash2::~NemoDFlash2() {
    if (erow_h_) (void) hipHostFree(erow_h_);
    if (gate_h_) (void) hipHostFree(gate_h_);
    if (cand_h_) (void) hipHostFree(cand_h_);
    if (cval_h_) (void) hipHostFree(cval_h_);
}

void NemoDFlash2::set_draft_vocab(int nv) {
    draft_vocab_ = (nv > 0 && nv < n_vocab_) ? nv : (int) n_vocab_;
}

size_t NemoDFlash2::weight_bytes() const {
    return w_->bytes() + q_arena_.n + sm_arena_.n + cbase_.n;
}

size_t NemoDFlash2::estimate_vram_bytes(size_t gguf_bytes, int64_t n_vocab, int cap_full) {
    // Selector codebooks (2 * n_vocab * 256 * 2 B = 268 MB) stay in Host RAM -> subtract from VRAM estimate!
    const size_t host_sel = (size_t) n_vocab * RK * 4;
    const size_t wt = gguf_bytes > host_sel ? (gguf_bytes - host_sel) : gguf_bytes;
    const size_t rings = NemoDFlash2Ctx::swa_bytes() + NemoDFlash2Ctx::full_bytes(cap_full);
    const size_t scratch = (size_t) 7 * n_vocab * 4 + ((size_t) 48 << 20);
    return wt + rings + scratch;
}

const DevMat & NemoDFlash2::M(const std::string & n) const {
    auto it = qm_.find(n);
    if (it == qm_.end()) throw std::runtime_error("nc_dflash2: missing matrix " + n);
    return it->second;
}

const float * NemoDFlash2::V(const std::string & n) const { return w_->vec(n); }

void NemoDFlash2::mvq(const std::string & n, const void * q8, int K, float * out, int nt) {
    if (nt < 1) return;
    const DevMat & W = M(n);
    if (w4_) {
        const DevMat * w1 = &W;
        const int64_t os = W.L.N;
        gl_w4_mv(&w1, 1, q8, &out, &os, nt, st_, w4y_);
        return;
    }
    for (int t0 = 0; t0 < nt; t0 += 8)
        mv_q8(W, 0, (const uint8_t *) q8 + (size_t) t0 * (K / 32) * 36, K / 32,
              out + (size_t) t0 * W.L.N, W.L.N, std::min(8, nt - t0), st_);
}

void NemoDFlash2::mvq_n(const std::string * names, int nw, const void * q8, int K, float * const * out, int nt) {
    if (nt < 1) return;
    if (!w4_) {
        for (int j = 0; j < nw; ++j) mvq(names[j], q8, K, out[j], nt);
        return;
    }
    const DevMat * W[GLW4_JOBS];
    int64_t os[GLW4_JOBS];
    for (int j = 0; j < nw; ++j) {
        W[j] = &M(names[j]);
        os[j] = W[j]->L.N;
    }
    gl_w4_mv(W, nw, q8, out, os, nt, st_, w4y_);
}

void NemoDFlash2::smv(const std::string & n, const float * x, float * out, int nt) {
    const SmallDev & W = sm_.at(n);
    int nbk = 0;
    const int ks = nc_bf16_ks(W.N, W.K, nbk);
    float * o = ks > 1 ? smvp_.as<float>() : out;
    const int64_t ps = (int64_t) T * W.N;
    k_nc_bf16_v4<8><<<dim3((unsigned) (W.N / 64), (unsigned) ks), 512, 0, st_>>>(
        (const uint32_t *) W.bf, x, o, (int) W.N, (int) W.K, nt, nbk, W.N, ps);
    if (ks > 1)
        k_nc_smv_sum<<<dim3((unsigned) ((W.N + 255) / 256), (unsigned) nt), 256, 0, st_>>>(
            smvp_.as<float>(), ks, (int) W.N, out, W.N);
}

void NemoDFlash2::trim(NemoDFlash2Ctx & c, int n_keep) {
    if (n_keep < c.hi) c.hi = std::max(0, n_keep);
    if (c.lo_swa > c.hi) c.lo_swa = c.hi;
    if (c.lo_full > c.hi) c.lo_full = c.hi;
}

void NemoDFlash2::ingest_rows(NemoDFlash2Ctx & c, const float * taps_dev, int n, int pos0) {
    float * fo = fo_.as<float>(), * fk = fk_.as<float>(), * fv = fv_.as<float>();
    const size_t kr = (size_t) ING * NKV * HD;
    if (prof_) { ++prof_->ingests; prof_->ing_rows += n; }
    pmark(-1);
    quantize_q8_1(taps_dev, fq_.p, TW, n, st_);
    mvq("fc.weight", fq_.p, TW, fo, n);
    k_nc_dfl_norm<<<(unsigned) n, 256, 0, st_>>>(fo, V("enc.output_norm.weight"), eps_, nullptr, (block_q8_1 *) fq_.p);
    pmark(Prof::FC);
    for (int l = 0; l < NL; l += 2) {
        const int nl = std::min(2, NL - l);
        std::string nm[4];
        float * out[4];
        for (int i = 0; i < nl; ++i) {
            nm[2 * i]     = B(l + i, "attn_k.weight"); out[2 * i]     = fk + (l + i) * kr;
            nm[2 * i + 1] = B(l + i, "attn_v.weight"); out[2 * i + 1] = fv + (l + i) * kr;
        }
        mvq_n(nm, 2 * nl, fq_.p, E, out, n);
    }
    pmark(Prof::KV);
    StoreArgs sa{};
    sa.ring_swa = c.ring_swa.as<__half>();
    sa.ring_full = c.ring_full.as<__half>();
    sa.cap_full = c.cap_full;
    sa.rope_mask = 0;
    for (int l = 0; l < NL; ++l) {
        sa.kw[l] = V(B(l, "attn_k_norm.weight"));
        if (rope_layer_[l]) sa.rope_mask |= (1 << l);
    }
    k_nc_dfl_store<<<dim3(NL * NKV, (unsigned) n), 64, 0, st_>>>(fk, fv, sa, pos0, eps_, rope_base_);
    pmark(Prof::ST);
}

void NemoDFlash2::ingest(NemoDFlash2Ctx & c, const float * taps_dev, int n, int pos0) {
    if (n <= 0) return;
    if (!c.ring_swa.p) {
        c.cap_full = opt_.cap_full;
        c.ring_swa.alloc(NemoDFlash2Ctx::swa_bytes());
        c.ring_full.alloc(NemoDFlash2Ctx::full_bytes(c.cap_full));
        c.reset();
    }
    if (pos0 < c.hi) trim(c, pos0);
    if (pos0 > c.hi) { c.lo_swa = c.lo_full = c.hi = pos0; }
    if (c.hi == c.lo_full) { c.lo_swa = c.lo_full = c.hi = pos0; }
    const int keep_max = std::max(CAP_SWA, c.cap_full);
    const int skip = std::max(0, n - keep_max);
    taps_dev += (size_t) skip * TW;
    n -= skip; pos0 += skip;
    c.hi = pos0 + n;
    c.lo_swa  = std::max(c.lo_swa,  c.hi - CAP_SWA);
    c.lo_full = std::max(c.lo_full, c.hi - c.cap_full);
    for (int i = 0; i < n; i += ING)
        ingest_rows(c, taps_dev + (size_t) i * TW, std::min(ING, n - i), pos0 + i);
}

void NemoDFlash2::draft_queue(NemoDFlash2Ctx & c, int32_t id_last, int pos, int n_draft) {
    if (pending_n_ > 0) G9_CK(hipStreamSynchronize(st_));
    if (!c.ring_swa.p) {
        c.cap_full = opt_.cap_full;
        c.ring_swa.alloc(NemoDFlash2Ctx::swa_bytes());
        c.ring_full.alloc(NemoDFlash2Ctx::full_bytes(c.cap_full));
        c.reset();
    }
    if (pos < c.hi) trim(c, pos);
    if (prof_) prof_->tq = std::chrono::steady_clock::now();
    const int nd = std::max(1, std::min(n_draft < 0 ? opt_.n_max : n_draft, opt_.n_max));

    // Prepare SWA & Full attention args
    AttnArgs a_swa{};
    a_swa.ring = c.ring_swa.as<__half>();
    a_swa.cap = CAP_SWA;
    a_swa.pos = pos;
    a_swa.lo = std::max(c.lo_swa, pos - (WIN - 1));
    a_swa.n = std::max(0, c.hi - a_swa.lo);
    if (a_swa.n == 0) a_swa.lo = pos;
    a_swa.cks = std::max(16, ((a_swa.n + T + NSPL - 1) / NSPL + 15) / 16 * 16);
    a_swa.swa_win = WIN;
    const int nsp_swa = (a_swa.n + T + a_swa.cks - 1) / a_swa.cks;

    AttnArgs a_full{};
    a_full.ring = c.ring_full.as<__half>();
    a_full.cap = c.cap_full;
    a_full.pos = pos;
    a_full.lo = c.lo_full;
    a_full.n = std::max(0, c.hi - a_full.lo);
    if (a_full.n == 0) a_full.lo = pos;
    a_full.cks = std::max(16, ((a_full.n + T + NSPL - 1) / NSPL + 15) / 16 * 16);
    a_full.swa_win = 0;
    const int nsp_full = (a_full.n + T + a_full.cks - 1) / a_full.cks;

    float * x = x_.as<float>(), * xn = xn_.as<float>(), * dyn = dyn_.as<float>(), * o = fo_.as<float>();
    block_q8_1 * qa = (block_q8_1 *) qa_.p, * qb = (block_q8_1 *) qb_.p;

    tgt_.embed(id_last, erow_h_);
    pmark(-1);
    G9_CK(hipMemcpyAsync(x, erow_h_, (size_t) E * 4, hipMemcpyHostToDevice, st_));
    k_nc_dfl_fill_mask<<<dim3(EJ, T - 1), 256, 0, st_>>>(mrow_.as<float>(), x);
    k_nc_dfl_norm<<<T, 256, 0, st_>>>(x, V(B(0, "attn_norm.weight")), eps_, xn, qa);
    pmark(Prof::MISC);

    for (int l = 0; l < NL; ++l) {
        const float * ca = cbase_.as<float>() + (size_t) l * 2 * 2 * KC * E;
        const float * cf = ca + 2 * KC * E;
        smv(B(l, "attn_conv_proj.weight"), xn, dyn, T);
        pmark(Prof::SMV);
        k_nc_dfl_conv0<<<T, 256, 0, st_>>>(xn, dyn, ca, qb);
        pmark(Prof::MISC);
        {
            const std::string nm[3] = {B(l, "attn_q.weight"), B(l, "attn_k.weight"), B(l, "attn_v.weight")};
            float * const out[3] = {q_.as<float>(), k_.as<float>(), v_.as<float>()};
            mvq_n(nm, 3, qb, E, out, T);
        }
        pmark(Prof::MM);
        k_nc_dfl_qk<<<dim3(NH + NKV, T), 64, 0, st_>>>(
            q_.as<float>(), V(B(l, "attn_q_norm.weight")),
            k_.as<float>(), V(B(l, "attn_k_norm.weight")),
            eps_, rope_base_, pos, rope_layer_[l] ? 1 : 0);
        const bool is_swa = swa_layer_[l];
        k_nc_dfl_attn<<<dim3(NSPL, NKV), 384, 0, st_>>>(
            q_.as<float>(), k_.as<float>(), v_.as<float>(),
            is_swa ? l : 0, is_swa ? a_swa : a_full, part_.as<float>());
        k_nc_dfl_merge<<<dim3(NH, T), 128, 0, st_>>>(part_.as<float>(), qb, is_swa ? nsp_swa : nsp_full);
        pmark(Prof::ATTN);
        mvq(B(l, "attn_output.weight"), qb, NH * HD, o, T);
        pmark(Prof::MM);
        k_nc_dfl_conv1<<<T, 256, 0, st_>>>(o, dyn, ca, x, V(B(l, "ffn_norm.weight")), eps_, xn, qa);
        pmark(Prof::MISC);
        smv(B(l, "ffn_conv_proj.weight"), xn, dyn, T);
        pmark(Prof::SMV);
        k_nc_dfl_conv0<<<T, 256, 0, st_>>>(xn, dyn, cf, qb);
        pmark(Prof::MISC);
        {
            const std::string nm[2] = {B(l, "ffn_gate.weight"), B(l, "ffn_up.weight")};
            float * const out[2] = {g_.as<float>(), u_.as<float>()};
            mvq_n(nm, 2, qb, E, out, T);
        }
        pmark(Prof::MM);
        k_nc_dfl_glu<<<dim3(F / 256, T), 256, 0, st_>>>(g_.as<float>(), u_.as<float>(), qb);
        pmark(Prof::MISC);
        mvq(B(l, "ffn_down.weight"), qb, F, o, T);
        pmark(Prof::MM);
        k_nc_dfl_conv1<<<T, 256, 0, st_>>>(
            o, dyn, cf, x, V(l + 1 < NL ? B(l + 1, "attn_norm.weight") : "output_norm.weight"),
            eps_, xn, qa);
        pmark(Prof::MISC);
    }

    // Head over ONLY the `nd` draft rows (rows 1 .. nd)!
    smv("selector_hidden.weight", xn + E, gate_.as<float>(), nd);
    pmark(Prof::SELH);
    const int nv = draft_vocab_;
    tgt_.lm_head(xn + E, qa + E / 32, nd, logits_.as<float>(), nv, nv, st_);
    pmark(Prof::LMH);
    float * pv = cval_.as<float>() + (size_t) opt_.n_max * TOP;
    int * pid = cand_.as<int>() + (size_t) opt_.n_max * TOP;
    k_nc_topk1<<<dim3(NSEG, (unsigned) nd), 256, 0, st_>>>(logits_.as<float>(), nv, nv, pv, pid);
    k_nc_topk2<<<(unsigned) nd, 256, 0, st_>>>(pv, pid, cand_.as<int>(), cval_.as<float>());
    pmark(Prof::TOPK);
    G9_CK(hipMemcpyAsync(gate_h_, gate_.p, (size_t) nd * RK * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipMemcpyAsync(cand_h_, cand_.p, (size_t) nd * TOP * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipMemcpyAsync(cval_h_, cval_.p, (size_t) nd * TOP * 4, hipMemcpyDeviceToHost, st_));
    pmark(Prof::COPY);

    last_anchor_ = id_last;
    pending_n_ = nd;
}

int NemoDFlash2::draft_finish_greedy(int32_t * out, float * conf, float p_min) {
    if (pending_n_ <= 0) return 0;
    G9_CK(hipStreamSynchronize(st_));
    const int nd = pending_n_;
    pending_n_ = 0;
    if (prof_) {
        prof_->wall += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prof_->tq).count();
        ++prof_->drafts;
        prof_->resolve();
        if (prof_->drafts >= prof_->every) prof_->print();
    }
    const float pm = p_min < 0.0f ? opt_.p_min : p_min;
    int32_t prev = last_anchor_;
    float cond[RK];
    int k_out = 0;
    for (int r = 0; r < nd; ++r) {
        const float * g = gate_h_ + (size_t) r * RK;
        const uint16_t * pr = sel_pred_.data() + (size_t) prev * RK;
        for (int i = 0; i < RK; ++i) cond[i] = h_bf16_f32(pr[i]) * g[i];

        const int32_t * cid = cand_h_ + (size_t) r * TOP;
        const float * cval = cval_h_ + (size_t) r * TOP;
        float sc[TOP], mx = -INFINITY;
        int best = 0;
        for (int c = 0; c < TOP; ++c) {
            const uint16_t * su = sel_succ_.data() + (size_t) cid[c] * RK;
            float dot = 0.0f;
            for (int i = 0; i < RK; ++i) dot += cond[i] * h_bf16_f32(su[i]);
            sc[c] = cval[c] + dot;
            if (sc[c] > mx) { mx = sc[c]; best = c; }
        }
        float sum = 0.0f;
        for (int c = 0; c < TOP; ++c) sum += expf(sc[c] - mx);
        const float prob = 1.0f / sum;
        if (pm > 0.0f && prob < pm) break;
        out[k_out] = prev = cid[best];
        if (conf) conf[k_out] = prob;
        ++k_out;
    }
    return k_out;
}

static inline float xorshift_u01(uint64_t & st) {
    st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
    return (float) ((st * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
}

int NemoDFlash2::draft_finish_sampled(int32_t * out, int32_t * cand_ids_out, float * cand_probs_out,
                                      float temp, float top_p, float min_p, int top_k, uint64_t & rng_state) {
    if (pending_n_ <= 0) return 0;
    G9_CK(hipStreamSynchronize(st_));
    const int nd = pending_n_;
    pending_n_ = 0;
    if (prof_) {
        prof_->wall += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prof_->tq).count();
        ++prof_->drafts;
        prof_->resolve();
        if (prof_->drafts >= prof_->every) prof_->print();
    }
    const float inv_t = temp > 1e-6f ? (1.0f / temp) : 1.0f;
    int32_t prev = last_anchor_;
    float cond[RK];
    for (int r = 0; r < nd; ++r) {
        const float * g = gate_h_ + (size_t) r * RK;
        const uint16_t * pr = sel_pred_.data() + (size_t) prev * RK;
        for (int i = 0; i < RK; ++i) cond[i] = h_bf16_f32(pr[i]) * g[i];

        const int32_t * cid = cand_h_ + (size_t) r * TOP;
        const float * cval = cval_h_ + (size_t) r * TOP;
        float sc[TOP];
        int ord[TOP];
        for (int c = 0; c < TOP; ++c) {
            const uint16_t * su = sel_succ_.data() + (size_t) cid[c] * RK;
            float dot = 0.0f;
            for (int i = 0; i < RK; ++i) dot += cond[i] * h_bf16_f32(su[i]);
            sc[c] = (cval[c] + dot) * inv_t;
            ord[c] = c;
        }
        std::sort(ord, ord + TOP, [&](int a, int b) { return sc[a] > sc[b]; });
        const float mx = sc[ord[0]];
        float probs[TOP];
        float sum = 0.0f;
        for (int i = 0; i < TOP; ++i) { probs[i] = expf(sc[ord[i]] - mx); sum += probs[i]; }
        const float inv_s = 1.0f / std::max(sum, 1e-30f);
        for (int i = 0; i < TOP; ++i) probs[i] *= inv_s;

        // Apply top_k / min_p / top_p truncation matching target sampler to maximize acceptance!
        int keep = TOP;
        if (top_k > 0 && top_k < keep) keep = top_k;
        if (min_p > 0.0f) {
            const float thresh = probs[0] * min_p;
            int mk = 1;
            while (mk < keep && probs[mk] >= thresh) ++mk;
            keep = mk;
        }
        if (top_p > 0.0f && top_p < 1.0f) {
            float cum = 0.0f;
            int pk = 0;
            while (pk < keep) { cum += probs[pk++]; if (cum >= top_p) break; }
            keep = std::max(1, pk);
        }
        float renorm = 0.0f;
        for (int i = 0; i < keep; ++i) renorm += probs[i];
        const float inv_r = 1.0f / std::max(renorm, 1e-30f);
        for (int i = 0; i < TOP; ++i) {
            cand_ids_out[r * TOP + i] = cid[ord[i]];
            cand_probs_out[r * TOP + i] = (i < keep) ? (probs[i] * inv_r) : 0.0f;
        }
        const float u = xorshift_u01(rng_state);
        float cum = 0.0f;
        int pick = keep - 1;
        for (int i = 0; i < keep; ++i) {
            cum += cand_probs_out[r * TOP + i];
            if (u <= cum) { pick = i; break; }
        }
        out[r] = prev = cand_ids_out[r * TOP + pick];
    }
    return nd;
}

} // namespace g9
