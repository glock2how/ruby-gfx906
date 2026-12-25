// g9-pen-test.hip: MI50 hardware bit-exactness test for k_pen_apply, k_pen_restore, k_row_sumexp_p1/p2
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { fprintf(stderr, "HIP error %d at %d: %s\n", (int)e, __LINE__, hipGetErrorString(e)); return 1; } } while (0)

__global__ void __launch_bounds__(256) k_pen_apply(float * __restrict__ x, int64_t xs, const int * __restrict__ ids,
        const int * __restrict__ cnts, float * __restrict__ saved, int n,
        float rep_pen, float freq_pen, float pres_pen) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const int r = blockIdx.y;
    const size_t idx = (size_t) r * xs + ids[i];
    const float orig = x[idx];
    if (saved) saved[(size_t) r * n + i] = orig;
    const int c = cnts[(size_t) r * n + i];
    if (c > 0) {
        const float v = orig <= 0.0f ? __fmul_rn(orig, rep_pen) : __fdiv_rn(orig, rep_pen);
        const float pen = __fadd_rn(__fmul_rn((float) c, freq_pen), pres_pen);
        x[idx] = __fsub_rn(v, pen);
    }
}

__global__ void __launch_bounds__(256) k_pen_restore(float * __restrict__ x, int64_t xs, const int * __restrict__ ids,
        const float * __restrict__ saved, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const int r = blockIdx.y;
    x[(size_t) r * xs + ids[i]] = saved[(size_t) r * n + i];
}

static __device__ __forceinline__ double shfl_xor_f64(double v, int lane_mask) {
    int lo = __double2loint(v), hi = __double2hiint(v);
    lo = __shfl_xor(lo, lane_mask, 64);
    hi = __shfl_xor(hi, lane_mask, 64);
    return __hiloint2double(hi, lo);
}

__global__ void __launch_bounds__(256) k_row_sumexp_p1(const float * __restrict__ x, int64_t xs, int n,
        const float * __restrict__ maxv, int max_stride, double * __restrict__ part, int nb) {
    const int r = blockIdx.y, b = blockIdx.x, t = threadIdx.x;
    const float M = maxv[(size_t) r * max_stride];
    double s = 0.0;
    const int base = b * 4096;
    const float * row = x + (size_t) r * xs;
    if (((uintptr_t) row & 15) == 0 && base + 4096 <= n) {
        const float4 * v4 = (const float4 *) (row + base);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float4 q = v4[t + u * 256];
            s += (double) expf(q.x - M);
            s += (double) expf(q.y - M);
            s += (double) expf(q.z - M);
            s += (double) expf(q.w - M);
        }
    } else {
        const int end = min(base + 4096, n);
        for (int i = base + t; i < end; i += 256) s += (double) expf(row[i] - M);
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += shfl_xor_f64(s, o);
    __shared__ double sh[4];
    if ((t & 63) == 0) sh[t >> 6] = s;
    __syncthreads();
    if (t == 0) part[(size_t) r * nb + b] = (sh[0] + sh[1]) + (sh[2] + sh[3]);
}

__global__ void __launch_bounds__(64) k_row_sumexp_p2(const double * __restrict__ part, int nb, float * __restrict__ out) {
    const int r = blockIdx.y, t = threadIdx.x;
    double s = 0.0;
    for (int i = t; i < nb; i += 64) s += part[(size_t) r * nb + i];
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += shfl_xor_f64(s, o);
    if (t == 0) out[r] = (float) s;
}

static __device__ __forceinline__ uint32_t topk_f2ord(float x) {
    if (!(x == x)) return 0u;
    if (x == 0.0f) x = 0.0f;
    const uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

static __device__ __forceinline__ int topk_scan256(int v, int * wsum, int * tot = nullptr) {
    const int t = threadIdx.x, lane = t & 63, w = t >> 6;
    int x = v;
#pragma unroll
    for (int o = 1; o < 64; o <<= 1) { const int y = __shfl_up(x, o, 64); if (lane >= o) x += y; }
    if (lane == 63) wsum[w] = x;
    __syncthreads();
    int off = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) if (i < w) off += wsum[i];
    if (tot) *tot = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    __syncthreads();
    return x + off;
}

__global__ void __launch_bounds__(256) k_topk_k64_p1(const float * __restrict__ x, int64_t xs, int n, int K,
                                                     float * __restrict__ ov, int * __restrict__ oi, int os) {
    x  += blockIdx.y * xs;
    ov += (size_t) blockIdx.y * os + (size_t) blockIdx.x * K;
    oi += (size_t) blockIdx.y * os + (size_t) blockIdx.x * K;
    __shared__ int hist[2048], wsum[4], sh_d, sh_above;
    const int t = threadIdx.x, base = blockIdx.x * 4096;
    uint32_t keys[16];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int i0 = base + p * 1024 + t * 4;
        if (i0 + 3 < n) {
            const float4 f = *(const float4 *) (x + i0);
            keys[4 * p + 0] = topk_f2ord(f.x);
            keys[4 * p + 1] = topk_f2ord(f.y);
            keys[4 * p + 2] = topk_f2ord(f.z);
            keys[4 * p + 3] = topk_f2ord(f.w);
        } else {
            for (int j = 0; j < 4; ++j) keys[4 * p + j] = (i0 + j < n) ? topk_f2ord(x[i0 + j]) : 0u;
        }
    }
    uint32_t prefix = 0u, mask = 0u;
    int need = K;
    for (int ps = 0; ps < 3; ++ps) {
        const int sh = ps == 0 ? 21 : ps == 1 ? 10 : 0, nb = ps == 2 ? 1024 : 2048, per = nb / 256;
        for (int i = t; i < nb; i += 256) hist[i] = 0;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            if ((keys[k] & mask) == prefix) atomicAdd(&hist[(keys[k] >> sh) & (nb - 1)], 1);
        }
        __syncthreads();
        int L = 0;
        for (int i = 0; i < per; ++i) L += hist[nb - per * (t + 1) + i];
        const int pin = topk_scan256(L, wsum), pex = pin - L;
        if (pex < need && need <= pin) {
            int c = pex;
            for (int b = nb - per * t - 1; b >= nb - per * (t + 1); --b) {
                if (c + hist[b] >= need) { sh_d = b; sh_above = c; break; }
                c += hist[b];
            }
        }
        __syncthreads();
        const int d = sh_d;
        need -= sh_above;
        prefix |= (uint32_t) d << sh;
        mask |= (uint32_t) (nb - 1) << sh;
        __syncthreads();
    }
    int obase = 0, ebase = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int i0 = base + p * 1024 + t * 4;
        int ceq = 0, cgt = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t k = keys[4 * p + j];
            if (k > prefix) ++cgt;
            else if (k == prefix) ++ceq;
        }
        int eq_tot = 0, tk_tot = 0;
        const int pin_eq = topk_scan256(ceq, wsum, &eq_tot);
        int eq_off = ebase + pin_eq - ceq;
        int ctake = cgt;
        if (eq_off < need) ctake += min(ceq, need - eq_off);
        const int pin_tk = topk_scan256(ctake, wsum, &tk_tot);
        int wpos = obase + pin_tk - ctake;
        if (ctake > 0) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t k = keys[4 * p + j];
                bool take = (k > prefix);
                if (!take && k == prefix) { take = (eq_off < need); ++eq_off; }
                if (take) {
                    const int id = i0 + j;
                    ov[wpos] = id < n ? x[id] : -INFINITY;
                    oi[wpos] = id < n ? id : 0x7fffffff;
                    ++wpos;
                }
            }
        }
        obase += tk_tot;
        ebase += eq_tot;
    }
}

__global__ void __launch_bounds__(256) k_topk_k64_p2(const float * __restrict__ x, const int * __restrict__ xi, int m, int K,
                                                     float * __restrict__ ov, int * __restrict__ oi) {
    x  += (size_t) blockIdx.y * m;
    xi += (size_t) blockIdx.y * m;
    ov += (size_t) blockIdx.y * K;
    oi += (size_t) blockIdx.y * K;
    __shared__ int hist[2048], wsum[4], sh_d, sh_above;
    __shared__ float wv[64];
    __shared__ int   wi[64];
    const int t = threadIdx.x;
    uint32_t keys[16];
#pragma unroll
    for (int p = 0; p < 16; ++p) {
        const int i = p * 256 + t;
        keys[p] = (i < m && xi[i] != 0x7fffffff) ? topk_f2ord(x[i]) : 0u;
    }
    uint32_t prefix = 0u, mask = 0u;
    int need = K;
    for (int ps = 0; ps < 3; ++ps) {
        const int sh = ps == 0 ? 21 : ps == 1 ? 10 : 0, nb = ps == 2 ? 1024 : 2048, per = nb / 256;
        for (int i = t; i < nb; i += 256) hist[i] = 0;
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            if (p * 256 + t < m && (keys[p] & mask) == prefix) atomicAdd(&hist[(keys[p] >> sh) & (nb - 1)], 1);
        }
        __syncthreads();
        int L = 0;
        for (int i = 0; i < per; ++i) L += hist[nb - per * (t + 1) + i];
        const int pin = topk_scan256(L, wsum), pex = pin - L;
        if (pex < need && need <= pin) {
            int c = pex;
            for (int b = nb - per * t - 1; b >= nb - per * (t + 1); --b) {
                if (c + hist[b] >= need) { sh_d = b; sh_above = c; break; }
                c += hist[b];
            }
        }
        __syncthreads();
        const int d = sh_d;
        need -= sh_above;
        prefix |= (uint32_t) d << sh;
        mask |= (uint32_t) (nb - 1) << sh;
        __syncthreads();
    }
    int obase = 0, ebase = 0;
    for (int p = 0; p < 16 && p * 256 < m; ++p) {
        const int i = p * 256 + t;
        const bool in = i < m;
        const uint32_t k = keys[p];
        const bool gt = in && k > prefix;
        const bool eq = in && k == prefix;
        int eq_tot = 0, tk_tot = 0;
        const int pin_eq = topk_scan256(eq ? 1 : 0, wsum, &eq_tot);
        const bool take = gt || (eq && (ebase + pin_eq - 1) < need);
        const int pin_tk = topk_scan256(take ? 1 : 0, wsum, &tk_tot);
        if (take) {
            const int wp = obase + pin_tk - 1;
            wv[wp] = xi[i] != 0x7fffffff ? x[i] : -INFINITY;
            wi[wp] = xi[i];
        }
        obase += tk_tot;
        ebase += eq_tot;
    }
    __syncthreads();
    if (t < 64) {
        float bv = t < obase ? wv[t] : -INFINITY;
        int   bi = t < obase ? wi[t] : 0x7fffffff;
#pragma unroll
        for (int k = 2; k <= 64; k <<= 1) {
            const bool dir = (t & k) == 0;
#pragma unroll
            for (int j = k >> 1; j > 0; j >>= 1) {
                const float pv = __shfl_xor(bv, j, 64);
                const int   pi = __shfl_xor(bi, j, 64);
                const bool want_better = ((t & j) == 0) == dir;
                const bool p_better = pv > bv || (pv == bv && pi < bi);
                if (want_better ? p_better : (!p_better && (pv != bv || pi != bi))) {
                    bv = pv; bi = pi;
                }
            }
        }
        if (t < K) { ov[t] = bv; oi[t] = bi; }
    }
}

int main() {
    constexpr int V = 248320, R = 5, N = 512;
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dlog(-18.0f, 12.0f);
    std::vector<float> h_orig((size_t) R * V), h_gpu((size_t) R * V), h_rest((size_t) R * V);
    for (auto & x : h_orig) x = dlog(rng);
    // Inject exact edge values
    h_orig[0] = 0.0f; h_orig[1] = -0.0f; h_orig[2] = 1e-7f; h_orig[3] = -1e-7f;

    std::vector<int32_t> ids(N), cnts(R * N);
    for (int i = 0; i < N; ++i) ids[i] = (i * 481) % V;
    for (int r = 0; r < R; ++r) for (int i = 0; i < N; ++i) cnts[r * N + i] = (i + r) % 7;

    struct Case { float rep, freq, pres; } cases[] = {
        {1.0f, 0.0f, 1.5f}, {1.15f, 0.35f, 0.7f}, {0.85f, -0.4f, -1.2f}, {1.2f, -0.3f, 0.5f}
    };
    float * d_x = nullptr, * d_saved = nullptr, * d_max = nullptr, * d_z = nullptr;
    int * d_ids = nullptr, * d_cnts = nullptr;
    double * d_part = nullptr;
    const int nb = (V + 4095) / 4096;
    CK(hipMalloc(&d_x, h_orig.size() * 4));
    CK(hipMalloc(&d_ids, N * 4));
    CK(hipMalloc(&d_cnts, R * N * 4));
    CK(hipMalloc(&d_saved, R * N * 4));
    CK(hipMalloc(&d_max, R * 4));
    CK(hipMalloc(&d_part, (size_t) R * nb * 8));
    CK(hipMalloc(&d_z, R * 4));
    CK(hipMemcpy(d_ids, ids.data(), N * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_cnts, cnts.data(), R * N * 4, hipMemcpyHostToDevice));

    for (auto tc : cases) {
        CK(hipMemcpy(d_x, h_orig.data(), h_orig.size() * 4, hipMemcpyHostToDevice));
        k_pen_apply<<<dim3((N + 255) / 256, R), 256>>>(d_x, V, d_ids, d_cnts, d_saved, N, tc.rep, tc.freq, tc.pres);
        CK(hipMemcpy(h_gpu.data(), d_x, h_orig.size() * 4, hipMemcpyDeviceToHost));
        // Compute exact CPU reference
        std::vector<float> ref = h_orig;
        std::vector<float> h_max(R);
        for (int r = 0; r < R; ++r) {
            for (int i = 0; i < N; ++i) {
                const int c = cnts[r * N + i];
                if (c > 0) {
                    float & v = ref[(size_t) r * V + ids[i]];
                    if (v <= 0.0f) v *= tc.rep; else v /= tc.rep;
                    v -= float(c) * tc.freq + tc.pres;
                }
            }
            float mx = ref[(size_t) r * V];
            for (int j = 1; j < V; ++j) if (ref[(size_t) r * V + j] > mx) mx = ref[(size_t) r * V + j];
            h_max[r] = mx;
        }
        int bit_diff = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            uint32_t a, b;
            memcpy(&a, &ref[i], 4); memcpy(&b, &h_gpu[i], 4);
            if (a != b) ++bit_diff;
        }
        // Check sumexp accuracy
        CK(hipMemcpy(d_max, h_max.data(), R * 4, hipMemcpyHostToDevice));
        k_row_sumexp_p1<<<dim3(nb, R), 256>>>(d_x, V, V, d_max, 1, d_part, nb);
        k_row_sumexp_p2<<<dim3(1, R), 64>>>(d_part, nb, d_z);
        std::vector<float> h_z(R);
        CK(hipMemcpy(h_z.data(), d_z, R * 4, hipMemcpyDeviceToHost));
        double max_rel_f64 = 0.0, max_rel_f32 = 0.0;
        for (int r = 0; r < R; ++r) {
            double z_f64 = 0.0;
            float z_f32 = 0.0f;
            for (int j = 0; j < V; ++j) {
                float e = expf(ref[(size_t) r * V + j] - h_max[r]);
                z_f64 += (double) e;
                z_f32 += e;
            }
            max_rel_f64 = std::max(max_rel_f64, fabs((double) h_z[r] - z_f64) / z_f64);
            max_rel_f32 = std::max(max_rel_f32, fabs((double) h_z[r] - (double) z_f32) / (double) z_f32);
        }
        // Check bit-exact restore
        k_pen_restore<<<dim3((N + 255) / 256, R), 256>>>(d_x, V, d_ids, d_saved, N);
        CK(hipMemcpy(h_rest.data(), d_x, h_orig.size() * 4, hipMemcpyDeviceToHost));
        int rest_diff = memcmp(h_orig.data(), h_rest.data(), h_orig.size() * 4) != 0;
        printf("case rep=%.2f freq=%.2f pres=%.2f | pen_bit_diff=%d restore_diff=%d sumexp_rel_f64=%.2e sumexp_rel_f32=%.2e\n",
               tc.rep, tc.freq, tc.pres, bit_diff, rest_diff, max_rel_f64, max_rel_f32);
        if (bit_diff || rest_diff || max_rel_f64 > 1e-5 || max_rel_f32 > 5e-4) { printf("FAIL\n"); return 1; }
    }
    // Stress-test k_topk_k64_p1 + k_topk_k64_p2 (race-free topk_scan256) with continuous & heavy-tie rows
    float * d_cv = nullptr, * d_fv = nullptr;
    int * d_ci = nullptr, * d_fi = nullptr;
    CK(hipMalloc(&d_cv, (size_t) R * nb * 64 * 4));
    CK(hipMalloc(&d_ci, (size_t) R * nb * 64 * 4));
    CK(hipMalloc(&d_fv, (size_t) R * 64 * 4));
    CK(hipMalloc(&d_fi, (size_t) R * 64 * 4));
    for (int mode = 0; mode < 2; ++mode) {
        std::vector<float> rows = h_orig;
        if (mode == 1) {
            // Heavy ties across blocks and within waves
            for (int r = 0; r < R; ++r) {
                for (int j = 0; j < 200; ++j) rows[(size_t) r * V + ((j * 1237 + r * 71) % V)] = 15.0f + (float) (j % 5);
            }
        }
        CK(hipMemcpy(d_x, rows.data(), rows.size() * 4, hipMemcpyHostToDevice));
        std::vector<int> idx(V);
        for (int K : {3, 20, 21, 50, 64}) {
            const int m = nb * K;
            std::vector<int> ref_i((size_t) R * K);
            std::vector<float> ref_v((size_t) R * K);
            for (int r = 0; r < R; ++r) {
                std::iota(idx.begin(), idx.end(), 0);
                const float * rw = rows.data() + (size_t) r * V;
                std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                                  [&](int a, int b) { return rw[a] != rw[b] ? rw[a] > rw[b] : a < b; });
                for (int k = 0; k < K; ++k) { ref_i[r * K + k] = idx[k]; ref_v[r * K + k] = rw[idx[k]]; }
            }
            std::vector<int> got_i((size_t) R * K);
            std::vector<float> got_v((size_t) R * K);
            int mismatch = 0;
            for (int iter = 0; iter < 20; ++iter) {
                k_topk_k64_p1<<<dim3(nb, R), 256>>>(d_x, V, V, K, d_cv, d_ci, m);
                k_topk_k64_p2<<<dim3(1, R), 256>>>(d_cv, d_ci, m, K, d_fv, d_fi);
                CK(hipMemcpy(got_v.data(), d_fv, (size_t) R * K * 4, hipMemcpyDeviceToHost));
                CK(hipMemcpy(got_i.data(), d_fi, (size_t) R * K * 4, hipMemcpyDeviceToHost));
                if (memcmp(got_i.data(), ref_i.data(), (size_t) R * K * 4) != 0 ||
                    memcmp(got_v.data(), ref_v.data(), (size_t) R * K * 4) != 0) ++mismatch;
            }
            printf("topk_k64 mode=%d K=%2d (20x%d rows) | mismatch=%d\n", mode, K, R, mismatch);
            if (mismatch) { printf("FAIL\n"); return 1; }
        }
    }
    printf("ALL GPU PENALTY, SUMEXP & TOPK_K64 TESTS PASSED!\n");
    return 0;
}
