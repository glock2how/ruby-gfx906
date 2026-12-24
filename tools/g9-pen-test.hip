// g9-pen-test.hip: MI50 hardware bit-exactness test for k_pen_apply, k_pen_restore, k_row_sumexp_p1/p2
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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
    printf("ALL GPU PENALTY & SUMEXP TESTS PASSED!\n");
    return 0;
}
