// Phase 1 GPU unit test + micro-benchmark for native IQ3_S / IQ3_XXS / IQ2_S / IQ2_XS / IQ2_XXS kernels (G9_R4=0):
//   1) Bit-exact parity of Fast / FastN (nt = 1, 2, 3, 4, 5, 8) vs generic vec_dot_*_q8_1 baseline AND CPU FP64 dequant
//      on BOTH even-K (rem=0, e.g. 4096x768) and odd-K (rem=1, e.g. 768x4096 NemoChonk ffn_up_exps!).
//   2) Prefill Mmqk parity for all 5 IQ3/IQ2 types at NC = 16 and NC = 32, BOTH rem=0 and rem=1, AND slot_table skipping.
//   3) Fused moe_iq_up_act (RELU2_Q8 + clamp=16, SWIGLU_Q8) and moe_iq_down_w (2-step + fused) parity vs CPU reference
//      with hot/cold slot_table filtering (70% hot / 30% cold) and check-n bit-exactness (nt=4 vs 4x nt=1).
//   4) Real MI50 throughput micro-benchmark: v4 (G9_R4=0) vs R4 (G9_R4=1) vs generic baseline, and Mmqk vs items fallback.
#include "mv.h"
#include "moe_iq.h"
#include "repack.h"
#include "device.h"
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

using namespace g9;

static float h2f(uint16_t h) { return ggml_fp16_to_fp32(h); }

// Construct valid synthetic quantized blocks of any IQ3/IQ2 type via ggml's own quantizer (ggml_quantize_chunk)
// or by filling valid random grid indices/scales/signs when ggml requires an imatrix.
static void make_quant_rows(ggml_type t, int64_t K, int64_t n_rows, std::vector<uint8_t> & out, uint32_t seed) {
    const size_t bs = ggml_type_size(t);
    const int64_t blck = ggml_blck_size(t);
    const int64_t nb = K / blck;
    const size_t rb = (size_t) nb * bs;
    out.resize((size_t) n_rows * rb);

    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> u32(0, 0xFFFFFFFFu);
    std::uniform_real_distribution<float> fd(0.005f, 0.05f);

    // Fill raw blocks with valid fp16 scales d and uniform random grid/sign/subscale payloads.
    // Every byte pattern in qs/qh/signs/scales/aux32 is a legal IQ2/IQ3/IQ4_XS/Q4_K block!
    for (int64_t r = 0; r < n_rows; ++r) {
        uint8_t * row = out.data() + (size_t) r * rb;
        for (int64_t b = 0; b < nb; ++b) {
            uint8_t * blk = row + (size_t) b * bs;
            for (size_t i = 0; i < bs; i += 4) {
                uint32_t v = u32(rng);
                memcpy(blk + i, &v, std::min<size_t>(4, bs - i));
            }
            // Write clean non-NaN/non-Inf fp16 scale d at offset 0 (all IQ2/IQ3/IQ4_XS/Q4_K have half d @0)
            const float dscale = (t == GGML_TYPE_IQ4_XS) ? 0.0005f : 1.0f;
            const uint16_t dh = ggml_fp32_to_fp16(fd(rng) * dscale);
            memcpy(blk, &dh, 2);
            if (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K) {
                const uint16_t dm = ggml_fp32_to_fp16(fd(rng) * 0.5f);
                memcpy(blk + 2, &dm, 2);
            } else if (t == GGML_TYPE_Q6_K) {
                memcpy(blk + 208, &dh, 2);
            } else if (t == GGML_TYPE_Q3_K) {
                memcpy(blk + 108, &dh, 2);
            } else if (t == GGML_TYPE_Q2_K) {
                const uint16_t dm = ggml_fp32_to_fp16(fd(rng) * 0.5f);
                memcpy(blk + 80, &dh, 2);
                memcpy(blk + 82, &dm, 2);
            }
        }
    }
}

static void dequant_q8_1_host(const std::vector<uint8_t> & q, int64_t K, int nt, std::vector<float> & xq) {
    xq.resize((size_t) nt * K);
    for (int64_t b = 0; b < (int64_t) nt * K / 32; ++b) {
        uint16_t dh;
        memcpy(&dh, &q[(size_t) b * 36], 2);
        const float d = h2f(dh);
        for (int i = 0; i < 32; ++i) xq[(size_t) b * 32 + i] = d * (int8_t) q[(size_t) b * 36 + 4 + i];
    }
}

static double bench_us(std::function<void()> fn, hipStream_t st, hipEvent_t e0, hipEvent_t e1, int reps = 30) {
    for (int i = 0; i < 8; ++i) fn();
    double best = 1e30;
    for (int tr = 0; tr < 5; ++tr) {
        G9_CK(hipEventRecord(e0, st));
        for (int i = 0; i < reps; ++i) fn();
        G9_CK(hipEventRecord(e1, st));
        G9_CK(hipEventSynchronize(e1));
        float ms = 0.0f;
        G9_CK(hipEventElapsedTime(&ms, e0, e1));
        best = std::min(best, (double) ms * 1e3 / reps);
    }
    return best;
}

static bool test_mv_and_bench(ggml_type t, int64_t K, int64_t N, hipStream_t st, hipEvent_t e0, hipEvent_t e1) {
    const auto * tr = ggml_get_type_traits(t);
    const size_t rb = ggml_row_size(t, K);
    std::vector<uint8_t> raw;
    make_quant_rows(t, K, N, raw, 1000u + (uint32_t) t * 31u + (uint32_t) K);

    V4Layout L = v4_layout(t, K, N, 1);
    std::vector<uint8_t> pk(L.bytes);
    v4_pack(L, raw.data(), pk.data());
    DevBuf dw(L.bytes);
    G9_CK(hipMemcpy(dw.p, pk.data(), L.bytes, hipMemcpyHostToDevice));
    DevMat W{L, dw.as<uint8_t>()};

    // Also pack R4 (when K % 256 == 0 and r4_type) for speed comparison
    V4Layout L4;
    DevBuf d4;
    DevMat W4{};
    bool has_r4 = r4_type(t) && (K % 256 == 0);
    if (has_r4) {
        L4 = row4_layout(t, K, N, 1);
        std::vector<uint8_t> h4(L4.bytes);
        v4_pack(L4, raw.data(), h4.data());
        d4 = DevBuf(L4.bytes + 256);
        G9_CK(hipMemcpy(d4.p, h4.data(), L4.bytes, hipMemcpyHostToDevice));
        W4 = DevMat{L4, d4.as<uint8_t>()};
    }

    const int nts[] = {1, 2, 3, 4, 5, 8};
    std::mt19937 rng(42 + (uint32_t) t);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) 8 * K);
    for (auto & v : x) v = nd(rng);
    DevBuf dx(x.size() * 4), dq(q8_bytes(K) * 8), dout((size_t) 8 * N * 4);
    G9_CK(hipMemcpy(dx.p, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    quantize_q8_1(dx.as<float>(), dq.p, K, 8, st);
    std::vector<uint8_t> qh(q8_bytes(K) * 8);
    G9_CK(hipStreamSynchronize(st));
    G9_CK(hipMemcpy(qh.data(), dq.p, qh.size(), hipMemcpyDeviceToHost));
    std::vector<float> xq;
    dequant_q8_1_host(qh, K, 8, xq);

    // CPU reference on 8 columns
    std::vector<double> ref((size_t) 8 * N, 0.0);
    std::vector<float> rowf(K);
    for (int64_t r = 0; r < N; ++r) {
        tr->to_float(raw.data() + (size_t) r * rb, rowf.data(), K);
        for (int c = 0; c < 8; ++c) {
            double s = 0.0;
            for (int64_t k = 0; k < K; ++k) s += (double) rowf[k] * (double) xq[(size_t) c * K + k];
            ref[(size_t) c * N + r] = s;
        }
    }

    bool ok = true;
    for (int nt : nts) {
        mv_force_generic(false);
        mv_q8(W, 0, dq.p, K / 32, dout.as<float>(), N, nt, st);
        G9_CK(hipStreamSynchronize(st));
        std::vector<float> fast((size_t) nt * N);
        G9_CK(hipMemcpy(fast.data(), dout.p, fast.size() * 4, hipMemcpyDeviceToHost));

        mv_force_generic(true);
        mv_q8(W, 0, dq.p, K / 32, dout.as<float>(), N, nt, st);
        G9_CK(hipStreamSynchronize(st));
        std::vector<float> gen((size_t) nt * N);
        G9_CK(hipMemcpy(gen.data(), dout.p, gen.size() * 4, hipMemcpyDeviceToHost));
        mv_force_generic(false);

        int64_t diff_bits = 0;
        double eq = 0.0, sq = 0.0;
        for (size_t i = 0; i < fast.size(); ++i) {
            if (memcmp(&fast[i], &gen[i], 4) != 0) ++diff_bits;
            const double d = (double) fast[i] - ref[i];
            eq += d * d;
            sq += ref[i] * ref[i];
        }
        const double nmse = eq / std::max(sq, 1e-30);
        const bool pass = (diff_bits == 0) && (nmse < 1e-6);
        ok &= pass;

        if (nt == 1 || nt == 4 || nt == 8) {
            const double us_v4 = bench_us([&] { mv_q8(W, 0, dq.p, K / 32, dout.as<float>(), N, nt, st); }, st, e0, e1);
            mv_force_generic(true);
            const double us_gen = bench_us([&] { mv_q8(W, 0, dq.p, K / 32, dout.as<float>(), N, nt, st); }, st, e0, e1);
            mv_force_generic(false);
            double gbs_r4 = 0.0;
            if (has_r4) {
                const double us_r4 = bench_us([&] { mv_q8(W4, 0, dq.p, K / 32, dout.as<float>(), N, nt, st); }, st, e0, e1);
                gbs_r4 = (double) (rb * N) / (us_r4 * 1e-6) / 1e9;
            }
            const double gbs_v4 = (double) (rb * N) / (us_v4 * 1e-6) / 1e9;
            const double gbs_gen = (double) (rb * N) / (us_gen * 1e-6) / 1e9;
            fprintf(stderr, "[%s] MV %-7s %4lldx%-4lld (rem=%d) nt=%d | diff=%lld nmse=%.1e | v4(R4=0) %6.1f GB/s (%5.1fus) vs gen %5.1f vs R4 %6.1f (R4 +%.0f%% VRAM)\n",
                    pass ? "PASS" : "FAIL", ggml_type_name(t), (long long) K, (long long) N, L.rem, nt,
                    (long long) diff_bits, nmse, gbs_v4, us_v4, gbs_gen, gbs_r4,
                    has_r4 ? (100.0 * (double) L4.bytes / (double) L.bytes - 100.0) : 0.0);
        } else {
            fprintf(stderr, "[%s] MV %-7s %4lldx%-4lld (rem=%d) nt=%d | diff=%lld nmse=%.1e\n",
                    pass ? "PASS" : "FAIL", ggml_type_name(t), (long long) K, (long long) N, L.rem, nt,
                    (long long) diff_bits, nmse);
        }
    }
    return ok;
}

static bool test_mmqk(ggml_type t, int64_t K, int64_t N, hipStream_t st, hipEvent_t e0, hipEvent_t e1) {
    const int n_exp = 8;
    const int n_tok = 64; // 4 items of 16 cols (or 2 items of 32) per active expert
    const auto * tr = ggml_get_type_traits(t);
    const size_t rb = ggml_row_size(t, K);
    std::vector<uint8_t> raw;
    make_quant_rows(t, K, (int64_t) n_exp * N, raw, 5000u + (uint32_t) t * 17u + (uint32_t) K);

    V4Layout L = v4_layout(t, K, N, n_exp);
    std::vector<uint8_t> pk(L.bytes);
    v4_pack(L, raw.data(), pk.data());
    DevBuf dw(L.bytes);
    G9_CK(hipMemcpy(dw.p, pk.data(), L.bytes, hipMemcpyHostToDevice));
    DevMat W{L, dw.as<uint8_t>()};

    std::mt19937 rng(777 + (uint32_t) t);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) n_tok * K);
    for (auto & v : x) v = nd(rng);
    DevBuf dx(x.size() * 4), dq(q8_bytes(K) * n_tok), dout((size_t) n_tok * N * 4);
    G9_CK(hipMemcpy(dx.p, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    quantize_q8_1(dx.as<float>(), dq.p, K, n_tok, st);
    std::vector<uint8_t> qh(q8_bytes(K) * n_tok);
    G9_CK(hipStreamSynchronize(st));
    G9_CK(hipMemcpy(qh.data(), dq.p, qh.size(), hipMemcpyDeviceToHost));
    std::vector<float> xq;
    dequant_q8_1_host(qh, K, n_tok, xq);

    // Build items covering experts 0..3 (16 rows each = 64 rows total), and test slot_table skipping expert 2
    mv_set_mmq_k(true);
    const int nc = mv_mmq_cols(W);
    if (nc <= 0) {
        fprintf(stderr, "[FAIL] MMQK %-7s %4lldx%-4lld (rem=%d): mv_mmq_cols returned 0!\n",
                ggml_type_name(t), (long long) K, (long long) N, L.rem);
        return false;
    }

    std::vector<int> items;
    // 4 experts x 16 tokens each = 64 rows, chunked by min(nc, 16)
    const int chunk = std::min(nc, 16);
    for (int e = 0; e < 4; ++e) {
        for (int r = 0; r < 16; r += chunk) {
            const int nr = std::min(chunk, 16 - r);
            items.push_back(e | (nr << 16));
            items.push_back(e * 16 + r);
        }
    }
    const int n_items = (int) items.size() / 2;
    DevBuf dit(items.size() * 4);
    G9_CK(hipMemcpy(dit.p, items.data(), items.size() * 4, hipMemcpyHostToDevice));

    // Sentinel fill out with -999.0f so we verify slot_table skip leaves cold rows untouched
    std::vector<float> sentinel((size_t) n_tok * N, -999.0f);
    G9_CK(hipMemcpy(dout.p, sentinel.data(), sentinel.size() * 4, hipMemcpyHostToDevice));

    // Test 1: identity (slot_table = nullptr)
    if (!mv_mmq_items(W, dit.as<int>(), n_items, dq.p, K / 32, dout.as<float>(), N, st)) {
        fprintf(stderr, "[FAIL] MMQK %-7s: mv_mmq_items returned false\n", ggml_type_name(t));
        return false;
    }
    G9_CK(hipStreamSynchronize(st));
    std::vector<float> got((size_t) n_tok * N);
    G9_CK(hipMemcpy(got.data(), dout.p, got.size() * 4, hipMemcpyDeviceToHost));

    // Reference against CPU dequantized weights * xq
    double eq = 0.0, sq = 0.0;
    std::vector<float> rowf(K);
    for (int e = 0; e < 4; ++e) {
        for (int64_t r = 0; r < N; ++r) {
            tr->to_float(raw.data() + ((size_t) e * N + r) * rb, rowf.data(), K);
            for (int c = 0; c < 16; ++c) {
                const int tok = e * 16 + c;
                double s = 0.0;
                for (int64_t k = 0; k < K; ++k) s += (double) rowf[k] * (double) xq[(size_t) tok * K + k];
                const double d = (double) got[(size_t) tok * N + r] - s;
                eq += d * d;
                sq += s * s;
            }
        }
    }
    const double nmse = eq / std::max(sq, 1e-30);

    // Test 2: slot_table indirection (map e=0->5, e=1->3, e=2->-1 COLD, e=3->7)
    std::vector<int> h_slots = {5, 3, -1, 7, -1, -1, -1, -1};
    DevBuf dslots(h_slots.size() * 4);
    G9_CK(hipMemcpy(dslots.p, h_slots.data(), h_slots.size() * 4, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(dout.p, sentinel.data(), sentinel.size() * 4, hipMemcpyHostToDevice));
    if (!mv_mmq_items_slots(W, dslots.as<int>(), dit.as<int>(), n_items, dq.p, K / 32, dout.as<float>(), N, st)) {
        fprintf(stderr, "[FAIL] MMQK-SLOTS %-7s: returned false\n", ggml_type_name(t));
        return false;
    }
    G9_CK(hipStreamSynchronize(st));
    std::vector<float> got_s((size_t) n_tok * N);
    G9_CK(hipMemcpy(got_s.data(), dout.p, got_s.size() * 4, hipMemcpyDeviceToHost));

    double eq_s = 0.0, sq_s = 0.0;
    int cold_corrupt = 0;
    for (int e = 0; e < 4; ++e) {
        const int sl = h_slots[e];
        if (sl < 0) {
            for (int c = 0; c < 16; ++c)
                for (int64_t r = 0; r < N; ++r)
                    if (got_s[(size_t) (e * 16 + c) * N + r] != -999.0f) ++cold_corrupt;
            continue;
        }
        for (int64_t r = 0; r < N; ++r) {
            tr->to_float(raw.data() + ((size_t) sl * N + r) * rb, rowf.data(), K);
            for (int c = 0; c < 16; ++c) {
                const int tok = e * 16 + c;
                double s = 0.0;
                for (int64_t k = 0; k < K; ++k) s += (double) rowf[k] * (double) xq[(size_t) tok * K + k];
                const double d = (double) got_s[(size_t) tok * N + r] - s;
                eq_s += d * d;
                sq_s += s * s;
            }
        }
    }
    const double nmse_s = eq_s / std::max(sq_s, 1e-30);

    // Benchmark MMQK vs mv_q8_items fallback on realistic prefill workload (32 experts x 16 rows = 512 rows, saturating all 60 CUs even when n_rg=12)
    std::vector<int> bench_it, bench_fb;
    const int fnt = mv_q8_items_nt(W);
    for (int i = 0; i < 32; ++i) {
        const int e = i % 4;
        for (int r = 0; r < 16; r += chunk) {
            const int nr = std::min(chunk, 16 - r);
            bench_it.push_back(e | (nr << 16));
            bench_it.push_back(e * 16 + r);
        }
        for (int r = 0; r < 16; r += fnt) {
            bench_fb.push_back(e);
            bench_fb.push_back(e * 16 + r);
        }
    }
    DevBuf dbit(bench_it.size() * 4), dfb(bench_fb.size() * 4);
    G9_CK(hipMemcpy(dbit.p, bench_it.data(), bench_it.size() * 4, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(dfb.p, bench_fb.data(), bench_fb.size() * 4, hipMemcpyHostToDevice));
    const double us_mmq = bench_us([&] { mv_mmq_items(W, dbit.as<int>(), (int) bench_it.size() / 2, dq.p, K / 32, dout.as<float>(), N, st); }, st, e0, e1);
    const double us_fb  = bench_us([&] { mv_q8_items(W, dfb.as<int>(), (int) bench_fb.size() / 2, dq.p, K / 32, dout.as<float>(), N, st); }, st, e0, e1);

    const bool pass = (nmse < 1e-6) && (nmse_s < 1e-6) && (cold_corrupt == 0);
    fprintf(stderr, "[%s] MMQK %-7s %4lldx%-4lld (rem=%d nc=%d) | nmse=%.1e slots=%.1e cold_err=%d | MMQ %6.1fus vs items %6.1fus (%.2fx)\n",
            pass ? "PASS" : "FAIL", ggml_type_name(t), (long long) K, (long long) N, L.rem, nc,
            nmse, nmse_s, cold_corrupt, us_mmq, us_fb, us_fb / us_mmq);
    return pass;
}

static bool test_moe_iq(ggml_type t, int64_t K_lat, int64_t N_ff, int top_k, bool gated, hipStream_t st, hipEvent_t e0, hipEvent_t e1) {
    const int n_exp = 32;
    const int n_hbm = 22; // ~69% hot in HBM2, ~31% cold on CPU
    const int nt = 4;
    const float clamp = gated ? 0.0f : 16.0f;

    std::vector<uint8_t> raw_u, raw_g, raw_d;
    make_quant_rows(t, K_lat, (int64_t) n_hbm * N_ff, raw_u, 9001u + (uint32_t) t);
    if (gated) make_quant_rows(t, K_lat, (int64_t) n_hbm * N_ff, raw_g, 9101u + (uint32_t) t);
    make_quant_rows(t, N_ff, (int64_t) n_hbm * K_lat, raw_d, 9201u + (uint32_t) t);

    V4Layout Lu = v4_layout(t, K_lat, N_ff, n_hbm);
    V4Layout Ld = v4_layout(t, N_ff, K_lat, n_hbm);
    std::vector<uint8_t> pku(Lu.bytes), pkg(gated ? Lu.bytes : 1), pkd(Ld.bytes);
    v4_pack(Lu, raw_u.data(), pku.data());
    if (gated) v4_pack(Lu, raw_g.data(), pkg.data());
    v4_pack(Ld, raw_d.data(), pkd.data());

    DevBuf du(Lu.bytes), dg(gated ? Lu.bytes : 4), dd(Ld.bytes);
    G9_CK(hipMemcpy(du.p, pku.data(), Lu.bytes, hipMemcpyHostToDevice));
    if (gated) G9_CK(hipMemcpy(dg.p, pkg.data(), Lu.bytes, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(dd.p, pkd.data(), Ld.bytes, hipMemcpyHostToDevice));
    DevMat Wu{Lu, du.as<uint8_t>()}, Wg{Lu, dg.as<uint8_t>()}, Wd{Ld, dd.as<uint8_t>()};

    // slot_table: 22 hot experts placed in scrambled slots, 10 cold experts = -1
    std::vector<int> h_slots(n_exp, -1);
    for (int i = 0; i < n_hbm; ++i) h_slots[(i * 7) % n_exp] = i;
    DevBuf d_slots(h_slots.size() * 4);
    G9_CK(hipMemcpy(d_slots.p, h_slots.data(), h_slots.size() * 4, hipMemcpyHostToDevice));

    // Random router top-K ids (mix of hot & cold) + weights
    std::mt19937 rng(31415 + (uint32_t) t);
    std::uniform_real_distribution<float> uw(0.05f, 0.5f);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<int> h_ids((size_t) nt * top_k);
    std::vector<float> h_wts((size_t) nt * top_k);
    for (int tt = 0; tt < nt; ++tt) {
        std::vector<int> perm(n_exp);
        for (int i = 0; i < n_exp; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int k = 0; k < top_k; ++k) {
            h_ids[tt * top_k + k] = perm[k];
            h_wts[tt * top_k + k] = uw(rng);
        }
    }
    std::vector<float> x((size_t) nt * K_lat);
    for (auto & v : x) v = nd(rng);

    DevBuf d_ids(h_ids.size() * 4), d_wts(h_wts.size() * 4), dx(x.size() * 4), dyq(q8_bytes(K_lat) * nt);
    DevBuf dhq(q8_bytes(N_ff) * nt * top_k), dscr((size_t) nt * top_k * K_lat * 4), dout((size_t) nt * K_lat * 4);
    DevBuf dout1((size_t) nt * K_lat * 4);
    G9_CK(hipMemcpy(d_ids.p, h_ids.data(), h_ids.size() * 4, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(d_wts.p, h_wts.data(), h_wts.size() * 4, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(dx.p, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    quantize_q8_1(dx.as<float>(), dyq.p, K_lat, nt, st);

    const MoeAct act = gated ? MOE_ACT_SWIGLU_Q8 : MOE_ACT_RELU2_Q8;
    // Run batched nt=4
    bool ok = moe_iq_up_act(Wu, gated ? &Wg : nullptr, d_slots.as<int>(), d_ids.as<int>(), nt, top_k,
                            dyq.p, K_lat / 32, dhq.p, nullptr, act, clamp, st);
    ok &= moe_iq_down_w(Wd, d_slots.as<int>(), d_ids.as<int>(), d_wts.as<float>(), nt, top_k,
                        dhq.p, N_ff / 32, dout.as<float>(), K_lat, dscr.as<float>(), false, st);

    // Run 4x single-token nt=1 to verify bit-exact check-n identity!
    for (int tt = 0; tt < nt; ++tt) {
        ok &= moe_iq_up_act(Wu, gated ? &Wg : nullptr, d_slots.as<int>(), d_ids.as<int>() + tt * top_k, 1, top_k,
                            (const uint8_t *) dyq.p + (size_t) tt * q8_bytes(K_lat), K_lat / 32,
                            (uint8_t *) dhq.p + (size_t) tt * top_k * q8_bytes(N_ff), nullptr, act, clamp, st);
        ok &= moe_iq_down_w(Wd, d_slots.as<int>(), d_ids.as<int>() + tt * top_k, d_wts.as<float>() + tt * top_k, 1, top_k,
                            (const uint8_t *) dhq.p + (size_t) tt * top_k * q8_bytes(N_ff), N_ff / 32,
                            dout1.as<float>() + (size_t) tt * K_lat, K_lat, dscr.as<float>(), false, st);
    }
    G9_CK(hipStreamSynchronize(st));

    std::vector<float> got_n((size_t) nt * K_lat), got_1((size_t) nt * K_lat);
    G9_CK(hipMemcpy(got_n.data(), dout.p, got_n.size() * 4, hipMemcpyDeviceToHost));
    G9_CK(hipMemcpy(got_1.data(), dout1.p, got_1.size() * 4, hipMemcpyDeviceToHost));

    int diff_bits = 0;
    for (size_t i = 0; i < got_n.size(); ++i)
        if (memcmp(&got_n[i], &got_1[i], 4) != 0) ++diff_bits;

    // Also compare against unfused mv_q8 reference (looping over hot experts only)
    std::vector<float> ref((size_t) nt * K_lat, 0.0f);
    DevBuf dtmp_u((size_t) N_ff * 4), dtmp_g((size_t) N_ff * 4), dtmp_hq(q8_bytes(N_ff)), dtmp_d((size_t) K_lat * 4);
    std::vector<float> hu(N_ff), hg(N_ff), hh(N_ff), hd(K_lat);
    for (int tt = 0; tt < nt; ++tt) {
        for (int k = 0; k < top_k; ++k) {
            const int e = h_ids[tt * top_k + k];
            const int sl = h_slots[e];
            if (sl < 0) continue;
            mv_q8(Wu, sl, (const uint8_t *) dyq.p + (size_t) tt * q8_bytes(K_lat), K_lat / 32, dtmp_u.as<float>(), N_ff, 1, st);
            if (gated) mv_q8(Wg, sl, (const uint8_t *) dyq.p + (size_t) tt * q8_bytes(K_lat), K_lat / 32, dtmp_g.as<float>(), N_ff, 1, st);
            G9_CK(hipStreamSynchronize(st));
            G9_CK(hipMemcpy(hu.data(), dtmp_u.p, hu.size() * 4, hipMemcpyDeviceToHost));
            if (gated) G9_CK(hipMemcpy(hg.data(), dtmp_g.p, hg.size() * 4, hipMemcpyDeviceToHost));
            for (int64_t i = 0; i < N_ff; ++i) {
                if (gated) hh[i] = (hg[i] / (1.0f + expf(-hg[i]))) * hu[i];
                else {
                    const float rv = hu[i] > 0.0f ? (clamp > 0.0f ? clamp * tanhf(hu[i] / clamp) : hu[i]) : 0.0f;
                    hh[i] = rv * rv;
                }
            }
            G9_CK(hipMemcpy(dtmp_u.p, hh.data(), hh.size() * 4, hipMemcpyHostToDevice));
            quantize_q8_1(dtmp_u.as<float>(), dtmp_hq.p, N_ff, 1, st);
            mv_q8(Wd, sl, dtmp_hq.p, N_ff / 32, dtmp_d.as<float>(), K_lat, 1, st);
            G9_CK(hipStreamSynchronize(st));
            G9_CK(hipMemcpy(hd.data(), dtmp_d.p, hd.size() * 4, hipMemcpyDeviceToHost));
            for (int64_t i = 0; i < K_lat; ++i) ref[(size_t) tt * K_lat + i] += h_wts[tt * top_k + k] * hd[i];
        }
    }

    double eq = 0.0, sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double) got_n[i] - (double) ref[i];
        eq += d * d;
        sq += (double) ref[i] * (double) ref[i];
    }
    const double nmse = eq / std::max(sq, 1e-30);

    // Measure nt=1 fused latency (NemoChonk single-layer hot MoE decode time!)
    const double us_1 = bench_us([&] {
        moe_iq_up_act(Wu, gated ? &Wg : nullptr, d_slots.as<int>(), d_ids.as<int>(), 1, top_k,
                      dyq.p, K_lat / 32, dhq.p, nullptr, act, clamp, st);
        moe_iq_down_w(Wd, d_slots.as<int>(), d_ids.as<int>(), d_wts.as<float>(), 1, top_k,
                      dhq.p, N_ff / 32, dout.as<float>(), K_lat, dscr.as<float>(), false, st);
    }, st, e0, e1);

    const bool pass = ok && (diff_bits == 0) && (nmse < 1e-10);
    fprintf(stderr, "[%s] MOE_IQ %-7s %s %lld->%lld top%d (69%% HBM) | check-n diff=%d nmse=%.2e | nt=1 %.1f us/layer\n",
            pass ? "PASS" : "FAIL", ggml_type_name(t), gated ? "SwiGLU" : "ReLU2 ",
            (long long) K_lat, (long long) N_ff, top_k, diff_bits, nmse, us_1);
    return pass;
}

int main() {
    hipStream_t st = nullptr;
    hipEvent_t e0 = nullptr, e1 = nullptr;
    G9_CK(hipStreamCreate(&st));
    G9_CK(hipEventCreate(&e0));
    G9_CK(hipEventCreate(&e1));

    const ggml_type iq_types[] = {
        GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS,
        GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XXS,
    };

    bool ok = true;
    fprintf(stderr, "=== 1. Matvec Fast/FastN (G9_R4=0) parity & speed (NemoChonk shapes: 768x4096 rem=1 & 4096x768 rem=0) ===\n");
    for (ggml_type t : iq_types) {
        ok &= test_mv_and_bench(t, 768, 4096, st, e0, e1);   // NemoChonk ffn_up_exps (rem=1!)
        ok &= test_mv_and_bench(t, 4096, 768, st, e0, e1);   // NemoChonk ffn_down_exps (rem=0)
        ok &= test_mv_and_bench(t, 3072, 3072, st, e0, e1);  // NemoChonk dense attn proj
    }

    fprintf(stderr, "\n=== 2. Prefill Mmqk parity & speed (rem=1 & rem=0 + slot_table skipping) ===\n");
    for (ggml_type t : iq_types) {
        ok &= test_mmqk(t, 768, 4096, st, e0, e1);   // rem=1!
        ok &= test_mmqk(t, 4096, 768, st, e0, e1);   // rem=0
    }

    fprintf(stderr, "\n=== 3. Fused moe_iq_up_act + moe_iq_down_w (slot_table 69%% hot / 31%% cold + check-n) ===\n");
    for (ggml_type t : iq_types) {
        ok &= test_moe_iq(t, 768, 4096, 10, false, st, e0, e1);  // NemoChonk shape (top-10, ReLU2+tanh16)
    }
    ok &= test_moe_iq(GGML_TYPE_IQ4_XS, 2048, 512, 8, true, st, e0, e1);  // Qwen4 shape (top-8, SwiGLU)
    ok &= test_moe_iq(GGML_TYPE_Q4_K,   2048, 512, 8, true, st, e0, e1);  // Qwen4 Q4_K shape

    G9_CK(hipEventDestroy(e0));
    G9_CK(hipEventDestroy(e1));
    G9_CK(hipStreamDestroy(st));
    fprintf(stderr, "\nG9_IQ_TEST: %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
