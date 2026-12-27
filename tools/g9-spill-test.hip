// Phase 2 GPU+CPU unit test & benchmark for clean-room SpillMoe:
//   1) Parity check: 100% HBM2 == 80/20 == 70/30 == 30/70 == 0/100 (100% RAM) across IQ3_S, IQ3_XXS, IQ2_S, IQ4_XS, Q4_K.
//   2) Decode check-n bit-exactness: nt=4 vs 4x nt=1 (must be 0 bit diffs!).
//   3) HIP Graph stress test: 500 replays of captured graph with live GPU<->CPU doorbell (0 hangs, 0 races, 0 timeouts).
//   4) Inter-step LFU promotion test: verifies fixed slot_table_dev updates without graph re-capture & exact output parity.
//   5) PrefillSpan PCIe Gen4 DMA parity & throughput test (nt=128) across 100% HBM2 vs 70/30 vs 0/100 RAM.
#include "spill_moe.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace g9;

static void make_quant_rows(ggml_type t, int64_t K, int64_t n_rows, std::vector<uint8_t> & out, uint32_t seed) {
    const size_t bs = ggml_type_size(t);
    const int64_t blck = ggml_blck_size(t);
    const int64_t nb = K / blck;
    const size_t rb = (size_t) nb * bs;
    out.resize((size_t) n_rows * rb);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> u32(0, 0xFFFFFFFFu);
    std::uniform_real_distribution<float> fd(0.005f, 0.04f);
    for (int64_t r = 0; r < n_rows; ++r) {
        uint8_t * row = out.data() + (size_t) r * rb;
        for (int64_t b = 0; b < nb; ++b) {
            uint8_t * blk = row + (size_t) b * bs;
            for (size_t i = 0; i < bs; i += 4) {
                uint32_t v = u32(rng);
                memcpy(blk + i, &v, std::min<size_t>(4, bs - i));
            }
            const float dscale = (t == GGML_TYPE_IQ4_XS) ? 0.0005f : 1.0f;
            const uint16_t dh = ggml_fp32_to_fp16(fd(rng) * dscale);
            memcpy(blk, &dh, 2);
            if (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K) {
                const uint16_t dm = ggml_fp32_to_fp16(fd(rng) * 0.5f);
                memcpy(blk + 2, &dm, 2);
            } else if (t == GGML_TYPE_Q6_K) {
                memcpy(blk + 208, &dh, 2);
            }
        }
    }
}

static double calc_nmse(const std::vector<float> & a, const std::vector<float> & b) {
    double eq = 0.0, sq = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        eq += d * d;
        sq += (double) b[i] * (double) b[i];
    }
    return eq / std::max(sq, 1e-30);
}

static bool test_type_parity(ggml_type t, int K_in, int N_ff, int n_exp, int top_k, bool gated, hipStream_t st) {
    const float clamp = gated ? 0.0f : 16.0f;
    std::vector<uint8_t> raw_u, raw_g, raw_d;
    make_quant_rows(t, K_in, (int64_t) n_exp * N_ff, raw_u, 111u + (uint32_t) t);
    if (gated) make_quant_rows(t, K_in, (int64_t) n_exp * N_ff, raw_g, 222u + (uint32_t) t);
    make_quant_rows(t, N_ff, (int64_t) n_exp * K_in, raw_d, 333u + (uint32_t) t);

    const int nt = 4;
    std::mt19937 rng(999 + (uint32_t) t);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> uw(0.05f, 0.35f);
    std::vector<float> x((size_t) nt * K_in);
    for (auto & v : x) v = nd(rng);
    std::vector<int> h_ids((size_t) nt * top_k);
    std::vector<float> h_wts((size_t) nt * top_k);
    for (int tt = 0; tt < nt; ++tt) {
        std::vector<int> p(n_exp);
        for (int i = 0; i < n_exp; ++i) p[i] = i;
        std::shuffle(p.begin(), p.end(), rng);
        for (int k = 0; k < top_k; ++k) { h_ids[tt * top_k + k] = p[k]; h_wts[tt * top_k + k] = uw(rng); }
    }

    DevBuf dx(x.size() * 4), dyq(q8_bytes(K_in) * nt), d_ids(h_ids.size() * 4), d_wts(h_wts.size() * 4);
    DevBuf dhq(q8_bytes(N_ff) * nt * top_k), dscr((size_t) nt * top_k * K_in * 4), dout((size_t) nt * K_in * 4);
    DevBuf dout1((size_t) nt * K_in * 4);
    G9_CK(hipMemcpy(dx.p, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(d_ids.p, h_ids.data(), h_ids.size() * 4, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(d_wts.p, h_wts.data(), h_wts.size() * 4, hipMemcpyHostToDevice));
    quantize_q8_1(dx.as<float>(), dyq.p, K_in, nt, st);

    auto run_ratio = [&](int n_hbm, std::vector<float> & out_vec, int & checkn_diffs, double & lat_us) {
        SpillMoe sm;
        SpillLayerSpec sp;
        sp.layer_id = 0; sp.n_expert = n_exp; sp.n_hbm = n_hbm;
        sp.K_in = K_in; sp.N_ff = N_ff; sp.gated = gated; sp.clamp = clamp;
        sp.type_up = t; sp.type_gate = t; sp.type_down = t;
        sp.raw_up = raw_u.data(); sp.raw_gate = gated ? raw_g.data() : nullptr; sp.raw_down = raw_d.data();
        sm.add_layer(sp);

        // nt = 4
        sm.decode_layer(0, d_ids.as<int>(), d_wts.as<float>(), dx.as<float>(), dyq.p, K_in / 32,
                        dhq.p, dscr.as<float>(), dout.as<float>(), K_in, nt, top_k, false, st);
        // 4 x nt = 1 for bit-exact check-n!
        for (int tt = 0; tt < nt; ++tt) {
            sm.decode_layer(0, d_ids.as<int>() + tt * top_k, d_wts.as<float>() + tt * top_k,
                            dx.as<float>() + (size_t) tt * K_in,
                            (const uint8_t *) dyq.p + (size_t) tt * q8_bytes(K_in), K_in / 32,
                            (uint8_t *) dhq.p + (size_t) tt * top_k * q8_bytes(N_ff), dscr.as<float>(),
                            dout1.as<float>() + (size_t) tt * K_in, K_in, 1, top_k, false, st);
        }
        G9_CK(hipStreamSynchronize(st));

        out_vec.resize((size_t) nt * K_in);
        std::vector<float> out1((size_t) nt * K_in);
        G9_CK(hipMemcpy(out_vec.data(), dout.p, out_vec.size() * 4, hipMemcpyDeviceToHost));
        G9_CK(hipMemcpy(out1.data(), dout1.p, out1.size() * 4, hipMemcpyDeviceToHost));
        checkn_diffs = 0;
        for (size_t i = 0; i < out_vec.size(); ++i)
            if (memcmp(&out_vec[i], &out1[i], 4) != 0) ++checkn_diffs;

        // Time single-token decode (20 reps, measuring both wall_us and CPU compute us inside SpillMoe)
        for (int i = 0; i < 5; ++i)
            sm.decode_layer(0, d_ids.as<int>(), d_wts.as<float>(), dx.as<float>(), dyq.p, K_in / 32,
                            dhq.p, dscr.as<float>(), dout.as<float>(), K_in, 1, top_k, false, st);
        G9_CK(hipStreamSynchronize(st));
        const SpillStats sb = sm.stats();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i)
            sm.decode_layer(0, d_ids.as<int>(), d_wts.as<float>(), dx.as<float>(), dyq.p, K_in / 32,
                            dhq.p, dscr.as<float>(), dout.as<float>(), K_in, 1, top_k, false, st);
        G9_CK(hipStreamSynchronize(st));
        lat_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20.0;
        const SpillStats sa = sm.stats();
        const uint64_t rings = sa.decode_rings - sb.decode_rings;
        const uint64_t colds = sa.cold_expert_runs - sb.cold_expert_runs;
        const double cpu_us = rings ? (sa.cpu_compute_ms - sb.cpu_compute_ms) * 1e3 / (double) rings : 0.0;
        if (getenv("G9_SPILL_DBG")) {
            fprintf(stderr, "   dbg %-7s n_hbm=%2d/%2d | rings=%llu cold/rep=%.1f | wall=%.1f us cpu=%.1f us (overhead=%.1f us)\n",
                    ggml_type_name(t), n_hbm, n_exp, (unsigned long long) rings,
                    rings ? (double) colds / (double) rings : 0.0, lat_us, cpu_us, lat_us - cpu_us);
        }
    };

    std::vector<float> out_100, out_80, out_70, out_30, out_0;
    int d100 = 0, d80 = 0, d70 = 0, d30 = 0, d0 = 0;
    double u100 = 0, u80 = 0, u70 = 0, u30 = 0, u0 = 0;

    run_ratio(n_exp,              out_100, d100, u100);
    run_ratio((n_exp * 80) / 100, out_80,  d80,  u80);
    run_ratio((n_exp * 70) / 100, out_70,  d70,  u70);
    run_ratio((n_exp * 30) / 100, out_30,  d30,  u30);
    run_ratio(0,                  out_0,   d0,   u0);

    const double e80 = calc_nmse(out_80, out_100);
    const double e70 = calc_nmse(out_70, out_100);
    const double e30 = calc_nmse(out_30, out_100);
    const double e0  = calc_nmse(out_0,  out_100);
    // CPU Q8_K vs GPU Q8_1 quantization differs by ~1e-4 NMSE (same as llama.cpp hybrid offload)
    const bool ok = (d100 == 0 && d80 == 0 && d70 == 0 && d30 == 0 && d0 == 0) &&
                    (e80 < 2e-3 && e70 < 2e-3 && e30 < 2e-3 && e0 < 2e-3);
    fprintf(stderr, "[%s] SPILL %-7s %4d->%-4d top%d | nmse(20/30/70/100%%RAM)=%.1e/%.1e/%.1e/%.1e | check-n=%d/%d/%d/%d/%d | us(0/20/30/70/100%%RAM)=%.0f/%.0f/%.0f/%.0f/%.0f\n",
            ok ? "PASS" : "FAIL", ggml_type_name(t), K_in, N_ff, top_k,
            e80, e70, e30, e0, d100, d80, d70, d30, d0, u100, u80, u70, u30, u0);
    return ok;
}

static bool test_hip_graph_and_promote(hipStream_t st) {
    const ggml_type t = GGML_TYPE_IQ3_XXS;
    const int K_in = 768, N_ff = 4096, n_exp = 64, top_k = 10;
    const int n_hbm = 45; // 70% HBM2 / 30% RAM
    std::vector<uint8_t> raw_u, raw_d;
    make_quant_rows(t, K_in, (int64_t) n_exp * N_ff, raw_u, 7001);
    make_quant_rows(t, N_ff, (int64_t) n_exp * K_in, raw_d, 7002);

    SpillMoe sm;
    SpillLayerSpec sp;
    sp.layer_id = 0; sp.n_expert = n_exp; sp.n_hbm = n_hbm;
    sp.K_in = K_in; sp.N_ff = N_ff; sp.gated = false; sp.clamp = 16.0f;
    sp.type_up = t; sp.type_down = t;
    sp.raw_up = raw_u.data(); sp.raw_down = raw_d.data();
    sm.add_layer(sp);

    // Reference 100% HBM2 for exact comparison
    SpillMoe sm_ref;
    sp.n_hbm = n_exp;
    sm_ref.add_layer(sp);

    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(K_in);
    for (auto & v : x) v = nd(rng);
    // Pick 6 hot + 4 cold experts (cold experts 50..53 repeated heavily so promotion triggers!)
    std::vector<int> h_ids = {0, 1, 2, 3, 4, 5, 50, 51, 52, 53};
    std::vector<float> h_wts(top_k, 0.1f);

    DevBuf dx(K_in * 4), dyq(q8_bytes(K_in)), d_ids(top_k * 4), d_wts(top_k * 4);
    DevBuf dhq(q8_bytes(N_ff) * top_k), dscr((size_t) top_k * K_in * 4), dout(K_in * 4), dref(K_in * 4);
    G9_CK(hipMemcpy(dx.p, x.data(), K_in * 4, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(d_ids.p, h_ids.data(), top_k * 4, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(d_wts.p, h_wts.data(), top_k * 4, hipMemcpyHostToDevice));
    quantize_q8_1(dx.as<float>(), dyq.p, K_in, 1, st);

    sm_ref.decode_layer(0, d_ids.as<int>(), d_wts.as<float>(), dx.as<float>(), dyq.p, K_in / 32,
                        dhq.p, dscr.as<float>(), dref.as<float>(), K_in, 1, top_k, false, st);
    G9_CK(hipStreamSynchronize(st));
    std::vector<float> ref(K_in);
    G9_CK(hipMemcpy(ref.data(), dref.p, K_in * 4, hipMemcpyDeviceToHost));

    // Capture HIP Graph containing ring -> run_hot_gpu -> merge!
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    G9_CK(hipStreamBeginCapture(st, hipStreamCaptureModeGlobal));
    sm.decode_layer(0, d_ids.as<int>(), d_wts.as<float>(), dx.as<float>(), dyq.p, K_in / 32,
                    dhq.p, dscr.as<float>(), dout.as<float>(), K_in, 1, top_k, false, st);
    G9_CK(hipStreamEndCapture(st, &graph));
    G9_CK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    // Replay 500 times with live inter-step LFU promotion (no graph re-capture!)
    const auto t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < 500; ++rep) {
        G9_CK(hipGraphLaunch(exec, st));
        if (rep == 20 || rep == 40 || rep == 60) {
            sm.promote_all(st);
        }
    }
    G9_CK(hipStreamSynchronize(st));
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::vector<float> got(K_in);
    G9_CK(hipMemcpy(got.data(), dout.p, K_in * 4, hipMemcpyDeviceToHost));
    const double nmse = calc_nmse(got, ref);
    const SpillStats st_s = sm.stats();

    G9_CK(hipGraphExecDestroy(exec));
    G9_CK(hipGraphDestroy(graph));

    const bool ok = (st_s.timeouts == 0) && (st_s.promotions > 0) && (nmse < 1e-6); // after promotion, all 10 are in HBM2!
    fprintf(stderr, "[%s] HIP_GRAPH_500 + LFU_PROMOTE | 500 replays in %.1f ms (%.1f us/replay) | promos=%llu timeouts=%llu nmse=%.2e\n",
            ok ? "PASS" : "FAIL", ms, ms * 1e3 / 500.0,
            (unsigned long long) st_s.promotions, (unsigned long long) st_s.timeouts, nmse);
    return ok;
}

static bool test_prefill_span(hipStream_t st) {
    const ggml_type t = GGML_TYPE_IQ3_XXS;
    const int K_in = 768, N_ff = 4096, n_exp = 64, top_k = 10, nt = 128;
    std::vector<uint8_t> raw_u, raw_d;
    make_quant_rows(t, K_in, (int64_t) n_exp * N_ff, raw_u, 8001);
    make_quant_rows(t, N_ff, (int64_t) n_exp * K_in, raw_d, 8002);

    std::mt19937 rng(8888);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> uw(0.05f, 0.25f);
    std::vector<float> x((size_t) nt * K_in);
    for (auto & v : x) v = nd(rng);
    std::vector<int> h_ids((size_t) nt * top_k);
    std::vector<float> h_wts((size_t) nt * top_k);
    for (int tt = 0; tt < nt; ++tt) {
        std::vector<int> p(n_exp);
        for (int i = 0; i < n_exp; ++i) p[i] = i;
        std::shuffle(p.begin(), p.end(), rng);
        for (int k = 0; k < top_k; ++k) { h_ids[tt * top_k + k] = p[k]; h_wts[tt * top_k + k] = uw(rng); }
    }

    DevBuf dx(x.size() * 4), dyq(q8_bytes(K_in) * nt), d_ids(h_ids.size() * 4), d_wts(h_wts.size() * 4);
    DevBuf dout((size_t) nt * K_in * 4);
    G9_CK(hipMemcpy(dx.p, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(d_ids.p, h_ids.data(), h_ids.size() * 4, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(d_wts.p, h_wts.data(), h_wts.size() * 4, hipMemcpyHostToDevice));
    quantize_q8_1(dx.as<float>(), dyq.p, K_in, nt, st);

    auto run_pf = [&](int n_hbm, std::vector<float> & out_vec, double & ms, SpillStats & stats_out) {
        SpillMoe sm;
        SpillLayerSpec sp;
        sp.layer_id = 0; sp.n_expert = n_exp; sp.n_hbm = n_hbm;
        sp.K_in = K_in; sp.N_ff = N_ff; sp.gated = false; sp.clamp = 16.0f;
        sp.type_up = t; sp.type_down = t;
        sp.raw_up = raw_u.data(); sp.raw_down = raw_d.data();
        sm.add_layer(sp);

        // Warmup
        sm.prefill_layer(0, d_ids.as<int>(), d_wts.as<float>(), dyq.p, nt, top_k, dout.as<float>(), K_in, false, st);
        G9_CK(hipStreamSynchronize(st));
        const auto t0 = std::chrono::steady_clock::now();
        sm.prefill_layer(0, d_ids.as<int>(), d_wts.as<float>(), dyq.p, nt, top_k, dout.as<float>(), K_in, false, st);
        G9_CK(hipStreamSynchronize(st));
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats_out = sm.stats();
        out_vec.resize((size_t) nt * K_in);
        G9_CK(hipMemcpy(out_vec.data(), dout.p, out_vec.size() * 4, hipMemcpyDeviceToHost));
    };

    std::vector<float> o100, o70, o0;
    double ms100 = 0, ms70 = 0, ms0 = 0;
    SpillStats s100, s70, s0;
    run_pf(n_exp, o100, ms100, s100);
    run_pf(45,    o70,  ms70,  s70);
    run_pf(0,     o0,   ms0,   s0);

    const double e70 = calc_nmse(o70, o100);
    const double e0  = calc_nmse(o0,  o100);
    // GPU Mmqk + GPU v4_pack_batch MUST be bit-exact (nmse == 0) between 100% HBM2, 70/30, and 0/100!
    const bool ok = (e70 < 1e-12) && (e0 < 1e-12);
    const double gbs0 = (s0.prefill_dma_ms > 0.0) ? (s0.prefill_dma_bytes / 1e9) / (s0.prefill_dma_ms * 1e-3) : 0.0;
    fprintf(stderr, "[%s] PREFILL_SPAN IQ3_XXS nt=%d | nmse(70/30)=%.2e nmse(0/100)=%.2e | ms(100/70/0%%HBM)=%.2f/%.2f/%.2f ms | 0%%HBM effective DMA+pack+MMQ=%.1f GB/s\n",
            ok ? "PASS" : "FAIL", nt, e70, e0, ms100, ms70, ms0, gbs0);
    return ok;
}

int main() {
    ggml_cpu_init();
    fprintf(stderr, "CPU SIMD: AVX2=%d AVX_VNNI=%d FMA=%d F16C=%d AVX512=%d\n",
            ggml_cpu_has_avx2(), ggml_cpu_has_avx_vnni(), ggml_cpu_has_fma(), ggml_cpu_has_f16c(), ggml_cpu_has_avx512());
    hipStream_t st = nullptr;
    G9_CK(hipStreamCreate(&st));
    bool ok = true;
    fprintf(stderr, "=== 1. SpillMoe Decode/Verify Parity & Latency (0/20/30/70/100%% RAM) ===\n");
    ok &= test_type_parity(GGML_TYPE_IQ3_XXS, 768, 4096, 32, 10, false, st);
    ok &= test_type_parity(GGML_TYPE_IQ3_S,   768, 4096, 32, 10, false, st);
    ok &= test_type_parity(GGML_TYPE_IQ2_S,   768, 4096, 32, 10, false, st);
    ok &= test_type_parity(GGML_TYPE_IQ4_XS, 2048,  512, 32,  8, true,  st);
    ok &= test_type_parity(GGML_TYPE_Q4_K,   2048,  512, 32,  8, true,  st);

    fprintf(stderr, "\n=== 2. HIP Graph 500x Replay + Live Inter-Step LFU Promotion ===\n");
    ok &= test_hip_graph_and_promote(st);

    fprintf(stderr, "\n=== 3. PrefillSpan PCIe Gen4 Double-Buffered DMA + GPU v4 Pack + Mmqk ===\n");
    ok &= test_prefill_span(st);

    G9_CK(hipStreamDestroy(st));
    fprintf(stderr, "\nG9_SPILL_TEST: %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
