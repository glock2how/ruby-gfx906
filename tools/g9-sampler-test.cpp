// g9-sampler-test (CPU, no model): verifies BOTH PR #64's CPU sample_top AND our GPU-penalty path
// (pen_table + exact IEEE-754 penalty + full-row softmax Z + sample_topk_gpu) against Sampler::sample on full rows.
#include "text.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <numeric>
#include <random>
using namespace g9;

// Exact same IEEE-754 penalty formula as k_pen_apply and llama_sampler_penalties_apply
static void apply_pen_sim(std::vector<float> & lg, const std::vector<int32_t> & ids,
                          const int32_t * cnts, const SamplerParams & p) {
    for (size_t i = 0; i < ids.size(); ++i) {
        const int c = cnts[i];
        if (c > 0) {
            float x = lg[ids[i]];
            x = x <= 0.0f ? x * p.rep_pen : x / p.rep_pen;
            x -= float(c) * p.freq_pen + p.pres_pen;
            lg[ids[i]] = x;
        }
    }
}

// a cycle of 4 rows with one list of extra ids (the window at its start and the drafts), while tokens leave the window;
// verifies BOTH sample_top (PR #64) AND pen_table + sample_topk_gpu (GPU path) across multi-row eviction!
static bool cycle(int window) {
    constexpr int V = 96;
    SamplerParams p; p.temp = 0; p.pres_pen = -2; p.pen_last_n = window;
    Sampler full(p, V), fast(p, V), gpu(p, V);
    for (int i = 0; i < 65; ++i) { full.accept(84 + i % 3); fast.accept(84 + i % 3); gpu.accept(84 + i % 3); }
    const int32_t d[] = {80, 80, 81};
    std::vector<int32_t> xi, pids, pcnts;
    const int K = fast.topk_try(4);
    bool need_z = false;
    const int Kg = gpu.topk_gpu_pen(4, need_z);
    if (!fast.pen_ids(d, 3, 2048, xi) || K < 2) return false;
    if (!gpu.pen_table(d, 4, 2048, V, pids, pcnts) || Kg != 1 || need_z) return false;
    const size_t np = pids.size();
    for (int r = 0; r <= 3; ++r) {
        std::vector<float> lg(V, -4.f), vals(K, 0.f), xv;
        std::vector<int32_t> ids(K);
        std::iota(ids.begin(), ids.end(), 0);
        if (r < 3) ids[0] = d[r];
        vals[0] = r < 3 ? 5.f : 1.f;
        for (int i = 0; i < K; ++i) lg[ids[i]] = vals[i];
        if (r == 3) lg[81] = 0.f;
        for (int32_t t : xi) xv.push_back(lg[t]);
        const int32_t y_ref = full.sample(lg.data());
        int32_t y_fast = -1, y_gpu = -1;
        if (!fast.sample_top(ids.data(), vals.data(), K, xi.data(), xv.data(), (int) xi.size(), y_fast) ||
            y_fast != y_ref || y_fast != (r < 3 ? d[r] : window ? 81 : 0)) return false;
        // Simulate GPU in-place penalty for row r + exact top-1
        std::vector<float> plg = lg;
        if (np > 0) apply_pen_sim(plg, pids, &pcnts[r * np], p);
        int32_t best_i = 0;
        for (int i = 1; i < V; ++i) if (plg[i] > plg[best_i]) best_i = i;
        const float best_v = plg[best_i];
        if (!gpu.sample_topk_gpu(&best_i, &best_v, 1, 0.f, y_gpu) || y_gpu != y_ref) return false;
        full.accept(y_ref); fast.accept(y_ref); gpu.accept(y_ref);
    }
    return true;
}

int main(int argc, char ** argv) {   // [part parts]: every parts-th case, to run the parts side by side
    const int part = argc > 2 ? atoi(argv[1]) : 0, parts = argc > 2 ? atoi(argv[2]) : 1;
    int nth = 0;
    std::mt19937_64 rng(22);
    auto uni = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };
    struct P { const char * name; float temp; int k; float top_p, min_p, rep, freq, pres; int last; bool fast; bool gpu_fast; } sets[] = {
        {"qwen4 preset", .7f, 20, .8f, 0, 1, 0, 1.5f, 64, true, true},
        {"greedy presence", 0, 20, .95f, 0, 1, 0, 1.5f, 64, true, true},
        {"greedy repeat", 0, 0, 1, 0, 1.1f, 0, 0, 64, true, true},
        {"repeat 1.3 whole reply", .8f, 40, .95f, .05f, 1.3f, 0, 0, -1, true, true},
        {"frequency", 1, 20, .95f, 0, 1, .7f, 0, 256, true, true},
        {"all three", .6f, 48, .9f, 0, 1.2f, .5f, .5f, 128, true, true},
        {"presence 2", 1.5f, 1, 1, 0, 1, 0, 2, 64, true, true},
        {"negative presence", .7f, 20, .8f, 0, 1, 0, -1, 64, true, true},
        {"negative, greedy", 0, 0, 1, 0, 1, -.4f, -1.5f, 64, true, true},
        {"negative, whole reply", .7f, 20, .8f, 0, 1, -.1f, -.5f, -1, true, true},
        {"both signs", .8f, 40, .9f, 0, 1.2f, -.3f, .5f, 32, true, true},
        {"repeat 0.9", .7f, 20, .8f, 0, .9f, 0, 0, 64, true, true},
        {"top_k 0 + top_p", .7f, 0, .8f, 0, 1, 0, 1, 64, false, true},
        {"top_k 49 + top_p", .7f, 49, .8f, 0, 1, 0, 1, 64, false, true},
        {"top_k 64 + top_p", .7f, 64, .85f, 0, 1.1f, .2f, 1.0f, 64, false, true},
        {"top_k 0 + min_p only", .8f, 0, 1.0f, .05f, 1, 0, 1.5f, 64, false, true},
        {"top_k 0 no-pen top_p", .7f, 0, .9f, 0, 1, 0, 0, 64, false, true},
    };
    int bad = 0;
    for (int w : {0, 1, 3, 64, -1}) if (!cycle(w)) { printf("FAIL a cycle, repeat_last_n %d\n", w); ++bad; }
    for (const auto & s : sets) for (int rows : {1, 4, 8}) for (int shape = 0; shape < 3; ++shape) {
        if (nth++ % parts != part) continue;
        rng.seed(22 + nth);
        const int V = shape == 2 ? 248320 : 6000, N = shape == 2 ? 60 : 400;
        SamplerParams p; p.temp = s.temp; p.top_k = s.k; p.top_p = s.top_p; p.min_p = s.min_p; p.seed = 7;
        p.rep_pen = s.rep; p.freq_pen = s.freq; p.pres_pen = s.pres; p.pen_last_n = s.last;
        Sampler a(p, V), b(p, V), g(p, V);
        a.begin_reply(); b.begin_reply(); g.begin_reply();
        const int K = b.topk_try(rows);
        bool need_z = false;
        const int Kg = g.topk_gpu_pen(rows, need_z);
        if ((K > 0) != s.fast || K > 64 || (K && K * rows > 512)) { printf("FAIL %s: topk_try(%d) = %d\n", s.name, rows, K); ++bad; continue; }
        if ((Kg > 0) != s.gpu_fast || Kg > 64 || (Kg && Kg * rows > 512)) { printf("FAIL %s: topk_gpu_pen(%d) = %d\n", s.name, rows, Kg); ++bad; continue; }
        std::vector<float> lg(V), plg(V);
        std::vector<int32_t> id(V), ids(64), hist, xi, pids, pcnts;
        std::vector<float> vals(64), xv;
        long full_cpu = 0, full_gpu = 0;
        int diff_cpu = 0, diff_gpu = 0;
        for (int n = 0; n < N; ++n) {
            // shape 0: synthetic ties; shape 1: realistic continuous peaky LLM logits; shape 2: full 248320 vocab peaky
            for (auto & x : lg) x = (float) (shape == 0 ? (uni(-1, 1) * 4 - 6) : (uni(-1, 1) * 3 - 14));
            const int top = shape == 0 ? (1 + (int) uni(0, 90)) : (4 + (int) uni(0, 24));
            for (int i = 0; i < top; ++i) {
                const int t = !hist.empty() && uni(0, 1) < .6 ? hist[(size_t) uni(0, (double) hist.size())] : (int) uni(0, V);
                lg[t] = (float) (shape == 0 && uni(0, 1) < .3 ? std::floor(uni(-3, 9)) : uni(-2, 10));
            }
            const int32_t ta = a.sample(lg.data());
            // 1. PR #64 CPU shortcut
            int32_t tb;
            bool ok = false;
            if (K) {
                std::iota(id.begin(), id.end(), 0);
                std::partial_sort(id.begin(), id.begin() + K, id.end(), [&](int x, int y) { return lg[x] != lg[y] ? lg[x] > lg[y] : x < y; });
                for (int i = 0; i < K; ++i) { ids[i] = id[i]; vals[i] = lg[id[i]]; }
                const int32_t next[3] = {(int) uni(0, V), ids[0], ids[0]};
                ok = b.pen_ids(next, 3, 2048, xi);
                xv.clear();
                for (int32_t t : xi) xv.push_back(lg[t]);
                ok = ok && b.sample_top(ids.data(), vals.data(), K, xi.data(), xv.data(), (int) xi.size(), tb);
            }
            if (!ok) { tb = b.sample(lg.data()); ++full_cpu; }
            if (ta != tb) ++diff_cpu;

            // 2. Our GPU-penalty + exact Z shortcut
            int32_t tg;
            bool okg = false;
            if (Kg && g.pen_table(nullptr, 1, 2048, V, pids, pcnts)) {
                plg = lg;
                if (!pids.empty()) apply_pen_sim(plg, pids, pcnts.data(), p);
                std::iota(id.begin(), id.end(), 0);
                std::partial_sort(id.begin(), id.begin() + Kg, id.end(), [&](int x, int y) { return plg[x] != plg[y] ? plg[x] > plg[y] : x < y; });
                for (int i = 0; i < Kg; ++i) { ids[i] = id[i]; vals[i] = plg[id[i]]; }
                float zf = 0.f;
                if (need_z) {
                    const float M = vals[0];
                    double z = 0.0;
                    for (int i = 0; i < V; ++i) z += (double) std::exp(plg[i] - M);
                    zf = (float) z;
                }
                okg = g.sample_topk_gpu(ids.data(), vals.data(), Kg, zf, tg);
            }
            if (!okg) { tg = g.sample(lg.data()); ++full_gpu; }
            if (ta != tg) ++diff_gpu;

            a.accept(ta); b.accept(ta); g.accept(ta); hist.push_back(ta);
        }
        if (diff_cpu || diff_gpu) ++bad;
        if (rows == 4)
            printf("%s %-24s sh=%d V %6d | PR64: K=%2d diff=%d full=%5.1f%% | GPUv2: K=%2d diff=%d full=%5.1f%%\n",
                   (diff_cpu || diff_gpu) ? "FAIL" : "ok  ", s.name, shape, V,
                   K, diff_cpu, 100.0 * full_cpu / N, Kg, diff_gpu, 100.0 * full_gpu / N);
    }
    printf("%s\n", bad ? "FAIL" : "PASS");
    return bad != 0;
}
