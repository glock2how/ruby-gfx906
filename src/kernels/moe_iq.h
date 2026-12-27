// Fused slot-table-aware MoE decode/verify kernels for IQ3/IQ2 (and K-quant / IQ4_XS / Q8_0 / MXFP4).
// Works directly on raw v4 layout (G9_R4=0, 0% VRAM expansion), supports optional slot_table[e] indirection
// (slot < 0 skips cold CPU experts for SpillMoe), and is 100% HIP-Graph safe (fixed pointers, no host sync).
#pragma once
#include <hip/hip_runtime.h>
#include "mv.h"

namespace g9 {

enum MoeAct : int {
    MOE_ACT_NONE      = 0,  // fp32 out (and optionally q8_1 if hq_out != nullptr)
    MOE_ACT_RELU2_Q8  = 1,  // h = relu(up)^2; if clamp > 0: clamp * tanh(h / clamp) -> block_q8_1
    MOE_ACT_SWIGLU_Q8 = 2,  // h = silu(gate) * up -> block_q8_1
};

// Fixed-size device struct (~5.1 KiB) for HIP-Graph-safe multi-column MoE expert grouping (nt <= 8, top_k <= 16).
// Groups cap at 4 columns (experts hit by 5..8 tokens split into 2 groups of <= 4) so grouped kernels keep SCR=0 & <=64 VGPRs!
constexpr int MIQ_DEDUP_MAX_G = 128;
constexpr int MIQ_DEDUP_MAX_C = 4;
struct MoeIqDedup {
    int32_t n_grp;                                   // unique hot expert groups (<= nt * top_k)
    int32_t slot[MIQ_DEDUP_MAX_G];                   // HBM2 slot index (>= 0)
    int32_t cnt[MIQ_DEDUP_MAX_G];                    // active columns sharing this expert (1..4)
    uint32_t z_pack[MIQ_DEDUP_MAX_G];                // 4 x uint8 z = t * top_k + k packed into 1 SGPR
    uint32_t t_pack[MIQ_DEDUP_MAX_G];                // 4 x uint8 token index t packed into 1 SGPR
};

bool moe_iq_supported(ggml_type t);

// Group hot experts (slot >= 0) shared across tokens in a multi-token verify batch (nt >= 2, nt * top_k <= 128).
// 100% HIP-Graph safe (fixed pointers, < 1 us on GPU).
void moe_iq_dedup(const int * slot_table, const int * ids, int nt, int top_k,
                  MoeIqDedup * dedup_dev, hipStream_t s);

// Fused MoE up (or gate+up) + activation + direct q8_1 quantization.
//   ids[nt * top_k]: expert id per (token, slot)
//   slot_table: optional device array [n_expert] mapping expert id -> HBM2 slot (< 0 means cold on CPU -> skip)
//   y_q8: [nt][y_stride_blocks] block_q8_1 inputs
//   hq_out: [nt * top_k][N / 32] block_q8_1 outputs (required for RELU2_Q8 / SWIGLU_Q8; optional for NONE)
//   f_out: [nt * top_k][N] fp32 outputs (used when act == MOE_ACT_NONE)
//   W_gate: required when act == MOE_ACT_SWIGLU_Q8 (same type & v4 layout as W_up), nullptr otherwise.
//   dedup: optional precomputed MoeIqDedup (for nt >= 2) to read each shared expert once across tokens (bit-exact to nt=1).
bool moe_iq_up_act(const DevMat & W_up, const DevMat * W_gate,
                   const int * slot_table, const int * ids, int nt, int top_k,
                   const void * y_q8, int64_t y_stride_blocks,
                   void * hq_out, float * f_out,
                   MoeAct act, float clamp, hipStream_t s,
                   const MoeIqDedup * dedup = nullptr);

// Fused MoE down + weighted sum across hot experts (slot < 0 skipped on GPU).
//   scratch: optional device buffer of at least nt * top_k * N floats. When provided and (n_rg < 28 || nsb > 2 || top_k > 12),
//            uses 2-step high-occupancy split-K part + L2-hot reduce (saturates all 60 CUs on NemoChonk N=768).
//            When nullptr (or small-K high-n_rg shapes like Qwen4), runs single-launch fused kernel with 0 scratch.
//   dedup: optional precomputed MoeIqDedup (for nt >= 2 with scratch) to read each shared expert once across tokens.
bool moe_iq_down_w(const DevMat & W_down,
                   const int * slot_table, const int * ids, const float * wts, int nt, int top_k,
                   const void * hq_in, int64_t hq_stride_blocks,
                   float * out, int64_t out_stride,
                   float * scratch, bool add_to_out, hipStream_t s,
                   const MoeIqDedup * dedup = nullptr);

} // namespace g9
