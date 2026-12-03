/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#include "chunk_gated_delta_rule_fwd_paths.h"
#include "chunk_gated_delta_rule_fwd_chunk32/chunk_gated_delta_rule_fwd_32.h"

namespace GDN {

__attribute__((noinline)) __aicore__ void RunChunk32Kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR raw_g, GM_ADDR a_storage,
    GM_ADDR initial_state, GM_ADDR cu_seqlens,
    GM_ADDR o, GM_ADDR final_state, GM_ADDR g_cumsum_bth, GM_ADDR A,
    GM_ADDR q_hat, GM_ADDR k_hat, GM_ADDR q_rstd, GM_ADDR k_rstd,
    GM_ADDR h, GM_ADDR beta_eff, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(ChunkGatedDeltaRuleFwd32TilingData, chunk32Tiling, tiling);
    const bool fastInfer = chunk32Tiling.stateVFirst == 0 && chunk32Tiling.allowNegEigval == 0 &&
                           (chunk32Tiling.seqNum & 0xf0000000u) == 0;
    if (fastInfer) {
        GdnFwd32::Kernel<true> op;
        op.Init(q, k, v, raw_g, a_storage, initial_state, cu_seqlens,
                o, final_state, g_cumsum_bth, A, q_hat, k_hat, q_rstd, k_rstd, h, beta_eff,
                chunk32Tiling);
        op.Process();
    } else {
        GdnFwd32::Kernel<false> op;
        op.Init(q, k, v, raw_g, a_storage, initial_state, cu_seqlens,
                o, final_state, g_cumsum_bth, A, q_hat, k_hat, q_rstd, k_rstd, h, beta_eff,
                chunk32Tiling);
        op.Process();
    }
}

} // namespace GDN
