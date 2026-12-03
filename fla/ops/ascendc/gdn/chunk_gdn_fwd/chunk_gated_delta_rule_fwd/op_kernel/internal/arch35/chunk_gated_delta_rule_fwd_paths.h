/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#ifndef GDN_CHUNK_GATED_DELTA_RULE_FWD_PATHS_H
#define GDN_CHUNK_GATED_DELTA_RULE_FWD_PATHS_H

#include "chunk_64_sparse/sparse_common.h"

namespace GDN {

__attribute__((noinline)) __aicore__ void RunSparseKey64(
    const GdnChunk64Sparse::PhaseArgs &args, GM_ADDR tiling);

__attribute__((noinline)) __aicore__ void RunChunk32Kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR raw_g, GM_ADDR a_storage,
    GM_ADDR initial_state, GM_ADDR cu_seqlens,
    GM_ADDR o, GM_ADDR final_state, GM_ADDR g_cumsum_bth, GM_ADDR A,
    GM_ADDR q_hat, GM_ADDR k_hat, GM_ADDR q_rstd, GM_ADDR k_rstd,
    GM_ADDR h, GM_ADDR beta_eff, GM_ADDR tiling);

} // namespace GDN

#endif
