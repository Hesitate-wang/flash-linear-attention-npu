/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#include "chunk_gated_delta_rule_fwd_paths.h"
#include "chunk_64_sparse/sparse_pipeline.h"

namespace GDN {

__attribute__((noinline)) __aicore__ void RunSparseKey64(
    const GdnChunk64Sparse::PhaseArgs &args, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(GdnChunk64Sparse::FusedTilingData, fusedTiling, tiling);
    GdnChunk64Sparse::RunSparsePipeline(args, fusedTiling);
}

} // namespace GDN
