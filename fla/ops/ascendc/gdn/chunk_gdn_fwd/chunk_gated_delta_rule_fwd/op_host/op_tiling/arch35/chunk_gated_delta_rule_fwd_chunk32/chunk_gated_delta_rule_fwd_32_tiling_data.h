#ifndef CHUNK_GATED_DELTA_RULE_FWD_32_TILING_DATA_H
#define CHUNK_GATED_DELTA_RULE_FWD_32_TILING_DATA_H

#include <cstdint>

// Stream stores K, QExp, W, T and APrime for up to 16 chunks per chain.
namespace GdnFwd32 {
constexpr uint32_t kStreamRingChunks = 16U;
constexpr uint32_t kStreamNormTiles = 3U;
static_assert((kStreamRingChunks & (kStreamRingChunks - 1U)) == 0U);
} // namespace GdnFwd32

struct ChunkGatedDeltaRuleFwd32TilingData {
    uint32_t B;
    uint32_t HV;
    uint32_t HK;
    uint32_t T;
    uint32_t hasInitial;
    float scale;
    uint32_t coreNum;
    // 0: one sequence per batch row. Otherwise B is 1 and T is packed by cu_seqlens.
    uint32_t seqNum;
    // 1: initial_state is FP32 and enters the recurrence unchanged.
    uint32_t initialFp32;
    // 1: final_state is FP32. That is the absent-initial case and the FP32-initial case.
    // A BF16 initial writes a BF16 final. The on-chip recurrence stays FP32 either way.
    uint32_t finalFp32;
    // 1: GM initial/final state is physical [V,K], including exported H. Sparse
    // converts at the GM boundary and keeps its recurrence in [K,V].
    uint32_t stateVFirst;
    // 1: beta_eff = 2 * sigmoid(beta). 0 keeps sigmoid(beta).
    uint32_t allowNegEigval;
    // 1: write q_hat, k_hat and both rstd. 0 is the inference launch.
    uint32_t isOutL2norm;
    // Flattened (sequence, value head) tasks. Sparse pairs start at regularTasks.
    uint32_t regularTasks;
    uint32_t sparseTasks;
    uint32_t totalChunks;
    uint32_t maxChunks;
};

#endif
