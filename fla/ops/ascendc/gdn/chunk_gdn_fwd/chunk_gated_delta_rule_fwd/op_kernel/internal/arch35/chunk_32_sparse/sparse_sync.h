/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */

// Mode-0 generation credits and Consumer both-AIV mode-4 helpers.
#ifndef GDN_CHUNK32_SPARSE_SYNC_H
#define GDN_CHUNK32_SPARSE_SYNC_H

#include "sparse_memory.h"

namespace GdnFwd32 {
using namespace AscendC;

// Implementation fragment: include through ../chunk_gated_delta_rule_fwd_chunk32/chunk_gated_delta_rule_fwd_32.h.

template <bool kFastInfer>
template <pipe_t Pipe>
__aicore__ inline void Kernel<kFastInfer>::SetMode0(uint16_t id)
{
    CrossCoreSetFlag<0x0, Pipe>(id);
}

template <bool kFastInfer>
template <pipe_t Pipe>
__aicore__ inline void Kernel<kFastInfer>::WaitMode0(uint16_t id)
{
    CrossCoreWaitFlag<0x0, Pipe>(id);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::SetPipeNormalized(uint32_t pair, bool isK)
{
    SetMode0<PIPE_MTE3>(isK ? kPipeKFlags[pair & 1U] : kPipeQFlags[pair & 1U]);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::SetPipeT(uint32_t pair)
{
    SetMode0<PIPE_MTE2>(kPipeTFlags[pair & 1U]);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::SetPipeAttn(uint32_t pair)
{
    SetMode0<PIPE_FIX>(kPipeAttnFlags[pair & 1U]);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::WaitPipeNormalizedCredit(uint32_t pair, bool isK)
{
    if (pair >= 2U) {
        const uint32_t previous = pair - 2U;
        WaitMode0<PIPE_MTE3>(isK ? kPipeKFlags[previous & 1U] : kPipeQFlags[previous & 1U]);
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::WaitPipeTCredit(uint32_t pair)
{
    if (pair >= 2U) {
        WaitMode0<PIPE_MTE2>(kPipeTFlags[(pair - 2U) & 1U]);
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::WaitPipeAttnCredit(uint32_t pair)
{
    if (pair >= 2U) {
        WaitMode0<PIPE_FIX>(kPipeAttnFlags[(pair - 2U) & 1U]);
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::PrimePipeNormalized()
{
    SetMode0<PIPE_MTE2>(kPipeKFlags[0]);
    SetMode0<PIPE_MTE2>(kPipeQFlags[0]);
    if (GlobalPairs() >= 2U) {
        SetMode0<PIPE_MTE2>(kPipeKFlags[1]);
        SetMode0<PIPE_MTE2>(kPipeQFlags[1]);
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::JoinPipeNormalized(uint32_t pair, bool isK)
{
    const uint16_t id = isK ? kPipeKFlags[pair & 1U] : kPipeQFlags[pair & 1U];
    WaitMode0<PIPE_MTE2>(id);
    if (pair + 2U < GlobalPairs()) {
        SetMode0<PIPE_MTE2>(id);
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::PrimePipeTA()
{
    SetMode0<PIPE_MTE2>(kPipeTFlags[0]);
    SetMode0<PIPE_MTE2>(kPipeAttnFlags[0]);
    if (GlobalPairs() >= 2U) {
        SetMode0<PIPE_MTE2>(kPipeTFlags[1]);
        SetMode0<PIPE_MTE2>(kPipeAttnFlags[1]);
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::JoinPipeT(uint32_t pair)
{
    WaitMode0<PIPE_MTE2>(kPipeTFlags[pair & 1U]);
    if (pair + 2U < GlobalPairs()) {
        SetMode0<PIPE_MTE2>(kPipeTFlags[pair & 1U]);
    }
}

template <bool kFastInfer>
template <pipe_t Pipe>
__aicore__ inline void Kernel<kFastInfer>::JoinPipeAttn(uint32_t pair)
{
    WaitMode0<Pipe>(kPipeAttnFlags[pair & 1U]);
    if (pair + 2U < GlobalPairs()) {
        SetMode0<Pipe>(kPipeAttnFlags[pair & 1U]);
    }
}

// chunk64 AicWaitBoth / AicPublishToBoth for the Consumer's identical
// half-row AIVs.
template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::WaitBothAiv(uint16_t flag)
{
    CrossCoreWaitFlag<0x4, PIPE_MTE1>(flag);
    CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(flag + kAiv1));
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::PublishBothAiv(uint16_t flag)
{
    CrossCoreSetFlag<0x4, PIPE_FIX>(flag);
    CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(flag + kAiv1));
}

}  // namespace GdnFwd32

#endif  // GDN_CHUNK32_SPARSE_SYNC_H
