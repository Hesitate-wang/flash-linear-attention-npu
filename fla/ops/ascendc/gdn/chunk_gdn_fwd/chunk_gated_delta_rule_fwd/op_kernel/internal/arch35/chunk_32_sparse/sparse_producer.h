/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */

// Parity-owned normalization, gate ratios, inverse, T/APrime and Producer scheduling.
#ifndef GDN_CHUNK32_SPARSE_PRODUCER_H
#define GDN_CHUNK32_SPARSE_PRODUCER_H

#include "sparse_sync.h"

namespace GdnFwd32 {
using namespace AscendC;

// Implementation fragment: include through ../chunk_gated_delta_rule_fwd_chunk32/chunk_gated_delta_rule_fwd_32.h.

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::PublishPipelineProducerNorm(LocalTensor<bfloat16_t> &nz,
                                                        LocalTensor<bfloat16_t> l1,
                                                        GlobalTensor<bfloat16_t> &gm,
                                                        uint32_t chunk, bool isK)
{
    const uint32_t pair = chunk >> 1U;
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    CopyPaddedNz32ToL1(l1, nz);
    CrossCoreSetFlag<0x4, PIPE_MTE3>(isK ? kFlagQk : kFlagQ);
    DataCopy(gm[RecordElem(chunk, kNz32Elems)], nz, kNz32Elems);
    WaitPipeNormalizedCredit(pair, isK);
    SetPipeNormalized(pair, isK);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::CompletePipelineNormalized(uint32_t first)
{
    uint32_t nextPair = 0;
    if (first < nChunk_) {
        const uint32_t last = first + ((nChunk_ - 1U - first) >> 1U) * 2U;
        nextPair = (last >> 1U) + 1U;
    }
    const uint32_t pairs = GlobalPairs();
    for (uint32_t pair = nextPair; pair < pairs; ++pair) {
        WaitPipeNormalizedCredit(pair, true);
        SetPipeNormalized(pair, true);
        WaitPipeNormalizedCredit(pair, false);
        SetPipeNormalized(pair, false);
    }
    if (pairs >= 2U) {
        WaitMode0<PIPE_MTE3>(kPipeKFlags[(pairs - 2U) & 1U]);
        WaitMode0<PIPE_MTE3>(kPipeQFlags[(pairs - 2U) & 1U]);
    }
    if (pairs >= 1U) {
        WaitMode0<PIPE_MTE3>(kPipeKFlags[(pairs - 1U) & 1U]);
        WaitMode0<PIPE_MTE3>(kPipeQFlags[(pairs - 1U) & 1U]);
    }
}

template <bool kFastInfer>
__aicore__ inline uint32_t Kernel<kFastInfer>::PipelinePairSlot(uint32_t chunk) const
{
    return (chunk >> 1U) & 1U;
}

template <bool kFastInfer>
__aicore__ inline uint32_t Kernel<kFastInfer>::PipelineGateSlot(uint32_t chunk) const
{
    return (chunk >> 1U) % 3U;
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::LoadPipelineProducerInputs(uint32_t chunk)
{
    const uint32_t slot = PipelinePairSlot(chunk);
    const uint32_t gateSlot = PipelineGateSlot(chunk);
    const int32_t eventBase = static_cast<int32_t>(slot * 3U);
    const int64_t qToken = qTokenBase_ + static_cast<int64_t>(chunk) * kBt;
    const int64_t vToken = vTokenBase_ + static_cast<int64_t>(chunk) * kBt;
    const uint32_t rows = ChunkRows(chunk);
    if (rows != static_cast<uint32_t>(kBt)) {
        Duplicate(pUbK_[slot], static_cast<bfloat16_t>(0), static_cast<uint32_t>(kBt * kDim));
        Duplicate(pUbQ_[slot], static_cast<bfloat16_t>(0), static_cast<uint32_t>(kBt * kDim));
        Duplicate(pUbG_[gateSlot], 0.f, static_cast<uint32_t>(kBt));
        Duplicate(pUbRawBeta_[gateSlot], static_cast<bfloat16_t>(0), static_cast<uint32_t>(kBt));
        SetFlag<HardEvent::V_MTE2>(5);
        WaitFlag<HardEvent::V_MTE2>(5);
    }
    CopyGmToUbRelaxed(pUbK_[slot], kGm_, qToken * kDim, rows * static_cast<uint32_t>(kDim));
    SetFlag<HardEvent::MTE2_V>(eventBase);
    CopyGmToUbRelaxed(pUbG_[gateSlot], gGm_, vToken, rows);
    CopyGmToUbRelaxed(pUbRawBeta_[gateSlot], betaGm_, vToken, rows);
    SetFlag<HardEvent::MTE2_V>(eventBase + 1);
    CopyGmToUbRelaxed(pUbQ_[slot], qGm_, qToken * kDim, rows * static_cast<uint32_t>(kDim));
    SetFlag<HardEvent::MTE2_V>(eventBase + 2);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::DrainPipelineProducerExport()
{
    SetFlag<HardEvent::MTE3_V>(7);
    WaitFlag<HardEvent::MTE3_V>(7);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::PreparePipelineProducerK(uint32_t chunk)
{
    const uint32_t slot = PipelinePairSlot(chunk);
    const uint32_t gateSlot = PipelineGateSlot(chunk);
    WaitFlag<HardEvent::MTE2_V>(static_cast<int32_t>(slot * 3U));
    if constexpr (kFastInfer) {
        Sparse::L2NormNzVF(pUbK_[slot], pUbKHat_[slot]);
    } else if (outL2_ != 0 && KeyOwner()) {
        Sparse::L2NormNzExportVF(pUbK_[slot], pUbKHat_[slot], pUbRstd_[gateSlot]);
    } else {
        Sparse::L2NormNzVF(pUbK_[slot], pUbKHat_[slot]);
    }
    PublishPipelineProducerNorm(pUbKHat_[slot], l1PipeK_[PipelineL1Index(chunk)], normKGm_, chunk, true);
    if constexpr (!kFastInfer) {
        if (outL2_ != 0 && KeyOwner()) {
            StoreHat(kHatGm_, kRstdGm_, pUbK_[slot], pUbRstd_[gateSlot], chunk);
            DrainPipelineProducerExport();
        }
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::PreparePipelineProducerGate(uint32_t chunk)
{
    const uint32_t slot = PipelinePairSlot(chunk);
    const uint32_t gateSlot = PipelineGateSlot(chunk);
    WaitFlag<HardEvent::MTE2_V>(static_cast<int32_t>(slot * 3U + 1U));
    if (allowNegEigval_ != 0) {
        Sparse::BetaSigmoidVF<true>(pUbRawBeta_[gateSlot], pUbBe_[gateSlot]);
    } else {
        Sparse::BetaSigmoidVF<false>(pUbRawBeta_[gateSlot], pUbBe_[gateSlot]);
    }
    if constexpr (kFastInfer) {
        Sparse::CumsumExp2VF<false>(pUbG_[gateSlot], pUbEg_[gateSlot], ubSh_);
    } else {
        Sparse::CumsumExp2VF<true>(pUbG_[gateSlot], pUbEg_[gateSlot], ubSh_);
    }
    const bool useDiff = EgUseDiff(pUbEg_[gateSlot]);
    Sparse::GateRatio32VF(pUbEg_[gateSlot], pUbRatio_[slot], useDiff);
    if constexpr (!kFastInfer) {
        const int64_t token = vTokenBase_ + static_cast<int64_t>(chunk) * kBt;
        const uint32_t rows = ChunkRows(chunk);
        if (outGA_ != 0) {
            CopyUbToGmCount(gCumsumGm_, pUbG_[gateSlot], token, rows);
        }
        if (outBeta_ != 0) {
            CopyUbToGmCount(betaEffGm_, pUbBe_[gateSlot], token, rows);
        }
        if (outGA_ != 0 || outBeta_ != 0) {
            DrainPipelineProducerExport();
        }
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::PreparePipelineProducerQ(uint32_t chunk)
{
    const uint32_t slot = PipelinePairSlot(chunk);
    const uint32_t gateSlot = PipelineGateSlot(chunk);
    WaitFlag<HardEvent::MTE2_V>(static_cast<int32_t>(slot * 3U + 2U));
    if constexpr (kFastInfer) {
        Sparse::L2NormNzVF(pUbQ_[slot], pUbQHat_[slot]);
    } else if (outL2_ != 0 && KeyOwner()) {
        Sparse::L2NormNzExportVF(pUbQ_[slot], pUbQHat_[slot], pUbRstd_[gateSlot]);
    } else {
        Sparse::L2NormNzVF(pUbQ_[slot], pUbQHat_[slot]);
    }
    PublishPipelineProducerNorm(pUbQHat_[slot], l1PipeQ_[PipelineL1Index(chunk)], normQGm_, chunk, false);
    if constexpr (!kFastInfer) {
        if (outL2_ != 0 && KeyOwner()) {
            StoreHat(qHatGm_, qRstdGm_, pUbQ_[slot], pUbRstd_[gateSlot], chunk);
            DrainPipelineProducerExport();
        }
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::PreparePipelineProducerInputs(uint32_t chunk)
{
    PreparePipelineProducerK(chunk);
    PreparePipelineProducerGate(chunk);
    PreparePipelineProducerQ(chunk);
    // K/Q L1 and GM records are dead before normalized UB becomes L/X.
    SetFlag<HardEvent::MTE3_V>(PipelinePairSlot(chunk));
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::BuildPipelineProducerInverse(uint32_t chunk)
{
    const uint32_t pair = chunk >> 1U;
    const uint32_t slot = PipelinePairSlot(chunk);
    const uint32_t gateSlot = PipelineGateSlot(chunk);
    WaitFlag<HardEvent::MTE3_V>(slot);
    Sparse::LowerFromRatio32VF(ubKkt_, pUbBe_[gateSlot], pUbRatio_[slot], pUbL_[slot]);
    Sparse::Solve32VF((__ubuf__ float *)pUbL_[slot].GetPhyAddr(), (__ubuf__ float *)pUbX_[slot].GetPhyAddr(),
              (__ubuf__ float *)ubEye_.GetPhyAddr());
    if (pair >= 2U) {
        WaitFlag<HardEvent::MTE3_V>(2U + slot);
    }
    Cast(pUbABf_[slot], pUbX_[slot], RoundMode::CAST_RINT, kBt * kBt);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(tGm_[RecordElem(chunk, kBt * kBt)], pUbABf_[slot], kBt * kBt);
    CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeTPairDone);
    if constexpr (!kFastInfer) {
        if (outGA_ != 0) {
            // No drain: this MTE3 read precedes the slot's output release,
            // which the pair+2 Cast waits before rewriting pUbABf_.
            const int64_t token = vTokenBase_ + static_cast<int64_t>(chunk) * kBt;
            CopyUbToGmCount(aGm_, pUbABf_[slot], token * kBt,
                            ChunkRows(chunk) * static_cast<uint32_t>(kBt));
        }
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::BuildPipelineProducerAPrime(uint32_t chunk)
{
    const uint32_t slot = PipelinePairSlot(chunk);
    CrossCoreWaitFlag<0x4, PIPE_V>(kFlagAttn);
    Sparse::APrimeFromRatio32VF(ubQk_, pUbRatio_[slot], pUbAPrime_[slot]);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(attnGm_[RecordElem(chunk, kBt * kBt)], pUbAPrime_[slot], kBt * kBt);
    SetFlag<HardEvent::MTE3_V>(2U + slot);
    CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeAttnPairDone);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::RunPipelineProducerAiv()
{
    Sparse::GenAuxMatrixVF(ubSh_, ubEye_);
    const uint32_t first = sub_;
    if (first < nChunk_) {
        LoadPipelineProducerInputs(first);
        PreparePipelineProducerInputs(first);
        if (first + 2U < nChunk_) {
            LoadPipelineProducerInputs(first + 2U);
        }
        for (uint32_t chunk = first; chunk < nChunk_; chunk += 2U) {
            if (chunk + 2U < nChunk_) {
                PreparePipelineProducerInputs(chunk + 2U);
            }
            if (chunk + 4U < nChunk_) {
                LoadPipelineProducerInputs(chunk + 4U);
            }
            CrossCoreWaitFlag<0x4, PIPE_V>(kFlagKkt);
            BuildPipelineProducerInverse(chunk);
            BuildPipelineProducerAPrime(chunk);
        }
        const uint32_t last = first + ((nChunk_ - 1U - first) >> 1U) * 2U;
        if (last >= first + 2U) {
            const uint32_t previousSlot = PipelinePairSlot(last - 2U);
            WaitFlag<HardEvent::MTE3_V>(2U + previousSlot);
        }
        WaitFlag<HardEvent::MTE3_V>(2U + PipelinePairSlot(last));
    }
    if (sub_ == 1U && (nChunk_ & 1U) != 0U) {
        CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeTPairDone);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeAttnPairDone);
    }
    CompletePipelineNormalized(first);
    if constexpr (!kFastInfer) {
        DrainExport();
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::PipelineKkt(uint32_t chunk)
{
    const uint32_t chunkAiv = chunk & 1U;
    CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagQk + chunkAiv * kAiv1));
    LocalTensor<bfloat16_t> kSrc = l1PipeK_[PipelineL1Index(chunk)];
    WaitFlag<HardEvent::M_MTE1>(0);
    Sparse::LoadL1ToL0A(kSrc, l0A_[0], kBt, kDim, false);
    Sparse::LoadL1ToL0B(kSrc, l0B_[0], kBt, kDim, false);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::FIX_M>(0);
    Sparse::MmadL0ToL0C(l0A_[0], l0B_[0], l0C0_, kBt, kBt, kDim, true);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    Sparse::FixpipeFp32Ub(ubKkt_, l0C0_, kBt, kBt, static_cast<uint8_t>(chunkAiv));
    SetFlag<HardEvent::FIX_M>(0);
    CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kFlagKkt + chunkAiv * kAiv1));
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::PipelineQk(uint32_t chunk)
{
    const uint32_t chunkAiv = chunk & 1U;
    CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagQ + chunkAiv * kAiv1));
    LocalTensor<bfloat16_t> qSrc = l1PipeQ_[PipelineL1Index(chunk)];
    LocalTensor<bfloat16_t> kSrc = l1PipeK_[PipelineL1Index(chunk)];
    WaitFlag<HardEvent::M_MTE1>(0);
    Sparse::LoadL1ToL0A(qSrc, l0A_[0], kBt, kDim, false);
    Sparse::LoadL1ToL0B(kSrc, l0B_[1], kBt, kDim, false);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::FIX_M>(0);
    Sparse::MmadL0ToL0C(l0A_[0], l0B_[1], l0C1_, kBt, kBt, kDim, true);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    Sparse::FixpipeFp32Ub(ubQk_, l0C1_, kBt, kBt, static_cast<uint8_t>(chunkAiv));
    SetFlag<HardEvent::FIX_M>(0);
    CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kFlagAttn + chunkAiv * kAiv1));
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::RunPipelineProducerAic()
{
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::FIX_M>(0);
    const uint32_t pairs = GlobalPairs();
    const uint32_t localPairs = (nChunk_ + 1U) >> 1U;
    for (uint32_t pair = 0; pair < pairs; ++pair) {
        WaitPipeTCredit(pair);
        WaitPipeAttnCredit(pair);
        for (uint32_t lane = 0; lane < 2U; ++lane) {
            const uint32_t chunk = 2U * pair + lane;
            if (chunk < nChunk_) {
                PipelineKkt(chunk);
            }
        }
        for (uint32_t lane = 0; lane < 2U; ++lane) {
            const uint32_t chunk = 2U * pair + lane;
            if (chunk < nChunk_) {
                PipelineQk(chunk);
            }
        }
        if (pair < localPairs) {
            CrossCoreWaitFlag<0x2, PIPE_MTE2>(kPipeTPairDone);
        }
        SetPipeT(pair);
        if (pair < localPairs) {
            // Also releases owner KKT/QK UB before the next pair's FIX.
            CrossCoreWaitFlag<0x2, PIPE_FIX>(kPipeAttnPairDone);
        }
        SetPipeAttn(pair);
    }
    if (pairs >= 2U) {
        WaitMode0<PIPE_MTE2>(kPipeTFlags[(pairs - 2U) & 1U]);
        WaitMode0<PIPE_FIX>(kPipeAttnFlags[(pairs - 2U) & 1U]);
    }
    if (pairs >= 1U) {
        WaitMode0<PIPE_MTE2>(kPipeTFlags[(pairs - 1U) & 1U]);
        WaitMode0<PIPE_FIX>(kPipeAttnFlags[(pairs - 1U) & 1U]);
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::FIX_M>(0);
}

}  // namespace GdnFwd32

#endif  // GDN_CHUNK32_SPARSE_PRODUCER_H
