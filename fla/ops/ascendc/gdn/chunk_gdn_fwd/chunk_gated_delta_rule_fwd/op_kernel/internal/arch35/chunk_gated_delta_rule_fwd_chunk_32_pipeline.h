/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 *
 * Chunk32 Producer/Consumer implementations, synchronization and role dispatch.
 * Included after the legacy Kernel class declaration for out-of-class definitions.
 */
#ifndef CHUNK_GATED_DELTA_RULE_FWD_CHUNK_32_PIPELINE_H
#define CHUNK_GATED_DELTA_RULE_FWD_CHUNK_32_PIPELINE_H

#include "../gdn_common.h"
#include "chunk_gated_delta_rule_fwd_chunk_32_cube.h"
#include "chunk_gated_delta_rule_fwd_chunk_32_vector.h"

namespace GdnFwd32 {
using namespace AscendC;

// Parity-owned normalization, gate ratios, inverse, T/APrime and Producer scheduling.
template <bool kFastInfer>
__aicore__ inline void
Kernel<kFastInfer>::PublishPipelineProducerNorm(LocalTensor<bfloat16_t> &nz, LocalTensor<bfloat16_t> l1,
                                                GlobalTensor<bfloat16_t> &gm, uint32_t chunk, bool isK)
{
    const uint32_t pair = chunk >> 1U;
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    Sparse::CopyPaddedNz32ToL1(l1, nz);
    CrossCoreSetFlag<0x4, PIPE_MTE3>(isK ? kFlagQk : kFlagQ);
    DataCopy(gm[RecordElem(chunk, kNz32Elems)], nz, kNz32Elems);
    if (pair >= 2U) {
        CrossCoreWaitFlag<0x0, PIPE_MTE3>((isK ? kPipeKFlags[(pair - 2U) & 1U] : kPipeQFlags[(pair - 2U) & 1U]));
    }
    CrossCoreSetFlag<0x0, PIPE_MTE3>((isK ? kPipeKFlags[pair & 1U] : kPipeQFlags[pair & 1U]));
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
        if (pair >= 2U) {
            CrossCoreWaitFlag<0x0, PIPE_MTE3>(kPipeKFlags[(pair - 2U) & 1U]);
        }
        CrossCoreSetFlag<0x0, PIPE_MTE3>(kPipeKFlags[pair & 1U]);
        if (pair >= 2U) {
            CrossCoreWaitFlag<0x0, PIPE_MTE3>(kPipeQFlags[(pair - 2U) & 1U]);
        }
        CrossCoreSetFlag<0x0, PIPE_MTE3>(kPipeQFlags[pair & 1U]);
    }
    if (pairs >= 2U) {
        CrossCoreWaitFlag<0x0, PIPE_MTE3>(kPipeKFlags[(pairs - 2U) & 1U]);
        CrossCoreWaitFlag<0x0, PIPE_MTE3>(kPipeQFlags[(pairs - 2U) & 1U]);
    }
    if (pairs >= 1U) {
        CrossCoreWaitFlag<0x0, PIPE_MTE3>(kPipeKFlags[(pairs - 1U) & 1U]);
        CrossCoreWaitFlag<0x0, PIPE_MTE3>(kPipeQFlags[(pairs - 1U) & 1U]);
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::LoadPipelineProducerInputs(uint32_t chunk)
{
    const uint32_t slot = (chunk >> 1U) & 1U;
    const uint32_t gateSlot = (chunk >> 1U) % 3U;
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
__aicore__ inline void Kernel<kFastInfer>::PreparePipelineProducerK(uint32_t chunk)
{
    const uint32_t slot = (chunk >> 1U) & 1U;
    const uint32_t gateSlot = (chunk >> 1U) % 3U;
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
            Sparse::StoreHat(kHatGm_, kRstdGm_, pUbK_[slot], pUbRstd_[gateSlot],
                             qTokenBase_ + static_cast<int64_t>(chunk) * kBt, ChunkRows(chunk));
            SetFlag<HardEvent::MTE3_V>(7);
            WaitFlag<HardEvent::MTE3_V>(7);
        }
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::PreparePipelineProducerGate(uint32_t chunk)
{
    const uint32_t slot = (chunk >> 1U) & 1U;
    const uint32_t gateSlot = (chunk >> 1U) % 3U;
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
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    const bool useDiff = pUbEg_[gateSlot].GetValue(kEgUnsafe) != 0.0f;
    Sparse::GateRatio32VF(pUbEg_[gateSlot], pUbRatio_[slot], useDiff);
    if constexpr (!kFastInfer) {
        const int64_t token = vTokenBase_ + static_cast<int64_t>(chunk) * kBt;
        const uint32_t rows = ChunkRows(chunk);
        if (outGA_ != 0) {
            Sparse::CopyUbToGm(gCumsumGm_, pUbG_[gateSlot], token, rows);
        }
        if (outBeta_ != 0) {
            Sparse::CopyUbToGm(betaEffGm_, pUbBe_[gateSlot], token, rows);
        }
        if (outGA_ != 0 || outBeta_ != 0) {
            SetFlag<HardEvent::MTE3_V>(7);
            WaitFlag<HardEvent::MTE3_V>(7);
        }
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::PreparePipelineProducerQ(uint32_t chunk)
{
    const uint32_t slot = (chunk >> 1U) & 1U;
    const uint32_t gateSlot = (chunk >> 1U) % 3U;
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
            Sparse::StoreHat(qHatGm_, qRstdGm_, pUbQ_[slot], pUbRstd_[gateSlot],
                             qTokenBase_ + static_cast<int64_t>(chunk) * kBt, ChunkRows(chunk));
            SetFlag<HardEvent::MTE3_V>(7);
            WaitFlag<HardEvent::MTE3_V>(7);
        }
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::BuildPipelineProducerInverse(uint32_t chunk)
{
    const uint32_t pair = chunk >> 1U;
    const uint32_t slot = (chunk >> 1U) & 1U;
    const uint32_t gateSlot = (chunk >> 1U) % 3U;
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
            Sparse::CopyUbToGm(aGm_, pUbABf_[slot], token * kBt, ChunkRows(chunk) * static_cast<uint32_t>(kBt));
        }
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::BuildPipelineProducerAPrime(uint32_t chunk)
{
    const uint32_t slot = (chunk >> 1U) & 1U;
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
        PreparePipelineProducerK(first);
        PreparePipelineProducerGate(first);
        PreparePipelineProducerQ(first);
        // K/Q L1 and GM records are dead before normalized UB becomes L/X.
        SetFlag<HardEvent::MTE3_V>((first >> 1U) & 1U);
        if (first + 2U < nChunk_) {
            LoadPipelineProducerInputs(first + 2U);
        }
        for (uint32_t chunk = first; chunk < nChunk_; chunk += 2U) {
            if (chunk + 2U < nChunk_) {
                PreparePipelineProducerK(chunk + 2U);
                PreparePipelineProducerGate(chunk + 2U);
                PreparePipelineProducerQ(chunk + 2U);
                // K/Q L1 and GM records are dead before normalized UB becomes L/X.
                SetFlag<HardEvent::MTE3_V>(((chunk + 2U) >> 1U) & 1U);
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
            const uint32_t previousSlot = ((last - 2U) >> 1U) & 1U;
            WaitFlag<HardEvent::MTE3_V>(2U + previousSlot);
        }
        WaitFlag<HardEvent::MTE3_V>(2U + ((last >> 1U) & 1U));
    }
    if (sub_ == 1U && (nChunk_ & 1U) != 0U) {
        CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeTPairDone);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeAttnPairDone);
    }
    CompletePipelineNormalized(first);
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
        if (pair >= 2U) {
            CrossCoreWaitFlag<0x0, PIPE_MTE2>(kPipeTFlags[(pair - 2U) & 1U]);
        }
        if (pair >= 2U) {
            CrossCoreWaitFlag<0x0, PIPE_FIX>(kPipeAttnFlags[(pair - 2U) & 1U]);
        }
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
        CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeTFlags[pair & 1U]);
        if (pair < localPairs) {
            // Also releases owner KKT/QK UB before the next pair's FIX.
            CrossCoreWaitFlag<0x2, PIPE_FIX>(kPipeAttnPairDone);
        }
        CrossCoreSetFlag<0x0, PIPE_FIX>(kPipeAttnFlags[pair & 1U]);
    }
    if (pairs >= 2U) {
        CrossCoreWaitFlag<0x0, PIPE_MTE2>(kPipeTFlags[(pairs - 2U) & 1U]);
        CrossCoreWaitFlag<0x0, PIPE_FIX>(kPipeAttnFlags[(pairs - 2U) & 1U]);
    }
    if (pairs >= 1U) {
        CrossCoreWaitFlag<0x0, PIPE_MTE2>(kPipeTFlags[(pairs - 1U) & 1U]);
        CrossCoreWaitFlag<0x0, PIPE_FIX>(kPipeAttnFlags[(pairs - 1U) & 1U]);
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::FIX_M>(0);
}

// Half-row input preparation, recurrent H/O stages and Consumer scheduling.
template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::PreparePipelineDecay(uint32_t chunk)
{
    const uint32_t slot = chunk % 3U;
    const uint32_t rows = ChunkRows(chunk);
    // chunk64 GateRatioSafe + lastEnergy: choose the safe reciprocal path from
    // the valid cumsum range, then read this chunk's actual last energy.
    pipelineUseDiff_ = !Sparse::GateRatioSafe(ubGateEg_[slot][kEgPrefix], ubScratch_, rows);
    pipelineDecay_ = ubGateEg_[slot].GetValue(rows - 1U);
    // The raw gate is dead after cumsum. Reuse it for the 32 decay factors;
    // chunk+3 reloads this slot only after both current VNew panels consumed it.
    if (pipelineUseDiff_) {
        Sparse::VnewDecayVF<true>(ubGateG_[slot], ubGateEg_[slot]);
    } else {
        Sparse::VnewDecayVF<false>(ubGateG_[slot], ubGateEg_[slot]);
    }
}

// chunk64 LoadInitialState/ConvertInitialState: the GM read rides MTE2
// event 2 behind gate/V(0) and is converted after the chunk-0 operands are
// published. Its staging (ubD_/ubNdF_) is idle until the first D Fixpipe.
template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::IssuePipelineInitialState()
{
    constexpr uint32_t nElem = 64 * 128;
    if (hasInitial_ != 0) {
        if (initialFp32_ == 0) {
            Sparse::LoadInitialState(initGm_, ubD_, StateElem(), 2);
        } else {
            Sparse::LoadInitialState(initFGm_, ubNdF_, StateElem(), 2);
        }
    } else {
        Duplicate(ubState_, static_cast<bfloat16_t>(0), nElem);
        Duplicate(ubStateF_, 0.f, nElem);
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::ConvertPipelineInitialState()
{
    if (hasInitial_ != 0) {
        constexpr uint32_t nElem = 64 * 128;
        WaitFlag<HardEvent::MTE2_V>(2);
        if (initialFp32_ == 0) {
            Sparse::NdToPanels(ubState_, ubD_);
            Cast(ubStateF_, ubState_, RoundMode::CAST_NONE, nElem);
        } else {
            Sparse::NdFp32ToPanels(ubStateF_, ubNdF_);
            Cast(ubState_, ubStateF_, RoundMode::CAST_RINT, nElem);
        }
    }
    SetFlag<HardEvent::V_MTE3>(1);
}

// Consumer input stages shared by both AIVs on different 16-row halves.
template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::IssuePipelineGate(uint32_t chunk)
{
    const uint32_t slot = chunk % 3U;
    const int64_t token = vTokenBase_ + static_cast<int64_t>(chunk) * kBt;
    const uint32_t rows = ChunkRows(chunk);
    if (rows != static_cast<uint32_t>(kBt)) {
        Duplicate(ubGateG_[slot], 0.f, static_cast<uint32_t>(kBt));
        Duplicate(ubGateBeta_[slot], static_cast<bfloat16_t>(0), static_cast<uint32_t>(kBt));
    }
    // chunk64 IssueGateInputs: every gate-slot reload drains earlier Vector
    // readers (and the tail clear) before MTE2 overwrites the slot.
    SetFlag<HardEvent::V_MTE2>(5);
    WaitFlag<HardEvent::V_MTE2>(5);
    CopyGmToUbRelaxed(ubGateG_[slot], gGm_, token, rows);
    CopyGmToUbRelaxed(ubGateBeta_[slot], betaGm_, token, rows);
    SetFlag<HardEvent::MTE2_V>(7);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::PreparePipelineGate(uint32_t chunk)
{
    const uint32_t slot = chunk % 3U;
    WaitFlag<HardEvent::MTE2_V>(7);
    if (allowNegEigval_ != 0) {
        Sparse::BetaSigmoidVF<true>(ubGateBeta_[slot], ubGateBe_[slot]);
    } else {
        Sparse::BetaSigmoidVF<false>(ubGateBeta_[slot], ubGateBe_[slot]);
    }
    if constexpr (kFastInfer) {
        Sparse::CumsumExp2VF<false>(ubGateG_[slot], ubGateEg_[slot], ubSh_);
    } else {
        Sparse::CumsumExp2VF<true>(ubGateG_[slot], ubGateEg_[slot], ubSh_);
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::IssuePipelineV(uint32_t chunk)
{
    const uint32_t slot = chunk & 1U;
    const uint32_t row0 = sub_ * 16U;
    const uint32_t rows = ChunkRows(chunk);
    const uint32_t valid = row0 < rows ? (rows - row0 < 16U ? rows - row0 : 16U) : 0U;
    if (chunk >= 2U) {
        WaitFlag<HardEvent::V_MTE2>(slot);
    }
    if (valid < 16U) {
        Duplicate(ubVHalf_[slot], static_cast<bfloat16_t>(0), 16U * kDim);
        SetFlag<HardEvent::V_MTE2>(5);
        WaitFlag<HardEvent::V_MTE2>(5);
    }
    if (valid > 0U) {
        const int64_t token = vTokenBase_ + static_cast<int64_t>(chunk) * kBt + row0;
        CopyGmToUbRelaxed(ubVHalf_[slot], vGm_, token * kDim, valid * kDim);
    }
    SetFlag<HardEvent::MTE2_V>(3U + 3U * slot);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::ComputePipelineVb(uint32_t chunk)
{
    const uint32_t vSlot = chunk & 1U;
    const uint32_t gateSlot = chunk % 3U;
    WaitFlag<HardEvent::MTE2_V>(3U + 3U * vSlot);
    WaitFlag<HardEvent::MTE3_V>(kPipeVbRelease);
    Sparse::ScaleRowsVF(ubVHalf_[vSlot], ubGateBe_[gateSlot],
                        reinterpret_cast<__ubuf__ bfloat16_t *>(ubVnz_.GetPhyAddr()), sub_ * 16U, 16U,
                        kHalfNzBlkStride);
    SetFlag<HardEvent::V_MTE2>(vSlot);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::IssuePipelineNormalizedK(uint32_t chunk)
{
    const uint32_t slot = chunk & 1U;
    WaitFlag<HardEvent::MTE3_MTE2>(1U + slot);
    const int64_t rowOffset = static_cast<int64_t>(sub_) * 16 * 16;
    const auto params = DataCopyParams(kDim / 16, 16, 17, 1);
    if ((chunk & 1U) == 0U) {
        CrossCoreWaitFlag<0x0, PIPE_MTE2>(kPipeKFlags[(chunk >> 1U) & 1U]);
        if ((chunk >> 1U) + 2U < GlobalPairs()) {
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeKFlags[(chunk >> 1U) & 1U]);
        }
    }
    DataCopy(cUbKnz_[slot], normKGm_[RecordElem(chunk, kNz32Elems) + rowOffset], params);
    // K readiness is per chunk parity. Consecutive K loads set different IDs;
    // Kbg waits only the ID belonging to its own chunk.
    SetFlag<HardEvent::MTE2_V>(slot);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::IssuePipelineNormalizedQ(uint32_t chunk)
{
    const uint32_t slot = chunk & 1U;
    const int64_t rowOffset = static_cast<int64_t>(sub_) * 16 * 16;
    const auto params = DataCopyParams(kDim / 16, 16, 17, 1);
    if ((chunk & 1U) == 0U) {
        CrossCoreWaitFlag<0x0, PIPE_MTE2>(kPipeQFlags[(chunk >> 1U) & 1U]);
        if ((chunk >> 1U) + 2U < GlobalPairs()) {
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeQFlags[(chunk >> 1U) & 1U]);
        }
    }
    if (chunk >= 2U) {
        WaitFlag<HardEvent::V_MTE2>(3U + slot);
    }
    DataCopy(cUbQnz_[slot], normQGm_[RecordElem(chunk, kNz32Elems) + rowOffset], params);
    SetFlag<HardEvent::MTE2_V>(4U + slot);
}

// Prologue retains the original per-chunk K->Q order. In the steady-state loop,
// the K pair straddles gate preprocessing, and the Q pair follows VNewG emission.
template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::IssuePipelineNormalizedPair(uint32_t chunk)
{
    IssuePipelineNormalizedK(chunk);
    IssuePipelineNormalizedQ(chunk);
    if (chunk + 1U < nChunk_) {
        IssuePipelineNormalizedK(chunk + 1U);
        IssuePipelineNormalizedQ(chunk + 1U);
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::ComputePipelineKbg(uint32_t chunk)
{
    const uint32_t gateSlot = chunk % 3U;
    const uint32_t slot = chunk & 1U;
    WaitFlag<HardEvent::MTE2_V>(slot);
    WaitFlag<HardEvent::MTE3_V>(kPipeKbgRelease);
    Sparse::ScaleNz32VF<true, true>(cUbKnz_[slot], ubKbg_, ubGateEg_[gateSlot], ubGateBe_[gateSlot], sub_ * 16U, 16U,
                                    kHalfNzBlkStride);
}

// chunk64 UploadNextVb + UploadNormalizedK + ConsumeNormalizedQ. Vb and
// K/Kbg have independent consumers and readiness flags; QExp has its own flag
// consumed only before QS.
template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::UploadPipelineOperands(uint32_t chunk)
{
    const uint32_t slot = chunk & 1U;
    const uint32_t gateSlot = chunk % 3U;
    const uint32_t row0 = sub_ * 16U;
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    Sparse::CopyHalfNz32(l1Vb_[slot], ubVnz_, row0);
    SetFlag<HardEvent::MTE3_V>(kPipeVbRelease);
    CrossCoreSetFlag<0x4, PIPE_MTE3>(static_cast<uint16_t>(kFlagVb + sub_ * kAiv1));
    Sparse::CopyHalfNz32(l1K_[slot], cUbKnz_[slot], row0);
    // The K UB slot is free for the chunk+2 normalized load right after
    // its own upload; it no longer trails the QExp upload.
    SetFlag<HardEvent::MTE3_MTE2>(1U + slot);
    Sparse::CopyHalfNz32(l1Kbg_[slot], ubKbg_, row0);
    SetFlag<HardEvent::MTE3_V>(kPipeKbgRelease);
    CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeKbgPairDone);

    WaitFlag<HardEvent::MTE2_V>(4U + slot);
    WaitFlag<HardEvent::MTE3_V>(kPipeQexpRelease);
    Sparse::ScaleNz32VF<false, false>(cUbQnz_[slot], ubQexp_, ubGateEg_[gateSlot], ubGateBe_[gateSlot], sub_ * 16U, 16U,
                                      kHalfNzBlkStride);
    // QExp's Vector read is the Q UB slot's last use.
    SetFlag<HardEvent::V_MTE2>(3U + slot);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    Sparse::CopyHalfNz32(l1Qexp_[slot], ubQexp_, row0);
    SetFlag<HardEvent::MTE3_V>(kPipeQexpRelease);
    CrossCoreSetFlag<0x4, PIPE_MTE3>(static_cast<uint16_t>(kFlagQ + sub_ * kAiv1));
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::EmitPipelineV(LocalTensor<float> decay, uint32_t col0)
{
    const uint32_t row0 = sub_ * 16U;
    Sparse::Right32NzVF(ubUF_, ubVg_, decay, row0, col0);
    SetFlag<HardEvent::V_MTE3>(4);
    WaitFlag<HardEvent::V_MTE3>(4);
    Sparse::CopyHalfNz32(l1Vg_, ubVg_, row0, col0, 64);
    CrossCoreSetFlag<0x4, PIPE_MTE3>(col0 == 0 ? kFlagV : kFlagV1);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::ApplyPipelineD(uint32_t chunk)
{
    const bool upload = chunk + 1U < nChunk_;
    const float decay = pipelineDecay_;
    bool holdH = false;
    if constexpr (!kFastInfer) {
        holdH = stateVFirst_ != 0 && outH_ != 0;
    }
    CrossCoreWaitFlag<0x4, PIPE_V>(kFlagD);
    Sparse::SaxpyStateVF(ubStateF_, ubState_, ubDF_, decay, 0, 8);
    SetFlag<HardEvent::V_MTE3>(1);
    if (upload) {
        WaitFlag<HardEvent::V_MTE3>(1);
        Sparse::CopyStatePanels32(l1HPipe_[(chunk + 1U) & 1U], ubState_, sub_, 0, 4);
        if (!holdH) {
            CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagH0);
        }
        PreparePipelineDecay(chunk + 1U);
    }

    CrossCoreWaitFlag<0x4, PIPE_V>(kFlagD1);
    Sparse::SaxpyStateVF(ubStateF_, ubState_, ubDF_, decay, 8, 8);
    SetFlag<HardEvent::V_MTE3>(2);
    if (upload) {
        WaitFlag<HardEvent::V_MTE3>(2);
        Sparse::CopyStatePanels32(l1HPipe_[(chunk + 1U) & 1U], ubState_, sub_, 4, 4);
        if (!holdH) {
            CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagH);
        }
        if constexpr (!kFastInfer) {
            if (outH_ != 0) {
                SetFlag<HardEvent::MTE3_V>(6);
                stateReadLive_ = 1;
            }
        }
    }
    if constexpr (!kFastInfer) {
        if (outH_ != 0) {
            WaitFlag<HardEvent::V_MTE3>(5);
            const int64_t tile = static_cast<int64_t>(hChunkBase_) + chunk;
            Sparse::StoreH(hGm_, ubHnd_, tile, valueHeadNum_, headIdx_, sub_);
            SetFlag<HardEvent::MTE3_V>(1);
            hTileLive0_ = 1;
        }
        if (upload && holdH) {
            CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagH0);
            CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagH);
        }
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::LoadPipelineHCols(uint32_t slot, LocalTensor<bfloat16_t> dst,
                                                             uint32_t colFrac)
{
    if constexpr (kFastInfer) {
        Sparse::LoadL1NzHCols(l1HPipe_[slot], dst, colFrac);
    } else if (stateVFirst_ != 0) {
        Sparse::LoadL1NzHRows(l1HPipe_[slot], dst, colFrac);
    } else {
        Sparse::LoadL1NzHCols(l1HPipe_[slot], dst, colFrac);
    }
}

template <bool kFastInfer>
__aicore__ inline bool Kernel<kFastInfer>::PipelineStateVFirst() const
{
    if constexpr (kFastInfer) {
        return false;
    } else {
        return stateVFirst_ != 0;
    }
}

// T@Kbg/T@Vb and QS-C1 use L0 resources disjoint from the previous O.
// Its M_MTE1 token is consumed only at the first B3 reuse in RunPipelineQs.
template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::RunPipelinePrepare(uint32_t chunk)
{
    const uint32_t slot = chunk & 1U;
    CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeKbgPairDone);
    WaitFlag<HardEvent::MTE2_MTE1>(slot);
    Sparse::LoadL1ToL0A(l1A_[slot], l0A_[0], kBt, kBt, false);
    // T's only L1 read is retired; the pair+1 GM->L1 copy may reuse the slot.
    SetFlag<HardEvent::MTE1_MTE2>(slot);
    Sparse::LoadL1ToL0B(l1Kbg_[slot], l0BHalf_[0], kDim, kBt, true);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::FIX_M>(1);
    Sparse::MmadL0ToL0C(l0A_[0], l0BHalf_[0], l0C1_, kBt, kDim, kBt, true);
    CrossCoreWaitFlag<0x4, PIPE_MTE1>(kFlagVb);
    CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagVb + kAiv1));
    Sparse::LoadL1ToL0B(l1Vb_[slot], l0BHalf_[1], kDim, kBt, true);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    Sparse::FixpipeBf16L1(l1W_[slot], l0C1_, kBt, kDim);
    SetFlag<HardEvent::FIX_M>(1);
    // Consumed before the W L1->L0A load in RunPipelineAfterWu.
    SetFlag<HardEvent::FIX_MTE1>(0);

    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::FIX_M>(0);
    Sparse::MmadL0ToL0C(l0A_[0], l0BHalf_[1], l0C0_, kBt, kDim, kBt, true);
    // T@Vb keeps bank 0 and l0C0 live until W@H accumulates onto U. Its
    // completion is consumed in RunPipelineAfterWu, so QS issues under it.
    SetFlag<HardEvent::M_FIX>(0);
}

// chunk64 RunCubeQs: QExp sits in L0A bank 1 and the two H panels keep their
// own L0B slots, so neither load waits for the in-flight T@Vb.
template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::RunPipelineQs(uint32_t chunk)
{
    const uint32_t slot = chunk & 1U;
    LocalTensor<float> qs = l0CQs_[chunk & 1U];
    CrossCoreWaitFlag<0x4, PIPE_MTE1>(kFlagQ);
    CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagQ + kAiv1));
    if constexpr (!kFastInfer) {
        if (stateVFirst_ != 0) {
            CrossCoreWaitFlag<0x4, PIPE_MTE1>(kFlagH0);
            CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagH0 + kAiv1));
            CrossCoreWaitFlag<0x4, PIPE_MTE1>(kFlagH);
            CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagH + kAiv1));
        } else {
            CrossCoreWaitFlag<0x4, PIPE_MTE1>(kFlagH0);
            CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagH0 + kAiv1));
        }
    } else {
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(kFlagH0);
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagH0 + kAiv1));
    }
    Sparse::LoadL1ToL0A(l1Qexp_[slot], l0A_[1], kBt, kDim, false);
    LoadPipelineHCols(slot, l0BHalf_[2], 0);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    // Same-parity O Fixpipe (two chunks back) must retire before reinit.
    WaitFlag<HardEvent::FIX_M>(2 + 3 * static_cast<int32_t>(chunk & 1U));
    Sparse::MmadL0ToL0C(l0A_[1], l0BHalf_[2], qs, kBt, 64, kDim, true);

    if constexpr (kFastInfer) {
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(kFlagH);
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagH + kAiv1));
    } else if (stateVFirst_ == 0) {
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(kFlagH);
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagH + kAiv1));
    }
    // Previous O used B3 for VNew. Prepare and QS-C1 used disjoint L0
    // resources, so only now wait for it before loading the next H panel.
    WaitFlag<HardEvent::M_MTE1>(0);
    LoadPipelineHCols(slot, l0BHalf_[3], 4);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    Sparse::MmadL0ToL0C(l0A_[1], l0BHalf_[3], qs[kBt * 64], kBt, 64, kDim, true);
}

// chunk64 RunCubeAfterWu: W@H by H panel -> VNew halves; D by state-column
// panel, where D-C1 needs only VNewG-C1 for [K,V] state; then the full O.
template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::RunPipelineAfterWu(uint32_t chunk)
{
    const uint32_t slot = chunk & 1U;
    LocalTensor<float> qs = l0CQs_[chunk & 1U];
    const bool stateVFirst = PipelineStateVFirst();
    WaitFlag<HardEvent::M_FIX>(0);
    // Publish T@Vb only after previous-O M_MTE1(0) was consumed at B3 in QS.
    // This token releases T's A0 before W overwrites it below.
    SetFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::FIX_MTE1>(0);
    Sparse::LoadL1ToL0A(l1W_[slot], l0A_[0], kBt, kDim, false);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    Sparse::MmadL0ToL0C(l0A_[0], l0BHalf_[2], l0C0_, kBt, 64, kDim, false);
    FixpipePipelineVnew(0, kFlagP);

    // C1/C2 share A0 and disjoint halves of C0. C1's Fixpipe has retired its
    // Mmad, so C2 needs no extra M_MTE1/MTE1_M round trip before issue.
    Sparse::MmadL0ToL0C(l0A_[0], l0BHalf_[3], l0C0_[kBt * 64], kBt, 64, kDim, false);
    SetFlag<HardEvent::M_MTE1>(0);
    FixpipePipelineVnew(64, kFlagP1);

    // D[:, panel] = A^T @ B[:, panel] with the full 128-row A loaded once:
    // [K,V] state uses A=K and B=VNewG; [V,K] uses A=VNewG and B=K, so its
    // D-C1 needs both VNewG halves. Each AIV receives its 64 state rows.
    constexpr uint32_t kPanelElems = static_cast<uint32_t>(kBt * 64);
    constexpr uint32_t kL0CPanelElems = static_cast<uint32_t>(kDim * 64);
    constexpr uint32_t kUbDPanelElems = 64U * 64U;
    LocalTensor<bfloat16_t> dA = stateVFirst ? l1Vg_ : l1K_[slot];
    LocalTensor<bfloat16_t> dB = stateVFirst ? l1K_[slot] : l1Vg_;
    CrossCoreWaitFlag<0x4, PIPE_MTE1>(kFlagV);
    CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagV + kAiv1));
    if (stateVFirst) {
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(kFlagV1);
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagV1 + kAiv1));
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    Sparse::LoadL1ToL0A(dA, l0A_[0], kDim, kBt, true);
    Sparse::LoadL1ToL0B(dB, l0BHalf_[0], 64, kBt, true);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::FIX_M>(3);
    Sparse::MmadL0ToL0C(l0A_[0], l0BHalf_[0], l0CD_, kDim, 64, kBt, true);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    Sparse::FixpipeHalfFp32UbNz(ubDF_, l0CD_, kDim, 64);
    SetFlag<HardEvent::FIX_M>(3);
    CrossCoreSetFlag<0x4, PIPE_FIX>(kFlagD);
    CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kFlagD + kAiv1));

    // APrime lands behind QExp in bank 1 while D-C2 waits for its operand.
    WaitFlag<HardEvent::MTE2_MTE1>(2U + slot);
    Sparse::LoadL1ToL0A(l1Attn_[slot], l0APrime_, kBt, kBt, false);
    SetFlag<HardEvent::MTE1_MTE2>(2U + slot);
    if (!stateVFirst) {
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(kFlagV1);
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagV1 + kAiv1));
    }
    Sparse::LoadL1ToL0B(dB[kPanelElems], l0BHalf_[1], 64, kBt, true);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::FIX_M>(4);
    Sparse::MmadL0ToL0C(l0A_[0], l0BHalf_[1], l0CD_[kL0CPanelElems], kDim, 64, kBt, true);
    // W@H-C2 has released B3 for VNew. D-C2 may remain in flight and uses
    // different operands, so it need not delay the VNew load.
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::FIX_MTE1>(1);
    Sparse::LoadL1ToL0B(l1Vn_, l0BHalf_[3], kDim, kBt, true);
    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    Sparse::FixpipeHalfFp32UbNz(ubDF_[kUbDPanelElems], l0CD_[kL0CPanelElems], kDim, 64);
    SetFlag<HardEvent::FIX_M>(4);
    CrossCoreSetFlag<0x4, PIPE_FIX>(kFlagD1);
    CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kFlagD1 + kAiv1));

    WaitFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    Sparse::MmadL0ToL0C(l0APrime_, l0BHalf_[3], qs, kBt, kDim, kBt, false);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    Sparse::FixpipeHalfBf16(ubO_, qs, kBt, kDim, scale_);
    SetFlag<HardEvent::FIX_M>(2 + 3 * static_cast<int32_t>(chunk & 1U));
    CrossCoreSetFlag<0x4, PIPE_FIX>(kFlagO);
    CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kFlagO + kAiv1));
}

// One W@H panel: FP32 rows to each AIV for VNewG, BF16 NZ to L1 for O.
template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::FixpipePipelineVnew(uint32_t col0, uint16_t flag)
{
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    Sparse::FixpipeHalfFp32(ubUF_[col0], l0C0_[col0 * kBt], kBt, 64, kDim);
    CrossCoreSetFlag<0x4, PIPE_FIX>(flag);
    CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(flag + kAiv1));
    Sparse::FixpipeBf16L1(l1Vn_[col0 * kBt], l0C0_[col0 * kBt], kBt, 64);
    // C2's event also covers C1 on the ordered FIX pipe. C0 uses event 1 so
    // the independent W-ready event 0 is not overwritten by VNew.
    if (col0 != 0) {
        SetFlag<HardEvent::FIX_MTE1>(1);
        SetFlag<HardEvent::FIX_M>(0);
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::LoadPipelineMatrix(uint32_t pair, bool isT)
{
    const uint32_t even = 2U * pair;
    const uint32_t eventBase = isT ? 0U : 2U;
    if (isT) {
        CrossCoreWaitFlag<0x0, PIPE_MTE2>(kPipeTFlags[pair & 1U]);
        if (pair + 2U < GlobalPairs()) {
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeTFlags[pair & 1U]);
        }
    } else {
        CrossCoreWaitFlag<0x0, PIPE_MTE2>(kPipeAttnFlags[pair & 1U]);
        if (pair + 2U < GlobalPairs()) {
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeAttnFlags[pair & 1U]);
        }
    }
    for (uint32_t lane = 0; lane < 2U; ++lane) {
        const uint32_t chunk = even + lane;
        if (chunk < nChunk_ && chunk >= 2U) {
            WaitFlag<HardEvent::MTE1_MTE2>(eventBase + lane);
        }
    }
    for (uint32_t lane = 0; lane < 2U; ++lane) {
        const uint32_t chunk = even + lane;
        if (chunk < nChunk_) {
            LocalTensor<bfloat16_t> dst = isT ? l1A_[lane] : l1Attn_[lane];
            GlobalTensor<bfloat16_t> &src = isT ? tGm_ : attnGm_;
            const int64_t offset = RecordElem(chunk, kBt * kBt);
            if (isT) {
                CopyGmNdToL1(dst, src, offset, kBt, kBt);
            } else {
                DataCopy(dst, src[offset], kBt * kBt);
            }
            SetFlag<HardEvent::MTE2_MTE1>(eventBase + lane);
        }
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::DrainPipelineMatrixReleases()
{
    if (nChunk_ >= 1U) {
        WaitFlag<HardEvent::MTE1_MTE2>(0);
        WaitFlag<HardEvent::MTE1_MTE2>(2);
    }
    if (nChunk_ >= 2U) {
        WaitFlag<HardEvent::MTE1_MTE2>(1);
        WaitFlag<HardEvent::MTE1_MTE2>(3);
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::RunPipelineConsumerAic()
{
    SetFlag<HardEvent::M_MTE1>(0);
    for (uint32_t event = 0; event < kPipelineFixEventCount; ++event) {
        SetFlag<HardEvent::FIX_M>(event);
    }
    // Prime T/APrime generations 0/1; later joins return pair+2 credits.
    CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeTFlags[0]);
    CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeAttnFlags[0]);
    if (GlobalPairs() >= 2U) {
        CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeTFlags[1]);
        CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeAttnFlags[1]);
    }
    for (uint32_t chunk = 0; chunk < maxChunks_; ++chunk) {
        if ((chunk & 1U) == 0U) {
            const uint32_t pair = chunk >> 1U;
            if (chunk < nChunk_) {
                LoadPipelineMatrix(pair, true);
                LoadPipelineMatrix(pair, false);
            } else {
                CrossCoreWaitFlag<0x0, PIPE_MTE2>(kPipeTFlags[pair & 1U]);
                if (pair + 2U < GlobalPairs()) {
                    CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeTFlags[pair & 1U]);
                }
                CrossCoreWaitFlag<0x0, PIPE_FIX>(kPipeAttnFlags[pair & 1U]);
                if (pair + 2U < GlobalPairs()) {
                    CrossCoreSetFlag<0x0, PIPE_FIX>(kPipeAttnFlags[pair & 1U]);
                }
            }
        }
        if (chunk >= nChunk_) {
            continue;
        }
        RunPipelinePrepare(chunk);
        RunPipelineQs(chunk);
        RunPipelineAfterWu(chunk);
    }
    DrainPipelineMatrixReleases();
    WaitFlag<HardEvent::M_MTE1>(0);
    for (uint32_t event = 0; event < kPipelineFixEventCount; ++event) {
        WaitFlag<HardEvent::FIX_M>(event);
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::StorePipelineH(uint32_t chunk)
{
    if (outH_ == 0) {
        return;
    }
    if (hTileLive0_ != 0) {
        WaitFlag<HardEvent::MTE3_V>(1);
        hTileLive0_ = 0;
    }
    if (stateReadLive_ != 0) {
        WaitFlag<HardEvent::MTE3_V>(6);
        stateReadLive_ = 0;
    }
    Sparse::PanelsToNd(ubHnd_, ubState_);
    SetFlag<HardEvent::V_MTE3>(5);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::StorePipelineState(int64_t elem)
{
    constexpr uint32_t nElem = 64 * 128;
    WaitFlag<HardEvent::V_MTE3>(1);
    WaitFlag<HardEvent::V_MTE3>(2);
    if (nzArmed_ != 0) {
        WaitFlag<HardEvent::MTE3_V>(3);
        nzArmed_ = 0;
    }
    if (finalFp32_ != 0) {
        Sparse::PanelsFp32ToNd(ubNdF_, ubStateF_);
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        DataCopy(stateFGm_[elem], ubNdF_, nElem);
    } else {
        Sparse::PanelsToNd(ubD_, ubState_);
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        DataCopy(stateGm_[elem], ubD_, nElem);
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::RunPipelineConsumerAiv()
{
    Sparse::GenAuxMatrixVF(ubSh_, ubEye_);
    // Prime normalized K/Q credits for pairs 0/1.
    CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeKFlags[0]);
    CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeQFlags[0]);
    if (GlobalPairs() >= 2U) {
        CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeKFlags[1]);
        CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeQFlags[1]);
    }
    SetFlag<HardEvent::MTE3_MTE2>(1);
    SetFlag<HardEvent::MTE3_MTE2>(2);
    if (nChunk_ == 0U) {
        const int64_t elem = StateElem();
        constexpr uint32_t nElem = 64 * 128;
        if (finalFp32_ != 0) {
            if (hasInitial_ != 0) {
                DataCopy(ubNdF_, initFGm_[elem], nElem);
                SetFlag<HardEvent::MTE2_MTE3>(1);
            } else {
                SetFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE3_V>(0);
                Duplicate(ubNdF_, 0.f, nElem);
                SetFlag<HardEvent::V_MTE3>(1);
                WaitFlag<HardEvent::V_MTE3>(1);
            }
        } else {
            if (hasInitial_ != 0) {
                DataCopy(ubD_, initGm_[elem], nElem);
                SetFlag<HardEvent::MTE2_MTE3>(1);
            } else {
                SetFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE3_V>(0);
                Duplicate(ubD_, static_cast<bfloat16_t>(0), nElem);
                SetFlag<HardEvent::V_MTE3>(1);
                WaitFlag<HardEvent::V_MTE3>(1);
            }
        }
        if (hasInitial_ != 0) {
            WaitFlag<HardEvent::MTE2_MTE3>(1);
        }
        if (finalFp32_ != 0) {
            DataCopy(stateFGm_[elem], ubNdF_, nElem);
        } else {
            DataCopy(stateGm_[elem], ubD_, nElem);
        }
    } else {
        // chunk64 RunAivPrologue: gates/V first, initial state in flight
        // behind them, chunk-0 operands published before H.
        SetFlag<HardEvent::MTE3_V>(kPipeVbRelease);
        SetFlag<HardEvent::MTE3_V>(kPipeKbgRelease);
        SetFlag<HardEvent::MTE3_V>(kPipeQexpRelease);
        IssuePipelineGate(0);
        IssuePipelineV(0);
        PreparePipelineGate(0);
        IssuePipelineInitialState();
        if (nChunk_ > 1U) {
            IssuePipelineGate(1);
            IssuePipelineV(1);
        }
        ComputePipelineVb(0);
        IssuePipelineNormalizedPair(0);
        ComputePipelineKbg(0);
        UploadPipelineOperands(0);
        ConvertPipelineInitialState();
        WaitFlag<HardEvent::V_MTE3>(1);
        Sparse::CopyStatePanels32(l1HPipe_[0], ubState_, sub_, 0, kDim / 16);
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagH0);
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagH);
        if constexpr (!kFastInfer) {
            if (outH_ != 0) {
                SetFlag<HardEvent::MTE3_V>(6);
                stateReadLive_ = 1;
            }
        }
        PreparePipelineDecay(0);
    }
    for (uint32_t chunk = 0; chunk < maxChunks_; ++chunk) {
        const bool valid = chunk < nChunk_;
        const uint32_t next = chunk + 1U;
        if (valid) {
            if (next < nChunk_) {
                if ((next & 1U) == 0U) {
                    IssuePipelineNormalizedK(next);
                }
                PreparePipelineGate(next);
                if ((next & 1U) == 0U && next + 1U < nChunk_) {
                    IssuePipelineNormalizedK(next + 1U);
                }
                ComputePipelineVb(next);
                ComputePipelineKbg(next);
            }
            if constexpr (!kFastInfer) {
                StorePipelineH(chunk);
            }
            LocalTensor<float> decayNow = ubGateG_[chunk % 3U];
            CrossCoreWaitFlag<0x4, PIPE_V>(kFlagP);
            EmitPipelineV(decayNow, 0);
            CrossCoreWaitFlag<0x4, PIPE_V>(kFlagP1);
            EmitPipelineV(decayNow, 64);
            if (next < nChunk_ && (next & 1U) == 0U) {
                IssuePipelineNormalizedQ(next);
                if (next + 1U < nChunk_) {
                    IssuePipelineNormalizedQ(next + 1U);
                }
            }
            if (chunk + 2U < nChunk_) {
                IssuePipelineGate(chunk + 2U);
                IssuePipelineV(chunk + 2U);
            }
            if (next < nChunk_) {
                UploadPipelineOperands(next);
            }
            ApplyPipelineD(chunk);
            CrossCoreWaitFlag<0x4, PIPE_MTE3>(kFlagO);
            const uint32_t firstRow = sub_ * 16U;
            const int64_t remaining = static_cast<int64_t>(ChunkRows(chunk)) - firstRow;
            const uint32_t rows = remaining <= 0 ? 0U : static_cast<uint32_t>(remaining < 16 ? remaining : 16);
            const int64_t token = vTokenBase_ - vHeadBase_ + static_cast<int64_t>(chunk) * kBt + firstRow;
            Sparse::StoreOutput(oGm_, ubO_, batchIdx_, token, headIdx_, rows, valueHeadNum_, seqLen_);
        } else if ((chunk & 1U) == 0U) {
            CrossCoreWaitFlag<0x0, PIPE_MTE2>(kPipeKFlags[(chunk >> 1U) & 1U]);
            if ((chunk >> 1U) + 2U < GlobalPairs()) {
                CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeKFlags[(chunk >> 1U) & 1U]);
            }
            CrossCoreWaitFlag<0x0, PIPE_MTE2>(kPipeQFlags[(chunk >> 1U) & 1U]);
            if ((chunk >> 1U) + 2U < GlobalPairs()) {
                CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeQFlags[(chunk >> 1U) & 1U]);
            }
        }
    }
    if (nChunk_ >= 1U) {
        WaitFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(3);
    }
    if (nChunk_ >= 2U) {
        WaitFlag<HardEvent::V_MTE2>(1);
        WaitFlag<HardEvent::V_MTE2>(4);
    }
    WaitFlag<HardEvent::MTE3_MTE2>(1);
    WaitFlag<HardEvent::MTE3_MTE2>(2);
    if (nChunk_ > 0U) {
        WaitFlag<HardEvent::MTE3_V>(kPipeVbRelease);
        WaitFlag<HardEvent::MTE3_V>(kPipeKbgRelease);
        WaitFlag<HardEvent::MTE3_V>(kPipeQexpRelease);
        StorePipelineState(StateElem());
    }
    if constexpr (!kFastInfer) {
        if (hTileLive0_ != 0) {
            WaitFlag<HardEvent::MTE3_V>(1);
            hTileLive0_ = 0;
        }
    }
}

// Producer/Consumer role dispatch.
template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::ProcessPipeline()
{
    if (!hasWork_) {
        return;
    }
    if (isProducer_) {
        if ASCEND_IS_AIV {
            RunPipelineProducerAiv();
        }
        if ASCEND_IS_AIC {
            RunPipelineProducerAic();
        }
    } else {
        if ASCEND_IS_AIV {
            RunPipelineConsumerAiv();
        }
        if ASCEND_IS_AIC {
            RunPipelineConsumerAic();
        }
    }
}
} // namespace GdnFwd32

#endif // CHUNK_GATED_DELTA_RULE_FWD_CHUNK_32_PIPELINE_H
