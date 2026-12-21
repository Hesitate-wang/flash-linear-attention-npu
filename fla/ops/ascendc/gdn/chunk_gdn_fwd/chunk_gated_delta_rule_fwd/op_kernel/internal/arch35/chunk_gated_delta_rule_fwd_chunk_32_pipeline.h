/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 *
 * Chunk32 Producer/Consumer implementations, synchronization and role dispatch.
 * Included after the legacy Kernel class declaration for out-of-class definitions.
 */
#ifndef CHUNK_GATED_DELTA_RULE_FWD_CHUNK_32_PIPELINE_H
#define CHUNK_GATED_DELTA_RULE_FWD_CHUNK_32_PIPELINE_H

#include "chunk_gated_delta_rule_fwd_chunk32/chunk_gated_delta_rule_fwd_32_layout.h"
#include "chunk_gated_delta_rule_fwd_chunk_32_cube.h"
#include "chunk_gated_delta_rule_fwd_chunk_32_vector.h"

namespace GdnFwd32 {
using namespace AscendC;
constexpr FixpipeConfig kStreamOutMode = {CO2Layout::ROW_MAJOR, false};

// L1 receives normalized K/Q. GM receives normalized K and scaled QExp.
template <bool kFastInfer>
__aicore__ inline void
Kernel<kFastInfer>::PublishPipelineProducerNorm(LocalTensor<bfloat16_t> &nz, LocalTensor<bfloat16_t> l1,
                                                GlobalTensor<bfloat16_t> &gm, uint32_t chunk, bool isK)
{
    const uint32_t pair = chunk >> 1U;
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    Sparse::CopyPaddedNz32ToL1(l1, nz);
    if (!isK) {
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagQ);
    }
    if (isK) {
        Sparse::StoreNormHalves(gm[RecordElem(chunk, kNormRecordElems)], nz);
    } else {
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        Sparse::StoreNormHalves(gm[RecordElem(chunk, kNormRecordElems)], pUbQe_[pair & 1U]);
    }
    // Ordered MTE3 makes QExp the publication point for both GM records.
    if (!isK) {
        if (pair >= 2U) {
            CrossCoreWaitFlag<0x0, PIPE_MTE3>(kPipeQFlags[pair & 1U]);
        }
        CrossCoreSetFlag<0x0, PIPE_MTE3>(kPipeQFlags[pair & 1U]);
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::PrepareProducerChunk(uint32_t chunk)
{
    const uint32_t pair = chunk >> 1U;
    const uint32_t slot = pair & 1U;
    const uint32_t gateSlot = pair % 3U;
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

    WaitFlag<HardEvent::MTE2_V>(static_cast<int32_t>(slot * 3U + 1U));
    if (allowNegEigval_ != 0) {
        Sparse::ProducerGateVF<true, !kFastInfer>(
            pUbG_[gateSlot], pUbEg_[gateSlot], pUbRawBeta_[gateSlot], pUbBe_[gateSlot], ubSh_);
    } else {
        Sparse::ProducerGateVF<false, !kFastInfer>(
            pUbG_[gateSlot], pUbEg_[gateSlot], pUbRawBeta_[gateSlot], pUbBe_[gateSlot], ubSh_);
    }
    SetFlag<HardEvent::V_S>(0);

    // Issue independent Q work before reading the gate range on the scalar pipe.
    WaitFlag<HardEvent::MTE2_V>(static_cast<int32_t>(slot * 3U + 2U));
    if constexpr (kFastInfer) {
        Sparse::L2NormNzVF(pUbQ_[slot], pUbQHat_[slot]);
    } else if (outL2_ != 0 && KeyOwner()) {
        Sparse::L2NormNzExportVF(pUbQ_[slot], pUbQHat_[slot], pUbRstd_[gateSlot]);
    } else {
        Sparse::L2NormNzVF(pUbQ_[slot], pUbQHat_[slot]);
    }
    // Scale the rounded BF16 Q so the old Consumer rounding order is preserved.
    Sparse::ScaleAllNz32VF(pUbQHat_[slot], pUbQe_[slot], pUbEg_[gateSlot], 0);
    PublishPipelineProducerNorm(pUbQHat_[slot], l1PipeQ_[PipelineL1Index(chunk)], normQGm_, chunk, false);
    if constexpr (!kFastInfer) {
        if (outL2_ != 0 && KeyOwner()) {
            Sparse::StoreHat(qHatGm_, qRstdGm_, pUbQ_[slot], pUbRstd_[gateSlot],
                             qTokenBase_ + static_cast<int64_t>(chunk) * kBt, ChunkRows(chunk));
            SetFlag<HardEvent::MTE3_V>(7);
            WaitFlag<HardEvent::MTE3_V>(7);
        }
    }
    if constexpr (kFastInfer) {
        if (outBeta_ != 0) {
            const int64_t token = vTokenBase_ + static_cast<int64_t>(chunk) * kBt;
            Sparse::CopyUbToGm(betaEffGm_, pUbBe_[gateSlot], token, ChunkRows(chunk));
        }
    }
    // L/X can reuse the normalized buffers once both publications complete.
    SetFlag<HardEvent::MTE3_V>(slot);

    WaitFlag<HardEvent::V_S>(0);
    const bool useDiff = pUbEg_[gateSlot].GetValue(Sparse::kEgUnsafe) != 0.0f;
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

// Parity-owned normalization, gate ratios, inverse and T/APrime scheduling.
template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::RunPipelineProducerAiv()
{
    Sparse::GenAuxMatrixVF(ubSh_, ubEye_);
    const uint32_t first = sub_;
    if (first < nChunk_) {
        // Load the first chunk's K/gate/beta/Q inputs.
        {
            const uint32_t chunk = first;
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
        PrepareProducerChunk(first);
        if (first + 2U < nChunk_) {
            const uint32_t chunk = first + 2U;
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
        for (uint32_t chunk = first; chunk < nChunk_; chunk += 2U) {
            if (chunk + 2U < nChunk_) {
                PrepareProducerChunk(chunk + 2U);
            }
            if (chunk + 4U < nChunk_) {
                const uint32_t next = chunk + 4U;
                const uint32_t slot = (next >> 1U) & 1U;
                const uint32_t gateSlot = (next >> 1U) % 3U;
                const int32_t eventBase = static_cast<int32_t>(slot * 3U);
                const int64_t qToken = qTokenBase_ + static_cast<int64_t>(next) * kBt;
                const int64_t vToken = vTokenBase_ + static_cast<int64_t>(next) * kBt;
                const uint32_t rows = ChunkRows(next);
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
            CrossCoreWaitFlag<0x4, PIPE_V>(kFlagKkt);
            // Build and publish the inverse.
            {
                const uint32_t pair = chunk >> 1U;
                const uint32_t slot = (chunk >> 1U) & 1U;
                const uint32_t gateSlot = (chunk >> 1U) % 3U;
                WaitFlag<HardEvent::MTE3_V>(slot);
                Sparse::LowerFromRatio32VF(ubKkt_, pUbBe_[gateSlot], pUbRatio_[slot], pUbL_[slot]);
                Sparse::Solve32VF((__ubuf__ float *)pUbL_[slot].GetPhyAddr(),
                                  (__ubuf__ float *)pUbX_[slot].GetPhyAddr(), (__ubuf__ float *)ubEye_.GetPhyAddr());
                if (pair >= 2U) {
                    WaitFlag<HardEvent::MTE3_V>(2U + slot);
                }
                Cast(pUbABf_[slot], pUbX_[slot], RoundMode::CAST_RINT, kBt * kBt);
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopy(tGm_[RecordElem(chunk, kBt * kBt)], pUbABf_[slot], kBt * kBt);
                if constexpr (!kFastInfer) {
                    if (outGA_ != 0) {
                        // No drain: this MTE3 read precedes the slot's output release,
                        // which the pair+2 Cast waits before rewriting pUbABf_.
                        const int64_t token = vTokenBase_ + static_cast<int64_t>(chunk) * kBt;
                        Sparse::CopyUbToGm(aGm_, pUbABf_[slot], token * kBt,
                                           ChunkRows(chunk) * static_cast<uint32_t>(kBt));
                    }
                }
            }
            // Build and publish APrime.
            {
                const uint32_t slot = (chunk >> 1U) & 1U;
                // The earlier KKT event covers both halves of the fused FIX transfer.
                Sparse::APrimeFromRatio32VF(ubQk_, pUbRatio_[slot], pUbAPrime_[slot]);
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopy(attnGm_[RecordElem(chunk, kBt * kBt)], pUbAPrime_[slot], kBt * kBt);
                SetFlag<HardEvent::MTE3_V>(2U + slot);
                CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeAttnPairDone);
            }
        }
        const uint32_t last = first + ((nChunk_ - 1U - first) >> 1U) * 2U;
        if (last >= first + 2U) {
            const uint32_t previousSlot = ((last - 2U) >> 1U) & 1U;
            WaitFlag<HardEvent::MTE3_V>(2U + previousSlot);
        }
        WaitFlag<HardEvent::MTE3_V>(2U + ((last >> 1U) & 1U));
    }
    if (sub_ == 1U && (nChunk_ & 1U) != 0U) {
        CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeAttnPairDone);
    }
    // Return K/QExp credits for all remaining global pairs and drain them.
    {
        uint32_t nextPair = 0;
        if (first < nChunk_) {
            const uint32_t last = first + ((nChunk_ - 1U - first) >> 1U) * 2U;
            nextPair = (last >> 1U) + 1U;
        }
        const uint32_t pairs = GlobalPairs();
        for (uint32_t pair = nextPair; pair < pairs; ++pair) {
            if (pair >= 2U) {
                CrossCoreWaitFlag<0x0, PIPE_MTE3>(kPipeQFlags[(pair - 2U) & 1U]);
            }
            CrossCoreSetFlag<0x0, PIPE_MTE3>(kPipeQFlags[pair & 1U]);
        }
        if (pairs >= 2U) {
            CrossCoreWaitFlag<0x0, PIPE_MTE3>(kPipeQFlags[(pairs - 2U) & 1U]);
        }
        if (pairs >= 1U) {
            CrossCoreWaitFlag<0x0, PIPE_MTE3>(kPipeQFlags[(pairs - 1U) & 1U]);
        }
    }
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
            CrossCoreWaitFlag<0x0, PIPE_FIX>(kPipeAttnFlags[(pair - 2U) & 1U]);
        }
        // K and Q share a right-hand operand. Stage [K;Q] in L0A and
        // publish both 32x32 products to adjacent UB tiles in one transfer.
        static_assert(kPUbQk == kPUbKkt + kBt * kBt * sizeof(float));
        for (uint32_t lane = 0; lane < 2U; ++lane) {
            const uint32_t chunk = 2U * pair + lane;
            if (chunk < nChunk_) {
                const uint32_t slot = PipelineL1Index(chunk);
                CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagQ + lane * kAiv1));
                WaitFlag<HardEvent::M_MTE1>(0);
                AscendC::LoadData2DParamsV2 pack{};
                pack.mStep = kBt / 16;
                pack.kStep = kDim / 16;
                pack.srcStride = kBt / 16;
                pack.dstStride = 2 * kBt / 16;
                AscendC::LoadData(l0A_[0], l1PipeK_[slot], pack);
                AscendC::LoadData(l0A_[0][16 * kBt], l1PipeQ_[slot], pack);
                Sparse::LoadL1ToL0B(l1PipeK_[slot], l0B_[0], kBt, kDim, false);
                SetFlag<HardEvent::MTE1_M>(0);
                WaitFlag<HardEvent::MTE1_M>(0);
                WaitFlag<HardEvent::FIX_M>(0);
                Sparse::MmadL0ToL0C(l0A_[0], l0B_[0], l0C0_, 2 * kBt, kBt, kDim, true);
                SetFlag<HardEvent::M_MTE1>(0);
                SetFlag<HardEvent::M_FIX>(0);
                WaitFlag<HardEvent::M_FIX>(0);
                Sparse::FixpipeFp32Ub(ubKkt_, l0C0_, 2 * kBt, kBt, static_cast<uint8_t>(lane));
                SetFlag<HardEvent::FIX_M>(0);
                CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kFlagKkt + lane * kAiv1));
            }
        }
        if (pair < localPairs) {
            // Also releases owner KKT/QK UB before the next pair's FIX.
            CrossCoreWaitFlag<0x2, PIPE_FIX>(kPipeAttnPairDone);
        }
        CrossCoreSetFlag<0x0, PIPE_FIX>(kPipeAttnFlags[pair & 1U]);
    }
    if (pairs >= 2U) {
        CrossCoreWaitFlag<0x0, PIPE_FIX>(kPipeAttnFlags[(pairs - 2U) & 1U]);
    }
    if (pairs >= 1U) {
        CrossCoreWaitFlag<0x0, PIPE_FIX>(kPipeAttnFlags[(pairs - 1U) & 1U]);
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::FIX_M>(0);
}

template <bool kFastInfer>
template <bool kFull>
__aicore__ inline void Kernel<kFastInfer>::RunPipelineConsumerAic()
{
    SetFlag<HardEvent::M_MTE1>(0);
    for (uint32_t event = 0; event < kPipelineFixEventCount; ++event) {
        SetFlag<HardEvent::FIX_M>(event);
    }
    // Prime T/APrime generations 0/1; later joins return pair+2 credits.
    CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeAttnFlags[0]);
    if (GlobalPairs() >= 2U) {
        CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeAttnFlags[1]);
    }
    // Prime with prep(0), then execute prep(i), O(i-1), recurrence(i).
    // The extra iteration retires the last O without issuing more inputs.
    const uint32_t limit = kFull ? nChunk_ : maxChunks_;
    for (uint32_t chunk = 0; chunk <= limit; ++chunk) {
        if (chunk < limit && (chunk & 1U) == 0U) {
            const uint32_t pair = chunk >> 1U;
            if (chunk < nChunk_) {
                CrossCoreWaitFlag<0x0, PIPE_MTE2>(kPipeAttnFlags[pair & 1U]);
                // APrime publication also covers T on the ordered MTE3 pipe.
                {
                    const uint32_t even = 2U * pair;
                    for (uint32_t lane = 0; lane < 2U; ++lane) {
                        const uint32_t current = even + lane;
                        if (current < nChunk_ && current >= 2U) {
                            WaitFlag<HardEvent::MTE1_MTE2>(lane);
                        }
                    }
                    for (uint32_t lane = 0; lane < 2U; ++lane) {
                        const uint32_t current = even + lane;
                        if (current < nChunk_) {
                            const int64_t offset = RecordElem(current, kBt * kBt);
                            CopyGmNdToL1(l1A_[lane], tGm_, offset, kBt, kBt);
                            SetFlag<HardEvent::MTE2_MTE1>(lane);
                        }
                    }
                }
                // Load the APrime pair.
                {
                    const uint32_t even = 2U * pair;
                    for (uint32_t lane = 0; lane < 2U; ++lane) {
                        const uint32_t current = even + lane;
                        if (current < nChunk_ && current >= 2U) {
                            WaitFlag<HardEvent::MTE1_MTE2>(2U + lane);
                        }
                    }
                    for (uint32_t lane = 0; lane < 2U; ++lane) {
                        const uint32_t current = even + lane;
                        if (current < nChunk_) {
                            const int64_t offset = RecordElem(current, kBt * kBt);
                            DataCopy(l1Attn_[lane], attnGm_[offset], kBt * kBt);
                            SetFlag<HardEvent::MTE2_MTE1>(2U + lane);
                        }
                    }
                    if (pair + 2U < GlobalPairs()) {
                        CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeAttnFlags[pair & 1U]);
                    }
                }
            } else {
                CrossCoreWaitFlag<0x0, PIPE_FIX>(kPipeAttnFlags[pair & 1U]);
                if (pair + 2U < GlobalPairs()) {
                    CrossCoreSetFlag<0x0, PIPE_FIX>(kPipeAttnFlags[pair & 1U]);
                }
            }
        }
        if (chunk > 0U && chunk <= nChunk_) {
            WaitFlag<HardEvent::M_MTE1>(1);
        }
        // The fused preparation and both C1 GEMMs use L0 resources disjoint from the previous O.
        // Its M_MTE1 token is consumed only at the first B3 reuse below.
        if (chunk < nChunk_) {
            const uint32_t slot = chunk & 1U;
            CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeKbgPairDone);
            WaitFlag<HardEvent::MTE2_MTE1>(slot);
            Sparse::LoadL1ToL0A(l1A_[slot], l0A_[0], kBt, kBt, false);
            // T's only L1 read is retired; the pair+1 GM->L1 copy may reuse the slot.
            SetFlag<HardEvent::MTE1_MTE2>(slot);
            // Interleave the two 128-column operands in each K fractal row.
            AscendC::LoadData2DParamsV2 pairLoad{};
            pairLoad.mStep = kBt / 16;
            pairLoad.kStep = kDim / 16;
            pairLoad.srcStride = kBt / 16;
            pairLoad.dstStride = 2 * kDim / 16;
            pairLoad.ifTranspose = true;
            AscendC::LoadData(l0BHalf_[0][16 * kDim], l1Kbg_[slot], pairLoad);
            AscendC::LoadData(l0BHalf_[0], l1Vb_[slot], pairLoad);
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::FIX_M>(0);
            WaitFlag<HardEvent::FIX_M>(1);
            Sparse::MmadL0ToL0C(l0A_[0], l0BHalf_[0], l0C0_, kBt, 2 * kDim, kBt, true);
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            Sparse::FixpipeBf16L1(l1W_[slot], l0C0_[kBt * kDim], kBt, kDim);
            SetFlag<HardEvent::FIX_M>(1);
            SetFlag<HardEvent::FIX_MTE1>(0);
        }
        if (chunk > 0U && chunk <= nChunk_) {
            const uint32_t chunkPrev = chunk - 1U;
            LocalTensor<float> qs = l0CQs_[chunkPrev & 1U];
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            Sparse::MmadL0ToL0C(l0APrime_, l0BHalf_[3], qs, kBt, kDim, kBt, false);
            SetFlag<HardEvent::M_MTE1>(0);
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            // Write all valid rows to BSND directly. No O staging in AIV UB.
            FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> output{};
            output.nSize = kDim;
            output.mSize = (kFull ? 32U : ChunkRows(chunkPrev));
            output.srcStride = kBt;
            output.dstStride = valueHeadNum_ * kDim;
            union { float f; uint32_t u; } bits;
            bits.f = scale_;
            output.deqScalar = static_cast<uint64_t>(bits.u);
            output.quantPre = scale_ == 0.f ? QuantMode_t::F322BF16 : QuantMode_t::QF322BF16_PRE;
            output.params.ndNum = 1;
            const int64_t row = batchIdx_ * static_cast<int64_t>(seqLen_) + vTokenBase_ - vHeadBase_ +
                                static_cast<int64_t>(chunkPrev) * kBt;
            const int64_t pos = (row * valueHeadNum_ + headIdx_) * kDim;
            Fixpipe<bfloat16_t, float, kStreamOutMode>(oGm_[pos], qs, output);
            SetFlag<HardEvent::FIX_M>(2 + 3 * static_cast<int32_t>(chunkPrev & 1U));
        }
        if (chunk >= nChunk_) {
            continue;
        }
        // Load QExp before waiting for W. For each H panel, publish VNew
        // before issuing the corresponding QExp@H output contribution.
        {
            const uint32_t slot = chunk & 1U;
            LocalTensor<float> qs = l0CQs_[chunk & 1U];
            CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeQPairDone);
            Sparse::LoadL1ToL0A(l1Qexp_[slot], l0A_[1], kBt, kDim, false);
            // Prefetch W into the retired T bank while waiting for the next H.
            WaitFlag<HardEvent::FIX_MTE1>(0);
            Sparse::LoadL1ToL0A(l1W_[slot], l0A_[0], kBt, kDim, false);
            if constexpr (!kFastInfer) {
                if (stateVFirst_ != 0) {
                    CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeHPairDone);
                    CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeHPairDone);
                } else {
                    CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeHPairDone);
                }
            } else {
                CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeHPairDone);
            }
            if constexpr (kFastInfer) {
                Sparse::LoadL1NzHCols(l1HPipe_[slot], l0BHalf_[2], 0);
            } else if (stateVFirst_ != 0) {
                Sparse::LoadL1NzHRows(l1HPipe_[slot], l0BHalf_[2], 0);
            } else {
                Sparse::LoadL1NzHCols(l1HPipe_[slot], l0BHalf_[2], 0);
            }
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            // Prioritize the recurrent panel. QS-C1 can run while FIX publishes VNew-C1.
            Sparse::MmadL0ToL0C(l0A_[0], l0BHalf_[2], l0C0_, kBt, 64, kDim, false);
            // Release FP32 rows to both AIVs now. Keep the BF16 conversion for the full tile.
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            Sparse::FixpipeHalfFp32(ubUF_[0], l0C0_[0], kBt, 64, kDim);
            CrossCoreSetFlag<0x2, PIPE_FIX>(kPipeVnewPairDone);
            // Same-parity O Fixpipe (two chunks back) must retire before reinit.
            WaitFlag<HardEvent::FIX_M>(2 + 3 * static_cast<int32_t>(chunk & 1U));
            Sparse::MmadL0ToL0C(l0A_[1], l0BHalf_[2], qs, kBt, 64, kDim, true);

            if constexpr (kFastInfer) {
                CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeHPairDone);
            } else if (stateVFirst_ == 0) {
                CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeHPairDone);
            }
            // Previous O used B3 for VNew. Prepare and both C1 GEMMs used disjoint L0
            // resources, so only now wait for it before loading the next H panel.
            WaitFlag<HardEvent::M_MTE1>(0);
            if constexpr (kFastInfer) {
                Sparse::LoadL1NzHCols(l1HPipe_[slot], l0BHalf_[3], 4);
            } else if (stateVFirst_ != 0) {
                Sparse::LoadL1NzHRows(l1HPipe_[slot], l0BHalf_[3], 4);
            } else {
                Sparse::LoadL1NzHCols(l1HPipe_[slot], l0BHalf_[3], 4);
            }
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            Sparse::MmadL0ToL0C(l0A_[0], l0BHalf_[3], l0C0_[kBt * 64], kBt, 64, kDim, false);
            SetFlag<HardEvent::M_MTE1>(0);
            // Publish the second FP32 half before converting both panels for O.
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            Sparse::FixpipeHalfFp32(ubUF_[64], l0C0_[64 * kBt], kBt, 64, kDim);
            CrossCoreSetFlag<0x2, PIPE_FIX>(kPipeVnewPairDone);
            Sparse::FixpipeBf16L1(l1Vn_, l0C0_, kBt, kDim);
            SetFlag<HardEvent::FIX_MTE1>(1);
            SetFlag<HardEvent::FIX_M>(0);

            Sparse::MmadL0ToL0C(l0A_[1], l0BHalf_[3], qs[kBt * 64], kBt, 64, kDim, true);
        }
        // Compute D by panel. APrime and VNew stay live for the next iteration.
        {
            const uint32_t slot = chunk & 1U;
            bool stateVFirst = false;
            if constexpr (!kFastInfer) {
                stateVFirst = stateVFirst_ != 0;
            }
            // D[:, panel] = A^T @ B[:, panel] with the full 128-row A loaded once:
            // [K,V] state uses A=K and B=VNewG; [V,K] uses A=VNewG and B=K, so its
            // D-C1 needs both VNewG halves. Each AIV receives its 64 state rows.
            constexpr uint32_t kPanelElems = static_cast<uint32_t>(kBt * 64);
            constexpr uint32_t kL0CPanelElems = static_cast<uint32_t>(kDim * 64);
            constexpr uint32_t kUbDPanelElems = 64U * 64U;
            // W@H releases L0A0. Preload the K operand before waiting for VNewG.
            WaitFlag<HardEvent::M_MTE1>(0);
            if (stateVFirst) {
                Sparse::LoadL1ToL0B(l1K_[slot], l0BHalf_[0], 64, kBt, true);
                CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeVgPairDone);
                CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeVgPairDone);
                Sparse::LoadL1ToL0A(l1Vg_, l0A_[0], kDim, kBt, true);
            } else {
                Sparse::LoadL1ToL0A(l1K_[slot], l0A_[0], kDim, kBt, true);
                CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeVgPairDone);
                Sparse::LoadL1ToL0B(l1Vg_, l0BHalf_[0], 64, kBt, true);
            }
            LocalTensor<bfloat16_t> dB = stateVFirst ? l1K_[slot] : l1Vg_;
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::FIX_M>(3);
            Sparse::MmadL0ToL0C(l0A_[0], l0BHalf_[0], l0CD_, kDim, 64, kBt, true);
            SetFlag<HardEvent::M_MTE1>(0);
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            Sparse::FixpipeHalfFp32UbNz(ubDF_, l0CD_, kDim, 64);
            SetFlag<HardEvent::FIX_M>(3);
            CrossCoreSetFlag<0x2, PIPE_FIX>(kPipeDPairDone);

            // APrime lands behind QExp in bank 1 while D-C2 waits for its operand.
            WaitFlag<HardEvent::MTE2_MTE1>(2U + slot);
            Sparse::LoadL1ToL0A(l1Attn_[slot], l0APrime_, kBt, kBt, false);
            SetFlag<HardEvent::MTE1_MTE2>(2U + slot);
            if (!stateVFirst) {
                CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeVgPairDone);
            }
            Sparse::LoadL1ToL0B(dB[kPanelElems], l0BHalf_[1], 64, kBt, true);
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::FIX_M>(4);
            Sparse::MmadL0ToL0C(l0A_[0], l0BHalf_[1], l0CD_[kL0CPanelElems], kDim, 64, kBt, true);
            // QS-C2 has released B3 for VNew. D-C2 may remain in flight and uses
            // different operands, so it need not delay the VNew load.
            WaitFlag<HardEvent::M_MTE1>(0);
            WaitFlag<HardEvent::FIX_MTE1>(1);
            Sparse::LoadL1ToL0B(l1Vn_, l0BHalf_[3], kDim, kBt, true);
            SetFlag<HardEvent::M_MTE1>(1);
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            Sparse::FixpipeHalfFp32UbNz(ubDF_[kUbDPanelElems], l0CD_[kL0CPanelElems], kDim, 64);
            SetFlag<HardEvent::FIX_M>(4);
            CrossCoreSetFlag<0x2, PIPE_FIX>(kPipeDPairDone);
        }
    }
    // Drain matrix-slot releases.
    if (nChunk_ >= 1U) {
        WaitFlag<HardEvent::MTE1_MTE2>(0);
        WaitFlag<HardEvent::MTE1_MTE2>(2);
    }
    if (nChunk_ >= 2U) {
        WaitFlag<HardEvent::MTE1_MTE2>(1);
        WaitFlag<HardEvent::MTE1_MTE2>(3);
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    for (uint32_t event = 0; event < kPipelineFixEventCount; ++event) {
        WaitFlag<HardEvent::FIX_M>(event);
    }
}

// Half-row input preparation, recurrent H/O stages and Consumer scheduling.
template <bool kFastInfer>
template <bool kFull>
__aicore__ inline void Kernel<kFastInfer>::RunPipelineConsumerAiv()
{
    const int64_t normOffset = sub_ * Sparse::kNormHalfElems;
    const auto normParams = DataCopyParams(kDim / 16, 16, 0, kHalfNzBlkStride - 16);
    const uint32_t pairs = GlobalPairs();
    Sparse::GenAuxMatrixVF(ubSh_, ubEye_);
    // Prime K/QExp credits for pairs 0/1.
    CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeQFlags[0]);
    if (pairs >= 2U) {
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
        // Gates/V first, initial state in flight behind them, chunk-0 operands
        // published before H.
        SetFlag<HardEvent::MTE3_V>(kPipeVbRelease);
        SetFlag<HardEvent::MTE3_V>(kPipeKbgRelease);
        // Issue chunk-0 gate inputs. Every gate-slot reload drains earlier Vector
        // readers (and the tail clear) before MTE2 overwrites the slot.
        {
            const uint32_t chunk = 0;
            const uint32_t slot = chunk % 3U;
            const int64_t token = vTokenBase_ + static_cast<int64_t>(chunk) * kBt;
            const uint32_t rows = (kFull ? 32U : ChunkRows(chunk));
            if (rows != static_cast<uint32_t>(kBt)) {
                Duplicate(ubGateG_[slot], 0.f, static_cast<uint32_t>(kBt));
                Duplicate(ubGateBeta_[slot], static_cast<bfloat16_t>(0), static_cast<uint32_t>(kBt));
            }
            SetFlag<HardEvent::V_MTE2>(5);
            WaitFlag<HardEvent::V_MTE2>(5);
            CopyGmToUbRelaxed(ubGateG_[slot], gGm_, token, rows);
            CopyGmToUbRelaxed(ubGateBeta_[slot], betaGm_, token, rows);
            SetFlag<HardEvent::MTE2_V>(7);
        }
        // Issue this AIV's chunk-0 V half.
        {
            const uint32_t chunk = 0;
            const uint32_t slot = chunk & 1U;
            const uint32_t row0 = sub_ * 16U;
            const uint32_t rows = (kFull ? 32U : ChunkRows(chunk));
            const uint32_t valid = kFull ? 16U : row0 < rows ? (rows - row0 < 16U ? rows - row0 : 16U) : 0U;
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
        // Prepare chunk-0 gates.
        {
            const uint32_t chunk = 0;
            const uint32_t slot = chunk % 3U;
            WaitFlag<HardEvent::MTE2_V>(7);
            if (!kFull && allowNegEigval_ != 0) {
                Sparse::ConsumerGateVF<true>(ubGateG_[slot], ubGateEg_[slot], ubGateBeta_[slot],
                                             ubGateBe_[slot], ubSh_, (kFull ? 32U : ChunkRows(chunk)));
            } else {
                Sparse::ConsumerGateVF<false>(ubGateG_[slot], ubGateEg_[slot], ubGateBeta_[slot],
                                              ubGateBe_[slot], ubSh_, (kFull ? 32U : ChunkRows(chunk)));
            }
        }
        // The initial-state GM read rides MTE2 event 2 behind gate/V(0). Its
        // staging (ubD_/ubNdF_) is idle until the first D Fixpipe.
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
        if (nChunk_ > 1U) {
            // Issue chunk-1 gate inputs.
            {
                const uint32_t chunk = 1;
                const uint32_t slot = chunk % 3U;
                const int64_t token = vTokenBase_ + static_cast<int64_t>(chunk) * kBt;
                const uint32_t rows = (kFull ? 32U : ChunkRows(chunk));
                if (rows != static_cast<uint32_t>(kBt)) {
                    Duplicate(ubGateG_[slot], 0.f, static_cast<uint32_t>(kBt));
                    Duplicate(ubGateBeta_[slot], static_cast<bfloat16_t>(0), static_cast<uint32_t>(kBt));
                }
                SetFlag<HardEvent::V_MTE2>(5);
                WaitFlag<HardEvent::V_MTE2>(5);
                CopyGmToUbRelaxed(ubGateG_[slot], gGm_, token, rows);
                CopyGmToUbRelaxed(ubGateBeta_[slot], betaGm_, token, rows);
                SetFlag<HardEvent::MTE2_V>(7);
            }
            // Issue this AIV's chunk-1 V half.
            {
                const uint32_t chunk = 1;
                const uint32_t slot = chunk & 1U;
                const uint32_t row0 = sub_ * 16U;
                const uint32_t rows = (kFull ? 32U : ChunkRows(chunk));
                const uint32_t valid = kFull ? 16U : row0 < rows ? (rows - row0 < 16U ? rows - row0 : 16U) : 0U;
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
        }
        // Compute chunk-0 Vb.
        {
            const uint32_t chunk = 0;
            const uint32_t vSlot = chunk & 1U;
            const uint32_t gateSlot = chunk % 3U;
            WaitFlag<HardEvent::MTE2_V>(3U + 3U * vSlot);
            WaitFlag<HardEvent::MTE3_V>(kPipeVbRelease);
            Sparse::ScaleRowsVF(ubVHalf_[vSlot], ubGateBe_[gateSlot],
                                reinterpret_cast<__ubuf__ bfloat16_t *>(ubVnz_.GetPhyAddr()), sub_ * 16U, 16U,
                                kHalfNzBlkStride);
            SetFlag<HardEvent::V_MTE2>(vSlot);
        }
        // Issue K/QExp for chunks 0 and 1 in their original K->QExp order.
        {
            const uint32_t chunk = 0;
            const uint32_t slot = chunk & 1U;
            WaitFlag<HardEvent::MTE3_MTE2>(1U + slot);
            CrossCoreWaitFlag<0x0, PIPE_MTE2>(kPipeQFlags[0]);
            DataCopy(cUbKnz_[slot], normKGm_[RecordElem(chunk, kNormRecordElems) + normOffset], normParams);

            // K readiness is per chunk parity. Consecutive K loads set different IDs;
            // Kbg waits only the ID belonging to its own chunk.
            SetFlag<HardEvent::MTE2_V>(slot);
        }
        {
            const uint32_t chunk = 0;
            const uint32_t slot = chunk & 1U;

            DataCopy(cUbQnz_[slot], normQGm_[RecordElem(chunk, kNormRecordElems) + normOffset], normParams);
            if (2U < pairs) {
                CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeQFlags[0]);
            }
            SetFlag<HardEvent::MTE2_MTE3>(4U + slot);
        }
        if (1U < nChunk_) {
            {
                const uint32_t chunk = 1;
                const uint32_t slot = chunk & 1U;
                WaitFlag<HardEvent::MTE3_MTE2>(1U + slot);
                DataCopy(cUbKnz_[slot], normKGm_[RecordElem(chunk, kNormRecordElems) + normOffset], normParams);
                SetFlag<HardEvent::MTE2_V>(slot);
            }
            {
                const uint32_t chunk = 1;
                const uint32_t slot = chunk & 1U;
                DataCopy(cUbQnz_[slot], normQGm_[RecordElem(chunk, kNormRecordElems) + normOffset], normParams);
                SetFlag<HardEvent::MTE2_MTE3>(4U + slot);
            }
        }
        // Compute chunk-0 Kbg.
        {
            const uint32_t chunk = 0;
            const uint32_t gateSlot = chunk % 3U;
            const uint32_t slot = chunk & 1U;
            WaitFlag<HardEvent::MTE2_V>(slot);
            WaitFlag<HardEvent::MTE3_V>(kPipeKbgRelease);
            Sparse::ScaleNz32VF(cUbKnz_[slot], ubKbg_, ubGateEg_[gateSlot], kBt + sub_ * 16U);
        }
        // Upload chunk-0 Vb/K/Kbg and forward QExp.
        {
            const uint32_t chunk = 0;
            const uint32_t slot = chunk & 1U;
            const uint32_t gateSlot = chunk % 3U;
            const uint32_t row0 = sub_ * 16U;
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            Sparse::CopyHalfNz32(l1Vb_[slot], ubVnz_, row0);
            SetFlag<HardEvent::MTE3_V>(kPipeVbRelease);
            Sparse::CopyHalfNz32(l1K_[slot], cUbKnz_[slot], row0);
            // The K UB slot is free for the chunk+2 normalized load right after
            // its own upload; it no longer trails the QExp upload.
            SetFlag<HardEvent::MTE3_MTE2>(1U + slot);
            Sparse::CopyHalfNz32(l1Kbg_[slot], ubKbg_, row0);
            SetFlag<HardEvent::MTE3_V>(kPipeKbgRelease);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeKbgPairDone);

            WaitFlag<HardEvent::MTE2_MTE3>(4U + slot);
            Sparse::CopyHalfNz32(l1Qexp_[slot], cUbQnz_[slot], row0);
            SetFlag<HardEvent::MTE3_MTE2>(3U + slot);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeQPairDone);
        }
        // Convert the initial state after the chunk-0 operands are published.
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
        WaitFlag<HardEvent::V_MTE3>(1);
        Sparse::CopyStatePanels32(l1HPipe_[0], ubState_, sub_, 0, kDim / 16);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeHPairDone);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeHPairDone);
    }
    for (uint32_t chunk = 0; chunk < (kFull ? nChunk_ : maxChunks_); ++chunk) {
        if (chunk < nChunk_) {
            const uint32_t next = chunk + 1U;
            const bool hasNext = next < nChunk_;
            const uint32_t nextGate = next % 3U;
            if (hasNext) {
                if (next > 1U) {
                    // Queue both reads before the current VNew waits. K can be
                    // consumed as soon as its own transfer finishes, independently of QExp.
                    const uint32_t slot = next & 1U;
                    const uint32_t pair = next >> 1U;
                    const uint32_t flag = pair & 1U;
                    const bool returnCredit = slot == 0U && pair + 2U < pairs;
                    const int64_t offset = RecordElem(next, kNormRecordElems) + normOffset;
                    WaitFlag<HardEvent::MTE3_MTE2>(1U + slot);

                    if (slot == 0U) {
                        CrossCoreWaitFlag<0x0, PIPE_MTE2>(kPipeQFlags[flag]);
                    }
                    DataCopy(cUbKnz_[slot], normKGm_[offset], normParams);

                    SetFlag<HardEvent::MTE2_V>(slot);

                    WaitFlag<HardEvent::MTE3_MTE2>(3U + slot);
                    DataCopy(cUbQnz_[slot], normQGm_[offset], normParams);
                    if (returnCredit) {
                        CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeQFlags[flag]);
                    }
                    SetFlag<HardEvent::MTE2_MTE3>(4U + slot);
                }
                // Prepare the next chunk's gates.
                {
                    const uint32_t slot = nextGate;
                    WaitFlag<HardEvent::MTE2_V>(7);
                    if (!kFull && allowNegEigval_ != 0) {
                        Sparse::ConsumerGateVF<true>(ubGateG_[slot], ubGateEg_[slot], ubGateBeta_[slot],
                                                     ubGateBe_[slot], ubSh_, (kFull ? 32U : ChunkRows(next)));
                    } else {
                        Sparse::ConsumerGateVF<false>(ubGateG_[slot], ubGateEg_[slot], ubGateBeta_[slot],
                                                      ubGateBe_[slot], ubSh_, (kFull ? 32U : ChunkRows(next)));
                    }
                }
                // Compute the next chunk's Vb.
                {
                    const uint32_t vSlot = next & 1U;
                    const uint32_t gateSlot = nextGate;
                    WaitFlag<HardEvent::MTE2_V>(3U + 3U * vSlot);
                    WaitFlag<HardEvent::MTE3_V>(kPipeVbRelease);
                    Sparse::ScaleRowsVF(ubVHalf_[vSlot], ubGateBe_[gateSlot],
                                        reinterpret_cast<__ubuf__ bfloat16_t *>(ubVnz_.GetPhyAddr()), sub_ * 16U, 16U,
                                        kHalfNzBlkStride);
                    SetFlag<HardEvent::V_MTE2>(vSlot);
                }
                // Compute the next chunk's Kbg.
                {
                    const uint32_t gateSlot = nextGate;
                    const uint32_t slot = next & 1U;
                    WaitFlag<HardEvent::MTE2_V>(slot);
                    WaitFlag<HardEvent::MTE3_V>(kPipeKbgRelease);
                    Sparse::ScaleNz32VF(cUbKnz_[slot], ubKbg_, ubGateEg_[gateSlot], kBt + sub_ * 16U);
                }
            }
            LocalTensor<float> decayNow = ubGateG_[chunk % 3U];
            const uint32_t row0 = sub_ * 16U;
            CrossCoreWaitFlag<0x2, PIPE_V>(kPipeVnewPairDone);
            Sparse::Right32NzVF(ubUF_, ubVg_, decayNow, row0, 0);
            SetFlag<HardEvent::V_MTE3>(4);
            WaitFlag<HardEvent::V_MTE3>(4);
            Sparse::CopyHalfNz32(l1Vg_, ubVg_, row0, 0, 64);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeVgPairDone);
            CrossCoreWaitFlag<0x2, PIPE_V>(kPipeVnewPairDone);
            Sparse::Right32NzVF(ubUF_, ubVg_, decayNow, row0, 64);
            SetFlag<HardEvent::V_MTE3>(4);
            WaitFlag<HardEvent::V_MTE3>(4);
            Sparse::CopyHalfNz32(l1Vg_, ubVg_, row0, 64, 64);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeVgPairDone);
            if (chunk + 2U < nChunk_) {
                // Issue gate inputs for chunk+2.
                {
                    const uint32_t current = chunk + 2U;
                    const uint32_t slot = current % 3U;
                    const int64_t token = vTokenBase_ + static_cast<int64_t>(current) * kBt;
                    const uint32_t rows = (kFull ? 32U : ChunkRows(current));
                    if (rows != static_cast<uint32_t>(kBt)) {
                        Duplicate(ubGateG_[slot], 0.f, static_cast<uint32_t>(kBt));
                        Duplicate(ubGateBeta_[slot], static_cast<bfloat16_t>(0), static_cast<uint32_t>(kBt));
                    }
                    SetFlag<HardEvent::V_MTE2>(5);
                    WaitFlag<HardEvent::V_MTE2>(5);
                    CopyGmToUbRelaxed(ubGateG_[slot], gGm_, token, rows);
                    CopyGmToUbRelaxed(ubGateBeta_[slot], betaGm_, token, rows);
                    SetFlag<HardEvent::MTE2_V>(7);
                }
                // Issue this AIV's V half for chunk+2.
                {
                    const uint32_t current = chunk + 2U;
                    const uint32_t slot = current & 1U;
                    const uint32_t rows = (kFull ? 32U : ChunkRows(current));
                    const uint32_t valid = kFull ? 16U : row0 < rows ? (rows - row0 < 16U ? rows - row0 : 16U) : 0U;
                    WaitFlag<HardEvent::V_MTE2>(slot);
                    if (valid < 16U) {
                        Duplicate(ubVHalf_[slot], static_cast<bfloat16_t>(0), 16U * kDim);
                        SetFlag<HardEvent::V_MTE2>(5);
                        WaitFlag<HardEvent::V_MTE2>(5);
                    }
                    if (valid > 0U) {
                        const int64_t token = vTokenBase_ + static_cast<int64_t>(current) * kBt + row0;
                        CopyGmToUbRelaxed(ubVHalf_[slot], vGm_, token * kDim, valid * kDim);
                    }
                    SetFlag<HardEvent::MTE2_V>(3U + 3U * slot);
                }
            }
            if (hasNext) {
                // Upload the next chunk's Vb/K/Kbg and forward QExp.
                const uint32_t slot = next & 1U;
                const uint32_t gateSlot = nextGate;
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                Sparse::CopyHalfNz32(l1Vb_[slot], ubVnz_, row0);
                SetFlag<HardEvent::MTE3_V>(kPipeVbRelease);
                Sparse::CopyHalfNz32(l1K_[slot], cUbKnz_[slot], row0);
                SetFlag<HardEvent::MTE3_MTE2>(1U + slot);
                Sparse::CopyHalfNz32(l1Kbg_[slot], ubKbg_, row0);
                SetFlag<HardEvent::MTE3_V>(kPipeKbgRelease);
                CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeKbgPairDone);

                WaitFlag<HardEvent::MTE2_MTE3>(4U + slot);
                Sparse::CopyHalfNz32(l1Qexp_[slot], cUbQnz_[slot], row0);
                SetFlag<HardEvent::MTE3_MTE2>(3U + slot);
                CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeQPairDone);
            }
            // Export the incoming state before either D panel updates it.
            if constexpr (!kFastInfer) {
                StoreH(chunk);
                FlushH();
            }
            // Apply both D panels and update/upload the recurrent state.
            {
                LocalTensor<float> decay = ubGateEg_[chunk % 3U][(kFull ? 32U : ChunkRows(chunk)) - 1U];
                CrossCoreWaitFlag<0x2, PIPE_V>(kPipeDPairDone);
                Sparse::UpdateStateHalf(ubStateF_, ubState_, ubDF_, decay, 0, hasNext, finalFp32_ != 0);
                SetFlag<HardEvent::V_MTE3>(1);
                if (hasNext) {
                    WaitFlag<HardEvent::V_MTE3>(1);
                    Sparse::CopyStatePanels32(l1HPipe_[next & 1U], ubState_, sub_, 0, 4);
                    CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeHPairDone);
                }

                CrossCoreWaitFlag<0x2, PIPE_V>(kPipeDPairDone);
                Sparse::UpdateStateHalf(ubStateF_, ubState_, ubDF_, decay, 8, hasNext, finalFp32_ != 0);
                SetFlag<HardEvent::V_MTE3>(2);
                if (hasNext) {
                    WaitFlag<HardEvent::V_MTE3>(2);
                    Sparse::CopyStatePanels32(l1HPipe_[next & 1U], ubState_, sub_, 4, 4);
                    CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeHPairDone);
                }
            }
        } else if ((chunk & 1U) == 0U) {
            CrossCoreWaitFlag<0x0, PIPE_MTE2>(kPipeQFlags[(chunk >> 1U) & 1U]);
            if ((chunk >> 1U) + 2U < pairs) {
                CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeQFlags[(chunk >> 1U) & 1U]);
            }
        }
    }
    if (nChunk_ >= 1U) {
        WaitFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(3);
    }
    if (nChunk_ >= 2U) {
        WaitFlag<HardEvent::V_MTE2>(1);
        WaitFlag<HardEvent::MTE3_MTE2>(4);
    }
    WaitFlag<HardEvent::MTE3_MTE2>(1);
    WaitFlag<HardEvent::MTE3_MTE2>(2);
    if (nChunk_ > 0U) {
        WaitFlag<HardEvent::MTE3_V>(kPipeVbRelease);
        WaitFlag<HardEvent::MTE3_V>(kPipeKbgRelease);
        // The BF16 final-state staging buffer aliases the H export tile.
        DrainExport();
        // Store the final state.
        const int64_t elem = StateElem();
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
}

// Extra blocks own no records. Mirror the consumer's mode-0 credits and
// use the maximum sequence length even when the last real sequence is short.
__aicore__ inline void JoinPairBarriers(uint32_t pairs, const uint16_t *flags)
{
    for (uint32_t p = 0; p < 2U && p < pairs; ++p) {
        CrossCoreSetFlag<0x0, PIPE_MTE2>(flags[p]);
    }
    for (uint32_t p = 0; p < pairs; ++p) {
        const uint16_t flag = flags[p & 1U];
        CrossCoreWaitFlag<0x0, PIPE_MTE2>(flag);
        if (p + 2U < pairs) {
            CrossCoreSetFlag<0x0, PIPE_MTE2>(flag);
        }
    }
}

__aicore__ inline bool JoinGeneralPadding(uint32_t tasks, uint32_t maxChunks)
{
    uint32_t block = GetBlockIdx();
    if ASCEND_IS_AIV {
        const uint32_t subNum = GetSubBlockNum();
        if (subNum > 0U) {
            block /= subNum;
        }
    }
    if ((block >> 1U) < tasks) {
        return false;
    }
    const uint32_t pairs = (maxChunks + 1U) >> 1U;
    if ASCEND_IS_AIC {
        JoinPairBarriers(pairs, kPipeAttnFlags);
    }
    if ASCEND_IS_AIV {
        JoinPairBarriers(pairs, kPipeQFlags);
    }
    return true;
}

#if FLA_GDN_CHUNK32_FIXPIPE_DECAY
#include "chunk_gated_delta_rule_fwd_chunk_32_stream.h"

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::ProcessAlignedStream()
{
    if (hasWork_) {
        if (isProducer_) {
            if ASCEND_IS_AIV {
                StreamSolve();
            }
            if ASCEND_IS_AIC {
                StreamWeights();
            }
        } else {
            if ASCEND_IS_AIV {
                StreamState();
            }
            if ASCEND_IS_AIC {
                StreamRecur();
            }
        }
        return;
    }
    if ASCEND_IS_AIC {
        JoinPairBarriers(nChunk_ / 2U, kPipeAttnFlags);
    }
}
#endif

// Producer/Consumer role dispatch.
template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::ProcessPipeline()
{
    if (!hasWork_) {
        return;
    }
#if FLA_GDN_CHUNK32_FIXPIPE_DECAY
    // Only fixed, even, complete chunks with no initial state or extra
    // exports beyond beta_eff may use per-channel Fixpipe scaling.
    if (kFastInfer && seqNum_ == 0U && hasInitial_ == 0U && batchSize_ == 1U &&
        nChunk_ == totalChunks_ && nChunk_ >= 64U && (nChunk_ & 1U) == 0U && tailRows_ == 0U) {
        if (isProducer_) {
            if ASCEND_IS_AIV {
                StreamSolve();
            }
            if ASCEND_IS_AIC {
                StreamWeights();
            }
        } else {
            if ASCEND_IS_AIV {
                StreamState();
            }
            if ASCEND_IS_AIC {
                StreamRecur();
            }
        }
        return;
    }
#endif
    if (isProducer_) {
        if ASCEND_IS_AIV {
            RunPipelineProducerAiv();
        }
        if ASCEND_IS_AIC {
            RunPipelineProducerAic();
        }
    } else if (kFastInfer && seqNum_ == 0U && tailRows_ == 0U) {
        if ASCEND_IS_AIV {
            RunPipelineConsumerAiv<true>();
        }
        if ASCEND_IS_AIC {
            RunPipelineConsumerAic<true>();
        }
    } else {
        if ASCEND_IS_AIV {
            RunPipelineConsumerAiv<false>();
        }
        if ASCEND_IS_AIC {
            RunPipelineConsumerAic<false>();
        }
    }
}
} // namespace GdnFwd32

#endif // CHUNK_GATED_DELTA_RULE_FWD_CHUNK_32_PIPELINE_H
