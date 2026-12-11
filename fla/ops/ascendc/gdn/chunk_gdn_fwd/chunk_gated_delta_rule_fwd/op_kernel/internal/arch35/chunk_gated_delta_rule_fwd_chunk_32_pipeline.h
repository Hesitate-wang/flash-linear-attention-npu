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

// Shared by the legacy PublishKFlag/PublishQFlag paths.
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
        // Normalize and publish K.
        {
            const uint32_t chunk = first;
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
            const uint32_t pair = chunk >> 1U;
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            Sparse::CopyPaddedNz32ToL1(l1PipeK_[PipelineL1Index(chunk)], pUbKHat_[slot]);
            CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagQk);
            DataCopy(normKGm_[RecordElem(chunk, kNz32Elems)], pUbKHat_[slot], kNz32Elems);
            if (pair >= 2U) {
                CrossCoreWaitFlag<0x0, PIPE_MTE3>(kPipeKFlags[(pair - 2U) & 1U]);
            }
            CrossCoreSetFlag<0x0, PIPE_MTE3>(kPipeKFlags[pair & 1U]);
            if constexpr (!kFastInfer) {
                if (outL2_ != 0 && KeyOwner()) {
                    Sparse::StoreHat(kHatGm_, kRstdGm_, pUbK_[slot], pUbRstd_[gateSlot],
                                     qTokenBase_ + static_cast<int64_t>(chunk) * kBt, ChunkRows(chunk));
                    SetFlag<HardEvent::MTE3_V>(7);
                    WaitFlag<HardEvent::MTE3_V>(7);
                }
            }
        }
        // Produce the gate ratios.
        {
            const uint32_t chunk = first;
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
        // Normalize and publish Q.
        {
            const uint32_t chunk = first;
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
            const uint32_t pair = chunk >> 1U;
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            Sparse::CopyPaddedNz32ToL1(l1PipeQ_[PipelineL1Index(chunk)], pUbQHat_[slot]);
            CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagQ);
            DataCopy(normQGm_[RecordElem(chunk, kNz32Elems)], pUbQHat_[slot], kNz32Elems);
            if (pair >= 2U) {
                CrossCoreWaitFlag<0x0, PIPE_MTE3>(kPipeQFlags[(pair - 2U) & 1U]);
            }
            CrossCoreSetFlag<0x0, PIPE_MTE3>(kPipeQFlags[pair & 1U]);
            if constexpr (!kFastInfer) {
                if (outL2_ != 0 && KeyOwner()) {
                    Sparse::StoreHat(qHatGm_, qRstdGm_, pUbQ_[slot], pUbRstd_[gateSlot],
                                     qTokenBase_ + static_cast<int64_t>(chunk) * kBt, ChunkRows(chunk));
                    SetFlag<HardEvent::MTE3_V>(7);
                    WaitFlag<HardEvent::MTE3_V>(7);
                }
            }
        }
        // K/Q L1 and GM records are dead before normalized UB becomes L/X.
        SetFlag<HardEvent::MTE3_V>((first >> 1U) & 1U);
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
                // Normalize and publish the next K.
                {
                    const uint32_t next = chunk + 2U;
                    const uint32_t slot = (next >> 1U) & 1U;
                    const uint32_t gateSlot = (next >> 1U) % 3U;
                    WaitFlag<HardEvent::MTE2_V>(static_cast<int32_t>(slot * 3U));
                    if constexpr (kFastInfer) {
                        Sparse::L2NormNzVF(pUbK_[slot], pUbKHat_[slot]);
                    } else if (outL2_ != 0 && KeyOwner()) {
                        Sparse::L2NormNzExportVF(pUbK_[slot], pUbKHat_[slot], pUbRstd_[gateSlot]);
                    } else {
                        Sparse::L2NormNzVF(pUbK_[slot], pUbKHat_[slot]);
                    }
                    const uint32_t pair = next >> 1U;
                    SetFlag<HardEvent::V_MTE3>(0);
                    WaitFlag<HardEvent::V_MTE3>(0);
                    Sparse::CopyPaddedNz32ToL1(l1PipeK_[PipelineL1Index(next)], pUbKHat_[slot]);
                    CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagQk);
                    DataCopy(normKGm_[RecordElem(next, kNz32Elems)], pUbKHat_[slot], kNz32Elems);
                    if (pair >= 2U) {
                        CrossCoreWaitFlag<0x0, PIPE_MTE3>(kPipeKFlags[(pair - 2U) & 1U]);
                    }
                    CrossCoreSetFlag<0x0, PIPE_MTE3>(kPipeKFlags[pair & 1U]);
                    if constexpr (!kFastInfer) {
                        if (outL2_ != 0 && KeyOwner()) {
                            Sparse::StoreHat(kHatGm_, kRstdGm_, pUbK_[slot], pUbRstd_[gateSlot],
                                             qTokenBase_ + static_cast<int64_t>(next) * kBt, ChunkRows(next));
                            SetFlag<HardEvent::MTE3_V>(7);
                            WaitFlag<HardEvent::MTE3_V>(7);
                        }
                    }
                }
                // Produce the next gate ratios.
                {
                    const uint32_t next = chunk + 2U;
                    const uint32_t slot = (next >> 1U) & 1U;
                    const uint32_t gateSlot = (next >> 1U) % 3U;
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
                        const int64_t token = vTokenBase_ + static_cast<int64_t>(next) * kBt;
                        const uint32_t rows = ChunkRows(next);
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
                // Normalize and publish the next Q.
                {
                    const uint32_t next = chunk + 2U;
                    const uint32_t slot = (next >> 1U) & 1U;
                    const uint32_t gateSlot = (next >> 1U) % 3U;
                    WaitFlag<HardEvent::MTE2_V>(static_cast<int32_t>(slot * 3U + 2U));
                    if constexpr (kFastInfer) {
                        Sparse::L2NormNzVF(pUbQ_[slot], pUbQHat_[slot]);
                    } else if (outL2_ != 0 && KeyOwner()) {
                        Sparse::L2NormNzExportVF(pUbQ_[slot], pUbQHat_[slot], pUbRstd_[gateSlot]);
                    } else {
                        Sparse::L2NormNzVF(pUbQ_[slot], pUbQHat_[slot]);
                    }
                    const uint32_t pair = next >> 1U;
                    SetFlag<HardEvent::V_MTE3>(0);
                    WaitFlag<HardEvent::V_MTE3>(0);
                    Sparse::CopyPaddedNz32ToL1(l1PipeQ_[PipelineL1Index(next)], pUbQHat_[slot]);
                    CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagQ);
                    DataCopy(normQGm_[RecordElem(next, kNz32Elems)], pUbQHat_[slot], kNz32Elems);
                    if (pair >= 2U) {
                        CrossCoreWaitFlag<0x0, PIPE_MTE3>(kPipeQFlags[(pair - 2U) & 1U]);
                    }
                    CrossCoreSetFlag<0x0, PIPE_MTE3>(kPipeQFlags[pair & 1U]);
                    if constexpr (!kFastInfer) {
                        if (outL2_ != 0 && KeyOwner()) {
                            Sparse::StoreHat(qHatGm_, qRstdGm_, pUbQ_[slot], pUbRstd_[gateSlot],
                                             qTokenBase_ + static_cast<int64_t>(next) * kBt, ChunkRows(next));
                            SetFlag<HardEvent::MTE3_V>(7);
                            WaitFlag<HardEvent::MTE3_V>(7);
                        }
                    }
                }
                // K/Q L1 and GM records are dead before normalized UB becomes L/X.
                SetFlag<HardEvent::MTE3_V>(((chunk + 2U) >> 1U) & 1U);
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
                CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeTPairDone);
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
                CrossCoreWaitFlag<0x4, PIPE_V>(kFlagAttn);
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
        CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeTPairDone);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeAttnPairDone);
    }
    // Return normalized K/Q credits for all remaining global pairs and drain them.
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
        }
        for (uint32_t lane = 0; lane < 2U; ++lane) {
            const uint32_t chunk = 2U * pair + lane;
            if (chunk < nChunk_) {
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
                // Load the T pair.
                {
                    const uint32_t even = 2U * pair;
                    CrossCoreWaitFlag<0x0, PIPE_MTE2>(kPipeTFlags[pair & 1U]);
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
                    if (pair + 2U < GlobalPairs()) {
                        CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeTFlags[pair & 1U]);
                    }
                }
                // Load the APrime pair.
                {
                    const uint32_t even = 2U * pair;
                    CrossCoreWaitFlag<0x0, PIPE_MTE2>(kPipeAttnFlags[pair & 1U]);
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
        // T@Kbg/T@Vb and QS-C1 use L0 resources disjoint from the previous O.
        // Its M_MTE1 token is consumed only at the first B3 reuse below.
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
            CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeVbPairDone);
            Sparse::LoadL1ToL0B(l1Vb_[slot], l0BHalf_[1], kDim, kBt, true);
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            Sparse::FixpipeBf16L1(l1W_[slot], l0C1_, kBt, kDim);
            SetFlag<HardEvent::FIX_M>(1);
            // Consumed before the W L1->L0A load below.
            SetFlag<HardEvent::FIX_MTE1>(0);

            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::FIX_M>(0);
            Sparse::MmadL0ToL0C(l0A_[0], l0BHalf_[1], l0C0_, kBt, kDim, kBt, true);
            // T@Vb keeps bank 0 and l0C0 live until W@H accumulates onto U. Its
            // completion is consumed below, so QS issues under it.
            SetFlag<HardEvent::M_FIX>(0);
        }
        // QExp sits in L0A bank 1 and the two H panels keep their own L0B slots,
        // so neither load waits for the in-flight T@Vb.
        {
            const uint32_t slot = chunk & 1U;
            LocalTensor<float> qs = l0CQs_[chunk & 1U];
            CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeQPairDone);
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
            Sparse::LoadL1ToL0A(l1Qexp_[slot], l0A_[1], kBt, kDim, false);
            if constexpr (kFastInfer) {
                Sparse::LoadL1NzHCols(l1HPipe_[slot], l0BHalf_[2], 0);
            } else if (stateVFirst_ != 0) {
                Sparse::LoadL1NzHRows(l1HPipe_[slot], l0BHalf_[2], 0);
            } else {
                Sparse::LoadL1NzHCols(l1HPipe_[slot], l0BHalf_[2], 0);
            }
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            // Same-parity O Fixpipe (two chunks back) must retire before reinit.
            WaitFlag<HardEvent::FIX_M>(2 + 3 * static_cast<int32_t>(chunk & 1U));
            Sparse::MmadL0ToL0C(l0A_[1], l0BHalf_[2], qs, kBt, 64, kDim, true);

            if constexpr (kFastInfer) {
                CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeHPairDone);
            } else if (stateVFirst_ == 0) {
                CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeHPairDone);
            }
            // Previous O used B3 for VNew. Prepare and QS-C1 used disjoint L0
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
            Sparse::MmadL0ToL0C(l0A_[1], l0BHalf_[3], qs[kBt * 64], kBt, 64, kDim, true);
        }
        // W@H by H panel -> VNew halves; D by state-column panel, where D-C1
        // needs only VNewG-C1 for [K,V] state; then the full O.
        {
            const uint32_t slot = chunk & 1U;
            LocalTensor<float> qs = l0CQs_[chunk & 1U];
            bool stateVFirst = false;
            if constexpr (!kFastInfer) {
                stateVFirst = stateVFirst_ != 0;
            }
            WaitFlag<HardEvent::M_FIX>(0);
            // T@Vb's M_FIX above already retired its L0A read, so W may overwrite A0
            // without a local M_MTE1(0) set/wait self-drain. The M_MTE1(0) token stays
            // pair-granular: QS consumes the previous O's release, and the two sets
            // below release A0 for D and B3/O for the next chunk.
            WaitFlag<HardEvent::FIX_MTE1>(0);
            Sparse::LoadL1ToL0A(l1W_[slot], l0A_[0], kBt, kDim, false);
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            Sparse::MmadL0ToL0C(l0A_[0], l0BHalf_[2], l0C0_, kBt, 64, kDim, false);
            // Emit W@H panel 0: FP32 rows to each AIV for VNewG, BF16 NZ to L1 for O.
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            Sparse::FixpipeHalfFp32(ubUF_[0], l0C0_[0], kBt, 64, kDim);
            CrossCoreSetFlag<0x2, PIPE_FIX>(kPipeVnewPairDone);
            Sparse::FixpipeBf16L1(l1Vn_[0], l0C0_[0], kBt, 64);

            // C1/C2 share A0 and disjoint halves of C0. C1's Fixpipe has retired its
            // Mmad, so C2 needs no extra M_MTE1/MTE1_M round trip before issue.
            Sparse::MmadL0ToL0C(l0A_[0], l0BHalf_[3], l0C0_[kBt * 64], kBt, 64, kDim, false);
            SetFlag<HardEvent::M_MTE1>(0);
            // Emit W@H panel 1. C2's event also covers C1 on the ordered FIX pipe.
            // C0 uses event 1 so the independent W-ready event 0 is not overwritten.
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            Sparse::FixpipeHalfFp32(ubUF_[64], l0C0_[64 * kBt], kBt, 64, kDim);
            CrossCoreSetFlag<0x2, PIPE_FIX>(kPipeVnewPairDone);
            Sparse::FixpipeBf16L1(l1Vn_[64 * kBt], l0C0_[64 * kBt], kBt, 64);
            SetFlag<HardEvent::FIX_MTE1>(1);
            SetFlag<HardEvent::FIX_M>(0);

            // D[:, panel] = A^T @ B[:, panel] with the full 128-row A loaded once:
            // [K,V] state uses A=K and B=VNewG; [V,K] uses A=VNewG and B=K, so its
            // D-C1 needs both VNewG halves. Each AIV receives its 64 state rows.
            constexpr uint32_t kPanelElems = static_cast<uint32_t>(kBt * 64);
            constexpr uint32_t kL0CPanelElems = static_cast<uint32_t>(kDim * 64);
            constexpr uint32_t kUbDPanelElems = 64U * 64U;
            LocalTensor<bfloat16_t> dA = stateVFirst ? l1Vg_ : l1K_[slot];
            LocalTensor<bfloat16_t> dB = stateVFirst ? l1K_[slot] : l1Vg_;
            CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeVgPairDone);
            if (stateVFirst) {
                CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeVgPairDone);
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
            CrossCoreSetFlag<0x2, PIPE_FIX>(kPipeDPairDone);

            WaitFlag<HardEvent::M_MTE1>(1);
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            Sparse::MmadL0ToL0C(l0APrime_, l0BHalf_[3], qs, kBt, kDim, kBt, false);
            SetFlag<HardEvent::M_MTE1>(0);
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            Sparse::FixpipeHalfBf16(ubO_, qs, kBt, kDim, scale_);
            SetFlag<HardEvent::FIX_M>(2 + 3 * static_cast<int32_t>(chunk & 1U));
            CrossCoreSetFlag<0x2, PIPE_FIX>(kPipeOPairDone);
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
        // Gates/V first, initial state in flight behind them, chunk-0 operands
        // published before H.
        SetFlag<HardEvent::MTE3_V>(kPipeVbRelease);
        SetFlag<HardEvent::MTE3_V>(kPipeKbgRelease);
        SetFlag<HardEvent::MTE3_V>(kPipeQexpRelease);
        // Issue chunk-0 gate inputs. Every gate-slot reload drains earlier Vector
        // readers (and the tail clear) before MTE2 overwrites the slot.
        {
            const uint32_t chunk = 0;
            const uint32_t slot = chunk % 3U;
            const int64_t token = vTokenBase_ + static_cast<int64_t>(chunk) * kBt;
            const uint32_t rows = ChunkRows(chunk);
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
        // Prepare chunk-0 gates.
        {
            const uint32_t chunk = 0;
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
                const uint32_t rows = ChunkRows(chunk);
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
        // Issue normalized K/Q for chunks 0 and 1 in their original K->Q order.
        {
            const uint32_t chunk = 0;
            const uint32_t slot = chunk & 1U;
            WaitFlag<HardEvent::MTE3_MTE2>(1U + slot);
            const int64_t rowOffset = static_cast<int64_t>(sub_) * 16 * 16;
            const auto params = DataCopyParams(kDim / 16, 16, 17, 1);
            CrossCoreWaitFlag<0x0, PIPE_MTE2>(kPipeKFlags[0]);
            DataCopy(cUbKnz_[slot], normKGm_[RecordElem(chunk, kNz32Elems) + rowOffset], params);
            if (2U < GlobalPairs()) {
                CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeKFlags[0]);
            }
            // K readiness is per chunk parity. Consecutive K loads set different IDs;
            // Kbg waits only the ID belonging to its own chunk.
            SetFlag<HardEvent::MTE2_V>(slot);
        }
        {
            const uint32_t chunk = 0;
            const uint32_t slot = chunk & 1U;
            const int64_t rowOffset = static_cast<int64_t>(sub_) * 16 * 16;
            const auto params = DataCopyParams(kDim / 16, 16, 17, 1);
            CrossCoreWaitFlag<0x0, PIPE_MTE2>(kPipeQFlags[0]);
            DataCopy(cUbQnz_[slot], normQGm_[RecordElem(chunk, kNz32Elems) + rowOffset], params);
            if (2U < GlobalPairs()) {
                CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeQFlags[0]);
            }
            SetFlag<HardEvent::MTE2_V>(4U + slot);
        }
        if (1U < nChunk_) {
            {
                const uint32_t chunk = 1;
                const uint32_t slot = chunk & 1U;
                WaitFlag<HardEvent::MTE3_MTE2>(1U + slot);
                const int64_t rowOffset = static_cast<int64_t>(sub_) * 16 * 16;
                const auto params = DataCopyParams(kDim / 16, 16, 17, 1);
                DataCopy(cUbKnz_[slot], normKGm_[RecordElem(chunk, kNz32Elems) + rowOffset], params);
                SetFlag<HardEvent::MTE2_V>(slot);
            }
            {
                const uint32_t chunk = 1;
                const uint32_t slot = chunk & 1U;
                const int64_t rowOffset = static_cast<int64_t>(sub_) * 16 * 16;
                const auto params = DataCopyParams(kDim / 16, 16, 17, 1);
                DataCopy(cUbQnz_[slot], normQGm_[RecordElem(chunk, kNz32Elems) + rowOffset], params);
                SetFlag<HardEvent::MTE2_V>(4U + slot);
            }
        }
        // Compute chunk-0 Kbg.
        {
            const uint32_t chunk = 0;
            const uint32_t gateSlot = chunk % 3U;
            const uint32_t slot = chunk & 1U;
            WaitFlag<HardEvent::MTE2_V>(slot);
            WaitFlag<HardEvent::MTE3_V>(kPipeKbgRelease);
            Sparse::ScaleNz32VF<true, true>(cUbKnz_[slot], ubKbg_, ubGateEg_[gateSlot], ubGateBe_[gateSlot],
                                            sub_ * 16U, 16U, kHalfNzBlkStride);
        }
        // Upload chunk-0 Vb/K/Kbg and consume normalized Q into QExp.
        {
            const uint32_t chunk = 0;
            const uint32_t slot = chunk & 1U;
            const uint32_t gateSlot = chunk % 3U;
            const uint32_t row0 = sub_ * 16U;
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            Sparse::CopyHalfNz32(l1Vb_[slot], ubVnz_, row0);
            SetFlag<HardEvent::MTE3_V>(kPipeVbRelease);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeVbPairDone);
            Sparse::CopyHalfNz32(l1K_[slot], cUbKnz_[slot], row0);
            // The K UB slot is free for the chunk+2 normalized load right after
            // its own upload; it no longer trails the QExp upload.
            SetFlag<HardEvent::MTE3_MTE2>(1U + slot);
            Sparse::CopyHalfNz32(l1Kbg_[slot], ubKbg_, row0);
            SetFlag<HardEvent::MTE3_V>(kPipeKbgRelease);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeKbgPairDone);

            WaitFlag<HardEvent::MTE2_V>(4U + slot);
            WaitFlag<HardEvent::MTE3_V>(kPipeQexpRelease);
            Sparse::ScaleNz32VF<false, false>(cUbQnz_[slot], ubQexp_, ubGateEg_[gateSlot], ubGateBe_[gateSlot],
                                              sub_ * 16U, 16U, kHalfNzBlkStride);
            // QExp's Vector read is the Q UB slot's last use.
            SetFlag<HardEvent::V_MTE2>(3U + slot);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            Sparse::CopyHalfNz32(l1Qexp_[slot], ubQexp_, row0);
            SetFlag<HardEvent::MTE3_V>(kPipeQexpRelease);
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
        if constexpr (!kFastInfer) {
            if (outH_ != 0) {
                SetFlag<HardEvent::MTE3_V>(6);
                stateReadLive_ = 1;
            }
        }
        // Prepare chunk-0 decay. Choose the safe reciprocal path from the valid
        // cumsum range, then read this chunk's actual last energy.
        {
            const uint32_t chunk = 0;
            const uint32_t slot = chunk % 3U;
            const uint32_t rows = ChunkRows(chunk);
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
    }
    for (uint32_t chunk = 0; chunk < maxChunks_; ++chunk) {
        const bool valid = chunk < nChunk_;
        const uint32_t next = chunk + 1U;
        if (valid) {
            if (next < nChunk_) {
                if ((next & 1U) == 0U) {
                    // load the next even chunk's normalized K.
                    const uint32_t slot = next & 1U;
                    WaitFlag<HardEvent::MTE3_MTE2>(1U + slot);
                    const int64_t rowOffset = static_cast<int64_t>(sub_) * 16 * 16;
                    const auto params = DataCopyParams(kDim / 16, 16, 17, 1);
                    CrossCoreWaitFlag<0x0, PIPE_MTE2>(kPipeKFlags[(next >> 1U) & 1U]);
                    DataCopy(cUbKnz_[slot], normKGm_[RecordElem(next, kNz32Elems) + rowOffset], params);
                    if ((next >> 1U) + 2U < GlobalPairs()) {
                        CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeKFlags[(next >> 1U) & 1U]);
                    }
                    SetFlag<HardEvent::MTE2_V>(slot);
                }
                // Prepare the next chunk's gates.
                {
                    const uint32_t slot = next % 3U;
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
                if ((next & 1U) == 0U && next + 1U < nChunk_) {
                    // load the following odd chunk's normalized K.
                    const uint32_t current = next + 1U;
                    const uint32_t slot = current & 1U;
                    WaitFlag<HardEvent::MTE3_MTE2>(1U + slot);
                    const int64_t rowOffset = static_cast<int64_t>(sub_) * 16 * 16;
                    const auto params = DataCopyParams(kDim / 16, 16, 17, 1);
                    DataCopy(cUbKnz_[slot], normKGm_[RecordElem(current, kNz32Elems) + rowOffset], params);
                    SetFlag<HardEvent::MTE2_V>(slot);
                }
                // Compute the next chunk's Vb.
                {
                    const uint32_t vSlot = next & 1U;
                    const uint32_t gateSlot = next % 3U;
                    WaitFlag<HardEvent::MTE2_V>(3U + 3U * vSlot);
                    WaitFlag<HardEvent::MTE3_V>(kPipeVbRelease);
                    Sparse::ScaleRowsVF(ubVHalf_[vSlot], ubGateBe_[gateSlot],
                                        reinterpret_cast<__ubuf__ bfloat16_t *>(ubVnz_.GetPhyAddr()), sub_ * 16U, 16U,
                                        kHalfNzBlkStride);
                    SetFlag<HardEvent::V_MTE2>(vSlot);
                }
                // Compute the next chunk's Kbg.
                {
                    const uint32_t gateSlot = next % 3U;
                    const uint32_t slot = next & 1U;
                    WaitFlag<HardEvent::MTE2_V>(slot);
                    WaitFlag<HardEvent::MTE3_V>(kPipeKbgRelease);
                    Sparse::ScaleNz32VF<true, true>(cUbKnz_[slot], ubKbg_, ubGateEg_[gateSlot], ubGateBe_[gateSlot],
                                                    sub_ * 16U, 16U, kHalfNzBlkStride);
                }
            }
            if constexpr (!kFastInfer) {
                if (outH_ != 0) {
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
            if (next < nChunk_ && (next & 1U) == 0U) {
                // Issue the next even chunk's normalized Q.
                {
                    const uint32_t slot = next & 1U;
                    const int64_t rowOffset = static_cast<int64_t>(sub_) * 16 * 16;
                    const auto params = DataCopyParams(kDim / 16, 16, 17, 1);
                    CrossCoreWaitFlag<0x0, PIPE_MTE2>(kPipeQFlags[(next >> 1U) & 1U]);
                    if (next >= 2U) {
                        WaitFlag<HardEvent::V_MTE2>(3U + slot);
                    }
                    DataCopy(cUbQnz_[slot], normQGm_[RecordElem(next, kNz32Elems) + rowOffset], params);
                    if ((next >> 1U) + 2U < GlobalPairs()) {
                        CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeQFlags[(next >> 1U) & 1U]);
                    }
                    SetFlag<HardEvent::MTE2_V>(4U + slot);
                }
                if (next + 1U < nChunk_) {
                    // Issue the following odd chunk's normalized Q.
                    const uint32_t current = next + 1U;
                    const uint32_t slot = current & 1U;
                    const int64_t rowOffset = static_cast<int64_t>(sub_) * 16 * 16;
                    const auto params = DataCopyParams(kDim / 16, 16, 17, 1);
                    if (current >= 2U) {
                        WaitFlag<HardEvent::V_MTE2>(3U + slot);
                    }
                    DataCopy(cUbQnz_[slot], normQGm_[RecordElem(current, kNz32Elems) + rowOffset], params);
                    SetFlag<HardEvent::MTE2_V>(4U + slot);
                }
            }
            if (chunk + 2U < nChunk_) {
                // Issue gate inputs for chunk+2.
                {
                    const uint32_t current = chunk + 2U;
                    const uint32_t slot = current % 3U;
                    const int64_t token = vTokenBase_ + static_cast<int64_t>(current) * kBt;
                    const uint32_t rows = ChunkRows(current);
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
                    const uint32_t rows = ChunkRows(current);
                    const uint32_t valid = row0 < rows ? (rows - row0 < 16U ? rows - row0 : 16U) : 0U;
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
            if (next < nChunk_) {
                // Upload the next chunk's Vb/K/Kbg and consume normalized Q.
                const uint32_t slot = next & 1U;
                const uint32_t gateSlot = next % 3U;
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                Sparse::CopyHalfNz32(l1Vb_[slot], ubVnz_, row0);
                SetFlag<HardEvent::MTE3_V>(kPipeVbRelease);
                CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeVbPairDone);
                Sparse::CopyHalfNz32(l1K_[slot], cUbKnz_[slot], row0);
                SetFlag<HardEvent::MTE3_MTE2>(1U + slot);
                Sparse::CopyHalfNz32(l1Kbg_[slot], ubKbg_, row0);
                SetFlag<HardEvent::MTE3_V>(kPipeKbgRelease);
                CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeKbgPairDone);

                WaitFlag<HardEvent::MTE2_V>(4U + slot);
                WaitFlag<HardEvent::MTE3_V>(kPipeQexpRelease);
                Sparse::ScaleNz32VF<false, false>(cUbQnz_[slot], ubQexp_, ubGateEg_[gateSlot], ubGateBe_[gateSlot],
                                                  sub_ * 16U, 16U, kHalfNzBlkStride);
                SetFlag<HardEvent::V_MTE2>(3U + slot);
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                Sparse::CopyHalfNz32(l1Qexp_[slot], ubQexp_, row0);
                SetFlag<HardEvent::MTE3_V>(kPipeQexpRelease);
                CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeQPairDone);
            }
            // Apply both D panels and update/upload the recurrent state.
            {
                const bool upload = chunk + 1U < nChunk_;
                const float decay = pipelineDecay_;
                bool holdH = false;
                if constexpr (!kFastInfer) {
                    holdH = stateVFirst_ != 0 && outH_ != 0;
                }
                CrossCoreWaitFlag<0x2, PIPE_V>(kPipeDPairDone);
                Sparse::SaxpyStateVF(ubStateF_, ubState_, ubDF_, decay, 0, 8);
                SetFlag<HardEvent::V_MTE3>(1);
                if (upload) {
                    WaitFlag<HardEvent::V_MTE3>(1);
                    Sparse::CopyStatePanels32(l1HPipe_[(chunk + 1U) & 1U], ubState_, sub_, 0, 4);
                    if (!holdH) {
                        CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeHPairDone);
                    }
                    // Prepare the next chunk's decay while the second D panel is pending.
                    const uint32_t slot = (chunk + 1U) % 3U;
                    const uint32_t rows = ChunkRows(chunk + 1U);
                    pipelineUseDiff_ = !Sparse::GateRatioSafe(ubGateEg_[slot][kEgPrefix], ubScratch_, rows);
                    pipelineDecay_ = ubGateEg_[slot].GetValue(rows - 1U);
                    if (pipelineUseDiff_) {
                        Sparse::VnewDecayVF<true>(ubGateG_[slot], ubGateEg_[slot]);
                    } else {
                        Sparse::VnewDecayVF<false>(ubGateG_[slot], ubGateEg_[slot]);
                    }
                }

                CrossCoreWaitFlag<0x2, PIPE_V>(kPipeDPairDone);
                Sparse::SaxpyStateVF(ubStateF_, ubState_, ubDF_, decay, 8, 8);
                SetFlag<HardEvent::V_MTE3>(2);
                if (upload) {
                    WaitFlag<HardEvent::V_MTE3>(2);
                    Sparse::CopyStatePanels32(l1HPipe_[(chunk + 1U) & 1U], ubState_, sub_, 4, 4);
                    if (!holdH) {
                        CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeHPairDone);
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
                        CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeHPairDone);
                        CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeHPairDone);
                    }
                }
            }
            CrossCoreWaitFlag<0x2, PIPE_MTE3>(kPipeOPairDone);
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
