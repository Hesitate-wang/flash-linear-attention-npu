/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */

// Half-row input preparation, recurrent H/O stages and Consumer scheduling.
#ifndef GDN_CHUNK32_SPARSE_CONSUMER_H
#define GDN_CHUNK32_SPARSE_CONSUMER_H

#include "sparse_sync.h"

namespace GdnFwd32 {
using namespace AscendC;

// Implementation fragment: include through ../chunk_gated_delta_rule_fwd_chunk32/chunk_gated_delta_rule_fwd_32.h.

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::PreparePipelineDecay(uint32_t chunk)
{
    const uint32_t slot = chunk % 3U;
    pipelineDecay_ = DecayOf(ubGateEg_[slot], pipelineUseDiff_);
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
        IssueInitial(StateElem(), 2);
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
                reinterpret_cast<__ubuf__ bfloat16_t *>(ubVnz_.GetPhyAddr()),
                sub_ * 16U, 16U, kHalfNzBlkStride);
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
        JoinPipeNormalized(chunk >> 1U, true);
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
        JoinPipeNormalized(chunk >> 1U, false);
    }
    if (chunk >= 2U) {
        WaitFlag<HardEvent::V_MTE2>(3U + slot);
    }
    DataCopy(cUbQnz_[slot], normQGm_[RecordElem(chunk, kNz32Elems) + rowOffset], params);
    SetFlag<HardEvent::MTE2_V>(4U + slot);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::IssuePipelineNormalizedKPair(uint32_t chunk)
{
    IssuePipelineNormalizedK(chunk);
    if (chunk + 1U < nChunk_) {
        IssuePipelineNormalizedK(chunk + 1U);
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::IssuePipelineNormalizedQPair(uint32_t chunk)
{
    IssuePipelineNormalizedQ(chunk);
    if (chunk + 1U < nChunk_) {
        IssuePipelineNormalizedQ(chunk + 1U);
    }
}

// Prologue retains the original per-chunk K->Q order. Only the steady-state
// loop splits K and Q around Vb.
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
    Sparse::ScaleNz32VF<true, true>(cUbKnz_[slot], ubKbg_, ubGateEg_[gateSlot], ubGateBe_[gateSlot],
                            sub_ * 16U, 16U, kHalfNzBlkStride);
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
    CopyHalfNz(l1Vb_[slot], ubVnz_, row0);
    SetFlag<HardEvent::MTE3_V>(kPipeVbRelease);
    CrossCoreSetFlag<0x4, PIPE_MTE3>(static_cast<uint16_t>(kFlagVb + sub_ * kAiv1));
    CopyHalfNz(l1K_[slot], cUbKnz_[slot], row0);
    // The K UB slot is free for the chunk+2 normalized load right after
    // its own upload; it no longer trails the QExp upload.
    SetFlag<HardEvent::MTE3_MTE2>(1U + slot);
    CopyHalfNz(l1Kbg_[slot], ubKbg_, row0);
    SetFlag<HardEvent::MTE3_V>(kPipeKbgRelease);
    CrossCoreSetFlag<0x4, PIPE_MTE3>(static_cast<uint16_t>(kFlagQk + sub_ * kAiv1));

    WaitFlag<HardEvent::MTE2_V>(4U + slot);
    WaitFlag<HardEvent::MTE3_V>(kPipeQexpRelease);
    Sparse::ScaleNz32VF<false, false>(cUbQnz_[slot], ubQexp_, ubGateEg_[gateSlot], ubGateBe_[gateSlot],
                              sub_ * 16U, 16U, kHalfNzBlkStride);
    // QExp's Vector read is the Q UB slot's last use.
    SetFlag<HardEvent::V_MTE2>(3U + slot);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    CopyHalfNz(l1Qexp_[slot], ubQexp_, row0);
    SetFlag<HardEvent::MTE3_V>(kPipeQexpRelease);
    CrossCoreSetFlag<0x4, PIPE_MTE3>(static_cast<uint16_t>(kFlagQ + sub_ * kAiv1));
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::PrimePipelineUbReleases()
{
    SetFlag<HardEvent::MTE3_V>(kPipeVbRelease);
    SetFlag<HardEvent::MTE3_V>(kPipeKbgRelease);
    SetFlag<HardEvent::MTE3_V>(kPipeQexpRelease);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::DrainPipelineUbReleases()
{
    WaitFlag<HardEvent::MTE3_V>(kPipeVbRelease);
    WaitFlag<HardEvent::MTE3_V>(kPipeKbgRelease);
    WaitFlag<HardEvent::MTE3_V>(kPipeQexpRelease);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::EmitPipelineV(LocalTensor<float> decay, uint32_t col0)
{
    const uint32_t row0 = sub_ * 16U;
    Sparse::Right32NzVF(ubUF_, ubVg_, decay, row0, col0);
    SetFlag<HardEvent::V_MTE3>(4);
    WaitFlag<HardEvent::V_MTE3>(4);
    CopyHalfNz(l1Vg_, ubVg_, row0, col0, 64);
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
        CopyPipelineStatePanels((chunk + 1U) & 1U, 0, 4);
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
        CopyPipelineStatePanels((chunk + 1U) & 1U, 4, 4);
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
        FlushH();
        if (upload && holdH) {
            CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagH0);
            CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagH);
        }
    }
}

template <bool kFastInfer>
__aicore__ inline LocalTensor<float> Kernel<kFastInfer>::PipelineQsAccumulator(uint32_t chunk)
{
    return l0CQs_[chunk & 1U];
}

template <bool kFastInfer>
__aicore__ inline int32_t Kernel<kFastInfer>::PipelineQsReleaseEvent(uint32_t chunk) const
{
    return 2 + 3 * static_cast<int32_t>(chunk & 1U);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::LoadPipelineHCols(uint32_t slot, LocalTensor<bfloat16_t> dst, uint32_t colFrac)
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

// chunk64 RunCubePrepare. M_MTE1(0) is the single cross-GEMM L0 token: the
// chunk-head wait retires the previous O GEMM, so every L0A/L0B slot is free.
// T@Kbg runs first so the W Fixpipe overlaps T@Vb; U stays in L0C for W@H.
// The W L1->L0A reload is deferred to RunPipelineAfterWu, so QS loads never
// queue behind the W Fixpipe on MTE1.
template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::RunPipelinePrepare(uint32_t chunk)
{
    const uint32_t slot = chunk & 1U;
    WaitBothAiv(kFlagQk);
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::MTE2_MTE1>(slot);
    Sparse::LoadL1ToL0A(l1A_[slot], l0A_[0], kBt, kBt, false);
    // T's only L1 read is retired; the pair+1 GM->L1 copy may reuse the slot.
    SetFlag<HardEvent::MTE1_MTE2>(slot);
    Sparse::LoadL1ToL0B(l1Kbg_[slot], l0BHalf_[0], kDim, kBt, true);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::FIX_M>(1);
    Sparse::MmadL0ToL0C(l0A_[0], l0BHalf_[0], l0C1_, kBt, kDim, kBt, true);
    WaitBothAiv(kFlagVb);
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
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_FIX>(0);
}

// chunk64 RunCubeQs: QExp sits in L0A bank 1 and the two H panels keep their
// own L0B slots, so neither load waits for the in-flight T@Vb.
template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::RunPipelineQs(uint32_t chunk)
{
    const uint32_t slot = chunk & 1U;
    LocalTensor<float> qs = PipelineQsAccumulator(chunk);
    WaitBothAiv(kFlagQ);
    WaitHForWH(true);
    Sparse::LoadL1ToL0A(l1Qexp_[slot], l0A_[1], kBt, kDim, false);
    LoadPipelineHCols(slot, l0BHalf_[2], 0);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    // Same-parity O Fixpipe (two chunks back) must retire before reinit.
    WaitFlag<HardEvent::FIX_M>(PipelineQsReleaseEvent(chunk));
    Sparse::MmadL0ToL0C(l0A_[1], l0BHalf_[2], qs, kBt, 64, kDim, true);

    WaitHForWH(false);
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
    LocalTensor<float> qs = PipelineQsAccumulator(chunk);
    const bool stateVFirst = PipelineStateVFirst();
    WaitFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::FIX_MTE1>(0);
    Sparse::LoadL1ToL0A(l1W_[slot], l0A_[0], kBt, kDim, false);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    Sparse::MmadL0ToL0C(l0A_[0], l0BHalf_[2], l0C0_, kBt, 64, kDim, false);
    SetFlag<HardEvent::M_MTE1>(0);
    FixpipePipelineVnew(0, kFlagP);

    WaitFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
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
    WaitBothAiv(kFlagV);
    if (stateVFirst) {
        WaitBothAiv(kFlagV1);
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
    PublishBothAiv(kFlagD);

    // APrime lands behind QExp in bank 1 while D-C2 waits for its operand.
    WaitFlag<HardEvent::MTE2_MTE1>(2U + slot);
    Sparse::LoadL1ToL0A(l1Attn_[slot], l0APrime_, kBt, kBt, false);
    SetFlag<HardEvent::MTE1_MTE2>(2U + slot);
    if (!stateVFirst) {
        WaitBothAiv(kFlagV1);
    }
    Sparse::LoadL1ToL0B(dB[kPanelElems], l0BHalf_[1], 64, kBt, true);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::FIX_M>(4);
    Sparse::MmadL0ToL0C(l0A_[0], l0BHalf_[1], l0CD_[kL0CPanelElems], kDim, 64, kBt, true);
    // D-C1 retired, so W@H-C2 has released the second H slot for VNew.
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::FIX_MTE1>(0);
    WaitFlag<HardEvent::FIX_MTE1>(1);
    Sparse::LoadL1ToL0B(l1Vn_, l0BHalf_[3], kDim, kBt, true);
    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    Sparse::FixpipeHalfFp32UbNz(ubDF_[kUbDPanelElems], l0CD_[kL0CPanelElems], kDim, 64);
    SetFlag<HardEvent::FIX_M>(4);
    PublishBothAiv(kFlagD1);

    WaitFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    Sparse::MmadL0ToL0C(l0APrime_, l0BHalf_[3], qs, kBt, kDim, kBt, false);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    Sparse::FixpipeHalfBf16(ubO_, qs, kBt, kDim, scale_);
    SetFlag<HardEvent::FIX_M>(PipelineQsReleaseEvent(chunk));
    PublishBothAiv(kFlagO);
}

// One W@H panel: FP32 rows to each AIV for VNewG, BF16 NZ to L1 for O.
template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::FixpipePipelineVnew(uint32_t col0, uint16_t flag)
{
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    Sparse::FixpipeHalfFp32(ubUF_[col0], l0C0_[col0 * kBt], kBt, 64, kDim);
    PublishBothAiv(flag);
    Sparse::FixpipeBf16L1(l1Vn_[col0 * kBt], l0C0_[col0 * kBt], kBt, 64);
    SetFlag<HardEvent::FIX_MTE1>(col0 == 0 ? 0 : 1);
    if (col0 != 0) {
        SetFlag<HardEvent::FIX_M>(0);
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::LoadPipelineMatrix(uint32_t pair, bool isT)
{
    const uint32_t even = 2U * pair;
    const uint32_t eventBase = isT ? 0U : 2U;
    if (isT) {
        JoinPipeT(pair);
    } else {
        JoinPipeAttn<PIPE_MTE2>(pair);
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
    PrimePipeTA();
    for (uint32_t chunk = 0; chunk < maxChunks_; ++chunk) {
        if ((chunk & 1U) == 0U) {
            const uint32_t pair = chunk >> 1U;
            if (chunk < nChunk_) {
                LoadPipelineMatrix(pair, true);
                LoadPipelineMatrix(pair, false);
            } else {
                JoinPipeT(pair);
                JoinPipeAttn<PIPE_FIX>(pair);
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
    hFlushChunk_ = chunk;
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
    PrimePipeNormalized();
    SetFlag<HardEvent::MTE3_MTE2>(1);
    SetFlag<HardEvent::MTE3_MTE2>(2);
    if (nChunk_ == 0U) {
        const int64_t elem = StateElem();
        FillEmptyUbD();
        FinishEmptyStore();
        EmitPreparedState(elem);
    } else {
        // chunk64 RunAivPrologue: gates/V first, initial state in flight
        // behind them, chunk-0 operands published before H.
        PrimePipelineUbReleases();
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
        UploadH();
        PreparePipelineDecay(0);
    }
    for (uint32_t chunk = 0; chunk < maxChunks_; ++chunk) {
        const bool valid = chunk < nChunk_;
        const uint32_t next = chunk + 1U;
        if (valid) {
            if (next < nChunk_) {
                PreparePipelineGate(next);
                if ((next & 1U) == 0U) {
                    IssuePipelineNormalizedKPair(next);
                }
                // Vb does not depend on normalized Q. Q issue follows Vb and
                // covers K's transfer before Kbg waits its parity-ready flag.
                ComputePipelineVb(next);
                if ((next & 1U) == 0U) {
                    IssuePipelineNormalizedQPair(next);
                }
                ComputePipelineKbg(next);
            }
            if (chunk + 2U < nChunk_) {
                IssuePipelineGate(chunk + 2U);
                IssuePipelineV(chunk + 2U);
            }
            if constexpr (!kFastInfer) {
                StorePipelineH(chunk);
            }
            LocalTensor<float> decayNow = ubGateG_[chunk % 3U];
            CrossCoreWaitFlag<0x4, PIPE_V>(kFlagP);
            EmitPipelineV(decayNow, 0);
            CrossCoreWaitFlag<0x4, PIPE_V>(kFlagP1);
            EmitPipelineV(decayNow, 64);
            if (next < nChunk_) {
                UploadPipelineOperands(next);
            }
            ApplyPipelineD(chunk);
            CrossCoreWaitFlag<0x4, PIPE_MTE3>(kFlagO);
            StoreOutput(chunk);
        } else if ((chunk & 1U) == 0U) {
            JoinPipeNormalized(chunk >> 1U, true);
            JoinPipeNormalized(chunk >> 1U, false);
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
        DrainPipelineUbReleases();
        StorePipelineState(StateElem());
    }
    if constexpr (!kFastInfer) {
        DrainExport();
    }
}

}  // namespace GdnFwd32

#endif  // GDN_CHUNK32_SPARSE_CONSUMER_H
