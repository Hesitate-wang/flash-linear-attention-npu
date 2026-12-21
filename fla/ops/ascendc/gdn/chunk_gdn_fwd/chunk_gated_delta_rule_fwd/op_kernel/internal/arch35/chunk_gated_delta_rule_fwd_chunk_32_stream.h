/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 *
 * Fixed-length chunk32 stream. The producer computes the rounded weights W.
 * The consumer owns H and O. Only one cross-group join per pair is needed.
 * Included in namespace GdnFwd32, after Kernel and the primitive headers.
 */
template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::StreamInputs(uint32_t i)
{
    const uint32_t s = (i / 2) & 1U;
    const int64_t q = (qTokenBase_ + i * kBt) * kDim;
    const int64_t v = vTokenBase_ + i * kBt;
    DataCopy(pUbK_[s], kGm_[q], kBt * kDim);
    DataCopy(pUbG_[s], gGm_[v], kBt);
    DataCopy(pUbRawBeta_[s], betaGm_[v], kBt);
    DataCopy(pUbQ_[s], qGm_[q], kBt * kDim);
    SetFlag<HardEvent::MTE2_V>(s);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::StreamFeatures(uint32_t i)
{
    const uint32_t s = (i / 2) & 1U;
    const auto tight = DataCopyParams(kDim / 16, kBt, 1, 0);
    // Two pair credits plus lookahead fit in a 16-chunk ring. Its 48
    // tiles fit in the 64 or more normalized records reserved per head.
    const int64_t base = RecordElem(i & 15U, 3 * kNormRecordElems);
    WaitFlag<HardEvent::MTE2_V>(s);
    Sparse::L2NormNzVF(pUbK_[s], pUbKHat_[s]);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    Sparse::CopyPaddedNz32ToL1(l1PipeK_[i & 3U], pUbKHat_[s]);
    DataCopy(normQGm_[base], pUbKHat_[s], tight);
    Sparse::ProducerGateVF<false, false, true>(pUbG_[s], pUbEg_[s], pUbRawBeta_[s], pUbBe_[s], ubSh_);
    SetFlag<HardEvent::V_S>(0);
    Sparse::L2NormNzVF(pUbQ_[s], pUbQHat_[s]);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    Sparse::CopyPaddedNz32ToL1(l1PipeQ_[i & 3U], pUbQHat_[s]);
    CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagQ);
    SetFlag<HardEvent::V_MTE2>(s);
    Sparse::ScaleAllNz32VF(pUbQHat_[s], pUbQe_[s], pUbEg_[s], 0);
    Sparse::ScaleAllNz32VF(pUbKHat_[s], streamKb_[s], pUbEg_[s], 128);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    if (i >= 4U) {
        CrossCoreWaitFlag<0x2, PIPE_MTE3>(kPipeKbgPairDone);
    }
    Sparse::CopyPaddedNz32ToL1(l1HPipe_[s][sub_ * kNormRecordElems], streamKb_[s]);
    DataCopy(normQGm_[base + kNormRecordElems], pUbQe_[s], tight);
    if (outBeta_ != 0) {
        DataCopy(betaEffGm_[vTokenBase_ + i * kBt], pUbBe_[s], kBt);
    }
    SetFlag<HardEvent::MTE3_V>(s);
    WaitFlag<HardEvent::V_S>(0);
    const bool unsafe = pUbEg_[s].GetValue(Sparse::kEgUnsafe) != 0.f;
    Sparse::GateRatio32VF(pUbEg_[s], pUbRatio_[s], unsafe);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::StreamSolve()
{
    Sparse::GenAuxMatrixVF(ubSh_, ubEye_);
    StreamInputs(sub_);
    StreamInputs(sub_ + 2U);
    StreamFeatures(sub_);
    for (uint32_t i = sub_; i < nChunk_; i += 2U) {
        const uint32_t s = (i / 2U) & 1U;
        if (i + 2U < nChunk_) {
            StreamFeatures(i + 2U);
        }
        WaitFlag<HardEvent::V_MTE2>(s);
        if (i + 4U < nChunk_) {
            StreamInputs(i + 4U);
        }
        CrossCoreWaitFlag<0x4, PIPE_V>(kFlagKkt);
        WaitFlag<HardEvent::MTE3_V>(s);
        Sparse::LowerFromRatio32VF(ubKkt_, pUbBe_[s], pUbRatio_[s], pUbL_[s]);
        Sparse::Solve32VF((__ubuf__ float *)pUbL_[s].GetPhyAddr(), (__ubuf__ float *)pUbX_[s].GetPhyAddr(),
                          (__ubuf__ float *)ubEye_.GetPhyAddr());
        if (i >= 4U) {
            WaitFlag<HardEvent::MTE3_V>(2U + s);
        }
        Cast(pUbABf_[s], pUbX_[s], RoundMode::CAST_RINT, kBt * kBt);
        Sparse::APrimeFromRatio32VF(ubQk_, pUbRatio_[s], pUbAPrime_[s]);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        Sparse::CopyNdToL1(l1HPipe_[s][8192 + sub_ * 1024], pUbABf_[s], kBt, kBt);
        DataCopy(tGm_[RecordElem(i, 1024)], pUbABf_[s], 1024);
        DataCopy(attnGm_[RecordElem(i, 1024)], pUbAPrime_[s], 1024);
        SetFlag<HardEvent::MTE3_V>(2U + s);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeAttnPairDone);
    }
    WaitFlag<HardEvent::MTE3_V>(2);
    WaitFlag<HardEvent::MTE3_V>(3);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::StreamWeights()
{
    const uint32_t pairs = nChunk_ / 2U;
    // Two L0 banks. Gram matrices and W use separate input and result storage.
    for (int b = 0; b < 2; ++b) {
        SetFlag<HardEvent::M_MTE1>(b);
        SetFlag<HardEvent::FIX_M>(b);
    }
    for (uint32_t pair = 0; pair < pairs; ++pair) {
        const uint32_t s = pair & 1U;
        if (pair >= 2U) {
            CrossCoreWaitFlag<0x0, PIPE_FIX>(kPipeAttnFlags[s]);
        }
        for (uint32_t lane = 0; lane < 2U; ++lane) {
            const uint32_t t = 2U * s + lane;
            CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagQ + lane * kAiv1));
            WaitFlag<HardEvent::M_MTE1>(0);
            LoadData2DParamsV2 pack{};
            pack.mStep = 2;
            pack.kStep = 8;
            pack.srcStride = 2;
            pack.dstStride = 4;
            LoadData(l0A_[0], l1PipeK_[t], pack);
            LoadData(l0A_[0][512], l1PipeQ_[t], pack);
            Sparse::LoadL1ToL0B(l1PipeK_[t], l0B_[0], 32, 128, false);
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::FIX_M>(0);
            Sparse::MmadL0ToL0C(l0A_[0], l0B_[0], l0C0_, 64, 32, 128, true);
            SetFlag<HardEvent::M_MTE1>(0);
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            Sparse::FixpipeFp32Ub(ubKkt_, l0C0_, 64, 32, lane);
            SetFlag<HardEvent::FIX_M>(0);
            CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kFlagKkt + lane * kAiv1));
        }
        CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeAttnPairDone);
        for (uint32_t lane = 0; lane < 2U; ++lane) {
            const int64_t base = RecordElem((pair * 2U + lane) & 15U, 3 * kNormRecordElems);
            WaitFlag<HardEvent::M_MTE1>(1);
            Sparse::LoadL1ToL0A(l1HPipe_[s][8192 + lane * 1024], l0A_[1], 32, 32, false);
            Sparse::LoadL1ToL0B(l1HPipe_[s][lane * 4096], l0B_[1], 128, 32, true);
            SetFlag<HardEvent::MTE1_M>(1);
            WaitFlag<HardEvent::MTE1_M>(1);
            WaitFlag<HardEvent::FIX_M>(1);
            Sparse::MmadL0ToL0C(l0A_[1], l0B_[1], l0C1_, 32, 128, 32, true);
            SetFlag<HardEvent::M_MTE1>(1);
            SetFlag<HardEvent::M_FIX>(1);
            WaitFlag<HardEvent::M_FIX>(1);
            FixpipeParamsArch3510<CO2Layout::NZ> out{};
            out.nSize = 128;
            out.mSize = 32;
            out.srcStride = 32;
            out.dstStride = 512;
            out.quantPre = QuantMode_t::F322BF16;
            Fixpipe<bfloat16_t, float, Sparse::kFixNzL1>(normQGm_[base + 8192], l0C1_, out);
            SetFlag<HardEvent::FIX_M>(1);
        }
        if (pair + 2U < pairs) {
            CrossCoreSetFlag<0x2, PIPE_MTE1>(kPipeKbgPairDone);
        }
        CrossCoreSetFlag<0x0, PIPE_FIX>(kPipeAttnFlags[s]);
    }
    for (int b = 0; b < 2; ++b) {
        CrossCoreWaitFlag<0x0, PIPE_FIX>(kPipeAttnFlags[b]);
        WaitFlag<HardEvent::M_MTE1>(b);
        WaitFlag<HardEvent::FIX_M>(b);
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::StreamReadPair(uint32_t pair)
{
    const uint32_t s = pair & 1U;
    CrossCoreWaitFlag<0x0, PIPE_MTE2>(kPipeAttnFlags[s]);
    for (uint32_t lane = 0; lane < 2; ++lane) {
        const uint32_t i = 2 * pair + lane;
        const uint32_t t = i & 3U;
        auto block = l1Q_[0][t * 14336U];
        WaitFlag<HardEvent::MTE1_MTE2>(t);
        DataCopy(block, normQGm_[RecordElem(i & 15U, 12288)], 12288);
        CopyGmNdToL1(block[12288], tGm_, RecordElem(i, 1024), 32, 32);
        DataCopy(block[13312], attnGm_[RecordElem(i, 1024)], 1024);
        SetFlag<HardEvent::MTE2_MTE1>(t);
    }
    if (pair + 2U < nChunk_ / 2U) {
        CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeAttnFlags[s]);
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::StreamRecur()
{
    // L1 [40,152) KiB is a four-chunk FIFO. K, Qexp, W, T and A' are NZ.
    for (uint32_t t = 0; t < 4; ++t) {
        SetFlag<HardEvent::MTE1_MTE2>(t);
    }
    CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeAttnFlags[0]);
    CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeAttnFlags[1]);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::FIX_M>(0);
    SetFlag<HardEvent::FIX_M>(1);
    SetFlag<HardEvent::FIX_M>(2);
    SetFlag<HardEvent::FIX_M>(3);
    StreamReadPair(0U);
    for (uint32_t i = 0; i < nChunk_; ++i) {
        const uint32_t t = i & 3U;
        const uint32_t s = i & 1U;
        if (s == 0U && i + 2U < nChunk_) {
            StreamReadPair(i / 2U + 1U);
        }
        auto block = l1Q_[0][t * 14336U];
        auto qs = l0CQs_[0];
        WaitFlag<HardEvent::MTE2_MTE1>(t);
        WaitFlag<HardEvent::M_MTE1>(0);
        // Compute VNew^T = [Vb^T, H^T] [T^T; W^T] with tokens on N.
        // L0A holds two 64x160 panels followed by Qexp, K^T and A'.
        // L0B holds T/W, two H panels, Vg^T and VNew^T.
        Sparse::LoadL1ToL0B(block[12288], l0B_[0], 32, 32, false);
        Sparse::LoadL1ToL0B(block[8192], l0B_[0][1024], 32, 128, false);
        Sparse::LoadL1ToL0A(block[4096], l0A_[1][4096], 32, 128, false);
        CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeVbPairDone);
        // Vb ready covers the scale copy too. Let FIX fill FB while MTE1
        // loads both inputs and waits for H. M_FIX still protects L0C.
        SetFlag<HardEvent::MTE1_FIX>(0);
        auto factors = l1H_[8192 + s * 128].template ReinterpretCast<uint64_t>();
        WaitFlag<HardEvent::MTE1_FIX>(0);
        Sparse::LoadStreamDecay(factors);
        Sparse::LoadL1ToL0A(l1H_[s * 4096 + 0], l0A_[0][0], 64, 32, true);
        // The Vb notification covers both halves. Prior D1 releases K via M_MTE1(0).
        Sparse::LoadL1ToL0A(l1H_[s * 4096 + 2048], l0A_[0][10240], 64, 32, true);
        Sparse::LoadL1ToL0A(block, l0A_[1][8192], 128, 32, true);
        CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeHPairDone);
        Sparse::LoadL1ToL0A(l1HPipe_[s][0], l0A_[0][2048], 64, 128, true);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::FIX_M>(0);
        Sparse::MmadL0ToL0C(l0A_[0][0], l0B_[0], l0C0_[0], 64, 32, 160, true);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        Sparse::StoreStreamPanel<true>(l1Vg_[0], l0C0_[0]);
        SetFlag<HardEvent::FIX_MTE1>(2);
        // Interleave the unscaled panel with QH0. Only the scaled stores read FB.
        Sparse::StoreStreamPanel<false>(l1Vn_, l0C0_);
        Sparse::LoadL1NzHCols(l1HPipe_[s], l0BHalf_[1], 0);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::FIX_M>(1);
        Sparse::MmadL0ToL0C(l0A_[1][4096], l0BHalf_[1], qs[0], 32, 64, 128, true);
        CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeHPairDone);
        Sparse::LoadL1ToL0A(l1HPipe_[s][8192], l0A_[0][12288], 64, 128, true);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        Sparse::MmadL0ToL0C(l0A_[0][10240], l0B_[0], l0C0_[2048], 64, 32, 160, true);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        Sparse::StoreStreamPanel<true>(l1Vg_[2048], l0C0_[2048]);
        SetFlag<HardEvent::FIX_MTE1>(3);
        Sparse::LoadL1NzHCols(l1HPipe_[s], l0BHalf_[2], 4);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        Sparse::MmadL0ToL0C(l0A_[1][4096], l0BHalf_[2], qs[2048], 32, 64, 128, true);
        Sparse::StoreStreamPanel<false>(l1Vn_[1024], l0C0_[2048]);
        SetFlag<HardEvent::FIX_MTE1>(1);
        SetFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::M_MTE1>(1);
        Sparse::LoadL1ToL0A(block[13312], l0A_[1][12288], 32, 32, false);
        SetFlag<HardEvent::MTE1_MTE2>(t);
        WaitFlag<HardEvent::FIX_MTE1>(2);
        Sparse::LoadL1ToL0B(l1Vg_[0], l0BHalf_[3][0], 64, 32, false);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::FIX_M>(2);
        Sparse::MmadL0ToL0C(l0A_[1][8192], l0BHalf_[3][0], l0CD_[0], 128, 64, 32, true);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        Sparse::StoreStreamD(ubDF_[0], l0CD_[0]);
        SetFlag<HardEvent::FIX_M>(2);
        CrossCoreSetFlag<0x2, PIPE_FIX>(kPipeDPairDone);
        WaitFlag<HardEvent::FIX_MTE1>(3);
        Sparse::LoadL1ToL0B(l1Vg_[2048], l0BHalf_[3][2048], 64, 32, false);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::FIX_M>(3);
        Sparse::MmadL0ToL0C(l0A_[1][8192], l0BHalf_[3][2048], l0CD_[8192], 128, 64, 32, true);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        Sparse::StoreStreamD(ubDF_[4096], l0CD_[8192]);
        SetFlag<HardEvent::FIX_M>(3);
        CrossCoreSetFlag<0x2, PIPE_FIX>(kPipeDPairDone);
        // The O operand is independent of D1. Only O waits for its reload.
        WaitFlag<HardEvent::FIX_MTE1>(1);
        Sparse::LoadL1ToL0B(l1Vn_, l0BHalf_[3][4096], 128, 32, false);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        Sparse::MmadL0ToL0C(l0A_[1][12288], l0BHalf_[3][4096], qs, 32, 128, 32, false);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> output{};
        output.nSize = kDim;
        output.mSize = kBt;
        output.srcStride = kBt;
        output.dstStride = valueHeadNum_ * kDim;
        union { float f; uint32_t u; } bits;
        bits.f = scale_;
        output.deqScalar = static_cast<uint64_t>(bits.u);
        output.quantPre = scale_ == 0.f ? QuantMode_t::F322BF16 : QuantMode_t::QF322BF16_PRE;
        output.params.ndNum = 1;
        const int64_t row = batchIdx_ * static_cast<int64_t>(seqLen_) + vTokenBase_ - vHeadBase_ + i * kBt;
        const int64_t pos = (row * valueHeadNum_ + headIdx_) * kDim;
        Fixpipe<bfloat16_t, float, kStreamOutMode>(oGm_[pos], qs, output);
        SetFlag<HardEvent::FIX_M>(1);
    }
    for (uint32_t t = 0; t < 4; ++t) {
        WaitFlag<HardEvent::MTE1_MTE2>(t);
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::FIX_M>(1);
    WaitFlag<HardEvent::FIX_M>(2);
    WaitFlag<HardEvent::FIX_M>(3);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::StreamValue(uint32_t i)
{
    const uint32_t s = i & 1U;
    const uint32_t row = sub_ * 16U;
    const int64_t token = vTokenBase_ + i * 32;
    if (i >= 2U) {
        WaitFlag<HardEvent::V_MTE2>(s);
    }
    DataCopy(ubGateG_[s], gGm_[token], 32);
    DataCopy(ubGateBeta_[s], betaGm_[token], 32);
    SetFlag<HardEvent::MTE2_V>(0);
    DataCopy(ubVHalf_[s], vGm_[(token + row) * kDim], 16 * kDim);
    SetFlag<HardEvent::MTE2_V>(1);
    WaitFlag<HardEvent::MTE2_V>(0);
    Sparse::ConsumerGateVF<false, true>(ubGateG_[s], ubGateEg_[s], ubGateBeta_[s], ubGateBe_[s], ubSh_, 32);
    WaitFlag<HardEvent::MTE2_V>(1);
    WaitFlag<HardEvent::MTE3_V>(0);
    Sparse::ScaleRowsVF(ubVHalf_[s], ubGateBe_[s], (__ubuf__ bfloat16_t *)ubVnz_.GetPhyAddr(), row, 16,
                        kHalfNzBlkStride);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    Sparse::CopyHalfNz32(l1H_[s * 4096], ubVnz_, row);
    if (sub_ == 0U) {
        auto factors = l1H_[8192 + s * 128].template ReinterpretCast<float>();
        DataCopy(factors, ubGateEg_[s][128], 64);
    }
    SetFlag<HardEvent::MTE3_V>(0);
    CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeVbPairDone);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::StreamState()
{
    Sparse::GenAuxMatrixVF(ubSh_, ubEye_);
    SetFlag<HardEvent::MTE3_V>(0);
    StreamValue(0);
    Duplicate(ubState_, static_cast<bfloat16_t>(0), 8192);
    Duplicate(ubStateF_, 0.f, 8192);
    SetFlag<HardEvent::V_MTE3>(1);
    WaitFlag<HardEvent::V_MTE3>(1);
    Sparse::CopyStatePanels32(l1HPipe_[0], ubState_, sub_, 0, 8);
    CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeHPairDone);
    CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeHPairDone);
    for (uint32_t i = 0; i < nChunk_; ++i) {
        const uint32_t s = i & 1U;
        if (i + 1U < nChunk_) {
            StreamValue(i + 1U);
        }
        SetFlag<HardEvent::V_MTE2>(s);
        auto decay = ubGateEg_[s][31];
        CrossCoreWaitFlag<0x2, PIPE_V>(kPipeDPairDone);
        Sparse::SaxpyStateVF<Sparse::StateWrite::Both>(ubStateF_, ubState_, ubDF_, decay, 0);
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        if (i + 1U < nChunk_) {
            Sparse::CopyStatePanels32(l1HPipe_[1U - s], ubState_, sub_, 0, 4);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeHPairDone);
        }
        CrossCoreWaitFlag<0x2, PIPE_V>(kPipeDPairDone);
        Sparse::SaxpyStateVF<Sparse::StateWrite::Both>(ubStateF_, ubState_, ubDF_, decay, 8);
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        if (i + 1U < nChunk_) {
            Sparse::CopyStatePanels32(l1HPipe_[1U - s], ubState_, sub_, 4, 4);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeHPairDone);
        }
    }
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    if (finalFp32_ != 0) {
        Sparse::PanelsFp32ToNd(ubNdF_, ubStateF_);
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        DataCopy(stateFGm_[StateElem()], ubNdF_, 8192);
    } else {
        Sparse::PanelsToNd(ubD_, ubState_);
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        DataCopy(stateGm_[StateElem()], ubD_, 8192);
    }
}
