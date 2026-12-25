/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 *
 * Chunk32 grid-stride and Producer/Consumer schedules.
 */
#ifndef CHUNK_GATED_DELTA_RULE_FWD_CHUNK_32_PIPELINE_H
#define CHUNK_GATED_DELTA_RULE_FWD_CHUNK_32_PIPELINE_H

#include "../gdn_common.h"
#include "chunk_gated_delta_rule_fwd_chunk_32_cube.h"
#include "chunk_gated_delta_rule_fwd_chunk_32_vector.h"
#include "../../../op_host/op_tiling/arch35/chunk_gated_delta_rule_fwd_chunk32/chunk_gated_delta_rule_fwd_32_tiling_data.h"

namespace GdnFwd32 {

/**
 * Chunk32 fused forward.
 *
 * One step is 32 tokens. AIV0 owns even chunks, AIV1 owns odd chunks: that AIV
 * does L2, sigmoid, cumsum and the 32x32 inverse. Both AIVs take part in every
 * chunk. v_new and o are split 16/16 (subblock 0 gets rows 0..15). State is
 * split by K: each AIV holds 64 of the 128 rows and adds its D slices as the
 * fixpipe lands. The next chunk's P and o_inter use the updated state.
 *
 * Cube order inside a chunk: kkt/qk, then A@vb and
 * w@H, then v_new, then D, then o. D's fixpipe releases the saxpy; o is stored
 * after the next H is queued. Chunk c+2's K L2 runs under
 * o and D; its L1 copy and q L2 run after D, and H is uploaded before q's L2.
 * H stays in L0B across q@H. q_exp is loaded before the v_new wait, so
 * q@H does not move H a second time. D then uses the other L0 bank, so its
 * load overlaps q@H. The second K tile overlaps the first D mad, and that
 * mad's fixpipe overlaps the second D mad. A@kbg uses the other L0 bank.
 */

// Sparse inference may export beta_eff. Initial state, V-first, doubled
// beta and other intermediate outputs use the same loop with kFastInfer=false.
template <bool kFastInfer>
class Kernel {
public:
    __aicore__ inline Kernel() {}

    template <bool kSparse = false>
    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR initial,
                                GM_ADDR cuSeqlens, GM_ADDR o, GM_ADDR finalState, GM_ADDR gCumsum, GM_ADDR aOut,
                                GM_ADDR qHat, GM_ADDR kHat, GM_ADDR qRstd, GM_ADDR kRstd, GM_ADDR hOut,
                                GM_ADDR betaEff, GM_ADDR workspace,
                                const ChunkGatedDeltaRuleFwd32TilingData &tilingData)
    {
        sub_ = GetSubBlockIdx();
        batchSize_ = tilingData.B;
        valueHeadNum_ = tilingData.HV;
        keyHeadNum_ = tilingData.HK == 0 ? tilingData.HV : tilingData.HK;
        seqLen_ = tilingData.T;
        scale_ = tilingData.scale;
        hasInitial_ = tilingData.hasInitial;
        initialFp32_ = tilingData.initialFp32;
        finalFp32_ = tilingData.finalFp32;
        stateVFirst_ = tilingData.stateVFirst;
        allowNegEigval_ = tilingData.allowNegEigval;
        seqNum_ = tilingData.seqNum & 0x0fffffffu;
        sparseTasks_ = tilingData.sparseTasks;
        maxChunks_ = tilingData.maxChunks;
        uint32_t aicIdx = GetBlockIdx();
        if ASCEND_IS_AIV {
            const uint32_t subNum = GetSubBlockNum();
            if (subNum > 0) {
                aicIdx /= subNum;
            }
        }
        aicNum_ = tilingData.coreNum == 0 ? 1 : tilingData.coreNum;
        totalHeads_ = batchSize_ * valueHeadNum_;
        group_ = keyHeadNum_ == 0 ? 1 : valueHeadNum_ / keyHeadNum_;
        // tailRows_ == 0 means every chunk is a full 32. Otherwise the last chunk
        // has that many valid tokens and the kernel zero-pads the rest.
        tailRows_ = seqLen_ % static_cast<uint32_t>(kBt);
        nChunk_ = tailRows_ == 0 ? seqLen_ / static_cast<uint32_t>(kBt)
                                 : seqLen_ / static_cast<uint32_t>(kBt) + 1;
        hasWork_ = kSparse ? (aicIdx >> 1U) < sparseTasks_
                           : valueHeadNum_ != 0 && aicIdx < aicNum_;
        isProducer_ = kSparse && (aicIdx & 1U) == 0U;
        blockIdx_ = aicIdx;

        qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(q));
        kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(k));
        vGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(v));
        gGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(g));
        betaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(beta));
        oGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(o));
        if (finalFp32_ != 0) {
            stateFGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(finalState));
        } else {
            stateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(finalState));
        }
        if (hasInitial_ != 0 && initial != nullptr) {
            if (initialFp32_ != 0) {
                initFGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(initial));
            } else {
                initGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(initial));
            }
        }
        if (seqNum_ != 0 && cuSeqlens != nullptr) {
            cuGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(cuSeqlens));
        }
        if (kSparse && hasWork_) {
            const uint32_t chain = tilingData.regularTasks + (blockIdx_ >> 1U);
            if (seqNum_ == 0) {
                GetCurIdx(chain);
                stateSlot_ = batchIdx_;
            } else {
                const uint32_t seq = chain / valueHeadNum_;
                GetCurIdx(chain - seq * valueHeadNum_);
                BindSequence(seq);
            }
            GM_ADDR user = GetUserWorkspace(workspace);
            const uint64_t slots = maxChunks_ < kStreamRingChunks ? maxChunks_ : kStreamRingChunks;
            const uint64_t records = slots * sparseTasks_;
            const uint64_t normTiles = records * kStreamNormTiles;
            constexpr uint64_t tileBytes = kNormRecordElems * sizeof(bfloat16_t);
            streamGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(user));
            GM_ADDR matrices = user + normTiles * tileBytes;
            tGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(matrices));
            attnGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
                matrices + records * kBt * kBt * sizeof(bfloat16_t)));
        }
        // The export bit rides in seqNum. A missing optional output is not a null
        // pointer, so the pointer alone cannot mean "do not write".
        outL2_ = (tilingData.seqNum & 0x80000000u) != 0 && qHat != nullptr &&
                 kHat != nullptr && qRstd != nullptr && kRstd != nullptr;
        outGA_ = (tilingData.seqNum & 0x40000000u) != 0 && gCumsum != nullptr && aOut != nullptr;
        outH_ = (tilingData.seqNum & 0x20000000u) != 0 && hOut != nullptr;
        if (outH_ != 0) {
            hGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(hOut));
        }
        outBeta_ = (tilingData.seqNum & 0x10000000u) != 0 && betaEff != nullptr;
        if (outBeta_ != 0) {
            betaEffGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(betaEff));
        }
        if (outGA_) {
            gCumsumGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gCumsum));
            aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(aOut));
        }
        if (outL2_) {
            qHatGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(qHat));
            kHatGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(kHat));
            qRstdGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(qRstd));
            kRstdGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(kRstd));
        }

        ubState_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbState);
        ubStateF_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kUbStateF);
        ubNdF_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kUbNdF);
        ubQ_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbQ);
        ubK_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbK);
        ubV_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbV);
        ubQnz_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbQnz);
        ubKnz_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbKnz);
        ubKbg_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbKbg);
        ubQexp_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbQexp);
        ubVnz_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbVnz);
        ubG_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kUbG);
        ubBeta_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbBeta);
        ubBe_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kUbBe);
        ubEg_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kUbEg);
        ubKkt_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kUbKkt);
        ubQk_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kUbQk);
        ubL_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kUbL);
        ubA_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kUbA);
        ubAbf_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbAbf);
        ubAttn_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbAttn);
        ubU_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbU);
        ubVn_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbVn);
        ubVg_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbVg);
        ubO_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbO);
        ubOfp32_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kUbOfp32);
        ubD_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbD);
        ubEye_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kUbEye);
        ubSh_ = buf.template GetBuffer<BufferType::ASCEND_UB, uint32_t>(kUbSh);
        ubScratch_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kUbScratch);
        // Past the 64-float eg snapshot Copy64 keeps at the front of ubScratch_.
        kRstdUb_ = ubScratch_[64];
        qRstdUb_ = ubScratch_[96];
        l1H_ = buf.template GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(kL1H);
        l1Vn_ = buf.template GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(kL1Vn);
        l1Vg_ = buf.template GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(kL1Vg);
        for (uint32_t s = 0; s < 2; ++s) {
            const uint32_t base = kL1Slot + s * kL1Stride;
            l1Q_[s] = buf.template GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(base + kOffQ);
            l1K_[s] = buf.template GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(base + kOffK);
            l1Vb_[s] = buf.template GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(base + kOffVb);
            l1Kbg_[s] = buf.template GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(base + kOffKbg);
            l1Qexp_[s] = buf.template GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(base + kOffQexp);
            l1A_[s] = buf.template GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(base + kOffA);
            l1Attn_[s] = buf.template GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(base + kOffAttn);
            l1W_[s] = buf.template GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(base + kOffW);
        }
        for (uint32_t s = 0; s < 4; ++s) {
            l1PipeK_[s] = buf.template GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(kL1PipeK + s * 8 * 1024);
            l1PipeQ_[s] = buf.template GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(kL1PipeQ + s * 8 * 1024);
        }
        // 32KB banks. The sparse [Vb^T | H^T] tile extends 8 KiB into bank 1.
        l0A_[0] = buf.template GetBuffer<BufferType::ASCEND_L0A, bfloat16_t>(0);
        l0A_[1] = buf.template GetBuffer<BufferType::ASCEND_L0A, bfloat16_t>(32 * 1024);
        l0B_[0] = buf.template GetBuffer<BufferType::ASCEND_L0B, bfloat16_t>(0);
        l0B_[1] = buf.template GetBuffer<BufferType::ASCEND_L0B, bfloat16_t>(32 * 1024);
        for (uint32_t s = 0; s < 4; ++s) {
            l0BHalf_[s] = buf.template GetBuffer<BufferType::ASCEND_L0B, bfloat16_t>(s * kL0BHalfSlotBytes);
        }
        l0C0_ = buf.template GetBuffer<BufferType::ASCEND_L0C, float>(0);
        l0C1_ = buf.template GetBuffer<BufferType::ASCEND_L0C, float>(kL0C1Bytes);
        l0CD_ = buf.template GetBuffer<BufferType::ASCEND_L0C, float>(kL0CDBytes);
        l0CQs_ = buf.template GetBuffer<BufferType::ASCEND_L0C, float>(kL0CQs0Bytes);
        ubG2_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kUbG2);
        ubHnd_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbHnd);
        ubEg2_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kUbEg2);

        if (kSparse && hasWork_ && isProducer_) {
            for (uint32_t s = 0; s < 2; ++s) {
                pUbK_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kPUbK + s * 8 * 1024);
                pUbQ_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kPUbQ + s * 8 * 1024);
                pUbKHat_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kPUbKHat + s * kNz32Pitch);
                static_assert(kPUbEnd + 4 * kNz32Pitch <= 248 * 1024);
                streamKb_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kPUbEnd + (s + 2) * kNz32Pitch);
                l1HPipe_[s] = buf.template GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(kCL1PipeH + s * kCL1PipeHSlotBytes);
                pUbQe_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kPUbEnd + s * kNz32Pitch);
                pUbQHat_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kPUbQHat + s * kNz32Pitch);
                pUbL_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kPUbKHat + s * kNz32Pitch);
                pUbX_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kPUbQHat + s * kNz32Pitch);
                pUbABf_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kPUbOut + s * kPUbOutSlotBytes);
                pUbAPrime_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(
                    kPUbOut + s * kPUbOutSlotBytes + 2 * 1024);
            }
            for (uint32_t s = 0; s < 2; ++s) {
                const uint32_t base = kPUbGates + s * kPUbGateSlotBytes;
                pUbG_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, float>(base);
                pUbEg_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, float>(base + kPUbGateEg);
                pUbBe_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, float>(base + kPUbGateBe);
                pUbRstd_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, float>(base + kPUbGateRstd);
                pUbRawBeta_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(base + kPUbGateRawBeta);
            }
            ubKkt_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kPUbKkt);
            ubQk_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kPUbQk);
            ubSh_ = buf.template GetBuffer<BufferType::ASCEND_UB, uint32_t>(kPUbShift);
            ubEye_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kPUbEye);
        } else if (kSparse && hasWork_) {
            for (uint32_t s = 0; s < 2; ++s) {
                l1HPipe_[s] = buf.template GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(
                    kCL1PipeH + s * kCL1PipeHSlotBytes);
            }
            for (uint32_t s = 0; s < kCInputSlots; ++s) {
                const uint32_t base = kCUbGateBase + s * kCUbGateBytes;
                ubGateG_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, float>(base);
                ubGateBeta_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(base + kCUbBetaOffset);
                ubGateBe_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, float>(base + kCUbBeOffset);
                ubGateEg_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, float>(base + kCUbEgOffset);
                ubVHalf_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCUbVin + s * kCUbVinBytes);
            }
            ubVnz_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCUbVb);
            ubDF_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kCUbDF);
            ubD_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbHnd);
        }
    }

    __aicore__ inline void ProcessSparse(uint32_t posted = 0U);

    __aicore__ inline uint32_t Process(uint32_t prefixTasks = 0U)
    {
        if (prefixTasks != 0U) {
            totalHeads_ = prefixTasks;
        }
        if ASCEND_IS_AIV {
            if (seqNum_ == 0) {
                ProcessAiv();
            } else {
                ProcessAivVarlen(prefixTasks);
            }
        }
        if ASCEND_IS_AIC {
            if (seqNum_ == 0) {
                ProcessAic();
            } else {
                return ProcessAicVarlen(prefixTasks);
            }
        }
        return 0U;
    }

private:
    // One flat (batch, value-head) task. q/k use the shared key head.
    __aicore__ inline void GetCurIdx(uint32_t head)
    {
        batchIdx_ = valueHeadNum_ == 0 ? 0 : head / valueHeadNum_;
        headIdx_ = valueHeadNum_ == 0 ? 0 : head - batchIdx_ * valueHeadNum_;
        const uint32_t keyHead = group_ <= 1 ? headIdx_ : headIdx_ / group_;
        vHeadBase_ = static_cast<int64_t>(
            (static_cast<uint64_t>(batchIdx_) * valueHeadNum_ + headIdx_) * seqLen_);
        qHeadBase_ = static_cast<int64_t>(
            (static_cast<uint64_t>(batchIdx_) * keyHeadNum_ + keyHead) * seqLen_);
        vTokenBase_ = vHeadBase_;
        qTokenBase_ = qHeadBase_;
        hChunkBase_ = batchIdx_ * nChunk_;
    }

    // 0 means this chunk is a full 32 rows.
    __aicore__ inline uint32_t ChunkRows(uint32_t chunk) const
    {
        if (tailRows_ == 0 || chunk + 1U < nChunk_) {
            return static_cast<uint32_t>(kBt);
        }
        return tailRows_;
    }

    template <typename T>
    __aicore__ inline void CopyGmToUb(LocalTensor<T> dst, GlobalTensor<T> src, int64_t offset, uint32_t count)
    {
        const uint32_t bytes = count * static_cast<uint32_t>(sizeof(T));
        if (bytes >= 32U && (bytes & 31U) == 0U) {
            DataCopy(dst, src[offset], count);
            return;
        }
        // An unpadded tail is still written out to 32 bytes, and those extra lanes
        // are not the zeros Duplicate left behind. Pad them with 0 so a short g
        // keeps eg[31] equal to the last valid token.
        const uint32_t padBytes = (32U - (bytes & 31U)) & 31U;
        const uint32_t padElems = padBytes / static_cast<uint32_t>(sizeof(T));
        DataCopyParams params{1, static_cast<uint16_t>(bytes), 0, 0};
        DataCopyPadParams pad{true, 0, static_cast<uint8_t>(padElems), 0};
        DataCopyPad(dst, src[offset], params, pad);
    }

    // Same bytes as CopyGmToUb, and also accepts a GM address that is not 32-byte aligned.
    // A packed sequence can start at any token. q/k/v rows are 256 bytes, so they stay aligned;
    // g is 4 bytes and beta is 2, so a full chunk of those two may not be.
    template <typename T>
    __aicore__ inline void CopyGmToUbRelaxed(LocalTensor<T> dst, GlobalTensor<T> src, int64_t offset, uint32_t count)
    {
        const uint32_t bytes = count * static_cast<uint32_t>(sizeof(T));
        const bool addrAligned = ((static_cast<uint64_t>(offset) * sizeof(T)) & 31U) == 0U;
        if (addrAligned && bytes >= 32U && (bytes & 31U) == 0U) {
            DataCopy(dst, src[offset], count);
            return;
        }
        const uint32_t padBytes = (32U - (bytes & 31U)) & 31U;
        const uint32_t padElems = padBytes / static_cast<uint32_t>(sizeof(T));
        DataCopyParams params{1, static_cast<uint16_t>(bytes), 0, 0};
        DataCopyPadParams pad{padElems != 0U, 0, static_cast<uint8_t>(padElems), 0};
        DataCopyPad(dst, src[offset], params, pad);
    }

    // Even chunks belong to AIV0, odd chunks to AIV1.
    __aicore__ inline uint32_t AivOf(uint32_t chunk) const
    {
        return chunk & 1U;
    }

    __aicore__ inline uint32_t GlobalPairs() const
    {
        return (maxChunks_ + 1U) >> 1U;
    }

    // Row-major T in GM -> two tight NZ panels in L1.
    __aicore__ inline void CopyGmNdToL1(LocalTensor<bfloat16_t> dst, GlobalTensor<bfloat16_t> src,
                                        int64_t offset, uint32_t rows, uint32_t cols)
    {
        const uint32_t nFrac = cols / 16U;
        const uint16_t srcGap = static_cast<uint16_t>(nFrac - 1U);
        for (uint32_t fc = 0; fc < nFrac; ++fc) {
            DataCopy(dst[fc * 16U * rows], src[offset + fc * 16U],
                     DataCopyParams(static_cast<uint16_t>(rows), 1, srcGap, 0));
        }
    }

    // BF16 initial is widened once. FP32 initial is copied into the recurrence
    // and rounded once into the cube image. Issue and conversion are split so the
    // caller can overlap the GM read with independent work.
    __aicore__ inline void IssueInitial(int64_t elem, int32_t readyEvent)
    {
        constexpr uint32_t nElem = 64 * 128;
        if (initialFp32_ == 0) {
            DataCopy(ubD_, initGm_[elem], nElem);
        } else {
            DataCopy(ubNdF_, initFGm_[elem], nElem);
        }
        SetFlag<HardEvent::MTE2_V>(readyEvent);
    }

    __aicore__ inline void ConvertInitial(int32_t readyEvent)
    {
        constexpr uint32_t nElem = 64 * 128;
        WaitFlag<HardEvent::MTE2_V>(readyEvent);
        if (initialFp32_ == 0) {
            NdToPanels(ubState_, ubD_);
            Cast(ubStateF_, ubState_, RoundMode::CAST_NONE, nElem);
        } else {
            NdFp32ToPanels(ubStateF_, ubNdF_);
            Cast(ubState_, ubStateF_, RoundMode::CAST_RINT, nElem);
        }
    }

    __aicore__ inline void LoadInitial(int64_t elem)
    {
        // Event 1. PrepareLoad owns event 0, and both copies are in flight.
        IssueInitial(elem, 1);
        ConvertInitial(1);
    }

    __aicore__ inline void InitState()
    {
        constexpr uint32_t nElem = 64 * 128;
        if (hasInitial_ != 0) {
            const int64_t elem = static_cast<int64_t>(
                (static_cast<uint64_t>(batchIdx_) * valueHeadNum_ + headIdx_) * kDim * kDim +
                static_cast<uint64_t>(sub_) * nElem);
            LoadInitial(elem);
        } else {
            Duplicate(ubState_, static_cast<bfloat16_t>(0), nElem);
            Duplicate(ubStateF_, 0.f, nElem);
        }
        SetFlag<HardEvent::V_MTE3>(1);
    }

    __aicore__ inline void RunCumsum(LocalTensor<float> &g, LocalTensor<float> &eg)
    {
        if constexpr (kFastInfer) {
            CumsumExp2VF<false>(g, eg, ubSh_);
        } else {
            CumsumExp2VF<true>(g, eg, ubSh_);
        }
    }

    __aicore__ inline void LoadGate(uint32_t chunk)
    {
        const int64_t token = vTokenBase_ + static_cast<int64_t>(chunk) * kBt;
        const uint32_t rows = ChunkRows(chunk);
        if (rows == static_cast<uint32_t>(kBt)) {
            DataCopy(ubG2_, gGm_[token], kBt);
        } else {
            Duplicate(ubG2_, 0.f, static_cast<uint32_t>(kBt));
            SetFlag<HardEvent::V_MTE2>(1);
            WaitFlag<HardEvent::V_MTE2>(1);
            CopyGmToUb(ubG2_, gGm_, token, rows);
        }
        SetFlag<HardEvent::MTE2_V>(2);
        WaitFlag<HardEvent::MTE2_V>(2);
        RunCumsum(ubG2_, ubEg2_);
    }

    // The decay load already drains the vector pipe. The unsafe count is the
    // next word in that same window, so v_new does not take a second drain.
    __aicore__ inline float DecayOf(LocalTensor<float> eg, bool &useDiff)
    {
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        useDiff = eg.GetValue(kEgUnsafe) != 0.0f;
        return eg.GetValue(kBt - 1);
    }

    // Prologue only. Later chunks reuse the DecayOf drain.
    __aicore__ inline bool EgUseDiff(LocalTensor<float> eg)
    {
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        return eg.GetValue(kEgUnsafe) != 0.0f;
    }

    // GM loads only. Issued before the inverse VF so the L2 wait is not an MTE2 stall.
    __aicore__ inline void PrepareLoad(uint32_t chunk)
    {
        if constexpr (!kFastInfer) {
            if (hatCopyLive_ != 0) {
                WaitFlag<HardEvent::MTE3_MTE2>(5);
                hatCopyLive_ = 0;
            }
        }
        const int64_t qToken = qTokenBase_ + static_cast<int64_t>(chunk) * kBt;
        const int64_t vToken = vTokenBase_ + static_cast<int64_t>(chunk) * kBt;
        const uint32_t rows = ChunkRows(chunk);
        if (rows == static_cast<uint32_t>(kBt)) {
            const int32_t nRow = kBt * kDim;
            DataCopy(ubQ_, qGm_[qToken * kDim], nRow);
            DataCopy(ubK_, kGm_[qToken * kDim], nRow);
            DataCopy(ubV_, vGm_[vToken * kDim], nRow);
            DataCopy(ubG_, gGm_[vToken], kBt);
            DataCopy(ubBeta_, betaGm_[vToken], kBt);
        } else {
            Duplicate(ubQ_, static_cast<bfloat16_t>(0), static_cast<uint32_t>(kBt * kDim));
            Duplicate(ubK_, static_cast<bfloat16_t>(0), static_cast<uint32_t>(kBt * kDim));
            Duplicate(ubV_, static_cast<bfloat16_t>(0), static_cast<uint32_t>(kBt * kDim));
            Duplicate(ubG_, 0.f, static_cast<uint32_t>(kBt));
            Duplicate(ubBeta_, static_cast<bfloat16_t>(0), static_cast<uint32_t>(kBt));
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
            const uint32_t nRow = rows * static_cast<uint32_t>(kDim);
            CopyGmToUb(ubQ_, qGm_, qToken * kDim, nRow);
            CopyGmToUb(ubK_, kGm_, qToken * kDim, nRow);
            CopyGmToUb(ubV_, vGm_, vToken * kDim, nRow);
            CopyGmToUb(ubG_, gGm_, vToken, rows);
            CopyGmToUb(ubBeta_, betaGm_, vToken, rows);
        }
        SetFlag<HardEvent::MTE2_V>(0);
    }

    // Varlen copies. A sequence start only has to be aligned for the 256-byte q/k/v row.
    __aicore__ inline void LoadGateVar(uint32_t chunk)
    {
        const int64_t token = vTokenBase_ + static_cast<int64_t>(chunk) * kBt;
        const uint32_t rows = ChunkRows(chunk);
        if (rows != static_cast<uint32_t>(kBt)) {
            Duplicate(ubG2_, 0.f, static_cast<uint32_t>(kBt));
            SetFlag<HardEvent::V_MTE2>(1);
            WaitFlag<HardEvent::V_MTE2>(1);
        }
        CopyGmToUbRelaxed(ubG2_, gGm_, token, rows);
        SetFlag<HardEvent::MTE2_V>(2);
        WaitFlag<HardEvent::MTE2_V>(2);
        RunCumsum(ubG2_, ubEg2_);
    }

    __aicore__ inline void PrepareLoadVar(uint32_t chunk)
    {
        if constexpr (!kFastInfer) {
            if (hatCopyLive_ != 0) {
                WaitFlag<HardEvent::MTE3_MTE2>(5);
                hatCopyLive_ = 0;
            }
        }
        const int64_t qToken = qTokenBase_ + static_cast<int64_t>(chunk) * kBt;
        const int64_t vToken = vTokenBase_ + static_cast<int64_t>(chunk) * kBt;
        const uint32_t rows = ChunkRows(chunk);
        if (rows != static_cast<uint32_t>(kBt)) {
            Duplicate(ubQ_, static_cast<bfloat16_t>(0), static_cast<uint32_t>(kBt * kDim));
            Duplicate(ubK_, static_cast<bfloat16_t>(0), static_cast<uint32_t>(kBt * kDim));
            Duplicate(ubV_, static_cast<bfloat16_t>(0), static_cast<uint32_t>(kBt * kDim));
            Duplicate(ubG_, 0.f, static_cast<uint32_t>(kBt));
            Duplicate(ubBeta_, static_cast<bfloat16_t>(0), static_cast<uint32_t>(kBt));
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
        }
        const uint32_t nRow = rows * static_cast<uint32_t>(kDim);
        CopyGmToUbRelaxed(ubQ_, qGm_, qToken * kDim, nRow);
        CopyGmToUbRelaxed(ubK_, kGm_, qToken * kDim, nRow);
        CopyGmToUbRelaxed(ubV_, vGm_, vToken * kDim, nRow);
        CopyGmToUbRelaxed(ubG_, gGm_, vToken, rows);
        CopyGmToUbRelaxed(ubBeta_, betaGm_, vToken, rows);
        SetFlag<HardEvent::MTE2_V>(0);
    }

    __aicore__ inline bool KeyOwner() const
    {
        return group_ <= 1U || (headIdx_ % group_) == 0U;
    }

    template <typename T>
    __aicore__ inline void CopyUbToGmCount(GlobalTensor<T> &dst, LocalTensor<T> &src, int64_t offset, uint32_t count)
    {
        const uint32_t bytes = count * static_cast<uint32_t>(sizeof(T));
        if (bytes >= 32U && (bytes & 31U) == 0U) {
            DataCopy(dst[offset], src, count);
            return;
        }
        DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = bytes;
        params.srcStride = 0;
        params.dstStride = 0;
        params.rsv = 0;
        DataCopyPad(dst[offset], src, params);
    }

    // ND hat and rstd were produced by the export VF. The cube flag is already
    // set, so this MTE3 copy overlaps the next vector step.
    __aicore__ inline void StoreHat(GlobalTensor<bfloat16_t> &hatGm, GlobalTensor<float> &rstdGm,
                                   LocalTensor<bfloat16_t> &hatUb, LocalTensor<float> &rstdUb, uint32_t chunk)
    {
        const uint32_t rows = ChunkRows(chunk);
        const int64_t token = qTokenBase_ + static_cast<int64_t>(chunk) * kBt;
        CopyUbToGmCount(hatGm, hatUb, token * kDim, rows * static_cast<uint32_t>(kDim));
        CopyUbToGmCount(rstdGm, rstdUb, token, rows);
    }

    // K's L2 only. The L1 slot is still the live chunk's K until D has read it,
    // so the copy and kFlagQk are PublishKFlag, after ApplyD.
    __aicore__ inline void PublishK()
    {
        if constexpr (!kFastInfer) {
            if (betaCopyLive_ != 0) {
                WaitFlag<HardEvent::MTE3_V>(7);
                betaCopyLive_ = 0;
            }
        }
        WaitFlag<HardEvent::MTE2_V>(0);
        // The previous publish may still be reading the NZ buffers this VF overwrites.
        if (nzArmed_ != 0) {
            WaitFlag<HardEvent::MTE3_V>(3);
            nzArmed_ = 0;
        }
        if constexpr (kFastInfer) {
            BetaSigmoidVF<false>(ubBeta_, ubBe_);
        } else if (allowNegEigval_ != 0) {
            BetaSigmoidVF<true>(ubBeta_, ubBe_);
        } else {
            BetaSigmoidVF<false>(ubBeta_, ubBe_);
        }
        RunCumsum(ubG_, ubEg_);
        if constexpr (kFastInfer) {
            L2NormKAndKbgVF(ubK_, ubKnz_, ubKbg_, ubBe_, ubEg_);
        } else if (outL2_ != 0 && KeyOwner()) {
            L2NormKAndKbgExportVF(ubK_, ubKnz_, ubKbg_, ubBe_, ubEg_, kRstdUb_);
        } else {
            L2NormKAndKbgVF(ubK_, ubKnz_, ubKbg_, ubBe_, ubEg_);
        }
    }

    __aicore__ inline void PublishKFlag(uint32_t chunk)
    {
        const uint32_t slot = chunk & 1U;
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        CopyPaddedNz32ToL1(l1K_[slot], ubKnz_);
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagQk);
        if constexpr (!kFastInfer) {
            if (outL2_ != 0 && KeyOwner()) {
                StoreHat(kHatGm_, kRstdGm_, ubK_, kRstdUb_, chunk);
            }
            if (outGA_ != 0) {
                const uint32_t rows = ChunkRows(chunk);
                const int64_t token = vTokenBase_ + static_cast<int64_t>(chunk) * kBt;
                // ubG_ holds the natural cumsum after CumsumExp2VF. The q-hat store
                // later sets MTE3_MTE2(5) when this AIV also exports L2. Otherwise
                // the next PrepareLoad must wait for this 32-wide copy itself.
                CopyUbToGmCount(gCumsumGm_, ubG_, token, rows);
                if (outL2_ == 0 || !KeyOwner()) {
                    SetFlag<HardEvent::MTE3_MTE2>(5);
                    hatCopyLive_ = 1;
                }
            }
            if (outBeta_ != 0) {
                const uint32_t rows = ChunkRows(chunk);
                const int64_t token = vTokenBase_ + static_cast<int64_t>(chunk) * kBt;
                CopyUbToGmCount(betaEffGm_, ubBe_, token, rows);
                SetFlag<HardEvent::MTE3_V>(7);
                betaCopyLive_ = 1;
            }
        }
    }

    // Q L2 and the v scale. UB only: q_exp is still the live chunk's until q@H,
    // so the L1 copies are PublishQFlag, after ApplyD.
    __aicore__ inline void PublishQ()
    {
        if constexpr (kFastInfer) {
            L2NormQAndQexpVF(ubQ_, ubQnz_, ubQexp_, ubEg_);
        } else if (outL2_ != 0 && KeyOwner()) {
            L2NormQAndQexpExportVF(ubQ_, ubQnz_, ubQexp_, ubEg_, qRstdUb_);
        } else {
            L2NormQAndQexpVF(ubQ_, ubQnz_, ubQexp_, ubEg_);
        }
        ScaleRowsVF(ubV_, ubBe_, reinterpret_cast<__ubuf__ bfloat16_t *>(ubVnz_.GetPhyAddr()));
    }

    __aicore__ inline void PublishQFlag(uint32_t chunk)
    {
        const uint32_t slot = chunk & 1U;
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        CopyPaddedNz32ToL1(l1Q_[slot], ubQnz_);
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagQ);
        CopyPaddedNz32ToL1(l1Vb_[slot], ubVnz_);
        CopyPaddedNz32ToL1(l1Kbg_[slot], ubKbg_);
        CopyPaddedNz32ToL1(l1Qexp_[slot], ubQexp_);
        if constexpr (!kFastInfer) {
            if (outL2_ != 0 && KeyOwner()) {
                StoreHat(qHatGm_, qRstdGm_, ubQ_, qRstdUb_, chunk);
                SetFlag<HardEvent::MTE3_MTE2>(5);
                hatCopyLive_ = 1;
            }
        }
        SetFlag<HardEvent::MTE3_V>(3);
        nzArmed_ = 1;
    }

    // Prologue: both halves before the cube starts. The K slot is empty here.
    __aicore__ inline void PublishStaged(uint32_t chunk)
    {
        PublishK();
        PublishKFlag(chunk);
        PublishQ();
        PublishQFlag(chunk);
    }

    // L and the inverse stay in UB, then A goes to L1. The caller waits
    // kFlagAttn before AttnL1. A is 2KB; the cube starts A@v on kFlagInv.
    // egUseDiff_ is already visible: the prologue drains once, and every later
    // chunk reuses the DecayOf drain from the previous iteration.
    __aicore__ inline void InverseL1(uint32_t chunk, bool useSnapshot = false)
    {
        if constexpr (!kFastInfer) {
            if (aCopyLive_ != 0) {
                WaitFlag<HardEvent::MTE3_V>(2);
                aCopyLive_ = 0;
            }
        }
        LocalTensor<float> eg = useSnapshot ? ubEg2_ : ubEg_;
        LocalTensor<float> be = useSnapshot ? ubG2_ : ubBe_;
        GateAttnVF<1>(eg, be, ubKkt_, ubQk_, ubL_, ubAttn_, egUseDiff_);
        InvertAVF(ubL_, ubA_, ubAbf_, ubEye_);
        const uint32_t slot = chunk & 1U;
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        CopyNdToL1(l1A_[slot], ubAbf_, kBt, kBt);
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagInv);
        if constexpr (!kFastInfer) {
            if (outGA_ != 0) {
                const uint32_t rows = ChunkRows(chunk);
                const int64_t token = vTokenBase_ + static_cast<int64_t>(chunk) * kBt;
                CopyUbToGmCount(aGm_, ubAbf_, token * kBt, rows * static_cast<uint32_t>(kBt));
                SetFlag<HardEvent::MTE3_V>(2);
                aCopyLive_ = 1;
            }
        }
    }

    __aicore__ inline void AttnL1(uint32_t chunk, bool useSnapshot = false)
    {
        const uint32_t slot = chunk & 1U;
        LocalTensor<float> eg = useSnapshot ? ubEg2_ : ubEg_;
        LocalTensor<float> be = useSnapshot ? ubG2_ : ubBe_;
        GateAttnVF<2>(eg, be, ubKkt_, ubQk_, ubL_, ubAttn_, egUseDiff_);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        CopyNdToL1(l1Attn_[slot], ubAttn_, kBt, kBt);
    }

    __aicore__ inline void CopyStatePanelsTo(LocalTensor<bfloat16_t> dst, uint32_t fc0, uint32_t nFc)
    {
        constexpr uint32_t kRows = 64;
        constexpr uint32_t kFull = 128;
        constexpr uint16_t kBurst = static_cast<uint16_t>(kRows * 16 * sizeof(bfloat16_t) / 32);
        for (uint32_t fc = fc0; fc < fc0 + nFc; ++fc) {
            DataCopy(dst[fc * kFull * 16 + sub_ * kRows * 16], ubState_[fc * kRows * 16],
                     DataCopyParams(1, kBurst, 0, 0));
        }
    }

    __aicore__ inline void CopyStatePanels(uint32_t fc0, uint32_t nFc)
    {
        CopyStatePanelsTo(l1H_, fc0, nFc);
    }

    // Initial state is complete before either flag, so chunk 0's two N-halves
    // both see the full H.
    __aicore__ inline void UploadH()
    {
        WaitFlag<HardEvent::V_MTE3>(1);
        CopyStatePanels(0, kDim / 16);
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagH0);
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagH);
        if (outH_ != 0) {
            SetFlag<HardEvent::MTE3_V>(6);
            stateReadLive_ = 1;
        }
    }

    // Padded 32-row NZ stays in UB. MTE3 skips the 32 B hole; L1 stays tight.
    // Packing the hole on the vector pipe costs as much as the bank stall it removes.
    __aicore__ inline void CopyPaddedNz32ToL1(LocalTensor<bfloat16_t> l1, LocalTensor<bfloat16_t> nz)
    {
        constexpr uint16_t nFrac = static_cast<uint16_t>(kDim / 16);
        DataCopy(l1, nz, DataCopyParams(nFrac, static_cast<uint16_t>(kBt), 1, 0));
    }

    // 16 padded rows and an optional 64-column panel. Source gaps are bank pads;
    // the destination gap is the other AIV's half.
    __aicore__ inline void CopyHalfNz(LocalTensor<bfloat16_t> l1, LocalTensor<bfloat16_t> nz, uint32_t row0,
                                      uint32_t col0 = 0, uint32_t nCols = kDim)
    {
        const uint16_t nFrac = static_cast<uint16_t>(nCols / 16);
        constexpr uint16_t burst = static_cast<uint16_t>(16 * 16 * sizeof(bfloat16_t) / 32);
        constexpr uint16_t gap = static_cast<uint16_t>((kBt - 16) * 16 * sizeof(bfloat16_t) / 32);
        DataCopy(l1[col0 * kBt + row0 * 16], nz[col0 * kHalfNzBlkStride],
                 DataCopyParams(nFrac, burst, 1, gap));
    }

    __aicore__ inline void EmitV(LocalTensor<float> eg, bool useDiff)
    {
        const uint32_t row0 = sub_ * 16;
        VnewHalfVF(ubU_, eg, ubVn_, ubVg_, row0, 0, 16, useDiff);
        SetFlag<HardEvent::V_MTE3>(4);
        WaitFlag<HardEvent::V_MTE3>(4);
        CopyHalfNz(l1Vn_, ubVn_, row0);
        CopyHalfNz(l1Vg_, ubVg_, row0);
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagV);
    }

    __aicore__ inline void StoreOutput(uint32_t chunk)
    {
        if (scale_ == 1.0f) {
            CrossCoreWaitFlag<0x4, PIPE_MTE3>(kFlagO);
        } else {
            CrossCoreWaitFlag<0x4, PIPE_V>(kFlagO);
            ScaleOutputVF(ubOfp32_, ubO_, scale_);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
        }
        // Public o is BSND [B,T,Hv,V]. UB holds this head's rows packed, so each
        // row is stored with a stride of (Hv-1)*V instead of an ACLNN transpose.
        const uint32_t rows = ChunkRows(chunk);
        const uint32_t row0 = sub_ * 16U;
        if (row0 < rows) {
            const uint32_t n = rows - row0 < 16U ? rows - row0 : 16U;
            const int64_t local = vTokenBase_ - vHeadBase_ +
                                  static_cast<int64_t>(chunk) * kBt + static_cast<int64_t>(row0);
            const int64_t gm = ((static_cast<int64_t>(batchIdx_) * static_cast<int64_t>(seqLen_) + local) *
                                    static_cast<int64_t>(valueHeadNum_) +
                                static_cast<int64_t>(headIdx_)) *
                               kDim;
            DataCopyExtParams params;
            params.blockCount = static_cast<uint16_t>(n);
            params.blockLen = static_cast<uint32_t>(kDim * sizeof(bfloat16_t));
            params.srcStride = 0;
            params.dstStride =
                static_cast<uint32_t>((valueHeadNum_ - 1U) * static_cast<uint32_t>(kDim) * sizeof(bfloat16_t));
            params.rsv = 0;
            DataCopyPad(oGm_[gm], ubO_, params);
        }
    }

    // Grid-stride uses a UB staging tile. Stream writes O directly from L0C.
    __aicore__ inline void StoreO(uint32_t chunk)
    {
        StoreOutput(chunk);
        CrossCoreSetFlag<0x4, PIPE_MTE3>(static_cast<uint16_t>(kFlagOd + sub_ * kAiv1));
    }

    // Pack just before the D wait so the gather overlaps the cube. FlushH copies
    // the ND tile after the H flag. The o / final_state path never enters here.
    __aicore__ inline void StoreH(uint32_t chunk)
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
        PanelsToNd(ubHnd_, ubState_);
        SetFlag<HardEvent::V_MTE3>(5);
        hFlushChunk_ = chunk;
    }

    __aicore__ inline void FlushH()
    {
        if (outH_ == 0) {
            return;
        }
        WaitFlag<HardEvent::V_MTE3>(5);
        const uint32_t chunk = hFlushChunk_;
        const int64_t chunkIndex = static_cast<int64_t>(hChunkBase_) + static_cast<int64_t>(chunk);
        const int64_t base = (chunkIndex * valueHeadNum_ + headIdx_) * kDim * kDim;
        DataCopy(hGm_[base + sub_ * 64U * kDim], ubHnd_, 64U * kDim);
        SetFlag<HardEvent::MTE3_V>(1);
        hTileLive0_ = 1;
    }

    // upload queues the first four panels before the second saxpy is issued, so
    // MTE3 copies them while that saxpy runs. The last chunk leaves both flags
    // for the epilogue. This is the inference body; the general path is separate
    // so the extra h-export wait is not compiled into it.
    __aicore__ inline void ApplyDFast(float decay, bool upload)
    {
        SaxpyStateVF(ubStateF_, ubState_, ubD_, decay, 0, 8);
        SetFlag<HardEvent::V_MTE3>(1);
        if (upload) {
            WaitFlag<HardEvent::V_MTE3>(1);
            CopyStatePanels(0, 4);
            CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagH0);
        }
        SaxpyStateVF(ubStateF_, ubState_, ubD_, decay, 8, 8);
        SetFlag<HardEvent::V_MTE3>(2);
        if (upload) {
            WaitFlag<HardEvent::V_MTE3>(2);
            CopyStatePanels(4, 4);
            CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagH);
        }
    }

    // [V,K] keeps every row live until the h store finishes. Releasing H before
    // that store lets the cube read L1 while MTE3 is still draining, and the
    // first 64 rows come back wrong.
    __aicore__ inline void ApplyDGeneral(float decay, bool upload)
    {
        const bool holdH = stateVFirst_ != 0 && outH_ != 0;
        SaxpyStateVF(ubStateF_, ubState_, ubD_, decay, 0, 8);
        SetFlag<HardEvent::V_MTE3>(1);
        if (upload) {
            WaitFlag<HardEvent::V_MTE3>(1);
            CopyStatePanels(0, 4);
            if (!holdH) {
                CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagH0);
            }
        }
        SaxpyStateVF(ubStateF_, ubState_, ubD_, decay, 8, 8);
        SetFlag<HardEvent::V_MTE3>(2);
        if (upload) {
            WaitFlag<HardEvent::V_MTE3>(2);
            CopyStatePanels(4, 4);
            if (!holdH) {
                CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagH);
            }
            if (outH_ != 0) {
                SetFlag<HardEvent::MTE3_V>(6);
                stateReadLive_ = 1;
            }
        }
        FlushH();
        if (upload && holdH) {
            CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagH0);
            CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagH);
        }
    }

    __aicore__ inline void ApplyD(float decay, bool upload)
    {
        if constexpr (kFastInfer) {
            ApplyDFast(decay, upload);
        } else {
            ApplyDGeneral(decay, upload);
        }
    }

    __aicore__ inline LocalTensor<float> L0COf(uint8_t bank)
    {
        return bank == 0 ? l0C0_ : l0C1_;
    }

    // K@K only. kFlagKkt is the inverse's start flag.
    __aicore__ inline void Kkt(uint32_t chunk, uint8_t bank)
    {
        const uint32_t chunkAiv = AivOf(chunk);
        const uint32_t slot = chunkAiv;
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagQk + chunkAiv * kAiv1));
        WaitFlag<HardEvent::M_MTE1>(bank);
        LocalTensor<bfloat16_t> kSrc = l1K_[slot];
        LoadL1ToL0AB(kSrc, kSrc, l0A_[bank], l0B_[bank], kBt, kBt, kDim, false, false);
        SetFlag<HardEvent::MTE1_M>(bank);
        WaitFlag<HardEvent::MTE1_M>(bank);
        WaitFlag<HardEvent::FIX_M>(bank);
        MmadL0ToL0C(l0A_[bank], l0B_[bank], L0COf(bank), kBt, kBt, kDim, true);
        SetFlag<HardEvent::M_MTE1>(bank);
        SetFlag<HardEvent::M_FIX>(bank);
        WaitFlag<HardEvent::M_FIX>(bank);
        FixpipeFp32Ub(ubKkt_, L0COf(bank), kBt, kBt, static_cast<uint8_t>(chunkAiv));
        SetFlag<HardEvent::FIX_M>(bank);
        CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kFlagKkt + chunkAiv * kAiv1));
    }

    __aicore__ inline void Qk(uint32_t chunk, uint8_t bank)
    {
        const uint32_t chunkAiv = AivOf(chunk);
        const uint32_t slot = chunkAiv;
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagQ + chunkAiv * kAiv1));
        WaitFlag<HardEvent::M_MTE1>(bank);
        LocalTensor<bfloat16_t> qSrc = l1Q_[slot];
        LocalTensor<bfloat16_t> kSrc = l1K_[slot];
        LoadL1ToL0AB(qSrc, kSrc, l0A_[bank], l0B_[bank], kBt, kBt, kDim, false, false);
        SetFlag<HardEvent::MTE1_M>(bank);
        WaitFlag<HardEvent::MTE1_M>(bank);
        WaitFlag<HardEvent::FIX_M>(bank);
        MmadL0ToL0C(l0A_[bank], l0B_[bank], L0COf(bank), kBt, kBt, kDim, true);
        SetFlag<HardEvent::M_MTE1>(bank);
        SetFlag<HardEvent::M_FIX>(bank);
        WaitFlag<HardEvent::M_FIX>(bank);
        FixpipeFp32Ub(ubQk_, L0COf(bank), kBt, kBt, static_cast<uint8_t>(chunkAiv));
        SetFlag<HardEvent::FIX_M>(bank);
        CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kFlagAttn + chunkAiv * kAiv1));
    }

    // bothBanks: K@K on bank 0 and Q@K on bank 1, so the Q load overlaps the K mad.
    // Otherwise both gemms stay on bank 1 and bank 0 (the live H) is left alone.
    __aicore__ inline void KktQk(uint32_t chunk, bool bothBanks)
    {
        const uint8_t b0 = bothBanks ? static_cast<uint8_t>(0) : static_cast<uint8_t>(1);
        const uint8_t b1 = bothBanks ? static_cast<uint8_t>(1) : b0;
        Kkt(chunk, b0);
        Qk(chunk, b1);
    }

    // A@v stays in l0C0 as u. A@kbg is W: fixpipe it to L1 and load L0A before the H wait.
    __aicore__ inline void MatmulAvAndKbgLoadW(uint32_t slot)
    {
        // A@v on bank 0. u stays in l0C0, so this mad does not signal FIX.
        // Bank 1 is taken before the load and returned before the mad, so
        // A@kbg's load overlaps A@v. kbg is stored negated, so w@H accumulates -p.
        WaitFlag<HardEvent::M_MTE1>(1);
        WaitFlag<HardEvent::M_MTE1>(0);
        LoadL1ToL0AB(l1A_[slot], l1Vb_[slot], l0A_[0], l0B_[0], kBt, kDim, kBt, false, true);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        SetFlag<HardEvent::M_MTE1>(1);
        WaitFlag<HardEvent::FIX_M>(0);
        MmadL0ToL0C(l0A_[0], l0B_[0], l0C0_, kBt, kDim, kBt, true);
        SetFlag<HardEvent::M_MTE1>(0);

        WaitFlag<HardEvent::M_MTE1>(1);
        LoadL1ToL0AB(l1A_[slot], l1Kbg_[slot], l0A_[1], l0B_[1], kBt, kDim, kBt, false, true);
        SetFlag<HardEvent::MTE1_M>(1);
        WaitFlag<HardEvent::MTE1_M>(1);
        WaitFlag<HardEvent::FIX_M>(1);
        MmadL0ToL0C(l0A_[1], l0B_[1], l0C1_, kBt, kDim, kBt, true);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::M_FIX>(1);
        // W's fixpipe and L0 reload do not need H. Queue them before the
        // scalar stall so they run during saxpy. H is the only load left
        // after the flag, and it lands in L0B while W already sits in L0A.
        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::M_FIX>(1);
        FixpipeBf16L1(l1W_[slot], l0C1_, kBt, kDim);
        SetFlag<HardEvent::FIX_M>(1);
        SetFlag<HardEvent::FIX_MTE1>(0);
        WaitFlag<HardEvent::FIX_MTE1>(0);
        LoadL1ToL0A(l1W_[slot], l0A_[0], kBt, kDim, false);
        SetFlag<HardEvent::MTE1_M>(0);
    }

    // [K,V] can start the first half after panels 0-3. [V,K] rows need every K
    // panel, so both halves wait until the second saxpy has uploaded.
    __aicore__ inline void WaitHForWH(bool firstHalf)
    {
        if constexpr (!kFastInfer) {
            if (stateVFirst_ != 0) {
                if (!firstHalf) {
                    return;
                }
                CrossCoreWaitFlag<0x4, PIPE_MTE1>(kFlagH0);
                CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagH0 + kAiv1));
                CrossCoreWaitFlag<0x4, PIPE_MTE1>(kFlagH);
                CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagH + kAiv1));
                return;
            }
        }
        if (firstHalf) {
            CrossCoreWaitFlag<0x4, PIPE_MTE1>(kFlagH0);
            CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagH0 + kAiv1));
        } else {
            CrossCoreWaitFlag<0x4, PIPE_MTE1>(kFlagH);
            CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagH + kAiv1));
        }
    }

    // Columns 0-63. Panels 0-3 are copied before the second saxpy, so this half
    // runs while columns 64-127 are still being updated. W stays the full K.
    __aicore__ inline void MatmulWHCols0To63()
    {
        if constexpr (kFastInfer) {
            LoadL1NzHCols(l1H_, l0B_[0], 0);
        } else if (stateVFirst_ != 0) {
            LoadL1NzHRows(l1H_, l0B_[0], 0);
        } else {
            LoadL1NzHCols(l1H_, l0B_[0], 0);
        }
        SetFlag<HardEvent::MTE1_M>(1);
        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(1);
        MmadL0ToL0C(l0A_[0], l0B_[0], l0C0_, kBt, 64, kDim, false);
    }

    // Columns 64-127, then the fixpipe of u is v_new. L0C is n-major, so those
    // columns of a [32, 128] tile start at 2048 floats.
    __aicore__ inline void MatmulWHCols64To127WriteVnew()
    {
        if constexpr (kFastInfer) {
            LoadL1NzHCols(l1H_, l0B_[1], 4);
        } else if (stateVFirst_ != 0) {
            LoadL1NzHRows(l1H_, l0B_[1], 4);
        } else {
            LoadL1NzHCols(l1H_, l0B_[1], 4);
        }
        SetFlag<HardEvent::MTE1_M>(1);
        WaitFlag<HardEvent::MTE1_M>(1);
        MmadL0ToL0C(l0A_[0], l0B_[1], l0C0_[2048], kBt, 64, kDim, false);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixpipeHalfBf16(ubU_, l0C0_, kBt, kDim);
        SetFlag<HardEvent::FIX_M>(0);
        CrossCoreSetFlag<0x4, PIPE_FIX>(kFlagP);
        CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kFlagP + kAiv1));
    }

    // Full H and q_exp. The MTE1_M(0) token is set in the caller, around kFlagV,
    // so that Set and Wait stay in one function.
    __aicore__ inline void ReloadHAndQexp(uint32_t slot)
    {
        WaitFlag<HardEvent::M_MTE1>(0);
        if constexpr (kFastInfer) {
            LoadL1ToL0B(l1H_, l0B_[0], kDim, kDim, true);
        } else {
            // [K,V] H is already [k, n]. Physical [V,K] is [n, k], so the load
            // transpose flips and q@H still produces [BT, V].
            LoadL1ToL0B(l1H_, l0B_[0], kDim, kDim, stateVFirst_ == 0);
        }
        LoadL1ToL0A(l1Qexp_[slot], l0A_[0], kBt, kDim, false);
    }

    // q@H keeps bank 0 and the low 16KB of l0C0 for o. D's K and v_g load into
    // bank 1 under that mad. The second K tile reuses v_g and loads into bank 0
    // once q@H has released it. L0C for D is at 64KB.
    __aicore__ inline void MatmulQexpHAndD(uint32_t slot)
    {
        WaitFlag<HardEvent::FIX_M>(0);
        MmadL0ToL0C(l0A_[0], l0B_[0], l0C0_, kBt, kDim, kDim, true);
        SetFlag<HardEvent::M_MTE1>(0);

        constexpr int kDm = 64;
        constexpr uint32_t kL0cD = 16 * 1024;
        WaitFlag<HardEvent::M_MTE1>(1);
        LocalTensor<bfloat16_t> kSrc;
        if constexpr (kFastInfer) {
            kSrc = l1K_[slot];
            LoadL1ToL0AB(l1K_[slot], l1Vg_, l0A_[1], l0B_[1], kDm, kDim, kBt, true, true);
        } else if (stateVFirst_ != 0) {
            // D lands as [V,K]: each AIV owns 64 V-rows and the full K.
            kSrc = l1Vg_;
            LoadL1ToL0AB(l1Vg_, l1K_[slot], l0A_[1], l0B_[1], kDm, kDim, kBt, true, true);
        } else {
            kSrc = l1K_[slot];
            LoadL1ToL0AB(l1K_[slot], l1Vg_, l0A_[1], l0B_[1], kDm, kDim, kBt, true, true);
        }
        SetFlag<HardEvent::MTE1_M>(1);
        WaitFlag<HardEvent::M_MTE1>(0);
        auto kPart = kSrc[static_cast<uint32_t>(2 * 2 * kBt * 16)];
        LoadL1ToL0A(kPart, l0A_[0], kDm, kBt, true);
        SetFlag<HardEvent::MTE1_M>(0);
        LocalTensor<float> l0cD = l0C0_[kL0cD];
        WaitFlag<HardEvent::MTE1_M>(1);
        MmadL0ToL0C(l0A_[1], l0B_[1], l0cD, kDm, kDim, kBt, true);
        // fixpipe0 starts when this mad ends, so it overlaps the second mad.
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        MmadL0ToL0C(l0A_[0], l0B_[1], l0cD[static_cast<uint32_t>(kDm * kDim)], kDm, kDim, kBt, true);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_MTE1>(1);

        WaitFlag<HardEvent::M_FIX>(0);
        FixpipeBf16UbNz(ubD_, l0cD, kDm, kDim, 0);
        SetFlag<HardEvent::FIX_M>(0);
        CrossCoreSetFlag<0x4, PIPE_FIX>(kFlagD);

        WaitFlag<HardEvent::FIX_M>(1);
        SetFlag<HardEvent::M_FIX>(1);
        WaitFlag<HardEvent::M_FIX>(1);
        FixpipeBf16UbNz(ubD_, l0cD[static_cast<uint32_t>(kDm * kDim)], kDm, kDim, 1);
        SetFlag<HardEvent::FIX_M>(1);
        CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kFlagD + kAiv1));
    }

    // attn@v_new accumulates into q@H's L0C. The o fixpipe waits until the
    // previous chunk has finished reading ubO_.
    __aicore__ inline void MatmulAttnVnew(uint32_t slot)
    {
        WaitFlag<HardEvent::M_MTE1>(1);
        LoadL1ToL0AB(l1Attn_[slot], l1Vn_, l0A_[1], l0B_[1], kBt, kDim, kBt, false, true);
        SetFlag<HardEvent::MTE1_M>(1);
        WaitFlag<HardEvent::MTE1_M>(1);
        MmadL0ToL0C(l0A_[1], l0B_[1], l0C0_, kBt, kDim, kBt, false);
        SetFlag<HardEvent::M_MTE1>(1);
        WaitFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
    }

    __aicore__ inline void FixpipeScaledO()
    {
        if (scale_ == 1.0f) {
            FixpipeHalfBf16(ubO_, l0C0_, kBt, kDim);
        } else {
            FixpipeFp32Ub<true>(ubOfp32_, l0C0_, kBt, kDim);
        }
        SetFlag<HardEvent::FIX_M>(0);
        CrossCoreSetFlag<0x4, PIPE_FIX>(kFlagO);
        CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kFlagO + kAiv1));
    }

    __aicore__ inline void ProcessAiv()
    {
        if (!hasWork_) {
            return;
        }
        // sub_ is 0 or 1, so both AIVs have a prologue chunk once there are two
        // or more. A single chunk is only AIV0's; AIV1 still runs that chunk below.
        const bool moreThanOneChunk = nChunk_ > 1;
        const bool loadPrologue = sub_ == 0 || moreThanOneChunk;
        // One issue for the whole core. The first PrepareLoad then runs on MTE2
        // while this VF is still on the vector pipe. InitState uses MTE2_V(1).
        GenAuxMatrixVF(ubSh_, ubEye_);
        // prefetched: the previous task already issued this task's PrepareLoad
        // so it overlaps that task's final-state store.
        bool prefetched = false;
        // BF16 final reads ubD_ on MTE3. The next task's BF16 initial copy writes
        // that buffer on MTE2. FP32 final reads ubNdF_; the next head's inverse
        // reuses that range, so the vector waits for the store.
        bool stateLive = false;
        bool stateNdLive = false;
        for (uint32_t head = blockIdx_; head < totalHeads_; head += aicNum_) {
            if (!prefetched) {
                GetCurIdx(head);
                if (loadPrologue) {
                    PrepareLoad(sub_);
                }
            }
            prefetched = false;
            if (stateNdLive) {
                WaitFlag<HardEvent::MTE3_V>(4);
            }
            if (stateLive) {
                WaitFlag<HardEvent::MTE3_MTE2>(0);
            }
            InitState();
            if (loadPrologue) {
                PublishStaged(sub_);
            }
            // Chunk 0 and chunk 1 already have K@K from the prologue, so the AIV
            // each chunk belongs to inverts once here. Chunk 0 finishes before
            // the initial H upload. Chunk 1 stays after that upload and overlaps
            // chunk 0's A@v. Later chunks are inverted one iteration early.
            if (AivOf(0) == sub_) {
                CrossCoreWaitFlag<0x4, PIPE_V>(kFlagKkt);
                egUseDiff_ = EgUseDiff(ubEg_);
                InverseL1(0);
                CrossCoreWaitFlag<0x4, PIPE_V>(kFlagAttn);
                AttnL1(0);
            }
            UploadH();
            if (moreThanOneChunk && AivOf(1) == sub_) {
                CrossCoreWaitFlag<0x4, PIPE_V>(kFlagKkt);
                egUseDiff_ = EgUseDiff(ubEg_);
                InverseL1(1);
                CrossCoreWaitFlag<0x4, PIPE_V>(kFlagAttn);
                AttnL1(1);
            }
            for (uint32_t c = 0; c < nChunk_; ++c) {
                const uint32_t chunkAiv = AivOf(c);
                const bool onThisAiv = chunkAiv == sub_;
                if constexpr (!kFastInfer) {
                    StoreH(c);
                }
                if (!onThisAiv) {
                    LoadGate(c);
                }
                // eg of this chunk is saved before the next publish, which reuses ubEg_.
                // L2 is after the H upload: the next chunk's w@H was waiting on it.
                const uint32_t nxt = c + 2;
                LocalTensor<float> egNow = onThisAiv ? ubEg_ : ubEg2_;
                if (onThisAiv && nxt < nChunk_) {
                    Copy64(ubScratch_, ubEg_);
                    egNow = ubScratch_;
                }
                // Next chunk's GM load overlaps v_new, o and the saxpy. It used to
                // sit inside PublishStaged, in front of the cube's K@K / V wait.
                if (onThisAiv && nxt < nChunk_) {
                    PrepareLoad(nxt);
                }
                CrossCoreWaitFlag<0x4, PIPE_V>(kFlagP);
                bool useDiff = false;
                const float decay = DecayOf(egNow, useDiff);
                egUseDiff_ = ubEg_.GetValue(kEgUnsafe) != 0.0f;
                EmitV(egNow, useDiff);
                // K flag before o / saxpy / H. The next cube's K@K sits behind it,
                // and those three used to push the L2 past that wait.
                if (onThisAiv && nxt < nChunk_) {
                    PublishK();
                }
                // The solve does not read P, but it shares this vector with v_new.
                // Running it first holds off kFlagV and the cube waits there.
                // Chunk 1 was inverted before this loop.
                if (!onThisAiv && c > 0 && c + 1 < nChunk_) {
                    CrossCoreWaitFlag<0x4, PIPE_V>(kFlagKkt);
                    InverseL1(c + 1);
                    CrossCoreWaitFlag<0x4, PIPE_V>(kFlagAttn);
                    AttnL1(c + 1);
                }
                // D does not read o. Saxpy and the next H are queued before o is stored.
                CrossCoreWaitFlag<0x4, PIPE_V>(kFlagD);
                ApplyD(decay, c + 1 < nChunk_);
                if (onThisAiv && nxt < nChunk_) {
                    PublishKFlag(nxt);
                    PublishQ();
                    PublishQFlag(nxt);
                }
                StoreO(c);
            }
            constexpr uint32_t nElem = 64 * 128;
            const int64_t elem = static_cast<int64_t>(
                (static_cast<uint64_t>(batchIdx_) * valueHeadNum_ + headIdx_) * kDim * kDim +
                static_cast<uint64_t>(sub_) * nElem);
            const uint32_t next = head + aicNum_;
            if (loadPrologue && next < totalHeads_) {
                GetCurIdx(next);
                PrepareLoad(sub_);
                prefetched = true;
            }
            StoreState(elem);
            if (next < totalHeads_) {
                if (finalFp32_ != 0) {
                    SetFlag<HardEvent::MTE3_V>(4);
                    stateNdLive = true;
                }
                if (hasInitial_ != 0) {
                    SetFlag<HardEvent::MTE3_MTE2>(0);
                    stateLive = true;
                }
            }
        }
        if constexpr (!kFastInfer) {
            DrainExport();
        }
    }

    __aicore__ inline int64_t StateElem() const
    {
        constexpr uint32_t nElem = 64 * 128;
        return static_cast<int64_t>((static_cast<uint64_t>(stateSlot_) * valueHeadNum_ + headIdx_) * kDim * kDim +
                                    static_cast<uint64_t>(sub_) * nElem);
    }

    struct VarlenTask {
        uint32_t head;
        uint32_t seq;
    };

    __aicore__ inline VarlenTask FirstVarlenTask() const
    {
        return {blockIdx_ % valueHeadNum_, blockIdx_ / valueHeadNum_};
    }

    __aicore__ inline VarlenTask NextVarlenTask(VarlenTask task, uint32_t prefixTasks) const
    {
        // The last full round may end inside a sequence. Stop before prefetching the tail.
        if (prefixTasks != 0U && task.seq * valueHeadNum_ + task.head >= prefixTasks - aicNum_) {
            return {0U, seqNum_};
        }
        // Advance the flattened (sequence, value-head) index by the grid size.
        const uint64_t nextHead = static_cast<uint64_t>(task.head) + aicNum_;
        return {static_cast<uint32_t>(nextHead % valueHeadNum_),
                task.seq + static_cast<uint32_t>(nextHead / valueHeadNum_)};
    }

    // One packed sequence. Token 0 of the sequence is cu[seq], not a global multiple of 32.
    __aicore__ inline void BindSequence(uint32_t seq)
    {
        const int64_t begin = cuGm_.GetValue(static_cast<int64_t>(seq));
        const int64_t end = cuGm_.GetValue(static_cast<int64_t>(seq) + 1);
        const uint32_t len = end > begin ? static_cast<uint32_t>(end - begin) : 0U;
        tailRows_ = len % static_cast<uint32_t>(kBt);
        nChunk_ = len == 0U ? 0U
                            : (tailRows_ == 0U ? len / static_cast<uint32_t>(kBt)
                                               : len / static_cast<uint32_t>(kBt) + 1U);
        stateSlot_ = seq;
        vTokenBase_ = vHeadBase_ + begin;
        qTokenBase_ = qHeadBase_ + begin;
        uint32_t packed = 0;
        for (uint32_t i = 0; i < seq; ++i) {
            const int64_t prevBegin = cuGm_.GetValue(static_cast<int64_t>(i));
            const int64_t prevEnd = cuGm_.GetValue(static_cast<int64_t>(i) + 1);
            const uint32_t prevLen = prevEnd > prevBegin ? static_cast<uint32_t>(prevEnd - prevBegin) : 0U;
            packed += (prevLen + static_cast<uint32_t>(kBt) - 1U) / static_cast<uint32_t>(kBt);
        }
        hChunkBase_ = packed;
    }

    __aicore__ inline void BindVarlenTask(VarlenTask task)
    {
        GetCurIdx(task.head);
        BindSequence(task.seq);
    }

    __aicore__ inline void InitStateSeq()
    {
        constexpr uint32_t nElem = 64 * 128;
        if (hasInitial_ != 0) {
            LoadInitial(StateElem());
        } else {
            Duplicate(ubState_, static_cast<bfloat16_t>(0), nElem);
            Duplicate(ubStateF_, 0.f, nElem);
        }
        SetFlag<HardEvent::V_MTE3>(1);
    }

    // Issue the initial-state copy, or zero the store buffer, before the next sequence's PrepareLoad.
    // FP32 final keeps the initial bits. BF16 final copies the BF16 initial.
    __aicore__ inline void FillEmptyUbD()
    {
        constexpr uint32_t nElem = 64 * 128;
        if (finalFp32_ != 0) {
            if (hasInitial_ != 0) {
                DataCopy(ubNdF_, initFGm_[StateElem()], nElem);
                SetFlag<HardEvent::MTE2_MTE3>(1);
            } else {
                // The previous sequence's store may still be reading ubNdF_ on MTE3.
                SetFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE3_V>(0);
                Duplicate(ubNdF_, 0.f, nElem);
                SetFlag<HardEvent::V_MTE3>(1);
                WaitFlag<HardEvent::V_MTE3>(1);
            }
            return;
        }
        if (hasInitial_ != 0) {
            DataCopy(ubD_, initGm_[StateElem()], nElem);
            SetFlag<HardEvent::MTE2_MTE3>(1);
        } else {
            // The previous sequence's store may still be reading ubD on MTE3.
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
            Duplicate(ubD_, static_cast<bfloat16_t>(0), nElem);
            SetFlag<HardEvent::V_MTE3>(1);
            WaitFlag<HardEvent::V_MTE3>(1);
        }
    }

    __aicore__ inline void EmitPreparedState(int64_t elem)
    {
        constexpr uint32_t nElem = 64 * 128;
        if (finalFp32_ != 0) {
            DataCopy(stateFGm_[elem], ubNdF_, nElem);
        } else {
            DataCopy(stateGm_[elem], ubD_, nElem);
        }
    }

    __aicore__ inline void FinishEmptyStore()
    {
        if (hasInitial_ != 0) {
            WaitFlag<HardEvent::MTE2_MTE3>(1);
        }
    }

    // Only issue GM loads for the next task. Its K publish waits until the
    // task starts, because D of the current task still reads l1K_.
    __aicore__ inline bool PrefetchNext(VarlenTask task)
    {
        if (task.seq >= seqNum_) {
            return false;
        }
        BindVarlenTask(task);
        if (nChunk_ > 0U && (sub_ == 0U || nChunk_ > 1U)) {
            PrepareLoadVar(sub_);
            return true;
        }
        return false;
    }

    __aicore__ inline void StoreState(int64_t elem)
    {
        constexpr uint32_t nElem = 64 * 128;
        WaitFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(2);
        if (nzArmed_ != 0) {
            WaitFlag<HardEvent::MTE3_V>(3);
            nzArmed_ = 0;
        }
        if (finalFp32_ != 0) {
            PanelsFp32ToNd(ubNdF_, ubStateF_);
            SetFlag<HardEvent::V_MTE3>(1);
            WaitFlag<HardEvent::V_MTE3>(1);
            DataCopy(stateFGm_[elem], ubNdF_, nElem);
        } else {
            PanelsToNd(ubD_, ubState_);
            SetFlag<HardEvent::V_MTE3>(1);
            WaitFlag<HardEvent::V_MTE3>(1);
            DataCopy(stateGm_[elem], ubD_, nElem);
        }
    }

    __aicore__ inline void RunSequence()
    {
        const bool moreThanOneChunk = nChunk_ > 1;
        const bool loadPrologue = sub_ == 0 || moreThanOneChunk;
        if (loadPrologue) {
            PublishStaged(sub_);
        }
        if (AivOf(0) == sub_) {
            CrossCoreWaitFlag<0x4, PIPE_V>(kFlagKkt);
            egUseDiff_ = EgUseDiff(ubEg_);
            InverseL1(0);
            CrossCoreWaitFlag<0x4, PIPE_V>(kFlagAttn);
            AttnL1(0);
        }
        UploadH();
        if (moreThanOneChunk && AivOf(1) == sub_) {
            CrossCoreWaitFlag<0x4, PIPE_V>(kFlagKkt);
            egUseDiff_ = EgUseDiff(ubEg_);
            InverseL1(1);
            CrossCoreWaitFlag<0x4, PIPE_V>(kFlagAttn);
            AttnL1(1);
        }
        for (uint32_t c = 0; c < nChunk_; ++c) {
            const uint32_t chunkAiv = AivOf(c);
            const bool onThisAiv = chunkAiv == sub_;
            if constexpr (!kFastInfer) {
                StoreH(c);
            }
            if (!onThisAiv) {
                LoadGateVar(c);
            }
            const uint32_t nxt = c + 2;
            LocalTensor<float> egNow = onThisAiv ? ubEg_ : ubEg2_;
            if (onThisAiv && nxt < nChunk_) {
                Copy64(ubScratch_, ubEg_);
                egNow = ubScratch_;
            }
            if (onThisAiv && nxt < nChunk_) {
                PrepareLoadVar(nxt);
            }
            CrossCoreWaitFlag<0x4, PIPE_V>(kFlagP);
            bool useDiff = false;
            const float decay = DecayOf(egNow, useDiff);
            egUseDiff_ = ubEg_.GetValue(kEgUnsafe) != 0.0f;
            EmitV(egNow, useDiff);
            if (onThisAiv && nxt < nChunk_) {
                PublishK();
            }
            if (!onThisAiv && c > 0 && c + 1 < nChunk_) {
                CrossCoreWaitFlag<0x4, PIPE_V>(kFlagKkt);
                InverseL1(c + 1);
                CrossCoreWaitFlag<0x4, PIPE_V>(kFlagAttn);
                AttnL1(c + 1);
            }
            CrossCoreWaitFlag<0x4, PIPE_V>(kFlagD);
            ApplyD(decay, c + 1 < nChunk_);
            if (onThisAiv && nxt < nChunk_) {
                PublishKFlag(nxt);
                PublishQ();
                PublishQFlag(nxt);
            }
            StoreO(c);
        }
    }

    __aicore__ inline void ProcessAivVarlen(uint32_t prefixTasks)
    {
        if (!hasWork_) {
            return;
        }
        GenAuxMatrixVF(ubSh_, ubEye_);
        bool prefetched = false;
        bool stateLive = false;
        bool stateNdLive = false;
        for (auto task = FirstVarlenTask(); task.seq < seqNum_;) {
            if (!prefetched) {
                BindVarlenTask(task);
            }
            task = NextVarlenTask(task, prefixTasks);
            if (stateNdLive) {
                WaitFlag<HardEvent::MTE3_V>(4);
                stateNdLive = false;
            }
            if (stateLive) {
                WaitFlag<HardEvent::MTE3_MTE2>(0);
                stateLive = false;
            }
            const int64_t elem = StateElem();
            if (nChunk_ == 0U) {
                FillEmptyUbD();
                prefetched = PrefetchNext(task);
                FinishEmptyStore();
                EmitPreparedState(elem);
            } else {
                const bool loadPrologue = sub_ == 0 || nChunk_ > 1;
                if (!prefetched && loadPrologue) {
                    PrepareLoadVar(sub_);
                }
                InitStateSeq();
                RunSequence();
                prefetched = PrefetchNext(task);
                StoreState(elem);
            }
            if (task.seq < seqNum_) {
                if (finalFp32_ != 0) {
                    SetFlag<HardEvent::MTE3_V>(4);
                    stateNdLive = true;
                }
                SetFlag<HardEvent::MTE3_MTE2>(0);
                stateLive = true;
            }
        }
        if constexpr (!kFastInfer) {
            DrainExport();
        }
    }

    // A tail-inactive cube can have more ordinary work than the first pairs.
    // Its ordinary loop uses MTE1, M and FIX, leaving MTE2 free for mode-0 credits.
    __aicore__ inline uint32_t FirstCreditChunk(VarlenTask task, uint32_t prefixTasks) const
    {
        if (prefixTasks == 0U || blockIdx_ < 2U * sparseTasks_ ||
            task.seq * valueHeadNum_ + task.head < prefixTasks - aicNum_) {
            return nChunk_;
        }
        const uint32_t peer = (prefixTasks - aicNum_ + 2U * sparseTasks_ - 1U) / valueHeadNum_;
        if (peer == task.seq) {
            return nChunk_;
        }
        const int64_t start = cuGm_.GetValue(peer);
        const int64_t end = cuGm_.GetValue(peer + 1U);
        return static_cast<uint32_t>((end - start + kBt - 1) / kBt);
    }

    __aicore__ inline uint32_t ProcessAicVarlen(uint32_t prefixTasks)
    {
        if (!hasWork_) {
            return 0U;
        }
        uint32_t posted = 0U;
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::FIX_M>(1);
        for (auto task = FirstVarlenTask(); task.seq < seqNum_; task = NextVarlenTask(task, prefixTasks)) {
            BindVarlenTask(task);
            if (nChunk_ == 0U) {
                continue;
            }
            for (uint32_t c = 0; c < nChunk_ && c < 2; ++c) {
                Kkt(c, static_cast<uint8_t>(c));
            }
            for (uint32_t c = 0; c < nChunk_ && c < 2; ++c) {
                Qk(c, static_cast<uint8_t>(c));
            }
            const uint32_t firstCredit = FirstCreditChunk(task, prefixTasks);
            for (uint32_t c = 0; c < nChunk_; ++c) {
                if (prefixTasks != 0U && c >= firstCredit && posted < GlobalPairs()) {
                    const uint16_t flag = kPipeAttnFlags[posted & 1U];
                    if (posted >= 2U) {
                        CrossCoreWaitFlag<0x0, PIPE_MTE2>(flag);
                    }
                    CrossCoreSetFlag<0x0, PIPE_MTE2>(flag);
                    ++posted;
                }
                const uint32_t slot = AivOf(c);
                CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagInv + slot * kAiv1));
                MatmulAvAndKbgLoadW(slot);

                WaitHForWH(true);
                MatmulWHCols0To63();

                WaitHForWH(false);
                WaitFlag<HardEvent::M_MTE1>(1);
                MatmulWHCols64To127WriteVnew();

                ReloadHAndQexp(slot);
                SetFlag<HardEvent::MTE1_M>(0);
                if (c >= 1 && c + 1 < nChunk_) {
                    KktQk(c + 1, false);
                }
                CrossCoreWaitFlag<0x4, PIPE_MTE1>(kFlagV);
                CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagV + kAiv1));
                WaitFlag<HardEvent::MTE1_M>(0);
                MatmulQexpHAndD(slot);

                MatmulAttnVnew(slot);
                if (c > 0) {
                    CrossCoreWaitFlag<0x4, PIPE_FIX>(kFlagOd);
                    CrossCoreWaitFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kFlagOd + kAiv1));
                }
                FixpipeScaledO();
            }
            CrossCoreWaitFlag<0x4, PIPE_FIX>(kFlagOd);
            CrossCoreWaitFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kFlagOd + kAiv1));
        }
        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::M_MTE1>(1);
        WaitFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(1);
        return posted;
    }

    __aicore__ inline void ProcessAic()
    {
        if (!hasWork_) {
            return;
        }
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::FIX_M>(1);
        for (uint32_t head = blockIdx_; head < totalHeads_; head += aicNum_) {
            // Chunk 0 uses L0C bank 0 and chunk 1 uses bank 1, so the second
            // MMAD overlaps the first fixpipe. Both K@K still finish before
            // either Q@K, so AIV1's inverse is not waiting out AIV0's Q@K.
            for (uint32_t c = 0; c < nChunk_ && c < 2; ++c) {
                Kkt(c, static_cast<uint8_t>(c));
            }
            for (uint32_t c = 0; c < nChunk_ && c < 2; ++c) {
                Qk(c, static_cast<uint8_t>(c));
            }
            for (uint32_t c = 0; c < nChunk_; ++c) {
                const uint32_t slot = AivOf(c);
                CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagInv + slot * kAiv1));
                MatmulAvAndKbgLoadW(slot);

                WaitHForWH(true);
                MatmulWHCols0To63();

                WaitHForWH(false);
                WaitFlag<HardEvent::M_MTE1>(1);
                MatmulWHCols64To127WriteVnew();

                ReloadHAndQexp(slot);
                SetFlag<HardEvent::MTE1_M>(0);
                if (c >= 1 && c + 1 < nChunk_) {
                    KktQk(c + 1, false);
                }
                CrossCoreWaitFlag<0x4, PIPE_MTE1>(kFlagV);
                CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagV + kAiv1));
                WaitFlag<HardEvent::MTE1_M>(0);
                MatmulQexpHAndD(slot);

                MatmulAttnVnew(slot);
                if (c > 0) {
                    CrossCoreWaitFlag<0x4, PIPE_FIX>(kFlagOd);
                    CrossCoreWaitFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kFlagOd + kAiv1));
                }
                FixpipeScaledO();
            }
            CrossCoreWaitFlag<0x4, PIPE_FIX>(kFlagOd);
            CrossCoreWaitFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kFlagOd + kAiv1));
        }
        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::M_MTE1>(1);
        WaitFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(1);
    }

    __aicore__ inline uint32_t StreamPairs() const
    {
        return (nChunk_ + 1U) >> 1U;
    }

    // [ring slot][local pair]. The ordinary prefix and padding own no records.
    __aicore__ inline int64_t StreamRecordElem(uint32_t chunk, uint32_t tileElems) const
    {
        const uint64_t slot = chunk & (kStreamRingChunks - 1U);
        const uint64_t record = slot * sparseTasks_ + (blockIdx_ >> 1U);
        return static_cast<int64_t>(record * tileElems);
    }

    __aicore__ inline int64_t StreamRingElem(uint32_t i) const
    {
        return StreamRecordElem(i, kStreamNormTiles * kNormRecordElems);
    }

    __aicore__ inline void StreamInputs(uint32_t i, uint32_t rows);
    __aicore__ inline void StreamFeatures(uint32_t i, uint32_t rows);
    __aicore__ inline void StreamSolveChunk(uint32_t i);
    __aicore__ inline void StreamSolve();
    __aicore__ inline void StreamWeights();
    __aicore__ inline void StreamReadPair(uint32_t pair);
    template <uint32_t part>
    __aicore__ inline void StreamVNew32(uint32_t slot, LocalTensor<bfloat16_t> block);
    template <uint32_t part>
    __aicore__ inline void StreamD32();
    template <bool kVFirst, bool kFour = false>
    __aicore__ inline void StreamRecur();
    __aicore__ inline bool StreamFourPanels() const
    {
        // With one active pair or a full H export, keep the coarser handoff.
        return sparseTasks_ > 1U && (kFastInfer || outH_ == 0);
    }
    __aicore__ inline void StreamPrepareValue(uint32_t i, uint32_t rows);
    __aicore__ inline void StreamPublishValue(uint32_t i);
    template <bool kFour, bool kPublish, bool kLoadNext>
    __aicore__ inline void StreamUpdateParts(uint32_t i, uint32_t rows);
    template <bool kPublish, bool kLoadNext = false>
    __aicore__ inline void StreamUpdate(uint32_t i, uint32_t rows, bool four)
    {
        if (four) {
            StreamUpdateParts<true, kPublish, kLoadNext>(i, rows);
        } else {
            StreamUpdateParts<false, kPublish, kLoadNext>(i, rows);
        }
    }
    // Only a per-chunk H export pays for keeping V rows in the recurrence.
    // Without it, transpose at the boundaries and release the first H panel early.
    __aicore__ inline bool StreamVFirst() const
    {
        return !kFastInfer && stateVFirst_ != 0 && outH_ != 0;
    }

    __aicore__ inline void StreamState(bool four);
    __aicore__ inline void InitStreamState();
    __aicore__ inline int64_t StateColumnElem() const
    {
        return (static_cast<int64_t>(stateSlot_) * valueHeadNum_ + headIdx_) * kDim * kDim + sub_ * 64U;
    }

    OnChipBuffer buf;
    GlobalTensor<bfloat16_t> qGm_, kGm_, vGm_, betaGm_, oGm_, stateGm_, initGm_;
    GlobalTensor<bfloat16_t> streamGm_, tGm_, attnGm_;
    GlobalTensor<bfloat16_t> qHatGm_, kHatGm_;
    GlobalTensor<float> qRstdGm_, kRstdGm_, gCumsumGm_, betaEffGm_;
    GlobalTensor<bfloat16_t> aGm_, hGm_;
    uint8_t outL2_ = 0;
    uint8_t outGA_ = 0;
    uint8_t outH_ = 0;
    uint8_t outBeta_ = 0;
    uint8_t betaCopyLive_ = 0;
    uint8_t hatCopyLive_ = 0;
    uint8_t aCopyLive_ = 0;
    uint8_t hTileLive0_ = 0;
    uint8_t stateReadLive_ = 0;

    __aicore__ inline void DrainExport()
    {
        if constexpr (kFastInfer) {
            return;
        }
        if (hatCopyLive_ != 0) {
            WaitFlag<HardEvent::MTE3_MTE2>(5);
            hatCopyLive_ = 0;
        }
        if (aCopyLive_ != 0) {
            WaitFlag<HardEvent::MTE3_V>(2);
            aCopyLive_ = 0;
        }
        if (hTileLive0_ != 0) {
            WaitFlag<HardEvent::MTE3_V>(1);
            hTileLive0_ = 0;
        }
        if (betaCopyLive_ != 0) {
            WaitFlag<HardEvent::MTE3_V>(7);
            betaCopyLive_ = 0;
        }
    }
    GlobalTensor<float> gGm_, stateFGm_, initFGm_;
    GlobalTensor<int64_t> cuGm_;
    LocalTensor<bfloat16_t> ubState_, ubQ_, ubK_, ubV_, ubQnz_, ubKnz_, ubKbg_, ubQexp_, ubVnz_;
    LocalTensor<bfloat16_t> ubBeta_, ubAbf_, ubAttn_, ubU_, ubVn_, ubVg_, ubO_, ubD_;
    LocalTensor<float> ubG_, ubBe_, ubEg_, ubKkt_, ubQk_, ubL_, ubA_, ubEye_, ubScratch_;
    LocalTensor<float> kRstdUb_, qRstdUb_;
    LocalTensor<float> ubG2_, ubEg2_, ubStateF_, ubNdF_, ubDF_;
    LocalTensor<float> ubGateG_[kCInputSlots], ubGateBe_[kCInputSlots], ubGateEg_[kCInputSlots];
    LocalTensor<bfloat16_t> ubGateBeta_[kCInputSlots], ubVHalf_[kCInputSlots];
    LocalTensor<bfloat16_t> ubHnd_;
    LocalTensor<uint32_t> ubSh_;
    LocalTensor<bfloat16_t> l1H_, l1Vn_, l1Vg_;
    LocalTensor<bfloat16_t> l1Q_[2], l1K_[2], l1Vb_[2], l1Kbg_[2], l1Qexp_[2], l1A_[2], l1Attn_[2], l1W_[2];
    LocalTensor<bfloat16_t> l1PipeK_[4], l1PipeQ_[4];
    LocalTensor<bfloat16_t> l0A_[2], l0B_[2];
    LocalTensor<bfloat16_t> l0BHalf_[4];
    LocalTensor<float> l0C0_, l0C1_, l0CD_, l0CQs_;
    LocalTensor<bfloat16_t> pUbQe_[2];
    LocalTensor<bfloat16_t> streamKb_[2];
    LocalTensor<bfloat16_t> pUbK_[2], pUbQ_[2], pUbKHat_[2], pUbQHat_[2];
    LocalTensor<bfloat16_t> pUbABf_[2], pUbAPrime_[2];
    LocalTensor<float> pUbL_[2], pUbX_[2];
    LocalTensor<float> pUbG_[2], pUbEg_[2], pUbBe_[2], pUbRstd_[2];
    LocalTensor<bfloat16_t> pUbRawBeta_[2];
    LocalTensor<bfloat16_t> l1HPipe_[2];

    bool egUseDiff_ = false;
    uint32_t sub_ = 0;
    uint32_t aicNum_ = 1;
    uint32_t blockIdx_ = 0;
    uint32_t batchSize_ = 0;
    uint32_t valueHeadNum_ = 0;
    uint32_t keyHeadNum_ = 0;
    uint32_t group_ = 1;
    uint32_t seqLen_ = 0;
    uint32_t nChunk_ = 0;
    uint32_t tailRows_ = 0;
    uint32_t totalHeads_ = 0;
    uint32_t batchIdx_ = 0;
    uint32_t headIdx_ = 0;
    int64_t qTokenBase_ = 0;
    int64_t vTokenBase_ = 0;
    int64_t qHeadBase_ = 0;
    int64_t vHeadBase_ = 0;
    uint32_t seqNum_ = 0;
    uint32_t stateSlot_ = 0;
    uint32_t hChunkBase_ = 0;
    uint32_t hFlushChunk_ = 0;
    uint32_t hasInitial_ = 0;
    uint32_t initialFp32_ = 0;
    uint32_t finalFp32_ = 0;
    uint32_t stateVFirst_ = 0;
    uint32_t allowNegEigval_ = 0;
    uint32_t nzArmed_ = 0;
    uint32_t sparseTasks_ = 0;
    uint32_t maxChunks_ = 0;
    bool isProducer_ = false;
    LocalTensor<float> ubOfp32_;
    float scale_ = 1.f;
    bool hasWork_ = false;
};

// Extra blocks own no records. Mirror the consumer's mode-0 credits and
// use the maximum sequence length even when the last real sequence is short.
__aicore__ inline void JoinPairBarriers(uint32_t pairs, const uint16_t *flags, uint32_t posted)
{
    for (uint32_t p = posted; p < 2U && p < pairs; ++p) {
        CrossCoreSetFlag<0x0, PIPE_MTE2>(flags[p]);
    }
    // Each early set beyond the initial two already consumed one generation.
    for (uint32_t p = posted > 2U ? posted - 2U : 0U; p < pairs; ++p) {
        const uint16_t flag = flags[p & 1U];
        CrossCoreWaitFlag<0x0, PIPE_MTE2>(flag);
        if (p + 2U < pairs) {
            CrossCoreSetFlag<0x0, PIPE_MTE2>(flag);
        }
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::StreamInputs(uint32_t i, uint32_t rows)
{
    const uint32_t s = (i / 2) & 1U;
    const int64_t q = (qTokenBase_ + i * kBt) * kDim;
    const int64_t v = vTokenBase_ + i * kBt;
    if (rows < kBt) {
        if constexpr (!kFastInfer) {
            // Forward the input slot release to V before zeroing the tail.
            SetFlag<HardEvent::MTE2_V>(5);
            WaitFlag<HardEvent::MTE2_V>(5);
        }
        Duplicate(pUbK_[s], static_cast<bfloat16_t>(0), kBt * kDim);
        Duplicate(pUbQ_[s], static_cast<bfloat16_t>(0), kBt * kDim);
        Duplicate(pUbG_[s], 0.f, kBt);
        Duplicate(pUbRawBeta_[s], static_cast<bfloat16_t>(0), kBt);
        SetFlag<HardEvent::V_MTE2>(5);
        WaitFlag<HardEvent::V_MTE2>(5);
    }
    DataCopy(pUbK_[s], kGm_[q], rows * kDim);
    StreamLoadGate(pUbG_[s], gGm_, v, rows);
    StreamLoadGate(pUbRawBeta_[s], betaGm_, v, rows);
    DataCopy(pUbQ_[s], qGm_[q], rows * kDim);
    SetFlag<HardEvent::MTE2_V>(s);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::StreamFeatures(uint32_t i, uint32_t rows)
{
    const uint32_t s = (i / 2) & 1U;
    // Each rstd occupies 32 FP32 elements. K can drain while Q is normalized.
    auto qRstd = pUbRstd_[s][kBt];
    const bool exportL2 = !kFastInfer && outL2_ != 0 && KeyOwner();
    const auto tight = DataCopyParams(kDim / 16, kBt, 1, 0);
    // Two pair credits plus producer lookahead fit in the 16-chunk ring.
    const int64_t base = StreamRingElem(i);
    WaitFlag<HardEvent::MTE2_V>(s);
    if (exportL2) {
        L2NormNzExportVFSparse(pUbK_[s], pUbKHat_[s], pUbRstd_[s]);
    } else {
        L2NormNzVFSparse(pUbK_[s], pUbKHat_[s]);
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    CopyPaddedNz32ToL1(l1PipeK_[i & 3U], pUbKHat_[s]);
    DataCopy(streamGm_[base], pUbKHat_[s], tight);
    if (exportL2) {
        StoreHatSparse(kHatGm_, kRstdGm_, pUbK_[s], pUbRstd_[s], qTokenBase_ + i * kBt, rows);
    }
    if (!kFastInfer && allowNegEigval_ != 0) {
        ProducerGateVF<true, true>(pUbG_[s], pUbEg_[s], pUbRawBeta_[s], pUbBe_[s], ubSh_);
    } else {
        ProducerGateVF<false, !kFastInfer>(pUbG_[s], pUbEg_[s], pUbRawBeta_[s], pUbBe_[s], ubSh_);
    }
    SetFlag<HardEvent::V_S>(0);
    if (exportL2) {
        L2NormNzExportVFSparse(pUbQ_[s], pUbQHat_[s], qRstd);
    } else {
        L2NormNzVFSparse(pUbQ_[s], pUbQHat_[s]);
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    CopyPaddedNz32ToL1(l1PipeQ_[i & 3U], pUbQHat_[s]);
    CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagQ);
    if constexpr (!kFastInfer) {
        if (exportL2) {
            StoreHatSparse(qHatGm_, qRstdGm_, pUbQ_[s], qRstd, qTokenBase_ + i * kBt, rows);
        }
        if (outGA_ != 0) {
            CopyUbToGmCountSparse(gCumsumGm_, pUbG_[s], vTokenBase_ + i * kBt, rows);
        }
        // Retire all reads of raw K/Q and g on the input pipe. Scaling only
        // reads normalized tiles, so it need not wait on the GM exports.
        SetFlag<HardEvent::MTE3_MTE2>(s);
    } else {
        SetFlag<HardEvent::V_MTE2>(s);
    }
    ScaleAllNz32VF(pUbQHat_[s], pUbQe_[s], pUbEg_[s], 0);
    ScaleAllNz32VF(pUbKHat_[s], streamKb_[s], pUbEg_[s], 128);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    if (i >= 4U) {
        CrossCoreWaitFlag<0x2, PIPE_MTE3>(kPipeKbgPairDone);
    }
    CopyPaddedNz32ToL1(l1HPipe_[s][sub_ * kNormRecordElems], streamKb_[s]);
    DataCopy(streamGm_[base + kNormRecordElems], pUbQe_[s], tight);
    if (outBeta_ != 0) {
        DataCopyExtParams cp{};
        cp.blockCount = 1;
        cp.blockLen = rows * sizeof(float);
        DataCopyPad(betaEffGm_[vTokenBase_ + i * kBt], pUbBe_[s], cp);
    }
    SetFlag<HardEvent::MTE3_V>(s);
    WaitFlag<HardEvent::V_S>(0);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::StreamSolveChunk(uint32_t i)
{
    const uint32_t s = (i / 2U) & 1U;
    CrossCoreWaitFlag<0x4, PIPE_V>(kFlagKkt);
    WaitFlag<HardEvent::MTE3_V>(s);
    // Retire the previous A' store before overwriting its slot.
    if (i >= 4U) {
        WaitFlag<HardEvent::MTE3_V>(2U + s);
    }
    if (pUbEg_[s].GetValue(kEgUnsafe) != 0.f) {
        StreamMatricesVF<true>(ubKkt_, pUbBe_[s], ubQk_, pUbEg_[s], pUbL_[s], pUbAPrime_[s]);
    } else {
        StreamMatricesVF<false>(ubKkt_, pUbBe_[s], ubQk_, pUbEg_[s], pUbL_[s], pUbAPrime_[s]);
    }
    Solve32VF((__ubuf__ float *)pUbL_[s].GetPhyAddr(), (__ubuf__ float *)pUbX_[s].GetPhyAddr(),
              (__ubuf__ float *)ubEye_.GetPhyAddr());
    Cast(pUbABf_[s], pUbX_[s], RoundMode::CAST_RINT, kBt * kBt);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    CopyNdToL1(l1HPipe_[s][8192 + sub_ * 1024], pUbABf_[s], kBt, kBt);
    DataCopy(tGm_[StreamRecordElem(i, 1024)], pUbABf_[s], 1024);
    DataCopy(attnGm_[StreamRecordElem(i, 1024)], pUbAPrime_[s], 1024);
    if (!kFastInfer && outGA_ != 0) {
        CopyUbToGmCountSparse(aGm_, pUbABf_[s], (vTokenBase_ + i * kBt) * kBt, ChunkRows(i) * kBt);
    }
    SetFlag<HardEvent::MTE3_V>(2U + s);
    CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeAttnPairDone);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::StreamSolve()
{
    GenAuxMatrixVFSparse(ubSh_, ubEye_);
    // Prologue: each AIV owns every other chunk and primes up to two slots.
    uint32_t i = sub_;
    if (i < nChunk_) {
        StreamInputs(i, ChunkRows(i));
        if (i + 2U < nChunk_) {
            StreamInputs(i + 2U, ChunkRows(i + 2U));
        }
        StreamFeatures(i, ChunkRows(i));
    }

    // Steady: both lookaheads are full. No row-count or tail checks here.
    const uint32_t full = nChunk_ - (tailRows_ != 0U);
    for (; i + 4U < full; i += 2U) {
        StreamFeatures(i + 2U, kBt);
        if constexpr (kFastInfer) {
            WaitFlag<HardEvent::V_MTE2>((i / 2U) & 1U);
        } else {
            WaitFlag<HardEvent::MTE3_MTE2>((i / 2U) & 1U);
        }
        StreamInputs(i + 4U, kBt);
        StreamSolveChunk(i);
    }

    // Epilogue: finish the prefetched slots and issue the last partial load once.
    for (; i < nChunk_; i += 2U) {
        if (i + 2U < nChunk_) {
            StreamFeatures(i + 2U, ChunkRows(i + 2U));
        }
        if constexpr (kFastInfer) {
            WaitFlag<HardEvent::V_MTE2>((i / 2U) & 1U);
        } else {
            WaitFlag<HardEvent::MTE3_MTE2>((i / 2U) & 1U);
        }
        if (i + 4U < nChunk_) {
            StreamInputs(i + 4U, tailRows_);
        }
        StreamSolveChunk(i);
    }
    if (sub_ < nChunk_) {
        WaitFlag<HardEvent::MTE3_V>(2);
    }
    if (sub_ + 2U < nChunk_) {
        WaitFlag<HardEvent::MTE3_V>(3);
    }
    // Mode 2 includes both AIVs, even when only AIV0 owns the last chunk.
    if (sub_ == 1U && (nChunk_ & 1U) != 0U) {
        if (StreamPairs() > 2U) {
            CrossCoreWaitFlag<0x2, PIPE_MTE3>(kPipeKbgPairDone);
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeAttnPairDone);
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::StreamWeights()
{
    const uint32_t pairs = StreamPairs();
    // Two L0 banks. Gram matrices and W use separate input and result storage.
    for (int b = 0; b < 2; ++b) {
        SetFlag<HardEvent::M_MTE1>(b);
        SetFlag<HardEvent::FIX_M>(b);
    }
    for (uint32_t pair = 0; pair < pairs; ++pair) {
        const uint32_t s = pair & 1U;
        const uint32_t lanes = 2U * pair + 1U < nChunk_ ? 2U : 1U;
        if (pair >= 2U) {
            CrossCoreWaitFlag<0x0, PIPE_FIX>(kPipeAttnFlags[s]);
        }
        for (uint32_t lane = 0; lane < lanes; ++lane) {
            const uint32_t t = 2U * s + lane;
            CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagQ + lane * kAiv1));
            WaitFlag<HardEvent::M_MTE1>(0);
            LoadStreamGram(l0A_[0], l0B_[0], l1PipeK_[t], l1PipeQ_[t]);
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::FIX_M>(0);
            MmadL0ToL0C(l0A_[0], l0B_[0], l0C0_, 64, 32, 128, true);
            SetFlag<HardEvent::M_MTE1>(0);
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            FixpipeFp32UbSparse(ubKkt_, l0C0_, 64, 32, lane);
            SetFlag<HardEvent::FIX_M>(0);
            CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kFlagKkt + lane * kAiv1));
        }
        CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeAttnPairDone);
        for (uint32_t lane = 0; lane < lanes; ++lane) {
            const int64_t base = StreamRingElem(pair * 2U + lane);
            WaitFlag<HardEvent::M_MTE1>(1);
            LoadL1ToL0ASparse(l1HPipe_[s][8192 + lane * 1024], l0A_[1], 32, 32, false);
            LoadL1ToL0B(l1HPipe_[s][lane * 4096], l0B_[1], 128, 32, true);
            SetFlag<HardEvent::MTE1_M>(1);
            WaitFlag<HardEvent::MTE1_M>(1);
            WaitFlag<HardEvent::FIX_M>(1);
            MmadL0ToL0C(l0A_[1], l0B_[1], l0C1_, 32, 128, 32, true);
            SetFlag<HardEvent::M_MTE1>(1);
            SetFlag<HardEvent::M_FIX>(1);
            WaitFlag<HardEvent::M_FIX>(1);
            StoreStreamW(streamGm_[base + 8192], l0C1_);
            SetFlag<HardEvent::FIX_M>(1);
        }
        if (pair + 2U < pairs) {
            CrossCoreSetFlag<0x2, PIPE_MTE1>(kPipeKbgPairDone);
        }
        CrossCoreSetFlag<0x0, PIPE_FIX>(kPipeAttnFlags[s]);
    }
    // Other chains can be longer. Match their remaining AIC rounds without touching GM.
    for (uint32_t pair = pairs; pair < GlobalPairs(); ++pair) {
        if (pair >= 2U) {
            CrossCoreWaitFlag<0x0, PIPE_FIX>(kPipeAttnFlags[pair & 1U]);
        }
        CrossCoreSetFlag<0x0, PIPE_FIX>(kPipeAttnFlags[pair & 1U]);
    }
    for (uint32_t b = 0; b < 2U; ++b) {
        if (b < GlobalPairs()) {
            CrossCoreWaitFlag<0x0, PIPE_FIX>(kPipeAttnFlags[b]);
        }
        WaitFlag<HardEvent::M_MTE1>(b);
        WaitFlag<HardEvent::FIX_M>(b);
    }
}

// Consumer L1 [256, 480) KiB follows the two H slots. Each NZ record holds
// K, Qexp, W, T and A'. Per-slot MTE1/MTE2 events protect local reuse.
// The two cross-core credits still cover only the GM transfers.
constexpr uint32_t kStreamSlots = 8U;
constexpr uint32_t kStreamFifoBase = (kCL1PipeH + 2U * kCL1PipeHSlotBytes - kL1H) / sizeof(bfloat16_t);
constexpr uint32_t kStreamSlotElems = 3U * kNormRecordElems + 2U * kBt * kBt;
static_assert(kL1H + (kStreamFifoBase + kStreamSlots * kStreamSlotElems) * sizeof(bfloat16_t) <= 512U * 1024U);

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::StreamReadPair(uint32_t pair)
{
    const uint32_t s = pair & 1U;
    CrossCoreWaitFlag<0x0, PIPE_MTE2>(kPipeAttnFlags[s]);
    const uint32_t lanes = 2U * pair + 1U < nChunk_ ? 2U : 1U;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        const uint32_t i = 2 * pair + lane;
        const uint32_t t = i & (kStreamSlots - 1U);
        auto block = l1H_[kStreamFifoBase + t * kStreamSlotElems];
        WaitFlag<HardEvent::MTE1_MTE2>(t);
        DataCopy(block, streamGm_[StreamRingElem(i)], 12288);
        CopyGmNdToL1(block[12288], tGm_, StreamRecordElem(i, 1024), 32, 32);
        DataCopy(block[13312], attnGm_[StreamRecordElem(i, 1024)], 1024);
        SetFlag<HardEvent::MTE2_MTE1>(t);
    }
    if (pair + 2U < GlobalPairs()) {
        CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeAttnFlags[s]);
    }
}

// Four [Vb^T | H^T] operands occupy the first 40 KiB of L0A, ending
// exactly at Q. Vg and VNew retain separate scaled and unscaled images.
template <bool kFastInfer>
template <uint32_t part>
__aicore__ inline void Kernel<kFastInfer>::StreamVNew32(uint32_t slot, LocalTensor<bfloat16_t> block)
{
    constexpr uint32_t tile = 32 * kBt;
    constexpr uint32_t a = part * 32 * (kBt + kDim);
    LoadL1ToL0ASparse(l1H_[slot * 4096 + part * tile], l0A_[0][a], 32, kBt, true);
    if constexpr (part == 0) {
        LoadL1ToL0ASparse(block, l0A_[1][8192], kDim, kBt, true);
    }
    CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeHPairDone + part / 2);
    LoadL1ToL0ASparse(l1HPipe_[slot][part * 32 * kDim], l0A_[0][a + tile], 32, kDim, true);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    if constexpr (part == 0) {
        WaitFlag<HardEvent::FIX_M>(0);
    }
    MmadL0ToL0C(l0A_[0][a], l0B_[0], l0C0_[part * tile], 32, kBt, kBt + kDim, true);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    StoreStreamPanel<true, false, 32>(l1Vg_[part * tile], l0C0_[part * tile]);
    SetFlag<HardEvent::FIX_MTE1>(2 + part % 2);
}

template <bool kFastInfer>
template <uint32_t part>
__aicore__ inline void Kernel<kFastInfer>::StreamD32()
{
    constexpr uint32_t v = part * 32 * kBt;
    constexpr uint32_t d = part * 32 * kDim;
    WaitFlag<HardEvent::FIX_MTE1>(2 + part % 2);
    LoadL1ToL0B(l1Vg_[v], l0BHalf_[3][v], 32, kBt, false);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    // Disjoint L0C ranges let one credit protect all four D panels.
    if constexpr (part == 0) {
        WaitFlag<HardEvent::FIX_M>(2);
    }
    MmadL0ToL0C(l0A_[1][8192], l0BHalf_[3][v], l0CD_[d], kDim, 32, kBt, true);
    if constexpr (part == 3) {
        SetFlag<HardEvent::M_MTE1>(0);
    }
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    StoreStreamD<32>(ubDF_[d / 2], l0CD_[d]);
    if constexpr (part == 3) {
        SetFlag<HardEvent::FIX_M>(2);
    }
    CrossCoreSetFlag<0x2, PIPE_FIX>(kPipeDPairDone + part / 2);
}

template <bool kFastInfer>
template <bool kVFirst, bool kFour>
__aicore__ inline void Kernel<kFastInfer>::StreamRecur()
{
    for (uint32_t t = 0; t < kStreamSlots; ++t) {
        SetFlag<HardEvent::MTE1_MTE2>(t);
    }
    CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeAttnFlags[0]);
    if (GlobalPairs() > 1U) {
        CrossCoreSetFlag<0x0, PIPE_MTE2>(kPipeAttnFlags[1]);
    }
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::FIX_M>(0);
    SetFlag<HardEvent::FIX_M>(1);
    SetFlag<HardEvent::FIX_M>(2);
    if constexpr (!kFour) {
        SetFlag<HardEvent::FIX_M>(3);
    }
    // Prime only the generations that will be consumed.
    StreamReadPair(0U);
    if (StreamPairs() > 1U) {
        StreamReadPair(1U);
    }
    for (uint32_t i = 0; i < nChunk_; ++i) {
        const uint32_t t = i & (kStreamSlots - 1U);
        const uint32_t s = i & 1U;
        auto block = l1H_[kStreamFifoBase + t * kStreamSlotElems];
        auto qs = l0CQs_;
        WaitFlag<HardEvent::MTE2_MTE1>(t);
        WaitFlag<HardEvent::M_MTE1>(0);
        // Compute VNew^T = [Vb^T, H^T] [T^T; W^T] with tokens on N.
        // For D = K^T @ Vg use K on A and Vg on B. V-first swaps the
        // operands to produce D^T directly, preserving the public state layout.
        LoadL1ToL0B(block[12288], l0B_[0], 32, 32, false);
        LoadL1ToL0B(block[8192], l0B_[0][1024], 32, 128, false);
        LoadL1ToL0ASparse(block[4096], l0A_[1][4096], 32, 128, false);
        CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeVbPairDone);
        // Vb ready covers the scale copy too. Let FIX fill FB while MTE1
        // loads inputs and waits for H. M_FIX still protects L0C.
        SetFlag<HardEvent::MTE1_FIX>(0);
        auto factors = l1H_[8192 + s * 128].template ReinterpretCast<uint64_t>();
        WaitFlag<HardEvent::MTE1_FIX>(0);
        LoadStreamDecay(factors);
        if constexpr (kFour) {
            // Stay one scaled panel ahead of D. QH uses each pair only after
            // both VNew loads have waited for their respective H panels.
            StreamVNew32<0>(s, block);
            StreamVNew32<1>(s, block);
            StreamD32<0>();
            LoadL1NzHCols(l1HPipe_[s], l0BHalf_[1], 0);
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::FIX_M>(1);
            MmadL0ToL0C(l0A_[1][4096], l0BHalf_[1], qs, 32, 64, 128, true);
            StreamVNew32<2>(s, block);
            StreamD32<1>();
            WaitFlag<HardEvent::M_MTE1>(1);
            LoadL1ToL0ASparse(block[13312], l0A_[1][12288], 32, 32, false);
            SetFlag<HardEvent::MTE1_MTE2>(t);
            if (s != 0U && i + 3U < nChunk_) {
                StreamReadPair(i / 2U + 2U);
            }
            StreamVNew32<3>(s, block);
            StreamD32<2>();
            LoadL1NzHCols(l1HPipe_[s], l0BHalf_[2], 4);
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            MmadL0ToL0C(l0A_[1][4096], l0BHalf_[2], qs[2048], 32, 64, 128, true);
            // Make O's reload eligible before the last D store finishes.
            StoreStreamVn(l1Vn_, l0C0_);
            SetFlag<HardEvent::FIX_MTE1>(1);
            SetFlag<HardEvent::FIX_M>(0);
            StreamD32<3>();
        } else {
            LoadL1ToL0ASparse(l1H_[s * 4096 + 0], l0A_[0][0], 64, 32, true);
            // The Vb notification covers both halves. Prior D1 releases K via M_MTE1(0).
            LoadL1ToL0ASparse(l1H_[s * 4096 + 2048], l0A_[0][10240], 64, 32, true);
            if constexpr (kVFirst) {
                LoadL1ToL0B(block, l0BHalf_[3], 64, 32, true);
                LoadL1ToL0B(block[2048], l0BHalf_[3][2048], 64, 32, true);
            } else {
                LoadL1ToL0ASparse(block, l0A_[1][8192], 128, 32, true);
            }
            CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeHPairDone);
            if constexpr (kVFirst) {
                // Each V row spans both K panels. Both must be ready before VNew0.
                CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeHPairDone);
                LoadL1NzHRows(l1HPipe_[s], l0A_[0][2048], 0);
            } else {
                LoadL1ToL0ASparse(l1HPipe_[s], l0A_[0][2048], 64, 128, true);
            }
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::FIX_M>(0);
            MmadL0ToL0C(l0A_[0][0], l0B_[0], l0C0_[0], 64, 32, 160, true);
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            StoreStreamPanel<true, kVFirst>(l1Vg_[0], l0C0_[0]);
            if constexpr (!kVFirst) {
                SetFlag<HardEvent::FIX_MTE1>(2);
            }
            // Interleave the unscaled panel with QH0. Only the scaled stores read FB.
            StoreStreamPanel<false>(l1Vn_, l0C0_);
            if constexpr (kVFirst) {
                LoadL1NzHRows(l1HPipe_[s], l0BHalf_[1], 0);
            } else {
                LoadL1NzHCols(l1HPipe_[s], l0BHalf_[1], 0);
            }
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::FIX_M>(1);
            MmadL0ToL0C(l0A_[1][4096], l0BHalf_[1], qs[0], 32, 64, 128, true);
            if constexpr (kVFirst) {
                LoadL1NzHRows(l1HPipe_[s], l0A_[0][12288], 4);
            } else {
                CrossCoreWaitFlag<0x2, PIPE_MTE1>(kPipeHPairDone);
                LoadL1ToL0ASparse(l1HPipe_[s][8192], l0A_[0][12288], 64, 128, true);
            }
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            MmadL0ToL0C(l0A_[0][10240], l0B_[0], l0C0_[2048], 64, 32, 160, true);
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            StoreStreamPanel<true, kVFirst>(l1Vg_[kVFirst ? 1024 : 2048], l0C0_[2048]);
            SetFlag<HardEvent::FIX_MTE1>(3);
            if constexpr (kVFirst) {
                LoadL1NzHRows(l1HPipe_[s], l0BHalf_[2], 4);
            } else {
                LoadL1NzHCols(l1HPipe_[s], l0BHalf_[2], 4);
            }
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            MmadL0ToL0C(l0A_[1][4096], l0BHalf_[2], qs[2048], 32, 64, 128, true);
            StoreStreamPanel<false>(l1Vn_[1024], l0C0_[2048]);
            SetFlag<HardEvent::FIX_MTE1>(1);
            SetFlag<HardEvent::FIX_M>(0);
            WaitFlag<HardEvent::M_MTE1>(1);
            LoadL1ToL0ASparse(block[13312], l0A_[1][12288], 32, 32, false);
            SetFlag<HardEvent::MTE1_MTE2>(t);
            if constexpr (kVFirst) {
                // Both Vg halves share FIX. Its second release covers the full tile.
                WaitFlag<HardEvent::FIX_MTE1>(3);
                LoadL1ToL0ASparse(l1Vg_, l0A_[1][8192], 128, 32, false);
            } else {
                WaitFlag<HardEvent::FIX_MTE1>(2);
                LoadL1ToL0B(l1Vg_[0], l0BHalf_[3][0], 64, 32, false);
            }
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::FIX_M>(2);
            MmadL0ToL0C(l0A_[1][8192], l0BHalf_[3][0], l0CD_[0], 128, 64, 32, true);
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            StoreStreamD(ubDF_[0], l0CD_[0]);
            SetFlag<HardEvent::FIX_M>(2);
            CrossCoreSetFlag<0x2, PIPE_FIX>(kPipeDPairDone);
            if (s != 0U && i + 3U < nChunk_) {
                StreamReadPair(i / 2U + 2U);
            }
            if constexpr (!kVFirst) {
                WaitFlag<HardEvent::FIX_MTE1>(3);
                LoadL1ToL0B(l1Vg_[2048], l0BHalf_[3][2048], 64, 32, false);
            }
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::FIX_M>(3);
            MmadL0ToL0C(l0A_[1][8192], l0BHalf_[3][2048], l0CD_[8192], 128, 64, 32, true);
            SetFlag<HardEvent::M_MTE1>(0);
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            StoreStreamD(ubDF_[4096], l0CD_[8192]);
            SetFlag<HardEvent::FIX_M>(3);
            CrossCoreSetFlag<0x2, PIPE_FIX>(kPipeDPairDone);
        }
        WaitFlag<HardEvent::FIX_MTE1>(1);
        if constexpr (kFour) {
            LoadStreamVn(l1Vn_, l0BHalf_[3][4096]);
        } else {
            LoadL1ToL0B(l1Vn_, l0BHalf_[3][4096], 128, 32, false);
        }
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        MmadL0ToL0C(l0A_[1][12288], l0BHalf_[3][4096], qs, 32, 128, 32, false);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        const int64_t row = batchIdx_ * static_cast<int64_t>(seqLen_) + vTokenBase_ - vHeadBase_ + i * kBt;
        const int64_t pos = (row * valueHeadNum_ + headIdx_) * kDim;
        StoreStreamO(oGm_[pos], qs, ChunkRows(i), valueHeadNum_, scale_);
        SetFlag<HardEvent::FIX_M>(1);
    }
    for (uint32_t pair = StreamPairs(); pair < GlobalPairs(); ++pair) {
        const uint16_t flag = kPipeAttnFlags[pair & 1U];
        CrossCoreWaitFlag<0x0, PIPE_MTE2>(flag);
        if (pair + 2U < GlobalPairs()) {
            CrossCoreSetFlag<0x0, PIPE_MTE2>(flag);
        }
    }
    for (uint32_t t = 0; t < kStreamSlots; ++t) {
        WaitFlag<HardEvent::MTE1_MTE2>(t);
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::FIX_M>(1);
    WaitFlag<HardEvent::FIX_M>(2);
    if constexpr (!kFour) {
        WaitFlag<HardEvent::FIX_M>(3);
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::StreamPrepareValue(uint32_t i, uint32_t rows)
{
    const uint32_t s = i % kCInputSlots;
    const uint32_t slot = i & 1U;
    const uint32_t row = sub_ * 16U;
    const int64_t token = vTokenBase_ + i * kBt;
    WaitFlag<HardEvent::V_MTE2>(0);
    if (rows < kBt) {
        Duplicate(ubGateG_[s], 0.f, kBt);
        Duplicate(ubGateBeta_[s], static_cast<bfloat16_t>(0), kBt);
        Duplicate(ubVHalf_[s], static_cast<bfloat16_t>(0), 16U * kDim);
        SetFlag<HardEvent::V_MTE2>(5);
        WaitFlag<HardEvent::V_MTE2>(5);
    }
    StreamLoadGate(ubGateG_[s], gGm_, token, rows);
    StreamLoadGate(ubGateBeta_[s], betaGm_, token, rows);
    SetFlag<HardEvent::MTE2_V>(0);
    if (rows == kBt) {
        DataCopy(ubVHalf_[s], vGm_[(token + row) * kDim], 16 * kDim);
    } else if (rows > row) {
        const uint32_t valid = rows - row < 16U ? rows - row : 16U;
        DataCopy(ubVHalf_[s], vGm_[(token + row) * kDim], valid * kDim);
    }
    SetFlag<HardEvent::MTE2_V>(1);
    WaitFlag<HardEvent::MTE2_V>(0);
    if (!kFastInfer && allowNegEigval_ != 0) {
        ConsumerGateVF<true>(ubGateG_[s], ubGateEg_[s], ubGateBeta_[s], ubGateBe_[s], ubSh_, rows);
    } else {
        ConsumerGateVF<false>(ubGateG_[s], ubGateEg_[s], ubGateBeta_[s], ubGateBe_[s], ubSh_, rows);
    }
    WaitFlag<HardEvent::MTE2_V>(1);
    // Events 0/2 protect the two NZ panels. Event 1 belongs to H export.
    WaitFlag<HardEvent::MTE3_V>(slot * 2U);
    auto vb = ubVnz_[slot * (kNz16Pitch / sizeof(bfloat16_t))];
    ScaleRowsVFSparse(ubVHalf_[s], ubGateBe_[s], (__ubuf__ bfloat16_t *)vb.GetPhyAddr(), row, 16,
                      kHalfNzBlkStride);
    SetFlag<HardEvent::V_MTE3>(0);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::StreamPublishValue(uint32_t i)
{
    const uint32_t slot = i & 1U;
    WaitFlag<HardEvent::V_MTE3>(0);
    CopyHalfNz(l1H_[slot * 4096], ubVnz_[slot * (kNz16Pitch / sizeof(bfloat16_t))], sub_ * 16U);
    if (sub_ == 0U) {
        auto factors = l1H_[8192 + slot * 128].template ReinterpretCast<float>();
        DataCopy(factors, ubGateEg_[i % kCInputSlots][128], 64);
    }
    SetFlag<HardEvent::MTE3_V>(slot * 2U);
    CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeVbPairDone);
}

template <bool kFastInfer>
template <bool kFour, bool kPublish, bool kLoadNext>
__aicore__ inline void Kernel<kFastInfer>::StreamUpdateParts(uint32_t i, uint32_t rows)
{
    const uint32_t s = i & 1U;
    if constexpr (!kFastInfer) {
        // H is the incoming state. Pack it before D overwrites the first panel.
        StoreH(i);
        FlushH();
    }
    auto decay = ubGateEg_[i % kCInputSlots][rows - 1U];
    // Two ordered handoffs per flag. Four panels use H flags 1/2 and D flags 6/7.
    constexpr uint32_t parts = kFour ? 4 : 2;
    constexpr uint16_t groups = 16 / parts;
    constexpr uint32_t panels = 8 / parts;
#pragma unroll
    for (uint32_t part = 0; part < parts; ++part) {
        CrossCoreWaitFlag<0x2, PIPE_V>(kPipeDPairDone + part / 2);
        SaxpyStateVFSparse<groups>(ubStateF_, ubState_, ubDF_, decay, part * groups);
        if constexpr (kLoadNext) {
            if (part == 0) {
                SetFlag<HardEvent::V_MTE2>(0);
            }
        }
        if constexpr (kPublish) {
            SetFlag<HardEvent::V_MTE3>(1);
            WaitFlag<HardEvent::V_MTE3>(1);
            CopyStatePanelsToSparse(l1HPipe_[1U - s], ubState_, sub_, part * panels, panels);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeHPairDone + part / 2);
        }
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::InitStreamState()
{
    if (hasInitial_ == 0 || stateVFirst_ == 0 || StreamVFirst()) {
        InitStateSeq();
        return;
    }
    if (initialFp32_ != 0) {
        LoadStateColumns(ubNdF_, initFGm_, StateColumnElem());
        StateVFirstPanels<true>(ubNdF_, ubStateF_);
        Cast(ubState_, ubStateF_, RoundMode::CAST_RINT, 64U * kDim);
    } else {
        LoadStateColumns(ubD_, initGm_, StateColumnElem());
        StateVFirstPanels<true>(ubD_, ubState_);
        Cast(ubStateF_, ubState_, RoundMode::CAST_NONE, 64U * kDim);
    }
    SetFlag<HardEvent::V_MTE3>(1);
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::StreamState(bool four)
{
    GenAuxMatrixVFSparse<false>(ubSh_, ubEye_);
    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(2);
    if constexpr (kFastInfer) {
        // The all-zero FP32 image is also a valid BF16 H. Upload it while
        // MTE2 reads the first input. D0 cannot arrive until H has been read.
        Duplicate(ubStateF_, 0.f, 8192);
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        auto zeroH = ubStateF_.template ReinterpretCast<bfloat16_t>();
        CopyStatePanelsToSparse(l1HPipe_[0], zeroH, sub_, 0, 8);
    }
    StreamPrepareValue(0U, ChunkRows(0U));
    StreamPublishValue(0U);
    SetFlag<HardEvent::V_MTE2>(0);
    if constexpr (!kFastInfer) {
        InitStreamState();
        WaitFlag<HardEvent::V_MTE3>(1);
        CopyStatePanelsToSparse(l1HPipe_[0], ubState_, sub_, 0, 8);
    }
    CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeHPairDone);
    CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeHPairDone);
    if (four) {
        CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeHPairDone + 1);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeHPairDone + 1);
    }

    if (nChunk_ > 1U) {
        StreamPrepareValue(1U, ChunkRows(1U));
        StreamPublishValue(1U);
        SetFlag<HardEvent::V_MTE2>(0);
    }

    // Gate/ScaleV run before the D0 wait. Publish only after the H stores,
    // whose D waits guarantee the AIC has finished reading the old L1 slot.
    uint32_t i = 0;
    const uint32_t full = nChunk_ - (tailRows_ != 0U);
    for (; i + 2U < full; ++i) {
        StreamPrepareValue(i + 2U, kBt);
        StreamUpdate<true, true>(i, kBt, four);
        StreamPublishValue(i + 2U);
    }
    if (i + 2U < nChunk_) {
        StreamPrepareValue(i + 2U, tailRows_);
        StreamUpdate<true, true>(i, kBt, four);
        StreamPublishValue(i + 2U);
        ++i;
    }
    // Drain the last two updates without issuing a speculative load.
    if (i + 1U < nChunk_) {
        StreamUpdate<true>(i, kBt, four);
        ++i;
    }
    StreamUpdate<false>(i, ChunkRows(i), four);
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(2);
    WaitFlag<HardEvent::V_MTE2>(0);
    if constexpr (!kFastInfer) {
        if (hTileLive0_ != 0) {
            WaitFlag<HardEvent::MTE3_V>(1);
        }
        if (stateVFirst_ != 0 && !StreamVFirst()) {
            if (finalFp32_ != 0) {
                StateVFirstPanels<false>(ubNdF_, ubStateF_);
            } else {
                StateVFirstPanels<false>(ubD_, ubState_);
            }
            SetFlag<HardEvent::V_MTE3>(1);
            WaitFlag<HardEvent::V_MTE3>(1);
            if (finalFp32_ != 0) {
                StoreStateColumns(stateFGm_, ubNdF_, StateColumnElem());
            } else {
                StoreStateColumns(stateGm_, ubD_, StateColumnElem());
            }
            return;
        }
    }
    if (finalFp32_ != 0) {
        PanelsFp32ToNd(ubNdF_, ubStateF_);
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        DataCopy(stateFGm_[StateElem()], ubNdF_, 8192);
    } else {
        PanelsToNd(ubD_, ubState_);
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        DataCopy(stateGm_[StateElem()], ubD_, 8192);
    }
}

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::ProcessSparse(uint32_t posted)
{
    if (hasWork_ && nChunk_ != 0U) {
        if (isProducer_) {
            if ASCEND_IS_AIV {
                StreamSolve();
            }
            if ASCEND_IS_AIC {
                StreamWeights();
            }
        } else {
            const bool four = StreamFourPanels();
            if ASCEND_IS_AIV {
                StreamState(four);
            }
            if ASCEND_IS_AIC {
                if (four) {
                    StreamRecur<false, true>();
                } else if (StreamVFirst()) {
                    StreamRecur<true>();
                } else {
                    StreamRecur<false>();
                }
            }
        }
        return;
    }
    // Padding and empty sequences join every AIC round. Empty states pass through unchanged.
    if ASCEND_IS_AIC {
        JoinPairBarriers(GlobalPairs(), kPipeAttnFlags, posted);
    }
    if ASCEND_IS_AIV {
        if (hasWork_ && !isProducer_) {
            FillEmptyUbD();
            FinishEmptyStore();
            EmitPreparedState(StateElem());
        }
    }
}

} // namespace GdnFwd32

#endif // CHUNK_GATED_DELTA_RULE_FWD_CHUNK_32_PIPELINE_H
