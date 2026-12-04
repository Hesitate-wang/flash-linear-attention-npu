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

#ifndef CHUNK_GATED_DELTA_RULE_FWD_32_H
#define CHUNK_GATED_DELTA_RULE_FWD_32_H

#include "chunk_gated_delta_rule_fwd_32_matmul.h"
#include "../../../../op_host/op_tiling/arch35/chunk_gated_delta_rule_fwd_chunk32/chunk_gated_delta_rule_fwd_32_tiling_data.h"
#include "chunk_gated_delta_rule_fwd_32_vf.h"

namespace GdnFwd32 {

using namespace AscendC;

constexpr uint16_t kAiv1 = 16;
constexpr uint16_t kFlagQk = 0;
constexpr uint16_t kFlagQ = 9;
constexpr uint16_t kFlagKkt = 1;
constexpr uint16_t kFlagInv = 2;
constexpr uint16_t kFlagH = 3;
// Columns 0-63 of H. Both AIVs post this once their first four panels are in
// L1, so w@H's first N-half overlaps the second saxpy.
constexpr uint16_t kFlagH0 = 11;
constexpr uint16_t kFlagP = 4;
constexpr uint16_t kFlagV = 5;
constexpr uint16_t kFlagO = 6;
constexpr uint16_t kFlagD = 7;
constexpr uint16_t kFlagOd = 8;
constexpr uint16_t kFlagAttn = 10;
constexpr uint16_t kFlagP1 = 12;
constexpr uint16_t kFlagD1 = 13;
constexpr uint16_t kFlagV1 = 14;

// Adjacent-group pipeline channels. Mode-0 AIC and AIV counter domains are
// independent, so their numeric IDs need not be disjoint.
constexpr uint16_t kPipeTFlags[2] = {7, 12};
constexpr uint16_t kPipeAttnFlags[2] = {13, 14};
constexpr uint16_t kPipeKFlags[2] = {10, 11};
constexpr uint16_t kPipeQFlags[2] = {14, 15};
constexpr uint16_t kPipeTPairDone = 2;
constexpr uint16_t kPipeAttnPairDone = 4;
// Consumer UB staging releases (MTE3->V), one per buffer as in chunk64
// U/W/OSB: each is set after that buffer's L1 upload and waited only before
// the next Vector write of the same buffer. Primed at chain start.
constexpr int32_t kPipeVbRelease = 3;
constexpr int32_t kPipeKbgRelease = 4;
constexpr int32_t kPipeQexpRelease = 5;

constexpr uint32_t kUbState = 0;
constexpr uint32_t kUbQ = 16 * 1024;
constexpr uint32_t kUbK = 24 * 1024;
constexpr uint32_t kUbV = 32 * 1024;
// 32-row NZ pitch is 8 * (32*32 B + 32 B pad) = 8448. 16-row pitch is 8 * 544 = 4352.
// The pad is the vsstb bank fix; L1 copies skip it. Slots after vnz move with it.
constexpr uint32_t kNz32Pitch = 8448;
constexpr uint32_t kNz32Elems = kNz32Pitch / sizeof(bfloat16_t);
constexpr uint32_t kNz16Pitch = 4352;
constexpr uint32_t kUbQnz = 40 * 1024;
constexpr uint32_t kUbKnz = kUbQnz + kNz32Pitch;
constexpr uint32_t kUbKbg = kUbKnz + kNz32Pitch;
constexpr uint32_t kUbQexp = kUbKbg + kNz32Pitch;
constexpr uint32_t kUbVnz = kUbQexp + kNz32Pitch;
constexpr uint32_t kUbG = kUbVnz + kNz32Pitch;
constexpr uint32_t kUbBeta = kUbG + 1024;
constexpr uint32_t kUbBe = kUbBeta + 1024;
constexpr uint32_t kUbEg = kUbBe + 2048;
constexpr uint32_t kUbKkt = kUbEg + 4096;
constexpr uint32_t kUbQk = kUbKkt + 4096;
constexpr uint32_t kUbL = kUbQk + 4096;
constexpr uint32_t kUbA = kUbL + 4096;
constexpr uint32_t kUbAbf = kUbA + 4096;
constexpr uint32_t kUbAttn = kUbAbf + 2048;
constexpr uint32_t kUbU = kUbAttn + 2048;
constexpr uint32_t kUbVn = 128256;
constexpr uint32_t kUbVg = kUbVn + kNz16Pitch;
constexpr uint32_t kUbO = kUbVg + kNz16Pitch;
// Two 32-row D slices per AIV, so the cube can land both before the saxpy.
constexpr uint32_t kUbD = 182016;
// FP32 recurrence, 64x128. The BF16 cube image stays at kUbState.
constexpr uint32_t kUbStateF = 198400;
// FP32 ND staging. Same bytes as the KKT tile; Init and the final store finish
// before that tile is live. The scatter over-reads 48 floats past this range.
constexpr uint32_t kUbNdF = kUbKkt;
constexpr uint32_t kUbEye = 149248;
constexpr uint32_t kUbSh = 153344;
constexpr uint32_t kUbScratch = 157440;
constexpr uint32_t kUbG2 = 165632;
constexpr uint32_t kUbEg2 = 167680;
// ND image of this AIV's 64x128 state. UB ends at 248KB.
constexpr uint32_t kUbHnd = 231168;

constexpr uint32_t kL1H = 0;
constexpr uint32_t kL1Slot = 40 * 1024;
constexpr uint32_t kL1Stride = 56 * 1024;
constexpr uint32_t kOffQ = 0;
constexpr uint32_t kOffK = 8 * 1024;
constexpr uint32_t kOffVb = 16 * 1024;
constexpr uint32_t kOffKbg = 24 * 1024;
constexpr uint32_t kOffQexp = 32 * 1024;
constexpr uint32_t kOffA = 40 * 1024;
constexpr uint32_t kOffAttn = 42 * 1024;
constexpr uint32_t kOffW = 44 * 1024;
constexpr uint32_t kL1Vn = 160 * 1024;
constexpr uint32_t kL1Vg = 168 * 1024;
// Producer-only K/Q: three pair generations times two lanes, 96 KiB total.
constexpr uint32_t kL1PipeK = kL1Slot;
constexpr uint32_t kL1PipeQ = kL1PipeK + 48 * 1024;

// Pipeline Producer: chunk64 role/lifetime architecture with chunk32 tiles.
// Raw and normalized K/Q are pair-double-buffered. L/X alias normalized K/Q;
// ratio and T/APrime outputs have independent pair-parity storage.
constexpr uint32_t kPUbK = 0;
constexpr uint32_t kPUbQ = 16 * 1024;
constexpr uint32_t kPUbKHat = 32 * 1024;
constexpr uint32_t kPUbQHat = 49 * 1024;
constexpr uint32_t kPUbKkt = 66 * 1024;
constexpr uint32_t kPUbQk = 70 * 1024;
constexpr uint32_t kPUbRatio = 74 * 1024;
constexpr uint32_t kPUbGates = 82 * 1024;
constexpr uint32_t kPUbGateSlotBytes = 2 * 1024;
constexpr uint32_t kPUbGateEg = 256;
constexpr uint32_t kPUbGateBe = 1024;
constexpr uint32_t kPUbGateRstd = 1536;
constexpr uint32_t kPUbGateRawBeta = 1792;
constexpr uint32_t kPUbShift = 88 * 1024;
constexpr uint32_t kPUbScratch = 90 * 1024;
constexpr uint32_t kPUbEye = 98 * 1024;
constexpr uint32_t kPUbOut = 102 * 1024;
constexpr uint32_t kPUbOutSlotBytes = 4 * 1024;
constexpr uint32_t kPUbEnd = kPUbOut + 2 * kPUbOutSlotBytes;
static_assert(kPUbKHat + 2 * kNz32Pitch <= kPUbQHat);
static_assert(kPUbQHat + 2 * kNz32Pitch <= kPUbKkt);
static_assert(kPUbGates + 3 * kPUbGateSlotBytes <= kPUbShift);
static_assert(kPUbShift + 6 * 64 * sizeof(uint32_t) <= kPUbScratch);
static_assert(kPUbScratch + 8 * 1024 <= kPUbEye);
static_assert(kPUbEye + 4 * 1024 <= kPUbOut);
static_assert(kPUbEnd <= 248 * 1024);

// Pipeline Consumer normalized half-row buffers and parity H slots.
constexpr uint32_t kCUbNormK = 40 * 1024;
constexpr uint32_t kCUbNormQ = kCUbNormK + 2 * kNz16Pitch;
constexpr uint32_t kCUbKbg = kCUbNormQ + 2 * kNz16Pitch;
constexpr uint32_t kCUbQexp = kCUbKbg + kNz16Pitch;
constexpr uint32_t kCUbVb = kCUbQexp + kNz16Pitch;
constexpr uint32_t kCUbDF = kUbU;
constexpr uint32_t kCUbUF = kUbD;
static_assert(kCUbDF + 64 * kDim * sizeof(float) <= kUbEye);
static_assert(kCUbUF + kBt * kDim * sizeof(float) <= kUbStateF);
constexpr uint32_t kCL1PipeH = 192 * 1024;
constexpr uint32_t kCL1PipeHSlotBytes = 32 * 1024;

// Pipeline Consumer L0: two parity QS/O accumulators and four 16 KiB B slots.
constexpr uint32_t kL0BHalfSlotBytes = 16 * 1024;
constexpr uint32_t kL0C1Bytes = 32 * 1024;
constexpr uint32_t kL0CDBytes = 64 * 1024;
constexpr uint32_t kL0CQs0Bytes = 128 * 1024;
constexpr uint32_t kL0CQs1Bytes = 160 * 1024;
constexpr uint32_t kL0APrimeOffset = kBt * kDim;
constexpr uint32_t kPipelineFixEventCount = 6;
static_assert(kL0CQs1Bytes + kBt * kDim * sizeof(float) <= 256 * 1024);

// Fast inference is stateVFirst=0, allowNegEigval=0, and no exported
// intermediates. Those tests then disappear from the per-chunk loop.
template <bool kFastInfer>
class Kernel {
public:
    __aicore__ inline Kernel() {}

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
        pipeline_ = tilingData.pipeline != 0 ? 1U : 0U;
        taskNum_ = tilingData.taskNum;
        totalChunks_ = tilingData.totalChunks;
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
        hasWork_ = pipeline_ != 0 ? (aicIdx >> 1U) < taskNum_
                                  : valueHeadNum_ != 0 && aicIdx < aicNum_;
        isProducer_ = pipeline_ != 0 && (aicIdx & 1U) == 0U;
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
        if (pipeline_ != 0 && hasWork_) {
            const uint32_t chain = blockIdx_ >> 1U;
            if (seqNum_ == 0) {
                GetCurIdx(chain);
                stateSlot_ = batchIdx_;
            } else {
                const uint32_t seq = chain / valueHeadNum_;
                GetCurIdx(chain - seq * valueHeadNum_);
                BindSequence(seq);
            }
            recordBase_ = hChunkBase_;
            GM_ADDR user = GetUserWorkspace(workspace);
            const uint64_t records = static_cast<uint64_t>(totalChunks_) * valueHeadNum_;
            const uint64_t normalizedBytes = records * kNz32Pitch;
            normQGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(user));
            normKGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(user + normalizedBytes));
            tGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(user + 2ULL * normalizedBytes));
            attnGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
                user + 2ULL * normalizedBytes + records * kBt * kBt * sizeof(bfloat16_t)));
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
        for (uint32_t s = 0; s < 6; ++s) {
            l1PipeK_[s] = buf.template GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(kL1PipeK + s * 8 * 1024);
            l1PipeQ_[s] = buf.template GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(kL1PipeQ + s * 8 * 1024);
        }
        // 32KB banks. H is 128*128 bf16 and fills bank 0; bank 1 never holds H.
        l0A_[0] = buf.template GetBuffer<BufferType::ASCEND_L0A, bfloat16_t>(0);
        l0A_[1] = buf.template GetBuffer<BufferType::ASCEND_L0A, bfloat16_t>(32 * 1024);
        l0APrime_ = l0A_[1][kL0APrimeOffset];
        l0B_[0] = buf.template GetBuffer<BufferType::ASCEND_L0B, bfloat16_t>(0);
        l0B_[1] = buf.template GetBuffer<BufferType::ASCEND_L0B, bfloat16_t>(32 * 1024);
        for (uint32_t s = 0; s < 4; ++s) {
            l0BHalf_[s] = buf.template GetBuffer<BufferType::ASCEND_L0B, bfloat16_t>(s * kL0BHalfSlotBytes);
        }
        l0C0_ = buf.template GetBuffer<BufferType::ASCEND_L0C, float>(0);
        l0C1_ = buf.template GetBuffer<BufferType::ASCEND_L0C, float>(kL0C1Bytes);
        l0CD_ = buf.template GetBuffer<BufferType::ASCEND_L0C, float>(kL0CDBytes);
        l0CQs_[0] = buf.template GetBuffer<BufferType::ASCEND_L0C, float>(kL0CQs0Bytes);
        l0CQs_[1] = buf.template GetBuffer<BufferType::ASCEND_L0C, float>(kL0CQs1Bytes);
        ubG2_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kUbG2);
        ubHnd_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbHnd);
        ubEg2_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kUbEg2);
        ubGateG_[0] = ubG_;
        ubGateBeta_[0] = ubBeta_;
        ubGateBe_[0] = ubBe_;
        ubGateEg_[0] = ubEg_;
        ubGateG_[1] = ubG2_;
        ubGateBeta_[1] = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbEye);
        ubGateBe_[1] = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kUbQk);
        ubGateEg_[1] = ubEg2_;
        ubGateG_[2] = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kUbL);
        ubGateBeta_[2] = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbA);
        ubGateBe_[2] = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kUbAbf);
        ubGateEg_[2] = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kUbAttn);
        ubVHalf_[0] = ubV_;
        ubVHalf_[1] = ubK_;

        if (pipeline_ != 0 && hasWork_ && isProducer_) {
            for (uint32_t s = 0; s < 2; ++s) {
                pUbK_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kPUbK + s * 8 * 1024);
                pUbQ_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kPUbQ + s * 8 * 1024);
                pUbKHat_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kPUbKHat + s * kNz32Pitch);
                pUbQHat_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kPUbQHat + s * kNz32Pitch);
                pUbL_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kPUbKHat + s * kNz32Pitch);
                pUbX_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kPUbQHat + s * kNz32Pitch);
                pUbRatio_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kPUbRatio + s * 4 * 1024);
                pUbABf_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kPUbOut + s * kPUbOutSlotBytes);
                pUbAPrime_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(
                    kPUbOut + s * kPUbOutSlotBytes + 2 * 1024);
            }
            for (uint32_t s = 0; s < 3; ++s) {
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
            ubScratch_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kPUbScratch);
        } else if (pipeline_ != 0 && hasWork_) {
            for (uint32_t s = 0; s < 2; ++s) {
                cUbKnz_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCUbNormK + s * kNz16Pitch);
                cUbQnz_[s] = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCUbNormQ + s * kNz16Pitch);
                l1HPipe_[s] = buf.template GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(
                    kCL1PipeH + s * kCL1PipeHSlotBytes);
            }
            ubKbg_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCUbKbg);
            ubQexp_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCUbQexp);
            ubVnz_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCUbVb);
            ubDF_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kCUbDF);
            ubUF_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kCUbUF);
            ubD_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbHnd);
            ubO_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbQ);
        }
    }

    __aicore__ inline void Process()
    {
        if (pipeline_ != 0) {
            ProcessPipeline();
            return;
        }
        if ASCEND_IS_AIV {
            if (seqNum_ == 0) {
                ProcessAiv();
            } else {
                ProcessAivVarlen();
            }
        }
        if ASCEND_IS_AIC {
            if (seqNum_ == 0) {
                ProcessAic();
            } else {
                ProcessAicVarlen();
            }
        }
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

    __aicore__ inline uint32_t PipelineL1Index(uint32_t chunk) const
    {
        return ((chunk >> 1U) % 3U) * 2U + (chunk & 1U);
    }

    __aicore__ inline uint32_t GlobalPairs() const
    {
        return (maxChunks_ + 1U) >> 1U;
    }

    __aicore__ inline int64_t RecordElem(uint32_t chunk, uint32_t tileElems) const
    {
        const uint64_t globalChunk = static_cast<uint64_t>(recordBase_) + chunk;
        const uint64_t record = globalChunk * valueHeadNum_ + headIdx_;
        return static_cast<int64_t>(record * tileElems);
    }

    // Row-major GM matrix -> tight NZ L1. T/APrime have 32 columns (two panels).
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

    template <pipe_t Pipe>
    __aicore__ inline void SetMode0(uint16_t id)
    {
        CrossCoreSetFlag<0x0, Pipe>(id);
    }

    template <pipe_t Pipe>
    __aicore__ inline void WaitMode0(uint16_t id)
    {
        CrossCoreWaitFlag<0x0, Pipe>(id);
    }

    __aicore__ inline void SetPipeNormalized(uint32_t pair, bool isK)
    {
        SetMode0<PIPE_MTE3>(isK ? kPipeKFlags[pair & 1U] : kPipeQFlags[pair & 1U]);
    }

    __aicore__ inline void SetPipeT(uint32_t pair)
    {
        SetMode0<PIPE_MTE2>(kPipeTFlags[pair & 1U]);
    }

    __aicore__ inline void SetPipeAttn(uint32_t pair)
    {
        SetMode0<PIPE_FIX>(kPipeAttnFlags[pair & 1U]);
    }

    __aicore__ inline void WaitPipeNormalizedCredit(uint32_t pair, bool isK)
    {
        if (pair >= 2U) {
            const uint32_t previous = pair - 2U;
            WaitMode0<PIPE_MTE3>(isK ? kPipeKFlags[previous & 1U] : kPipeQFlags[previous & 1U]);
        }
    }

    __aicore__ inline void WaitPipeTCredit(uint32_t pair)
    {
        if (pair >= 2U) {
            WaitMode0<PIPE_MTE2>(kPipeTFlags[(pair - 2U) & 1U]);
        }
    }

    __aicore__ inline void WaitPipeAttnCredit(uint32_t pair)
    {
        if (pair >= 2U) {
            WaitMode0<PIPE_FIX>(kPipeAttnFlags[(pair - 2U) & 1U]);
        }
    }

    __aicore__ inline void PrimePipeNormalized()
    {
        SetMode0<PIPE_MTE2>(kPipeKFlags[0]);
        SetMode0<PIPE_MTE2>(kPipeQFlags[0]);
        if (GlobalPairs() >= 2U) {
            SetMode0<PIPE_MTE2>(kPipeKFlags[1]);
            SetMode0<PIPE_MTE2>(kPipeQFlags[1]);
        }
    }

    __aicore__ inline void JoinPipeNormalized(uint32_t pair, bool isK)
    {
        const uint16_t id = isK ? kPipeKFlags[pair & 1U] : kPipeQFlags[pair & 1U];
        WaitMode0<PIPE_MTE2>(id);
        if (pair + 2U < GlobalPairs()) {
            SetMode0<PIPE_MTE2>(id);
        }
    }

    __aicore__ inline void PrimePipeTA()
    {
        SetMode0<PIPE_MTE2>(kPipeTFlags[0]);
        SetMode0<PIPE_MTE2>(kPipeAttnFlags[0]);
        if (GlobalPairs() >= 2U) {
            SetMode0<PIPE_MTE2>(kPipeTFlags[1]);
            SetMode0<PIPE_MTE2>(kPipeAttnFlags[1]);
        }
    }

    __aicore__ inline void JoinPipeT(uint32_t pair)
    {
        WaitMode0<PIPE_MTE2>(kPipeTFlags[pair & 1U]);
        if (pair + 2U < GlobalPairs()) {
            SetMode0<PIPE_MTE2>(kPipeTFlags[pair & 1U]);
        }
    }

    template <pipe_t Pipe>
    __aicore__ inline void JoinPipeAttn(uint32_t pair)
    {
        WaitMode0<Pipe>(kPipeAttnFlags[pair & 1U]);
        if (pair + 2U < GlobalPairs()) {
            SetMode0<Pipe>(kPipeAttnFlags[pair & 1U]);
        }
    }

    // BF16 initial is widened once. FP32 initial is copied into the recurrence
    // and rounded once into the cube image. Issue and conversion are split so the
    // pipeline Consumer can hide the GM read, as chunk64 LoadInitialState does.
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
            if (pipeline_ == 0) {
                DataCopy(ubV_, vGm_[vToken * kDim], nRow);
            }
            DataCopy(ubG_, gGm_[vToken], kBt);
            DataCopy(ubBeta_, betaGm_[vToken], kBt);
        } else {
            Duplicate(ubQ_, static_cast<bfloat16_t>(0), static_cast<uint32_t>(kBt * kDim));
            Duplicate(ubK_, static_cast<bfloat16_t>(0), static_cast<uint32_t>(kBt * kDim));
            if (pipeline_ == 0) {
                Duplicate(ubV_, static_cast<bfloat16_t>(0), static_cast<uint32_t>(kBt * kDim));
            }
            Duplicate(ubG_, 0.f, static_cast<uint32_t>(kBt));
            Duplicate(ubBeta_, static_cast<bfloat16_t>(0), static_cast<uint32_t>(kBt));
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
            const uint32_t nRow = rows * static_cast<uint32_t>(kDim);
            CopyGmToUb(ubQ_, qGm_, qToken * kDim, nRow);
            CopyGmToUb(ubK_, kGm_, qToken * kDim, nRow);
            if (pipeline_ == 0) {
                CopyGmToUb(ubV_, vGm_, vToken * kDim, nRow);
            }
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
            if (pipeline_ == 0) {
                Duplicate(ubV_, static_cast<bfloat16_t>(0), static_cast<uint32_t>(kBt * kDim));
            }
            Duplicate(ubG_, 0.f, static_cast<uint32_t>(kBt));
            Duplicate(ubBeta_, static_cast<bfloat16_t>(0), static_cast<uint32_t>(kBt));
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
        }
        const uint32_t nRow = rows * static_cast<uint32_t>(kDim);
        CopyGmToUbRelaxed(ubQ_, qGm_, qToken * kDim, nRow);
        CopyGmToUbRelaxed(ubK_, kGm_, qToken * kDim, nRow);
        if (pipeline_ == 0) {
            CopyGmToUbRelaxed(ubV_, vGm_, vToken * kDim, nRow);
        }
        CopyGmToUbRelaxed(ubG_, gGm_, vToken, rows);
        CopyGmToUbRelaxed(ubBeta_, betaGm_, vToken, rows);
        SetFlag<HardEvent::MTE2_V>(0);
    }

    __aicore__ inline void PreparePipelineDecay(uint32_t chunk)
    {
        pipelineDecay_ = DecayOf(ubGateEg_[chunk % 3U], pipelineUseDiff_);
    }

    // chunk64 LoadInitialState/ConvertInitialState: the GM read rides MTE2
    // event 2 behind gate/V(0) and is converted after the chunk-0 operands are
    // published. Its staging (ubD_/ubNdF_) is idle until the first D Fixpipe.
    __aicore__ inline void IssuePipelineInitialState()
    {
        constexpr uint32_t nElem = 64 * 128;
        if (hasInitial_ != 0) {
            IssueInitial(StateElem(), 2);
        } else {
            Duplicate(ubState_, static_cast<bfloat16_t>(0), nElem);
            Duplicate(ubStateF_, 0.f, nElem);
        }
    }

    __aicore__ inline void ConvertPipelineInitialState()
    {
        if (hasInitial_ != 0) {
            ConvertInitial(2);
        }
        SetFlag<HardEvent::V_MTE3>(1);
    }

    // Consumer input stages shared by both AIVs on different 16-row halves.
    __aicore__ inline void IssuePipelineGate(uint32_t chunk)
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

    __aicore__ inline void PreparePipelineGate(uint32_t chunk)
    {
        const uint32_t slot = chunk % 3U;
        WaitFlag<HardEvent::MTE2_V>(7);
        if (allowNegEigval_ != 0) {
            BetaSigmoidVF<true>(ubGateBeta_[slot], ubGateBe_[slot]);
        } else {
            BetaSigmoidVF<false>(ubGateBeta_[slot], ubGateBe_[slot]);
        }
        RunCumsum(ubGateG_[slot], ubGateEg_[slot]);
    }

    __aicore__ inline void IssuePipelineV(uint32_t chunk)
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

    __aicore__ inline void ComputePipelineVb(uint32_t chunk)
    {
        const uint32_t vSlot = chunk & 1U;
        const uint32_t gateSlot = chunk % 3U;
        WaitFlag<HardEvent::MTE2_V>(3U + 3U * vSlot);
        WaitFlag<HardEvent::MTE3_V>(kPipeVbRelease);
        ScaleRowsVF(ubVHalf_[vSlot], ubGateBe_[gateSlot],
                    reinterpret_cast<__ubuf__ bfloat16_t *>(ubVnz_.GetPhyAddr()),
                    sub_ * 16U, 16U, kHalfNzBlkStride);
        SetFlag<HardEvent::V_MTE2>(vSlot);
    }

    __aicore__ inline void IssuePipelineNormalizedQK(uint32_t chunk)
    {
        const uint32_t slot = chunk & 1U;
        WaitFlag<HardEvent::MTE3_MTE2>(1U + slot);
        const int64_t rowOffset = static_cast<int64_t>(sub_) * 16 * 16;
        const auto params = DataCopyParams(kDim / 16, 16, 17, 1);
        if ((chunk & 1U) == 0U) {
            JoinPipeNormalized(chunk >> 1U, true);
        }
        DataCopy(cUbKnz_[slot], normKGm_[RecordElem(chunk, kNz32Elems) + rowOffset], params);
        SetFlag<HardEvent::MTE2_V>(slot);
        if ((chunk & 1U) == 0U) {
            JoinPipeNormalized(chunk >> 1U, false);
        }
        if (chunk >= 2U) {
            WaitFlag<HardEvent::V_MTE2>(3U + slot);
        }
        DataCopy(cUbQnz_[slot], normQGm_[RecordElem(chunk, kNz32Elems) + rowOffset], params);
        SetFlag<HardEvent::MTE2_V>(4U + slot);
    }

    __aicore__ inline void IssuePipelineNormalizedPair(uint32_t chunk)
    {
        IssuePipelineNormalizedQK(chunk);
        if (chunk + 1U < nChunk_) {
            IssuePipelineNormalizedQK(chunk + 1U);
        }
    }

    __aicore__ inline void ComputePipelineKbg(uint32_t chunk)
    {
        const uint32_t gateSlot = chunk % 3U;
        const uint32_t slot = chunk & 1U;
        WaitFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE3_V>(kPipeKbgRelease);
        ScaleNz32VF<true, true>(cUbKnz_[slot], ubKbg_, ubGateEg_[gateSlot], ubGateBe_[gateSlot],
                                sub_ * 16U, 16U, kHalfNzBlkStride);
    }

    // chunk64 UploadNextVb + UploadNormalizedK + ConsumeNormalizedQ. One mode-4
    // flag covers Vb/K/Kbg (chunk64 U+W: U precedes W on MTE3, so the W wait
    // already implies U); QExp has its own flag consumed only before QS.
    __aicore__ inline void UploadPipelineOperands(uint32_t chunk)
    {
        const uint32_t slot = chunk & 1U;
        const uint32_t gateSlot = chunk % 3U;
        const uint32_t row0 = sub_ * 16U;
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        CopyHalfNz(l1Vb_[slot], ubVnz_, row0);
        SetFlag<HardEvent::MTE3_V>(kPipeVbRelease);
        CopyHalfNz(l1K_[slot], cUbKnz_[slot], row0);
        // The K UB slot is free for the chunk+2 normalized load right after
        // its own upload; it no longer trails the QExp upload.
        SetFlag<HardEvent::MTE3_MTE2>(1U + slot);
        CopyHalfNz(l1Kbg_[slot], ubKbg_, row0);
        SetFlag<HardEvent::MTE3_V>(kPipeKbgRelease);
        CrossCoreSetFlag<0x4, PIPE_MTE3>(static_cast<uint16_t>(kFlagQk + sub_ * kAiv1));

        WaitFlag<HardEvent::MTE2_V>(4U + slot);
        WaitFlag<HardEvent::MTE3_V>(kPipeQexpRelease);
        ScaleNz32VF<false, false>(cUbQnz_[slot], ubQexp_, ubGateEg_[gateSlot], ubGateBe_[gateSlot],
                                  sub_ * 16U, 16U, kHalfNzBlkStride);
        // QExp's Vector read is the Q UB slot's last use.
        SetFlag<HardEvent::V_MTE2>(3U + slot);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        CopyHalfNz(l1Qexp_[slot], ubQexp_, row0);
        SetFlag<HardEvent::MTE3_V>(kPipeQexpRelease);
        CrossCoreSetFlag<0x4, PIPE_MTE3>(static_cast<uint16_t>(kFlagQ + sub_ * kAiv1));
    }

    __aicore__ inline void PrimePipelineUbReleases()
    {
        SetFlag<HardEvent::MTE3_V>(kPipeVbRelease);
        SetFlag<HardEvent::MTE3_V>(kPipeKbgRelease);
        SetFlag<HardEvent::MTE3_V>(kPipeQexpRelease);
    }

    __aicore__ inline void DrainPipelineUbReleases()
    {
        WaitFlag<HardEvent::MTE3_V>(kPipeVbRelease);
        WaitFlag<HardEvent::MTE3_V>(kPipeKbgRelease);
        WaitFlag<HardEvent::MTE3_V>(kPipeQexpRelease);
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
        if (pipeline_ != 0 && outL2_ == 0) {
            L2NormNzVF(ubK_, ubKnz_);
            return;
        }
        if constexpr (kFastInfer) {
            L2NormKAndKbgVF(ubK_, ubKnz_, ubKbg_, ubBe_, ubEg_);
        } else if (outL2_ != 0 && KeyOwner()) {
            L2NormKAndKbgExportVF(ubK_, ubKnz_, ubKbg_, ubBe_, ubEg_, kRstdUb_);
        } else {
            L2NormKAndKbgVF(ubK_, ubKnz_, ubKbg_, ubBe_, ubEg_);
        }
    }

    __aicore__ inline void PublishPipelineProducerNorm(LocalTensor<bfloat16_t> &nz,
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

    __aicore__ inline void PublishKFlag(uint32_t chunk)
    {
        if (pipeline_ != 0) {
            PublishPipelineProducerNorm(ubKnz_, l1PipeK_[PipelineL1Index(chunk)], normKGm_, chunk, true);
        } else {
            const uint32_t slot = chunk & 1U;
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            CopyPaddedNz32ToL1(l1K_[slot], ubKnz_);
            CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagQk);
        }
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
        if (pipeline_ != 0 && outL2_ == 0) {
            L2NormNzVF(ubQ_, ubQnz_);
            return;
        }
        if constexpr (kFastInfer) {
            L2NormQAndQexpVF(ubQ_, ubQnz_, ubQexp_, ubEg_);
        } else if (outL2_ != 0 && KeyOwner()) {
            L2NormQAndQexpExportVF(ubQ_, ubQnz_, ubQexp_, ubEg_, qRstdUb_);
        } else {
            L2NormQAndQexpVF(ubQ_, ubQnz_, ubQexp_, ubEg_);
        }
        if (pipeline_ == 0) {
            ScaleRowsVF(ubV_, ubBe_, reinterpret_cast<__ubuf__ bfloat16_t *>(ubVnz_.GetPhyAddr()));
        }
    }

    __aicore__ inline void PublishQFlag(uint32_t chunk)
    {
        if (pipeline_ != 0) {
            PublishPipelineProducerNorm(ubQnz_, l1PipeQ_[PipelineL1Index(chunk)], normQGm_, chunk, false);
        } else {
            const uint32_t slot = chunk & 1U;
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            CopyPaddedNz32ToL1(l1Q_[slot], ubQnz_);
            CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagQ);
            CopyPaddedNz32ToL1(l1Vb_[slot], ubVnz_);
            CopyPaddedNz32ToL1(l1Kbg_[slot], ubKbg_);
            CopyPaddedNz32ToL1(l1Qexp_[slot], ubQexp_);
        }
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
        if (pipeline_ != 0) {
            DataCopy(tGm_[RecordElem(chunk, kBt * kBt)], ubAbf_, kBt * kBt);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeTPairDone);
        } else {
            CopyNdToL1(l1A_[slot], ubAbf_, kBt, kBt);
            CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagInv);
        }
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
        if (pipeline_ != 0) {
            DataCopy(attnGm_[RecordElem(chunk, kBt * kBt)], ubAttn_, kBt * kBt);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeAttnPairDone);
        } else {
            CopyNdToL1(l1Attn_[slot], ubAttn_, kBt, kBt);
        }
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

    __aicore__ inline void CopyPipelineStatePanels(uint32_t slot, uint32_t fc0, uint32_t nFc)
    {
        CopyStatePanelsTo(l1HPipe_[slot], fc0, nFc);
    }

    // Initial state is complete before either flag, so chunk 0's two N-halves
    // both see the full H.
    __aicore__ inline void UploadH()
    {
        WaitFlag<HardEvent::V_MTE3>(1);
        if (pipeline_ != 0) {
            CopyPipelineStatePanels(0, 0, kDim / 16);
        } else {
            CopyStatePanels(0, kDim / 16);
        }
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

    __aicore__ inline void EmitPipelineV(LocalTensor<float> eg, bool useDiff, uint32_t col0)
    {
        const uint32_t row0 = sub_ * 16U;
        VnewHalfVF<float, false>(ubUF_, eg, ubVn_, ubVg_, row0, 0, 16, useDiff, col0, 64);
        SetFlag<HardEvent::V_MTE3>(4);
        WaitFlag<HardEvent::V_MTE3>(4);
        CopyHalfNz(l1Vg_, ubVg_, row0, col0, 64);
        CrossCoreSetFlag<0x4, PIPE_MTE3>(col0 == 0 ? kFlagV : kFlagV1);
    }

    __aicore__ inline void StoreOutput(uint32_t chunk)
    {
        // The caller has waited kFlagO. The fixpipe already multiplied by scale_.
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

    // Legacy route: the cube waits this store before reusing ubO_. The pipeline
    // Consumer needs no acknowledgement (chunk64 model): the next chunk's VNewG
    // publication rides MTE3 behind this store, and the next O Fixpipe follows
    // the AIC wait for that publication.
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
        const int64_t row0 = static_cast<int64_t>(sub_) * 64;
        const int64_t base = ((chunkIndex * static_cast<int64_t>(valueHeadNum_) +
                               static_cast<int64_t>(headIdx_)) *
                                  kDim +
                              row0) *
                             kDim;
        DataCopy(hGm_[base], ubHnd_, 64U * static_cast<uint32_t>(kDim));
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

    __aicore__ inline void ApplyPipelineD(uint32_t chunk)
    {
        const bool upload = chunk + 1U < nChunk_;
        const float decay = pipelineDecay_;
        bool holdH = false;
        if constexpr (!kFastInfer) {
            holdH = stateVFirst_ != 0 && outH_ != 0;
        }
        CrossCoreWaitFlag<0x4, PIPE_V>(kFlagD);
        SaxpyStateVF(ubStateF_, ubState_, ubDF_, decay, 0, 8);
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
        SaxpyStateVF(ubStateF_, ubState_, ubDF_, decay, 8, 8);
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
        if (pipeline_ != 0) {
            LocalTensor<bfloat16_t> kSrc = l1PipeK_[PipelineL1Index(chunk)];
            WaitFlag<HardEvent::M_MTE1>(0);
            LoadL1ToL0A(kSrc, l0A_[0], kBt, kDim, false);
            LoadL1ToL0B(kSrc, l0B_[0], kBt, kDim, false);
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::FIX_M>(0);
            MmadL0ToL0C(l0A_[0], l0B_[0], l0C0_, kBt, kBt, kDim, true);
            SetFlag<HardEvent::M_MTE1>(0);
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            FixpipeFp32Ub(ubKkt_, l0C0_, kBt, kBt, static_cast<uint8_t>(chunkAiv));
            SetFlag<HardEvent::FIX_M>(0);
            CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kFlagKkt + chunkAiv * kAiv1));
            return;
        }
        WaitFlag<HardEvent::M_MTE1>(bank);
        LocalTensor<bfloat16_t> kSrc = pipeline_ != 0 ? l1PipeK_[PipelineL1Index(chunk)] : l1K_[slot];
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
        if (pipeline_ != 0) {
            LocalTensor<bfloat16_t> qSrc = l1PipeQ_[PipelineL1Index(chunk)];
            LocalTensor<bfloat16_t> kSrc = l1PipeK_[PipelineL1Index(chunk)];
            WaitFlag<HardEvent::M_MTE1>(0);
            LoadL1ToL0A(qSrc, l0A_[0], kBt, kDim, false);
            LoadL1ToL0B(kSrc, l0B_[1], kBt, kDim, false);
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::FIX_M>(0);
            MmadL0ToL0C(l0A_[0], l0B_[1], l0C1_, kBt, kBt, kDim, true);
            SetFlag<HardEvent::M_MTE1>(0);
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            FixpipeFp32Ub(ubQk_, l0C1_, kBt, kBt, static_cast<uint8_t>(chunkAiv));
            SetFlag<HardEvent::FIX_M>(0);
            CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kFlagAttn + chunkAiv * kAiv1));
            return;
        }
        WaitFlag<HardEvent::M_MTE1>(bank);
        LocalTensor<bfloat16_t> qSrc = pipeline_ != 0 ? l1PipeQ_[PipelineL1Index(chunk)] : l1Q_[slot];
        LocalTensor<bfloat16_t> kSrc = pipeline_ != 0 ? l1PipeK_[PipelineL1Index(chunk)] : l1K_[slot];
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

    __aicore__ inline LocalTensor<float> PipelineQsAccumulator(uint32_t chunk)
    {
        return l0CQs_[chunk & 1U];
    }

    __aicore__ inline int32_t PipelineQsReleaseEvent(uint32_t chunk) const
    {
        return 2 + 3 * static_cast<int32_t>(chunk & 1U);
    }

    __aicore__ inline void LoadPipelineHCols(uint32_t slot, LocalTensor<bfloat16_t> dst, uint32_t colFrac)
    {
        if constexpr (kFastInfer) {
            LoadL1NzHCols(l1HPipe_[slot], dst, colFrac);
        } else if (stateVFirst_ != 0) {
            LoadL1NzHRows(l1HPipe_[slot], dst, colFrac);
        } else {
            LoadL1NzHCols(l1HPipe_[slot], dst, colFrac);
        }
    }

    __aicore__ inline bool PipelineStateVFirst() const
    {
        if constexpr (kFastInfer) {
            return false;
        } else {
            return stateVFirst_ != 0;
        }
    }

    // chunk64 AicWaitBoth / AicPublishToBoth for the Consumer's identical
    // half-row AIVs.
    __aicore__ inline void WaitBothAiv(uint16_t flag)
    {
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(flag);
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(flag + kAiv1));
    }

    __aicore__ inline void PublishBothAiv(uint16_t flag)
    {
        CrossCoreSetFlag<0x4, PIPE_FIX>(flag);
        CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(flag + kAiv1));
    }

    // chunk64 RunCubePrepare. M_MTE1(0) is the single cross-GEMM L0 token: the
    // chunk-head wait retires the previous O GEMM, so every L0A/L0B slot is free.
    // T@Kbg runs first so the W Fixpipe overlaps T@Vb; U stays in L0C for W@H.
    // The W L1->L0A reload is deferred to RunPipelineAfterWu, so QS loads never
    // queue behind the W Fixpipe on MTE1.
    __aicore__ inline void RunPipelinePrepare(uint32_t chunk)
    {
        const uint32_t slot = chunk & 1U;
        WaitBothAiv(kFlagQk);
        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::MTE2_MTE1>(slot);
        LoadL1ToL0A(l1A_[slot], l0A_[0], kBt, kBt, false);
        // T's only L1 read is retired; the pair+1 GM->L1 copy may reuse the slot.
        SetFlag<HardEvent::MTE1_MTE2>(slot);
        LoadL1ToL0B(l1Kbg_[slot], l0BHalf_[0], kDim, kBt, true);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::FIX_M>(1);
        MmadL0ToL0C(l0A_[0], l0BHalf_[0], l0C1_, kBt, kDim, kBt, true);
        LoadL1ToL0B(l1Vb_[slot], l0BHalf_[1], kDim, kBt, true);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixpipeBf16L1(l1W_[slot], l0C1_, kBt, kDim);
        SetFlag<HardEvent::FIX_M>(1);
        // Consumed before the W L1->L0A load in RunPipelineAfterWu.
        SetFlag<HardEvent::FIX_MTE1>(0);

        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::FIX_M>(0);
        MmadL0ToL0C(l0A_[0], l0BHalf_[1], l0C0_, kBt, kDim, kBt, true);
        // T@Vb keeps bank 0 and l0C0 live until W@H accumulates onto U. Its
        // completion is consumed in RunPipelineAfterWu, so QS issues under it.
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_FIX>(0);
    }

    // chunk64 RunCubeQs: QExp sits in L0A bank 1 and the two H panels keep their
    // own L0B slots, so neither load waits for the in-flight T@Vb.
    __aicore__ inline void RunPipelineQs(uint32_t chunk)
    {
        const uint32_t slot = chunk & 1U;
        LocalTensor<float> qs = PipelineQsAccumulator(chunk);
        WaitBothAiv(kFlagQ);
        WaitHForWH(true);
        LoadL1ToL0A(l1Qexp_[slot], l0A_[1], kBt, kDim, false);
        LoadPipelineHCols(slot, l0BHalf_[2], 0);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        // Same-parity O Fixpipe (two chunks back) must retire before reinit.
        WaitFlag<HardEvent::FIX_M>(PipelineQsReleaseEvent(chunk));
        MmadL0ToL0C(l0A_[1], l0BHalf_[2], qs, kBt, 64, kDim, true);

        WaitHForWH(false);
        LoadPipelineHCols(slot, l0BHalf_[3], 4);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        MmadL0ToL0C(l0A_[1], l0BHalf_[3], qs[kBt * 64], kBt, 64, kDim, true);
    }

    // chunk64 RunCubeAfterWu: W@H by H panel -> VNew halves; D by state-column
    // panel, where D-C1 needs only VNewG-C1 for [K,V] state; then the full O.
    __aicore__ inline void RunPipelineAfterWu(uint32_t chunk)
    {
        const uint32_t slot = chunk & 1U;
        LocalTensor<float> qs = PipelineQsAccumulator(chunk);
        const bool stateVFirst = PipelineStateVFirst();
        WaitFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::FIX_MTE1>(0);
        LoadL1ToL0A(l1W_[slot], l0A_[0], kBt, kDim, false);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        MmadL0ToL0C(l0A_[0], l0BHalf_[2], l0C0_, kBt, 64, kDim, false);
        SetFlag<HardEvent::M_MTE1>(0);
        FixpipePipelineVnew(0, kFlagP);

        WaitFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        MmadL0ToL0C(l0A_[0], l0BHalf_[3], l0C0_[kBt * 64], kBt, 64, kDim, false);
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
        LoadL1ToL0A(dA, l0A_[0], kDim, kBt, true);
        LoadL1ToL0B(dB, l0BHalf_[0], 64, kBt, true);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::FIX_M>(3);
        MmadL0ToL0C(l0A_[0], l0BHalf_[0], l0CD_, kDim, 64, kBt, true);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixpipeHalfFp32UbNz(ubDF_, l0CD_, kDim, 64);
        SetFlag<HardEvent::FIX_M>(3);
        PublishBothAiv(kFlagD);

        // APrime lands behind QExp in bank 1 while D-C2 waits for its operand.
        WaitFlag<HardEvent::MTE2_MTE1>(2U + slot);
        LoadL1ToL0A(l1Attn_[slot], l0APrime_, kBt, kBt, false);
        SetFlag<HardEvent::MTE1_MTE2>(2U + slot);
        if (!stateVFirst) {
            WaitBothAiv(kFlagV1);
        }
        LoadL1ToL0B(dB[kPanelElems], l0BHalf_[1], 64, kBt, true);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::FIX_M>(4);
        MmadL0ToL0C(l0A_[0], l0BHalf_[1], l0CD_[kL0CPanelElems], kDim, 64, kBt, true);
        // D-C1 retired, so W@H-C2 has released the second H slot for VNew.
        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::FIX_MTE1>(0);
        WaitFlag<HardEvent::FIX_MTE1>(1);
        LoadL1ToL0B(l1Vn_, l0BHalf_[3], kDim, kBt, true);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixpipeHalfFp32UbNz(ubDF_[kUbDPanelElems], l0CD_[kL0CPanelElems], kDim, 64);
        SetFlag<HardEvent::FIX_M>(4);
        PublishBothAiv(kFlagD1);

        WaitFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        MmadL0ToL0C(l0APrime_, l0BHalf_[3], qs, kBt, kDim, kBt, false);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixpipeHalfBf16(ubO_, qs, kBt, kDim, scale_);
        SetFlag<HardEvent::FIX_M>(PipelineQsReleaseEvent(chunk));
        PublishBothAiv(kFlagO);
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

    // One W@H panel: FP32 rows to each AIV for VNewG, BF16 NZ to L1 for O.
    __aicore__ inline void FixpipePipelineVnew(uint32_t col0, uint16_t flag)
    {
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixpipeHalfFp32(ubUF_[col0], l0C0_[col0 * kBt], kBt, 64, kDim);
        PublishBothAiv(flag);
        FixpipeBf16L1(l1Vn_[col0 * kBt], l0C0_[col0 * kBt], kBt, 64);
        SetFlag<HardEvent::FIX_MTE1>(col0 == 0 ? 0 : 1);
        if (col0 != 0) {
            SetFlag<HardEvent::FIX_M>(0);
        }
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
        FixpipeHalfBf16(ubO_, l0C0_, kBt, kDim, scale_);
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
                CrossCoreWaitFlag<0x4, PIPE_MTE3>(kFlagO);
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

    __aicore__ inline VarlenTask NextVarlenTask(VarlenTask task) const
    {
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
            CrossCoreWaitFlag<0x4, PIPE_MTE3>(kFlagO);
            StoreO(c);
        }
    }

    __aicore__ inline void ProcessAivVarlen()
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
            task = NextVarlenTask(task);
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

    __aicore__ inline void ProcessAicVarlen()
    {
        if (!hasWork_) {
            return;
        }
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::FIX_M>(1);
        for (auto task = FirstVarlenTask(); task.seq < seqNum_; task = NextVarlenTask(task)) {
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

    __aicore__ inline void CompletePipelineNormalized(uint32_t first)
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

    __aicore__ inline uint32_t PipelinePairSlot(uint32_t chunk) const
    {
        return (chunk >> 1U) & 1U;
    }

    __aicore__ inline uint32_t PipelineGateSlot(uint32_t chunk) const
    {
        return (chunk >> 1U) % 3U;
    }

    __aicore__ inline void LoadPipelineProducerInputs(uint32_t chunk)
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

    __aicore__ inline void DrainPipelineProducerExport()
    {
        SetFlag<HardEvent::MTE3_V>(7);
        WaitFlag<HardEvent::MTE3_V>(7);
    }

    __aicore__ inline void PreparePipelineProducerK(uint32_t chunk)
    {
        const uint32_t slot = PipelinePairSlot(chunk);
        const uint32_t gateSlot = PipelineGateSlot(chunk);
        WaitFlag<HardEvent::MTE2_V>(static_cast<int32_t>(slot * 3U));
        if constexpr (kFastInfer) {
            L2NormNzVF(pUbK_[slot], pUbKHat_[slot]);
        } else if (outL2_ != 0 && KeyOwner()) {
            L2NormNzExportVF(pUbK_[slot], pUbKHat_[slot], pUbRstd_[gateSlot]);
        } else {
            L2NormNzVF(pUbK_[slot], pUbKHat_[slot]);
        }
        PublishPipelineProducerNorm(pUbKHat_[slot], l1PipeK_[PipelineL1Index(chunk)], normKGm_, chunk, true);
        if constexpr (!kFastInfer) {
            if (outL2_ != 0 && KeyOwner()) {
                StoreHat(kHatGm_, kRstdGm_, pUbK_[slot], pUbRstd_[gateSlot], chunk);
                DrainPipelineProducerExport();
            }
        }
    }

    __aicore__ inline void PreparePipelineProducerGate(uint32_t chunk)
    {
        const uint32_t slot = PipelinePairSlot(chunk);
        const uint32_t gateSlot = PipelineGateSlot(chunk);
        WaitFlag<HardEvent::MTE2_V>(static_cast<int32_t>(slot * 3U + 1U));
        if (allowNegEigval_ != 0) {
            BetaSigmoidVF<true>(pUbRawBeta_[gateSlot], pUbBe_[gateSlot]);
        } else {
            BetaSigmoidVF<false>(pUbRawBeta_[gateSlot], pUbBe_[gateSlot]);
        }
        if constexpr (kFastInfer) {
            CumsumExp2VF<false>(pUbG_[gateSlot], pUbEg_[gateSlot], ubSh_);
        } else {
            CumsumExp2VF<true>(pUbG_[gateSlot], pUbEg_[gateSlot], ubSh_);
        }
        const bool useDiff = EgUseDiff(pUbEg_[gateSlot]);
        GateRatio32VF(pUbEg_[gateSlot], pUbRatio_[slot], useDiff);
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

    __aicore__ inline void PreparePipelineProducerQ(uint32_t chunk)
    {
        const uint32_t slot = PipelinePairSlot(chunk);
        const uint32_t gateSlot = PipelineGateSlot(chunk);
        WaitFlag<HardEvent::MTE2_V>(static_cast<int32_t>(slot * 3U + 2U));
        if constexpr (kFastInfer) {
            L2NormNzVF(pUbQ_[slot], pUbQHat_[slot]);
        } else if (outL2_ != 0 && KeyOwner()) {
            L2NormNzExportVF(pUbQ_[slot], pUbQHat_[slot], pUbRstd_[gateSlot]);
        } else {
            L2NormNzVF(pUbQ_[slot], pUbQHat_[slot]);
        }
        PublishPipelineProducerNorm(pUbQHat_[slot], l1PipeQ_[PipelineL1Index(chunk)], normQGm_, chunk, false);
        if constexpr (!kFastInfer) {
            if (outL2_ != 0 && KeyOwner()) {
                StoreHat(qHatGm_, qRstdGm_, pUbQ_[slot], pUbRstd_[gateSlot], chunk);
                DrainPipelineProducerExport();
            }
        }
    }

    __aicore__ inline void PreparePipelineProducerInputs(uint32_t chunk)
    {
        PreparePipelineProducerK(chunk);
        PreparePipelineProducerGate(chunk);
        PreparePipelineProducerQ(chunk);
        // K/Q L1 and GM records are dead before normalized UB becomes L/X.
        SetFlag<HardEvent::MTE3_V>(PipelinePairSlot(chunk));
    }

    __aicore__ inline void BuildPipelineProducerInverse(uint32_t chunk)
    {
        const uint32_t pair = chunk >> 1U;
        const uint32_t slot = PipelinePairSlot(chunk);
        const uint32_t gateSlot = PipelineGateSlot(chunk);
        WaitFlag<HardEvent::MTE3_V>(slot);
        LowerFromRatio32VF(ubKkt_, pUbBe_[gateSlot], pUbRatio_[slot], pUbL_[slot]);
        Solve32VF((__ubuf__ float *)pUbL_[slot].GetPhyAddr(), (__ubuf__ float *)pUbX_[slot].GetPhyAddr(),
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

    __aicore__ inline void BuildPipelineProducerAPrime(uint32_t chunk)
    {
        const uint32_t slot = PipelinePairSlot(chunk);
        CrossCoreWaitFlag<0x4, PIPE_V>(kFlagAttn);
        APrimeFromRatio32VF(ubQk_, pUbRatio_[slot], pUbAPrime_[slot]);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(attnGm_[RecordElem(chunk, kBt * kBt)], pUbAPrime_[slot], kBt * kBt);
        SetFlag<HardEvent::MTE3_V>(2U + slot);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(kPipeAttnPairDone);
    }

    __aicore__ inline void RunPipelineProducerAiv()
    {
        GenAuxMatrixVF(ubSh_, ubEye_);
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

    __aicore__ inline void RunPipelineProducerAic()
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
                    Kkt(chunk, static_cast<uint8_t>(lane));
                }
            }
            for (uint32_t lane = 0; lane < 2U; ++lane) {
                const uint32_t chunk = 2U * pair + lane;
                if (chunk < nChunk_) {
                    Qk(chunk, static_cast<uint8_t>(lane));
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

    __aicore__ inline void LoadPipelineMatrix(uint32_t pair, bool isT)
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

    __aicore__ inline void DrainPipelineMatrixReleases()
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

    __aicore__ inline void RunPipelineConsumerAic()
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

    __aicore__ inline void RunPipelineConsumerAiv()
    {
        GenAuxMatrixVF(ubSh_, ubEye_);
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
                        IssuePipelineNormalizedPair(next);
                    }
                }
                if (chunk + 2U < nChunk_) {
                    IssuePipelineGate(chunk + 2U);
                    IssuePipelineV(chunk + 2U);
                }
                if (next < nChunk_) {
                    ComputePipelineVb(next);
                    ComputePipelineKbg(next);
                }
                if constexpr (!kFastInfer) {
                    StoreH(chunk);
                }
                LocalTensor<float> egNow = ubGateEg_[chunk % 3U];
                CrossCoreWaitFlag<0x4, PIPE_V>(kFlagP);
                EmitPipelineV(egNow, pipelineUseDiff_, 0);
                CrossCoreWaitFlag<0x4, PIPE_V>(kFlagP1);
                EmitPipelineV(egNow, pipelineUseDiff_, 64);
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
            StoreState(StateElem());
        }
        if constexpr (!kFastInfer) {
            DrainExport();
        }
    }

    __aicore__ inline void ProcessPipeline()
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

    OnChipBuffer buf;
    GlobalTensor<bfloat16_t> qGm_, kGm_, vGm_, betaGm_, oGm_, stateGm_, initGm_;
    GlobalTensor<bfloat16_t> normQGm_, normKGm_, tGm_, attnGm_;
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
    LocalTensor<float> ubG2_, ubEg2_, ubStateF_, ubNdF_, ubDF_, ubUF_;
    LocalTensor<float> ubGateG_[3], ubGateBe_[3], ubGateEg_[3];
    LocalTensor<bfloat16_t> ubGateBeta_[3], ubVHalf_[2];
    LocalTensor<bfloat16_t> ubHnd_;
    LocalTensor<uint32_t> ubSh_;
    LocalTensor<bfloat16_t> l1H_, l1Vn_, l1Vg_;
    LocalTensor<bfloat16_t> l1Q_[2], l1K_[2], l1Vb_[2], l1Kbg_[2], l1Qexp_[2], l1A_[2], l1Attn_[2], l1W_[2];
    LocalTensor<bfloat16_t> l1PipeK_[6], l1PipeQ_[6];
    LocalTensor<bfloat16_t> l0A_[2], l0B_[2];
    LocalTensor<bfloat16_t> l0APrime_, l0BHalf_[4];
    LocalTensor<float> l0C0_, l0C1_, l0CD_, l0CQs_[2];
    LocalTensor<bfloat16_t> pUbK_[2], pUbQ_[2], pUbKHat_[2], pUbQHat_[2];
    LocalTensor<bfloat16_t> pUbABf_[2], pUbAPrime_[2];
    LocalTensor<float> pUbL_[2], pUbX_[2], pUbRatio_[2];
    LocalTensor<float> pUbG_[3], pUbEg_[3], pUbBe_[3], pUbRstd_[3];
    LocalTensor<bfloat16_t> pUbRawBeta_[3];
    LocalTensor<bfloat16_t> cUbKnz_[2], cUbQnz_[2], l1HPipe_[2];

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
    uint32_t pipeline_ = 0;
    uint32_t taskNum_ = 0;
    uint32_t totalChunks_ = 0;
    uint32_t maxChunks_ = 0;
    uint32_t recordBase_ = 0;
    bool isProducer_ = false;
    float pipelineDecay_ = 0.f;
    bool pipelineUseDiff_ = false;
    float scale_ = 0.f;
    bool hasWork_ = false;
};

}  // namespace GdnFwd32

#endif
