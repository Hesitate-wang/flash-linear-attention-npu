/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 *
 * Vector primitives owned by the chunk32 Producer/Consumer path.
 * VNew follows gdn_fwd_chunk_64_dev: per-row decay is prepared once, then
 * reused by both 64-column panels. U uses AIV-local rows; decay uses global
 * rows. No function here is shared with the legacy chunk32 VF implementation.
 */
#ifndef CHUNK_GATED_DELTA_RULE_FWD_CHUNK_32_VECTOR_H
#define CHUNK_GATED_DELTA_RULE_FWD_CHUNK_32_VECTOR_H

#include "chunk_gated_delta_rule_fwd_chunk32/chunk_gated_delta_rule_fwd_32_layout.h"

namespace GdnFwd32::Sparse {
using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr CastTrait kCastB162B32 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait kCastB162B32Hi = {RegLayout::ONE, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait kCastB322B16 = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait kCastB322B16Hi = {RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// even/odd float halves -> one bf16 row -> NZ with one datablock of pad.
// layout ZERO and ONE split a row, Or puts it back, one block-copy stores it.
// The cast uses the uint16 mask, in place, then Or. A float mask leaves the
// odd lanes zero, which is what a split mask produced.
// Block stride is kBt+1, not kBt: stride 32 puts all 8 datablocks in one bank group.
__aicore__ inline void StoreNzEvenOdd(__ubuf__ bfloat16_t *nz, uint32_t row, RegTensor<float> &even,
                                      RegTensor<float> &odd, MaskReg &m16, MaskReg &m128,
                                      uint32_t stride = kNzBlkStride)
{
    RegTensor<bfloat16_t> lo, hi;
    Cast<bfloat16_t, float, kCastB322B16>(lo, even, m16);
    Cast<bfloat16_t, float, kCastB322B16Hi>(hi, odd, m16);
    Or((RegTensor<uint16_t> &)lo, (RegTensor<uint16_t> &)lo, (RegTensor<uint16_t> &)hi, m16);
    StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(nz + row * 16, lo, stride, m128);
}

// Same even/odd bf16 row, written contiguously. Used only by the export VF.
__aicore__ inline void StoreNdFromEvenOdd(__ubuf__ bfloat16_t *nd, uint32_t row, RegTensor<float> &even,
                                          RegTensor<float> &odd, MaskReg &m16, MaskReg &m128)
{
    RegTensor<bfloat16_t> lo, hi;
    Cast<bfloat16_t, float, kCastB322B16>(lo, even, m16);
    Cast<bfloat16_t, float, kCastB322B16Hi>(hi, odd, m16);
    Or((RegTensor<uint16_t> &)lo, (RegTensor<uint16_t> &)lo, (RegTensor<uint16_t> &)hi, m16);
    StoreAlign<bfloat16_t, StoreDist::DIST_NORM_B16>(nd + row * static_cast<uint32_t>(kDim), lo, m128);
}

// Chunk64-style sparse output store. The caller owns AIV row/tail selection;
// this helper only computes the public BSND offset and issues the MTE3 write.
__aicore__ inline void StoreOutput(GlobalTensor<bfloat16_t> &gmO, LocalTensor<bfloat16_t> &ubO, int64_t batch,
                                   int64_t token, uint32_t head, uint32_t rows, uint32_t valueHeads, uint32_t tokens)
{
    if (rows == 0) {
        return;
    }
    DataCopyExtParams params{};
    params.blockCount = static_cast<uint16_t>(rows);
    params.blockLen = static_cast<uint32_t>(kDim * sizeof(bfloat16_t));
    params.srcStride = 0;
    params.dstStride = static_cast<uint32_t>((valueHeads - 1U) * kDim * sizeof(bfloat16_t));
    params.rsv = 0;
    const int64_t offset = ((batch * tokens + token) * valueHeads + head) * kDim;
    DataCopyPad(gmO[offset], ubO, params);
}

// Pure GM/UB/L1 movement primitives for the sparse pipeline. Synchronization
// remains with the Producer/Consumer orchestration in the pipeline header.
template <typename T>
__aicore__ inline void CopyUbToGm(GlobalTensor<T> &dst, LocalTensor<T> &src, int64_t offset, uint32_t count)
{
    if (count == 0) {
        return;
    }
    const uint32_t bytes = count * static_cast<uint32_t>(sizeof(T));
    if (bytes >= 32U && (bytes & 31U) == 0U) {
        DataCopy(dst[offset], src, count);
        return;
    }
    DataCopyExtParams params{};
    params.blockCount = 1;
    params.blockLen = bytes;
    params.srcStride = 0;
    params.dstStride = 0;
    params.rsv = 0;
    DataCopyPad(dst[offset], src, params);
}

__aicore__ inline void CopyPaddedNz32ToL1(LocalTensor<bfloat16_t> l1, LocalTensor<bfloat16_t> nz)
{
    constexpr uint16_t nFrac = static_cast<uint16_t>(kDim / 16);
    DataCopy(l1, nz, DataCopyParams(nFrac, static_cast<uint16_t>(kBt), 1, 0));
}

// Each AIV reads one contiguous GM half and restores the bank pad between UB panels.
constexpr uint32_t kNormHalfElems = 16 * kDim;
static_assert(2 * kNormHalfElems == kNormRecordElems);
static_assert(kHalfNzBlkStride == 17 && kNzBlkStride == 33);

__aicore__ inline void StoreNormHalves(GlobalTensor<bfloat16_t> gm, LocalTensor<bfloat16_t> nz)
{
    // Each 512-byte burst skips the other half and the Producer bank pad.
    const auto params = DataCopyParams(kDim / 16, 16, kNzBlkStride - 16, 0);
    DataCopy(gm, nz, params);
    DataCopy(gm[kNormHalfElems], nz[16 * 16], params);
}

// Sixteen padded rows per AIV. The source gap is the bank pad and the
// destination gap is the other AIV's half of the full 32-row tile.
__aicore__ inline void CopyHalfNz32(LocalTensor<bfloat16_t> l1, LocalTensor<bfloat16_t> nz, uint32_t row0,
                                    uint32_t col0 = 0, uint32_t nCols = kDim)
{
    const uint16_t nFrac = static_cast<uint16_t>(nCols / 16);
    constexpr uint16_t burst = static_cast<uint16_t>(16 * 16 * sizeof(bfloat16_t) / 32);
    constexpr uint16_t gap = static_cast<uint16_t>((kBt - 16) * 16 * sizeof(bfloat16_t) / 32);
    DataCopy(l1[col0 * kBt + row0 * 16], nz[col0 * kHalfNzBlkStride], DataCopyParams(nFrac, burst, 1, gap));
}

// Copy this AIV's 64 state rows into the shared 128-row H image. No flags.
__aicore__ inline void CopyStatePanels32(LocalTensor<bfloat16_t> l1, LocalTensor<bfloat16_t> state, uint32_t sub,
                                         uint32_t fc0, uint32_t nFc)
{
    constexpr uint32_t kRows = 64;
    constexpr uint32_t kFull = 128;
    constexpr uint16_t kBurst = static_cast<uint16_t>(kRows * 16 * sizeof(bfloat16_t) / 32);
    // Each AIV owns 64 contiguous rows per NZ panel. Skip the other
    // AIV's 64 rows in L1 while reading consecutive panels from UB.
    constexpr uint16_t gap = static_cast<uint16_t>((kFull - kRows) * 16 * sizeof(bfloat16_t) / 32);
    DataCopy(l1[(fc0 * kFull + sub * kRows) * 16], state[fc0 * kRows * 16],
             DataCopyParams(static_cast<uint16_t>(nFc), kBurst, 0, gap));
}

// The export VF already produced ND hat and rstd; this helper only stores them.
__aicore__ inline void StoreHat(GlobalTensor<bfloat16_t> &hatGm, GlobalTensor<float> &rstdGm,
                                LocalTensor<bfloat16_t> &hatUb, LocalTensor<float> &rstdUb, int64_t token,
                                uint32_t rows)
{
    CopyUbToGm(hatGm, hatUb, token * kDim, rows * static_cast<uint32_t>(kDim));
    CopyUbToGm(rstdGm, rstdUb, token, rows);
}

template <typename T>
__aicore__ inline void LoadInitialState(GlobalTensor<T> &src, LocalTensor<T> &dst, int64_t elem, int32_t readyEvent)
{
    constexpr uint32_t nElem = 64 * 128;
    DataCopy(dst, src[elem], nElem);
    SetFlag<HardEvent::MTE2_V>(readyEvent);
}

// Store one complete 64x128 ND tile for this AIV. The caller owns all events.
__aicore__ inline void StoreH(GlobalTensor<bfloat16_t> &gmH, LocalTensor<bfloat16_t> &ubHnd, int64_t tile,
                              uint32_t valueHeads, uint32_t head, uint32_t sub)
{
    const int64_t row0 = static_cast<int64_t>(sub) * 64;
    const int64_t base = ((tile * valueHeads + head) * kDim + row0) * kDim;
    DataCopy(gmH[base], ubHnd, 64U * static_cast<uint32_t>(kDim));
}

// Sum of squares for rows [2*base, 2*base+2). Means land in m0/m1 with eps
// already added. The next pair's loads sit between Sqrt and Div so the sqrt
// latency is covered by useful work instead of a stall per row.
#define GDN32_L2_REDUCE(addr, base, ee0, oo0, ee1, oo1, m0, m1)                                                        \
    LoadAlign(raw, (addr) + static_cast<uint32_t>(base) * kPair);                                                      \
    Cast<float, bfloat16_t, kCastB162B32>(ee0, raw, m16);                                                              \
    Cast<float, bfloat16_t, kCastB162B32Hi>(oo0, raw, m16);                                                            \
    LoadAlign(raw, (addr) + static_cast<uint32_t>(base) * kPair + kRow);                                               \
    Cast<float, bfloat16_t, kCastB162B32>(ee1, raw, m16);                                                              \
    Cast<float, bfloat16_t, kCastB162B32Hi>(oo1, raw, m16);                                                            \
    Mul(s0, ee0, ee0, pregAll);                                                                                        \
    Mul(s1, oo0, oo0, pregAll);                                                                                        \
    Add(s0, s0, s1, pregAll);                                                                                          \
    Mul(s1, ee1, ee1, pregAll);                                                                                        \
    Mul(brc0, oo1, oo1, pregAll);                                                                                      \
    Add(s1, s1, brc0, pregAll);                                                                                        \
    Reduce<AscendC::Reg::ReduceType::SUM>(m0, s0, pregAll);                                                            \
    Reduce<AscendC::Reg::ReduceType::SUM>(m1, s1, pregAll);                                                            \
    Adds(m0, m0, kEps, pregMerge);                                                                                     \
    Adds(m1, m1, kEps, pregMerge);

#define GDN32_L2_APPLY(ee0, oo0, ee1, oo1, m0, m1)                                                                     \
    Div(r0, one, m0, pregMerge);                                                                                       \
    Div(r1, one, m1, pregMerge);                                                                                       \
    Duplicate(brc0, r0, pregAll);                                                                                      \
    Duplicate(brc1, r1, pregAll);                                                                                      \
    Mul(ee0, ee0, brc0, pregAll);                                                                                      \
    Mul(oo0, oo0, brc0, pregAll);                                                                                      \
    Mul(ee1, ee1, brc1, pregAll);                                                                                      \
    Mul(oo1, oo1, brc1, pregAll);

// Empty on the inference VF. The export VF redefines it to keep ND hat and rstd.
#define GDN32_L2_ND
#define GDN32_L2_ROWS(xAddr, nzAddr)                                                                                   \
    {                                                                                                                  \
        RegTensor<float> e0, o0, e1, o1, e2, o2, e3, o3, s0, s1, mean0, mean1, mean2, mean3, r0, r1, brc0, brc1;       \
        RegTensor<bfloat16_t> raw;                                                                                     \
        GDN32_L2_REDUCE(xAddr, 0, e0, o0, e1, o1, mean0, mean1)                                                        \
        for (uint16_t i = 0; i < nEven - 1; ++i) {                                                                     \
            Sqrt(mean0, mean0, pregMerge);                                                                             \
            Sqrt(mean1, mean1, pregMerge);                                                                             \
            GDN32_L2_REDUCE(xAddr, i + 1, e2, o2, e3, o3, mean2, mean3)                                                \
            GDN32_L2_APPLY(e0, o0, e1, o1, mean0, mean1)                                                               \
            StoreNzEvenOdd(nzAddr, static_cast<uint32_t>(i) * 2, e0, o0, m16, m128);                                   \
            StoreNzEvenOdd(nzAddr, static_cast<uint32_t>(i) * 2 + 1, e1, o1, m16, m128);                               \
            GDN32_L2_ND                                                                                                \
            GDN32_L2_TAIL                                                                                              \
            e0 = e2;                                                                                                   \
            o0 = o2;                                                                                                   \
            e1 = e3;                                                                                                   \
            o1 = o3;                                                                                                   \
            mean0 = mean2;                                                                                             \
            mean1 = mean3;                                                                                             \
        }                                                                                                              \
        {                                                                                                              \
            uint16_t i = static_cast<uint16_t>(nEven - 1);                                                             \
            Sqrt(mean0, mean0, pregMerge);                                                                             \
            Sqrt(mean1, mean1, pregMerge);                                                                             \
            GDN32_L2_APPLY(e0, o0, e1, o1, mean0, mean1)                                                               \
            StoreNzEvenOdd(nzAddr, static_cast<uint32_t>(i) * 2, e0, o0, m16, m128);                                   \
            StoreNzEvenOdd(nzAddr, static_cast<uint32_t>(i) * 2 + 1, e1, o1, m16, m128);                               \
            GDN32_L2_ND                                                                                                \
            GDN32_L2_TAIL                                                                                              \
        }                                                                                                              \
    }

// k_hat = k / sqrt(sum(k^2) + eps), stored NZ. kbg = -k_hat * beta * eg, stored NZ.
// The negation makes the later A@kbg equal -W, so w@H accumulates -P into u.
__aicore__ inline void L2NormKAndKbgVF(LocalTensor<bfloat16_t> &k, LocalTensor<bfloat16_t> &kNz,
                                       LocalTensor<bfloat16_t> &kbgNz, LocalTensor<float> &beta, LocalTensor<float> &eg)
{
    constexpr uint32_t kRow = 2 * kVl;
    constexpr uint32_t kPair = 2 * kRow;
    __ubuf__ bfloat16_t *kAddr = (__ubuf__ bfloat16_t *)k.GetPhyAddr();
    __ubuf__ bfloat16_t *kbgAddr = (__ubuf__ bfloat16_t *)kbgNz.GetPhyAddr();
    __ubuf__ bfloat16_t *kNzAddr = (__ubuf__ bfloat16_t *)kNz.GetPhyAddr();
    __ubuf__ float *bAddr = (__ubuf__ float *)beta.GetPhyAddr();
    __ubuf__ float *eAddr = (__ubuf__ float *)eg.GetPhyAddr();
    const uint16_t nEven = static_cast<uint16_t>(kBt >> 1);
    __VEC_SCOPE__
    {
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
        MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
        uint32_t n128 = 128;
        MaskReg m128 = UpdateMask<bfloat16_t>(n128);
        RegTensor<float> one;
        Duplicate(one, 1.0f, pregMerge);
#define GDN32_L2_TAIL                                                                                                  \
    {                                                                                                                  \
        RegTensor<float> g0, g1, be0, be1, sc0, sc1;                                                                   \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g0, eAddr + i * 2);                                                   \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g1, eAddr + i * 2 + 1);                                               \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(be0, bAddr + i * 2);                                                  \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(be1, bAddr + i * 2 + 1);                                              \
        Mul(sc0, be0, g0, pregAll);                                                                                    \
        Mul(sc1, be1, g1, pregAll);                                                                                    \
        Muls(sc0, sc0, -1.0f, pregAll);                                                                                \
        Muls(sc1, sc1, -1.0f, pregAll);                                                                                \
        Mul(e0, e0, sc0, pregAll);                                                                                     \
        Mul(o0, o0, sc0, pregAll);                                                                                     \
        Mul(e1, e1, sc1, pregAll);                                                                                     \
        Mul(o1, o1, sc1, pregAll);                                                                                     \
        StoreNzEvenOdd(kbgAddr, static_cast<uint32_t>(i) * 2, e0, o0, m16, m128);                                      \
        StoreNzEvenOdd(kbgAddr, static_cast<uint32_t>(i) * 2 + 1, e1, o1, m16, m128);                                  \
    }
        GDN32_L2_ROWS(kAddr, kNzAddr)
#undef GDN32_L2_TAIL
    }
}

// q_hat = q / sqrt(sum(q^2) + eps), stored NZ. q_exp = q_hat * eg, stored NZ.
// q@H consumes q_exp; the normalized q is the Q@K operand.
__aicore__ inline void L2NormQAndQexpVF(LocalTensor<bfloat16_t> &q, LocalTensor<bfloat16_t> &qNz,
                                        LocalTensor<bfloat16_t> &qexpNz, LocalTensor<float> &eg)
{
    constexpr uint32_t kRow = 2 * kVl;
    constexpr uint32_t kPair = 2 * kRow;
    __ubuf__ bfloat16_t *qAddr = (__ubuf__ bfloat16_t *)q.GetPhyAddr();
    __ubuf__ bfloat16_t *qeAddr = (__ubuf__ bfloat16_t *)qexpNz.GetPhyAddr();
    __ubuf__ bfloat16_t *qNzAddr = (__ubuf__ bfloat16_t *)qNz.GetPhyAddr();
    __ubuf__ float *eAddr = (__ubuf__ float *)eg.GetPhyAddr();
    const uint16_t nEven = static_cast<uint16_t>(kBt >> 1);
    __VEC_SCOPE__
    {
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
        MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
        uint32_t n128 = 128;
        MaskReg m128 = UpdateMask<bfloat16_t>(n128);
        RegTensor<float> one;
        Duplicate(one, 1.0f, pregMerge);
#define GDN32_L2_TAIL                                                                                                  \
    {                                                                                                                  \
        RegTensor<float> g0, g1;                                                                                       \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g0, eAddr + i * 2);                                                   \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g1, eAddr + i * 2 + 1);                                               \
        Mul(e0, e0, g0, pregAll);                                                                                      \
        Mul(o0, o0, g0, pregAll);                                                                                      \
        Mul(e1, e1, g1, pregAll);                                                                                      \
        Mul(o1, o1, g1, pregAll);                                                                                      \
        StoreNzEvenOdd(qeAddr, static_cast<uint32_t>(i) * 2, e0, o0, m16, m128);                                       \
        StoreNzEvenOdd(qeAddr, static_cast<uint32_t>(i) * 2 + 1, e1, o1, m16, m128);                                   \
    }
        GDN32_L2_ROWS(qAddr, qNzAddr)
#undef GDN32_L2_TAIL
    }
}

// Round K and Q before scaling so both sides use the same BF16 inputs.
__aicore__ inline void L2NormNzVF(LocalTensor<bfloat16_t> &x, LocalTensor<bfloat16_t> &xNz)
{
    constexpr uint32_t kRow = 2 * kVl;
    constexpr uint32_t kPair = 2 * kRow;
    __ubuf__ bfloat16_t *xAddr = (__ubuf__ bfloat16_t *)x.GetPhyAddr();
    __ubuf__ bfloat16_t *nzAddr = (__ubuf__ bfloat16_t *)xNz.GetPhyAddr();
    const uint16_t nEven = static_cast<uint16_t>(kBt >> 1);
    __VEC_SCOPE__
    {
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
        MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
        uint32_t n128 = 128;
        MaskReg m128 = UpdateMask<bfloat16_t>(n128);
        RegTensor<float> one;
        Duplicate(one, 1.0f, pregMerge);
#define GDN32_L2_TAIL
        GDN32_L2_ROWS(xAddr, nzAddr)
#undef GDN32_L2_TAIL
    }
}

// Same math as the inference VFs. Also writes the ND hat back over the raw
// row and the per-row rstd (1/sqrt(sum of squares + eps)).
#undef GDN32_L2_ND
#define GDN32_L2_ND                                                                                                    \
    StoreNdFromEvenOdd(ndAddr, static_cast<uint32_t>(i) * 2, e0, o0, m16, m128);                                       \
    StoreNdFromEvenOdd(ndAddr, static_cast<uint32_t>(i) * 2 + 1, e1, o1, m16, m128);                                   \
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr + static_cast<uint32_t>(i) * 2, r0, pregMerge);      \
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr + static_cast<uint32_t>(i) * 2 + 1, r1, pregMerge);

__aicore__ inline void L2NormKAndKbgExportVF(LocalTensor<bfloat16_t> &k, LocalTensor<bfloat16_t> &kNz,
                                             LocalTensor<bfloat16_t> &kbgNz, LocalTensor<float> &beta,
                                             LocalTensor<float> &eg, LocalTensor<float> &rstd)
{
    constexpr uint32_t kRow = 2 * kVl;
    constexpr uint32_t kPair = 2 * kRow;
    __ubuf__ bfloat16_t *kAddr = (__ubuf__ bfloat16_t *)k.GetPhyAddr();
    __ubuf__ bfloat16_t *kbgAddr = (__ubuf__ bfloat16_t *)kbgNz.GetPhyAddr();
    __ubuf__ bfloat16_t *kNzAddr = (__ubuf__ bfloat16_t *)kNz.GetPhyAddr();
    __ubuf__ bfloat16_t *ndAddr = kAddr;
    __ubuf__ float *bAddr = (__ubuf__ float *)beta.GetPhyAddr();
    __ubuf__ float *eAddr = (__ubuf__ float *)eg.GetPhyAddr();
    __ubuf__ float *rstdAddr = (__ubuf__ float *)rstd.GetPhyAddr();
    const uint16_t nEven = static_cast<uint16_t>(kBt >> 1);
    __VEC_SCOPE__
    {
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
        MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
        uint32_t n128 = 128;
        MaskReg m128 = UpdateMask<bfloat16_t>(n128);
        RegTensor<float> one;
        Duplicate(one, 1.0f, pregMerge);
#define GDN32_L2_TAIL                                                                                                  \
    {                                                                                                                  \
        RegTensor<float> g0, g1, be0, be1, sc0, sc1;                                                                   \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g0, eAddr + i * 2);                                                   \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g1, eAddr + i * 2 + 1);                                               \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(be0, bAddr + i * 2);                                                  \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(be1, bAddr + i * 2 + 1);                                              \
        Mul(sc0, be0, g0, pregAll);                                                                                    \
        Mul(sc1, be1, g1, pregAll);                                                                                    \
        Muls(sc0, sc0, -1.0f, pregAll);                                                                                \
        Muls(sc1, sc1, -1.0f, pregAll);                                                                                \
        Mul(e0, e0, sc0, pregAll);                                                                                     \
        Mul(o0, o0, sc0, pregAll);                                                                                     \
        Mul(e1, e1, sc1, pregAll);                                                                                     \
        Mul(o1, o1, sc1, pregAll);                                                                                     \
        StoreNzEvenOdd(kbgAddr, static_cast<uint32_t>(i) * 2, e0, o0, m16, m128);                                      \
        StoreNzEvenOdd(kbgAddr, static_cast<uint32_t>(i) * 2 + 1, e1, o1, m16, m128);                                  \
    }
        GDN32_L2_ROWS(kAddr, kNzAddr)
#undef GDN32_L2_TAIL
    }
}

__aicore__ inline void L2NormQAndQexpExportVF(LocalTensor<bfloat16_t> &q, LocalTensor<bfloat16_t> &qNz,
                                              LocalTensor<bfloat16_t> &qexpNz, LocalTensor<float> &eg,
                                              LocalTensor<float> &rstd)
{
    constexpr uint32_t kRow = 2 * kVl;
    constexpr uint32_t kPair = 2 * kRow;
    __ubuf__ bfloat16_t *qAddr = (__ubuf__ bfloat16_t *)q.GetPhyAddr();
    __ubuf__ bfloat16_t *qeAddr = (__ubuf__ bfloat16_t *)qexpNz.GetPhyAddr();
    __ubuf__ bfloat16_t *qNzAddr = (__ubuf__ bfloat16_t *)qNz.GetPhyAddr();
    __ubuf__ bfloat16_t *ndAddr = qAddr;
    __ubuf__ float *eAddr = (__ubuf__ float *)eg.GetPhyAddr();
    __ubuf__ float *rstdAddr = (__ubuf__ float *)rstd.GetPhyAddr();
    const uint16_t nEven = static_cast<uint16_t>(kBt >> 1);
    __VEC_SCOPE__
    {
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
        MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
        uint32_t n128 = 128;
        MaskReg m128 = UpdateMask<bfloat16_t>(n128);
        RegTensor<float> one;
        Duplicate(one, 1.0f, pregMerge);
#define GDN32_L2_TAIL                                                                                                  \
    {                                                                                                                  \
        RegTensor<float> g0, g1;                                                                                       \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g0, eAddr + i * 2);                                                   \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g1, eAddr + i * 2 + 1);                                               \
        Mul(e0, e0, g0, pregAll);                                                                                      \
        Mul(o0, o0, g0, pregAll);                                                                                      \
        Mul(e1, e1, g1, pregAll);                                                                                      \
        Mul(o1, o1, g1, pregAll);                                                                                      \
        StoreNzEvenOdd(qeAddr, static_cast<uint32_t>(i) * 2, e0, o0, m16, m128);                                       \
        StoreNzEvenOdd(qeAddr, static_cast<uint32_t>(i) * 2 + 1, e1, o1, m16, m128);                                   \
    }
        GDN32_L2_ROWS(qAddr, qNzAddr)
#undef GDN32_L2_TAIL
    }
}

__aicore__ inline void L2NormNzExportVF(LocalTensor<bfloat16_t> &x, LocalTensor<bfloat16_t> &xNz,
                                        LocalTensor<float> &rstd)
{
    constexpr uint32_t kRow = 2 * kVl;
    constexpr uint32_t kPair = 2 * kRow;
    __ubuf__ bfloat16_t *xAddr = (__ubuf__ bfloat16_t *)x.GetPhyAddr();
    __ubuf__ bfloat16_t *nzAddr = (__ubuf__ bfloat16_t *)xNz.GetPhyAddr();
    __ubuf__ bfloat16_t *ndAddr = xAddr;
    __ubuf__ float *rstdAddr = (__ubuf__ float *)rstd.GetPhyAddr();
    const uint16_t nEven = static_cast<uint16_t>(kBt >> 1);
    __VEC_SCOPE__
    {
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
        MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
        uint32_t n128 = 128;
        MaskReg m128 = UpdateMask<bfloat16_t>(n128);
        RegTensor<float> one;
        Duplicate(one, 1.0f, pregMerge);
#define GDN32_L2_TAIL
        GDN32_L2_ROWS(xAddr, nzAddr)
#undef GDN32_L2_TAIL
    }
}
#undef GDN32_L2_ND
#undef GDN32_L2_ROWS
#undef GDN32_L2_APPLY
#undef GDN32_L2_REDUCE

template <bool ScaleByTwo>
__aicore__ inline void BetaSigmoidReg(RegTensor<float> &x, __ubuf__ bfloat16_t *src, MaskReg &preg)
{
    RegTensor<float> e, one, den;
    RegTensor<bfloat16_t> raw;
    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw, src);
    Cast<float, bfloat16_t, kCastB162B32>(x, raw, preg);
    Muls(x, x, -1.0f, preg);
    Exp(e, x, preg);
    Duplicate(one, 1.0f, preg);
    Add(den, one, e, preg);
    Div(x, one, den, preg);
    if constexpr (ScaleByTwo) {
        Muls(x, x, 2.0f, preg);
    }
}

// 辅助矩阵生成。shiftIdx 是 cumsum 的 Sklansky 下标，eye 是 32×32 单位阵。
// 一个 VEC_SCOPE 做完，避免标量 SetValue 把第一条 MTE2 挡在 vector 之后。
// shiftIdx[s, i] = (i >= 2^s && i < 32) ? i - 2^s : 0, matching Gather's
// element index. Eye diagonal is 1, everything else 0.
__aicore__ inline void GenAuxMatrixVF(LocalTensor<uint32_t> &shiftIdx, LocalTensor<float> &eye)
{
    __ubuf__ uint32_t *shAddr = (__ubuf__ uint32_t *)shiftIdx.GetPhyAddr();
    __ubuf__ float *eyeAddr = (__ubuf__ float *)eye.GetPhyAddr();
    __VEC_SCOPE__
    {
        MaskReg pregAll = CreateMask<uint32_t, MaskPattern::ALL>();
        uint32_t n32 = 32;
        MaskReg m32 = UpdateMask<float>(n32);
        RegTensor<int32_t> idx, src, zero, distV;
        Arange<int32_t, IndexOrder::INCREASE_ORDER>(idx, 0);
        Duplicate(zero, 0, pregAll);
        for (uint16_t s = 0; s < 5; ++s) {
            int32_t dist = 1 << s;
            Duplicate(distV, dist, pregAll);
            Sub(src, idx, distV, pregAll);
            MaskReg ge, lt, keep;
            CompareScalar<int32_t, CMPMODE::GE>(ge, idx, dist, pregAll);
            CompareScalar<int32_t, CMPMODE::LT>(lt, idx, 32, pregAll);
            And(keep, ge, lt, pregAll);
            Select(src, src, zero, keep);
            StoreAlign(shAddr + static_cast<uint32_t>(s) * 64, (RegTensor<uint32_t> &)src, pregAll);
        }
        for (uint16_t r = 0; r < 32; ++r) {
            RegTensor<float> row;
            Duplicate(row, 0.f, m32);
            MaskReg diag;
            CompareScalar<int32_t, CMPMODE::EQ>(diag, idx, static_cast<int32_t>(r), m32);
            Adds(row, row, 1.0f, diag);
            StoreAlign(eyeAddr + static_cast<uint32_t>(r) * kBt, row, m32);
        }
    }
}

// g_cumsum stays in natural units (useExp2=false).
// eg[0:32] = exp(prefix), eg[32:64] = 1/exp(prefix), eg[64:96] = prefix.
// Producer eg[96] is the count of lanes outside [-80, 80]. Zero keeps the multiply
// exp(i) * (1/exp(j)). A nonzero count uses exp(prefix_i - prefix_j).
// kKeepG writes the natural prefix back to g only when g_cumsum is exported.
constexpr float kPrefixSafe = 80.0f;
constexpr uint32_t kEgPrefix = 64;
constexpr uint32_t kEgUnsafe = 96;

__aicore__ inline void ScanGateReg(RegTensor<float> &v, __ubuf__ float *gAddr,
                                   __ubuf__ uint32_t *shAddr, MaskReg &pregN)
{
    MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> zero, shifted;
    RegTensor<uint32_t> ix;
    Duplicate(zero, 0.0f, pregAll);
    LoadAlign(v, gAddr);
    Select(v, v, zero, pregN);
    for (uint16_t s = 0; s < 5; ++s) {
        LoadAlign(ix, shAddr + static_cast<uint32_t>(s) * 64);
        Gather(shifted, v, ix);
        uint32_t cLo = 1U << s;
        MaskReg pregLo = UpdateMask<float>(cLo);
        MaskReg pregRange;
        Xor(pregRange, pregN, pregLo, pregAll);
        Add<float, MaskMergeMode::MERGING>(v, v, shifted, pregRange);
    }
}

template <bool ScaleByTwo, bool kKeepG, bool kWeights = false>
__aicore__ inline void ProducerGateVF(LocalTensor<float> &g, LocalTensor<float> &eg,
                                      LocalTensor<bfloat16_t> &beta, LocalTensor<float> &betaOut,
                                      LocalTensor<uint32_t> &shiftIdx)
{
    auto *betaAddr = reinterpret_cast<__ubuf__ bfloat16_t *>(beta.GetPhyAddr());
    auto *beAddr = reinterpret_cast<__ubuf__ float *>(betaOut.GetPhyAddr());
    __ubuf__ float *gAddr = (__ubuf__ float *)g.GetPhyAddr();
    __ubuf__ float *egAddr = (__ubuf__ float *)eg.GetPhyAddr();
    __ubuf__ uint32_t *shAddr = (__ubuf__ uint32_t *)shiftIdx.GetPhyAddr();
    __VEC_SCOPE__
    {
        MaskReg pregN = CreateMask<float, MaskPattern::VL32>();
        RegTensor<float> v, be;
        BetaSigmoidReg<ScaleByTwo>(be, betaAddr, pregN);
        StoreAlign(beAddr, be, pregN);
        ScanGateReg(v, gAddr, shAddr, pregN);
        // Count lanes outside [-80, 80]. Zero keeps the multiply. The compares
        // sit in front of Exp so they overlap that latency.
        MaskReg tooLo, tooHi, bad;
        CompareScalar<float, CMPMODE::LT>(tooLo, v, -kPrefixSafe, pregN);
        CompareScalar<float, CMPMODE::GT>(tooHi, v, kPrefixSafe, pregN);
        Or(bad, tooLo, tooHi, pregN);
        RegTensor<float> mark, zeroF;
        Duplicate(zeroF, 0.0f, pregN);
        Duplicate(mark, 1.0f, pregN);
        Select(mark, mark, zeroF, bad);
        RegTensor<float> unsafe;
        Reduce<AscendC::Reg::ReduceType::SUM>(unsafe, mark, pregN);
        MaskReg lane0 = CreateMask<float, MaskPattern::VL1>();
        StoreAlign(egAddr + kEgUnsafe, unsafe, lane0);
        StoreAlign(egAddr + kEgPrefix, v, pregN);
        // Natural chunk-local cumsum stays in g only when g_cumsum is exported.
        if constexpr (kKeepG) {
            StoreAlign(gAddr, v, pregN);
        }
        Exp(v, v, pregN);
        StoreAlign(egAddr, v, pregN);
        RegTensor<float> oneR, rcp;
        Duplicate(oneR, 1.0f, pregN);
        Div(rcp, oneR, v, pregN);
        StoreAlign(egAddr + 32, rcp, pregN);
        if constexpr (kWeights) {
            Mul(v, v, be, pregN);
            Muls(v, v, -1.0f, pregN);
            StoreAlign(egAddr + 128, v, pregN);
        }
    }
}

// y[r,:] = x[r,:] * scale[r], written as tight NZ. Two rows per iteration.
__aicore__ inline void ScaleRowsVF(LocalTensor<bfloat16_t> &x, LocalTensor<float> &scale, __ubuf__ bfloat16_t *nz,
                                   uint32_t gateBase = 0, uint32_t nRows = kBt, uint32_t nzStride = kNzBlkStride)
{
    constexpr uint32_t kRow = 2 * kVl;
    constexpr uint32_t kPairElems = 2 * kRow;
    __ubuf__ bfloat16_t *xAddr = (__ubuf__ bfloat16_t *)x.GetPhyAddr();
    __ubuf__ float *sAddr = (__ubuf__ float *)scale.GetPhyAddr();
    const uint16_t nPair = static_cast<uint16_t>(nRows >> 1);
    __VEC_SCOPE__
    {
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
        uint32_t n128 = 128;
        MaskReg m128 = UpdateMask<bfloat16_t>(n128);
        RegTensor<float> s0, s1, a0, b0, a1, b1;
        RegTensor<bfloat16_t> raw;
        for (uint16_t p = 0; p < nPair; ++p) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(s0, sAddr + gateBase + p * 2);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(s1, sAddr + gateBase + p * 2 + 1);
            LoadAlign(raw, xAddr + p * kPairElems);
            Cast<float, bfloat16_t, kCastB162B32>(a0, raw, m16);
            Cast<float, bfloat16_t, kCastB162B32Hi>(b0, raw, m16);
            LoadAlign(raw, xAddr + p * kPairElems + kRow);
            Cast<float, bfloat16_t, kCastB162B32>(a1, raw, m16);
            Cast<float, bfloat16_t, kCastB162B32Hi>(b1, raw, m16);
            Mul(a0, a0, s0, pregAll);
            Mul(b0, b0, s0, pregAll);
            Mul(a1, a1, s1, pregAll);
            Mul(b1, b1, s1, pregAll);
            StoreNzEvenOdd(nz, static_cast<uint32_t>(p) * 2, a0, b0, m16, m128, nzStride);
            StoreNzEvenOdd(nz, static_cast<uint32_t>(p) * 2 + 1, a1, b1, m16, m128, nzStride);
        }
    }
}

// Consumer Kbg uses half tiles with one padding block per NZ panel.
__aicore__ inline void ScaleNz32VF(LocalTensor<bfloat16_t> &src, LocalTensor<bfloat16_t> &dst,
                                   LocalTensor<float> &eg, uint32_t gateBase)
{
    constexpr uint32_t nRows = kBt / 2;
    constexpr uint32_t nzStride = kHalfNzBlkStride;
    __ubuf__ bfloat16_t *srcAddr = (__ubuf__ bfloat16_t *)src.GetPhyAddr();
    __ubuf__ bfloat16_t *dstAddr = (__ubuf__ bfloat16_t *)dst.GetPhyAddr();
    __ubuf__ float *eAddr = (__ubuf__ float *)eg.GetPhyAddr();
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
        uint32_t n128 = 128;
        MaskReg m128 = UpdateMask<bfloat16_t>(n128);
        RegTensor<float> even, odd, scale;
        RegTensor<bfloat16_t> raw;
        for (uint16_t row = 0; row < static_cast<uint16_t>(nRows); ++row) {
            LoadAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(raw, srcAddr + row * 16, nzStride, m128);
            Cast<float, bfloat16_t, kCastB162B32>(even, raw, m16);
            Cast<float, bfloat16_t, kCastB162B32Hi>(odd, raw, m16);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(scale, eAddr + gateBase + row);
            Mul(even, even, scale, all);
            Mul(odd, odd, scale, all);
            StoreNzEvenOdd(dstAddr, row, even, odd, m16, m128, nzStride);
        }
    }
}

// Producer QExp uses a full tile with a 33-block panel stride.
__aicore__ inline void ScaleAllNz32VF(LocalTensor<bfloat16_t> &src, LocalTensor<bfloat16_t> &dst,
                                   LocalTensor<float> &eg, uint32_t gateBase)
{
    constexpr uint32_t nRows = kBt;
    constexpr uint32_t nzStride = kNzBlkStride;
    __ubuf__ bfloat16_t *srcAddr = (__ubuf__ bfloat16_t *)src.GetPhyAddr();
    __ubuf__ bfloat16_t *dstAddr = (__ubuf__ bfloat16_t *)dst.GetPhyAddr();
    __ubuf__ float *eAddr = (__ubuf__ float *)eg.GetPhyAddr();
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
        uint32_t n128 = 128;
        MaskReg m128 = UpdateMask<bfloat16_t>(n128);
        RegTensor<float> even, odd, scale;
        RegTensor<bfloat16_t> raw;
        for (uint16_t row = 0; row < static_cast<uint16_t>(nRows); ++row) {
            LoadAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(raw, srcAddr + row * 16, nzStride, m128);
            Cast<float, bfloat16_t, kCastB162B32>(even, raw, m16);
            Cast<float, bfloat16_t, kCastB162B32Hi>(odd, raw, m16);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(scale, eAddr + gateBase + row);
            Mul(even, even, scale, all);
            Mul(odd, odd, scale, all);
            StoreNzEvenOdd(dstAddr, row, even, odd, m16, m128, nzStride);
        }
    }
}

// L[i,j] = (i>j) ? beta[i] * ratio(i,j) * kkt : 0
// attn[i,j] = (i>=j) ? ratio(i,j) * qk : 0, stored as bf16.
// ratio is exp(i)/exp(j) while every prefix stays in [-80, 80]. Outside that
// range the reciprocal overflows and the product becomes NaN, so the ratio is
// exp(prefix_i - prefix_j) instead. Which: 0 both, 1 L only, 2 attn only.
template <int Which = 0>
__aicore__ inline void GateAttnMul(LocalTensor<float> &eg, LocalTensor<float> &beta, LocalTensor<float> &kkt,
                                   LocalTensor<float> &qk, LocalTensor<float> &lower, LocalTensor<bfloat16_t> &attn)
{
    __ubuf__ float *eAddr = (__ubuf__ float *)eg.GetPhyAddr();
    __ubuf__ float *bAddr = (__ubuf__ float *)beta.GetPhyAddr();
    __ubuf__ float *kktAddr = (__ubuf__ float *)kkt.GetPhyAddr();
    __ubuf__ float *qkAddr = (__ubuf__ float *)qk.GetPhyAddr();
    __ubuf__ float *lAddr = (__ubuf__ float *)lower.GetPhyAddr();
    __ubuf__ bfloat16_t *aAddr = (__ubuf__ bfloat16_t *)attn.GetPhyAddr();
    __VEC_SCOPE__
    {
        MaskReg preg32 = CreateMask<float, MaskPattern::VL32>();
        RegTensor<float> invJ, eI, bI, gate, kk, qq, outL, outA, zero;
        Duplicate(zero, 0.0f, preg32);
        LoadAlign(invJ, eAddr + 32);
        for (uint16_t i = 0; i < static_cast<uint16_t>(kBt); ++i) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(eI, eAddr + static_cast<uint32_t>(i));
            Mul(gate, eI, invJ, preg32);
            if constexpr (Which != 2) {
                uint32_t lowerCount = static_cast<uint32_t>(i);
                MaskReg lowerMask = UpdateMask<float>(lowerCount);
                LoadAlign<float, LoadDist::DIST_BRC_B32>(bI, bAddr + static_cast<uint32_t>(i));
                LoadAlign(kk, kktAddr + static_cast<uint32_t>(i) * kBt);
                Mul(outL, gate, bI, preg32);
                Mul(outL, outL, kk, preg32);
                Select(outL, outL, zero, lowerMask);
                if constexpr (Which == 1) {
                    Muls(outL, outL, -1.0f, preg32);
                }
                StoreAlign(lAddr + static_cast<uint32_t>(i) * kBt, outL, preg32);
            }
            if constexpr (Which != 1) {
                uint32_t attnCount = static_cast<uint32_t>(i) + 1;
                MaskReg attnMask = UpdateMask<float>(attnCount);
                LoadAlign(qq, qkAddr + static_cast<uint32_t>(i) * kBt);
                Mul(outA, gate, qq, preg32);
                Select(outA, outA, zero, attnMask);
                RegTensor<bfloat16_t> outB16;
                Cast<bfloat16_t, float, kCastB322B16>(outB16, outA, preg32);
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(aAddr + static_cast<uint32_t>(i) * kBt, outB16,
                                                                 preg32);
            }
        }
    }
}

template <int Which = 0>
__aicore__ inline void GateAttnDiff(LocalTensor<float> &eg, LocalTensor<float> &beta, LocalTensor<float> &kkt,
                                    LocalTensor<float> &qk, LocalTensor<float> &lower, LocalTensor<bfloat16_t> &attn)
{
    __ubuf__ float *eAddr = (__ubuf__ float *)eg.GetPhyAddr();
    __ubuf__ float *bAddr = (__ubuf__ float *)beta.GetPhyAddr();
    __ubuf__ float *kktAddr = (__ubuf__ float *)kkt.GetPhyAddr();
    __ubuf__ float *qkAddr = (__ubuf__ float *)qk.GetPhyAddr();
    __ubuf__ float *lAddr = (__ubuf__ float *)lower.GetPhyAddr();
    __ubuf__ bfloat16_t *aAddr = (__ubuf__ bfloat16_t *)attn.GetPhyAddr();
    __VEC_SCOPE__
    {
        MaskReg preg32 = CreateMask<float, MaskPattern::VL32>();
        RegTensor<float> prefixJ, prefixI, diff, bI, gate, kk, qq, outL, outA, zero;
        Duplicate(zero, 0.0f, preg32);
        LoadAlign(prefixJ, eAddr + kEgPrefix);
        for (uint16_t i = 0; i < static_cast<uint16_t>(kBt); ++i) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(prefixI, eAddr + kEgPrefix + static_cast<uint32_t>(i));
            Sub(diff, prefixI, prefixJ, preg32);
            uint32_t causalCount = static_cast<uint32_t>(i) + 1U;
            MaskReg causalMask = UpdateMask<float>(causalCount);
            Select(diff, diff, zero, causalMask);
            Exp(gate, diff, preg32);
            if constexpr (Which != 2) {
                uint32_t lowerCount = static_cast<uint32_t>(i);
                MaskReg lowerMask = UpdateMask<float>(lowerCount);
                LoadAlign<float, LoadDist::DIST_BRC_B32>(bI, bAddr + static_cast<uint32_t>(i));
                LoadAlign(kk, kktAddr + static_cast<uint32_t>(i) * kBt);
                Mul(outL, gate, bI, preg32);
                Mul(outL, outL, kk, preg32);
                Select(outL, outL, zero, lowerMask);
                if constexpr (Which == 1) {
                    Muls(outL, outL, -1.0f, preg32);
                }
                StoreAlign(lAddr + static_cast<uint32_t>(i) * kBt, outL, preg32);
            }
            if constexpr (Which != 1) {
                uint32_t attnCount = static_cast<uint32_t>(i) + 1;
                MaskReg attnMask = UpdateMask<float>(attnCount);
                LoadAlign(qq, qkAddr + static_cast<uint32_t>(i) * kBt);
                Mul(outA, gate, qq, preg32);
                Select(outA, outA, zero, attnMask);
                RegTensor<bfloat16_t> outB16;
                Cast<bfloat16_t, float, kCastB322B16>(outB16, outA, preg32);
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(aAddr + static_cast<uint32_t>(i) * kBt, outB16,
                                                                 preg32);
            }
        }
    }
}

template <int Which = 0>
__aicore__ inline void GateAttnVF(LocalTensor<float> &eg, LocalTensor<float> &beta, LocalTensor<float> &kkt,
                                  LocalTensor<float> &qk, LocalTensor<float> &lower, LocalTensor<bfloat16_t> &attn,
                                  bool useDiff)
{
    if (useDiff) {
        GateAttnDiff<Which>(eg, beta, kkt, qk, lower, attn);
    } else {
        GateAttnMul<Which>(eg, beta, kkt, qk, lower, attn);
    }
}

// (I + L) X = I, X written in place at stride kBt. Eight rows live. Earlier
// rows are reloaded. One 32-wide instruction replaces the 16-wide block gemm.
#define GDN32_SOLVE32_XT(dst, rr)                                                                                      \
    LoadAlign<float, LoadDist::DIST_BRC_B32>(coeff, lBase + (b + (rr)) * static_cast<uint32_t>(kBt) + t);              \
    MulAddDst(dst, xt, coeff, preg);
#define GDN32_SOLVE32_LOC(dst, src, rr, cc)                                                                            \
    LoadAlign<float, LoadDist::DIST_BRC_B32>(coeff, lBase + (b + (rr)) * static_cast<uint32_t>(kBt) + b + (cc));       \
    MulAddDst(dst, src, coeff, preg);

__aicore__ inline void Solve32VF(__ubuf__ float *lBase, __ubuf__ float *xAddr, __ubuf__ float *eye)
{
    for (int group = 0; group < 4; ++group) {
        const uint32_t b = static_cast<uint32_t>(group) * 8;
        __VEC_SCOPE__
        {
            uint32_t n32 = 32;
            MaskReg preg = UpdateMask<float>(n32);
            RegTensor<float> y0, y1, y2, y3, y4, y5, y6, y7, coeff, xt;
            LoadAlign(y0, eye + (b + 0) * kBt);
            LoadAlign(y1, eye + (b + 1) * kBt);
            LoadAlign(y2, eye + (b + 2) * kBt);
            LoadAlign(y3, eye + (b + 3) * kBt);
            LoadAlign(y4, eye + (b + 4) * kBt);
            LoadAlign(y5, eye + (b + 5) * kBt);
            LoadAlign(y6, eye + (b + 6) * kBt);
            LoadAlign(y7, eye + (b + 7) * kBt);
            for (uint16_t t = 0; t < static_cast<uint16_t>(b); ++t) {
                LoadAlign(xt, xAddr + static_cast<uint32_t>(t) * kBt);
                GDN32_SOLVE32_XT(y0, 0)
                GDN32_SOLVE32_XT(y1, 1)
                GDN32_SOLVE32_XT(y2, 2)
                GDN32_SOLVE32_XT(y3, 3)
                GDN32_SOLVE32_XT(y4, 4)
                GDN32_SOLVE32_XT(y5, 5)
                GDN32_SOLVE32_XT(y6, 6)
                GDN32_SOLVE32_XT(y7, 7)
            }
            GDN32_SOLVE32_LOC(y1, y0, 1, 0)
            GDN32_SOLVE32_LOC(y2, y0, 2, 0)
            GDN32_SOLVE32_LOC(y2, y1, 2, 1)
            GDN32_SOLVE32_LOC(y3, y0, 3, 0)
            GDN32_SOLVE32_LOC(y3, y1, 3, 1)
            GDN32_SOLVE32_LOC(y3, y2, 3, 2)
            GDN32_SOLVE32_LOC(y4, y0, 4, 0)
            GDN32_SOLVE32_LOC(y4, y1, 4, 1)
            GDN32_SOLVE32_LOC(y4, y2, 4, 2)
            GDN32_SOLVE32_LOC(y4, y3, 4, 3)
            GDN32_SOLVE32_LOC(y5, y0, 5, 0)
            GDN32_SOLVE32_LOC(y5, y1, 5, 1)
            GDN32_SOLVE32_LOC(y5, y2, 5, 2)
            GDN32_SOLVE32_LOC(y5, y3, 5, 3)
            GDN32_SOLVE32_LOC(y5, y4, 5, 4)
            GDN32_SOLVE32_LOC(y6, y0, 6, 0)
            GDN32_SOLVE32_LOC(y6, y1, 6, 1)
            GDN32_SOLVE32_LOC(y6, y2, 6, 2)
            GDN32_SOLVE32_LOC(y6, y3, 6, 3)
            GDN32_SOLVE32_LOC(y6, y4, 6, 4)
            GDN32_SOLVE32_LOC(y6, y5, 6, 5)
            GDN32_SOLVE32_LOC(y7, y0, 7, 0)
            GDN32_SOLVE32_LOC(y7, y1, 7, 1)
            GDN32_SOLVE32_LOC(y7, y2, 7, 2)
            GDN32_SOLVE32_LOC(y7, y3, 7, 3)
            GDN32_SOLVE32_LOC(y7, y4, 7, 4)
            GDN32_SOLVE32_LOC(y7, y5, 7, 5)
            GDN32_SOLVE32_LOC(y7, y6, 7, 6)
            StoreAlign(xAddr + (b + 0) * kBt, y0, preg);
            StoreAlign(xAddr + (b + 1) * kBt, y1, preg);
            StoreAlign(xAddr + (b + 2) * kBt, y2, preg);
            StoreAlign(xAddr + (b + 3) * kBt, y3, preg);
            StoreAlign(xAddr + (b + 4) * kBt, y4, preg);
            StoreAlign(xAddr + (b + 5) * kBt, y5, preg);
            StoreAlign(xAddr + (b + 6) * kBt, y6, preg);
            StoreAlign(xAddr + (b + 7) * kBt, y7, preg);
        }
        PipeBarrier<PIPE_V>();
    }
}
#undef GDN32_SOLVE32_XT
#undef GDN32_SOLVE32_LOC

// Precomputed full gate-ratio matrix used by the chunk64-style Producer.
// Inverse and QKMask consume the same immutable ratio tile in their own phase.
template <bool kUseDiff>
__aicore__ inline void GateRatio32Body(LocalTensor<float> eg, LocalTensor<float> ratio)
{
    __ubuf__ float *eAddr = (__ubuf__ float *)eg.GetPhyAddr();
    __ubuf__ float *rAddr = (__ubuf__ float *)ratio.GetPhyAddr();
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::VL32>();
        RegTensor<float> j, i, value;
        if constexpr (!kUseDiff) {
            LoadAlign(j, eAddr + 32);
        } else {
            LoadAlign(j, eAddr + kEgPrefix);
        }
        for (uint16_t row = 0; row < static_cast<uint16_t>(kBt); ++row) {
            if constexpr (kUseDiff) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(i, eAddr + kEgPrefix + row);
                Sub(value, i, j, all);
                Exp(value, value, all);
            } else {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(i, eAddr + row);
                Mul(value, i, j, all);
            }
            StoreAlign(rAddr + static_cast<uint32_t>(row) * kBt, value, all);
        }
    }
}

__aicore__ inline void GateRatio32VF(LocalTensor<float> eg, LocalTensor<float> ratio, bool useDiff)
{
    if (useDiff) {
        GateRatio32Body<true>(eg, ratio);
    } else {
        GateRatio32Body<false>(eg, ratio);
    }
}

__aicore__ inline void LowerFromRatio32VF(LocalTensor<float> kkt, LocalTensor<float> beta, LocalTensor<float> ratio,
                                          LocalTensor<float> lower)
{
    __ubuf__ float *kAddr = (__ubuf__ float *)kkt.GetPhyAddr();
    __ubuf__ float *bAddr = (__ubuf__ float *)beta.GetPhyAddr();
    __ubuf__ float *rAddr = (__ubuf__ float *)ratio.GetPhyAddr();
    __ubuf__ float *lAddr = (__ubuf__ float *)lower.GetPhyAddr();
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::VL32>();
        RegTensor<float> b, k, r, value, zero;
        Duplicate(zero, 0.0f, all);
        for (uint16_t row = 0; row < static_cast<uint16_t>(kBt); ++row) {
            uint32_t lowerCount = static_cast<uint32_t>(row);
            MaskReg lowerMask = UpdateMask<float>(lowerCount);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(b, bAddr + row);
            LoadAlign(k, kAddr + static_cast<uint32_t>(row) * kBt);
            LoadAlign(r, rAddr + static_cast<uint32_t>(row) * kBt);
            Mul(value, r, b, all);
            Mul(value, value, k, all);
            Select(value, value, zero, lowerMask);
            Muls(value, value, -1.0f, all);
            StoreAlign(lAddr + static_cast<uint32_t>(row) * kBt, value, all);
        }
    }
}

__aicore__ inline void APrimeFromRatio32VF(LocalTensor<float> qk, LocalTensor<float> ratio, LocalTensor<bfloat16_t> out)
{
    __ubuf__ float *qAddr = (__ubuf__ float *)qk.GetPhyAddr();
    __ubuf__ float *rAddr = (__ubuf__ float *)ratio.GetPhyAddr();
    __ubuf__ bfloat16_t *oAddr = (__ubuf__ bfloat16_t *)out.GetPhyAddr();
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::VL32>();
        // Compute a complete row, then scatter the two BF16 blocks directly into NZ.
        MaskReg m32 = CreateMask<uint16_t, MaskPattern::VL32>();
        RegTensor<float> q, r, value, zero;
        RegTensor<bfloat16_t> packed, values, unused;
        Duplicate(zero, 0.0f, all);
        for (uint16_t row = 0; row < kBt; ++row) {
            LoadAlign(q, qAddr + static_cast<uint32_t>(row) * kBt);
            LoadAlign(r, rAddr + static_cast<uint32_t>(row) * kBt);
            Mul(value, q, r, all);
            uint32_t count = static_cast<uint32_t>(row) + 1U;
            MaskReg valid = UpdateMask<float>(count);
            Select(value, value, zero, valid);
            Cast<bfloat16_t, float, kCastB322B16>(packed, value, all);
            DeInterleave(values, unused, packed, packed);
            StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
                oAddr + static_cast<uint32_t>(row) * 16U, values, kBt, m32);
        }
    }
}

// (I+L)^{-1}. GateAttn Which=1 already stored -L, so the solve's add is the
// triangular subtraction. L is left negated: the next GateAttn overwrites it,
// and the attn pass does not read it.
__aicore__ inline void InvertAVF(LocalTensor<float> lower, LocalTensor<float> a, LocalTensor<bfloat16_t> aBf,
                                 LocalTensor<float> eye)
{
    __ubuf__ float *lAddr = (__ubuf__ float *)lower.GetPhyAddr();
    __ubuf__ float *aAddr = (__ubuf__ float *)a.GetPhyAddr();
    __ubuf__ float *eyeAddr = (__ubuf__ float *)eye.GetPhyAddr();
    // Solve16Live matches the digits but the 64-wide vlds made the vector pipe
    // slower (vec 6.3 -> 11). Solve32 stays the fast path.
    Solve32VF(lAddr, aAddr, eyeAddr);
    Cast(aBf, a, RoundMode::CAST_RINT, kBt * kBt);
}

// chunk64 StoreBf16Nz64: cast the 64 FP32 lanes, pack BF16, then write one
// logical row into the padded half-row NZ image. No pipe synchronization here.
__aicore__ inline void StoreBf16Nz64(__ubuf__ bfloat16_t *nz, uint32_t row, RegTensor<float> &src, MaskReg all,
                                     MaskReg m64, uint32_t stride)
{
    RegTensor<bfloat16_t> packed, values, unused;
    Cast<bfloat16_t, float, kCastB322B16>(packed, src, all);
    DeInterleave(values, unused, packed, packed);
    StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(nz + row * 16, values, stride, m64);
}

// chunk64 PrepareRightDecay + DecayVF, specialized to the chunk32 EG layout.
// Consumer gate slot: eg holds the Q and K scales in consecutive 32-row
// vectors. Vb uses betaOut and both VNew panels reuse g after the scan.
template <bool ScaleByTwo, bool kQuant = false>
__aicore__ inline void ConsumerGateVF(LocalTensor<float> &g, LocalTensor<float> &eg,
                                       LocalTensor<bfloat16_t> &beta, LocalTensor<float> &betaOut,
                                       LocalTensor<uint32_t> &shiftIdx, uint32_t rows)
{
    auto *gAddr = reinterpret_cast<__ubuf__ float *>(g.GetPhyAddr());
    auto *egAddr = reinterpret_cast<__ubuf__ float *>(eg.GetPhyAddr());
    auto *betaAddr = reinterpret_cast<__ubuf__ bfloat16_t *>(beta.GetPhyAddr());
    auto *beAddr = reinterpret_cast<__ubuf__ float *>(betaOut.GetPhyAddr());
    auto *shAddr = reinterpret_cast<__ubuf__ uint32_t *>(shiftIdx.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg lanes = CreateMask<float, MaskPattern::VL32>();
        RegTensor<float> be, prefix, energy, kScale;
        BetaSigmoidReg<ScaleByTwo>(be, betaAddr, lanes);
        ScanGateReg(prefix, gAddr, shAddr, lanes);
        Exp(energy, prefix, lanes);
        Mul(kScale, energy, be, lanes);
        Muls(kScale, kScale, -1.0f, lanes);
        StoreAlign(beAddr, be, lanes);
        StoreAlign(egAddr, energy, lanes);
        StoreAlign(egAddr + kBt, kScale, lanes);

        // Preserve the valid-row range test, excluding padded scan lanes.
        MaskReg valid = UpdateMask<float>(rows);
        RegTensor<float> minVal, maxVal, lo, hi, span;
        Reduce<Reg::ReduceType::MIN>(minVal, prefix, valid);
        Reduce<Reg::ReduceType::MAX>(maxVal, prefix, valid);
        RegTensor<uint32_t> index;
        Duplicate(index, 0U, lanes);
        Gather(lo, minVal, index);
        Gather(hi, maxVal, index);
        Sub(span, hi, lo, lanes);
        MaskReg loOk, hiOk, spanOk, rangeOk, safe;
        CompareScalar<float, CMPMODE::GE>(loOk, lo, -kPrefixSafe, lanes);
        CompareScalar<float, CMPMODE::LE>(hiOk, hi, kPrefixSafe, lanes);
        CompareScalar<float, CMPMODE::LE>(spanOk, span, kPrefixSafe, lanes);
        And(rangeOk, loOk, hiOk, lanes);
        And(safe, rangeOk, spanOk, lanes);

        // VNew uses the padded scan endpoint. StateAdd reads energy[rows-1].
        RegTensor<float> last, diff, one, inverse, ratio;
        Duplicate(index, static_cast<uint32_t>(kBt - 1), lanes);
        Gather(last, prefix, index);
        Sub(diff, last, prefix, lanes);
        Exp(diff, diff, lanes);
        Duplicate(one, 1.0f, lanes);
        Div(inverse, one, energy, lanes);
        Gather(last, energy, index);
        Mul(ratio, last, inverse, lanes);
        Select(ratio, ratio, diff, safe);
        StoreAlign(gAddr, ratio, lanes);
        if constexpr (kQuant) {
            // Pack 32 positive scales as low FP32 words in a uint64 table.
            // Bias the 13 low bits by half a step before conversion.
            RegTensor<float> high;
            Duplicate(high, 0.f, lanes);
            RegTensor<uint32_t> offset;
            Duplicate(offset, static_cast<uint32_t>(1U << 12), lanes);
            Add((RegTensor<uint32_t> &)ratio, (RegTensor<uint32_t> &)ratio, offset, lanes);
            MaskReg packedMask = CreateMask<float, MaskPattern::ALL>();
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(egAddr + 128, ratio, high, packedMask);
        }
    }
}

// chunk64 Right64NzVF, adapted to 16 ND rows per AIV and two 64-column panels.
// U is indexed by the AIV-local row 0..15; only decay uses the global row.
__aicore__ inline void Right32NzVF(LocalTensor<float> &u, LocalTensor<bfloat16_t> &right, LocalTensor<float> &decay,
                                   uint32_t firstRow, uint32_t col0)
{
    __ubuf__ float *uAddr = reinterpret_cast<__ubuf__ float *>(u.GetPhyAddr());
    __ubuf__ bfloat16_t *rAddr = reinterpret_cast<__ubuf__ bfloat16_t *>(right.GetPhyAddr());
    __ubuf__ float *dAddr = reinterpret_cast<__ubuf__ float *>(decay.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        uint32_t n64 = 64;
        MaskReg m64 = UpdateMask<bfloat16_t>(n64);
        const uint32_t panel0 = (col0 / 16U) * (16U * static_cast<uint32_t>(kHalfNzBlkStride));
        RegTensor<float> u0, scale;
        for (uint16_t row = 0; row < 16; ++row) {
            LoadAlign(u0, uAddr + static_cast<uint32_t>(row) * kDim + col0);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(scale, dAddr + firstRow + row);
            Mul(u0, u0, scale, all);
            StoreBf16Nz64(rAddr + panel0, row, u0, all, m64, static_cast<uint32_t>(kHalfNzBlkStride));
        }
    }
}

// Pack even and odd lanes independently of the UB store.
__aicore__ inline void PackState128(RegTensor<bfloat16_t> &packed, RegTensor<float> &even,
                                    RegTensor<float> &odd, MaskReg &m16)
{
    RegTensor<bfloat16_t> hi;
    Cast<bfloat16_t, float, kCastB322B16>(packed, even, m16);
    Cast<bfloat16_t, float, kCastB322B16Hi>(hi, odd, m16);
    Or((RegTensor<uint16_t> &)packed, (RegTensor<uint16_t> &)packed, (RegTensor<uint16_t> &)hi, m16);
}

// One 64-column half per D-ready event. The next chunk needs both images,
// whereas the last chunk only needs the requested final-state precision.
enum class StateWrite { Both, Fp32, Bf16 };

template <StateWrite kWrite>
__aicore__ inline void SaxpyStateVF(LocalTensor<float> state, LocalTensor<bfloat16_t> stateB,
                                    LocalTensor<float> d, LocalTensor<float> decay, uint16_t i0)
{
    __ubuf__ float *sAddr = (__ubuf__ float *)state.GetPhyAddr();
    __ubuf__ bfloat16_t *bAddr = (__ubuf__ bfloat16_t *)stateB.GetPhyAddr();
    __ubuf__ float *dAddr = (__ubuf__ float *)d.GetPhyAddr();
    __ubuf__ float *decayAddr = reinterpret_cast<__ubuf__ float *>(decay.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg preg = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> dec;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dec, decayAddr);
        for (uint16_t i = 0; i < 8; ++i) {
            const uint32_t off = (static_cast<uint32_t>(i0) + i) * 512;
            RegTensor<float> e0, o0, e1, o1, e2, o2, e3, o3, f, g;
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(e0, o0, sAddr + off);
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(e1, o1, sAddr + off + 128);
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(e2, o2, sAddr + off + 256);
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(e3, o3, sAddr + off + 384);
            Mul(e0, e0, dec, preg);
            Mul(o0, o0, dec, preg);
            Mul(e1, e1, dec, preg);
            Mul(o1, o1, dec, preg);
            Mul(e2, e2, dec, preg);
            Mul(o2, o2, dec, preg);
            Mul(e3, e3, dec, preg);
            Mul(o3, o3, dec, preg);
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(f, g, dAddr + off);
            Add(e0, e0, f, preg);
            Add(o0, o0, g, preg);
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(f, g, dAddr + off + 128);
            Add(e1, e1, f, preg);
            Add(o1, o1, g, preg);
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(f, g, dAddr + off + 256);
            Add(e2, e2, f, preg);
            Add(o2, o2, g, preg);
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(f, g, dAddr + off + 384);
            Add(e3, e3, f, preg);
            Add(o3, o3, g, preg);
            // Keep each destination contiguous across the four independent 128-element blocks.
            if constexpr (kWrite != StateWrite::Bf16) {
                StoreAlign<float, StoreDist::DIST_INTLV_B32>(sAddr + off, e0, o0, preg);
                StoreAlign<float, StoreDist::DIST_INTLV_B32>(sAddr + off + 128, e1, o1, preg);
                StoreAlign<float, StoreDist::DIST_INTLV_B32>(sAddr + off + 256, e2, o2, preg);
                StoreAlign<float, StoreDist::DIST_INTLV_B32>(sAddr + off + 384, e3, o3, preg);
            }
            if constexpr (kWrite != StateWrite::Fp32) {
                MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
                RegTensor<bfloat16_t> b0, b1, b2, b3;
                PackState128(b0, e0, o0, m16);
                PackState128(b1, e1, o1, m16);
                PackState128(b2, e2, o2, m16);
                PackState128(b3, e3, o3, m16);
                StoreAlign(bAddr + off, b0, m16);
                StoreAlign(bAddr + off + 128, b1, m16);
                StoreAlign(bAddr + off + 256, b2, m16);
                StoreAlign(bAddr + off + 384, b3, m16);
            }
        }
    }
}

__aicore__ inline void UpdateStateHalf(LocalTensor<float> state, LocalTensor<bfloat16_t> stateB,
                                       LocalTensor<float> d, LocalTensor<float> decay, uint16_t i0, bool hasNext, bool finalFp32)
{
    if (hasNext) {
        SaxpyStateVF<StateWrite::Both>(state, stateB, d, decay, i0);
    } else if (finalFp32) {
        SaxpyStateVF<StateWrite::Fp32>(state, stateB, d, decay, i0);
    } else {
        SaxpyStateVF<StateWrite::Bf16>(state, stateB, d, decay, i0);
    }
}

// [64, 128] ND <-> 8 contiguous [64, 16] panels. Used at the head and the tail
// only; the per-chunk state stays in panels.
__aicore__ inline void NdToPanels(LocalTensor<bfloat16_t> nz, LocalTensor<bfloat16_t> nd)
{
    __ubuf__ bfloat16_t *nAddr = (__ubuf__ bfloat16_t *)nd.GetPhyAddr();
    __ubuf__ bfloat16_t *zAddr = (__ubuf__ bfloat16_t *)nz.GetPhyAddr();
    __VEC_SCOPE__
    {
        uint32_t n128 = 128;
        MaskReg m128 = UpdateMask<bfloat16_t>(n128);
        for (uint16_t r = 0; r < 64; ++r) {
            RegTensor<bfloat16_t> row;
            LoadAlign(row, nAddr + static_cast<uint32_t>(r) * kDim);
            StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(zAddr + static_cast<uint32_t>(r) * 16, row, 64, m128);
        }
    }
}

// Contiguous [64, 128] copy. Keeps the NZ panel layout; the GM store applies
// the ND stride. Much less address work than a DATA_BLOCK_COPY transpose.
__aicore__ inline void CopyStateTile(LocalTensor<bfloat16_t> dst, LocalTensor<bfloat16_t> src)
{
    __ubuf__ bfloat16_t *dAddr = (__ubuf__ bfloat16_t *)dst.GetPhyAddr();
    __ubuf__ bfloat16_t *sAddr = (__ubuf__ bfloat16_t *)src.GetPhyAddr();
    __VEC_SCOPE__
    {
        uint32_t n128 = 128;
        MaskReg m128 = UpdateMask<bfloat16_t>(n128);
        for (uint16_t i = 0; i < 64; ++i) {
            RegTensor<bfloat16_t> v;
            const uint32_t off = static_cast<uint32_t>(i) * 128U;
            LoadAlign(v, sAddr + off);
            StoreAlign(dAddr + off, v, m128);
        }
    }
}

// Same [64, 128] panel-to-ND as PanelsToNd, four rows in flight so the h
// export does not pay a scalar round-trip per row.
__aicore__ inline void PanelsToNdH(LocalTensor<bfloat16_t> nd, LocalTensor<bfloat16_t> nz)
{
    __ubuf__ bfloat16_t *nAddr = (__ubuf__ bfloat16_t *)nd.GetPhyAddr();
    __ubuf__ bfloat16_t *zAddr = (__ubuf__ bfloat16_t *)nz.GetPhyAddr();
    __VEC_SCOPE__
    {
        uint32_t n128 = 128;
        MaskReg m128 = UpdateMask<bfloat16_t>(n128);
        for (uint16_t r = 0; r < 16; ++r) {
            const uint32_t row = static_cast<uint32_t>(r) * 4U;
            RegTensor<bfloat16_t> a, b, c, d;
            LoadAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(a, zAddr + (row + 0U) * 16U, 64, m128);
            LoadAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(b, zAddr + (row + 1U) * 16U, 64, m128);
            LoadAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(c, zAddr + (row + 2U) * 16U, 64, m128);
            LoadAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(d, zAddr + (row + 3U) * 16U, 64, m128);
            StoreAlign(nAddr + (row + 0U) * static_cast<uint32_t>(kDim), a, m128);
            StoreAlign(nAddr + (row + 1U) * static_cast<uint32_t>(kDim), b, m128);
            StoreAlign(nAddr + (row + 2U) * static_cast<uint32_t>(kDim), c, m128);
            StoreAlign(nAddr + (row + 3U) * static_cast<uint32_t>(kDim), d, m128);
        }
    }
}

__aicore__ inline void PanelsToNd(LocalTensor<bfloat16_t> nd, LocalTensor<bfloat16_t> nz)
{
    __ubuf__ bfloat16_t *nAddr = (__ubuf__ bfloat16_t *)nd.GetPhyAddr();
    __ubuf__ bfloat16_t *zAddr = (__ubuf__ bfloat16_t *)nz.GetPhyAddr();
    __VEC_SCOPE__
    {
        uint32_t n128 = 128;
        MaskReg m128 = UpdateMask<bfloat16_t>(n128);
        for (uint16_t r = 0; r < 64; ++r) {
            RegTensor<bfloat16_t> row;
            LoadAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(row, zAddr + static_cast<uint32_t>(r) * 16, 64, m128);
            StoreAlign(nAddr + static_cast<uint32_t>(r) * kDim, row, m128);
        }
    }
}

// [64, 128] FP32 ND <-> 8 contiguous [64, 16] panels. A float register is 64
// lanes, so each 16-wide panel row is masked. The last row of the last panel
// loads 48 floats past the tile; both callers place that read inside UB.
__aicore__ inline void NdFp32ToPanels(LocalTensor<float> nz, LocalTensor<float> nd)
{
    __ubuf__ float *nAddr = (__ubuf__ float *)nd.GetPhyAddr();
    __ubuf__ float *zAddr = (__ubuf__ float *)nz.GetPhyAddr();
    __VEC_SCOPE__
    {
        uint32_t n16 = 16;
        MaskReg m16 = UpdateMask<float>(n16);
        for (uint16_t r = 0; r < 64; ++r) {
            for (uint16_t p = 0; p < 8; ++p) {
                RegTensor<float> v;
                const uint32_t src =
                    static_cast<uint32_t>(r) * static_cast<uint32_t>(kDim) + static_cast<uint32_t>(p) * 16;
                const uint32_t dst = static_cast<uint32_t>(p) * (64 * 16) + static_cast<uint32_t>(r) * 16;
                LoadAlign(v, nAddr + src);
                StoreAlign(zAddr + dst, v, m16);
            }
        }
    }
}

__aicore__ inline void PanelsFp32ToNd(LocalTensor<float> nd, LocalTensor<float> nz)
{
    __ubuf__ float *nAddr = (__ubuf__ float *)nd.GetPhyAddr();
    __ubuf__ float *zAddr = (__ubuf__ float *)nz.GetPhyAddr();
    __VEC_SCOPE__
    {
        uint32_t n16 = 16;
        MaskReg m16 = UpdateMask<float>(n16);
        for (uint16_t r = 0; r < 64; ++r) {
            for (uint16_t p = 0; p < 8; ++p) {
                RegTensor<float> v;
                const uint32_t src = static_cast<uint32_t>(p) * (64 * 16) + static_cast<uint32_t>(r) * 16;
                const uint32_t dst =
                    static_cast<uint32_t>(r) * static_cast<uint32_t>(kDim) + static_cast<uint32_t>(p) * 16;
                LoadAlign(v, zAddr + src);
                StoreAlign(nAddr + dst, v, m16);
            }
        }
    }
}

// exp, reciprocal, raw prefix and the unsafe-lane count. v_new reads this
// snapshot, because PublishK reuses ubEg_ on the same vector pipe.
__aicore__ inline void Copy64(LocalTensor<float> dst, LocalTensor<float> src)
{
    __ubuf__ float *sAddr = (__ubuf__ float *)src.GetPhyAddr();
    __ubuf__ float *dAddr = (__ubuf__ float *)dst.GetPhyAddr();
    __VEC_SCOPE__
    {
        MaskReg preg = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> v0, v1;
        LoadAlign(v0, sAddr);
        LoadAlign(v1, sAddr + 64);
        StoreAlign(dAddr, v0, preg);
        StoreAlign(dAddr + 64, v1, preg);
    }
}

} // namespace GdnFwd32::Sparse

#endif // CHUNK_GATED_DELTA_RULE_FWD_CHUNK_32_VECTOR_H
