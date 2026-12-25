/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 *
 * Vector and data movement primitives for both chunk32 schedules.
 */
#ifndef CHUNK_GATED_DELTA_RULE_FWD_CHUNK_32_VECTOR_H
#define CHUNK_GATED_DELTA_RULE_FWD_CHUNK_32_VECTOR_H

#include <type_traits>
#include "../gdn_common.h"

namespace GdnFwd32 {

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

__aicore__ inline void LoadEvenOdd(__ubuf__ bfloat16_t *src, RegTensor<float> &even, RegTensor<float> &odd,
                                   MaskReg &m16)
{
    RegTensor<bfloat16_t> raw;
    LoadAlign(raw, src);
    Cast<float, bfloat16_t, kCastB162B32>(even, raw, m16);
    Cast<float, bfloat16_t, kCastB162B32Hi>(odd, raw, m16);
}

// Read one logical row of the padded 32x128 NZ representation. The bank pad
// uses the same stride as StoreNzEvenOdd and is not part of the logical row.
__aicore__ inline void LoadNz32EvenOdd(__ubuf__ bfloat16_t *nz, uint32_t row, RegTensor<float> &even,
                                       RegTensor<float> &odd, MaskReg &m16, MaskReg &m128,
                                       uint32_t stride = kNzBlkStride)
{
    RegTensor<bfloat16_t> raw;
    LoadAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(raw, nz + row * 16, stride, m128);
    Cast<float, bfloat16_t, kCastB162B32>(even, raw, m16);
    Cast<float, bfloat16_t, kCastB162B32Hi>(odd, raw, m16);
}

__aicore__ inline void LoadCastBf16(__ubuf__ bfloat16_t *src, RegTensor<float> &dst, MaskReg &mask)
{
    RegTensor<bfloat16_t> xB16;
    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xB16, src);
    Cast<float, bfloat16_t, kCastB162B32>(dst, xB16, mask);
}

__aicore__ inline void StoreCastBf16(__ubuf__ bfloat16_t *dst, RegTensor<float> &src, MaskReg &mask)
{
    RegTensor<bfloat16_t> yB16;
    Cast<bfloat16_t, float, kCastB322B16>(yB16, src, mask);
    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst, yB16, mask);
}

// Sum of squares for rows [2*base, 2*base+2). Means land in m0/m1 with eps
// already added. The next pair's loads sit between Sqrt and Div so the sqrt
// latency is covered by useful work instead of a stall per row.
#define GDN32_L2_SUM_SQUARES(ee0, oo0, ee1, oo1, m0, m1)                                                               \
    Mul(s0, ee0, ee0, pregAll);                                                                                        \
    Mul(s1, oo0, oo0, pregAll);                                                                                        \
    Add(s0, s0, s1, pregAll);                                                                                          \
    Mul(s1, ee1, ee1, pregAll);                                                                                        \
    Mul(brc0, oo1, oo1, pregAll);                                                                                      \
    Add(s1, s1, brc0, pregAll);                                                                                        \
    Reduce<AscendC::Reg::ReduceType::SUM>(m0, s0, pregAll);                                                           \
    Reduce<AscendC::Reg::ReduceType::SUM>(m1, s1, pregAll);                                                           \
    Adds(m0, m0, kEps, pregMerge);                                                                                    \
    Adds(m1, m1, kEps, pregMerge);

#define GDN32_L2_REDUCE(addr, base, ee0, oo0, ee1, oo1, m0, m1)                                                        \
    LoadEvenOdd((addr) + static_cast<uint32_t>(base) * kPair, ee0, oo0, m16);                                         \
    LoadEvenOdd((addr) + static_cast<uint32_t>(base) * kPair + kRow, ee1, oo1, m16);                                  \
    GDN32_L2_SUM_SQUARES(ee0, oo0, ee1, oo1, m0, m1)

// The sparse Producer reuses one BF16 register for both rows.
#define GDN32_L2_REDUCE_SPARSE(addr, base, ee0, oo0, ee1, oo1, m0, m1)                                                 \
    LoadAlign(raw, (addr) + static_cast<uint32_t>(base) * kPair);                                                      \
    Cast<float, bfloat16_t, kCastB162B32>(ee0, raw, m16);                                                              \
    Cast<float, bfloat16_t, kCastB162B32Hi>(oo0, raw, m16);                                                            \
    LoadAlign(raw, (addr) + static_cast<uint32_t>(base) * kPair + kRow);                                               \
    Cast<float, bfloat16_t, kCastB162B32>(ee1, raw, m16);                                                              \
    Cast<float, bfloat16_t, kCastB162B32Hi>(oo1, raw, m16);                                                            \
    GDN32_L2_SUM_SQUARES(ee0, oo0, ee1, oo1, m0, m1)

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
#define GDN32_L2_ROWS(xAddr, nzAddr, reducePair)                                                                       \
    {                                                                                                                  \
        RegTensor<float> e0, o0, e1, o1, e2, o2, e3, o3, s0, s1, mean0, mean1, mean2, mean3, r0, r1, brc0, brc1;      \
        reducePair(xAddr, 0, e0, o0, e1, o1, mean0, mean1)                                                             \
        for (uint16_t i = 0; i < nEven - 1; ++i) {                                                                     \
            Sqrt(mean0, mean0, pregMerge);                                                                             \
            Sqrt(mean1, mean1, pregMerge);                                                                             \
            reducePair(xAddr, i + 1, e2, o2, e3, o3, mean2, mean3)                                                     \
            GDN32_L2_APPLY(e0, o0, e1, o1, mean0, mean1)                                                               \
            StoreNzEvenOdd(nzAddr, static_cast<uint32_t>(i) * 2, e0, o0, m16, m128);                                  \
            StoreNzEvenOdd(nzAddr, static_cast<uint32_t>(i) * 2 + 1, e1, o1, m16, m128);                              \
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
            StoreNzEvenOdd(nzAddr, static_cast<uint32_t>(i) * 2, e0, o0, m16, m128);                                  \
            StoreNzEvenOdd(nzAddr, static_cast<uint32_t>(i) * 2 + 1, e1, o1, m16, m128);                              \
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
        RegTensor<float> g0, g1, be0, be1, sc0, sc1;                                                                  \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g0, eAddr + i * 2);                                                  \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g1, eAddr + i * 2 + 1);                                              \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(be0, bAddr + i * 2);                                                 \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(be1, bAddr + i * 2 + 1);                                             \
        Mul(sc0, be0, g0, pregAll);                                                                                   \
        Mul(sc1, be1, g1, pregAll);                                                                                   \
        Muls(sc0, sc0, -1.0f, pregAll);                                                                               \
        Muls(sc1, sc1, -1.0f, pregAll);                                                                               \
        Mul(e0, e0, sc0, pregAll);                                                                                    \
        Mul(o0, o0, sc0, pregAll);                                                                                    \
        Mul(e1, e1, sc1, pregAll);                                                                                    \
        Mul(o1, o1, sc1, pregAll);                                                                                    \
        StoreNzEvenOdd(kbgAddr, static_cast<uint32_t>(i) * 2, e0, o0, m16, m128);                                     \
        StoreNzEvenOdd(kbgAddr, static_cast<uint32_t>(i) * 2 + 1, e1, o1, m16, m128);                                 \
    }
        GDN32_L2_ROWS(kAddr, kNzAddr, GDN32_L2_REDUCE)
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
        RegTensor<float> g0, g1;                                                                                      \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g0, eAddr + i * 2);                                                  \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g1, eAddr + i * 2 + 1);                                              \
        Mul(e0, e0, g0, pregAll);                                                                                     \
        Mul(o0, o0, g0, pregAll);                                                                                     \
        Mul(e1, e1, g1, pregAll);                                                                                     \
        Mul(o1, o1, g1, pregAll);                                                                                     \
        StoreNzEvenOdd(qeAddr, static_cast<uint32_t>(i) * 2, e0, o0, m16, m128);                                      \
        StoreNzEvenOdd(qeAddr, static_cast<uint32_t>(i) * 2 + 1, e1, o1, m16, m128);                                  \
    }
        GDN32_L2_ROWS(qAddr, qNzAddr, GDN32_L2_REDUCE)
#undef GDN32_L2_TAIL
    }
}

__aicore__ inline void L2NormNzVFSparse(LocalTensor<bfloat16_t> &x, LocalTensor<bfloat16_t> &xNz)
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
        RegTensor<bfloat16_t> raw;
        GDN32_L2_ROWS(xAddr, nzAddr, GDN32_L2_REDUCE_SPARSE)
#undef GDN32_L2_TAIL
    }
}

// Same math as the inference VFs. Also writes the ND hat back over the raw
// row and the per-row rstd (1/sqrt(sum of squares + eps)).
#undef GDN32_L2_ND
#define GDN32_L2_ND                                                                                                    \
    StoreNdFromEvenOdd(ndAddr, static_cast<uint32_t>(i) * 2, e0, o0, m16, m128);                                      \
    StoreNdFromEvenOdd(ndAddr, static_cast<uint32_t>(i) * 2 + 1, e1, o1, m16, m128);                                  \
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr + static_cast<uint32_t>(i) * 2, r0, pregMerge);    \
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
        RegTensor<float> g0, g1, be0, be1, sc0, sc1;                                                                  \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g0, eAddr + i * 2);                                                  \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g1, eAddr + i * 2 + 1);                                              \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(be0, bAddr + i * 2);                                                 \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(be1, bAddr + i * 2 + 1);                                             \
        Mul(sc0, be0, g0, pregAll);                                                                                   \
        Mul(sc1, be1, g1, pregAll);                                                                                   \
        Muls(sc0, sc0, -1.0f, pregAll);                                                                               \
        Muls(sc1, sc1, -1.0f, pregAll);                                                                               \
        Mul(e0, e0, sc0, pregAll);                                                                                    \
        Mul(o0, o0, sc0, pregAll);                                                                                    \
        Mul(e1, e1, sc1, pregAll);                                                                                    \
        Mul(o1, o1, sc1, pregAll);                                                                                    \
        StoreNzEvenOdd(kbgAddr, static_cast<uint32_t>(i) * 2, e0, o0, m16, m128);                                     \
        StoreNzEvenOdd(kbgAddr, static_cast<uint32_t>(i) * 2 + 1, e1, o1, m16, m128);                                 \
    }
        GDN32_L2_ROWS(kAddr, kNzAddr, GDN32_L2_REDUCE)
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
        RegTensor<float> g0, g1;                                                                                      \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g0, eAddr + i * 2);                                                  \
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g1, eAddr + i * 2 + 1);                                              \
        Mul(e0, e0, g0, pregAll);                                                                                     \
        Mul(o0, o0, g0, pregAll);                                                                                     \
        Mul(e1, e1, g1, pregAll);                                                                                     \
        Mul(o1, o1, g1, pregAll);                                                                                     \
        StoreNzEvenOdd(qeAddr, static_cast<uint32_t>(i) * 2, e0, o0, m16, m128);                                      \
        StoreNzEvenOdd(qeAddr, static_cast<uint32_t>(i) * 2 + 1, e1, o1, m16, m128);                                  \
    }
        GDN32_L2_ROWS(qAddr, qNzAddr, GDN32_L2_REDUCE)
#undef GDN32_L2_TAIL
    }
}

__aicore__ inline void L2NormNzExportVFSparse(LocalTensor<bfloat16_t> &x, LocalTensor<bfloat16_t> &xNz,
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
        RegTensor<bfloat16_t> raw;
        GDN32_L2_ROWS(xAddr, nzAddr, GDN32_L2_REDUCE_SPARSE)
#undef GDN32_L2_TAIL
    }
}
#undef GDN32_L2_ND
#undef GDN32_L2_ROWS
#undef GDN32_L2_APPLY
#undef GDN32_L2_REDUCE
#undef GDN32_L2_REDUCE_SPARSE
#undef GDN32_L2_SUM_SQUARES

template <bool ScaleByTwo>
__aicore__ inline void BetaSigmoidVF(LocalTensor<bfloat16_t> &beta, LocalTensor<float> &betaOut)
{
    __ubuf__ bfloat16_t *src = (__ubuf__ bfloat16_t *)beta.GetPhyAddr();
    __ubuf__ float *dst = (__ubuf__ float *)betaOut.GetPhyAddr();
    __VEC_SCOPE__
    {
        uint32_t n = static_cast<uint32_t>(kBt);
        MaskReg preg = UpdateMask<float>(n);
        RegTensor<float> x, e, one, den;
        LoadCastBf16(src, x, preg);
        Muls(x, x, -1.0f, preg);
        Exp(e, x, preg);
        Duplicate(one, 1.0f, preg);
        Add(den, one, e, preg);
        Div(x, one, den, preg);
        if constexpr (ScaleByTwo) {
            Muls(x, x, 2.0f, preg);
        }
        StoreAlign(dst, x, preg);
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
// eg[96] is the count of lanes outside [-80, 80]. Zero keeps the multiply
// exp(i) * (1/exp(j)). A nonzero count uses exp(prefix_i - prefix_j).
// kKeepG writes the natural prefix back to g only when g_cumsum is exported.
constexpr float kPrefixSafe = 80.0f;
constexpr uint32_t kEgPrefix = 64;
constexpr uint32_t kEgUnsafe = 96;

template <bool kKeepG>
__aicore__ inline void CumsumExp2VF(LocalTensor<float> &g, LocalTensor<float> &eg,
                                    LocalTensor<uint32_t> &shiftIdx)
{
    __ubuf__ float *gAddr = (__ubuf__ float *)g.GetPhyAddr();
    __ubuf__ float *egAddr = (__ubuf__ float *)eg.GetPhyAddr();
    __ubuf__ uint32_t *shAddr = (__ubuf__ uint32_t *)shiftIdx.GetPhyAddr();
    __VEC_SCOPE__
    {
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> v, zero, shifted;
        RegTensor<uint32_t> ix;
        Duplicate(zero, 0.0f, pregAll);
        LoadAlign(v, gAddr);
        uint32_t n = static_cast<uint32_t>(kBt);
        MaskReg pregN = UpdateMask<float>(n);
        Select(v, v, zero, pregN);
        for (uint16_t s = 0; s < 5; ++s) {
            LoadAlign(ix, shAddr + static_cast<uint32_t>(s) * 64);
            Gather(shifted, v, ix);
            uint32_t cLo = 1U << s;
            uint32_t cHi = static_cast<uint32_t>(kBt);
            MaskReg pregLo = UpdateMask<float>(cLo);
            MaskReg pregHi = UpdateMask<float>(cHi);
            MaskReg pregRange;
            Xor(pregRange, pregHi, pregLo, pregAll);
            Add<float, MaskMergeMode::MERGING>(v, v, shifted, pregRange);
        }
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
    }
}

// Each AIV owns half of the output tile. Multiply in FP32 and round once.
__aicore__ inline void ScaleOutputVF(LocalTensor<float> &src, LocalTensor<bfloat16_t> &dst, float scale)
{
    auto *input = reinterpret_cast<__ubuf__ float *>(src.GetPhyAddr());
    auto *output = reinterpret_cast<__ubuf__ bfloat16_t *>(dst.GetPhyAddr());
    constexpr uint16_t passes = (kBt / 2 * kDim) / (4 * kVl);
    __VEC_SCOPE__
    {
        MaskReg mask = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> x0, x1, x2, x3;
        for (uint16_t i = 0; i < passes; ++i) {
            uint32_t base = i * 4 * kVl;
            LoadAlign(x0, input + base);
            LoadAlign(x1, input + base + kVl);
            LoadAlign(x2, input + base + 2 * kVl);
            LoadAlign(x3, input + base + 3 * kVl);
            Muls(x0, x0, scale, mask);
            Muls(x1, x1, scale, mask);
            Muls(x2, x2, scale, mask);
            Muls(x3, x3, scale, mask);
            StoreCastBf16(output + base, x0, mask);
            StoreCastBf16(output + base + kVl, x1, mask);
            StoreCastBf16(output + base + 2 * kVl, x2, mask);
            StoreCastBf16(output + base + 3 * kVl, x3, mask);
        }
    }
}

// y[r,:] = x[r,:] * scale[r], written as tight NZ. Two rows per iteration.
__aicore__ inline void ScaleRowsVF(LocalTensor<bfloat16_t> &x, LocalTensor<float> &scale,
                                   __ubuf__ bfloat16_t *nz, uint32_t gateBase = 0,
                                   uint32_t nRows = kBt, uint32_t nzStride = kNzBlkStride)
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
        for (uint16_t p = 0; p < nPair; ++p) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(s0, sAddr + gateBase + p * 2);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(s1, sAddr + gateBase + p * 2 + 1);
            LoadEvenOdd(xAddr + p * kPairElems, a0, b0, m16);
            LoadEvenOdd(xAddr + p * kPairElems + kRow, a1, b1, m16);
            Mul(a0, a0, s0, pregAll);
            Mul(b0, b0, s0, pregAll);
            Mul(a1, a1, s1, pregAll);
            Mul(b1, b1, s1, pregAll);
            StoreNzEvenOdd(nz, static_cast<uint32_t>(p) * 2, a0, b0, m16, m128, nzStride);
            StoreNzEvenOdd(nz, static_cast<uint32_t>(p) * 2 + 1, a1, b1, m16, m128, nzStride);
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
                StoreCastBf16(aAddr + static_cast<uint32_t>(i) * kBt, outA, preg32);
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
                StoreCastBf16(aAddr + static_cast<uint32_t>(i) * kBt, outA, preg32);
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
    LoadAlign<float, LoadDist::DIST_BRC_B32>(coeff, lBase + (b + (rr)) * static_cast<uint32_t>(kBt) + t);             \
    MulAddDst(dst, xt, coeff, preg);
#define GDN32_SOLVE32_LOC(dst, src, rr, cc)                                                                            \
    LoadAlign<float, LoadDist::DIST_BRC_B32>(coeff,                                                                   \
                                             lBase + (b + (rr)) * static_cast<uint32_t>(kBt) + b + (cc));            \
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

__aicore__ inline void LoadVnewU(__ubuf__ bfloat16_t *src, RegTensor<float> &even,
                                 RegTensor<float> &odd, MaskReg &m16)
{
    RegTensor<bfloat16_t> uB;
    LoadAlign(uB, src);
    Cast<float, bfloat16_t, kCastB162B32>(even, uB, m16);
    Cast<float, bfloat16_t, kCastB162B32Hi>(odd, uB, m16);
}

__aicore__ inline void LoadVnewU(__ubuf__ float *src, RegTensor<float> &even,
                                 RegTensor<float> &odd, MaskReg &m16)
{
    (void)m16;
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(even, odd, src);
}

// 16 ND rows of u-p, the half this AIV received from the fixpipe.
// global row = rowBase + r, so the gate reads that lane of eg.
// kUseDiff is chosen once per chunk, outside this scope. The fast body is the
// original exp(last) * (1/exp(row)) multiply.
template <bool kUseDiff, typename UType, bool kStoreVNew = true>
__aicore__ inline void VnewHalfBody(LocalTensor<UType> u, LocalTensor<float> eg, LocalTensor<bfloat16_t> vNew,
                                    LocalTensor<bfloat16_t> vNewG, uint32_t rowBase, uint16_t r0, uint16_t nRows,
                                    uint32_t col0 = 0, uint32_t nCols = kDim)
{
    __ubuf__ UType *uAddr = (__ubuf__ UType *)u.GetPhyAddr();
    __ubuf__ float *eAddr = (__ubuf__ float *)eg.GetPhyAddr();
    __ubuf__ bfloat16_t *nAddr = (__ubuf__ bfloat16_t *)vNew.GetPhyAddr();
    __ubuf__ bfloat16_t *gAddr = (__ubuf__ bfloat16_t *)vNewG.GetPhyAddr();
    __VEC_SCOPE__
    {
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
        uint32_t n128 = nCols;
        MaskReg m128 = UpdateMask<bfloat16_t>(n128);
        const uint32_t panel0 = (col0 / 16U) * (16U * static_cast<uint32_t>(kHalfNzBlkStride));
        RegTensor<float> last;
        if constexpr (kUseDiff) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(last, eAddr + kEgPrefix + (kBt - 1));
        } else {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(last, eAddr + (kBt - 1));
        }
        for (uint16_t k = 0; k < nRows; ++k) {
            const uint16_t r = static_cast<uint16_t>(r0 + k);
            RegTensor<bfloat16_t> a, glo, ghi;
            RegTensor<float> ri, gate;
            RegTensor<float> even, odd;
            LoadVnewU(uAddr + static_cast<uint32_t>(r) * kDim + col0, even, odd, m16);
            if constexpr (kStoreVNew) {
                RegTensor<bfloat16_t> lo, hi;
                Cast<bfloat16_t, float, kCastB322B16>(lo, even, m16);
                Cast<bfloat16_t, float, kCastB322B16Hi>(hi, odd, m16);
                Or((RegTensor<uint16_t> &)a, (RegTensor<uint16_t> &)lo, (RegTensor<uint16_t> &)hi, m16);
                StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
                    nAddr + panel0 + static_cast<uint32_t>(r) * 16, a,
                    static_cast<uint32_t>(kHalfNzBlkStride), m128);
            }
            if constexpr (kUseDiff) {
                RegTensor<float> diff;
                LoadAlign<float, LoadDist::DIST_BRC_B32>(ri, eAddr + kEgPrefix + rowBase + r);
                Sub(diff, last, ri, pregAll);
                Exp(gate, diff, pregAll);
            } else {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(ri, eAddr + 32 + rowBase + r);
                Mul(gate, last, ri, pregAll);
            }
            Mul(even, even, gate, pregAll);
            Mul(odd, odd, gate, pregAll);
            Cast<bfloat16_t, float, kCastB322B16>(glo, even, m16);
            Cast<bfloat16_t, float, kCastB322B16Hi>(ghi, odd, m16);
            Or((RegTensor<uint16_t> &)glo, (RegTensor<uint16_t> &)glo, (RegTensor<uint16_t> &)ghi, m16);
            StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(gAddr + panel0 + static_cast<uint32_t>(r) * 16, glo,
                                                                  static_cast<uint32_t>(kHalfNzBlkStride), m128);
        }
    }
}

template <typename UType, bool kStoreVNew = true>
__aicore__ inline void VnewHalfVF(LocalTensor<UType> u, LocalTensor<float> eg, LocalTensor<bfloat16_t> vNew,
                                  LocalTensor<bfloat16_t> vNewG, uint32_t rowBase, uint16_t r0, uint16_t nRows,
                                  bool useDiff, uint32_t col0 = 0, uint32_t nCols = kDim)
{
    if (useDiff) {
        VnewHalfBody<true, UType, kStoreVNew>(u, eg, vNew, vNewG, rowBase, r0, nRows, col0, nCols);
    } else {
        VnewHalfBody<false, UType, kStoreVNew>(u, eg, vNew, vNewG, rowBase, r0, nRows, col0, nCols);
    }
}

// Dense 128 bf16. Even/odd is the same per-element saxpy; Or writes the row back.
__aicore__ inline void StoreFlat128(__ubuf__ bfloat16_t *dst, RegTensor<float> &even, RegTensor<float> &odd,
                                    MaskReg &m16, MaskReg &m128)
{
    RegTensor<bfloat16_t> lo, hi;
    Cast<bfloat16_t, float, kCastB322B16>(lo, even, m16);
    Cast<bfloat16_t, float, kCastB322B16Hi>(hi, odd, m16);
    Or((RegTensor<uint16_t> &)lo, (RegTensor<uint16_t> &)lo, (RegTensor<uint16_t> &)hi, m16);
    StoreAlign(dst, lo, m128);
}

// FP32 state stays unrounded. The BF16 image is the cube's H and is rounded here.
__aicore__ inline void StoreState128(__ubuf__ float *fp32, __ubuf__ bfloat16_t *bf16, RegTensor<float> &even,
                                     RegTensor<float> &odd, MaskReg &preg, MaskReg &m16, MaskReg &m128)
{
    StoreAlign<float, StoreDist::DIST_INTLV_B32>(fp32, even, odd, preg);
    StoreFlat128(bf16, even, odd, m16, m128);
}

__aicore__ inline void LoadStateD(__ubuf__ bfloat16_t *src, RegTensor<float> &even, RegTensor<float> &odd,
                                  MaskReg &m16)
{
    LoadEvenOdd(src, even, odd, m16);
}

__aicore__ inline void LoadStateD(__ubuf__ float *src, RegTensor<float> &even, RegTensor<float> &odd,
                                  MaskReg &m16)
{
    (void)m16;
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(even, odd, src);
}

// state = decay * state + d over one AIV's 64x128 tile. state is FP32 NZ and
// stateB is the BF16 NZ mirror the cube reads. D can use the BF16 legacy image
// or the chunk64-aligned FP32 Fixpipe image.
// Four rows stay live. i0/nIter select a run of the 16 flat groups (512
// elements). Groups 0-7 are panels 0-3, so that half can be copied to L1
// while groups 8-15 run.
template <typename DType>
__aicore__ inline void SaxpyStateVF(LocalTensor<float> state, LocalTensor<bfloat16_t> stateB,
                                    LocalTensor<DType> d, float decay, uint16_t i0 = 0, uint16_t nIter = 16)
{
    __ubuf__ float *sAddr = (__ubuf__ float *)state.GetPhyAddr();
    __ubuf__ bfloat16_t *bAddr = (__ubuf__ bfloat16_t *)stateB.GetPhyAddr();
    __ubuf__ DType *dAddr = (__ubuf__ DType *)d.GetPhyAddr();
    __VEC_SCOPE__
    {
        MaskReg preg = CreateMask<float, MaskPattern::ALL>();
        MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
        uint32_t n128 = 128;
        MaskReg m128 = UpdateMask<bfloat16_t>(n128);
        RegTensor<float> dec;
        Duplicate(dec, decay, preg);
        for (uint16_t i = 0; i < nIter; ++i) {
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
            LoadStateD(dAddr + off, f, g, m16);
            Add(e0, e0, f, preg);
            Add(o0, o0, g, preg);
            LoadStateD(dAddr + off + 128, f, g, m16);
            StoreState128(sAddr + off, bAddr + off, e0, o0, preg, m16, m128);
            Add(e1, e1, f, preg);
            Add(o1, o1, g, preg);
            LoadStateD(dAddr + off + 256, f, g, m16);
            StoreState128(sAddr + off + 128, bAddr + off + 128, e1, o1, preg, m16, m128);
            Add(e2, e2, f, preg);
            Add(o2, o2, g, preg);
            LoadStateD(dAddr + off + 384, f, g, m16);
            StoreState128(sAddr + off + 256, bAddr + off + 256, e2, o2, preg, m16, m128);
            Add(e3, e3, f, preg);
            Add(o3, o3, g, preg);
            StoreState128(sAddr + off + 384, bAddr + off + 384, e3, o3, preg, m16, m128);
        }
    }
}

// A packed sequence may start at any token. Use byte-counted gate transfers
// even for full chunks. MTE2 must zero its final partial 32-byte block.
template <typename T>
__aicore__ inline void StreamLoadGate(LocalTensor<T> dst, GlobalTensor<T> src, int64_t token, uint32_t rows)
{
    const uint32_t bytes = rows * sizeof(T);
    const uint8_t pad = static_cast<uint8_t>(((32U - bytes) & 31U) / sizeof(T));
    DataCopyParams cp{1, static_cast<uint16_t>(bytes), 0, 0};
    DataCopyPadParams padding{pad != 0U, 0, pad, 0};
    DataCopyPad(dst, src[token], cp, padding);
}

// Each consumer AIV owns 64 K rows. For [V,K] in GM these are 64 columns
// of each of 128 rows. Transpose only on state import/export, directly
// between the compact [128,64] ND tile and the eight [64,16] H panels.
template <bool kImport, typename T>
__aicore__ inline void StateVFirstPanels(LocalTensor<T> nd, LocalTensor<T> panels)
{
    using Bits = typename std::conditional<sizeof(T) == 2, uint16_t, uint32_t>::type;
    using Signed = typename std::conditional<sizeof(T) == 2, int16_t, int32_t>::type;
    auto *rows = reinterpret_cast<__ubuf__ Bits *>(nd.GetPhyAddr());
    auto *nz = reinterpret_cast<__ubuf__ Bits *>(panels.GetPhyAddr());
    __VEC_SCOPE__
    {
        constexpr uint16_t step = !kImport && sizeof(T) == 2 ? 2 : 1;
        uint32_t count = 64U * step;
        MaskReg mask = UpdateMask<Bits>(count);
        RegTensor<Bits> index;
        Arange(reinterpret_cast<RegTensor<Signed> &>(index), static_cast<Signed>(0));
        if constexpr (step == 2) {
            // Two adjacent BF16 columns fill one vector: lane i maps to (i % 64) * 16 + i / 64.
            RegTensor<Bits> column;
            ShiftRights(column, index, static_cast<int16_t>(6), mask);
            ShiftLefts(index, index, static_cast<int16_t>(10), mask);
            ShiftRights(index, index, static_cast<int16_t>(6), mask);
            Add(index, index, column, mask);
        } else {
            ShiftLefts(index, index, static_cast<int16_t>(4), mask);
        }
        for (uint16_t group = 0; group < 8; ++group) {
            for (uint16_t col = 0; col < 16; col += step) {
                RegTensor<Bits> values;
                const uint32_t row = (group * 16U + col) * 64U;
                const uint32_t base = group * 1024U + col;
                if constexpr (kImport) {
                    LoadAlign(values, rows + row);
                    Scatter(nz + base, values, index, mask);
                } else {
                    Gather(values, nz + base, index, mask);
                    StoreAlign(rows + row, values, mask);
                }
            }
        }
    }
}

template <typename T>
__aicore__ inline void LoadStateColumns(LocalTensor<T> nd, GlobalTensor<T> gm, int64_t elem)
{
    constexpr uint32_t bytes = 64U * sizeof(T);
    DataCopyExtParams cp{128, bytes, bytes, 0, 0};
    DataCopyPadExtParams<T> pad{};
    DataCopyPad(nd, gm[elem], cp, pad);
    SetFlag<HardEvent::MTE2_V>(1);
    WaitFlag<HardEvent::MTE2_V>(1);
}

template <typename T>
__aicore__ inline void StoreStateColumns(GlobalTensor<T> gm, LocalTensor<T> nd, int64_t elem)
{
    constexpr uint32_t bytes = 64U * sizeof(T);
    DataCopyExtParams cp{128, bytes, 0, bytes, 0};
    DataCopyPad(gm[elem], nd, cp);
}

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
            StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(zAddr + static_cast<uint32_t>(r) * 16, row, 64,
                                                                  m128);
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

// A row contains eight panels of 16 floats. Each vector moves one 32-byte
// block per panel, first the low eight floats, then the high eight.
template <bool kToNd>
__aicore__ inline void CopyStateFp32(LocalTensor<float> dst, LocalTensor<float> src)
{
    constexpr uint16_t ndStride = 2;
    constexpr uint16_t panelStride = 64 * ndStride;
    constexpr uint16_t srcStride = kToNd ? panelStride : ndStride;
    constexpr uint16_t dstStride = kToNd ? ndStride : panelStride;
    __ubuf__ float *from = (__ubuf__ float *)src.GetPhyAddr();
    __ubuf__ float *to = (__ubuf__ float *)dst.GetPhyAddr();
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t r = 0; r < 64; ++r) {
            const uint32_t in = static_cast<uint32_t>(r) * (kToNd ? 16U : kDim);
            const uint32_t out = static_cast<uint32_t>(r) * (kToNd ? kDim : 16U);
            RegTensor<float> lo, hi;
            LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(lo, from + in, srcStride, all);
            LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(hi, from + in + 8, srcStride, all);
            StoreAlign<float, DataCopyMode::DATA_BLOCK_COPY>(to + out, lo, dstStride, all);
            StoreAlign<float, DataCopyMode::DATA_BLOCK_COPY>(to + out + 8, hi, dstStride, all);
        }
    }
}

__aicore__ inline void NdFp32ToPanels(LocalTensor<float> nz, LocalTensor<float> nd)
{
    CopyStateFp32<false>(nz, nd);
}

__aicore__ inline void PanelsFp32ToNd(LocalTensor<float> nd, LocalTensor<float> nz)
{
    CopyStateFp32<true>(nd, nz);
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

// Pure GM/UB/L1 movement primitives for the sparse pipeline. Synchronization
// remains with the Producer/Consumer orchestration in the pipeline header.
template <typename T>
__aicore__ inline void CopyUbToGmCountSparse(GlobalTensor<T> &dst, LocalTensor<T> &src, int64_t offset, uint32_t count)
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

// Copy this AIV's 64 state rows into the shared 128-row H image. No flags.
__aicore__ inline void CopyStatePanelsToSparse(LocalTensor<bfloat16_t> l1, LocalTensor<bfloat16_t> state, uint32_t sub,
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
__aicore__ inline void StoreHatSparse(GlobalTensor<bfloat16_t> &hatGm, GlobalTensor<float> &rstdGm,
                                      LocalTensor<bfloat16_t> &hatUb, LocalTensor<float> &rstdUb, int64_t token,
                                      uint32_t rows)
{
    CopyUbToGmCountSparse(hatGm, hatUb, token * kDim, rows * static_cast<uint32_t>(kDim));
    CopyUbToGmCountSparse(rstdGm, rstdUb, token, rows);
}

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
template <bool kBuildEye = true>
__aicore__ inline void GenAuxMatrixVFSparse(LocalTensor<uint32_t> &shiftIdx, LocalTensor<float> &eye)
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
        if constexpr (kBuildEye) {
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
}

// g_cumsum stays in natural units (useExp2=false).
// eg[0:32] = exp(prefix), eg[32:64] = 1/exp(prefix), eg[64:96] = prefix.
// Producer eg[96] is the count of lanes outside [-80, 80]. Zero keeps the multiply
// exp(i) * (1/exp(j)). A nonzero count uses exp(prefix_i - prefix_j).
// kKeepG writes the natural prefix back to g only when g_cumsum is exported.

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

template <bool ScaleByTwo, bool kKeepG>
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
        Mul(v, v, be, pregN);
        Muls(v, v, -1.0f, pregN);
        StoreAlign(egAddr + 128, v, pregN);
    }
}

// y[r,:] = x[r,:] * scale[r], written as tight NZ. Two rows per iteration.
__aicore__ inline void ScaleRowsVFSparse(LocalTensor<bfloat16_t> &x, LocalTensor<float> &scale, __ubuf__ bfloat16_t *nz,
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

// Producer QExp and Kbg use a full tile with a 33-block panel stride.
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

// Reuse the FP32 gate ratio for the solve coefficient and the causal A' row.
// Keep the wide-prefix exp(i - j) path and round only A' on its way to NZ.
template <bool kUseDiff>
__aicore__ inline void StreamMatricesVF(LocalTensor<float> kkt, LocalTensor<float> beta, LocalTensor<float> qk,
                                       LocalTensor<float> eg, LocalTensor<float> lower, LocalTensor<bfloat16_t> out)
{
    __ubuf__ float *qAddr = (__ubuf__ float *)qk.GetPhyAddr();
    __ubuf__ float *eAddr = (__ubuf__ float *)eg.GetPhyAddr();
    __ubuf__ float *bAddr = (__ubuf__ float *)beta.GetPhyAddr();
    __ubuf__ float *kAddr = (__ubuf__ float *)kkt.GetPhyAddr();
    __ubuf__ float *lAddr = (__ubuf__ float *)lower.GetPhyAddr();
    __ubuf__ bfloat16_t *oAddr = (__ubuf__ bfloat16_t *)out.GetPhyAddr();
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::VL32>();
        // Compute a complete row, then scatter the two BF16 blocks directly into NZ.
        MaskReg m32 = CreateMask<uint16_t, MaskPattern::VL32>();
        RegTensor<float> q, r, value, zero;
        RegTensor<bfloat16_t> packed, values, unused;
        Duplicate(zero, 0.0f, all);
        RegTensor<float> i, j, b, k, l;
        if constexpr (kUseDiff) {
            LoadAlign(j, eAddr + kEgPrefix);
        } else {
            LoadAlign(j, eAddr + 32);
        }
        for (uint16_t row = 0; row < static_cast<uint16_t>(kBt); ++row) {
            LoadAlign(q, qAddr + static_cast<uint32_t>(row) * kBt);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(b, bAddr + row);
            LoadAlign(k, kAddr + static_cast<uint32_t>(row) * kBt);
            if constexpr (kUseDiff) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(i, eAddr + kEgPrefix + row);
                Sub(r, i, j, all);
                Exp(r, r, all);
            } else {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(i, eAddr + row);
                Mul(r, i, j, all);
            }
            // Solve32VF consumes only L[row, col] for col < row.
            Mul(l, r, b, all);
            Mul(l, l, k, all);
            Muls(l, l, -1.0f, all);
            StoreAlign(lAddr + static_cast<uint32_t>(row) * kBt, l, all);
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

// Both VNew panels use the same 32 scales in the Fixpipe FB table.
template <bool ScaleByTwo>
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
        RegTensor<float> be, prefix, energy;
        BetaSigmoidReg<ScaleByTwo>(be, betaAddr, lanes);
        ScanGateReg(prefix, gAddr, shAddr, lanes);
        Exp(energy, prefix, lanes);
        StoreAlign(beAddr, be, lanes);
        StoreAlign(egAddr, energy, lanes);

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

// Pack even and odd lanes independently of the UB store.
__aicore__ inline void PackState128(RegTensor<bfloat16_t> &packed, RegTensor<float> &even,
                                    RegTensor<float> &odd, MaskReg &m16)
{
    RegTensor<bfloat16_t> hi;
    Cast<bfloat16_t, float, kCastB322B16>(packed, even, m16);
    Cast<bfloat16_t, float, kCastB322B16Hi>(hi, odd, m16);
    Or((RegTensor<uint16_t> &)packed, (RegTensor<uint16_t> &)packed, (RegTensor<uint16_t> &)hi, m16);
}

// Each group updates 512 FP32 elements and their BF16 state image.
template <uint16_t groups = 8>
__aicore__ inline void SaxpyStateVFSparse(LocalTensor<float> state, LocalTensor<bfloat16_t> stateB,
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
        for (uint16_t i = 0; i < groups; ++i) {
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
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(sAddr + off, e0, o0, preg);
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(sAddr + off + 128, e1, o1, preg);
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(sAddr + off + 256, e2, o2, preg);
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(sAddr + off + 384, e3, o3, preg);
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

} // namespace GdnFwd32

#endif // CHUNK_GATED_DELTA_RULE_FWD_CHUNK_32_VECTOR_H
