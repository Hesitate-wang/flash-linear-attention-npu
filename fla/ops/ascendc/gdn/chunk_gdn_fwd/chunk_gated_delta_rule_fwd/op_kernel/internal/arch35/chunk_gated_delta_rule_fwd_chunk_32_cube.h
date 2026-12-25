/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 *
 * Cube and Fixpipe primitives for both chunk32 schedules.
 */
#ifndef CHUNK_GATED_DELTA_RULE_FWD_CHUNK_32_CUBE_H
#define CHUNK_GATED_DELTA_RULE_FWD_CHUNK_32_CUBE_H

#include "../gdn_common.h"
#include "c_api/cube_datamove/cube_datamove.h"

namespace GdnFwd32 {

// L1 NZ to one L0 side. transposeA stores the source as [k, m]. No flags.
__aicore__ inline void LoadL1ToL0A(LocalTensor<bfloat16_t> l1A, LocalTensor<bfloat16_t> l0A, int32_t m, int32_t k,
                                   bool transposeA)
{
    constexpr uint32_t c0 = 16;
    const uint16_t mFracs = static_cast<uint16_t>(m / 16);
    const uint16_t aKFracs = static_cast<uint16_t>(k / c0);
    AscendC::LoadData2DParamsV2 loadA;
    loadA.mStartPosition = 0;
    loadA.kStartPosition = 0;
    loadA.sid = 0;
    if (transposeA) {
        loadA.mStep = aKFracs;
        loadA.kStep = mFracs;
        loadA.srcStride = aKFracs;
        loadA.dstStride = mFracs;
        loadA.ifTranspose = true;
    } else {
        loadA.mStep = mFracs;
        loadA.kStep = aKFracs;
        loadA.srcStride = mFracs;
        loadA.dstStride = mFracs;
        loadA.ifTranspose = false;
    }
    AscendC::LoadData(l0A, l1A, loadA);
}

// transposeB stores the source as [k, n]. No flags.
__aicore__ inline void LoadL1ToL0B(LocalTensor<bfloat16_t> l1B, LocalTensor<bfloat16_t> l0B, int32_t n, int32_t k,
                                   bool transposeB)
{
    constexpr uint32_t c0 = 16;
    const uint16_t bMFracs = transposeB ? static_cast<uint16_t>(k / 16) : static_cast<uint16_t>(n / 16);
    const uint16_t bKFracs = transposeB ? static_cast<uint16_t>(n / c0) : static_cast<uint16_t>(k / c0);
    const uint16_t bDst = transposeB ? static_cast<uint16_t>(n / 16) : bMFracs;
    AscendC::LoadData2DParamsV2 loadB;
    loadB.mStartPosition = 0;
    loadB.kStartPosition = 0;
    loadB.mStep = bMFracs;
    loadB.kStep = bKFracs;
    loadB.srcStride = bMFracs;
    loadB.dstStride = bDst;
    loadB.ifTranspose = transposeB;
    loadB.sid = 0;
    AscendC::LoadData(l0B, l1B, loadB);
}

// Both sides, A first. No flags: the caller sets MTE1_M, and D waits it later.
__aicore__ inline void LoadL1ToL0AB(LocalTensor<bfloat16_t> l1A, LocalTensor<bfloat16_t> l1B,
                                    LocalTensor<bfloat16_t> l0A, LocalTensor<bfloat16_t> l0B, int32_t m, int32_t n,
                                    int32_t k, bool transposeA, bool transposeB)
{
    constexpr uint32_t c0 = 16;
    const uint16_t mFracs = static_cast<uint16_t>(m / 16);
    const uint16_t aKFracs = static_cast<uint16_t>(k / c0);
    AscendC::LoadData2DParamsV2 loadA;
    loadA.mStartPosition = 0;
    loadA.kStartPosition = 0;
    loadA.sid = 0;
    if (transposeA) {
        loadA.mStep = aKFracs;
        loadA.kStep = mFracs;
        loadA.srcStride = aKFracs;
        loadA.dstStride = mFracs;
        loadA.ifTranspose = true;
    } else {
        loadA.mStep = mFracs;
        loadA.kStep = aKFracs;
        loadA.srcStride = mFracs;
        loadA.dstStride = mFracs;
        loadA.ifTranspose = false;
    }
    AscendC::LoadData(l0A, l1A, loadA);

    const uint16_t bMFracs = transposeB ? static_cast<uint16_t>(k / 16) : static_cast<uint16_t>(n / 16);
    const uint16_t bKFracs = transposeB ? static_cast<uint16_t>(n / c0) : static_cast<uint16_t>(k / c0);
    const uint16_t bDst = transposeB ? static_cast<uint16_t>(n / 16) : bMFracs;
    AscendC::LoadData2DParamsV2 loadB;
    loadB.mStartPosition = 0;
    loadB.kStartPosition = 0;
    loadB.mStep = bMFracs;
    loadB.kStep = bKFracs;
    loadB.srcStride = bMFracs;
    loadB.dstStride = bDst;
    loadB.ifTranspose = transposeB;
    loadB.sid = 0;
    AscendC::LoadData(l0B, l1B, loadB);
}

// V-first H rows are already in the order needed by both H^T on L0A
// and H on L0B. rowFrac selects the first or second group of 64 rows.
__aicore__ inline void LoadL1NzHRows(LocalTensor<bfloat16_t> l1H, LocalTensor<bfloat16_t> dst, uint32_t rowFrac)
{
    AscendC::LoadData2DParamsV2 load;
    load.mStartPosition = rowFrac;
    load.kStartPosition = 0;
    load.mStep = 4;
    load.kStep = 8;
    load.srcStride = 8;
    load.dstStride = 4;
    load.ifTranspose = false;
    load.sid = 0;
    AscendC::LoadData(dst, l1H, load);
}

// 64 columns of the full 128-row H. colFrac is 0 or 4. srcStride stays 8
// because each column panel in L1 is still 128 rows tall. dstStride matches
// a packed N=64 tile.
__aicore__ inline void LoadL1NzHCols(LocalTensor<bfloat16_t> l1H, LocalTensor<bfloat16_t> l0B, uint32_t colFrac)
{
    AscendC::LoadData2DParamsV2 loadB;
    loadB.mStartPosition = 0;
    loadB.kStartPosition = colFrac;
    loadB.mStep = 8;
    loadB.kStep = 4;
    loadB.srcStride = 8;
    loadB.dstStride = 4;
    loadB.ifTranspose = true;
    loadB.sid = 0;
    AscendC::LoadData(l0B, l1H, loadB);
}

// BF16 x BF16 into FP32. initC clears L0C. No flags.
__aicore__ inline void MmadL0ToL0C(LocalTensor<bfloat16_t> l0A, LocalTensor<bfloat16_t> l0B, LocalTensor<float> l0C,
                                   int32_t m, int32_t n, int32_t k, bool initC)
{
    AscendC::MmadParams mmad;
    mmad.m = m;
    mmad.n = n;
    mmad.k = k;
    mmad.cmatrixInitVal = initC;
    mmad.cmatrixSource = false;
    mmad.unitFlag = 0;
    AscendC::Mmad(l0C, l0A, l0B, mmad);
}

// Row-major ND [rows, cols] -> tight NZ in L1. One DataCopy per 16-column panel.
// cols is a multiple of 16. The vector pipe does not touch the layout.
__aicore__ inline void CopyNdToL1(LocalTensor<bfloat16_t> l1, LocalTensor<bfloat16_t> nd, uint32_t rows, uint32_t cols)
{
    const uint32_t nFrac = cols / 16;
    const uint16_t srcGap = static_cast<uint16_t>(nFrac - 1);
    for (uint32_t fc = 0; fc < nFrac; ++fc) {
        DataCopy(l1[fc * 16 * rows], nd[fc * 16],
                 DataCopyParams(static_cast<uint16_t>(rows), 1, srcGap, 0));
    }
}

// L0C is FP32 NZ. Write row-major ND to one AIV or split the rows across both.
template <bool SplitM = false>
__aicore__ inline void FixpipeFp32Ub(LocalTensor<float> ub, LocalTensor<float> l0C, int m, int n, uint8_t subBlk = 0)
{
    AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> p;
    p.nSize = static_cast<uint16_t>(n);
    p.mSize = static_cast<uint16_t>(m);
    p.srcStride = static_cast<uint16_t>(m);
    p.dstStride = static_cast<uint32_t>(n);
    p.quantPre = QuantMode_t::NoQuant;
    p.dualDstCtl = SplitM ? 0b01 : 0;
    p.subBlockId = (subBlk != 0);
    p.isChannelSplit = false;
    p.params.ndNum = 1;
    p.params.srcNdStride = 0;
    p.params.dstNdStride = 0;
    AscendC::Fixpipe<float, float, kFixUbNz2Nd>(ub, l0C, p);
}

// L0C fp32 -> UB bf16 NZ. One column panel is [m, 16] contiguous, same image
// Panels are contiguous, so the state saxpy stays elementwise.
__aicore__ inline void FixpipeBf16UbNz(LocalTensor<bfloat16_t> ub, LocalTensor<float> l0C, int m, int n,
                                       uint8_t subBlk = 0)
{
    AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::NZ> p;
    p.nSize = static_cast<uint16_t>(n);
    p.mSize = static_cast<uint16_t>(m);
    p.srcStride = static_cast<uint16_t>(m);
    p.dstStride = static_cast<uint32_t>(m) * 16;
    p.quantPre = QuantMode_t::F322BF16;
    p.dualDstCtl = 0;
    p.subBlockId = (subBlk != 0);
    p.isChannelSplit = false;
    AscendC::Fixpipe<bfloat16_t, float, kFixUbNz>(ub, l0C, p);
}

constexpr AscendC::FixpipeConfig kFixNzL1 = {AscendC::CO2Layout::NZ, false};

// L0C fp32 NZ -> L1 bf16 NZ, C0=16. Column-fractal stride is m * 16 elements.
__aicore__ inline void FixpipeBf16L1(LocalTensor<bfloat16_t> l1, LocalTensor<float> l0C, int m, int n)
{
    AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::NZ> p;
    p.nSize = static_cast<uint16_t>(n);
    p.mSize = static_cast<uint16_t>(m);
    p.srcStride = static_cast<uint16_t>(m);
    p.dstStride = static_cast<uint32_t>(m) * 16;
    p.quantPre = QuantMode_t::F322BF16;
    p.isChannelSplit = false;
    p.unitFlag = 0;
    AscendC::Fixpipe<bfloat16_t, float, kFixNzL1>(l1, l0C, p);
}

// Dual destination requires NoQuant. Cast the two halves with separate calls.
__aicore__ inline void FixpipeHalfBf16(LocalTensor<bfloat16_t> ub, LocalTensor<float> l0C, int m, int n)
{
    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> p;
    p.nSize = static_cast<uint16_t>(n);
    p.mSize = static_cast<uint16_t>(m / 2);
    p.srcStride = static_cast<uint16_t>(m);
    p.dstStride = static_cast<uint32_t>(n);
    p.quantPre = QuantMode_t::F322BF16;
    p.dualDstCtl = 0;
    p.isChannelSplit = false;
    p.params.ndNum = 1;
    p.params.srcNdStride = 0;
    p.params.dstNdStride = 0;
    p.subBlockId = false;
    Fixpipe<bfloat16_t, float, kFixUbNz2Nd>(ub, l0C, p);
    p.subBlockId = true;
    Fixpipe<bfloat16_t, float, kFixUbNz2Nd>(ub, l0C[16 * 16], p);
}

// All V panels share the same 32 token scales in FB.
__aicore__ inline void LoadStreamDecay(LocalTensor<uint64_t> factors)
{
    LocalTensor<uint64_t> fb(TPosition::C2PIPE2GM, 0, kBt);
    // On 3510 each FB burst unit is 64 B. 32 packed uint64_t factors occupy 256 B.
    constexpr uint16_t units = kBt * sizeof(uint64_t) / 64;
    asc_copy_l12fb(reinterpret_cast<__fbuf__ void *>(fb.GetPhyAddr()),
                   reinterpret_cast<__cbuf__ void *>(factors.GetPhyAddr()), 1, units, 0, 0);
    SetFixPipeConfig(fb);
    PipeBarrier<PIPE_FIX>();
}

// K-first stores one NZ Vg tile per panel. V-first assembles a full 128x32 tile.
template <bool kApplyDecay, bool kVFirst = false, uint16_t rows = kDim / 2>
__aicore__ inline void StoreStreamPanel(LocalTensor<bfloat16_t> dst, LocalTensor<float> src)
{
    constexpr uint16_t dstStride = (kApplyDecay && !kVFirst ? rows : kDim) * 16U;
    constexpr auto quant = kApplyDecay ? QuantMode_t::VQF322BF16_PRE : QuantMode_t::F322BF16;
    asc_copy_l0c2l1(reinterpret_cast<__cbuf__ bfloat16_t *>(dst.GetPhyAddr()),
                    reinterpret_cast<__cc__ float *>(src.GetPhyAddr()), kBt, rows, dstStride, rows,
                    asc_unit_flag_mode::DISABLE, quant, asc_relu_pre_mode::NONE,
                    false, false, false, false);
}

// Four 32x32 VNew tiles form one 32x128 NZ image in L0C. Convert once
// for O, independently of the per-panel scaled stores for D.
__aicore__ inline void StoreStreamVn(LocalTensor<bfloat16_t> dst, LocalTensor<float> src)
{
    constexpr uint16_t rows = kDim / 4;
    asc_copy_l0c2l1(reinterpret_cast<__cbuf__ bfloat16_t *>(dst.GetPhyAddr()),
                    reinterpret_cast<__cc__ float *>(src.GetPhyAddr()), 4 * kBt, rows, rows * 16U, rows,
                    asc_unit_flag_mode::DISABLE, QuantMode_t::F322BF16, asc_relu_pre_mode::NONE,
                    false, false, false, false);
}

// Interleave the four panels in L0B to restore the 128x32 operand for O.
__aicore__ inline void LoadStreamVn(LocalTensor<bfloat16_t> src, LocalTensor<bfloat16_t> dst)
{
    constexpr uint16_t rows = kDim / 4;
    AscendC::LoadData2DParamsV2 load{};
    load.mStep = rows / 16;
    load.kStep = kBt / 16;
    load.srcStride = rows / 16;
    load.dstStride = kDim / 16;
    load.ifTranspose = false;
    AscendC::LoadData(dst, src, load);
    AscendC::LoadData(dst[rows * 16], src[rows * kBt], load);
    AscendC::LoadData(dst[2 * rows * 16], src[2 * rows * kBt], load);
    AscendC::LoadData(dst[3 * rows * 16], src[3 * rows * kBt], load);
}

// Each AIV receives 64 rows of the FP32 D panel in NZ order.
template <uint16_t cols = kDim / 2>
__aicore__ inline void StoreStreamD(LocalTensor<float> dst, LocalTensor<float> src)
{
    constexpr uint16_t halfDim = kDim / 2;
    asc_copy_l0c2ub(reinterpret_cast<__ubuf__ float *>(dst.GetPhyAddr()),
                    reinterpret_cast<__cc__ float *>(src.GetPhyAddr()), cols, kDim, halfDim * 16U, kDim,
                    0, asc_dual_dst_mode::DUAL_DST_SPLIT_M, asc_unit_flag_mode::DISABLE,
                    QuantMode_t::NoQuant, asc_relu_pre_mode::NONE, false, false, false, false);
}

// L1 NZ to one L0 side. transposeA stores the source as [k, m]. No flags.
__aicore__ inline void LoadL1ToL0ASparse(LocalTensor<bfloat16_t> l1A, LocalTensor<bfloat16_t> l0A, int32_t m, int32_t k,
                                         bool transposeA)
{
    constexpr uint32_t c0 = 16;
    const uint16_t mFracs = static_cast<uint16_t>(m / 16);
    const uint16_t aKFracs = static_cast<uint16_t>(k / c0);
    AscendC::LoadData2DParamsV2 loadA;
    loadA.mStartPosition = 0;
    loadA.kStartPosition = 0;
    loadA.sid = 0;
    loadA.mStep = transposeA ? aKFracs : mFracs;
    loadA.kStep = transposeA ? mFracs : aKFracs;
    loadA.srcStride = loadA.mStep;
    loadA.dstStride = mFracs;
    loadA.ifTranspose = transposeA;
    AscendC::LoadData(l0A, l1A, loadA);
}

// L0C is fp32 NZ. ROW_MAJOR Fixpipe writes row-major ND into the selected AIV UB.
__aicore__ inline void FixpipeFp32UbSparse(LocalTensor<float> ub, LocalTensor<float> l0C, int m, int n, uint8_t subBlk = 0)
{
    AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> p;
    p.nSize = static_cast<uint16_t>(n);
    p.mSize = static_cast<uint16_t>(m);
    p.srcStride = static_cast<uint16_t>(m);
    p.dstStride = static_cast<uint32_t>(n);
    p.quantPre = QuantMode_t::NoQuant;
    p.dualDstCtl = 0;
    p.subBlockId = (subBlk != 0);
    p.isChannelSplit = false;
    p.params.ndNum = 1;
    p.params.srcNdStride = 0;
    p.params.dstNdStride = 0;
    AscendC::Fixpipe<float, float, kFixUbNz2Nd>(ub, l0C, p);
}

// Stack K and Q along M for a single [64,128] x [128,32] Gram product.
__aicore__ inline void LoadStreamGram(LocalTensor<bfloat16_t> a, LocalTensor<bfloat16_t> b,
                                      LocalTensor<bfloat16_t> k, LocalTensor<bfloat16_t> q)
{
    LoadData2DParamsV2 pack{};
    pack.mStep = 2;
    pack.kStep = 8;
    pack.srcStride = 2;
    pack.dstStride = 4;
    LoadData(a, k, pack);
    LoadData(a[512], q, pack);
    LoadL1ToL0B(k, b, 32, 128, false);
}

__aicore__ inline void StoreStreamW(GlobalTensor<bfloat16_t> dst, LocalTensor<float> src)
{
    FixpipeParamsArch3510<CO2Layout::NZ> out{};
    out.nSize = 128;
    out.mSize = 32;
    out.srcStride = 32;
    out.dstStride = 512;
    out.quantPre = QuantMode_t::F322BF16;
    Fixpipe<bfloat16_t, float, kFixNzL1>(dst, src, out);
}

constexpr FixpipeConfig kStreamOutMode = {CO2Layout::ROW_MAJOR, false};

__aicore__ inline void StoreStreamO(GlobalTensor<bfloat16_t> dst, LocalTensor<float> src, uint32_t rows,
                                    uint32_t heads, float scale)
{
    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> output{};
    output.nSize = kDim;
    output.mSize = rows;
    output.srcStride = kBt;
    output.dstStride = heads * kDim;
    union { float f; uint32_t u; } bits;
    bits.f = scale;
    output.deqScalar = static_cast<uint64_t>(bits.u);
    output.quantPre = scale == 0.f ? QuantMode_t::F322BF16 : QuantMode_t::QF322BF16_PRE;
    output.params.ndNum = 1;
    Fixpipe<bfloat16_t, float, kStreamOutMode>(dst, src, output);
}

} // namespace GdnFwd32

#endif // CHUNK_GATED_DELTA_RULE_FWD_CHUNK_32_CUBE_H
