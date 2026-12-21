/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 *
 * Cube and Fixpipe primitives owned by the chunk32 Producer/Consumer path.
 * Synchronization stays with the pipeline orchestration; the legacy chunk32
 * matmul header is not included or modified by this path.
 */
#ifndef CHUNK_GATED_DELTA_RULE_FWD_CHUNK_32_CUBE_H
#define CHUNK_GATED_DELTA_RULE_FWD_CHUNK_32_CUBE_H

#include "chunk_gated_delta_rule_fwd_chunk32/chunk_gated_delta_rule_fwd_32_layout.h"

#include "c_api/cube_datamove/cube_datamove.h"

namespace GdnFwd32::Sparse {

// The two 64x32 panels share the same 32 token columns. Keep their packed
// scales in the Consumer's FB from the first M_FIX through the second FIX.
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

// Vg consists of two separate 64x32 NZ tiles. VNew packs both panels
// into a single 128x32 NZ tile. Only Vg reads the per-token FB table.
template <bool kApplyDecay>
__aicore__ inline void StoreStreamPanel(LocalTensor<bfloat16_t> dst, LocalTensor<float> src)
{
    constexpr uint16_t rows = kDim / 2;
    constexpr uint16_t dstStride = (kApplyDecay ? rows : kDim) * 16U;
    constexpr auto quant = kApplyDecay ? QuantMode_t::VQF322BF16_PRE : QuantMode_t::F322BF16;
    asc_copy_l0c2l1(reinterpret_cast<__cbuf__ bfloat16_t *>(dst.GetPhyAddr()),
                    reinterpret_cast<__cc__ float *>(src.GetPhyAddr()), kBt, rows, dstStride, rows,
                    asc_unit_flag_mode::DISABLE, quant, asc_relu_pre_mode::NONE,
                    false, false, false, false);
}

// Split the 128x64 FP32 D panel along M. Each AIV gets a 64x64 NZ tile.
// No quantization or FPC reconfiguration is needed between the panels.
__aicore__ inline void StoreStreamD(LocalTensor<float> dst, LocalTensor<float> src)
{
    constexpr uint16_t halfDim = kDim / 2;
    asc_copy_l0c2ub(reinterpret_cast<__ubuf__ float *>(dst.GetPhyAddr()),
                    reinterpret_cast<__cc__ float *>(src.GetPhyAddr()), halfDim, kDim, halfDim * 16U, kDim,
                    0, asc_dual_dst_mode::DUAL_DST_SPLIT_M, asc_unit_flag_mode::DISABLE,
                    QuantMode_t::NoQuant, asc_relu_pre_mode::NONE, false, false, false, false);
}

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
    loadA.mStep = transposeA ? aKFracs : mFracs;
    loadA.kStep = transposeA ? mFracs : aKFracs;
    loadA.srcStride = loadA.mStep;
    loadA.dstStride = mFracs;
    loadA.ifTranspose = transposeA;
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

// 64 rows of the full 128-column H when H is stored as physical [V,K].
// rowFrac is 0 or 4. The source region is [n, k] = [64, 128]; matmul B is [K, 64].
__aicore__ inline void LoadL1NzHRows(LocalTensor<bfloat16_t> l1H, LocalTensor<bfloat16_t> l0B, uint32_t rowFrac)
{
    AscendC::LoadData2DParamsV2 loadB;
    loadB.mStartPosition = rowFrac;
    loadB.kStartPosition = 0;
    loadB.mStep = 4;
    loadB.kStep = 8;
    loadB.srcStride = 8;
    loadB.dstStride = 4;
    loadB.ifTranspose = false;
    loadB.sid = 0;
    AscendC::LoadData(l0B, l1H, loadB);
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
        DataCopy(l1[fc * 16 * rows], nd[fc * 16], DataCopyParams(static_cast<uint16_t>(rows), 1, srcGap, 0));
    }
}

// L0C is fp32 NZ. ROW_MAJOR Fixpipe writes row-major ND into the selected AIV UB.
__aicore__ inline void FixpipeFp32Ub(LocalTensor<float> ub, LocalTensor<float> l0C, int m, int n, uint8_t subBlk = 0)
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

// srcM is the L0C tile height when only m of its rows are sent (0 means m).
__aicore__ inline void FixpipeFp32UbNz(LocalTensor<float> ub, LocalTensor<float> l0C, int m, int n, uint8_t subBlk = 0,
                                       int srcM = 0)
{
    AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::NZ> p;
    p.nSize = static_cast<uint16_t>(n);
    p.mSize = static_cast<uint16_t>(m);
    p.srcStride = static_cast<uint16_t>(srcM == 0 ? m : srcM);
    p.dstStride = static_cast<uint32_t>(m) * 16;
    p.quantPre = QuantMode_t::NoQuant;
    p.dualDstCtl = 0;
    p.subBlockId = (subBlk != 0);
    p.isChannelSplit = false;
    AscendC::Fixpipe<float, float, kFixUbNz>(ub, l0C, p);
}

// [m, n] FP32 L0C NZ split by rows, as chunk64 FixF32NzHalves: AIV0 receives
// rows 0..m/2-1 and AIV1 rows m/2..m-1, each as an (m/2)-row NZ UB tile.
__aicore__ inline void FixpipeHalfFp32UbNz(LocalTensor<float> ub, LocalTensor<float> l0C, int m, int n)
{
    AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::NZ> p;
    p.nSize = static_cast<uint16_t>(n);
    p.mSize = static_cast<uint16_t>(m);
    p.srcStride = static_cast<uint16_t>(m);
    p.dstStride = static_cast<uint32_t>(m / 2) * 16;
    p.quantPre = QuantMode_t::NoQuant;
    p.dualDstCtl = 1; // Split M across the two AIVs in one FP32 transfer.
    p.subBlockId = false;
    p.isChannelSplit = false;
    AscendC::Fixpipe<float, float, kFixUbNz>(ub, l0C, p);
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

// [m, n] L0C, m is a multiple of 32. Each call writes m/2 rows to one AIV.
// dualDstCtl 0b01 would split M in one instruction, but it rejects F322BF16
// (aicore 169: fixpipe parameter invalid). The cast stays on each call.
// scale == 0 keeps a plain cast. A nonzero scale is applied in the fixpipe
// (fp32 multiply, then bf16), so the vector core does not scale o again.
__aicore__ inline void FixpipeHalfBf16(LocalTensor<bfloat16_t> ub, LocalTensor<float> l0C, int m, int n,
                                       float scale = 0.f, uint32_t dstStride = 0)
{
    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> p;
    p.nSize = static_cast<uint16_t>(n);
    p.mSize = static_cast<uint16_t>(m / 2);
    p.srcStride = static_cast<uint16_t>(m);
    p.dstStride = dstStride == 0 ? static_cast<uint32_t>(n) : dstStride;
    if (scale == 0.f) {
        p.quantPre = QuantMode_t::F322BF16;
    } else {
        p.quantPre = QuantMode_t::QF322BF16_PRE;
        union {
            float f;
            uint32_t u;
        } bits;
        bits.f = scale;
        p.deqScalar = static_cast<uint64_t>(bits.u);
    }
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

__aicore__ inline void FixpipeHalfFp32(LocalTensor<float> ub, LocalTensor<float> l0C, int m, int n,
                                       uint32_t dstStride = 0)
{
    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> p;
    p.nSize = static_cast<uint16_t>(n);
    p.mSize = static_cast<uint16_t>(m);
    p.srcStride = static_cast<uint16_t>(m);
    p.dstStride = dstStride == 0 ? static_cast<uint32_t>(n) : dstStride;
    p.quantPre = QuantMode_t::NoQuant;
    p.dualDstCtl = 1; // Split M across the two AIVs in one FP32 transfer.
    p.isChannelSplit = false;
    p.params.ndNum = 1;
    p.params.srcNdStride = 0;
    p.params.dstNdStride = 0;
    p.subBlockId = false;
    Fixpipe<float, float, kFixUbNz2Nd>(ub, l0C, p);
}

} // namespace GdnFwd32::Sparse

#endif // CHUNK_GATED_DELTA_RULE_FWD_CHUNK_32_CUBE_H
