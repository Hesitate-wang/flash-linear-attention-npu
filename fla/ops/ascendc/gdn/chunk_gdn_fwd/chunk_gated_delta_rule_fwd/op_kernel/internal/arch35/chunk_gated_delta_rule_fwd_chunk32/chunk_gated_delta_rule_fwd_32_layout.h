/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */

// Shared chunk32 UB/L1 layout used by both legacy and sparse paths.
#ifndef CHUNK_GATED_DELTA_RULE_FWD_32_LAYOUT_H
#define CHUNK_GATED_DELTA_RULE_FWD_32_LAYOUT_H

#include "chunk_gated_delta_rule_fwd_32_common.h"

namespace GdnFwd32 {
using namespace AscendC;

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
constexpr uint32_t kUbOfp32 = kUbO + (kBt / 2 * kDim) * sizeof(bfloat16_t);
static_assert(kUbOfp32 + (kBt / 2 * kDim) * sizeof(float) <= kUbEye);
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

// Adjacent-group pipeline channels. Mode-0 AIC and AIV counter domains are
// independent, so their numeric IDs need not be disjoint.
constexpr uint16_t kPipeTFlags[2] = {7, 12};
constexpr uint16_t kPipeAttnFlags[2] = {13, 14};
constexpr uint16_t kPipeKFlags[2] = {10, 11};
constexpr uint16_t kPipeQFlags[2] = {14, 15};
constexpr uint16_t kPipeTPairDone = 2;
constexpr uint16_t kPipeAttnPairDone = 4;
// Consumer mode-2 IDs are disjoint from mode-0 {7,10,11,12,13,14,15}.
// Two-half generations share an ID only when Set/Wait order is identical.
constexpr uint16_t kPipeVbPairDone = 0;
constexpr uint16_t kPipeHPairDone = 1;
constexpr uint16_t kPipeOPairDone = 2;
constexpr uint16_t kPipeVnewPairDone = 4;
constexpr uint16_t kPipeVgPairDone = 5;
constexpr uint16_t kPipeDPairDone = 6;
constexpr uint16_t kPipeKbgPairDone = 8;
constexpr uint16_t kPipeQPairDone = 9;
static_assert(kPipeVbPairDone != kPipeKbgPairDone);
// Consumer mode-4 L1 readiness. Vb is independent of K/Kbg, so it must not
// share kFlagQk's notification and wait chain.
constexpr uint16_t kFlagVb = 15;
// Consumer UB staging releases (MTE3->V), one per buffer as in chunk64
// U/W/OSB: each is set after that buffer's L1 upload and waited only before
// the next Vector write of the same buffer. Primed at chain start.
constexpr int32_t kPipeVbRelease = 3;
constexpr int32_t kPipeKbgRelease = 4;
constexpr int32_t kPipeQexpRelease = 5;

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

}  // namespace GdnFwd32

#endif  // CHUNK_GATED_DELTA_RULE_FWD_32_LAYOUT_H
