/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 *
 * Chunk32 pipeline generation IDs, memory maps and lifetime assertions.
 * Vector/Cube math and Producer/Consumer schedules stay in arch35.
 */
#ifndef CHUNK_GATED_DELTA_RULE_FWD_GDN_COMMON_H
#define CHUNK_GATED_DELTA_RULE_FWD_GDN_COMMON_H

#include "arch35/chunk_gated_delta_rule_fwd_chunk32/chunk_gated_delta_rule_fwd_32_layout.h"

namespace GdnFwd32 {
using namespace AscendC;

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

} // namespace GdnFwd32

#endif // CHUNK_GATED_DELTA_RULE_FWD_GDN_COMMON_H
