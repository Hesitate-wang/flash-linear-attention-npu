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

}  // namespace GdnFwd32

#endif  // CHUNK_GATED_DELTA_RULE_FWD_32_LAYOUT_H
