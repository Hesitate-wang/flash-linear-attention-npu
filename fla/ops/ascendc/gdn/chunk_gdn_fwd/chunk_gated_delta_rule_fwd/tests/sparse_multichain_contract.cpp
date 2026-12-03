#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_host/op_tiling/arch35/chunk_64_sparse/chunk_gated_delta_rule_fwd_sparse_tiling.h"

#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_kernel/internal/arch35/chunk_64_sparse/sparse_fused_tiling.h"

#include <cassert>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace {

void CheckDeferredExportSchedules(uint32_t chunks)
{
    bool gateArmed[3]{false, false, false};
    auto issueGate = [&](uint32_t chunk) {
        const uint32_t slot = chunk % 3;
        // IssueGateInputs consumes a pending release before reuse.
        gateArmed[slot] = false;
    };
    auto exportGate = [&](uint32_t chunk) {
        const uint32_t slot = chunk % 3;
        // ArmGateExportRelease never permits consecutive sets.
        assert(!gateArmed[slot]);
        gateArmed[slot] = true;
    };
    if (chunks > 0) {
        issueGate(0);
        if (chunks > 1) {
            issueGate(1);
        }
        exportGate(0);
    }
    bool hArmed = false;
    for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) {
            exportGate(chunk + 1);
            if (chunk + 2 < chunks) {
                issueGate(chunk + 2);
            }
        }
        for (uint32_t half = 0; half < 2; ++half) {
            // The next conversion waits the previous h generation first.
            if (hArmed) {
                hArmed = false;
            }
            hArmed = true;
        }
    }
    assert(hArmed == (chunks > 0));
    for (bool armed : gateArmed) {
        assert(!armed || chunks > 0);
    }
    // EndChain drains every gate slot and the h staging release.
    for (bool &armed : gateArmed) {
        armed = false;
    }
    hArmed = false;
    for (const bool armed : gateArmed) {
        assert(!armed);
    }
    assert(!hArmed);
}

void CheckTailTReadySchedule(uint32_t chunks, uint32_t tailRows)
{
    assert(chunks > 0 && tailRows > 0 && tailRows <= 64);
    const bool hasPadding = tailRows < 64;
    const uint32_t tail = chunks - 1;
    bool aivPublished[2]{false, false};
    bool aicConsumed = false;

    // Both AIVs clear their half of the tail's parity slot before its state
    // publication. The prologue covers chunk zero; later tails are prepared by
    // the preceding chunk's RunAivPrepare, before AfterWu can wait for P/D/O.
    if (hasPadding) {
        aivPublished[0] = true;
        aivPublished[1] = true;
    }
    for (uint32_t even = 0; even < chunks; even += 2) {
        for (uint32_t lane = 0; lane < 2 && even + lane < chunks; ++lane) {
            const uint32_t chunk = even + lane;
            if (hasPadding && chunk == tail) {
                // RunCubePrepare waits both halves on PIPE_MTE2 before LoadT.
                assert(aivPublished[0] && aivPublished[1]);
                assert(!aicConsumed);
                aicConsumed = true;
            }
        }
    }
    assert(aicConsumed == hasPadding);
}

void CheckChainAssignment(uint32_t chains, uint32_t launchGroups)
{
    const uint32_t pairs = launchGroups / 2;
    std::vector<uint32_t> visits(chains, 0);
    uint32_t idlePairs = 0;
    for (uint32_t base = 0; base < chains; base += pairs) {
        for (uint32_t slot = 0; slot < pairs; ++slot) {
            const uint32_t chain = base + slot;
            if (chain < chains) {
                ++visits[chain];
            } else {
                ++idlePairs;
            }
        }
    }
    for (const uint32_t count : visits) {
        assert(count == 1);
    }
    const uint32_t passes = (chains + pairs - 1) / pairs;
    assert(idlePairs == passes * pairs - chains);
}

} // namespace

int main()
{
    using namespace optiling;
    static_assert(std::is_standard_layout<GdnChunk64Sparse::FusedTilingData>::value);
    static_assert(std::is_trivially_copyable<GdnChunk64Sparse::FusedTilingData>::value);
    static_assert(sizeof(GdnChunk64Sparse::FusedTilingData) % sizeof(uint64_t) == 0);

    ChunkGatedDeltaRuleFwdPipelinePlan exact{};
    assert(BuildChunkGatedDeltaRuleFwdPipelinePlan(2, 4, 130, 2, 6, false, 16, 512, &exact));
    assert(exact.chainCount == 8 && exact.launchGroups == 16 && exact.maxChunks == 3);

    ChunkGatedDeltaRuleFwdPipelinePlan narrow{};
    assert(BuildChunkGatedDeltaRuleFwdPipelinePlan(1, 4, 130, 1, 6, false, 16, 512, &narrow));
    assert(narrow.chainCount == 4 && narrow.launchGroups == 8);

    ChunkGatedDeltaRuleFwdPipelinePlan single{};
    assert(BuildChunkGatedDeltaRuleFwdPipelinePlan(1, 1, 8192, 1, 128, false, 16, 512, &single));
    assert(single.chainCount == 1 && single.launchGroups == 2 && single.maxChunks == 128);

    ChunkGatedDeltaRuleFwdPipelinePlan tiled{};
    assert(BuildChunkGatedDeltaRuleFwdPipelinePlan(3, 4, 130, 3, 6, false, 16, 512, &tiled));
    assert(tiled.chainCount == 12 && tiled.launchGroups == 16);

    ChunkGatedDeltaRuleFwdPipelinePlan over{};
    assert(BuildChunkGatedDeltaRuleFwdPipelinePlan(5, 4, 130, 5, 6, false, 16, 512, &over));
    assert(over.chainCount == 20 && over.launchGroups == 16);

    ChunkGatedDeltaRuleFwdPipelinePlan oddCores{};
    assert(BuildChunkGatedDeltaRuleFwdPipelinePlan(3, 4, 130, 3, 6, false, 15, 512, &oddCores));
    assert(oddCores.chainCount == 12 && oddCores.launchGroups == 14);

    ChunkGatedDeltaRuleFwdPipelinePlan varlen{};
    assert(BuildChunkGatedDeltaRuleFwdPipelinePlan(1, 4, 0, 3, 5, true, 16, 512, &varlen));
    assert(varlen.chainCount == 12 && varlen.launchGroups == 16 && varlen.maxChunks == 5);

    ChunkGatedDeltaRuleFwdPipelinePlan rejected{};
    assert(!BuildChunkGatedDeltaRuleFwdPipelinePlan(3, 4, 130, 3, 6, false, 1, 512, &rejected));
    assert(!BuildChunkGatedDeltaRuleFwdPipelinePlan(2, 4, 130, 2, 6, false, 16, 0, &rejected));
    assert(!BuildChunkGatedDeltaRuleFwdPipelinePlan(2, 4, 130, 2, 6, false, 16, 512, nullptr));
    assert(!BuildChunkGatedDeltaRuleFwdPipelinePlan(0, 4, 130, 0, 6, false, 16, 512, &rejected));
    assert(!BuildChunkGatedDeltaRuleFwdPipelinePlan(2, 0, 130, 2, 6, false, 16, 512, &rejected));
    assert(!BuildChunkGatedDeltaRuleFwdPipelinePlan(1, 4, 0, 3, 0, true, 16, 512, &rejected));

    for (uint32_t chains = 1; chains <= 65; ++chains) {
        const uint32_t launchChains = chains < 8 ? chains : 8;
        CheckChainAssignment(chains, 2 * launchChains);
    }
    for (uint32_t chunks = 0; chunks <= 64; ++chunks) {
        CheckDeferredExportSchedules(chunks);
    }
    for (uint32_t chunks = 1; chunks <= 64; ++chunks) {
        for (uint32_t tailRows : {1U, 31U, 32U, 33U, 63U, 64U}) {
            CheckTailTReadySchedule(chunks, tailRows);
        }
    }
    return 0;
}
