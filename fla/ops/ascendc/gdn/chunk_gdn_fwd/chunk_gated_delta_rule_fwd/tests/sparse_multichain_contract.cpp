#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_host/op_tiling/arch35/chunk_64_sparse/chunk_gated_delta_rule_fwd_sparse_tiling.h"

#include <cassert>
#include <cstdint>
#include <vector>

namespace {

void CheckChainAssignment(uint32_t chains, uint32_t launchGroups)
{
    assert(launchGroups > 0 && launchGroups % 2 == 0);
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
    return 0;
}
