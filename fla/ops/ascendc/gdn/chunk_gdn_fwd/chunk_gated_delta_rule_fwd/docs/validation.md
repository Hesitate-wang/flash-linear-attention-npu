# Arch35 Chunk64 Sparse GDN Forward Validation

## Current implementation

Producer AIV0/AIV1 own complete even/odd 64-row chunks. Each round preprocesses the owner's next chunk, issues independent MTE2 loads for the following round, performs one complete FP32 64x64 Vector inverse and executes QKMask. Producer AIC executes KKT and QKT for the even/odd pair. There are no 32x32 diagonal solves, Cube coupling operations or serial scheduling paths.

Producer always performs Q/K L2Norm and publishes BF16 NZ QHat/KHat to independent per-chunk GM records. Consumer waits once per even/odd pair, then preloads the normalized inputs instead of repeating L2Norm. It still computes QExp/Kbg locally from gate energy and beta.

A persistent 64x64 identity matrix is built once during Producer initialization and loaded by every inverse group. Preprocess and inverse use opposite local-pair buffer slots. The Producer UB layout occupies 216 KiB per AIV within a 248 KiB budget; Producer L1 occupies 96 KiB. Consumer prepares negative Kbg/Vb, recomputes W/U, fuses `U-W@S`, then computes O and the recurrent state update.

The internal A/T buffer remains allocated at full `[B,Hv,T,64]` size, including when `aOutOptional` is null. Only valid T rows are written for tails; APrime uses a complete 64x64 NZ workspace tile. Normalized Q/K use independent BF16 NZ records sized as `totalChunks * Hk * 64 * 128` elements per tensor.

## Checks completed on the development host

| Check | Method | Result |
|---|---|---|
| Producer UB/L1 offsets and capacity | C++17 `-Wall -Wextra -Werror` static assertions | Passed; 216 KiB UB, 96 KiB L1, 248 KiB UB budget |
| Host/device tiling POD alignment | Same C++ static contract | Passed |
| Undeclared-identifier static audit | All Producer member references, 75 Producer/L1/UB constants, new local call targets and deleted-symbol references | No missing declaration or deleted-symbol use found; not a substitute for device compilation |
| Pipeline host plan | C++ dense/varlen plans, odd tails, excessive chains and empty input | Passed; eligible plans formed two groups per chain and ineligible plans returned false |
| Complete grouped 64x64 forward substitution | 100 random strict-lower matrices versus `numpy.linalg.inv(I-L)` | Passed; maximum absolute error `1.388e-16` in FP64 reference evaluation |
| Gate-ratio inverse and QKMask formulas | 20 random cases each for exp/exp2; inverse and inclusive causal mask references | Passed |
| Parity buffer slot schedule | Both owners, chunk counts 1 through 64 | Current/preprocess ratio slots and current/preprocess/load gate slots passed |
| Odd, short and empty chain schedule | Every chain length for each `maxChunks` from 1 through 64 | Each valid chunk executed once; global generations exactly covered `0..maxChunks-1` |
| Slot-decoupled MTE3 events | Both owners, chunk counts 1 through 64, plus explicit chunk4/inverse2 boundary | No consecutive Set without Wait, no Wait without Set, no unconsumed tail event; opposite-slot preprocess remained in flight |
| Normalized Q/K pair protocol | Every chain length for `maxChunks` 1 through 32 | Four AIV participants per pair, including short/empty chains; four eventual Waits and no unmatched flag reuse |
| BF16 NZ exchange layout | Both 32-row half bands, QExp/Kbg scaling reconstruction, Q/K workspace offsets | Passed |
| Even/odd normalized prefetch | Every chain length from 1 through 64 | Both chunks issued at the even step with distinct MTE2 events; per-slot K release and tail waits fully paired |
| Lightweight test scripts | Python 3.12 `py_compile` | Passed |
| CPU-only lightweight cases | `dense-tail`, `varlen`, `varlen-empty` | CPU golden generation and logging completed; no device DUT was run |
| Comparison helper | `compare_contract.py` | Passed |
| Source whitespace | `git diff --check` | Passed |

These checks validate the host layout, reference algorithm and existing CPU utilities. They do not validate Ascend instruction behavior, generated device code, cross-core synchronization, numerical output or performance.

## Environment limitation

The development host is macOS without `ccec`, `ascendc++`, an Ascend toolkit or a visible NPU. Device compilation, correctness and the Producer performance target remain unverified here.

## Required Ascend 950 validation

1. Build with `bash build.sh --pkg --soc=ascend950 --vendor_name=fla_npu --ops=chunk_gated_delta_rule_fwd` and fix any CANN-version diagnostics.
2. Run lightweight `o/final_state` comparisons for dense T=64/65/128/129/640 and varlen with empty sequences. Include an odd `maxChunks`, a single-chunk chain and chains of different lengths in one launch.
3. Cover norm on/off, exp/exp2, beta sigmoid, strongly negative gates, stateVFirst and FP32/BF16 initial states.
4. Run synchronization stress and MSS, focusing on owner-specific mode-4 flag routing, single KKT/QK UB backpressure, complete T readiness, APrime completion, preprocess/inverse UB aliases, three-slot gate/L1 lifetimes and odd-pair generation counts.
5. Verify that key-64 tiling launches exactly `2*chainCount` groups and rejects shapes that cannot form the pipeline; no serial fallback should remain.
6. Measure Producer and Consumer separately with warmup 5 and 20 samples. Record min/median/mean/max and compare against the previous implementation without treating host-side checks as performance evidence.

## 2026-11-23 bare-run O precision localization

- Fixed failure: `dense-tail`, `B=1`, `Hk=Hv=16`, `T=8192`, chunk 64, BF16 Q/K/V/O, FP32 initial/final state, seed 19, device 6, no warmup, one iteration, NPU-chain comparison with the existing `0.001/0.0001/0.1` tolerance. The bare run failed O with 218,998 mismatches and maximum mixed error 0.306; final_state passed. Historical passes under msprof are not bare-run evidence.
- Saved DUT/chain outputs showed that all errors above `1e-3` occurred in odd chunks 1, 3 and 125. Reconstructing the attention coefficient error with the reference chain's `v_new/q_hat/k_hat/g_cumsum` showed that chunk 1 consumed chunk 3's APrime, chunk 3 consumed chunk 5's, and chunk 125 consumed chunk 127's; representative per-head fits were within approximately 1% to 5%.
- Root cause: `l1APrime_[2]` had no local MTE1-to-MTE2 release. A later pair's GM-to-L1 copy could overwrite a parity slot before the previous pair's `LoadA` consumed it. T already had the corresponding protection.
- Fix design: APrime `LoadA` publishes MTE1_MTE2 IDs 2/3 by parity; each next-pair GM-to-L1 copy waits only for its matching slot release; the AIC tail drains the final one or two releases. The mode-0 GM readiness protocol is unchanged.
- Build/static status: a single-operator build/install completed before the user took over all subsequent build and device execution. Its `libcust_opapi.so` MD5 matched the installed library; fresh kernel-object comparison was skipped because the expected build kernel directory was absent. The source was subsequently narrowed to per-slot waits, so a new build is required. `git diff --check` and issue-corpus coverage passed; generic static review reports pre-existing host DFX-MESSAGE findings outside this change.
- Required regression: rebuild and install the current source, verify the installed artifact, repeat the identical bare case, then cover Hv=12, short odd/even chains and varlen tails. No post-fix device result is available; the user performs all further build and device execution.

## 2026-12-03 upstream-main chunk32 low-parallelism rebuild

### Reference and scope

- Base: merge commit `a7f05eb4`, with all chunk32 implementation taken from `upstream/main` at `287b0d61`. The abandoned pre-merge stash is reference only and is not applied.
- Reference role/version: chunk-dependent development V1 plus the chunk64 Producer/Consumer role and mode-0/mode-2/mode-4 synchronization structure. Current chunk32 fast/general templates, export bits, padded-NZ layout, safe gate handling and packed grid-stride mapping remain authoritative.
- Target: dense `B*Hv<=AIC/2` and packed `sequenceCount*Hv<=AIC/2`; adjacent groups `2*i/2*i+1` form Producer/Consumer. Other shapes retain the upstream route. Public interfaces and CPU golden are unchanged.
- Design: `docs/design.md` section 9. Exchange records use padded NZ Q/K (8448 bytes each) plus ND T/APrime (2048 bytes each), 20992 bytes per `(globalChunk,hv)` record.
- Test constraint: use operator-local lightweight tests with `--repeat 1`; no ATK run is planned.

### Upstream baseline before this change

- The first build stopped because cached Catlass `41bf90da` did not match the newly required `3a6b6697`. The clean Catlass checkout was updated; Opbase worktree state was backed up under `/tmp/opbase-pre-restore-20261203.*` and restored after the build's own revision checkout. The retry built the single-operator package successfully.
- The base wheel was rebuilt and installed because the previous installed wheel lacked `fla_npu_opp_manage` required by incremental run-package installation. `verify_libcust_opapi_md5.py` then matched the installed/built `libcust_opapi.so` and all 13 kernel objects.
- Lightweight chunk32 now calls the public `ascendc.chunk_gated_delta_rule_fwd` entry because upstream removed the private `_aclnn_ctypes` module. CPU-only `dense-tail`, `varlen` and `varlen-empty` golden generation passed before device testing.
- Device passes on Ascend 950, device 0, one iteration: minimal dense `T=32,B=Hk=Hv=1`; `case all` (dense T=65, varlen and varlen-empty); high parallelism `B=1,Hk=Hv=64,T=32`; GVA `Hk=1,Hv=4,T=65`; `allowNegEigval`; BF16 initial/final state. O and final_state met the existing `0.001/0.0001/0.1` mixed tolerance.
- Pre-existing baseline limitation: `stateVFirst=true` fails the same lightweight comparison before any pipeline edit (O 439/8320 mismatches in the isolated run; final_state 9237/16384). `allowNegEigval` and BF16 initial state pass independently. This failure is not claimed as a new regression or fixed by the pipeline work.
- Diagnostic host-wall performance for `B=Hk=Hv=1,T=1024`, warmup 5 and the pre-request 20-sample baseline: min 163.86 us, median 181.92 us, mean 315.96 us, max 690.24 us. This is not msprof evidence. Future lightweight runs use one iteration per the user's instruction and are not used for stable performance claims.

### Trace and validation plan

| Design item | Code location | Evidence / status |
| --- | --- | --- |
| Core allocation and chain mapping | chunk32 host tiling and `Kernel::Init` | Implemented; H=16 uses the low-parallelism boundary and H=17/H=64 exercise fallback; all passed one-iteration lightweight |
| Producer parity schedule and exports | Producer AIC/AIV entry points | Implemented and built; dense 1/3/4/5-chunk and `--export-intermediates` runs passed |
| Consumer recurrent schedule and H exports | Consumer AIC/AIV entry points | Implemented; dense/varlen/general/GVA/strong-gate runs passed |
| Padded normalized Q/K and T/APrime records | Host workspace and GM helpers | 20992-byte records implemented; no illegal-GM failure in the passing matrix |
| Cross-group credits and short/empty chains | mode-0/mode-2 helpers | Static 2080-schedule accounting passed; varlen with short/empty chains passed. Empty chains retain sync and state writeback without actual compute, as confirmed by the user |
| Per-slot T/APrime releases | Consumer AIC loads, last L0 reads and tail drain | Static lifetime accounting and dense T=128/129 plus longer varlen runs passed |
| Shared K/Q and matrix helpers | `L2NormNzVF`, `ScaleNz32VF`, normalized publish/credit helpers, `LoadPipelineMatrix` | Deduplicated after user review; full one-iteration regression rerun passed |
| Unchanged high-parallelism route | Existing dense/varlen grid-stride loops | Upstream H=64 baseline and post-change H=17/H=64 lightweight runs passed |
| Independent source review | Current uncommitted diff | No actionable correctness defects reported; reviewer did not build or run tests |

### Implementation build and one-iteration results

- The deduplicated source built successfully as a single-operator Ascend 950 package. The run package installed as overlay `b118b4c4b680450cace8f14989433fe5`. Installed/built `libcust_opapi.so` MD5 matched; all four active main-kernel objects were separately compared byte-for-byte with `build/binary/ascend950/bin/chunk_gated_delta_rule_fwd` and matched.
- Every device run below used `--repeat 1` and the existing `0.001/0.0001/0.1` mixed tolerance. Passing cases: dense T=32/65/128/129; default varlen and varlen-empty; unequal packed lengths with empty sequences (`0,0,32,160,161,289`); GVA `Hk=1,Hv=4`; `--export-intermediates`; `allowNegEigval` with BF16 initial/final state; strong gate `gate_scale=100`; dense boundary H=16 and fallback H=17/H=64.
- The `--export-intermediates` option actually allocates and writes recompute/H intermediates but compares only `o/final_state`. It does not claim intermediate-output numerical validation.
- The attempted all-empty test with `T=64,cu=(0,0,0,0)` was rejected by the lightweight parser before DUT because the final offset must equal T. Physical `T=0` remains outside the current host contract (`tokens>0`); this was not a device failure. Empty sequences in legal packed inputs continue to participate in sync and write initial/zero state.
- Post-change `stateVFirst=true` still fails with exactly the baseline mismatch counts (O 439/8320, final_state 9237/16384). This remains a pre-existing upstream issue, not a claimed pass or a newly localized regression.
- A one-iteration diagnostic `B=Hk=Hv=1,T=1024`, warmup 5, completed in 217 us host-wall time. Per the user's one-iteration constraint, this is not compared statistically with the earlier 20-sample baseline and is not an msprof performance claim.
- No ATK, MSS, determinism or stable performance acceptance was run.

### Performance tracking

| Model case | Round / status | Trigger or expected critical path | Structural decision / single variable | Accuracy | Before / after performance | Bottleneck change | Conclusion |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `B=Hk=Hv=1,T=1024`, chunk32 | Upstream baseline | KKT/QK/inverse and recurrent H/O share one group | Existing single-group route | Passed separately | Host-wall min/median 163.86/181.92 us; not msprof | Not profiled | Diagnostic baseline only |
| `B=Hk=Hv=1,T=1024`, chunk32 | Implemented, lightweight passed | Spare AIC groups are idle | Two adjacent groups per chain plus required GM exchange | Passed for the documented matrix; stateVFirst remains a pre-existing failure | One post-change iteration 217 us; earlier baseline min/median 163.86/181.92 us; not same-sample statistics | Not profiled | No performance improvement claim |
