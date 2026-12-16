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

## 2026-12-03 chunk64-aligned pipeline reorder

- Producer now follows `Load(s) -> Publish(s) -> Load(s+2)`, then `Publish(c+2) -> Load(c+4) -> inverse(c) -> QKMask(c)`. Six dedicated K/Q L1 slots protect three pair generations, gate/beta is snapshotted before next preprocessing, and the AIC L1 credit is published only after the current Q/K L1-to-L0 read.
- Consumer has no parity owner. Both AIVs execute the same stages on 16-row halves, assemble full L1 tiles from two half-row uploads, and use mode-4 base/+16 readiness. Input preparation follows gate(i+1), normalized Q/K(i+1), gate/V(i+2), Vb/Kbg(i+1), two VNew halves, Vb/Kbg upload and QExp, two D/StateAdd halves, then O(i).
- VNew and D use 64-column Fixpipe generations. VNew keeps a 128-element destination row stride and releases `FIX_M(0)` only after the second half. D publishes D0 after both AIVs have the first 64 columns and D1 after the second 64 columns. Next decay is prepared between StateAdd halves with the current decay saved before the next-round update.
- Final synchronization remains mode-4. An AIV-to-AIC mode-2 aggregation experiment timed out and was rolled back; it is not part of the accepted implementation.
- The final single-operator package built and installed successfully. Every lightweight invocation used `--repeat 1` and a 20-second outer timeout.
- Final regression passed dense T=65/128/129, default varlen and varlen-empty, unequal packed lengths with empty sequences (`0,0,32,160,161,289`), `--export-intermediates`, `allowNegEigval` with BF16 state, strong gate `gate_scale=100`, GVA `Hk=1,Hv=4`, boundary H=16 and fallback H=17/H=64. O and final_state met the existing `0.001/0.0001/0.1` mixed tolerance. No ATK, MSS, determinism or stable performance claim was made.

## 2026-12-04 complete chunk64-architecture alignment

### Architecture and implementation

- Reference: `gdn_fwd_chunk_64_dev` commit `4249ec0c`. Chunk32 retains its public ABI, 32x32 inverse, padded-NZ Q/K records and non-pipeline fallback.
- Producer now uses pair-double-buffered raw/normalized K/Q, three gate slots, two precomputed ratio tiles, normalized-UB/L-X phase aliases, two T/APrime output slots and independent input/output MTE3 releases with tail drains. Producer KKT/QK uses the chunk64 fixed event-0 sequence and separate KKT/QK L0C regions.
- Consumer uses pair-double-buffered normalized K/Q with chunk64 K/Q/V/gate/initial-state MTE2 event ownership, Q UB and L1 upload releases, two parity H slots, QS-before-WH, independent L0A APrime storage, four 16 KiB L0B slots, even/odd QS-O L0C accumulators and six region-specific FIX_M releases. Internal APrime exchange is tight NZ; public A remains ND.
- Root implementation defect found during validation: normalized Q/K slots had been sized as 8192-byte tight tiles although `L2NormNzVF` writes the 8448-byte padded-NZ representation. Each adjacent slot therefore overlapped by 256 bytes. The Producer map now uses `kNz32Pitch` for slot strides and static assertions cover every adjacent region. After this correction, former middle-pair stale O errors disappeared.

### Build and device evidence

- The final single-operator Ascend 950 package built and installed successfully. `libcust_opapi.so` MD5 matched the fresh build; all four `ChunkGatedDeltaRuleFwd` kernel objects were separately compared byte-for-byte with the installed layer `9ddae80d0a954d739478a0772ed792f4` and matched. `git diff --check` and `compare_contract.py` passed.
- Every device invocation used `--repeat 1` and the existing `0.001/0.0001/0.1` tolerance. Dense H=1 T=32/128/129/224/256/512 passed O and final_state with zero mismatches. Dense H=16 T=129 and fallback H=17 T=129 passed. GVA Hk=1,Hv=4 and default `case all` passed. Export/general T=512, strong-gate T=512, and allowNegEigval+BF16-state T=65 passed.
- Long packed varlen `T=320,cu=(0,0,320,320)` covers a ten-chunk chain with empty sequences and passed. The original failure `B=1,Hk=Hv=16,T=8192,seed=19` passed: O maximum absolute error `0.0001220703125`, final_state maximum absolute error `0.0006940215826034546`, both zero mismatches and 100% fulfillment. Log: `tests/logs/20261204_124818_182706_dense-tail`.
- Additional BF16-state boundary: allowNegEigval with T=129 passed O but final_state had two mismatches (99.98779296875% fulfillment, maximum absolute error 0.001953125). The same result repeated. This is not claimed as a pass or hidden by tolerance relaxation; the pre-existing T=65 regression shape passes.
- No ATK, MSS, determinism, stateVFirst fix or stable performance claim was made. `stateVFirst` remains the previously documented pre-existing issue.

### FP32 VNew/D follow-up

- Pipeline VNew now Fixpipes simultaneously to FP32 UB for Vector decay and BF16 L1 for O. AIV computes VNewG from FP32 UB and uploads only VNewG/Right; O waits the direct-L1 FIX_MTE1 releases. D Fixpipes to FP32 NZ UB and StateAdd consumes FP32 D. BF16 remains only at the required BF16 Cube operand mirrors and public output casts.
- The final package installed as layer `d2ee74e99c3245708e045ad3086ee768`; all four kernel objects matched the fresh build. `git diff --check` and comparison-helper self-test passed.
- Former T=129 allowNeg BF16-state failure now passes with zero mismatches. AllowNeg BF16 T=65/129/160/512 and FP32-state T=128/129/160/512 pass O and final_state. Default dense/varlen/export/strong-gate/GVA/H16/H17/long-varlen regressions passed.
- Original T=8192,H=16 passed again with zero mismatches; O maximum absolute error `0.0001220703125`, final_state maximum absolute error `0.0005001388490200043`. Log: `tests/logs/20261204_133645_526685_dense-tail`.
- Remaining BF16 boundary: allowNeg T=128 with BF16 initial/final state has two final_state mismatches (99.98779296875% fulfillment, maximum absolute error 0.001953125), while the same FP32-state shape and BF16 T=129/160/512 pass. This remains explicitly open; no tolerance was changed.

### msprof and remaining BF16 rounding analysis

- `msprof op` profiled `B=1,Hk=Hv=16,T=8192`, chunk32, device 0, with application warmup 5 and DUT repeat 1. Kernel `ChunkGatedDeltaRuleFwd_140ef5b4f1efa7e16aa1d012b9a33fd2_32_mix_aic` reported `Task Duration(us)=465.665985`, `Block Dim=32`, `Mix Block Dim=64`, frequency 1650 MHz. Result: `tests/logs/msprof_20261204_134100_b1h16t8192/OPPROF_20261204134735_CNCDDHQUYXUNLXJP/ChunkGatedDeltaRuleFwd_140ef5b4f1efa7e16aa1d012b9a33fd2_32_mix_aic/0/OpBasicInfo_20261204134807104.csv`. One GDN profile record was generated; this is a single diagnostic duration, not a multi-sample performance claim.
- Per-role PipeUtilization statistics cover 16 Producer groups and 16 Consumer groups (32 AIVs per role). Producer mean AIV time/Vec time/Vec ratio were `452.694/277.775 us/61.360%`; Consumer means were `463.055/200.138 us/43.221%`. Consumer median Vec time/ratio were `199.257 us/43.085%`; one Consumer AIV outlier was 224.792 us. Producer mean Scalar/MTE2/MTE3 times were `99.735/85.945/131.695 us` (22.031/18.985/29.091%); Consumer values were `184.114/169.267/102.362 us` (39.761/36.555/22.106%). These pipe ratios overlap and must not be summed.
- Producer mean AIC Cube/Fixpipe times were `9.930/25.823 us` (2.193/5.703%); Consumer values were `74.473/265.911 us` (16.106/57.506%). Producer mean AIC time was 452.842 us and Consumer mean AIC time was 462.403 us. The 465.666 us kernel duration is therefore bounded by the slow Consumer groups, not by Producer Vec alone: Producer Vec is longer, but Consumer Scalar, MTE2 and Fixpipe form the critical path. No unprofiled stable baseline was measured, so the absolute profiled duration is not claimed as instrumentation-free runtime.
- The two remaining BF16 elements differ from golden by exactly one BF16 ULP at magnitude 0.25 (`0.001953125`). Their unrounded FP64 golden values are `0.25283733010292053` and `0.25846654176712036`, respectively only `9.24e-5` and `3.23e-4` below the BF16 rounding midpoints `0.2529296875` and `0.2587890625`. Small residual FP32 operation-order/Cube-input rounding moves DUT across those midpoints and flips the final BF16 value by one ULP.
- A CPU model matching the current FP32 VNew/D path reproduces one flip exactly and has the same error magnitude/distribution; removing any single remaining BF16 Cube-input mirror does not eliminate all boundary flips. The same T=128 shape with FP32 state passes with zero mismatches. Evidence therefore points to final BF16 rounding near midpoints combined with the strict 99.99% count requirement (two failures exceed the allowance for 16384 elements), not a remaining D/VNew BF16 conversion or synchronization defect. Any tolerance change requires separate value-range calibration; none is applied here.

## 2026-12-04 chunk64 sync/pipeline re-alignment (pending device validation)

### Reference and scope

- Reference: `gdn_fwd_chunk_64_dev` `chunk_64_sparse/sparse_{pipeline,sync,producer,consumer}.h`. Only the `B*Hv<=AIC/2` pipeline route changes; public ABI, CPU golden, formulas, tolerances and the legacy grid-stride route are unchanged. Producer AIC/AIV main-path synchronization already matched chunk64 and is not reordered.
- Consumer AIC now follows chunk64 `RunCubePrepare -> RunCubeQs -> RunCubeAfterWu`: wait `kFlagQk` (not `kFlagQ`) before T; `T@Kbg` before `T@Vb`, with the W L1->L0A reload deferred until after QS so QS loads no longer queue behind the W Fixpipe; `kFlagQ` only before QS-C1; one `M_MTE1(0)` cross-GEMM token.
- Consumer D is split by state-column panel as chunk64: full 128x32 transposed operand loaded once, D-C1 waits only `kFlagV` for `[K,V]` state (`[V,K]` waits both halves before D-C1), each panel Fixpipes 64 rows to each AIV via `FixpipeHalfFp32UbNz`. AIV StateAdd panel semantics (`kFlagD` = columns 0..63, `kFlagD1` = 64..127) are unchanged.
- Consumer O store acknowledgement `kFlagOd` is removed from the pipeline route (chunk64 has none); `ubO_` reuse is ordered by `kFlagV(i+1)` riding AIV MTE3 behind O(i). Legacy `StoreO` keeps it.
- Consumer AIV: chunk64 prologue order (initial-state GM read issued after gate(0) on MTE2 event 2, converted after the chunk-0 operand upload, H published last); per-buffer Vb/Kbg/QExp MTE3->V releases 3/4/5 replace the single `nzArmed_` release; K UB slot released right after its K upload and Q UB slot right after the QExp Vector read; every gate reload drains Vector first (also closes the prologue race between `GenAuxMatrixVF`'s identity write and gate slot 1 beta, which aliases `kUbEye`).
- Producer: the public-A export drain is removed (covered by the T/APrime output release). K-hat/gate/Q-hat export drains are intentionally kept; chunk64's deferred MTE3->MTE2 export releases leave a Vector tail-clear hole and are not copied.
- Dead pipeline branches in the legacy consumer cube helpers (`MatmulAvAndKbgLoadW`, `MatmulWHCols64To127WriteVnew`, `MatmulQexpHAndD`, `MatmulAttnVnew`) and `LoadInitial` are restored to upstream text.

### Required validation (not yet run)

| Item | Command / case | Status |
| --- | --- | --- |
| Single-operator build and install | existing chunk32 build flow | Pending (user) |
| Dense regression | lightweight `--repeat 1`: H=1 T=32/65/128/129/224/256/512; H=16 T=129/8192; fallback H=17 | Pending |
| Varlen / empty chains | default `case all`; `T=320,cu=(0,0,320,320)`; `0,0,32,160,161,289` | Pending |
| General template | `--export-intermediates`, strong gate, GVA `Hk=1,Hv=4`, allowNegEigval with BF16 and FP32 initial/final state | Pending |
| stateVFirst | same lightweight case as before; previously a pre-existing failure, record whether the mismatch counts change | Pending |
| Performance | msprof `B=1,Hk=Hv=16,T=8192`, compare with the 465.666 us diagnostic record | Pending |

## 2026-12-06 chunk32 sparse-only module split

### Scope and implementation trace

- Only the chunk32 `pipeline=1` Producer/Consumer route is split. The legacy grid-stride route, public entry, host tiling, CPU golden, VF primitives and matmul primitives retain their behavior and ownership.
- `chunk_32_sparse/sparse_memory.h` owns pipeline generation IDs and Producer/Consumer memory maps; `sparse_sync.h` owns generation credits and both-AIV publication; `sparse_producer.h` and `sparse_consumer.h` own their role schedules; `sparse_pipeline.h` owns role dispatch. The review map is in `chunk_32_sparse/gdn_fwd.md`.
- Shared UB/L1 constants moved to `chunk_gated_delta_rule_fwd_32_layout.h` so sparse aliases include their dependencies explicitly. Shared `Kernel` state and legacy methods remain in the original header.
- Fifty-seven sparse-only member definitions moved to out-of-class template definitions. A source audit confirmed that all 75 remaining legacy/shared method bodies are byte-identical and every moved body occurs exactly once with only member qualification and whitespace changes. No Stage, event, pipe, address, loop bound or statement order changed.

### Checks and environment limit

| Check | Result |
| --- | --- |
| Pre-refactor Ascend 950 single-operator package build | Passed after selecting the repository-required Catlass `3a6b66970ea1469fb566eb5f50afa9a469606e92` |
| Post-refactor Ascend 950 single-operator package build | Passed |
| Legacy/shared and moved-body source audit | Passed: 75 unchanged bodies, 57 sparse definitions moved once |
| `tests/compare_contract.py` | Passed |
| `git diff --check` | Passed |
| Run-package installation | Blocked: the active Python 3.12 environment has `fla_npu` but no `fla_npu_opp_manage`; incremental installation stopped before overwriting the base |
| Device accuracy, determinism, MSS and performance | Not run for this refactor because the freshly built package could not be installed in the active environment |

This is a code-organization change only. The successful device results from earlier sections are not represented as post-refactor regression evidence; a fresh install and the established `--repeat 1` lightweight matrix remain required before device validation can be claimed.

## 2026-12-09 chunk32 file-organization consolidation

- Reference: the final `gdn_fwd_chunk_64_dev` layout with `gdn_common.h` plus chunk-specific `pipeline`, `cube` and `vector` headers.
- `chunk_32_sparse/sparse_memory.h` moved to `op_kernel/internal/gdn_common.h`; sparse Cube/Vector primitives moved to `arch35/chunk_gated_delta_rule_fwd_chunk_32_{cube,vector}.h`; synchronization, Producer, Consumer and role dispatch were consolidated into `arch35/chunk_gated_delta_rule_fwd_chunk_32_pipeline.h`. The `chunk_32_sparse` directory is removed.
- The `Kernel` public interface, legacy grid-stride route, object member layout, public entry, host tiling and chunk64 implementation are unchanged. Following the reference pipeline, 25 short Producer/Consumer/synchronization wrappers were inlined and their declarations removed, leaving 39 of the original 64 member definitions. Short Vector load/cast forwarders were expanded at their call sites; the shared half-row FP32 NZ Fixpipe helper now owns its two parameterizations directly.
- Source audit passed: the 39 remaining pipeline members occur once in their original order, no removed wrapper declaration or call remains, all non-removed legacy tokens and the common memory contracts are unchanged, and every direct quoted include resolves. The inlined operations retain their original event IDs, pipes, conditions and local operation order.
- The new common/pipeline/Cube/Vector headers pass the repository `.clang-format` check; `git diff --check` and trailing-whitespace checks pass. An Ascend 950 build and device accuracy/performance regression were not run in the macOS development environment; earlier device results are not post-consolidation regression evidence.

### Consumer steady-state reorder

- The Consumer AIV steady loop now issues normalized K(i+1) before gate/beta preprocessing, normalized K(i+2) afterward, then computes Vb/Kbg(i+1), emits both VNewG halves of chunk i, preloads the normalized Q pair, prefetches gate/V(i+2), uploads the next operands, applies D and stores O. K/Q pair operations remain guarded by pair ownership and odd-tail bounds.
- Prologue, AIC scheduling, event IDs, buffer maps and drain order are unchanged. Source order assertions and `git diff --check` pass; device correctness and performance remain pending.

## 2026-12-10 Consumer decay alignment

- `PreparePipelineDecay()` no longer calls legacy `DecayOf()`. A chunk32-local `GateRatioSafe()` now reduces min/max over the valid prefix rows and rejects both absolute overflow and a range span above 80; lastEnergy is read at `rows-1`, matching the chunk64 contract. The zero-padded tail preserves the previous full-slot decay value.
- The necessary `V_S` synchronization remains. This change is not claimed to lower Scalar time: the range check itself reads two scalar results and lastEnergy adds another scalar read. Formatting, source assertions and `git diff --check` pass; Ascend 950 correctness and a paired PipeUtilization profile are pending.

### Sparse helper ownership

- The sparse Consumer now calls `GdnFwd32::Sparse::StoreOutput()` from `chunk_gated_delta_rule_fwd_chunk_32_vector.h`. Like chunk64, the caller selects the AIV's first row, valid rows and absolute token; the helper computes the public BSND offset and issues one `DataCopyPad`. The legacy `Kernel::StoreOutput()` and its callers are unchanged.
- Sparse-specific versions now own padded-NZ publication, 16-row half uploads, state-panel copies, hat/rstd export, initial-state issue and H GM stores. H readiness, initial H publication, empty-sequence state load/zero/store, H flush/drain and Producer's gate scalar read are implemented directly in the sparse pipeline without legacy lifecycle helpers. The Producer's old `DrainExport()` call was empty because its pipeline stores do not arm the legacy hat/A/H/beta flags; Consumer now drains only its own live H tile.
- The chunk32 padded-source stride, half-row destination gap, H output tile, StateAdd order and all event IDs remain unchanged. Pure address/count helpers (`ChunkRows`, `PipelineL1Index`, `GlobalPairs`, `RecordElem`, `StateElem`, `KeyOwner`) and alignment-aware `CopyGmToUbRelaxed`/`CopyGmNdToL1` remain shared.
- Source checks confirm that block size, source/destination strides, head-major offset arithmetic and empty-row suppression match the previous pipeline call. The legacy `chunk_gated_delta_rule_fwd_32.h` has zero diff. Formatting and `git diff --check` pass; device validation remains pending.

### Consumer K/Kbg mode-2 readiness

- K/Kbg readiness now uses `kPipeKbgPairDone=8`: both Consumer AIVs call `CrossCoreSetFlag<0x2, PIPE_MTE3>`, and the Consumer AIC performs one `CrossCoreWaitFlag<0x2, PIPE_MTE1>` before T loading and `T@Kbg`. Mode 2 completes the wait only after both AIVs report, preserving the previous two-half readiness requirement with one wait.
- ID 8 is within the documented 0–15 range for mode 2 and has no active mode-0/2/4 channel in this pipeline. Existing Producer mode-2 IDs 2/4 and legacy mode-4 `kFlagQk` remain unchanged. ID 6 was rejected because it collides with the active `kFlagO` mode-4 channel. Static checks and formatting pass; on-device synchronization and performance validation are pending.

### L0 conflict decoupling

- Removed the previous-O `M_MTE1(0)` wait from `RunPipelinePrepare()`. Previous APrime@VNew uses A1/B3/QS, while T@Kbg and T@Vb use A0/B0/B1/C0/C1, so these operations are resource-disjoint and may overlap. The wait is now consumed in `RunPipelineQs()` immediately before loading the second H panel into B3, the first actual resource conflict with previous O's VNew operand.
- The token chain was adjusted rather than only moving the wait: T@Vb now sets `M_MTE1(0)` in AfterWu immediately before W/A0 reuse, after the previous-O token was consumed at B3. This avoids an unconsumed double Set from previous O and current T@Vb. W@H-C1 no longer sets a separate token; C1's Fixpipe retires its Mmad, C2 issues directly on the ordered M pipe, and C2's token is consumed before D/A0. VNew sets only C2 FIX_MTE1(1), which covers C1 on the ordered FIX pipe and avoids aliasing W's event 0.
- Required waits remain for operand readiness, L0C accumulator reuse, D/A0 and B3 lifetime, cross-core K/Kbg/Q/H/V readiness, and final drains. The `M_MTE1(1)` D-C1 token remains before the next Prepare, preventing A0/B1 from being overwritten while D-C1 reads them.
- Source assertions confirm there is no previous-O wait in Prepare, the wait precedes the B3 load, C1 has no separate M_MTE1 token, and VNew sets only C2 FIX_MTE1(1). Formatting and `git diff --check` pass; device validation remains pending.

### Consumer-wide mode-2 synchronization

- All Consumer AIC/AIV CrossCore synchronization now uses mode 2. AIV-to-AIC readiness uses one base-ID Set per AIV and one AIC Wait; AIC-to-AIV readiness uses one AIC Set and one Wait on each AIV. Owner-specific mode-4 base/+16 pairs were removed from Consumer only. Producer mode-4 and cross-group mode-0 generation channels are unchanged.
- Consumer mode-2 IDs are now disjoint from mode-0 `{7,10,11,12,13,14,15}`: Vb=0, H0/H=1, O=2, P/P1=4, V/V1=5, D/D1=6, K/Kbg=8, QExp=9. H/P/V/D share IDs only within ordered two-half generations, whose Set and Wait sequences match; Vb and K/Kbg remain independent because their wait order differs.
- This is a synchronization-domain conversion, not a removal of K/Kbg, QExp, H, VNewG, D or O readiness requirements.
- An earlier mode-2 aggregation experiment timed out and was rolled back. This change does not establish that the timeout is resolved: synchronization stress, odd/even tails, empty chains, mode-0/mode-2 flag-ID overlap and on-device validation are still required before correctness or performance can be claimed.

### Chunk32 sparse Consumer gate candidate (pending Ascend950 measurements)

C0 reduces valid prefix lanes in registers before Exp and stores min/max in
FP32 EG[96:98] of the corresponding three-way gate slot. The Consumer never
reads the Producer-style unsafe count or exports G, so it skips both writes.
C1 reads the extrema after the existing V_S fence, with the same absolute and
span checks and last valid energy. No new allocation or cross-core event.
This removes the late prefix reload and separate reduction VF per AIV/chunk.

Local checks covered call sites and a 3,200-case host model of valid-row
selection and slot reuse (1–32 rows). Device compilation and accuracy remain
pending. Compare baseline and candidate on chunk32 slim, packed empty/tail
chains, and prefix extremes around ±80 and span 80. After accuracy, compare
both chunk32 perf cases under identical warmup and sampling settings using
msprof op_summary Task Duration(us). Confirm sparse dispatch in both runs.

### Chunk32 sparse StateAdd writeback candidate

Each 512-element group issues four contiguous FP32 stores, packs four BF16
vectors, then issues four contiguous BF16 stores. Both D waits and the early
H1 release remain unchanged. On the last chunk only the final output image
is written. Per Consumer AIV this saves 16 KiB of BF16 writes for FP32 output
or 32 KiB of FP32 writes for BF16 output.
A host C++ mock compared the original and new VF for both halves and all
three write modes, including untouched buffers. All six checks passed.
Verify both final dtypes and single/multi-chunk chains on device. Compare
against the gate-only candidate and inspect register spills and VEC duration.

### Chunk32 sparse normalized K/Q exchange (baseline 78952158)

User profile for block 1 shows AIV MTE2 497.88/539.74 us and Scalar
359.77/359.99 us. These counters include overlapping work. The matching
op_summary duration and model shape are unavailable.

1. Each Producer K/Q record now uses two strided UB-to-GM commands instead
   of one flat command. The Consumer reads a contiguous 4096-byte range
   with eight padded UB destinations. GM writes drop by 512 bytes per
   chunk/head across K and Q. Record pitch and workspace offsets stay fixed.
2. For chunks 2 onward, issue Q immediately after K readiness is signaled.
   Reuse the record address, parity and credit predicate. Q still waits
   for its previous Vector reader and its Producer publication. Gate/V
   prefetch and both D/H generations retain their relative order.

Host C++ DMA emulation matched both original 16-row UB images including
padding and checked the unused record tail. A slot and credit model passed
3611 chain schedules including empty chains. Source event counts matched.
No device build or timing locally. On Ascend950 run chunk32 slim plus
packed tails and exports before profiling the same input as the baseline.
Compare Task Duration(us), Producer MTE3 and Consumer MTE2/Scalar. Check
whether the extra Producer submission offsets the Consumer benefit.
