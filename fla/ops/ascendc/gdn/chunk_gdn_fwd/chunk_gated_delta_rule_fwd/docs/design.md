# Arch35 Sparse GDN Forward Design

方案设计规则版本：V2

## 1. Scope

This implementation targets Ascend 950 / arch35, BF16 Q/K/V, FP32 gate/beta, `K=V=128`, and low parallelism `B*Hv <= AIC/2`. The public ACLNN ABI and ten-element Python result are unchanged. Every chain has one Producer group and one Consumer group; there is no serial scheduling mode.

The Producer computes KKT, complete 64x64 Vector inverses, QKT and masked attention APrime. It does not compute Kbg/Vb or W/U. Consumer recomputes W/U and fuses `U-W@S` directly in L0C. Internal T, normalized Q/K and APrime workspace records, final O and requested final_state reach GM.

## 2. Producer: parity-owned full chunks

AIV0 owns even chunks and AIV1 owns odd chunks. Each owner processes all 64 rows of its chunk; there is no upper/lower 32-row split. For pair iteration `i`:

```text
AIV0: preprocess(2i+2), load(2i+4), inverse(2i),   QKMask(2i)
AIV1: preprocess(2i+3), load(2i+5), inverse(2i+1), QKMask(2i+1)
AIC:  KKT(2i), KKT(2i+1), QKT(2i), QKT(2i+1)
```

Invalid chunk indices are skipped. Before iteration zero, each active AIV loads and preprocesses its first chunk and loads its second chunk. `preprocess` covers normalized K, gate/beta cumulative ratios and normalized Q. Raw K/G/beta/Q movement is independent MTE2 work for the following round's preprocess.

For a chunk owned in pair `r`, preprocess occurs in pair `r-1`; KKT, inverse, QKT and QKMask all complete in pair `r`. KKT and QKT Fixpipe the complete 64x64 FP32 result only to the owner AIV. AIC waits for the corresponding APrime publication before advancing, which releases the single KKT/QK UB targets and provides backpressure.

## 3. Complete 64x64 Vector inverse

For unit-lower-triangular `M=I-L`, the owner AIV builds the complete strict-lower FP32 matrix `L` from KKT, beta and the shared gate-ratio matrix, then evaluates:

```text
X[row] = I[row] + sum(L[row,col] * X[col], col < row)
T = cast_bf16(X)
```

Forward substitution runs entirely on 64-lane Vector registers in eight groups of eight rows. Earlier X rows are read from UB. No diagonal blocks, L10 leaf, FP32 Cube GEMM or coupling intermediate exist.

A complete 64x64 FP32 identity matrix is initialized once in `ubEye_` during `ProducerRole::Init`. Every inverse group loads its eight initial rows from this persistent buffer; identity elements are not regenerated with Compare/Select inside the inverse loop.

The owner writes all valid rows of the complete T directly to the internal `args.a` allocation. T is not a public output. QKMask uses the same gate-ratio matrix as the inverse and writes one complete 64x64 BF16 NZ APrime tile.

## 4. Buffer lifetime and reuse

Buffer indices use the owner-local pair index `chunk/2`, not global `chunk&1`:

- Raw K/Q and normalized K/Q use two slots selected by `pair&1`.
- K/Q in L1 use three slots selected by `pair%3`, protecting current KKT/QKT operands from the next preprocess.
- Gate/beta records use three slots selected by `pair%3`: current inverse, next preprocess and the load for the following preprocess.
- Full 64x64 FP32 gate ratios use two slots selected by `pair&1`; inverse and QKMask consume the current slot while preprocess fills the other.

Normalized K/Q UB is reused as inverse workspace in the opposite pipeline phase. Preprocess fills slot `(i+1)&1`, while inverse and QKMask use slot `i&1`. The FP32 lower matrix occupies normalized-K storage and the inverse X occupies normalized-Q storage. After substitution, L is dead, so its two 8 KiB halves hold BF16 T and APrime.

MTE3-to-Vector events are slot-specific rather than full-pipe drains. Input events 0/1 are set after each preprocess's K/Q L1 uploads and consumed only by that chunk's inverse. Output events 2/3 are set after T/APrime stores and consumed by preprocess two pairs later, before the same slot is reused. A chain tail waits only the final one or two unconsumed output events. Consequently, inverse in one slot does not drain preprocess uploads in the other slot.

Producer UB occupies 216 KiB per AIV, including the persistent 16 KiB identity matrix, within the 248 KiB budget. Producer L1 occupies 96 KiB for three full K slots and three full Q slots. No FP32 inverse records remain in L1.

## 5. Normalized Q/K exchange

Producer preprocess always performs L2Norm and writes each full 64x128 normalized Q/K tile to independent BF16 NZ GM workspace records at `normalizedQKOffset`; K storage follows Q storage. There is one record per global chunk and key head, so no Consumer acknowledgement is required before Producer reuses its on-chip slots.

K and Q readiness use independent AIV mode-0 generations per pair: K alternates IDs 10/11 and Q alternates 14/15. Each Producer AIV publishes its mode-4 K/Q L1-ready event immediately after the corresponding UB-to-L1 copy, then publishes mode-0 GM readiness after the UB-to-GM store. Each channel waits only before reusing its pair-2 flag generation and drains at most its final two generations. Short and empty chains publish dummy generations on both channels.

Consumer first prepares G/Beta and Vb. At each even chunk, both Consumer AIVs join K readiness and issue the even K GM transfer before joining Q readiness and issuing the even Q transfer; this lets the K read overlap delayed Q computation. They then issue the odd K/Q transfers without another generation join. The even chunk is consumed first, and the following odd chunk consumes its already-issued transfer. Invalid even chunks join both channels without loading. Consumer never repeats L2Norm; it only applies gate energy and beta to the normalized inputs.

K and Q have independent MTE2-to-Vector readiness events. K's UB-to-L1 MTE3 is issued before Kbg without waiting for Q. Kbg and QExp use separate V_MTE3 events for their W/QExp uploads, and W/OSB releases are tracked separately. K's input upload is awaited only before that UB is overwritten or at chain teardown.

## 6. Consumer: prepare in L1, then fuse W/U and FwdO

While Producer computes KKT/inverse/QKT, Consumer prepares:

```text
Kbg = -normalizedK * beta * energy
Vb  = V * beta
```

Kbg is negative so Cube accumulation computes `U-trueW@S` without a separate Vector subtraction. Once T is ready, Consumer AIC loads its valid GM rows and performs:

```text
W = T @ Kbg                  // W = -trueW
U = T @ Vb                   // keep U in L0C
accumulate W @ S into U      // vnew = U - trueW@S
O = APrime @ vnew + QExp @ S // accumulate in L0C
D = K^T @ (vnew * decay)
```

Gate/Beta use three modulo-3 UB slots. The prologue loads gates 0 and 1; iteration i issues gate i+2 before computing the already-loaded gate i+1. Gate readiness is published before the i+2 and V MTE2 work, so the gate-compute wait covers neither newer transfer. The third slot preserves the gate lifetime through PrepareRightDecay while future loads are in flight. Next-chunk Q/K GM loads remain immediately after gate preparation, with even chunks issuing the even/odd pair back-to-back. Next-chunk Vb and Kbg are computed during Prepare, with U/K/W uploaded after both current Right panels are published. QExp(i+1) is computed and uploaded after Right-C2 and before StateAdd-C1; Decay(i+1) is computed between the two StateAdd panels.

All state-dependent Consumer data use two 64-column panels. T@Kbg and the full U=T@Vb run in RunCubePrepare before QS and independently of H; Each L0C accumulator has an independent FIX_M release, consumed only before the next GEMM that reinitializes the same region. The steady Cube order is QS-C1, QS-C2, W@S-C1, W@S-C2, D-C1, D-C2, then one full APrime@VNew. QS-C1 waits QExp and H-C1; QS-C2 then loads H-C2 into l0B1, which W@S-C2 reuses. D-C1 waits only Right-C1; APrime loads independently into l0A1, then D-C2 waits Right-C2, loads its own B and prefetches full VNew, so the full O reuses APrime/VNew without another L1-to-L0 load. VNew initializes its full 64x128 accumulator with one U GEMM and accumulates W@S by panel. Full Vb is prefetched into l0B0 during T@Kbg. D uses two 32 KiB regions of l0C1, W uses l0C2, and QS/O use l0C3, so the next round's W/U remains independent of the previous D Fixpipe. AIV computes next Vb/Kbg during Prepare, publishes both current Right panels before next-chunk U/K/W and QExp uploads, applies D-C1 and uploads H-C1, prepares the next decay, applies D-C2 and uploads H-C2, then stores the full O. FP32 state decay and the BF16 mirror follow the same column order, with existing AIV row partitioning unchanged. VNew-C1/C2 L1 readiness is awaited before the full O; VNew, W, O and the two D panels release their accumulators independently for the next chunk.

## 7. Synchronization

Cube helpers only issue loads, Mmad and Fixpipe. ProducerRole and ConsumerRole explicitly orchestrate all MTE1_M, M_MTE1, M_FIX, FIX_M and FIX_MTE1 events; compute primitives do not hide data movement or synchronization. QExp has its own mode-4 AIV-to-AIC ready event, consumed before QS-C1 loads it. FIX_M releases are region-specific: 0 for U/VNew, 1 for W, 2 for QS/O, 3 for D-C1 and 4 for D-C2. Each is primed at pipeline entry, set after its region's final Fixpipe, awaited before the next initialization of that region and drained at pipeline exit. QS-C2 publishes one M_MTE1(0) release for both ordered QS GEMMs. D-C1 uses M_MTE1(0) to release its B bank for the VNew prefetch, while D-C2 publishes M_MTE1(1) for the final O.

Mode-4 ownership is chunk-relative:

- `kProdK` / `kProdQ`: the owner has published full normalized K/Q to L1; AIC waits only for that owner.
- `kProdKkt` / `kProdQK`: AIC has delivered a full 64x64 result to the owner AIV.

Mode-2 pair completion is lane-aggregated:

- `kProdTPairDoneFlag`: each AIV sets after its lane's T UB->GM store; one AIC wait (idle MTE2 queue) covers both lanes of the pair.
- `kProdAPairDoneFlag`: same shape for APrime; the AIC waits on FIX so the next pair's KKT/QK FixF32 stays behind both AIVs' UB consumption.

T and APrime mode-0 generations are pair-granular: every AIC joins once per pair; the producer drains a pair generation two pairs after its set (pairs 0/1 set freely, pair 2 drains pair 0). The consumer AIC joins before the even chunk and loads both lanes' T (and APrime) tiles back-to-back, like the AIV's normalized K/Q pair loads. T and APrime each keep one L1 slot per pair lane. Their cross-pair reuse uses independent local MTE1_MTE2 releases: T uses IDs 0/1 and APrime uses IDs 2/3. Each slot's LoadA sets its release, and each next-pair GM-to-L1 copy waits only for the matching slot before overwriting it; the chain tail drains the final one or two releases. An odd chunk count leaves the last pair without an odd lane, which the idle producer AIV still joins in mode-2. Short and empty chains still join every valid global generation.

## 8. Numeric order

KKT, QKT, gate processing, gate ratios and the complete inverse remain FP32. Inverse clamping is applied only while constructing L; the shared QKMask ratio remains unmodified. T and APrime are BF16. Consumer W/U and subsequent Cube operations use BF16 inputs with FP32 accumulation. Kbg's negation changes only representation: `U + (-trueW)@S` is algebraically identical to `U - trueW@S`.

## 9. Chunk32 low-parallelism producer/consumer route

### 9.1 Scope and task mapping

This route changes no public interface, CPU golden, numerical formula or output ownership. For fixed length, `chainCount=B*Hv`; for packed input, `chainCount=sequenceCount*Hv`. When `chainCount<=AIC/2`, host launches exactly `2*chainCount` MIX groups. Group `2*i` is the Producer and group `2*i+1` is the Consumer of chain `i=(sequence,hv)`. Other shapes retain the upstream grid-stride single-group implementation, including the `00e7284e` packed-task mapping.

`maxChunks=ceil(T/32)` is the common synchronization round bound and `totalChunks` is the packed sum of per-sequence chunk counts. Empty sequences remain real Consumer chains and are not compacted out of `taskCount`: they join normal cross-core generations but skip actual KKT/inverse/H/O computation, while Consumer AIV writes their initial or zero final state. Both roles iterate all global generations for short and empty chains. Existing fast/general templates, export bits, GVA mapping, `egUseDiff_`, stateVFirst and H-export lifetime rules remain active.

### 9.2 Stage and workspace layout

| Stage | Group / unit | Operation | Result |
| --- | --- | --- | --- |
| P0 | Producer parity-owner AIV | Raw Q/K/gate/beta load, L2 normalization and public L2/gate/beta exports | Padded normalized K/Q NZ in local L1 and GM |
| P1 | Producer AIC | `KKT=K@K^T`, `QKT=Q@K^T`; BF16 inputs and FP32 accumulation | FP32 KKT/QK in owner AIV UB |
| P2 | Producer owner AIV | Safe gate-ratio selection, 32x32 inverse, causal mask and public A export | BF16 T/APrime GM records |
| C0 | Consumer parity-owner AIV | Load normalized K/Q and raw V/gate/beta; recompute sigmoid/cumsum and derive Kbg/QExp/Vb | Consumer-local L1 operands |
| C1 | Consumer AIC + both AIV | `U=T@Vb`, `W=T@Kbg`, `VNew=U+W@H` | VNew/VNewG and recurrent state |
| C2 | Consumer AIC + both AIV | `O=APrime@VNew+QExp@H`, `D=K^T@VNewG` | Public O/H/final state |

Producer and Consumer retain the existing UB/L1/L0 absolute maps. The pipeline adds only GM workspace; public A remains optional and is never used as the T exchange buffer. Normalized Q/K records preserve the current 32-row padded-NZ UB representation: eight panels, each with 32 data blocks and one 32-byte bank pad, totaling 8448 bytes. This avoids the tight-NZ stride mismatch in the earlier abandoned implementation.

With `R=totalChunks*Hv`, byte regions are `[0,8448R)` for Q, `[8448R,16896R)` for K, `[16896R,18944R)` for T and `[18944R,20992R)` for APrime. Records are chunk-major and head-second; varlen uses the same packed chunk prefix as H export. Every record has one producer and one consumer, so no GM overwrite acknowledgement is needed. Only flag-generation credits and Consumer L1 slots require release tracking.

### 9.3 Synchronization and lifetime

Mode-4 remains group-local and owner-specific. AIV publishes base IDs to its AIC; AIC waits or publishes with the existing owner `+16` convention. Cross-group mode-0 production and consumption use separate set/wait sites.

| Channel | IDs / scope | Producer | Consumer |
| --- | --- | --- | --- |
| normalized K/Q | AIV mode-0 K `{10,11}`, Q `{14,15}`, selected by `pair&1` | MTE3 set after the padded-NZ GM store; pair `p>=2` first drains `p-2` | Both AIVs join once per global pair on MTE2, then return `p+2` credit when present |
| T pair | AIC mode-0 `{7,12}` | MTE2 set after mode-2 aggregates both owner AIV stores | AIC joins before even/odd GM loads and returns `p+2` |
| APrime pair | AIC mode-0 `{13,14}` | FIX set after mode-2 aggregation and KKT/QK UB backpressure | AIC joins before the pair GM loads and returns `p+2` |
| T/APrime pair completion | Producer mode-2 flags 2/4 | Each valid AIV posts after its store; AIV1 posts an odd-tail dummy | Producer AIC waits once per valid local pair |

Consumer primes generations 0/1; Producer drains the final one or two generations. Dummy rounds contain no GM access but retain the same credit order. Consumer T/APrime L1 slots use parity. `MTE2_MTE1{0,1}` and `{2,3}` are ready events; `MTE1_MTE2{0,1}` and `{2,3}` are independent releases after the final L1-to-L0 read. A later same-slot GM copy waits only its matching release, and the chain tail drains the final active slots.

Consumer uses the existing `WaitHForWH`, H-export and `DrainExport` behavior. Producer writes hats/rstd/g_cumsum/beta_eff/A; Consumer writes O/H/final_state. Consumer Kbg/QExp are computed from BF16 normalized records, adding one BF16 rounding relative to the original register-local scaling. All other formulas and FP32 state accumulation order are unchanged.

### 9.4 Schedule

```text
Producer AIV lane s:
  if chunk s exists: load(s), normalize/publish K/Q(s)
  for c=s; c<localChunks; c+=2:
    if c+2 exists: issue raw load(c+2)
    wait local KKT(c) -> write T(c) -> set mode-2 T
    wait local QK(c)  -> write APrime(c) -> set mode-2 APrime
    if c+2 exists: normalize/publish K/Q(c+2)
  publish dummy normalized K/Q generations and drain final credits/exports

Producer AIC:
  for p=0..globalPairs-1:
    if p>=2: wait T/APrime credits for p-2
    run KKT/QK for valid chunks 2p and 2p+1
    for a local pair: wait both T stores, set global T(p),
                      wait both APrime stores, set global APrime(p)
    otherwise: set dummy T/APrime(p)
  drain final credits and local L0 events

Consumer AIV lane s:
  prime normalized K/Q pair 0/1 and join pair 0
  load the first owned normalized/V/gate/beta chunk when present
  initialize state; publish local K/Vb/Kbg/QExp; upload initial H
  for c=0..maxChunks-1:
    for a valid c: wait VNew, compute VNew/VNewG
    at even c: join the next normalized pair and issue owned c+2/c+3 loads
    for a valid c: wait D, update/upload H, publish owned c+2 operands,
                   wait O and store this AIV's output half
  an empty chain writes initial/zero state; drain exports and write final state

Consumer AIC:
  prime T/APrime pair 0/1 and local L0 events
  for c=0..maxChunks-1:
    at even c: join T(pair(c)) and issue valid even/odd GM-to-L1 loads
    for a valid c:
      wait local operands and T readiness; queue U/W
      at even c: join APrime and issue its pair loads
      W@H/VNew -> QExp@H/D -> APrime@VNew -> O
      set per-slot T/APrime releases after their last L0 reads
  drain final slot releases and local L0 events
```
