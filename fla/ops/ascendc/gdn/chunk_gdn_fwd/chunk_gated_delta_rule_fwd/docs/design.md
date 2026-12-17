# Arch35 Chunk64 Sparse GDN Forward Design

方案设计规则版本：V2。接口、shape、dtype 和支持范围以 [api.md](api.md) 为准。

## 1. 目标

本实现只覆盖 Ascend 950 / arch35 的 chunk64 融合路径：BF16 Q/K/V，FP32 gate/beta，
`K=V=128`，`Hv/Hk` 为任意正整数，`a_log`/`dt_bias` 为空，`o` 连续；要求
`useExp2=false`。Q/K L2Norm 和 beta sigmoid 可独立开关。关闭 L2Norm 时只执行 BF16 ND 到 NZ 的重排，关闭 sigmoid 时两个阶段均直接读取 beta。公开 ACLNN ABI 和
Python 十元组返回不变；不匹配条件的调用保留 main 的 prepare/H/O 或 Phase6 分派。

调用链为 `npu_chunk_gated_delta_rule_fwd` → `aclnnChunkGatedDeltaRuleFwd` →
`l0op::ChunkGatedDeltaRuleFwdFused` → TilingKey 64。每个 `(sequence, hv)` 是一条 chain：
Producer group 计算 KKT、完整 64x64 Vector 逆、QKT 和 APrime；Consumer group 重算 W/U，
在 L0C 内融合 `U - trueW @ S`，并完成 O、状态衰减和可选导出。内部 T、normalized Q/K、
APrime 走 GM workspace。

性能目标是同条件下不劣于 main 的 A5 prepare/H/O 组合；目标模型场景、基线、测量配置和
结果按 PR 验收记录维护，不在本文重复。

## 2. Stage 0–N 完整详设

### 2.1 全局符号与任务映射

- `Nchains`：dense 为 `B*Hv`，varlen 为 `Nseq*Hv`；每个 chain 对应一个 `(sequence, hv)`。
- `chunksPerChain`：该 sequence 的 chunk 数；varlen 由 `cu_seqlens` 推导，dense 为
  `ceil(T/64)`。
- `globalPairs = ceil(chunksPerChain/2)`；pair `p` 覆盖 chunk `2p`（even lane）和 `2p+1`
  （odd lane）。AIV0 负责 even lane，AIV1 负责 odd lane。
- `Npairs = min(Nchains, AIC/2)`；`launchGroups = 2*Npairs`。chain 数超过可用 pair 时，
  同一 pair 依次处理后续 chain set；末尾空闲 pair 仍参与全局 flag generation。
- `chunkSize=64`、`K=V=128`；`B/Hk/Hv/T` 为正，`Hv % Hk == 0`。

以 `B=1, Hv=14, T=8192` 为例：`Nchains=14`，每链 128 个 chunk，`globalPairs=64`；
若 `AIC/2 >= 14`，则 `launchGroups=28`。

### 2.2 Stage 结果表

| Stage | 执行单元 | 功能 | 主要空间 |
| --- | --- | --- | --- |
| 0 | Host | tiling、launch、workspace 规划 | tiling data、GM workspace |
| 1 | Producer AIV | preprocess、L2Norm、gate ratio、inverse、QKMask | UB 248 KiB/AIV |
| 2 | Producer AIC | KKT、QKT | L1 192 KiB、L0A/B/C |
| 3 | Consumer AIV | gate/beta、Kbg/Vb、QExp、decay、状态更新、O/H 导出 | UB 224 KiB/AIV |
| 4 | Consumer AIC | W/U、QS、W@S、D、O | L1 272 KiB、L0A/B/C |
| 5 | Tail | tail T、空链、奇数 chunk、资源 drain | GM/flag |

### Stage 0：Host，tiling 与 workspace

arch35 的 Host 和 Kernel 共用 `chunk_gated_delta_rule_fwd_arch35_tiling_key.h`。
模板参数由 `D_T_Q`（输入 Q 的 dtype）和 `ROUTE`（显式列出 1、2、32、64、301）组成；
host 根据输入 descriptor 和 shape/属性得到参数后调用
`GET_TPL_TILING_KEY(D_T_Q, route)`。`ASCENDC_TPL_SEL` 为每个设备镜像选择实际 Q dtype，
并仅在 Q 为 BF16 且初态类型为 FP32 或 BF16 时选择 B30 路径（301）。
Kernel 通过 `if constexpr` 在编译期选择实现，各实例沿用 MIX AIC 1:2 和原有 tiling 数据布局。

tiling 选择 TilingKey 64，`blockDim = launchGroups`，`SetScheduleMode(1)`。workspace 布局固定为：

| 区域 | 起始 offset | 大小 | 内容 |
| --- | --- | --- | --- |
| APrime | 0 | `chunkCount*Hv*64*64*2` B | 每个 chunk/hv 的 BF16 NZ APrime |
| normalized Q | `aPrimeBytes` | `chunkCount*Hk*64*128*2` B | 每个 chunk/hk 的 BF16 NZ QHat |
| normalized K | `aPrimeBytes + normQBytes` | 同 normalized Q | 每个 chunk/hk 的 BF16 NZ KHat |
| lib API | user workspace 末尾 | `GetLibApiWorkSpaceSize()` | 平台保留 |

`td.workspaceOffset = 0`，`td.normalizedQKOffset = aPrimeBytes`，
`td.workspaceBytes = aPrimeBytes + 2*normQBytes`；总 workspace 再加平台保留大小。
三个区域都是 8 KiB 对齐的整数倍，因此不需要额外 padding。APrime 和 normalized Q/K 的每个
record 都按 global chunk 唯一，Producer 覆盖本地 UB/L1 slot 前不等待 Consumer ack。
GVA 下同一 K 头对应多个连续的 V 头。每组首个 V 头负责将 normalized Q/K 写入共享 GM，
其余 V 头仍执行本地 L1 上传和全局 K/Q 同步。链按 V 头递增分配，首个写入者与读取者处于
同一轮或更早一轮，后续轮次复用已发布的记录。

### Stage 1：Producer AIV，preprocess、inverse 与 QKMask

AIV0 拥有 even chunk，AIV1 拥有 odd chunk；每个 owner 处理完整 64 行，不做上下 32 行拆分。
pair 迭代 `i` 的稳定顺序为：

```text
AIV0: preprocess(2i+2), load(2i+4), inverse(2i),   QKMask(2i)
AIV1: preprocess(2i+3), load(2i+5), inverse(2i+1), QKMask(2i+1)
AIC:  KKT(2i), KKT(2i+1), QKT(2i), QKT(2i+1)
```

无效 chunk index 跳过。迭代 0 之前，每个 active AIV 先加载并 preprocess 自己的第一个 chunk，
再加载第二个 chunk。`preprocess` 覆盖 normalized K、gate/beta 累积 ratio 和 normalized Q；
raw K/G/beta/Q 的搬运是下一轮 preprocess 的独立 MTE2 工作。

Vector 计算语义：

```text
M      = I - L
X[row] = I[row] + sum(L[row,col] * X[col], col < row)
T      = cast_bf16(X)
APrime = QKMask(QKT)                     // BF16 NZ, 共享 gate ratio 和 causal mask
```

forward substitution 在 64-lane Vector 上分八组、每组八行完成；前面已算出的 X 行从 UB 读取。
`L` 只在构造时 clamp，QKMask 使用的共享 ratio 不 clamp。T 是内部结果，不是公开输出。

Buffer 生命周期：

- raw K/Q、normalized K/Q 各两份，按 `pair&1` 选择。preprocess 填 `(i+1)&1`，inverse/QKMask
  消费 `i&1`；normalized K slot 同时作为 FP32 `L`，normalized Q slot 作为 FP32 `X`，两者在
  L1/GM copy 发出后死亡。
- T/APrime 使用私有 `kPUbOut` 双 slot（每 slot 16 KiB：T 前 8 KiB、APrime 后 8 KiB），不再借用
  normalized K 的死区。其 MTE3→Vector drain 在 Producer AIV 主循环的求逆之后、
  BF16 转换之前等待 pair-2 的 store。
- K/Q L1 各六个 16 KiB slot，slot 由 `ProducerL1Slot(chunk)=((chunk>>1)%3)*2+(chunk&1)` 选择；
  同一 slot 三 pair 后复用，复用前已被该 generation 的 `AivWait(kProdKkt/kProdQK)` 保护。
- Producer UB 合计 248 KiB/AIV（含 16 KiB identity）；L1 合计 192 KiB（6 K + 6 Q）。

同步：

- `kProdK=8` / `kProdQ=9`：owner AIV 在 normalized K/Q 的 UB→L1 copy 后发布 mode-4 事件；
  AIC 只等待该 owner。
- normalized K/Q 的 mode-0 generation：K 使用 10/11，Q 使用 14/15；Producer 在 pair `p` 发布，
  并在 pair `p-2` 的 drain 之后复用 ID。Consumer 在链首 prime pair 0/1，每次 wait 后在同一个
  MTE2 pipe 上返回 pair+2 的 credit。
- MTE3→Vector 输入事件 0/1 在本 chunk 的 K/Q L1 upload 后设置，只被该 chunk 的 inverse 消费；
  输出事件 2/3 在 T/APrime store 后设置，被两 pair 后的同一 slot 复用消费，链尾只 drain 最后
  一到两个未消费事件。

### Stage 2：Producer AIC，KKT 与 QKT

AIC 对每个有效 chunk 执行：

```text
KKT = K_hat @ K_hat^T                    // 64x64, FP32
QKT = Q_hat @ K_hat^T                    // 64x64, FP32
```

每个 pair 的顺序是 KKT(2i)、KKT(2i+1)、QKT(2i)、QKT(2i+1)：AIC 先等待 owner 的
`kProdK`/`kProdQ`，从该 owner 的 L1 K/Q slot 加载，MMAD 以 64x64x128 FP32 累加，FixF32 只写回
owner AIV 的 `ubKkt_`/`ubQk_`，然后向 owner 发布 `kProdKkt=1`/`kProdQK=10`。KKT/QKT 共用 L0C
区域和 `FIX_M(0)` release，pipeline 入口 prime、出口 drain。

Pair 完成和 T/APrime 交换：

- `kProdTPairDoneFlag=2` / `kProdAPairDoneFlag=4`：每个 AIV 在自己的 T/APrime UB→GM store 后
  用 mode-2 设置；一次 AIC wait 覆盖 pair 的两个 lane。AIC 在 KKT/QKT 后先等待 T pair 完成并
  发布 T mode-0 generation，再等待 APrime pair 完成并发布 APrime generation；FIX 上的 APrime
  wait 保证下一 pair 的 FixF32 不会越过两个 AIV 的消费。
- T/APrime 的 mode-0 generation 是 pair 粒度：AIC 每 pair join 一次，Producer 在 pair `p` 发布
  并在 pair `p-2` 的 drain 后复用 ID；Consumer AIC 在 even chunk 之前 join，并连续加载两个
  lane 的 T/APrime tile。T 和 APrime 在 Consumer L1 各有一份 per-lane slot，复用由独立的
  `MTE1_MTE2(0/1)` 和 `(2/3)` release 保护。
- 短链和空链仍对每个全局 generation 执行 set/join；odd chunk count 时 idle Producer AIV 也
  join mode-2，保证 AIC 的等待有对应方。

### Stage 3：Consumer AIV，Prepare

Consumer AIV 在 Producer 计算 KKT/inverse/QKT 的同时准备：

```text
Kbg = -K_hat * beta * energy
Vb  = V * beta
```

Gate/beta 使用三个 modulo-3 UB slot：prologue 加载 gate 0/1；迭代 `i` 在计算已加载的 `i+1`
之前发出 `i+2` 的加载；gate readiness 在 `i+2` 和 V MTE2 工作之前发布，因此 gate-compute wait
不覆盖更新的搬运。第三个 slot 保护 `PrepareRightDecay` 期间 gate 的生命周期。

下一 chunk 的 Q/K GM load 紧跟在 gate 准备之后，even chunk 连续发出 even/odd 对。下一 chunk 的
Vb/Kbg 在 Prepare 阶段计算；U/K/W 在两个 current Right panel 发布后上传。`QExp(i+1)` 在
Right-C2 之后、StateAdd-C1 之前计算并上传；`Decay(i+1)` 在两个 StateAdd panel 之间计算。
状态相关数据使用两个 64-column panel；`[V,K]` state 的 QS/W@S 读取 full-K 的 64-row V band，
具体 load 参数为 `mStartPosition=0/4`、`mStep=4`、`kStep=8`、`srcStride=8`、`dstStride=4`、
`ifTranspose=false`。

Consumer AIV 的 mode-4 发布：

| 事件 | ID | 含义 |
| --- | --- | --- |
| `kConsRight` / `kConsRight1` | 2 / 8 | current state 第 1/2 个 64-column panel 就绪 |
| `kConsW` | 3 | W 已写入 L1 |
| `kConsU` | 11 | U 已写入 L1 |
| `kConsS` / `kConsS1` | 10 / 0 | H 第 1/2 个 panel 就绪 |
| `kConsD` / `kConsD1` | 4 / 4 | D-C1/D-C2 已写回 UB（同一 mode-4 通道，按序） |
| `kConsP` / `kConsP1` | 6 / 9 | v_new 第 1/2 半就绪 |
| `kConsOL` | 5 | O 的 L1 结果就绪 |
| `kConsQExp` | 7 | QExp 已写入 L1 |
| `kConsTailT` | 12 | tail T padding 已清零（MTE2 顺序） |

Consumer 内部 event：V ready `{3,6}`、gate readiness `7`、V→MTE2 release `{1,2}`、
Q→MTE2 release `{3,4}`、APrime→MTE2 release `{2,3}`。

### Stage 4：Consumer AIC，Cube、状态更新与导出

Cube 语义：

```text
W      = T @ Kbg          // W = -trueW
U      = T @ Vb
VNew   = U + W @ S        // = U - trueW @ S，L0C 内累加
O      = APrime @ VNew + QExp @ S
D      = K^T @ (VNew * decay)
```

`T@Kbg` 和完整 `U=T@Vb` 在 `RunCubePrepare` 中完成，独立于 H；`T@Vb` 的 L0C accumulator 保持到
`W@S` 累加完成。QS 先于 `W@S` 发出，`APrime` 在 bank1 与 QExp 共存，因此 QS 的 A operand load
不等待 `T@Vb`，也不会覆盖 APrime。`D` 按 `[K,V]`/`[V,K]` 选择左操作数；`[V,K]` 在 D-C1 前
等待 Right-C1 和 Right-C2，D-C2 复用同一左操作数。

L0C accumulator 释放使用独立 `FIX_M` event，pipeline 入口 prime、出口 drain：

| Event ID | 保护区域 |
| --- | --- |
| 0 | `T@Vb + W@S`（U/VNew） |
| 1 | `T@Kbg`（W） |
| 2 / 5 | QS/O 的 chunk parity accumulator（`l0CQS_[0/1]`） |
| 3 | D-C1 |
| 4 | D-C2 |

MTE1→MTE2 release：T 使用 `{0,1}`，APrime 使用 `{2,3}`；每个 slot 的 LoadA 设置 release，
下一次 GM→L1 copy 只等待对应 slot。QS 的两个 GEMM 由 M pipe 保序，O 累加消费其结果，因此 QS
不额外发布 `M_MTE1`；D-C1 用 `M_MTE1(0)` 释放 B bank 给 VNew prefetch，D-C2 发布
`M_MTE1(1)` 给最终 O。

状态更新与输出：FP32 state 做 decay，BF16 mirror 按同样的 64-column 顺序更新；D-C1/C2 通过
`StateAddD64VF` 应用。O 在 `L1VNew` 两个半区就绪后整块写回。`final_state`、`h`、
`g_cumsum`、`A`、`beta_eff`、`q_hat/k_hat` 和 `q_rstd/k_rstd` 按 [api.md](api.md) 的开关和
shape 导出；默认只写 `o`/`final_state`。

### Stage 5：Tail，空链和 teardown

- 短链和空链在两个 normalized K/Q channel 上发布 dummy generation；末尾空闲 pair 仍 join 全局
  generation，因此不会出现缺少对应方的 wait/set。
- odd chunk count 的最后一个 pair 没有 odd lane，idle Producer AIV 仍 join mode-2；`LoadT` 只读
  tail 的有效行。
- tail T padding：两个 Consumer AIV 各自清零 parity 选择的 L1 T slot 的一半并发布
  `kConsTailT`；even-lane AIC 在 `PIPE_MTE2` 等待两个发布后加载该 tail。chunk 0 在 prologue
  清零；之后的 tail 在前一 chunk 的 Consumer AIV 预取开始时清零，位于 `RunAivAfterWu` 等待 current
  P/D/O 之前，不引入循环等待。
- teardown：Producer drain 最后的一到两个 output MTE3 事件；Consumer drain 最后的 T/APrime
  MTE1_MTE2 release；mode-0 credit 在最后一个 global generation 停止；L0C FIX_M、MTE1_M、
  FIX_MTE1 和 mode-4 事件在 pipeline 出口按固定顺序 drain。

### 2.3 数值顺序

KKT、QKT、gate 处理、gate ratio 和完整 inverse 保持 FP32；inverse clamp 只作用于构造 L，
QKMask 共享 ratio 不做 clamp。T 和 APrime 为 BF16；Consumer 的 W/U 及后续 Cube 使用 BF16 输入、
FP32 累加。`Kbg` 的负号只改变表示：`U + (-trueW)@S` 与 `U - trueW@S` 代数等价，避免额外的
Vector 减法。

## 3. Chunk32 low-parallelism producer/consumer route

The chunk32 Producer/Consumer route follows the file organization of `gdn_fwd_chunk_64_dev`. `chunk_gated_delta_rule_fwd_32_layout.h` owns pipeline generation IDs, memory maps and lifetime assertions; `chunk_gated_delta_rule_fwd_chunk_32_cube.h` owns Cube primitives; `chunk_gated_delta_rule_fwd_chunk_32_vector.h` owns sparse Vector and data-movement primitives; `chunk_gated_delta_rule_fwd_chunk_32_pipeline.h` consolidates synchronization, Producer/Consumer implementations and role dispatch. Thin mode-0 forwarders and one-expression slot/event accessors are inlined at their call sites, while Cube/Vector retain stage-level arithmetic primitives. The original grid-stride chunk32 path and shared primitives remain in `chunk_gated_delta_rule_fwd_chunk32/`; this organization changes no Stage, formula, resource lifetime or synchronization order.

### 3.1 Scope and task mapping

This route changes no public interface, CPU golden, numerical formula or output ownership. For fixed length, `chainCount=B*Hv`; for packed input, `chainCount=sequenceCount*Hv`. When `chainCount<=AIC/2`, host launches exactly `2*chainCount` MIX groups. Group `2*i` is the Producer and group `2*i+1` is the Consumer of chain `i=(sequence,hv)`. Other shapes retain the upstream grid-stride single-group implementation, including the `00e7284e` packed-task mapping.

All chains use a common synchronization bound. For packed input with valid host-readable `cu_seqlens`, `maxChunks=ceil(max(sequence_lengths)/32)`. Fixed-length inputs and unavailable or invalid offsets retain `ceil(T/32)`. Workspace allocation still uses `totalChunks`, the sum of per-sequence chunk counts. Empty sequences remain real Consumer chains and are not compacted out of `taskCount`: they join normal cross-core generations but skip actual KKT/inverse/H/O computation, while Consumer AIV writes their initial or zero final state. Both roles iterate all global generations for short and empty chains. Existing fast/general templates, export bits, GVA mapping, `egUseDiff_`, stateVFirst and H-export lifetime rules remain active.

### 3.2 Stage and workspace layout

| Stage | Group / unit | Operation | Result |
| --- | --- | --- | --- |
| P0 | Producer parity-owner AIV | Load Q/K/gate/beta, normalize K/Q, compute gate ratios and export optional L2/gate/beta outputs | Padded K/Q in L1, compact K/Q in GM and ratios in UB |
| P1 | Producer AIC | `KKT=K@K^T`, `QKT=Q@K^T`; BF16 inputs and FP32 accumulation | FP32 KKT/QK in owner AIV UB |
| P2 | Producer owner AIV | Apply gate ratios, compute the 32x32 inverse, causal mask and public A export | BF16 T/APrime GM records |
| C0 | Consumer both AIVs, each owning 16 rows | Load normalized K/Q and raw V/gate/beta; recompute sigmoid/cumsum and derive Kbg/QExp/Vb | Consumer-local L1 operands assembled from two half-row uploads |
| C1 | Consumer AIC + both AIV | `U=T@Vb`, `W=T@Kbg`, `VNew=U+W@H` | VNew/VNewG and recurrent state |
| C2 | Consumer AIC + both AIV | `O=APrime@VNew+QExp@H`, `D=K^T@VNewG` | Public O/H/final state |

Producer and Consumer retain the existing UB/L1/L0 absolute maps. The pipeline adds only GM workspace; public A remains optional and is never used as the T exchange buffer. Each normalized Q/K GM record occupies 8192 bytes. Producer MTE3 gathers rows 0–15 and 16–31 from the eight padded NZ panels into consecutive 4096-byte halves. Each Consumer AIV reads its own half with zero GM stride between bursts and inserts one 32-byte UB pad per 512-byte panel. Producer UB and L1 keep their original layouts.

With `R=totalChunks*Hv`, byte regions are `[0,8192R)` for Q, `[8192R,16384R)` for K, `[16384R,18432R)` for T and `[18432R,20480R)` for APrime. T remains an ND record converted during GM-to-L1; APrime is a complete tight-NZ record written and read contiguously, matching chunk64's exchange model. Public A retains its existing ND semantics. Records are chunk-major and head-second; varlen uses the same packed chunk prefix as H export. Every record has one producer and one consumer, so no GM overwrite acknowledgement is needed. Only flag-generation credits and Consumer L1 slots require release tracking.

Producer follows the chunk64 role architecture with chunk32-sized storage. Raw K/Q and normalized K/Q use pair-parity double buffers. Each normalized slot reserves the full 8448-byte padded-NZ pitch, not the 8192-byte tight payload; static address assertions keep the two K slots, two Q slots and KKT storage disjoint. Three gate slots hold G/energy/beta/rstd, and two full FP32 ratio tiles are precomputed during preprocess. Normalized K UB aliases the inverse L tile and normalized Q UB aliases X; an input MTE3 release is consumed before that alias changes phase. T/APrime use two independent output slots, each with an MTE3 output release consumed two pairs later or at the chain tail. Six dedicated 8 KiB L1 K/Q slots indexed by `((chunk>>1)%3)*2+(chunk&1)` protect three pair generations and both lanes; the current-generation KKT/QK waits provide their reuse credit.

Consumer both AIVs execute identical stages on rows 0–15 and 16–31. Normalized K/Q use two 16-row padded-NZ UB slots with independent K/Q ready events, L1-upload releases and Q Vector-to-MTE2 releases. H has two full parity L1 slots. Public exports retain the existing chunk32 layout and ownership.

### 3.3 Synchronization and lifetime

Consumer group-local readiness uses mode-2 aggregation rather than owner-specific mode-4 base/+16 routing: both half-row AIVs set the same base ID and AIC waits once; AIC sets once to release both AIVs. Cross-group mode-0 production and consumption and Producer's local mode-4 channels are unchanged.

| Channel | IDs / scope | Producer | Consumer |
| --- | --- | --- | --- |
| normalized K/Q | AIV mode-0 K `{10,11}`, Q `{14,15}`, selected by `pair&1` | MTE3 set after both half-record GM stores; pair `p>=2` first drains `p-2` | Both AIVs join once per global pair on MTE2, then return `p+2` credit when present |
| T pair | AIC mode-0 `{7,12}` | MTE2 set after mode-2 aggregates both owner AIV stores | AIC joins before even/odd GM loads and returns `p+2` |
| APrime pair | AIC mode-0 `{13,14}` | FIX set after mode-2 aggregation and KKT/QK UB backpressure | AIC joins before the pair GM loads and returns `p+2` |
| T/APrime pair completion | Producer mode-2 flags 2/4 | Each valid AIV posts after its store; AIV1 posts an odd-tail dummy | Producer AIC waits once per valid local pair |

Consumer primes generations 0/1; Producer drains the final one or two generations. Dummy rounds contain no GM access but retain the same credit order. Consumer T/APrime L1 slots use parity. `MTE2_MTE1{0,1}` and `{2,3}` are ready events; `MTE1_MTE2{0,1}` and `{2,3}` are independent releases after the final L1-to-L0 read. A later same-slot GM copy waits only its matching release, and the chain tail drains the final active slots.

Consumer group-local mode-2 readiness aggregates both AIVs instead of chunk64 `AicWaitBoth`/`AicPublishToBoth`: each half-row AIV publishes the same base ID and AIC waits once, while AIC publishes one result event to both AIVs.

| Flag | Producer of the event | Consumer wait point (chunk64 equivalent) |
| --- | --- | --- |
| `kPipeKbgPairDone` | Both AIVs set mode-2 ID 8 after K/Kbg L1 upload | AIC waits once on MTE1 before the T load and `T@Kbg`; the wait completes only after both AIVs report (`kConsW`; Vb precedes Kbg on MTE3, so this also covers `kConsU`) |
| `kPipeQPairDone` | AIV after QExp L1 upload | AIC before QS-C1 (`kConsQExp`) |
| `kPipeHPairDone` | AIV after each StateAdd panel's H upload, shared by H0/H | AIC before QS-C1 / QS-C2 (`kConsS` / `kConsS1`) |
| `kPipeVnewPairDone` | AIC after each W@H VNew FP32 Fixpipe, shared by P/P1 | AIV before the matching VNewG panel (`kConsP` / `kConsP1`) |
| `kPipeVgPairDone` | AIV after each VNewG L1 panel, shared by V/V1 | AIC before D-C1 / D-C2; `[V,K]` state waits both before D-C1 (`kConsRight` / `kConsRight1`) |
| `kPipeDPairDone` | AIC after each D state-column panel Fixpipe, shared by D/D1 | AIV before StateAdd-C1 / C2 (`kConsD` / `kConsD1`) |
| `kPipeOPairDone` | AIC after the scaled O Fixpipe | AIV MTE3 before the O store (`kConsOL`) |

There is no Consumer O-store acknowledgement. As in chunk64, `kFlagV(i+1)` is set on AIV MTE3 behind the O store of chunk `i`, and the AIC waits it before D-C1 and therefore before the next O Fixpipe overwrites `ubO_`. The legacy route keeps `kFlagOd`.

Consumer uses the existing `WaitHForWH`, H-export and `DrainExport` behavior. Producer writes hats/rstd/g_cumsum/beta_eff/A; Consumer writes O/H/final_state. Consumer Kbg/QExp are computed from BF16 normalized records, adding one BF16 rounding relative to the original register-local scaling. All other formulas and FP32 state accumulation order are unchanged.

The Producer publishes K first so the AIC can start KKT. A single VF computes beta sigmoid, the gate prefix sum and the range flag. The Producer signals V_S, normalizes and publishes Q, then waits on V_S before reading the flag. This lets QKT start independently of the ratio calculation. Prefixes outside [-80, 80] use the exponential of differences. Other prefixes use the product of exponentials and reciprocals.

The Producer drains optional K-hat, Q-hat and gate exports immediately. K-hat must finish before Q normalization reuses the shared rstd slot. Public A needs no drain: its MTE3 read precedes the slot's T/APrime output release, which the pair+2 Cast already waits.

### 3.4 Schedule

```text
Producer AIV lane s:
  prologue: Load(s) -> PrepareProducerChunk(s) [publish K -> gate VF -> publish Q -> ratios]
            -> Load(s+2)
  for c=s; c<localChunks; c+=2:
    PrepareProducerChunk(c+2) in the opposite input/ratio slot
    Load(c+4)
    wait local KKT(c) and the current normalized-input release
    build L from KKT/beta/ratio(c), solve X in the aliased normalized UB
    wait the pair-2 output release, cast/write T(c), set mode-2 T
    wait local QK(c), apply ratio(c), write APrime(c)
    set the current output MTE3 release and mode-2 APrime
  drain the final two output releases and normalized generations

Producer AIC:
  for p=0..globalPairs-1:
    if p>=2: wait T/APrime credits for p-2
    run KKT for both lanes, then QK for both lanes
    for a local pair: wait both T stores, set global T(p),
                      wait both APrime stores, set global APrime(p)
    otherwise: set dummy T/APrime(p)
  drain final credits and local L0 events

Consumer AIV, identical on both lanes except for the 16-row half:
  prologue: prime the Vb/Kbg/QExp UB releases, issue gate/V(0),
            preprocess gate and decay(0), issue the initial-state GM read (MTE2 event 2),
            issue gate/V(1) when present, compute Vb(0), preload normalized
            Q/K(0/1), compute Kbg(0), upload Vb/K/Kbg(0) -> kFlagQk,
            compute/upload QExp(0) -> kFlagQ, convert the initial state,
            upload H -> kFlagH0/kFlagH
  for i=0..maxChunks-1:
    for 2 <= i+1 < nChunk: queue K(i+1) then Q(i+1) on MTE2
      wait for each slot release and join each publication on even indices
      signal K ready before waiting for Q
    preprocess gate/beta and decay(i+1)
    compute Vb(i+1) and Kbg(i+1)
    wait P0 -> VNew-decay columns 0..63 -> publish V half 0
    wait P1 -> VNew-decay columns 64..127 -> publish V half 1
    issue gate(i+2) and V(i+2)
    upload Vb/K/Kbg and compute/upload QExp(i+1)
    wait D0 -> StateAdd columns 0..63 -> upload S half 0
    wait D1 -> StateAdd columns 64..127 -> upload S half 1
    wait O -> UB2GM O(i), with no store acknowledgement
  an empty chain writes initial/zero state; drain exports and write final state

Consumer gate/beta/energy uses three modulo-3 slots and raw V uses two parity
slots. Every gate reload first drains earlier Vector work (`V_MTE2` 5), as
chunk64 IssueGateInputs does. Normalized K/Q and all derived operands are loaded
and computed in 16-row halves. Vb, Kbg and QExp UB staging each own one MTE3-to-
Vector release (IDs 3/4/5), set after that buffer's L1 upload and waited before
its next Vector write; the K UB slot is released to the chunk+2 load right after
the K upload, and the Q UB slot right after the QExp Vector read. VNew uses two
64-column generations with two simultaneous Fixpipe outputs:
FP32 ND UB for the Vector decay computation and BF16 NZ L1 for the O operand.
There is no pipeline UB-VNew-to-L1 round trip. Each direct L1 half publishes a
FIX_MTE1 release consumed before O loads the full VNew tile. Consumer AIV reads
FP32 UB VNew, computes VNewG in FP32, converts only that Cube operand to BF16,
and uploads VNewG/Right to L1. D likewise Fixpipes its two state-column panels
as FP32 NZ UB, each panel split by rows between the AIVs; StateAdd reads FP32 D
directly without a BF16 round trip. The FP32 state and BF16 H mirror remain
separate. Each FP32 VNew or D panel uses a single Fixpipe transfer that
splits the rows across both AIVs. The Consumer fuses beta sigmoid, the prefix scan, Kbg row scaling and
VNew decay into one VF. Decay reuses the raw gate slot. Vector selects the product
when the valid prefix extrema are within [-80, 80] and the span is at most 80.
Otherwise it selects the exponential of the prefix difference. Both StateAdd
halves broadcast the energy at the last valid row directly from UB.

Consumer AIC (chunk64 RunCubePrepare -> RunCubeQs -> RunCubeAfterWu):
  prime T/APrime pair 0/1, M_MTE1(0) and L0 releases 0..5
  for c=0..maxChunks-1:
    at even c: join T/APrime(pair(c)) and issue valid even/odd GM-to-L1 loads
    for a valid c:
      Prepare: wait mode-2 K/Kbg readiness; load T once and release its L1 slot;
               T@Kbg -> W Fixpipe to L1 (FIX_MTE1 0); T@Vb -> U in L0C,
               completion left in flight. No previous-O wait is needed here:
               A0/B0/B1/C0/C1 are disjoint from previous APrime/VNew/QS.
      QS:      wait kFlagQ and H-C1; QExp@H-C1 into QS accumulator(c&1);
               wait H-C2 and only then consume previous-O M_MTE1(0) before
               reusing B3 for the second H panel; QExp@H-C2 under T@Vb
      AfterWu: retire T@Vb, wait W in L1, load W; W@H-C1 -> VNew half 0
               (kFlagP); W@H-C2 -> VNew half 1 (kFlagP1)
               wait VNewG-C1 ([V,K]: both halves); load the full 128-row D
               operand once; D-C1 -> both AIVs' rows (kFlagD)
               load APrime behind QExp; wait VNewG-C2; D-C2 (kFlagD1) while
               the full VNew loads into the released H-C2 slot
               APrime@VNew accumulates into QS accumulator(c&1) -> scaled O (kFlagO)
  drain final matrix releases, M_MTE1(0) and L0 releases 0..5
```

### 3.5 Chunk32 Consumer L0 layout and release ownership

The Consumer follows the chunk64 QS-before-WH architecture with chunk32-sized
regions. L0C uses `[0,16 KiB)` for U/VNew, `[32,48 KiB)` for W scratch,
`[64,128 KiB)` for the two 128x64 FP32 D state-column panels, and
`[128,144 KiB)` / `[160,176 KiB)` for even/odd QS/O accumulators. The 176 KiB
peak is below the 256 KiB L0C budget. Producer/legacy L0C bank 1 uses 32 KiB so
its result regions remain disjoint.

L0A bank 0 holds T, then corrected W, then the full 128x32 transposed D operand
(K for `[K,V]`, VNewG for `[V,K]`) at ordered points. Bank 1 holds QExp in its
first 8192 bytes and APrime at the following 8192-byte offset, so next-chunk
QExp cannot overwrite previous APrime. M_MTE1(0) ownership is explicit:
previous O -> QS B3, T@Vb -> W/A0, W@H-C2 -> D/A0, D-C1 -> VNew/B3, and O ->
next-chunk B3. W@H-C1/C2 use disjoint C0 halves and share the C2 completion
token; no C1 M_MTE1 round trip remains. VNew sets only C2 FIX_MTE1(1), whose
ordered FIX completion also covers C1, while W keeps the independent event 0.
first 8 KiB and APrime at byte offset 8 KiB. L0B has four 16 KiB slots: Kbg/Vb
use slots 0/1 and are reused by the D-C1/D-C2 B panels, QS and W@H retain H in
slots 2/3, and O's VNew reuses slot 3 after D-C1 retires (W@H-C2 is earlier in
Matrix order).

`M_MTE1(0)` is the only cross-GEMM L0 operand token, as in chunk64: it is primed
once, waited at the chunk head (retiring the previous O GEMM), after T@Vb,
between W@H panels, before the D operand load and before the VNew load, and set
after each of those GEMMs. `M_MTE1(1)` is local to the D-C2/O hand-off.
`MTE1_M(0)` is always set and waited back to back.

FIX_M ownership is 0=U/VNew, 1=W, 2/5=even/odd QS-O and 3/4=D-C1/C2. The
pipeline Consumer primes and drains all six IDs. QS initialization waits only
the same-parity O release. `FIX_MTE1(0)` carries W to its deferred L0A reload
and then VNew-C1; `FIX_MTE1(1)` carries VNew-C2. `ubO_` reuse needs no store
acknowledgement (Section 3.3).

Pipeline FP32 UB staging uses phase-disjoint aliases. FP32 VNew occupies the
legacy BF16-D staging interval. FP32 D occupies the legacy U/VNew/VNewG/O
interval after their current L1 consumers have retired; pipeline O staging moves
to the otherwise unused raw-Q interval. BF16 initial/final-state staging shares
the H-export interval, which is legal because initial/final state conversion and
per-chunk H export are disjoint phases. The asynchronous initial-state read keeps
these intervals legal: FP32 staging overlaps gate slot 1's Be, all of gate slot 2
and FP32 D, whose first writers are PreparePipelineGate(1), the barrier-guarded
IssuePipelineGate(2) and the chunk-0 D Fixpipe, all after the conversion. Static
assertions cover the FP32 VNew/D interval ends.
