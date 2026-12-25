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

## 3. Chunk32 调度

定长任务数为 `N = B × Hv`，变长任务数为 `N = 序列数 × Hv`。设 AIC 数为
`C`，余量为 `r = N % C`。Chunk32 统一使用 `ROUTE = 32`。
Host 按末轮剩余任务数划分普通段和 Sparse 段，一次启动完成两段。

| 条件 | 普通任务数 `regularTasks` | 双核任务数 `sparseTasks` |
| --- | ---: | ---: |
| `r = 0` 或 `2r > C` | N | 0 |
| `N = r` 且 `2r ≤ C` | 0 | N |
| `N > C` 且 `0 < 2r ≤ C` | N − r | r |

普通段按核数跨步处理任务。纯 Sparse 场景的任务数为奇数时，在资源允许的情况下补一对空闲核。
Sparse 的第 `i` 条链由相邻的 MIX 组 `2i` 和 `2i+1` 分别负责 Producer 和 Consumer。
混合调度保留全部 `C` 个组，按 `N - r + i` 定位输入、状态和输出。普通路径的变长预取
也以 `N - r` 为界，即使分界落在同一序列的不同头之间。切换时 AIC 已收回本地流水事件，
AIV 用 MTE3→V 和 MTE3→MTE2 事件保护末态写回后的 UB 复用。空闲 AIC 仍参与
Sparse 的全局同步。以 32 核、33 个任务为例，普通路径每核处理一个任务，
余下的任务由核 0 和 1 协作处理。

变长输入在最后一轮普通计算中可能出现长短序列并行。设核 `2r - 1` 负责的序列
有 `L` 个块。编号大于等于 `2r` 的核不承担尾段计算，如果处理完 `L` 个块后还有
普通任务，就用空闲的 MTE2 提前参与全局同步。每个普通块最多发出一次通知，
交替复用两个 flag，复用前等待上一代。普通段结束时只补齐剩余通知和等待。

普通段和 Sparse 段在编译期分别初始化所需的缓冲区，混合调度按顺序复用片上空间。

各段在入口选择 `Kernel<kFastInfer>` 模板。普通段单独运行、状态为 K 在前、使用普通 beta
且无中间输出时可走快速模板。混合调度的普通段保留完整写回逻辑。Sparse 段在无初态、
K 在前、普通 beta 且最多导出 beta_eff 时走快速模板。主循环沿用同一套 Stream 流水。

为缩短首块启动时间，单个 `ROUTE 32` 入口只内联 Sparse 快速路径。
两种普通路径和全功能 Sparse 使用独立的 `RunStage` 模板实例。
AIC 和 AIV 通过模板参数区分函数符号，避免在链接 MIX 镜像时合并同名函数。
混合调度仍由普通段返回已发出的通知数，Sparse 段接着完成握手。

`gdn_common.h` 的 `GdnFwd32` 命名空间存放布局和同步常量，Vector、Cube
和调度分别在 `chunk_gated_delta_rule_fwd_chunk_32_{vector,cube,pipeline}.h` 中。

### 3.1 数据流和工作区

| 执行单元 | 每个 chunk 的工作 |
| --- | --- |
| Producer AIV | 两个子核交替处理奇偶块。归一化 K、Q，生成 beta、门控前缀、Kbg、Qexp，求解 T 并生成因果矩阵 A′ |
| Producer AIC | 沿 M 拼接 K 和 Q，一次计算 KKT 与 QKT。计算并舍入 `W = T @ Kbg` |
| Consumer AIV | 每个子核处理 16 行 V 和 64 行状态。计算 Vb 和衰减系数，用 FP32 累加 D 并将 BF16 的 H 分两半交给下一块 |
| Consumer AIC | 计算 VNew、Qexp @ H、D 和 O。直接从 L0C 写回 O |

Sparse 按 `[chunk & 15][局部链号 i]` 复用 GM 环。每槽 K、Qexp、W
各占 8 KiB，T、A′ 各占 2 KiB，均为 BF16。T 在 GM 为 ND，其余为 NZ。
交换区大小为 `Sparse 任务数 × min(maxChunks, 16) × 28 KiB`，不含平台保留量。
变长输入使用最长序列的块数作为全局上界，无法在 Host 读取边界时使用总长度估计。

### 3.2 递归和状态布局

Consumer AIC 计算 `VNewᵀ = [Vbᵀ, Hᵀ] @ [Tᵀ; Wᵀ]`。
归约维为 160，输出列对应 32 个 token。AIV0 将 32 个衰减系数按低位为
FP32、高位为零的 64 位记录搬入 L1。AIC 在收到 Vb 就绪信号后将其送入 FB。
Fixpipe 分别写出计算 D 用的衰减后 VNew 和计算 O 用的未衰减 VNew。
系数打包前加半个量化步长，结果与在 AIV 上做 FP32 乘法可能有舍入差异。

每个 AIV 维护状态的 64 个连续行，分为 8 个 `[64,16]` 面板。初始状态以 FP32
参与递归，Cube 使用 BF16 副本。记 Vg 为乘过衰减系数的 VNew。

- `[K,V]` 布局沿 V 计算 `D = Kᵀ @ Vg`。Sparse 阶段每个任务使用一对相邻的 Producer 和 Consumer 核。
  至少有两个 Sparse 任务且无需导出 H 时使用 4×32，其他情况使用 2×64。
  每个分片就绪后，两个 AIV 分别更新 64 行状态并把对应的 H 分片发回 L1。
- `[V,K]` 布局且每块导出 H 时，按 K 分两次计算 `Dᵀ = Vgᵀ @ K`。每个 V 行需要两组 K 面板，
  因此 AIC 收齐两个 H 就绪信号后再按行读取。

4×32 的每片 VNewᵀ 占 L0C 中连续的 32×32 个 FP32 元素。
L0A 的前 40 KiB 存放四个 32×160 的 BF16 输入，后面紧接 Q。每片 Vg 单独写入 L1，
每算完下一片 VNew 即可算前一片 D。Qexp @ H 仍按两组 64 列计算。
在最后一片 D 前，Fixpipe 一次将四片未衰减的 VNew 写入 L1，再按 token 分块在 L0B 中交错排列供 O 使用。
D 占用的 L0C 和 UB 空间总量不变。每个 flag 按顺序交接两片，D 使用 6、7，H 使用 1、2。

需要导出 H 时，AIV 在更新前按连续行写回。若 V 在前且无需导出 H，
仅在导入初态和写回末态时转置，递归仍按 K 在前执行，以便提前发布第一组面板。
布局选择在循环外完成，两种布局共用 AIV 循环和工作区。末块不再发布 H。
FP32 状态在 ND 和面板之间转换时，每次从 8 个面板各搬运 8 个元素，两次覆盖一行。

同一 K 头只由对应的第一个 V 头导出 Q/K 的归一化结果和 rstd。
K 和 Q 各占 32 个 FP32 的 rstd 缓冲，归一化 Q 时可以同时写出 K。
原始输入槽由 MTE3 向 MTE2 归还，尾块清零前再将这次归还通知给 Vector。
两个归一化 NZ 槽在缩放和搬运后复用为求解临时矩阵。

### 3.3 预取和同步

所有 AIC 都参加 ⌈maxChunks/2⌉ 轮同步。短链完成有效块后只参加剩余
握手，空序列由 Consumer AIV 原样传递初始状态，无初始状态时写零。最后一对只有一块时，Producer
AIV1 仍参加配对通知并消费相应的 Kbg 释放信号。

完整序列和带尾块序列共用 AIV 主循环。稳态按 32 行预取，尾块仅在启动或收尾时补零。
门控按字节搬运以支持非对齐起点，状态衰减取最后一个有效 token，O 和 beta_eff 只写有效行。

Consumer AIV 将 V 和门控按块号对 3 取模，每槽分别占 4 KiB 和 2 KiB。
Vb 使用两个 4.25 KiB 的 NZ 槽。

1. 启动时按实际块数发布前一到两块 Vb 和衰减系数。快速推理将全零的 FP32 状态直接作为
   初始 BF16 H 的搬运源，在读取首块输入时上传到 L1。
2. 稳态在等待第 i 块 D0 前，计算第 i+2 块的 Gate 和 ScaleV，将 Vb 暂存在 UB。
   第 i 块 H0 更新后即可搬入后续输入，其余状态分片仍从独立的衰减区读数。
   本块 H 的写回全部排入 MTE3 后，再向 L1 发布第 i+2 块 Vb 和系数，此时 AIC 已读完第 i 块的同槽数据。
3. 最后至多两块只更新状态，末块无需把 H 发回 L1。

Producer 在收到 KKT 和 QKT 后，用一次向量循环为两者生成门控系数。
每行的 FP32 系数同时用于前代输入和因果掩码矩阵 A'。前缀安全时沿用
指数与倒数相乘，否则计算前缀差的指数。前代仍按四组各 8 行求解，
只读取严格下三角。A' 保留对角线，上三角清零，转换为 BF16 后直接写成
NZ。Stream 省去每个 chunk 在 UB 写一份 4 KiB 比值矩阵和读两次该矩阵。
由于 A' 的生成提前到求解前，同槽前一轮的 MTE3 完成事件也提前到融合
计算前等待。

Consumer 在两个 H 槽之后使用 L1 的 [256, 480) KiB，分为 8 个 28 KiB
的槽。槽内依次放置 K、Qexp、W、T 和 A'，地址由 chunk 序号对 8 取模。
每槽各有一对 MTE2 到 MTE1 的就绪事件和反向的复用事件。

1. 启动时初始化槽的复用事件，按全局轮数发出至多两组跨核许可，只预取本链的有效数据。
2. 稳态中，当前对 p 的奇数 chunk 已将 A' 搬到 L0，且已发出第一半 D 的
   就绪信号后，发起第 p+2 对的 MTE2。此时下一对已有预取，剩余的 D 分片
   和 O 仍可使用当前的 L0 操作数。每对 GM 数据仍只等一次发布信号，
   读完本对所有有效 chunk 后归还后续预取需要的许可。
3. 只在目标对存在时发起预取。对于奇数序号 i=2p+1，目标首块是 i+3。
   只有一个有效 chunk 时只搬运该块。退出时回收全部 8 个槽的复用事件。
