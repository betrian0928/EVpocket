# Event-exact SSLA-lite 设计契约

本文定义 SSLA-lite 后续逐事件实验路径的语义边界、训练迁移方式和移动端执行约束。
现有 `SslaLiteLiveEngine` 保持为 micro-window baseline；event-exact 原型在完成等价性、
吞吐和热稳定门槛前不得替换 live 路径。

## 1. 术语与可声明范围

event-exact 指每个被模型接纳的事件都按传感器顺序独立改变状态：

\[
(y_i, S_i) = F(e_i, S_{i-1})
\]

GPU 可以一次上传多个事件，但 batching 只能改变传输和调度，不能把事件先合并成一个
descriptor。批内事件必须保留原始 sequence id 和 timestamp。

需要区分三个层次：

1. **逐事件状态语义**：每个接纳事件都有独立状态转移；
2. **微批 GPU 执行**：多个有序状态转移共享一次 Vulkan submission；
3. **有界输出交付**：逐事件 head 可以在 GPU 内产生，但主机最迟在微批结束时看到结果。

只有三者均测量并如实报告时，才能使用
`event-by-event semantics with bounded micro-batched execution`。在此之前，现有路径只能称为
`event-triggered micro-window sparse-state inference`。

当前代码落在 **M0B 语义参考**：已经有逐事件仿射状态参考、因果多级路由、跨微批持久
状态和整数预算，但还没有把原始事件/IMU 变成路由分数的已训练 scorer，也没有 Vulkan
shader 或手机持续运行证据。因此目前能声明的是“路由和状态转移合同已构造并在 JVM
reference 上验证”，不能声明“已完成手机逐事件异步稀疏推理”。

## 2. 逐事件状态单元

当前窗口版递推使用硬 clamp：

\[
S_i = \operatorname{clip}(g_i \odot S_{i-1} + v_i, -8, 8)
\]

硬 clamp 会破坏仿射转移的结合性。event-exact 原型改为连续时间、有界的仿射递推：

\[
a_i = \exp[-\operatorname{softplus}(\lambda)\Delta t_i]
      \odot \sigma(W_a x_i)
\]

\[
u_i = \tanh(W_u x_i)
\]

\[
S_i = a_i \odot S_{i-1} + (1-a_i) \odot u_i
\]

当初始状态和 `u` 位于 `[-1, 1]` 时，状态天然有界。令

\[
A_i=a_i, \qquad B_i=(1-a_i)\odot u_i
\]

则一次转移为 `S' = A*S + B`，两个转移可组合为：

\[
(A_2,B_2)\circ(A_1,B_1)
=
(A_2\odot A_1,\ A_2\odot B_1+B_2)
\]

该运算满足结合律，因此可以对每个状态的事件子序列做 segmented scan。浮点并行归约可能
改变最后几位舍入，GPU 验收采用明确的绝对/相对误差，不声称 bit-exact。

## 3. 为什么按状态分段仍保持逐事件语义

对全局有序事件 `e0 ... eN-1`，生成状态关联记录：

```text
(state_id, sequence_id, event_feature)
```

一个事件可以关联一个状态，也可以像 SSLA 一样关联多个重叠状态。对每个状态 `j` 提取
保持 `sequence_id` 递增的子序列 `E_j`。只要同一层中各状态不写入彼此的状态内存，状态间
更新可以并行，状态内更新必须保序；其最终状态与全局逐事件串行执行等价。

跨尺度传播需要显式 stage 边界。下一级接收的消息必须携带源 `sequence_id`，并在下一级
再次稳定分段；不得通过无序 atomic append 假定事件顺序。

## 4. 因果语义路由：不是“运动 = 噪声”

相机整体运动时满屏事件通常是有效的光流观测，不能因为事件多或能被自运动解释就丢弃。
路由必须区分三个问题：

1. `q_valid`：该事件是否具有物理可信度，例如是否通过 refractory、邻域时空支持、
   hot-pixel/带状闪烁检查；只有这一项低时才允许 `DROP_INVALID`；
2. `q_explained`：该有效事件是否能被严格历史状态估计的 ego-motion/局部运动解释；它只说明
   “可预测”，不说明“无用”；
3. `u_task`：该事件对检测任务是否有增量价值，例如目标边界、语义区域、运动残差、状态陈旧度。

第一版部署一致的定点策略为：

\[
n_i = 1-q_{explained,i}
\]

\[
p_i = \operatorname{clip}(u_{task,i}+w_n n_i+b_{refresh,i},0,1)
\]

并产生嵌套动作：

```text
DROP_INVALID       只允许由物理可信度门触发；更新 raw diagnostics
CHEAP_SHADOW       有效但当前不值得昂贵计算；更新 trusted time surface/轻量状态
SHALLOW_UPDATE     更新浅层局部状态与轻量 head
DEEP_UPDATE        更新完整检测状态/跨尺度路径
```

因此，纯相机运动场景中大量 `q_valid` 高、`q_explained` 高、`u_task` 低的事件走
`CHEAP_SHADOW`，而不是被当成噪声。静止目标即使能被自运动解释，只要 `u_task` 高仍可进入
`DEEP_UPDATE`；独立运动、视差或模型失配会通过 novelty 提升优先级。

scorer 必须满足因果边界：处理事件 `i` 时可以观察 `e_i`，但其时序/运动上下文最多只到
`i-1`。当前 M0B reference 接收三个预先量化的 Q16 分数，并通过
`historyValidThroughSequenceId < sequenceId` 检查声明的历史边界；这不是对 scorer 实现无泄漏
的数学证明。原始事件 + IMU 的 scorer、标定和训练仍属于下一阶段。

## 5. 硬预算必须与 GPU 并行顺序无关

窗口结束后再做全局 top-k 会利用未来事件决定早期事件是否执行，不符合严格逐事件因果性。
event-exact 路径采用在线 admission：

\[
z_i=R(e_i,S_{i-1},Q_{m,i-1},H_{i-1})
\]

其中 `Q_m` 是 owner macrocell 的 token bucket，`H` 只包含历史 backlog、功耗和 thermal
信息。token、分数余数、first-valid 和上次补充时间均跨微批持久，并按已展开的传感器时间
补充。按 microbatch 重置 token 会让切批位置改变输出，属于语义错误。

M0B 使用**静态 macrocell 预算分区**，每个 cell 只有本地 bucket。若 cell 数为 `K`、单 cell
容量为 `B`、补充率为 `r`，则全设备任意区间 `\Delta t` 内昂贵计算消耗满足：

\[
U(\Delta t) \le K B + K r\Delta t
\]

这会牺牲热点间的闲置额度共享，但带来两个关键性质：不同 GPU workgroup 不依赖同一个
`atomicSub(globalTokens)`，因此结果不受 workgroup 调度顺序影响；同时各 cell 预算之和就是
可证明的全帧硬上界。后续若需要更紧的全局上限，采用由**上一时间 epoch 的历史统计**预分配
下一 sensor-time epoch 配额，且 `sum(quota_m) <= U_s`，不能让当前事件竞争共享原子 token。

必须同时设置三类上界：

- `E_max`：进入轻量 scorer/router 的原始事件率；
- `U_s`：每尺度、每个真实时间区间允许的昂贵状态更新成本；
- `M`：每个真实时间区间最多交付的检测候选数。

于是每个时间区间的工作量满足：

\[
C \le c_e E_{max} + \sum_s c_s U_s + c_h M
\]

所有 raw、invalid、shadow、shallow、deep、budget-downgrade、backlog 和 candidate overflow
都必须计数。`top-M per microbatch` 不合法，因为改变批界会改变结果；输出限额也必须使用
跨微批持久的 sensor-time token/refractory。

EVT3 原始时间基由 `timeHigh:12 + timeLow:12` 组成 24 位计数，每约 16.7 秒回绕；当前
`Evt3Decoder` 累计该 epoch 后写入 `Int`，随后约 35.8 分钟会跨过 signed `Int` 边界。
进入新路由和状态单元前必须像现有 `IntTimestampUnwrapper` 一样转成单调 `Long`，并显式区分
正常 unsigned wrap、非法 regression 和采集 generation reset。每个 bucket/state 都需要
first-valid bit；首次事件只建立时钟，不能从绝对 sensor epoch 铸造 token 或产生巨大衰减。

## 6. 推荐 Vulkan 执行图

首个可验证原型只实现单尺度、单层，并优先保证顺序正确：

```text
host-visible event ring (double buffered)
    -> unwrap timestamp + attach immutable sequence_id
    -> causal physical/motion/task scorer (Q16)
    -> mark active owner macrocells
    -> one workgroup per active macrocell
       scan raw events in original event-index order
       process only events owned by this macrocell
       run local persistent token bucket
       dispatch DROP / CHEAP / SHALLOW / DEEP state action
    -> per-event/local latest head
    -> sequence-preserving GPU candidate compaction
    -> one fence / bounded readback
```

禁止采用“一事件一次 `vkQueueSubmit`”。生产版应保持一个 Vulkan device/queue、预分配 buffer、
每微批一个 submission；四尺度之间使用 command-buffer barrier，而不是逐 stage host fence。

owner-macro scan 的复杂度是 `O(active_macrocells * events)`，只作为 M0 正确性 oracle。它不
依赖 atomic append 顺序，也不需要先实现 GPU sort。M0 通过后，M1 再生成
`(state_id, sequence_id, event_index)`，按前两项稳定分组，先做每状态串行 segment loop，
真实热点 segment 足够长时再引入分块 segmented scan。token budget 同时限制昂贵更新数，
保证最坏时延。

现有 `SslaLiteLiveEngine` 在 semantic router 之前按 stride 做均匀 thinning，它是当前传输/热
保护 baseline，不是新网络的语义 admission。只要它仍位于前面，新链路最多能声明“对抽样后
输入 event-exact”，不能声明“对传感器原始事件 event-exact”。最终设计应让所有原始事件至少
进入极轻的物理门和 shadow 路径；只有昂贵路径受 token 限制。若 `E_max` 下连这个极轻 scorer
也无法承受，就必须诚实定义独立的前端采样合同，并单独测量其召回损失。

## 7. 训练迁移

当前 SSLA-lite 训练继续运行，并保留为：

- micro-window/all-active accuracy baseline；
- event-exact student 的 teacher；
- 现有 checkpoint -> pack -> Vulkan 链路基线；
- 窗口统计近似与逐事件语义的对照组。

每次训练必须保存：代码 commit、完整配置、随机种子、数据切分、优化器状态、EMA、每尺度
active/positive 统计、验证集预测和未阈值化 head histogram。

现有权重不能整包直接加载到 event-exact 模型：输入特征、状态递推和路由均发生变化。若
hidden shape 保持一致，`Wq`、`Wo`、LayerNorm 和 head 可以作为初始化；`Win` 必须重训，
`Wg/Wv` 只能作为候选初始化并经过重新微调。新 pack 必须升级版本并记录 feature schema、
time normalization、router、state equation 和模型 hash。

推荐训练顺序：

1. 完成当前 all-active teacher；
2. 用 CPU 串行 event-exact reference 训练单尺度 student；
3. 蒸馏 teacher 的 state/head 表示，但以逐事件检测损失为主；
4. 训练 soft causal router；
5. 切换部署一致的 hard token budget 联合微调；
6. 加入事件率、时间间隔、hot-pixel、均匀噪声、burst 和 thermal budget level 增强；
7. 完成多窗口 PyTorch -> CPU reference -> Vulkan parity。

路由训练/验证集不能只用“静态相机 + 注入随机噪声”。至少要分层覆盖：纯 ego-motion；
ego-motion + 静止语义目标；独立运动目标；近远景视差；快速旋转和抖动；低照度 hot pixel；
周期闪烁/带状事件；极端事件 burst。训练目标也不能把 motion-explained 当成负标签：物理门用
传感器可信度监督，task utility 用 teacher 的检测损失增量/状态影响监督，再在硬预算下联合微调。

## 8. 边缘设备部署约束

部署指标必须覆盖完整事件到检测路径，而不是只报告 shader 时间：

- batch waiting、JNI/upload、queue、GPU、readback、decode/NMS 的 p50/p95/p99；
- sustained accepted event rate、router rejection、token overflow、candidate overflow；
- raw/invalid/shadow/shallow/deep/budget-downgrade 的分项计数及每 cell 分布；
- CPU/GPU utilization、内存带宽、能量/事件和能量/检测；
- 10--30 分钟 thermal steady state；
- capture-only、当前 micro-window、event-exact 无 head、event-exact 完整路径 A/B。

运行时原则：

1. 所有工作 buffer 预分配，热路径零 JVM 对象分配；
2. GPU 不读回全部 active head；候选先做保序 compaction，输出上限由持久时间型预算控制；
3. 不在每个 stage 等 fence；
4. 不以 input events/s 代替 active updates/s 作为热负载指标；
5. thermal controller 同时调节微批上限、token rate 和 candidate cap；
6. 模型训练时采样相同 budget 档位，避免部署期突然改变状态动力学；
7. 任何 adaptive batching 等待时间都计入 event-to-detection latency。

## 9. 分阶段门槛

### M0：语义参考

- CPU 全局串行与按状态保序分段结果一致；
- 顺序交换测试必须产生不同结果；
- 状态在长序列和大时间间隔下保持有限；
- 仿射组合与逐步执行在约定容差内一致；
- 同一序列整批、固定切分和随机切分的逐事件轨迹及最终状态一致。

### M0B：因果路由参考（当前实现）

- `DROP_INVALID` 只能由 physical gate 触发；可预测 ego-motion 仍更新 trusted shadow；
- 高 task utility 可以覆盖 motion-explained，运动残差也可以提升深度；
- serial、按 owner 分段、固定切批和随机切批的逐事件动作、token 和状态完全一致；
- scorer 历史边界拒绝当前/未来 sequence，跨批拒绝 sequence replay 和时间倒退；
- first-valid 不从绝对 timestamp 产生 refill/decay；整数 refill 和余数跨批一致；
- 每 cell 与全帧静态预算上界成立，预算不足只降级深度且必须计数。

### M1：单尺度 GPU

- 随机、热点和同 tile 冲突序列通过 CPU/GPU parity；
- 批内 sequence id 不丢失、不重复、不倒序；
- 包含 batch wait 的 p95 满足原型目标且不持续积压；
- Vulkan 决策、token 余数、first-valid 和逐事件状态对 M0B reference parity；
- 先验证 owner-macro 串行 workgroup，再优化稳定分组/segmented scan，不以共享原子顺序取巧。

### M2：预算路由与 head

- 任意噪声、满屏 ego-motion 和事件 burst 下 token/candidate hard cap 违规率为零；
- GPU 读回受持久时间型输出预算约束，改变 microbatch 切分不改变候选集合；
- 与无路由 event-exact teacher 建立 accuracy--latency--energy Pareto。

### M3：稀疏金字塔

- stage 消息保持事件顺序；
- 多尺度状态是级联传播而非独立 ensemble；
- 训练与 Vulkan 执行语义逐项一致。

### M4：手机持续运行

- 在完整采集和预览负载下连续运行至少 10--30 分钟；
- 无 unbounded backlog、无 severe thermal、无 RAW 完整性退化；
- 至少在两类移动 GPU 上验证后，才声明跨设备可部署性。
