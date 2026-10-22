# block1 conv1 共享输入 tile：离线可行性候选

2026-09-08。只有独立 shader 与离线检查，未改活跃 app、未集成、未运行手机。本候选借鉴 [FeatGraph 的图遍历/特征维联合调度思想](https://arxiv.org/abs/2008.11359)，代码按本地 DAGr 算子独立编写，没有引入 TVM/CUDA 或复制作者内核。

## 已有工作与差异

活跃参考为 `.dagr-runs/cpu-gpu-0906/app/src/main/shaders/dagr_spline_lut_fused_static_conv1.comp`。截至本次检查，活跃 `dagr_spline*` 和 `*block1*` shader 中没有 `shared`、`barrier()` 或 subgroup 调用。参考是128 lanes、8 nodes/group、一个输出通道一个 lane，每 lane 都独立读取邻居/位置/19通道输入；权重已沿输出通道转置连续，BN/ReLU 已融合。

已记录的64/128 lane选择、静态通道、root/skip转置、尾部融合不等于共享加载。09-07 kernel next steps 将共享只读信息列为后续；09-08 mobile systems research 第3.1节提出这一候选。代码与已检索实验记录未发现这个实现已有真机结果；这不证明仓库之外从未试过。

## 映射与契约

`dagr_block1_conv1_shared_tile.comp` 保留原11个descriptor binding及13个uint push constants（52字节）。仅接受固定 `Cin=19, Cout=16, K=16, origChannels=19, tail=1, nodesPerGroup=8`。未来 host 必须正确选择该形状，验证各buffer活动区、原邻居范围、LUT半径/几何/权重和dispatch网格；不能将本shader用于深层并截断其真实入度。

| 阶段 | 128线程内的工作 | 同步 |
|---|---|---|
| 元数据 | lane/16选择本组节点，lane%16选择该节点第e个邻居；只计算一次该边的src及原LUT slot | 第一次workgroup barrier，所有线程参与 |
| 共享加载 | 16个输出lane分担 `[16,19]` 输入tile的线性元素；同时复制当前节点19个root输入 | 第二次workgroup barrier，所有线程参与 |
| 原序消费 | 各lane按原e递增、i递增累加消息，随后原root i循环、BN1/ReLU | 不再写shared，不需要后续barrier |

四个共享数组占 `128*4 + 128*4 + 2432*4 + 152*4 = 11,360` 字节/组，未来需检查设备 `maxComputeSharedMemorySize`。每组固定两次barrier，没有每边barrier，也不假设subgroup为32或任何宽度。它使用与原128-lane shader相同的8节点映射及2D group计算。

无效尾节点不会在barrier之前提前return：先写无效metadata和零tile，经过两次同步后才退出。唯一barrier之前的return由push constants的全dispatch一致形状条件控制。每个shared字恰有一个写线程；本阶段完成后全组同步，读阶段没有竞争写。原不合法src和不足邻居槽仍跳过，不额外执行 `0*weight`，不改self/root规则。

特征用uint在shared内保存FP32编码，取出后计算。位置的 `round((ps-pd)*width/height)`、clamp、81-entry LUT slot `(dx+r)*side+(dy+r)` 不变；没有混入25个样条basis的另一种编号。权重仍按原地址读取，消息仍按原 `e→i` 顺序串行相加，没有树规约/原子相加/跨边重排。BN取值、eps、inversesqrt和乘加括号保持原样。

**这里不能新增 `precise` 来声称更严格。** 原GNN reference的NDK `-O` 已将消息、root、BN末尾分别编译为FMA；与之前CPU图像采样必须禁止FMA的契约不同。本候选保留reference的FP32及编译收缩策略，两份SPIR-V的浮点操作站点一致。该静态检查仍不能代替Adreno驱动生成代码后的逐位结果测试。

## 已完成的离线验证

使用 `D:/BuildTemp/HandyEvent-build/ndk-extract/android-ndk-r28c/shader-tools/windows-x86_64` 的 `glslc.exe -O` 编译候选和活跃参考，再用同目录 `spirv-dis.exe` 反汇编。文件位于 `.dagr-runs/block1-shared-tile-check/`。

| 检查 | 结果 |
|---|---|
| 候选源SHA256 | `58c96f0f428730f484b193d1693a3b7088d50f59640ab24e7462eec166dba022` |
| 参考SPIR-V SHA256 | `3a7b3698820b1ff5c1bc1c397372fd524f30bb47af73b459edb0b57e0896db83` |
| 候选SPIR-V SHA256 | `34980fd32878b022d3d7bbecc034aa9b0ebdded91afa965b1fe15f72bd1e072b` |
| 两者浮点操作站点 | Fma=3、Round=2、InverseSqrt=1、FMax=1、FMul=3、FSub=3、FAdd=1 |
| 精度/同步 | FP32，无FP16、RelaxedPrecision、额外NoContraction、subgroup指令；2个 `OpControlBarrier Workgroup Workgroup AcquireRelease\|WorkgroupMemory` |
| 离线地址顺序模型 | N=0/1/7/8/9/15/16/17/31/129，共233节点、33组、43,472个有效源字；非法src、短邻居及尾组覆盖；每shared字写一次；每节点e→i源字序列及root输入相同 |

地址检查包含signed zero、subnormal、Inf/NaN编码的位复制，但**不执行卷积、不模拟GLSL Round、不验证GPU数值**。不能把它报告成检测通过。

复跑检查（先生成两份 `.spvasm`）：

```powershell
python tools/gpu_research/check_block1_shared_tile.py --compiled-dir .dagr-runs/block1-shared-tile-check --output .dagr-runs/block1-shared-tile-check/check.json
```

## 成本及下一步门槛

满度节点的19通道源输入，源码层面的SSBO取数从16输出lane各读一遍，变为合作读一次；对应增加shared写入和每输出lane的shared读取，以及两次全组同步。边元数据和位置偏移也由原每输出lane重算变为每边一次。权重读取、MAC数、root、BN、图构建和跨kernel同步不减少。

这不是16倍DRAM节省预测：原相同地址可能已经被硬件广播/缓存，shared带宽、同步、11.1KiB/组对占用率的影响，以及小N尾组工作都可能抵消收益。没有当前设备的LDS bank/寄存器/occupancy测量，不估算百分比加速。

若决定真机试，先固定同一19通道真实输入、原完整边序列和权重，隔离conv1候选；conv2和全部模式保持原值。测试N=1/7/8/9及较大非8倍数、真实DSEC/高节点窗，逐位比较conv1输出，再走完整检测级门。通过后才成对计conv1 GPU与完整事件caller wall；必须把新barrier包含在内。先不联动已失败或未验收的其它准备/布局候选，以便判断这一个改动的价值。
