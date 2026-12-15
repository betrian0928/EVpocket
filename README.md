# EVpocket（HandyEvent）

[English](README.en.md) · 简体中文 · [日本語](README.ja.md)

**事件数据的录制、处理和编辑，全在你的口袋里。**

EVpocket 把一部 Android 手机变成事件相机的完整主机，不需要带电脑。它把事件和手机自己的视频、运动传感器数据一起录下来，在手机上运行模型，还能按图层编辑事件流本身。

<p align="center">
  <img src="docs/media/edit_select_cut_compare.gif" width="760" alt="EVpocket 电脑端软件处理一段 SeAct 数据：框选一个人，点一下就把这个人剪成单独的图层，然后在 A（原始）和 B（编辑后）两个视图之间切换">
  <br>
  <sub>框选、剪切、对比：一个人变成一个图层，存为一条规则；RAW 文件始终不变。数据：SeAct（<a href="https://vlislab22.github.io/ExACT">Zhou 等，CVPR 2024</a>）。</sub>
</p>

> 本仓库是论文 **EVpocket: Portable Multimodal Event Capture and On-Phone Processing**（AECV 2026，ACCV 2026 Workshop）的应用源码与测量工具。论文中的手机端测量均在 Samsung Galaxy S24 Ultra（Snapdragon 8 Gen 3）上完成。应用代码内部仍沿用开发代号 HandyEvent。

## 新闻

- **2026 年 12 月：** 事件图层编辑器已进入本仓库的 `main`（在 `v1.0.0` 之后）：事件图层、手机编辑模式、电脑端软件和供应方。见 [编辑器说明](docs/EVENT_LAYER_EDITOR.md)。
- **2026 年 12 月：** EVpocket 在大阪的 AECV 2026 上做了口头报告和海报展示。报告介绍了**可编辑的事件流**：事件图层、手机上的编辑模式和电脑端软件。
- **2026 年 10 月：** 论文已被 [AECV 2026](https://keio-univ.notion.site/Call-for-Papers-AECV-2026-0d7ccea98d4d4b18947048d81ba46937)（ACCV 2026 Workshop on Advances in Event-based Computer Vision，2026 年 12 月 15 日，日本大阪）接收，将收录于 ACCV 2026 Workshop 论文集。

## 采集 · 计算 · 编辑

用手机运行事件相机，之前已经有人做过。[FROG](https://arxiv.org/abs/2205.06836)（Lenz 等，2022）通过 FPGA 把 ATIS 传感器接到手机上，并在手机上运行视觉应用：做到了采集和计算。[EvHandy](https://github.com/HYLZ-2019/EvHandy)（Lou 等，2026）通过 USB 直接连接高清事件相机，录制优先：做到了采集。EVpocket 沿用这种录制优先的设计，并把三件事放到了一起：

- **采集**：通过 USB 连接 1280×720 的 IMX636 事件相机；把事件和手机视频、IMU 一起录制；在手机上标定；每段录像都按传感器自己的时间轴检查。
- **计算**：在手机上运行稠密和稀疏的事件模型，并测量时间究竟花在了哪里。
- **编辑**：每个事件都属于一个图层；每次编辑都是一条规则；RAW 永远不变（见 [编辑器说明](docs/EVENT_LAYER_EDITOR.md)）。

据我们所知，EVpocket 是第一个在一部手机上同时完成采集、计算和编辑的系统，也是第一个面向原始事件流、基于图层的非破坏式编辑器。

### 采集：不丢数据流

- **录制走自己的通道。** 场景一快，事件率就会猛增，而这时手机还在忙别的事。和 EvHandy 一样，RAW 写入有自己独立的通路：手机跟不上时，丢数据的只是预览和模型，录像一个也不丢。
- **按传感器自己的时间轴检查。** 文件看起来完整，事件也可能缺了：我们遇到过每个数据块都写进去了、传感器时间轴上却有空洞的录像。EVpocket 清点每一个接收到的数据块，并检查每段录像的 EVT3 时间轴有没有空洞。

### 计算：在手机上跑模型

事件是稀疏的，所以很多人以为稀疏模型计算量小、跑得也更快。在手机上真是这样吗？不一定。帧式检测器（RVT）先把事件转成张量，在手机的 NPU 上几乎所有时间都在计算。稀疏的图检测器（DAGr）运算更少，但一半以上的时间花在建图、搬运数据和等待上。在手机上，运算更少不等于延迟更低：数据怎么流动，和算多少一样重要。完整分析（包括稀疏线性注意力检测器 SSLA）见论文。

### 编辑：可编辑的事件流

照片和视频早就有了编辑器，原始事件流却一直没有。EVpocket 用图层来编辑一段录像：

- **每个事件都属于一个图层**，比如运动物体、背景或噪声。属于哪一层，由一张有序的规则表决定。
- **每次编辑都是一条规则。** 规则可以是随时间变化的框、被跟踪的物体，或者一个噪声模型。框选、剪切、跟随，写下的都是规则。
- **RAW 永远不变。** 规则存在录像旁边一个小小的 `layers.json` 里，所以每次编辑都能撤销、修改，并精确重放。
- **手机和电脑用同一个引擎。** 手机的编辑模式和电脑端软件共用同一份代码，同一个编辑在两边得到的事件完全相同。

**任何算法都能提供图层。** 我们把写规则的算法叫作供应方（supplier）：噪声模型、跟踪器、手机上的去噪网络（MLPF）、运动场，或者你自己的 Python 脚本。供应方只写规则，所以它做了什么一目了然：你可以检查它的结果、动手修正，再重放。算法和人编辑的是同一条事件流，用的是同一套规则。

<p align="center">
  <img src="docs/media/edit_suppliers_evimo2.gif" width="480" alt="一段用移动相机录制的 EVIMO2 场景，按图层着色：相机自身运动能解释的是背景事件，运动物体是橙色">
  <br>
  <sub>用陀螺仪和事件拟合出运动场，它能解释相机自身运动产生的事件（背景层）；解释不了的就是运动物体（橙色）。数据：EVIMO2（<a href="https://arxiv.org/abs/2205.03467">Burner 等，2022</a>），移动相机。</sub>
</p>

**框选、剪切、对比。** 在电脑端软件里，点一下事件簇，或者拖一个框把物体框住，就能选中它。再点一下，就把它剪成单独的图层，存为一条规则。然后在 A 视图（原始）和 B 视图（编辑后）之间切换对比（见本页顶部）。手机上有同样的编辑模式。

**点一下，剪切跟着走。** 物体会动，一个关键帧不够。在电脑端软件里，Follow（跟随）会随时间跟踪选中的物体，并补上关键帧；跟丢了，再点一下就多一个关键帧。编辑事件流，就像编辑视频一样直接。

<p align="center">
  <img src="docs/media/edit_follow_hand.gif" width="760" alt="EVpocket 电脑端软件处理一段手机录下的手部运动：点一下选中手，再点一下剪掉，Follow 补上关键帧，回放时剪切一直跟着手">
  <br>
  <sub>点选、剪切、跟随、播放：剪切一直跟在运动的手上。数据：我们自己用手机录的事件流。</sub>
</p>

**状态。** 编辑器（图层、供应方、手机编辑模式和电脑端软件）已在本仓库的 `main` 中，在 `v1.0.0` 之后加入。[编辑器说明](docs/EVENT_LAYER_EDITOR.md) 介绍两端的用法、`layers.json` 文件和供应方约定。手机上的关键帧与跟踪还没有在真机上验证。

## v1.0.0 的功能

当前版本针对 **CenturyArks SilkyEvCam HD / EvC4A**（Sony IMX636，1280×720）
完成实机验证。首个公开版本为 `v1.0.0`，与论文对应。

| 模块 | 当前能力 |
|---|---|
| 连接与采集 | Android USB Host、USB 3.x OTG、异步事件流读取 |
| EVT3 | 原始数据保存、时间戳展开、实时解码 |
| 预览 | Canvas/OpenGL 渲染、旋转、时间窗口与显示模式 |
| 录制 | EVT3 RAW、可选 RGB/IMU、会话元数据与完整性状态 |
| 现场算法 | 事件主频检测，风扇场景首轮覆盖约 40–170 Hz |
| 标定 | 事件内参、RGB 内参、事件–RGB 双目标定与闪烁 ChArUco 工具 |
| 数据管理 | 本地回放、会话列表、系统分享与局域网导出 |
| 研究功能 | 事件辅助插帧原型与移动端算法运行框架 |

## 已验证硬件

- CenturyArks SilkyEvCam HD / EvC4A
- Sony IMX636，1280×720，EVT3
- Samsung Galaxy S24 Ultra（当前性能与完整性测试设备）
- Android 7.0 及以上、支持 USB Host/OTG 的设备

建议使用带外部供电的 USB 3.x OTG Y 线或 Hub。相同传感器并不代表相同的板卡协议；
未验证设备默认不会进入厂商专用初始化流程。完整边界见
[设备兼容性](docs/DEVICE_COMPATIBILITY.md)。

## 架构

```text
Event camera
    │
    ▼
USB capture ───────────────► RAW session writer
    │
    └──► bounded preview queue ─► EVT3 decoder ─► renderer
                                      │
                                      └──► algorithm coordinator
                                               ├── frequency analysis
                                               └── experimental algorithms
```

RAW 录制与实时预览采用独立处理边界；预览和算法在过载时只保留有界工作，录制结果则
通过会话元数据报告完整性状态。模块职责、线程边界和扩展入口见
[架构说明](docs/ARCHITECTURE.md)。

## 构建

推荐环境：JDK 21、Android Studio、Android SDK 36.1。

```bash
git clone https://github.com/betrian0928/EVpocket.git
cd EVpocket
./gradlew testDebugUnitTest assembleDebug
```

Debug APK 位于 `app/build/outputs/apk/debug/app-debug.apk`。需要 NDK 28.2.13676358，以及 NDK 自带的
`glslc`（在 `local.properties` 中设置 `glslc.dir`）。只构建 `arm64-v8a`。

**电脑端。** `./gradlew :desktop:run` 启动电脑端编辑器（Compose Multiplatform Desktop，JDK 17 或更新）；
`./gradlew :core:test :desktop:test` 运行它的测试。

**Release 与签名。** `./gradlew assembleRelease` 会启用 R8。如果仓库根目录有 `keystore.properties`
（已被 git 忽略，包含 `storeFile`、`storePassword`、`keyAlias`、`keyPassword` 四项），或者设置了
`EVPOCKET_KEYSTORE`、`EVPOCKET_KEYSTORE_PASSWORD`、`EVPOCKET_KEY_ALIAS`、`EVPOCKET_KEY_PASSWORD`
环境变量，就会产出签名 APK；否则产出未签名的 `app-release-unsigned.apk`。

**NPU（可选）。** 默认构建不包含 Qualcomm QNN，DAGr 的 RGB 分支在 XNNPACK 或 CPU 上运行。论文中 RGB 分支的
NPU 时间来自 `-Pevpocket.qnn=true` 构建，该构建会引入 Qualcomm 按专有许可分发的 QNN runtime，只供
自行构建、自行使用，见 [第三方声明](THIRD_PARTY_NOTICES.md)。

主要依赖：

- AndroidX / CameraX
- OpenCV 4.10
- ONNX Runtime Android 1.20（默认不含 QNN）

## 快速使用

1. 接通外部供电并连接事件相机；
2. 打开 HandyEvent，授予系统 USB 权限；
3. 等待状态变为“已连接”，确认实时事件画面；
4. 点击底部中央录制按钮开始或停止会话；
5. 在图库中检查完整性状态并导出数据。

详细步骤见 [快速开始](docs/GETTING_STARTED.md)。

## 性能

在 S24 Ultra 与 SilkyEvCam HD 的当前验证组合上，两次开启预览的 RAW 录制达到
144.2 MB/s 和 **156.3 MB/s**，对应会话未报告应用侧丢块或检测到的 EVT3 源时间轴
空洞。RAW 字节率与解码事件率不是同一指标，测量定义见
[性能说明](docs/PERFORMANCE.md)。

## 项目状态

- **稳定边界**：USB连接、EVT3预览、RAW录制、回放、导出、完整性元数据；
- **实验边界**：频率估计、相机标定、事件–RGB融合与插帧；
- **开发中**：上文介绍的事件图层编辑器（`v1.0.0` 之后进入 `main`；手机上的关键帧与跟踪还没有在真机上验证）；
- **设备边界**：目前只承诺文档列出的已验证硬件。

HandyEvent 是研究与现场验证工具，不是校准计量或安全关键设备。

## 论文与实验记录

`tools/` 包含论文测量所用的研究脚本。原始设备日志、逐次测量数据和实验记录不在公开仓库中；脚本中
`docs/experiments/` 下的输出路径会在本地运行时创建。这些脚本面向当时的调试构建，使用前请通过环境变量
`ANDROID_SERIAL`（以及 `ANDROID_HOME`，如需要）指定设备和 SDK。

## 文档

- [快速开始](docs/GETTING_STARTED.md)
- [架构说明](docs/ARCHITECTURE.md)
- [事件图层编辑器](docs/EVENT_LAYER_EDITOR.md)
- [设备兼容性](docs/DEVICE_COMPATIBILITY.md)
- [性能说明](docs/PERFORMANCE.md)
- [贡献指南](CONTRIBUTING.md)
- [隐私说明](PRIVACY.md)
- [安全策略](SECURITY.md)
- [第三方声明](THIRD_PARTY_NOTICES.md)

## 引用

```bibtex
@inproceedings{wang2026evpocket,
  title     = {{EVpocket}: Portable Multimodal Event Capture and On-Phone Processing},
  author    = {Wang, Qingyu and Song, Xingzhen and Zhang, Kaihang and Chen, Kaixu and Xie, Zihang and Tsukada, Masato},
  booktitle = {Asian Conference on Computer Vision (ACCV) Workshops},
  year      = {2026}
}
```

## 许可证与声明

原创 HandyEvent 代码按 [GPL-3.0-only](LICENSE) 发布。第三方库、模型、数据、厂商资料和
商标继续受各自条款约束，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

HandyEvent 与 CenturyArks 或 Prophesee 不存在隶属或官方认证关系；产品名称仅用于说明
兼容性与测试范围。
