# EVpocket（HandyEvent）

> 本仓库是论文 **EVpocket: Portable Multimodal Event Capture and On-Phone Processing**（AECV 2026，ACCV 2026 Workshop）的应用源码与测量工具。论文中的手机端测量均在 Samsung Galaxy S24 Ultra（Snapdragon 8 Gen 3）上完成。应用代码内部仍沿用开发代号 HandyEvent。

> **新闻（2026 年 10 月）：** 论文已被 [AECV 2026](https://keio-univ.notion.site/Call-for-Papers-AECV-2026-0d7ccea98d4d4b18947048d81ba46937)（ACCV 2026 Workshop on Advances in Event-based Computer Vision，2026 年 12 月 15 日，日本大阪）接收，将收录于 ACCV 2026 Workshop 论文集。

[English](README.en.md) · 简体中文

**HandyEvent** 是一款面向事件相机的 Android 现场采集工具。手机通过 USB 3.x
直接连接事件相机，完成预览、RAW 录制、回放、导出、传感器配置和端侧算法验证，
无需携带电脑。

当前版本针对 **CenturyArks SilkyEvCam HD / EvC4A**（Sony IMX636，1280×720）
完成实机验证。首个公开版本为 `v1.0.0`，与论文对应。

## 主要能力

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
- **设备边界**：目前只承诺文档列出的已验证硬件。

HandyEvent 是研究与现场验证工具，不是校准计量或安全关键设备。

## 论文与实验记录

`tools/` 包含论文测量所用的研究脚本。原始设备日志、逐次测量数据和实验记录不在公开仓库中；脚本中
`docs/experiments/` 下的输出路径会在本地运行时创建。这些脚本面向当时的调试构建，使用前请通过环境变量
`ANDROID_SERIAL`（以及 `ANDROID_HOME`，如需要）指定设备和 SDK。

## 文档

- [快速开始](docs/GETTING_STARTED.md)
- [架构说明](docs/ARCHITECTURE.md)
- [设备兼容性](docs/DEVICE_COMPATIBILITY.md)
- [性能说明](docs/PERFORMANCE.md)
- [贡献指南](CONTRIBUTING.md)
- [隐私说明](PRIVACY.md)
- [安全策略](SECURITY.md)
- [第三方声明](THIRD_PARTY_NOTICES.md)

## 许可证与声明

原创 HandyEvent 代码按 [GPL-3.0-only](LICENSE) 发布。第三方库、模型、数据、厂商资料和
商标继续受各自条款约束，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

HandyEvent 与 CenturyArks 或 Prophesee 不存在隶属或官方认证关系；产品名称仅用于说明
兼容性与测试范围。
