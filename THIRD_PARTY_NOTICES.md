# Third-Party Notices

HandyEvent的根许可证仅适用于项目有权授权的原创代码。第三方库、模型、工具、数据和商标
继续适用其各自许可证与使用条款。

## 构建与运行依赖

| 组件 | 上游项目 | 主要许可证 |
|---|---|---|
| AndroidX / CameraX | <https://github.com/androidx/androidx> | Apache-2.0 |
| Material Components | <https://github.com/material-components/material-components-android> | Apache-2.0 |
| OpenCV Android | <https://github.com/opencv/opencv> | Apache-2.0 |
| Microsoft ONNX Runtime | <https://github.com/microsoft/onnxruntime> | MIT及其第三方声明 |
| JUnit 4 | <https://github.com/junit-team/junit4> | EPL-1.0 |
| Gradle Wrapper | <https://github.com/gradle/gradle> | Apache-2.0 |
| Kotlin 标准库 | <https://github.com/JetBrains/kotlin> | Apache-2.0 |
| Compose Multiplatform（电脑端 `:desktop`） | <https://github.com/JetBrains/compose-multiplatform> | Apache-2.0 |
| Skiko（Compose Desktop 的渲染库） | <https://github.com/JetBrains/skiko> | Apache-2.0 |

实际版本以 `gradle/libs.versions.toml`、`app/build.gradle.kts`、`core/build.gradle.kts` 和 `desktop/build.gradle.kts` 为准。发布构建还应审查解析后
的传递依赖许可证清单。

## 字体

`app/src/main/res/font/jetbrains_mono_regular.ttf` 和 `jetbrains_mono_bold.ttf` 是 JetBrains Mono
（<https://github.com/JetBrains/JetBrainsMono>），按 SIL Open Font License 1.1 分发；许可证全文在
`app/src/main/assets/licenses/JetBrainsMono-OFL.txt`。

## 电脑端 Python 供应方的依赖

`tools/motion_field_fit.py` 和 `tools/evt3_layers.py` 运行时需要 numpy（BSD-3-Clause）和 numba
（BSD-2-Clause），`evt3_layers.py` 的 HDF5 导出另需 h5py（BSD-3-Clause）。这些包不随本仓库分发。

## Qualcomm QNN runtime（仅可选构建）

公开源码和公开APK默认**不包含**Qualcomm QNN：默认构建使用 `com.microsoft.onnxruntime:onnxruntime-android`，
DAGr的RGB分支在XNNPACK或CPU上运行。

使用 `./gradlew assembleRelease -Pevpocket.qnn=true` 构建时，会额外引入
`com.microsoft.onnxruntime:onnxruntime-android-qnn` 和 `com.qualcomm.qti:qnn-runtime`，后者按
Qualcomm自身的专有许可分发（见其AAR中的LICENSE.pdf/NOTICE.txt）。该选项仅供使用者自行构建、
自行使用；本项目不分发包含QNN的APK。

## DAGr移植与权重

- 上游项目：<https://github.com/uzh-rpg/dagr>，许可证GPL-3.0。
- 论文：Gehrig, Scaramuzza, "Low-latency automotive vision with event cameras", Nature 629 (2024)。
- HandyEvent中的DAGr事件图、样条卷积、池化和检测头的Android/Vulkan实现，是参照上游源码编写的移植，
  按GPL-3.0发布。
- `app/src/main/assets/dagr-weights/` 以及 `app/src/androidTest/assets/` 中的 `golden_*`、`block1_params`、
  `lut_layer1` 张量，取自上游公开的 `dagr_s_50` 检测checkpoint（未重新训练），或由其计算得到。
- 该checkpoint在DSEC-Detection上训练。DSEC数据集按CC BY-SA 4.0提供：<https://dsec.ifi.uzh.ch/>。

## RVT导出脚本

- 上游项目：<https://github.com/uzh-rpg/RVT>，许可证MIT。
- `tools/rvt_gate/export_rvt_t_*.py` 把作者公开的RVT-T checkpoint导出为ONNX。导出的ONNX文件**不随本
  仓库分发**；`tools/rvt_gate/SHA256SUMS.txt` 只用于核对使用者自行导出的结果。
- 这些checkpoint分别在Prophesee Gen1和1 Mpx（Prophesee自动驾驶检测数据集）上训练；使用者下载checkpoint
  和数据集时，需遵守其各自的条款。

## 硬件定义

IMX636公开寄存器定义和字段语义参考Prophesee OpenEB：

- <https://github.com/prophesee-ai/openeb>
- Apache License 2.0

HandyEvent不是CenturyArks或Prophesee的官方SDK。相机和传感器名称仅用于说明互操作性。

## 项目自训练模型

`app/src/main/assets/model.onnx` 是HandyEvent项目自行训练并导出的YOLOv8n检测权重，不是
来源不明的第三方模型文件。当前文件的SHA-256为：

```text
18edcb603fc5df8bc34029f2ec84b0518146c335f3cb67b5522cf302f6238f7a
```

模型使用Ultralytics YOLO训练与导出，文件元数据标记其默认适用AGPL-3.0。模型权重、训练
工具与包含该模型的发行方式应遵守Ultralytics适用条款；如采用单独的商业许可，则以该许可
为准。训练数据不随本仓库发布，其使用权和隐私责任由数据提供方另行确认。

## MLPF事件去噪研究权重

`app/src/main/java/com/example/handyevent/MlpfModelWeights.kt` 包含从 SensorsINI `dnd_hls`
项目论文模型转换得到的量化参数：

- 上游项目：<https://github.com/SensorsINI/dnd_hls>
- 固定上游提交：`869bf8aa118fac002ce014b598e54e4f6e7f8c60`
- 原模型：`hls4ml_model_generation/0316_soft_4bit_alpha1_sigmoid.h5`
- 原模型SHA-256：`730945c9b1bdca187a0dca436ac69088eec660adf0bd2bbc86879722633838e6`
- 许可证：[CERN-OHL-W-2.0](https://github.com/SensorsINI/dnd_hls/blob/869bf8aa118fac002ce014b598e54e4f6e7f8c60/LICENSE.txt)

2026-08-23的修改仅把第一层4-bit权重按有符号十六进制半字节打包，并在应用启动时展开为
稀疏边表；数值未改变。上述参数及其修改继续适用CERN-OHL-W-2.0。围绕参数编写的
HandyEvent Android适配、因果状态管理和基准代码属于项目原创代码，适用项目根许可证。

## 图标与商标

Material Icons适用Apache-2.0。Android、CenturyArks、SilkyEvCam、Prophesee、Sony、
IMX636、OpenCV、ONNX Runtime及其他名称属于各自权利人。参见 [TRADEMARKS.md](TRADEMARKS.md)。
