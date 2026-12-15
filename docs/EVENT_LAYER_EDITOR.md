# 事件图层编辑器（手机与电脑端）

EVpocket 的编辑器把一段原始事件流（EVT3 RAW）当作只读的底片。每个事件由**规则**分到一个**图层**，每个图层可以显示或隐藏。剪掉一个物体，就是加一条规则，把这个物体的事件放进一个隐藏层；RAW 文件本身从不改写。所有编辑保存在录像旁边的 `layers.json` 里。

手机和电脑运行同一份核心代码（`:core`）：同一份 `layers.json` 在两边得到逐事件相同的分层。编辑器在 `v1.0.0` 之后加入本仓库，见 [CHANGELOG](../CHANGELOG.md)。

## 1. 代码在哪里

| 位置 | 内容 |
|---|---|
| `core/` | 纯 JVM 核心，手机和电脑共用：图层与规则（`EventLayers.kt`）、逐事件分层（`LayerAssigner.kt`）、编辑命令（`LayerEdits.kt`）、点选（`ClusterSelector.kt`）、关键帧与跟踪（`KeyframeTracker.kt`）、可定位的回放（`PlaybackEngine.kt`、`Evt3TimeIndex.kt`）、EVT3 解码（`Evt3Decoder.kt`、`Evt3ParallelDecoder.kt`）、MLPF 去噪与判定缓存（`MlpfEventDenoiser.kt`、`MlpfLogitCache.kt`）、自动分层（`AutoLayering.kt`）、IMU 运动场（`ImuMotionField.kt`）、命令行 `evlayers`（`EvLayersCli.kt`） |
| `desktop/` | 电脑端软件（Kotlin + Compose Multiplatform Desktop） |
| `app/` | 手机端：回放页的编辑模式（`PlaybackFragment.kt`、`EditOverlayView.kt`、`EditTimelineView.kt`、`TimelineGrips.kt`）和按层着色的渲染（`EventRenderer.kt`、`OpenGlEventBackend.kt`） |
| `tools/` | Python：`evt3_layers.py`（numpy 版 EVT3 解码和 `layers.json` 规则）、`motion_field_fit.py`（运动场供应方）、`suppliers.json`（电脑端读取的供应方清单） |

核心里还有配对 A/B 测量用的类（`MosAbWindowing.kt`、`PairedAbProbe.kt`、`IdentityProbe.kt` 等），`evlayers` 命令行会用到它们；手机上对应的检测器 A/B 按钮这次没有公开。

## 2. 规则与图层文件

规则有五种：框加时间窗（`BoxTime`）、像素集（`PixelSet`，例如热像素）、轨迹（`Track`，由带像素形状的关键帧组成）、噪声（`Noise`，BAF 或 MLPF 判定）和运动场（`MotionField`，按窗拟合的背景或对象运动）。每条规则可以单独停用，也可以改起止时间。

录像旁边的文件：

- `layers.json`：图层和规则。手机的会话目录里一份 RAW 配一个 `layers.json`。电脑上多份 RAW 放在同一目录时用 `<RAW 名>_layers.json`，查找时它优先。写入时先写临时文件再原子替换；RAW 永远只读。
- `.idx`：时间索引，用来定位，第一次打开录像时生成，手机、电脑和 `evlayers` 共用。
- `<RAW 名>.mlpf`：可选的 MLPF 判定缓存（每个事件 2 字节），让带噪声层的密集录像能流畅回放。

## 3. 在手机上编辑

1. 在相册里打开一段录像，进入回放页。
2. 点「编辑」进入编辑模式（回放会先暂停）。在画面上点一下，选中手指下的一团事件；按住拖动，框出一块区域。
3. 选区自带一个时间窗：「[ 起点」「终点 ]」把起点或终点设到当前帧，「0.1s」「0.5s」「2s」设长度，「到结尾」一直延到录像结束。
4. 「✂ 删除」把选区放进隐藏层；「◰ 隔离」只显示它；「◻ 标注」新建一个可见的层。
5. 「B 编辑后」和「A 原始」在编辑后的流与原始流之间切换；「◐ 分层色」按层着色；「撤销」「重做」。
6. 层操作有「隐藏」「独显」「全部显示」「删除层」。「⟲ 自动分层」按运动和时间自动分层；录像带手机 IMU 数据时，「⟲ IMU 运动场」把相机运动能解释的事件分到背景层。
7. 「＋关键帧」「－关键帧」「跟踪」和电脑端的关键帧与跟踪相同（见第 4 节）。

手机每次编辑都会立即写回 `layers.json`。

## 4. 电脑端软件

运行：

```bash
./gradlew :desktop:run
./gradlew :desktop:run --args="<path/to/events.raw>"
```

在 Android Studio 里是 Gradle 面板的 `desktop › compose desktop › run`。窗口里点「打开 RAW」、按 Ctrl+O，或把 `.raw` 拖进窗口；拖进 `.json` 是打开图层文件。电脑端只在保存时写文件（Ctrl+S，另存为 Ctrl+Shift+S）；标题栏的 ● 表示有未保存的修改。

编辑流程和手机相同：按「✎ 编辑」或 E 进入编辑模式，点选或框选，设时间窗，然后「✂ 剪掉」「隔离」或「标注」。

**关键帧与跟踪。** 提交一次点选后，这一层就是选中层。往后走几帧，再点同一个物体，按「＋关键帧」，这次点选就成为轨迹在这一时刻的关键帧。「跟踪」从轨迹的最后一个关键帧开始，在当初点选的那个视图里每 40 ms 自动重新选一次，直到轨迹终点或跟丢；如果轨迹起点比第一个关键帧早，也会往回走到起点。

**时间线。** 每个图层一行，规则的时间跨度画成色条。拖动色条两端改起止时间，拖动中间平移。不在编辑模式时，[ 和 ] 把选中规则的起点、终点设到当前帧，Delete 删除这条规则。

**快捷键**（侧栏底部「快捷键 ▸」里有完整列表）：

| 键 | 作用 |
|---|---|
| 空格 | 播放 / 暂停 |
| ← / →（加 Shift） | 前后 10 ms（100 ms） |
| Home / End | 到开头 / 结尾 |
| B | 切换 A（原始）/ B（编辑后） |
| L | 按图层着色 |
| E | 进出编辑模式 |
| [ / ] | 时间窗（或选中规则）的起点 / 终点设到当前帧 |
| Delete | 剪掉选区（或删除选中规则） |
| Esc | 取消选区 / 退出编辑模式 |
| Ctrl+Z；Ctrl+Y 或 Ctrl+Shift+Z | 撤销；重做 |
| K；Shift+K | 加关键帧；删关键帧 |
| , / . | 跳到上一个 / 下一个关键帧 |
| T | 跟踪（再按取消） |
| F；= / − | 时间线显示全片；放大 / 缩小 |

**不开窗口的用法。** `snapshot` 把某一时刻渲染成图片，走的是和窗口相同的管线：

```bash
./gradlew :desktop:run --args="snapshot --raw <evt3.raw> --out frame.png --at 8.0 --window-ms 20 --by-layer --view a --sidecar <layers.json>"
```

命令行工具 `evlayers`：`./gradlew :core:evlayersJar` 生成 `core/build/libs/evlayers.jar`，然后：

```bash
java -jar core/build/libs/evlayers.jar auto --raw <evt3.raw> --out <layers.json>   # 自动分层
java -jar core/build/libs/evlayers.jar mlpf --raw <evt3.raw>                       # 生成 MLPF 判定缓存
java -jar core/build/libs/evlayers.jar play --raw <evt3.raw> --sidecar <layers.json> --check   # 无窗口回放测速
```

MLPF 判定缓存默认写在 RAW 旁边；`-Dhandyevent.cacheDir=<目录>` 可以改到别处。

## 5. 供应方（supplier）

任何算法都可以给事件流提供图层，只要它写出规则。电脑端侧栏的「供应商」页把它们放在一起，每次运行的结果都是一次可撤销的编辑。

内置的三个和手机是同一份代码：噪声规则（BAF 或 MLPF，可以选「加入后隐藏」直接去噪）、自动分层，以及 IMU 运动场（录像目录里有手机的 `imu.bin` 时出现）。

Python 供应方由清单 `tools/suppliers.json` 列出，本仓库带两条：`motion_field_fit`（v8）和 `motion_field_fit_v7`。它们是同一个脚本：每 40 ms 一窗，用对比度最大化拟合相机和对象的平移，写出背景和对象两条运动场规则。v8 背景更纯，v7 背景覆盖更多。

清单的每一条写：

- `command`：命令行，可用占位符 `{python}`、`{tools}`、`{in}`、`{out}`、`{outdir}`、`{raw}`、`{raw_stem}`、`{start_us}` 等；
- `params`：参数（开关、选项、整数、数字、文本），面板照着生成控件；
- `input`：`segment`（读当前图层和一个时间片段）或 `none`；
- `output`：`full`（输入加新增，默认替换当前图层）或 `additions`（一套独立的图层，默认合并到当前）；
- `replaces`：运行前去掉哪类规则的层，例如 `motion_field`；
- 可选的 `window_us`（时间窗网格）和 `match`（一个正则表达式：只对文件名（不含扩展名）与它完全匹配的录像显示）。

约定：

- 每次运行有自己的目录，默认在录像旁边：`<RAW 名>_suppliers/<供应方>-<时间>/`，里面是 `in/`、`out/`、`run.log`；用 `-Dhandyevent.supplierWork=<目录>` 改到别处。
- `input: segment` 的供应方拿到 `in/<名>_layers.json` 和 `in/<名>_segment.json`（`raw`、`start_us`、`end_us`、`window_us`、`base_event_ts_us`）。它把结果 `*_layers.json` 写进 `out/`。
- 命令用 `python -I -X utf8 -u` 启动，输出逐行显示在面板里，可以取消。Python 默认是 PATH 上的 `python`，可用 `-Dhandyevent.python` 或环境变量 `HANDYEVENT_PYTHON` 指定。
- 两个运动场脚本需要 numpy 和 numba；`evt3_layers.py` 的 HDF5 导出另需 h5py。

加一个供应方，只要在清单里加一条，再按上面的约定读写文件，不用改 Kotlin 代码。

## 6. 测试

```bash
./gradlew :core:test :desktop:test testDebugUnitTest
```

GitHub Actions 跑的是同样的测试，外加 `lintDebug` 和 `assembleDebug`。`core` 里需要真实录像的测试默认跳过；给出 `-Dhandyevent.realRaw=<evt3.raw>`（和 `-Dhandyevent.realOut=<目录>`）时才运行。

## 7. 已知限制

- 已有规则在时间线上只能改时间（拖两端、平移、停用、删除）；框和轨迹还不能在画面上拖动或改大小。
- 供应方一次只跑一个，结果只能整体替换或合并。
- 手机端的关键帧、跟踪、时间线把手、按密度点选和手机上的 MLPF 缓存还没有在真机上验证；跟踪目前主要在电脑端使用。
- 录像超过 2^31 µs（约 35.8 分钟）时，解码器的 32 位时间戳会回绕；回放和运动场规则还没有处理这种情况。
- 电脑端还没有打包成安装程序，需要经 Gradle 运行。
- 代码注释里的 `§` 编号指向内部设计笔记，这些笔记没有公开。
