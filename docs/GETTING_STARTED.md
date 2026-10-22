# HandyEvent 快速开始

本文面向首个 `v0.1.0-alpha`。当前没有稳定发行版时，请从源码构建；不要从不明 APK
下载站安装。

## 1. 准备硬件

- CenturyArks SilkyEvCam HD / EvC4A（当前唯一验证连接的相机）；
- 支持 USB 3.x Host/OTG 的 Android 7.0 及以上手机；
- 推荐带外部供电的 USB 3.x OTG Y 线或 hub；
- 一根确认支持 SuperSpeed 数据的短 USB 线。

同为 IMX636 不代表控制协议相同。Prophesee EVK4 在当前版本中只会被识别，不会连接。

## 2. 构建

推荐 JDK 21、Android Studio 和 Android SDK 36.1：

```bash
git clone https://github.com/betrian0928/HandyEvent.git
cd HandyEvent
./gradlew testDebugUnitTest assembleDebug
```

Debug APK 输出到 `app/build/outputs/apk/debug/app-debug.apk`。首个公开 Release 应提供签名
APK 和 SHA-256；debug APK 只用于开发测试。

## 3. 首次连接

1. 给供电 hub/Y 线接通外部电源，再连接相机与手机；
2. 打开 HandyEvent；若系统询问 USB 权限，核对设备后允许；
3. 等待连接状态变为 Live，并观察事件率、RAW 字节率和错误状态；
4. 若设备被识别为未知或端点不匹配，不要通过改 VID/PID 强制连接；
5. 在设置页复制兼容报告，通过 Device support issue 提交。

## 4. 录制与完整性

录制会在应用私有目录创建一个会话，可能包含：

- `events.raw`：带 EVT3 ASCII 头的事件数据；
- `meta.json`：相机、ROI、bias、ERC、丢块与时间轴完整性信息；
- `imu.bin`：可选 IMU；
- `rgb.mp4`：可选手机 RGB；
- 其他导出或实验结果。

停止录制后先看完整性结论：

- **OK**：手机侧无已知块丢失，且未检测到 EVT3 源时间轴 gap；
- **source gaps**：RAW 文件已完整写入，但相机/上游事件时间轴存在空洞；
- **corrupt / host loss**：手机侧队列、写入或 USB 路径发生数据损失；
- **empty**：没有有效 RAW 数据。

“预览看起来正常”不等于 RAW 完整；“MB/s 很高”也不等于 MEv/s 或无丢失。

## 5. P0 振动频率

1. 固定相机和被测风扇/电机，避免手持抖动；
2. 让目标运动区域在画面内覆盖足够像素；
3. 开启振动频率功能并等待分析窗稳定；
4. 记录 Hz、置信度、ROI、距离、光照和档位；
5. 需要定量验证时，用转速计或加速度计提供真值。

当前 40–170 Hz 风扇结果是首轮可行性测试，不是已校准量程。旋转设备可能每转产生多次
视觉周期，因此 `RPM = Hz × 60` 只在确认“一转一次脉冲”时成立。

## 6. 导出

可以在可信局域网中手动开启 WiFi 传输，并把 App 显示的完整 token URL 复制到电脑。
服务使用明文 HTTP；同网段攻击者可能嗅探 URL。不要在公共 WiFi 开启，也不要公开截图
包含的活动 token。

## 7. 获取帮助

- 设备边界：[DEVICE_COMPATIBILITY.md](DEVICE_COMPATIBILITY.md)
- 性能口径：[PERFORMANCE.md](PERFORMANCE.md)
- 普通错误：Bug report issue 模板
- 新相机：Device support issue 模板
- 安全问题：仓库的私有 Security Advisory
