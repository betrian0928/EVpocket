# 设备兼容性

HandyEvent 将“传感器型号”和“相机板卡协议”分开管理。共享Sony IMX636、1280×720或
EVT3格式，不代表两款USB相机可以使用相同的连接流程。

## 支持矩阵

| 设备 | 状态 | App行为 |
|---|---|---|
| CenturyArks SilkyEvCam HD / EvC4A | 已完成实机验证 | 允许连接、预览、配置和录制 |
| Prophesee EVK4 | 可识别，尚未完成Android传输适配 | 显示兼容报告，不初始化 |
| 其他相机或硬件变体 | 未验证 | 显示兼容报告，不初始化 |

当前验证设备的基本信息：

- Sony IMX636，1280×720；
- EVT3事件格式；
- USB VID:PID `31F7:0003`；
- 已验证的USB接口和端点组合。

## 为什么需要设备配置

完整支持一款事件相机至少涉及：

1. USB身份、接口和端点；
2. 板卡连接与控制协议；
3. 事件格式和传感器几何；
4. Bias、ROI、ERC等可配置能力；
5. 断开、重连和录制完整性行为。

HandyEvent只为经过验证的组合创建可连接配置，未知设备保持fail-closed。

## 提交新设备

1. 打开App设置页并执行“扫描设备”；
2. 复制设备兼容报告；
3. 使用GitHub的Device support模板提交；
4. 附上准确型号、固件版本和公开SDK/驱动链接；
5. 不上传USB序列号、私人录制、固件或受限制材料。

报告仅包含适配所需的描述符信息，不采集USB序列号。

## 接入验收

新设备进入支持矩阵前需要完成：

- 初始化和连续预览；
- RAW录制与完整性检查；
- Bias、ROI和ERC能力验证；
- 断开、重连和异常状态恢复；
- 算法开启/关闭不影响RAW会话；
- 对应的单元测试和真实设备记录。

增加设备适配不应改写已经验证的USB收包、RAW队列或EVT3解码路径。

参考：

- [CenturyArks SilkyEvCam HD](https://centuryarks.com/en/silkyevcam-hd/)
- [Prophesee OpenEB](https://github.com/prophesee-ai/openeb)
