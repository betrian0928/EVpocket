package com.example.handyevent

import android.hardware.usb.UsbConstants
import android.hardware.usb.UsbDevice

/**
 * 板卡传输协议 —— 决定用哪套命令把相机带起来。
 *
 * 传感器寄存器层（[SensorConfigController]）两种板卡共用，差异只在这一层封装；
 * 这也是 PRD R8「双设备」把工作量框在传输层的依据。
 */
enum class BoardTransport {
    /** CenturyArks 私有命令，本项目抓包逆向所得 —— 见 [SilkyEvCamInit] */
    SILKY_PRIVATE,

    /** Prophesee EVK4 的 Treuzell 协议（OpenEB `src/boards/treuzell`）——**尚未移植** */
    TREUZELL,

    /** 未知板卡：只允许读事件流，不下发任何初始化或寄存器命令 */
    UNKNOWN
}

/**
 * 一台事件相机的静态画像：怎么认出它、怎么跟它说话、它的像素阵列多大。
 *
 * 拆出来的原因是原先这些常量散在四处——VID/PID 在 `MainActivity`、端点地址在
 * `UsbReader.open()`、几何在 `RecordingManager` 的 RAW 头里——换一台相机要改三个
 * 文件且互不知情。现在识别、传输、几何由同一份画像给出。同板卡协议的已验证别名
 * 可以加记录；不同板卡仍必须实现传输适配器并通过实机验证，不能只补一个 VID/PID。
 *
 * @param dataInAddress 事件流 BULK IN 端点地址；null = 交给 [selectEndpoints] 启发式发现
 */
data class DeviceProfile(
    val vendorId: Int,
    val productId: Int,
    val displayName: String,
    /** 板卡集成商 —— 写进 EVT3 头的 `camera_integrator_name`，Metavision 侧据此选插件 */
    val integrator: String,
    val sensor: String,
    val width: Int,
    val height: Int,
    val transport: BoardTransport,
    val dataInAddress: Int? = null,
    val cmdOutAddress: Int? = null,
    val cmdInAddress: Int? = null,
    /**
     * 几何是否确知。未知设备沿用 IMX636 的 1280×720 只是**假设**，必须随录制落盘，
     * 否则下游按 RAW 头解析会静默错位而无从发现。
     */
    val geometryKnown: Boolean = true
) {
    /** 是否在注册表里有据可查。 */
    val isKnown: Boolean get() = transport != BoardTransport.UNKNOWN

    /**
     * 能否自动完成初始化。
     *
     * ⚠ 只有这一项为 true 时才允许下发私有命令。把 CenturyArks 的私有帧打到
     * Prophesee 板子上是未定义行为，宁可不连也不能盲发。
     */
    val canInitialize: Boolean get() = transport == BoardTransport.SILKY_PRIVATE

    /** 寄存器读写是否可用（bias / ROI / ERC 配置的前提）。 */
    val supportsRegisterAccess: Boolean get() = transport == BoardTransport.SILKY_PRIVATE

    val vidPid: String
        get() = "0x%04X:0x%04X".format(vendorId, productId)

    companion object {
        /** CenturyArks SilkyEvCam HD —— 本项目的主力设备，端点与协议均已实测。 */
        val SILKY_EVCAM_HD = DeviceProfile(
            vendorId = 0x31F7, productId = 0x0003,
            displayName = "SilkyEvCam HD", integrator = "CenturyArks", sensor = "IMX636",
            width = 1280, height = 720,
            transport = BoardTransport.SILKY_PRIVATE,
            // 实测：0x81 出事件流、0x82 回命令响应。文件里曾有注释把两者写反，
            // 以此处为准（app 能跑通即证据）。
            dataInAddress = 0x81, cmdOutAddress = 0x02, cmdInAddress = 0x82
        )

        /**
         * Prophesee EVK4 —— 同为 IMX636，但走 Cypress CX3 + Treuzell。
         *
         * VID/PID 出处：OpenEB `metavision_cx3_updater.cpp:171`（见 PRD 附录 C）。
         * 端点地址**未实测**，故留空走启发式。传输层未移植前只能识别、不能初始化。
         */
        val EVK4 = DeviceProfile(
            vendorId = 0x04B4, productId = 0x00F5,
            displayName = "Prophesee EVK4", integrator = "Prophesee", sensor = "IMX636",
            width = 1280, height = 720,
            transport = BoardTransport.TREUZELL
        )

        val KNOWN: List<DeviceProfile> = listOf(SILKY_EVCAM_HD, EVK4)

        /** 注册表精确查找。 */
        fun find(vendorId: Int, productId: Int): DeviceProfile? =
            KNOWN.firstOrNull { it.vendorId == vendorId && it.productId == productId }

        /**
         * 给任意 USB 设备一份画像：认识的用注册表，不认识的合成一份 UNKNOWN。
         *
         * 不认识也返回画像而不是 null，是为了让「插上没反应」变成「插上能看见、
         * 但明确告诉你还不支持」——后者才是可诊断的。
         */
        fun of(device: UsbDevice): DeviceProfile =
            find(device.vendorId, device.productId) ?: unknown(
                device.vendorId, device.productId, device.productName
            )

        fun unknown(vendorId: Int, productId: Int, productName: String? = null): DeviceProfile =
            DeviceProfile(
                vendorId = vendorId, productId = productId,
                displayName = productName?.takeIf { it.isNotBlank() }
                    ?: "未知设备 0x%04X:0x%04X".format(vendorId, productId),
                integrator = "unknown",
                sensor = "unknown",
                // IMX636 家族是 PRD 声明的硬件边界，未知设备先按它假设，
                // 但 geometryKnown=false 会让这个假设一路写进元数据。
                width = 1280, height = 720,
                transport = BoardTransport.UNKNOWN,
                geometryKnown = false
            )
    }
}

/** 一个 BULK 端点的纯数据描述 —— 脱开 Android 类型，便于对选取逻辑做单测。 */
data class BulkEndpointDescriptor(
    val interfaceIndex: Int,
    val address: Int,
    val isIn: Boolean,
    val maxPacketSize: Int
)

/** [selectEndpoints] 的结果：同一个接口上的三个端点地址。 */
data class EndpointSelection(
    val interfaceIndex: Int,
    val dataIn: Int,
    val cmdOut: Int?,
    val cmdIn: Int?
)

/**
 * 从设备的 BULK 端点里挑出事件流与命令通道。
 *
 * 原实现把 `0x81`/`0x82` 直接写死在 `if` 里，换任何一台端点编号不同的相机都会
 * 卡在「No BULK IN 0x81 endpoint」。这里改成两级：
 *
 * 1. 画像声明了地址且设备上确实存在 → 用画像的（已实测设备不受启发式影响）
 * 2. 否则启发式：**先按最大包长、再按地址升序**排 IN 端点，第一个当事件流、
 *    第二个当命令响应；OUT 取地址最小的当命令下发口
 *
 * 排序规则的依据：数据端点通常协商到更大的包长（SS 1024），而命令端点常更小；
 * 包长相同时退回地址顺序，正好复现 SilkyEvCam 实测的 0x81=数据、0x82=响应。
 *
 * 所有端点必须来自同一个接口 —— Android 是按接口 claim 的，跨接口选取拿不到。
 *
 * @return null 表示没有任何可用的 BULK IN，设备不可能是事件相机
 */
fun selectEndpoints(
    profile: DeviceProfile,
    endpoints: List<BulkEndpointDescriptor>
): EndpointSelection? {
    if (endpoints.isEmpty()) return null

    // 画像优先：声明的地址必须在同一个接口上齐活，否则视为不匹配（换了固件版本
    // 等情况）并退回启发式，而不是硬失败。
    profile.dataInAddress?.let { wantData ->
        val hit = endpoints.firstOrNull { it.isIn && it.address == wantData }
        if (hit != null) {
            val sameIface = endpoints.filter { it.interfaceIndex == hit.interfaceIndex }
            val cmdOut = profile.cmdOutAddress
                ?.let { a -> sameIface.firstOrNull { !it.isIn && it.address == a } }
                ?: sameIface.filter { !it.isIn }.minByOrNull { it.address }
            val cmdIn = profile.cmdInAddress
                ?.let { a -> sameIface.firstOrNull { it.isIn && it.address == a } }
                ?: sameIface.filter { it.isIn && it.address != wantData }.minByOrNull { it.address }
            return EndpointSelection(hit.interfaceIndex, wantData, cmdOut?.address, cmdIn?.address)
        }
    }

    // 启发式：选「BULK IN 最多」的接口，并列时取接口序号最小的。
    val iface = endpoints.filter { it.isIn }
        .groupBy { it.interfaceIndex }
        .maxWithOrNull(
            compareBy<Map.Entry<Int, List<BulkEndpointDescriptor>>> { it.value.size }
                .thenByDescending { -it.key }
        )?.key ?: return null

    val onIface = endpoints.filter { it.interfaceIndex == iface }
    val ins = onIface.filter { it.isIn }
        .sortedWith(compareByDescending<BulkEndpointDescriptor> { it.maxPacketSize }
            .thenBy { it.address })
    val dataIn = ins.firstOrNull() ?: return null
    val cmdIn = ins.getOrNull(1)
    val cmdOut = onIface.filter { !it.isIn }.minByOrNull { it.address }

    return EndpointSelection(iface, dataIn.address, cmdOut?.address, cmdIn?.address)
}

/**
 * 枚举设备上所有 BULK 端点。
 *
 * 识别（判断"这东西像不像相机"）与打开（真正挑端点）共用同一份枚举，避免两处
 * 各扫一遍却用了不同口径。
 */
fun UsbDevice.bulkEndpointDescriptors(): List<BulkEndpointDescriptor> {
    val out = ArrayList<BulkEndpointDescriptor>()
    for (i in 0 until interfaceCount) {
        val ifc = getInterface(i)
        for (j in 0 until ifc.endpointCount) {
            val ep = ifc.getEndpoint(j)
            if (ep.type != UsbConstants.USB_ENDPOINT_XFER_BULK) continue
            out += BulkEndpointDescriptor(
                interfaceIndex = i,
                address = ep.address,
                isIn = ep.direction == UsbConstants.USB_DIR_IN,
                maxPacketSize = ep.maxPacketSize
            )
        }
    }
    return out
}
