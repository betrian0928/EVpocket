package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * 设备注册表与端点选取。
 *
 * 端点选取的回归价值最高：SilkyEvCam 的 0x81/0x82 是唯一实测过的组合，重构成
 * 启发式之后必须证明它仍然选中同一对端点，否则等于把能跑的设备改坏了。
 */
class DeviceProfileTest {

    // SilkyEvCam HD 的实测端点布局
    private val silkyEndpoints = listOf(
        BulkEndpointDescriptor(interfaceIndex = 0, address = 0x81, isIn = true,  maxPacketSize = 1024),
        BulkEndpointDescriptor(interfaceIndex = 0, address = 0x82, isIn = true,  maxPacketSize = 1024),
        BulkEndpointDescriptor(interfaceIndex = 0, address = 0x02, isIn = false, maxPacketSize = 1024)
    )

    @Test
    fun findsKnownDevices() {
        assertEquals(DeviceProfile.SILKY_EVCAM_HD, DeviceProfile.find(0x31F7, 0x0003))
        assertEquals(DeviceProfile.EVK4, DeviceProfile.find(0x04B4, 0x00F5))
        assertNull(DeviceProfile.find(0x1234, 0x5678))
    }

    @Test
    fun unknownDeviceIsSynthesizedNotNull() {
        val p = DeviceProfile.unknown(0x1234, 0x5678)
        assertFalse(p.isKnown)
        assertFalse(p.canInitialize)
        assertFalse(p.supportsRegisterAccess)
        // 几何是假设值，必须自报家门
        assertFalse(p.geometryKnown)
        assertEquals("0x1234:0x5678", p.vidPid)
    }

    /** 只有 SilkyEvCam 允许下发私有命令 —— 这道闸门防的是把私有帧打到别人板子上。 */
    @Test
    fun onlySilkyMayReceivePrivateCommands() {
        assertTrue(DeviceProfile.SILKY_EVCAM_HD.canInitialize)
        assertTrue(DeviceProfile.SILKY_EVCAM_HD.supportsRegisterAccess)
        assertFalse(DeviceProfile.EVK4.canInitialize)
        assertFalse(DeviceProfile.EVK4.supportsRegisterAccess)
    }

    @Test
    fun silkyKeepsItsMeasuredEndpoints() {
        val pick = selectEndpoints(DeviceProfile.SILKY_EVCAM_HD, silkyEndpoints)!!
        assertEquals(0, pick.interfaceIndex)
        assertEquals(0x81, pick.dataIn)
        assertEquals(0x82, pick.cmdIn)
        assertEquals(0x02, pick.cmdOut)
    }

    /** 同一份布局，启发式（不给画像地址）必须得出同样的选择。 */
    @Test
    fun heuristicReproducesSilkyLayout() {
        val pick = selectEndpoints(DeviceProfile.unknown(0x1111, 0x2222), silkyEndpoints)!!
        assertEquals(0x81, pick.dataIn)
        assertEquals(0x82, pick.cmdIn)
        assertEquals(0x02, pick.cmdOut)
    }

    /** 包长优先于地址：数据端点通常协商到更大的包。 */
    @Test
    fun largestPacketWinsOverLowerAddress() {
        val eps = listOf(
            BulkEndpointDescriptor(0, 0x81, isIn = true, maxPacketSize = 64),
            BulkEndpointDescriptor(0, 0x83, isIn = true, maxPacketSize = 1024),
            BulkEndpointDescriptor(0, 0x01, isIn = false, maxPacketSize = 64)
        )
        val pick = selectEndpoints(DeviceProfile.unknown(1, 2), eps)!!
        assertEquals(0x83, pick.dataIn)
        assertEquals(0x81, pick.cmdIn)
    }

    /** 画像声明的地址在设备上不存在时退回启发式，而不是硬失败。 */
    @Test
    fun fallsBackWhenProfileAddressAbsent() {
        val eps = listOf(
            BulkEndpointDescriptor(0, 0x83, isIn = true, maxPacketSize = 1024),
            BulkEndpointDescriptor(0, 0x03, isIn = false, maxPacketSize = 1024)
        )
        val pick = selectEndpoints(DeviceProfile.SILKY_EVCAM_HD, eps)!!
        assertEquals(0x83, pick.dataIn)
        assertEquals(0x03, pick.cmdOut)
        assertNull(pick.cmdIn)
    }

    /** 所有端点必须同接口 —— Android 按接口 claim，跨接口的选择拿不到。 */
    @Test
    fun selectionStaysOnOneInterface() {
        val eps = listOf(
            BulkEndpointDescriptor(0, 0x81, isIn = true, maxPacketSize = 512),
            BulkEndpointDescriptor(1, 0x82, isIn = true, maxPacketSize = 1024),
            BulkEndpointDescriptor(1, 0x83, isIn = true, maxPacketSize = 1024),
            BulkEndpointDescriptor(1, 0x02, isIn = false, maxPacketSize = 1024)
        )
        val pick = selectEndpoints(DeviceProfile.unknown(1, 2), eps)!!
        // 接口 1 的 BULK IN 更多，应当选它
        assertEquals(1, pick.interfaceIndex)
        assertEquals(0x82, pick.dataIn)
        assertEquals(0x83, pick.cmdIn)
        assertEquals(0x02, pick.cmdOut)
    }

    @Test
    fun noBulkInMeansNotACamera() {
        assertNull(selectEndpoints(DeviceProfile.unknown(1, 2), emptyList()))
        assertNull(selectEndpoints(
            DeviceProfile.unknown(1, 2),
            listOf(BulkEndpointDescriptor(0, 0x01, isIn = false, maxPacketSize = 512))
        ))
    }

    /** 只有一个 IN 端点时不该凭空造出命令响应口。 */
    @Test
    fun singleInEndpointLeavesCmdInNull() {
        val pick = selectEndpoints(
            DeviceProfile.unknown(1, 2),
            listOf(BulkEndpointDescriptor(0, 0x81, isIn = true, maxPacketSize = 1024))
        )!!
        assertEquals(0x81, pick.dataIn)
        assertNull(pick.cmdIn)
        assertNull(pick.cmdOut)
    }
}
