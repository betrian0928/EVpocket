package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DeviceCompatibilityTest {
    private val verifiedSilkyEndpoints = listOf(
        BulkEndpointDescriptor(0, 0x81, isIn = true, maxPacketSize = 1024),
        BulkEndpointDescriptor(0, 0x82, isIn = true, maxPacketSize = 1024),
        BulkEndpointDescriptor(0, 0x02, isIn = false, maxPacketSize = 1024)
    )

    @Test
    fun verifiedSilkyIsTheOnlyConnectableTier() {
        val result = assessDeviceCompatibility(
            DeviceProfile.SILKY_EVCAM_HD,
            verifiedSilkyEndpoints
        )

        assertEquals(DeviceSupportTier.VERIFIED, result.tier)
        assertTrue(result.canConnect)
    }

    @Test
    fun sameVidPidWithDifferentEndpointsIsBlocked() {
        val changedFirmware = listOf(
            BulkEndpointDescriptor(0, 0x83, isIn = true, maxPacketSize = 1024),
            BulkEndpointDescriptor(0, 0x03, isIn = false, maxPacketSize = 1024)
        )

        val result = assessDeviceCompatibility(DeviceProfile.SILKY_EVCAM_HD, changedFirmware)

        assertEquals(DeviceSupportTier.DESCRIPTOR_MISMATCH, result.tier)
        assertFalse(result.canConnect)
        // 启发式结果仅写进报告，不能升级成“支持”。
        assertEquals(0x83, result.selectedEndpoints?.dataIn)
    }

    @Test
    fun sameSensorOnEvk4StillRequiresItsBoardAdapter() {
        val result = assessDeviceCompatibility(DeviceProfile.EVK4, verifiedSilkyEndpoints)

        assertEquals("IMX636", result.profile.sensor)
        assertEquals(DeviceSupportTier.ADAPTER_REQUIRED, result.tier)
        assertFalse(result.canConnect)
    }

    @Test
    fun unknownDeviceNeverBecomesSupportedFromEndpointShapeAlone() {
        val result = assessDeviceCompatibility(
            DeviceProfile.unknown(0x1234, 0x5678, "Community camera"),
            verifiedSilkyEndpoints
        )

        assertEquals(DeviceSupportTier.UNKNOWN, result.tier)
        assertFalse(result.canConnect)
    }

    @Test
    fun endpointFingerprintMustStayOnOneInterface() {
        val splitAcrossInterfaces = listOf(
            BulkEndpointDescriptor(0, 0x81, isIn = true, maxPacketSize = 1024),
            BulkEndpointDescriptor(1, 0x82, isIn = true, maxPacketSize = 1024),
            BulkEndpointDescriptor(1, 0x02, isIn = false, maxPacketSize = 1024)
        )

        assertFalse(matchesVerifiedEndpointFingerprint(
            DeviceProfile.SILKY_EVCAM_HD,
            splitAcrossInterfaces
        ))
    }

    @Test
    fun reportIsIssueReadyAndOmitsSerialNumber() {
        val result = assessDeviceCompatibility(
            DeviceProfile.unknown(0x1234, 0x5678, "Community camera"),
            verifiedSilkyEndpoints
        )
        val report = buildCompatibilityReport(result, verifiedSilkyEndpoints)

        assertTrue(report.contains("0x1234:0x5678"))
        assertTrue(report.contains("blocked (safe)"))
        assertTrue(report.contains("addr=0x81"))
        assertTrue(report.contains("Serial number : intentionally omitted"))
    }
}
