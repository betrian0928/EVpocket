package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * The phone-side IMU supplier against the same synthetic records `tools/imu_motion_field.py --selftest`
 * uses: a constant 0.5 rad/s about gy and −0.25 about gx with f = 1000 px give vx = 500, vy = 250 px/s
 * in every window, a gap in the samples leaves that window without a motion, and the clock offset
 * places the boot-time records on the event-time grid.
 */
class ImuMotionFieldTest {

    private fun records(n: Int = 2000, stepNs: Long = 500_000L): List<ImuMotionField.Sample> =
        List(n) { i -> ImuMotionField.Sample(i * stepNs, gx = -0.25f, gy = 0.5f, gz = 0.1f) }

    private val config = ImuMotionField.Config(focalPx = 1000.0)

    @Test
    fun `constant rotation gives the expected velocity in every window, on the event-time grid`() {
        val offsetUs = 7_000_000L                                  // event clock = boot clock + 7 s
        val start = 7_100_000L
        val end = 7_900_000L
        val rates = ImuMotionField.windowRates(records(), offsetUs, start, end, config)
        assertEquals(20, rates.size)
        for (r in rates) {
            assertEquals(0.5, r[0], 1e-6)
            assertEquals(0.25, r[1], 1e-6)
        }
        val rule = ImuMotionField.rule(records(), offsetUs, start, end, baseUs = 5_000_000L, config = config, ruleId = 9, layerId = 2)!!
        assertEquals(2_100_000L, rule.t0Us)
        assertEquals(20, rule.windows)
        assertEquals(ImuMotionField.fixedPoint(500.0), rule.vxFp[0])
        assertEquals(ImuMotionField.fixedPoint(250.0), rule.vyFp[0])
        assertEquals(LayerRule.MotionField.fixedPoint(500.0), rule.vxFp[0])    // same rounding as the rule's own helper here
        assertTrue(rule.present.all { it })
        assertEquals("imu", rule.badge)
        assertTrue(rule.source!!.startsWith("imu_gyro;f=1000.0px;axes=gy,-gx;offset=7000000us"))
        assertTrue(rule.polarityAware)
    }

    @Test
    fun `a gap in the samples leaves that window without a motion, and no samples at all gives no rule`() {
        val all = records()
        val gap = all.filter { it.timestampNs < 180_000_000L || it.timestampNs >= 220_000_000L }   // exactly window 2
        val rule = ImuMotionField.rule(gap, 7_000_000L, 7_100_000L, 7_900_000L, 0L, config, 1, 1)!!
        assertFalse(rule.present[2])
        assertTrue(rule.present[1] && rule.present[3])
        assertNull(ImuMotionField.rule(all, 7_000_000L, 9_000_000L, 9_800_000L, 0L, config, 1, 1))
    }

    @Test
    fun `axis mapping and signs follow the configuration`() {
        val c = ImuMotionField.Config(focalPx = 2000.0, axisX = ImuMotionField.Axis(ImuMotionField.Gyro.GX, -1), axisY = ImuMotionField.Axis(ImuMotionField.Gyro.GZ))
        val rates = ImuMotionField.windowRates(records(), 0L, 0L, 400_000L, c)
        assertEquals(0.25, rates[0][0], 1e-6)        // -gx = +0.25
        assertEquals(0.1, rates[0][1], 1e-6)         // gz
        val rule = ImuMotionField.rule(records(), 0L, 0L, 400_000L, 0L, c, 1, 1)!!
        assertEquals(ImuMotionField.fixedPoint(500.0), rule.vxFp[0])
        assertEquals(ImuMotionField.fixedPoint(200.0), rule.vyFp[0])
    }

    @Test
    fun `records round-trip through imu bin and the rule reaches a sidecar and an assigner`() {
        val file = File.createTempFile("imu", ".bin").apply { deleteOnExit() }
        ImuMotionField.writeSamples(file, records(100))
        assertEquals(100 * ImuMotionField.RECORD_BYTES, file.length().toInt())
        val back = ImuMotionField.readSamples(file)
        assertEquals(100, back.size)
        assertEquals(0.5f, back[7].gy, 0f)
        assertEquals(7 * 500_000L, back[7].timestampNs)
        val rule = ImuMotionField.rule(back, 0L, 0L, 40_000L, 0L, config.copy(test = LayerRule.MotionField.Test.CONTRAST), 3, 1)!!
        val set = LayerSet(baseEventTsUs = 0L)
            .withLayer(EventLayer(1, "背景（IMU）", 0, visible = true, kind = LayerKind.BACKGROUND))
            .withRule(rule)
        val reread = LayerSet.fromJson(set.toJson())
        assertEquals(set, reread)
        val a = LayerAssigner(reread, SensorDefaults.CAM_W, SensorDefaults.CAM_H)
        assertTrue(a.isWindowStateful)
        assertEquals(40_000L, a.windowUs)
    }

    @Test
    fun `a session folder with imu bin and meta json yields the rule, and nothing without the offset`() {
        val dir = java.nio.file.Files.createTempDirectory("session").toFile().apply { deleteOnExit() }
        ImuMotionField.writeSamples(File(dir, "imu.bin"), records())
        File(dir, "meta.json").writeText("{\n  \"imu_records\": 2000,\n  \"clock_offset_us\": 7000000,\n  \"has_rgb\": false\n}\n")
        val rule = ImuMotionField.ruleForSession(dir, 7_100_000L, 7_900_000L, 5_000_000L, config, 4, 2)!!
        assertEquals(20, rule.windows)
        assertEquals(ImuMotionField.fixedPoint(500.0), rule.vxFp[5])
        File(dir, "meta.json").writeText("{\"imu_records\": 2000}")
        assertNull(ImuMotionField.ruleForSession(dir, 7_100_000L, 7_900_000L, 5_000_000L, config, 4, 2))
        File(dir, "imu.bin").delete()
        assertNull(ImuMotionField.ruleForSession(dir, 7_100_000L, 7_900_000L, 5_000_000L, config, 4, 2))
    }

    @Test
    fun `half-to-even rounding of the fixed point matches the PC's round`() {
        // 2^24 * 1e-6 * v is exactly k + 0.5 for v = (k + 0.5) / 16.777216: 0.5 -> 0, 1.5 -> 2, 2.5 -> 2 (half to even)
        val unit = 1e6 / (1L shl 24).toDouble()
        assertEquals(0L, ImuMotionField.fixedPoint(0.5 * unit))
        assertEquals(2L, ImuMotionField.fixedPoint(1.5 * unit))
        assertEquals(2L, ImuMotionField.fixedPoint(2.5 * unit))
        assertEquals(-2L, ImuMotionField.fixedPoint(-1.5 * unit))
    }
}
