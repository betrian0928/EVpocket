package com.example.handyevent

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * The IMU supplier of the background motion-field rule, on the phone: the gyroscope records a
 * session wrote to `imu.bin` ([ImuCollector], 44-byte little-endian records) are averaged per
 * window of the rule's grid and turned into the rule's translation parameters,
 *
 *     vx = f · ω_b,  vy = f · ω_a   (px/s; f = focal length in px; a, b = the mapped gyro axes)
 *
 * which is the rotational, depth-free term of a rotating camera's image motion
 * (EVENT_STREAM_EDITING_RESEARCH.md §9.1). Event time = IMU boot time / 1000 + the session's
 * `clock_offset_us` ([SyncManager]). Windows without a sample carry no motion (null), never a
 * made-up one. Same formula and rounding (half to even on the fixed-point value) as
 * `tools/imu_motion_field.py`, so the two write identical parameters from the same records.
 *
 * The focal length and the gyro-to-image axis mapping of a phone are calibrated once against the
 * events-only fit on a recording that has both streams; until then they are configuration.
 */
object ImuMotionField {
    const val RECORD_BYTES = 44

    /** Which gyro component (and sign) drives each image axis. */
    enum class Gyro { GX, GY, GZ }

    data class Axis(val gyro: Gyro, val sign: Int = 1) {
        init { require(sign == 1 || sign == -1) { "sign is +1 or -1" } }
        override fun toString(): String = (if (sign < 0) "-" else "") + gyro.name.lowercase()
    }

    data class Config(
        /** Focal length in pixels. */
        val focalPx: Double,
        /** The gyro component driving vx; default `gy` (yaw), to be calibrated. */
        val axisX: Axis = Axis(Gyro.GY),
        /** The gyro component driving vy; default `-gx` (pitch), to be calibrated. */
        val axisY: Axis = Axis(Gyro.GX, -1),
        val windowUs: Long = 40_000L,
        val test: LayerRule.MotionField.Test = LayerRule.MotionField.Test.SUPPORT,
        val threshold: Int = 3,
        val polarityAware: Boolean = true,
        val contrastRadius: Int = 4,
        val contrastX100: Int = 150
    ) {
        init { require(focalPx > 0.0 && windowUs > 0L) { "focal length and window must be positive" } }
    }

    /** One record of `imu.bin`. */
    class Sample(val timestampNs: Long, val gx: Float, val gy: Float, val gz: Float)

    /** Reads every complete record of [imu]; a trailing partial record is ignored. */
    fun readSamples(imu: File): List<Sample> {
        val bytes = imu.readBytes()
        val n = bytes.size / RECORD_BYTES
        val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val out = ArrayList<Sample>(n)
        for (i in 0 until n) {
            val o = i * RECORD_BYTES
            out += Sample(bb.getLong(o), bb.getFloat(o + 20), bb.getFloat(o + 24), bb.getFloat(o + 28))
        }
        return out
    }

    private fun component(s: Sample, axis: Axis): Double = axis.sign * when (axis.gyro) {
        Gyro.GX -> s.gx.toDouble()
        Gyro.GY -> s.gy.toDouble()
        Gyro.GZ -> s.gz.toDouble()
    }

    /**
     * Mean angular rate per window of the grid `[startUs, endUs)` in event time, for the two mapped
     * components; NaN where a window has no sample. [clockOffsetUs] is the session's
     * `clock_offset_us` (event µs = boot ns / 1000 + offset).
     */
    fun windowRates(samples: List<Sample>, clockOffsetUs: Long, startUs: Long, endUs: Long, config: Config): Array<DoubleArray> {
        val n = ((endUs - startUs) / config.windowUs).toInt()
        val sumX = DoubleArray(n)
        val sumY = DoubleArray(n)
        val count = IntArray(n)
        for (s in samples) {
            val t = s.timestampNs / 1000L + clockOffsetUs
            if (t < startUs || t >= endUs) continue
            val w = ((t - startUs) / config.windowUs).toInt()
            if (w >= n) continue
            sumX[w] += component(s, config.axisX)
            sumY[w] += component(s, config.axisY)
            count[w]++
        }
        return Array(n) { w ->
            if (count[w] == 0) doubleArrayOf(Double.NaN, Double.NaN)
            else doubleArrayOf(sumX[w] / count[w], sumY[w] / count[w])
        }
    }

    /** Fixed-point velocity from px/s, rounded half to even like the PC's `round()`. */
    fun fixedPoint(pxPerSecond: Double, fpBits: Int = LayerRule.MotionField.DEFAULT_FP_BITS): Long =
        Math.rint(pxPerSecond * 1e-6 * (1L shl fpBits).toDouble()).toLong()

    /**
     * The background rule for `[startUs, endUs)` from [samples]; [baseUs] is the sidecar's base
     * event timestamp, so the rule's `t0_us` is `startUs − baseUs`. Returns null when no window
     * has a sample.
     */
    fun rule(
        samples: List<Sample>,
        clockOffsetUs: Long,
        startUs: Long,
        endUs: Long,
        baseUs: Long,
        config: Config,
        ruleId: Int,
        layerId: Int
    ): LayerRule.MotionField? {
        val rates = windowRates(samples, clockOffsetUs, startUs, endUs, config)
        if (rates.none { !it[0].isNaN() }) return null
        val params = rates.map { r ->
            if (r[0].isNaN() || r[1].isNaN()) null
            else longArrayOf(fixedPoint(config.focalPx * r[0]), fixedPoint(config.focalPx * r[1]))
        }
        return LayerRule.MotionField.of(
            id = ruleId, layerId = layerId, windowUs = config.windowUs, t0Us = startUs - baseUs, params = params,
            test = config.test, threshold = config.threshold, polarityAware = config.polarityAware,
            source = "imu_gyro;f=${config.focalPx}px;axes=${config.axisX},${config.axisY};offset=${clockOffsetUs}us",
            badge = "imu",
            contrastRadius = config.contrastRadius, contrastX100 = config.contrastX100
        )
    }

    /**
     * Convenience for a session folder: `imu.bin` beside the recording and the offset from its
     * `meta.json` (`clock_offset_us`). Returns null without the file, the offset, or any sample in range.
     */
    fun ruleForSession(sessionDir: File, startUs: Long, endUs: Long, baseUs: Long, config: Config, ruleId: Int, layerId: Int): LayerRule.MotionField? {
        val imu = File(sessionDir, "imu.bin")
        val meta = File(sessionDir, "meta.json")
        if (!imu.isFile || !meta.isFile) return null
        val offset = try {
            val root = MiniJson.obj(MiniJson.parse(meta.readText()))
            root["clock_offset_us"]?.let { MiniJson.long(it, Long.MIN_VALUE) }?.takeIf { it != Long.MIN_VALUE }
        } catch (_: Exception) {
            null
        } ?: return null
        return rule(readSamples(imu), offset, startUs, endUs, baseUs, config, ruleId, layerId)
    }

    /** Writes [samples] in the `imu.bin` layout (accelerometer and magnetometer zero): for tests and tools. */
    fun writeSamples(file: File, samples: List<Sample>) {
        val bb = ByteBuffer.allocate(samples.size * RECORD_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        for (s in samples) {
            bb.putLong(s.timestampNs)
            bb.putFloat(0f); bb.putFloat(0f); bb.putFloat(0f)
            bb.putFloat(s.gx); bb.putFloat(s.gy); bb.putFloat(s.gz)
            bb.putFloat(0f); bb.putFloat(0f); bb.putFloat(0f)
        }
        file.writeBytes(bb.array())
    }
}
