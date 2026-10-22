package com.example.handyevent

import android.os.Debug
import android.os.PowerManager
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.io.RandomAccessFile
import kotlin.math.abs

/** Same recorded input and production kernels in both arms. Only diagnostic clocks vary.
 * Caller timing includes mode switches; pipeline timing starts after those switches.
 * JSON construction, tensor comparisons and file writes occur outside both intervals.
 * This is an event-worker ledger and profiling-overhead check, not live/realtime acceptance. */
@RunWith(AndroidJUnit4::class)
class DagrLatencyLedgerDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun recordedWindowProfilingLedger() {
        val session = "20260907_175739"
        val folder = File(context.filesDir, "recordings/$session")
        val meta = JSONObject(File(folder, "meta.json").readText())
        val anchor = meta.getLong("event_ts_at_start_us")
        val saved = (SavedCommonRoiStore(context).load() as SavedCommonRoiLoadResult.Loaded).profile
        val roi = DagrLiveRoi(CommonViewRoi(1, 1, saved.geometry.rgb.source,
            saved.geometry.event, saved.rgb, saved.event), saved.geometry.eventRotation)
        val builder = DagrLiveWindowBuilder(roiLookup = true).also { it.reset(1) }
        val decoder = Evt3Decoder(anchor)
        var chosen: DagrLiveWindow? = null
        newRaw(folder).use { raw ->
            val input = ByteArray(16384)
            val xy = IntArray(150000)
            val ts = IntArray(150000)
            while (chosen == null) {
                val bytes = raw.read(input)
                check(bytes > 0) { "Recorded benchmark window unavailable" }
                val count = decoder.decode(input, bytes, xy, ts)
                builder.offer(xy, ts, count, roi, System.nanoTime()) { window ->
                    if (chosen == null && window.startUs >= anchor + 1_000_000) chosen = window
                }
            }
        }
        val window = requireNotNull(chosen)
        assertEquals("Fixed benchmark window changed", 91_656_000L, window.startUs)
        assertEquals("Saved ROI no longer selects the benchmark graph", 89_858, window.polarity.size)
        val index = JSONObject(File(folder, "rgb-timing-index.json").readText())
        val times = index.getJSONArray("pts_ms")
        val targetMs = (window.startUs + 25000 - anchor) / 1000.0 - 200
        val rgbIndex = (0 until times.length()).last { times.getDouble(it) <= targetMs }
        val bytes = ByteArray(320 * 215 * 3)
        val chw = FloatArray(bytes.size)
        RandomAccessFile(File(folder, "rgb-timing-input.u8"), "r").use {
            it.seek(rgbIndex.toLong() * bytes.size)
            it.readFully(bytes)
        }
        for (p in 0 until 320 * 215) for (c in 0..2) {
            chw[c * 320 * 215 + p] = (bytes[3 * p + c].toInt() and 255) / 255f
        }
        DagrQnnEnvironment.prepare(context)
        val rgbRoot = File(context.filesDir, "dagr-rgb")
        val rgb = DagrRgbRunner(File(rgbRoot, "dagr_rgb.onnx"), 1, DagrRgbBackend.QNN,
            qnn = DagrQnnOptions(strict = true,
                contextCache = File(rgbRoot, "dagr_rgb_qnn_ctx_test.onnx"))).use { it.run(chw) }
        val power = context.getSystemService(PowerManager::class.java)
        val pairs = JSONArray()
        val report = JSONObject()
            .put("session", session).put("windowStartUs", window.startUs)
            .put("nodes", window.polarity.size).put("rgbIndex", rgbIndex)
            .put("nativeBlockInput", true).put("nativeBlockBridge", true)
            .put("deepPackedEpilogueLanes", 128).put("poolOutputRegions", false)
            .put("warmRuns", 8).put("expectedAbPairs", 20).put("expectedAaPairs", 5)
            .put("normalizedErrorBound", 1e-4).put("cpuBoundaryToleranceNs", CPU_BOUNDARY_NS)
            .put("poolProfileNames", JSONArray(DagrGraphNative.POOL_PROFILE_NAMES.toList()))
            .put("timingScope", "Fixed input, synchronous event pipeline only; RGB inference, RAW decode, window building, tensor checks and JSON writes excluded")
            .put("partitionScope", "Pool JNI, engine and prepare each have separate disjoint child partitions; never add parent and child rows. Repeated stage names retain occurrence indices.")
            .put("pairedSamples", pairs).put("completed", false)
        val output = File(context.filesDir, "dagr-latency-ledger.json")
        fun persist() = output.writeText(report.toString(2))
        fun requireCool() = assertTrue("Need natural thermal status below severe throughout ledger test",
            power.currentThermalStatus < PowerManager.THERMAL_STATUS_SEVERE)

        try {
            DagrEventPipeline(context.assets, DagrCheckpointSource(context.assets),
                reuseBuffers = true, residentStages = true, residentDescriptors = true,
                batchHeads = true, poolImageSampling = true, nativeBlockInput = true,
                nativeBlockBridge = true, deepPackedEpilogueLanes = 128).use { pipeline ->
                fun run(profile: Boolean) = pipeline.run(window.positions, window.polarity, rgb,
                    detailedProfilingMode = profile)
                requireCool()
                val reference = run(false).heads.map { head ->
                    head.copy(cls = head.cls.copyOf(), reg = head.reg.copyOf(), obj = head.obj.copyOf())
                }
                // Warm both flag states and allocation paths before paired observations.
                repeat(8) { requireCool(); run(it % 2 == 1) }
                fun sample(profile: Boolean): JSONObject {
                    requireCool()
                    val thermalBefore = power.currentThermalStatus
                    val wallBegin = System.nanoTime()
                    val cpuBegin = Debug.threadCpuTimeNanos()
                    val result = run(profile)
                    val callerCpu = Debug.threadCpuTimeNanos() - cpuBegin
                    val callerWall = System.nanoTime() - wallBegin
                    val thermalAfter = power.currentThermalStatus
                    requireCool()
                    requireCpuInterval("caller", callerCpu, callerWall)
                    assertTrue("Caller includes pipeline", callerWall >= result.wallNs)
                    assertTrue("Pipeline wall nonnegative", result.wallNs >= 0)
                    assertEquals("No stage observer in timed run", 0L, result.observerNs)
                    val comparisons = compareHeads(reference, result.heads)
                    val stages = JSONArray()
                    val occurrences = mutableMapOf<String, Int>()
                    for (stage in result.timings) {
                        listOf(stage.wallNs, stage.engineWallNs, stage.prepareNs,
                            stage.dispatchWallNs, stage.gpuNs, stage.readbackNs).forEach {
                            assertTrue("${stage.stage} timing must be nonnegative", it >= 0)
                        }
                        if (profile) {
                            requireCpuInterval(stage.stage, requireNotNull(stage.threadCpuNs), stage.wallNs)
                        } else assertNull("Profiling disabled must not report stage CPU", stage.threadCpuNs)
                        if (profile && stage.stage == "pool1_image") {
                            validatePool(requireNotNull(stage.poolProfile), stage.wallNs)
                        } else assertNull("Only profiled pool1 may carry native details", stage.poolProfile)
                        val occurrence = occurrences.getOrDefault(stage.stage, 0)
                        occurrences[stage.stage] = occurrence + 1
                        stages.put(JSONObject().put("stage", stage.stage).put("occurrence", occurrence)
                            .put("wallNs", stage.wallNs).put("engineWallNs", stage.engineWallNs)
                            .put("prepareNs", stage.prepareNs).put("dispatchWallNs", stage.dispatchWallNs)
                            .put("gpuNs", stage.gpuNs).put("readbackNs", stage.readbackNs)
                            .put("threadCpuNs", stage.threadCpuNs ?: JSONObject.NULL)
                            .put("poolProfile", stage.poolProfile?.let { JSONArray(it.toList()) } ?: JSONObject.NULL))
                    }
                    assertEquals("Expected exactly one pool1 stage", 1, occurrences["pool1_image"])
                    if (!profile) {
                        val snapshot = LongArray(DagrGraphNative.POOL_PROFILE_COUNT)
                        assertTrue(DagrGraphNative.readDetailedPoolProfile(snapshot))
                        assertTrue("Disabled profiling must clear the prior native snapshot", snapshot.all { it == 0L })
                    }
                    return JSONObject().put("enabled", profile)
                        .put("callerWallNs", callerWall).put("callerThreadCpuNs", callerCpu)
                        .put("pipelineWallNs", result.wallNs).put("gpuNs", result.gpuNs)
                        .put("observerNs", result.observerNs)
                        .put("thermalBefore", thermalBefore).put("thermalAfter", thermalAfter)
                        .put("headComparisons", comparisons).put("stages", stages)
                }
                for (control in listOf(false, true)) repeat(if (control) 5 else 20) { pair ->
                    val arms = if (control) listOf(false, false)
                        else if (pair % 2 == 0) listOf(false, true) else listOf(true, false)
                    val samples = JSONArray()
                    for (profile in arms) samples.put(sample(profile))
                    pairs.put(JSONObject().put("controlAA", control).put("pair", pair)
                        .put("order", if (control) "AA" else if (arms.first()) "BA" else "AB")
                        .put("samples", samples))
                    persist()
                }
            }
            report.put("completed", true)
        } catch (failure: Throwable) {
            report.put("failure", failure.toString())
            throw failure
        } finally {
            persist()
        }
    }

    private fun validatePool(profile: LongArray, stageWallNs: Long) {
        assertEquals(DagrGraphNative.POOL_PROFILE_COUNT, profile.size)
        assertEquals("Native profile is available", 1L, profile[0])
        profile.forEachIndexed { index, value ->
            assertTrue("Pool profile field $index must be nonnegative", value >= 0)
        }
        assertTrue("CPU availability is a flag", profile[8] in 0L..1L)
        assertEquals("Prepare child partition must close", profile[6], (9..20).sumOf { profile[it] } + profile[21])
        assertEquals("Engine child partition must close", profile[5], profile[6] + profile[22] + profile[23] + profile[24])
        assertEquals("JNI child partition must close", profile[1], profile[2] + profile[3] + profile[4] + profile[5] + profile[25])
        assertTrue("Pool stage includes JNI wall", stageWallNs + CPU_BOUNDARY_NS >= profile[1])
        if (profile[8] == 1L) requireCpuInterval("pool prepare", profile[7], profile[6])
        // CPU unavailable remains explicitly unavailable; never count it as zero CPU work.
    }

    private fun compareHeads(reference: List<DagrHeadScale>, actual: List<DagrHeadScale>): JSONArray {
        assertEquals(reference.size, actual.size)
        val result = JSONArray()
        reference.zip(actual).forEachIndexed { scale, (expected, output) ->
            assertEquals(expected.height, output.height)
            assertEquals(expected.width, output.width)
            assertEquals(expected.stride, output.stride)
            assertEquals(expected.classes, output.classes)
            for ((name, tensors) in listOf("cls" to (expected.cls to output.cls),
                "reg" to (expected.reg to output.reg), "obj" to (expected.obj to output.obj))) {
                val (a, b) = tensors
                assertEquals(a.size, b.size)
                var changed = 0
                var maxAbs = 0f
                var magnitude = 1f
                for (i in a.indices) {
                    assertTrue("head $scale $name is finite", b[i].isFinite())
                    if (a[i].toRawBits() != b[i].toRawBits()) changed++
                    maxAbs = maxOf(maxAbs, abs(a[i] - b[i]))
                    magnitude = maxOf(magnitude, abs(a[i]))
                }
                // The existing atomic-scatter pool contract also applies to A/A. Do not
                // silently call within-tolerance tensors bit-exact or loosen that contract.
                val normalized = maxAbs / magnitude
                assertTrue("head $scale $name exceeds frozen normalized 1e-4 contract", normalized < 1e-4f)
                result.put(JSONObject().put("scale", scale).put("tensor", name)
                    .put("elements", a.size).put("changedBits", changed).put("bitExact", changed == 0)
                    .put("maxAbs", maxAbs.toDouble()).put("normalizedMax", normalized.toDouble()))
            }
        }
        return result
    }

    private fun requireCpuInterval(label: String, cpuNs: Long, wallNs: Long) {
        assertTrue("$label CPU nonnegative", cpuNs >= 0)
        assertTrue("$label CPU exceeds wall beyond clock boundary tolerance: $cpuNs > $wallNs",
            cpuNs <= wallNs + CPU_BOUNDARY_NS)
    }

    private fun newRaw(folder: File): RandomAccessFile =
        RandomAccessFile(File(folder, "events.raw"), "r").also { file ->
            while (file.readLine() != "% end") check(file.filePointer < 4096) { "Invalid RAW header" }
        }

    private companion object { const val CPU_BOUNDARY_NS = 100_000L }
}
