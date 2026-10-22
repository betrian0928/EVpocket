package com.example.handyevent

import android.os.Debug
import android.os.PowerManager
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

/** Independent full-network oracle and complete cached-RGB service measurements.
 * This does not measure capture, CNN, arrival queues, or labelled target onset. */
@RunWith(AndroidJUnit4::class)
class DagrResidentPipelineDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private val root get() = File(context.filesDir, "dagr-rgb")
    private data class Input(val xyPol: FloatArray, val times: LongArray)
    private data class Cut(val begin: Long, val end: Long, val epoch: Int)
    private data class Trace(val name: String, val input: Input, val cuts: List<Cut>)
    private data class Step(val cut: Cut, val delta: Input, val positions: FloatArray,
                            val polarity: FloatArray, val expired: Int)
    private data class Heads(val shape: List<Int>, val values: List<FloatArray>)

    private fun pipeline() = DagrEventPipeline(context.assets, DagrCheckpointSource(context.assets),
        reuseBuffers = true, residentStages = true, reuseHostScratch = true,
        residentDescriptors = true, batchHeads = true, poolImageSampling = true,
        nativeBlockBridge = true, nativeBlockInput = true, deepPackedEpilogueLanes = 128)

    private fun full(p: DagrEventPipeline, positions: FloatArray, polarity: FloatArray, image: DagrRgbResult) =
        p.run(positions, polarity, image, block1StaticChannelsMode = true, layer2ShaderMode = 6,
            vectorizedBlockValidationMode = true, validatedPoolHandoffMode = true,
            residentPoolEventsMode = true, nativeEventValidationMode = true,
            poolArithmeticVectorizedMode = true, poolOutputRegionMode = true)

    private fun golden() = DagrGolden("golden_event_dsec0", File(root, "golden_event_dsec0"))
    private fun rgb(): DagrRgbResult {
        val g = DagrGolden("golden_rgb_dsec0", File(root, "golden_rgb_dsec0"))
        val maps = (0..4).map { k -> val s = g.shape("feature_$k")
            DagrFeatureMap(s[1], s[2], s[3], g.floats("feature_$k")) }
        val heads = (0..1).map { k -> val s = g.shape("cls_$k")
            DagrHeadScale(s[2], s[3], if (k == 0) 22 else 43, 2,
                g.floats("cls_$k"), g.floats("reg_$k"), g.floats("obj_$k")) }
        return DagrRgbResult(maps, heads, 0, 0, 0, 0)
    }

    private fun images(): List<DagrRgbResult> {
        val base = rgb()
        val feature0 = base.copy(features = base.features.mapIndexed { k, f ->
            if (k == 0) f.copy(values = f.values.map { it * .5f }.toFloatArray()) else f })
        val all = base.copy(features = base.features.map { f ->
            f.copy(values = f.values.map { it * .75f }.toFloatArray()) })
        return listOf(base, feature0, all)
    }

    private fun setFeatures(handle: Long, epoch: Int, image: DagrRgbResult) {
        val f = image.features
        DagrSpatialNative.features(handle, epoch.toLong(), f[0].values, f[1].values,
            f[2].values, f[3].values, f[4].values)
    }

    private fun heads(result: DagrEventResult): Heads {
        assertEquals("two output scales", 2, result.heads.size)
        val values = result.heads.flatMap { listOf(it.cls, it.reg, it.obj) }
        assertEquals("all six heads", 6, values.size)
        return Heads(values.map { it.size }, values.map { it.copyOf() })
    }

    private fun compare(label: String, expected: Heads, actual: DagrEventResult) {
        val arrays = actual.heads.flatMap { listOf(it.cls, it.reg, it.obj) }
        assertEquals("$label six shapes", expected.shape, arrays.map { it.size })
        for (h in 0..5) {
            val a = arrays[h]; val e = expected.values[h]
            for (i in a.indices) {
                assertTrue("$label head=$h index=$i must be finite", a[i].isFinite())
                if (e[i].toRawBits() != a[i].toRawBits()) {
                    fail("$label head=$h index=$i expected=${e[i]} actual=${a[i]} " +
                        "expectedBits=${e[i].toRawBits()} actualBits=${a[i].toRawBits()}")
                }
            }
        }
    }

    private fun thermal() = context.getSystemService(PowerManager::class.java).currentThermalStatus
    private fun checkThermal() { check(thermal() < PowerManager.THERMAL_STATUS_SEVERE) }
    private fun save(name: String, report: JSONObject) {
        report.put("runId", InstrumentationRegistry.getArguments().getString("residentRunId", "unspecified"))
        File(context.filesDir, name).writeText(report.toString(2))
        println("DAGR_RESIDENT_RESULT $name complete=${report.optBoolean("completed")}")
    }

    private fun traces(): List<Trace> {
        val g = golden(); val pos = g.floats("event_pos"); val pol = g.floats("event_polarity")
        val origin = DagrInterframeSession.eventUs(pos.last()) - 50_000L
        val within = LongArray(pol.size) { DagrInterframeSession.eventUs(pos[3 * it + 2]) - origin }
        val repeated = pol.size * 2
        val times = LongArray(repeated + 104) { i ->
            if (i < repeated) (i / pol.size) * 50_001L + within[i % pol.size] else 151_100L + i - repeated }
        val xyPol = FloatArray(times.size * 3) { i -> val j = (i / 3) % pol.size
            if (i % 3 < 2) pos[j * 3 + i % 3] else pol[j] }
        val ends = listOf(0L, 1_000L, 2_000L, 10_000L, 20_000L, 40_000L,
            50_001L, 51_001L, 52_001L, 60_001L, 100_002L, 151_000L, 151_204L)
        val real = Trace("recorded_prefix_and_sliding", Input(xyPol, times), ends.map { end ->
            Cut(maxOf(0L, end - 50_000L), end, when { end < 10_000L -> 1; end < 20_000L -> 2; else -> 3 }) })
        // 128 -> 129 -> 130 same-pixel events force the finite pixel queue to evict.
        val queueTimes = LongArray(135) { if (it < 133) it.toLong() else 1_001L + it - 133 }
        val queue = Trace("pixel_queue_expiry_and_empty_recovery",
            Input(FloatArray(queueTimes.size * 3) { if (it % 3 < 2) .5f else 1f }, queueTimes),
            listOf(Cut(0, 0, 1), Cut(0, 128, 1), Cut(0, 129, 1), Cut(0, 130, 1),
                Cut(0, 131, 2), Cut(0, 132, 3), Cut(3, 133, 3), Cut(900, 1_000, 3),
                Cut(900, 1_003, 3), Cut(900, 1_003, 3)))
        return listOf(real, queue)
    }

    /** Snapshot construction is an independent test oracle, never the candidate input path. */
    private fun steps(trace: Trace): List<Step> {
        var consumed = 0; var previous = intArrayOf()
        return trace.cuts.map { cut ->
            var until = consumed
            while (until < trace.input.times.size && trace.input.times[until] < cut.end) until++
            val active = trace.input.times.indices.filter {
                trace.input.times[it] >= cut.begin && trace.input.times[it] < cut.end }.toIntArray()
            // None of these traces jumps past unconsumed events that are already expired.
            check((consumed until until).all { trace.input.times[it] >= cut.begin })
            val delta = Input(trace.input.xyPol.copyOfRange(consumed * 3, until * 3),
                trace.input.times.copyOfRange(consumed, until))
            val pos = FloatArray(active.size * 3) { i -> val j = active[i / 3]
                if (i % 3 < 2) trace.input.xyPol[j * 3 + i % 3]
                else (trace.input.times[j] - cut.begin).toFloat() / 1_000_000f }
            val pol = FloatArray(active.size) { trace.input.xyPol[active[it] * 3 + 2] }
            val expired = previous.count { trace.input.times[it] < cut.begin }
            consumed = until; previous = active
            Step(cut, delta, pos, pol, expired)
        }
    }

    private fun warm(p: DagrEventPipeline, image: DagrRgbResult) {
        val g = golden()
        full(p, g.floats("event_pos"), g.floats("event_polarity"), image)
    }

    /** Configure and exercise the selected mode at full recorded capacity before
     * starting a fresh timed Store. Keep these first allocations visible separately. */
    private fun warmMode(p: DagrEventPipeline, mode: Int, image: DagrRgbResult): JSONArray {
        val g = golden(); val positions = g.floats("event_pos"); val polarity = g.floats("event_polarity")
        val origin = DagrInterframeSession.eventUs(positions.last()) - 50_000L
        val times = LongArray(polarity.size) { DagrInterframeSession.eventUs(positions[3 * it + 2]) - origin }
        val xyPol = FloatArray(polarity.size * 3) { i ->
            if (i % 3 < 2) positions[i] else polarity[i / 3] }
        val rows = JSONArray(); val h = DagrSpatialNative.create(150_000)
        try {
            for (iteration in 0..1) {
                checkThermal(); val cpu = Debug.threadCpuTimeNanos(); val begin = System.nanoTime()
                if (iteration == 0) setFeatures(h, 1, image)
                DagrSpatialNative.advance(h, times.first(), times.last() + 1,
                    if (iteration == 0) xyPol else FloatArray(0),
                    if (iteration == 0) times else LongArray(0))
                val event = p.runOwnedSpatial(h)
                DagrHeadPostprocessor.decode(event.heads.zip(image.heads).map { (a, b) ->
                    DagrHeadPostprocessor.fuseAligned(a, b) }, 320, 215, confidenceThreshold = .3f)
                val wallNs = System.nanoTime() - begin; val cpuNs = Debug.threadCpuTimeNanos() - cpu
                rows.put(JSONObject().put("mode", mode).put("iteration", iteration).put("nodes", times.size)
                    .put("serviceNs", wallNs).put("cpuNs", cpuNs).put("thermal", thermal())
                    .put("residentStats", checkPath(p, mode, times.size)))
            }
        } finally { DagrSpatialNative.close(h) }
        return rows
    }

    private fun references(sequence: List<Step>, images: List<DagrRgbResult>): List<Heads> =
        pipeline().use { p -> sequence.map { step ->
            heads(full(p, step.positions, step.polarity, images[step.cut.epoch - 1])) } }

    private fun checkPath(p: DagrEventPipeline, mode: Int, nodes: Int): JSONArray {
        if (mode == 0) return JSONArray()
        val s = p.residentPipelineStats
        assertEquals("resident stats ABI", 16, s.size)
        assertEquals("resident version", 1L, s[0])
        assertEquals("resident fallback prohibited", 0L, s[14])
        assertEquals("resident GPU errors", 0L, s[15])
        if (nodes == 0) {
            assertEquals("empty input has no dispatch", 0L, s[1])
        } else {
            assertEquals("geometry and feature submissions", 2L, s[1])
            assertTrue("geometry GPU measured", s[2] > 0)
            assertTrue("feature GPU measured", s[3] > 0)
            assertTrue("complete native wall measured", s[9] > 0)
            val owned = p.ownedSpatialStats
            assertEquals("owned stats compatibility", 29, owned.size)
            val predictionBytes = (owned[8] + owned[9]) * 7L * 4L
            // Only prediction nodes and a four-byte error flag may be downloaded in B.
            assertTrue("prediction readback bytes=${s[13]} upper=${predictionBytes + 4}",
                s[13] > 0 && s[13] <= predictionBytes + 4)
        }
        return JSONArray(s.toList())
    }

    @Test fun residentCorrectnessAcrossStateTransitions() {
        val checks = JSONArray(); val report = JSONObject().put("completed", false).put("checks", checks)
            .put("scope", "Six raw-bit heads against an independent full dense path; true recorded timestamps, " +
                "prefixes, RGB feature0 and all-map refresh, expiry, empty recovery, pixel queue overflow, no-op.")
        try {
            val images = images()
            // Also anchor the original full path to the independent exported Torch/NumPy fixture.
            pipeline().use { p -> val g = golden()
                val r = full(p, g.floats("event_pos"), g.floats("event_polarity"), images[0])
                for ((k, h) in r.heads.withIndex()) for ((name, values) in listOf("cls" to h.cls, "reg" to h.reg, "obj" to h.obj)) {
                    val expected = g.floats("event_${name}_$k")
                    val (error, index) = DagrGolden.maxAbsDiff(values, expected)
                    val relative = error / maxOf(1e-12f, DagrGolden.maxAbs(expected))
                    assertTrue("independent golden $name/$k error=$error at=$index", relative.isFinite() && relative < 1e-4f)
                }
            }
            for (trace in traces()) {
                val sequence = steps(trace); val expected = references(sequence, images)
                for (mode in listOf(0, 1)) pipeline().use { p ->
                    warm(p, images[0]); p.ownedSpatialOptimize = true; p.residentPipelineMode = mode
                    val h = DagrSpatialNative.create(150_000); var epoch = 0
                    try {
                        for ((i, step) in sequence.withIndex()) {
                            checkThermal()
                            if (step.cut.epoch != epoch) { epoch = step.cut.epoch; setFeatures(h, epoch, images[epoch - 1]) }
                            DagrSpatialNative.advance(h, step.cut.begin, step.cut.end, step.delta.xyPol, step.delta.times)
                            val actual = p.runOwnedSpatial(h)
                            compare("${trace.name}/$mode/$i", expected[i], actual)
                            assertEquals("no whole-event snapshot", 0L, DagrSpatialNative.stats(h)[10])
                            checks.put(JSONObject().put("trace", trace.name).put("mode", mode).put("step", i)
                                .put("beginUs", step.cut.begin).put("endUs", step.cut.end).put("rgbEpoch", epoch)
                                .put("nodes", step.polarity.size).put("added", step.delta.times.size).put("expired", step.expired)
                                .put("residentStats", checkPath(p, mode, step.polarity.size)))
                        }
                    } finally { DagrSpatialNative.close(h) }
                }
            }
            report.put("completed", true)
        } finally { save("dagr-resident-correctness.json", report) }
    }

    @Test fun residentServiceAbbaIncludesAllPreparation() {
        val rows = JSONArray(); val warmups = JSONArray()
        val report = JSONObject().put("completed", false).put("rows", rows).put("warmups", warmups)
            .put("scope", "Same-APK AB/BA, full cached-RGB event service: changed RGB map admission, Store.advance, " +
                "all geometry A work, bridge/intermediate preparation, B, output readback, RGB-head fusion and decode. " +
                "No observer. Excludes CNN/capture/arrival pacing and preconstructed input arrays. " +
                "Selected mode is warmed twice at full recorded capacity using a temporary Store; warmups are separately recorded. " +
                "New timed Stores and changing geometries may still allocate; these are service measurements, not a guarantee of allocation-free steady state. " +
                "No labelled target-onset or 100 Hz claim; empty, refresh and initial rows remain separate.")
        try {
            val images = images()
            val trace = traces().first(); val sequence = steps(trace); val expected = references(sequence, images)
            for ((round, order) in listOf(listOf(0, 1), listOf(1, 0)).withIndex()) for (mode in order) {
                pipeline().use { p ->
                    warm(p, images[0]); p.ownedSpatialOptimize = true; p.residentPipelineMode = mode
                    warmups.put(JSONObject().put("round", round).put("mode", mode)
                        .put("rows", warmMode(p, mode, images[0])))
                    val h = DagrSpatialNative.create(150_000); var epoch = 0; var previousNodes = 0; var hadNonempty = false
                    try {
                        val pending = ArrayList<Pair<Int, DagrEventResult>>()
                        for ((i, step) in sequence.withIndex()) {
                            checkThermal(); val thermalBefore = thermal()
                            val refresh = epoch != step.cut.epoch; val image = images[step.cut.epoch - 1]
                            val cpu = Debug.threadCpuTimeNanos(); val begin = System.nanoTime()
                            if (refresh) { epoch = step.cut.epoch; setFeatures(h, epoch, image) }
                            DagrSpatialNative.advance(h, step.cut.begin, step.cut.end, step.delta.xyPol, step.delta.times)
                            val event = p.runOwnedSpatial(h)
                            val detections = DagrHeadPostprocessor.decode(event.heads.zip(image.heads).map { (a, b) ->
                                DagrHeadPostprocessor.fuseAligned(a, b) }, 320, 215, confidenceThreshold = .3f)
                            val wallNs = System.nanoTime() - begin; val cpuNs = Debug.threadCpuTimeNanos() - cpu
                            val thermalAfter = thermal(); checkThermal()
                            pending.add(i to event)
                            val n = step.polarity.size
                            val phase = when {
                                n == 0 -> "empty"
                                !hadNonempty -> "first_nonempty"
                                previousNodes == 0 -> "empty_recovery"
                                refresh -> "rgb_refresh"
                                step.expired > 0 -> "expiry"
                                step.delta.times.isEmpty() -> "unchanged"
                                else -> "append"
                            }
                            rows.put(JSONObject().put("round", round).put("mode", mode).put("step", i).put("phase", phase)
                                .put("beginUs", step.cut.begin).put("endUs", step.cut.end).put("nodes", n)
                                .put("added", step.delta.times.size).put("expired", step.expired).put("rgbRefresh", refresh)
                                .put("serviceNs", wallNs).put("cpuNs", cpuNs).put("gpuNs", event.gpuNs)
                                .put("thermalBefore", thermalBefore).put("thermalAfter", thermalAfter)
                                .put("detections", detections.size).put("residentStats", checkPath(p, mode, n))
                                .put("ownedStats", JSONArray(p.ownedSpatialStats.toList())))
                            assertEquals("no snapshot inside measured candidate", 0L, DagrSpatialNative.stats(h)[10])
                            previousNodes = n; hadNonempty = hadNonempty || n > 0
                        }
                        // Numerical comparisons and array traversal are outside every measured call.
                        for ((i, event) in pending) compare("service/$round/$mode/$i", expected[i], event)
                    } finally { DagrSpatialNative.close(h) }
                }
            }
            report.put("completed", true)
        } finally { save("dagr-resident-service.json", report) }
    }
}
