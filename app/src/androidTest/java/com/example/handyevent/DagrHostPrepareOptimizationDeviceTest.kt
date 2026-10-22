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

/** Fixed original RAW window; the production decoder/builder supply the 50 ms geometry.
 * Both arms retain direct input, resident block1 handoff and deep epilogue 128.
 * Detailed profiling and observers are OFF. Entire paired blocks run without tensor
 * checks, JSON or disk writes; this is not live thermal acceptance. */
@RunWith(AndroidJUnit4::class)
class DagrHostPrepareOptimizationDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun recordedWindowHostPrepareCandidates() {
        val output = File(context.filesDir, "dagr-host-prepare-candidates.json")
        val report = JSONObject().put("runId", java.util.UUID.randomUUID().toString())
            .put("startedHostNs", System.nanoTime()).put("completed", false).put("phase", "loading_fixture")
            .put("measurementProtocol", "buffered_batch_v2").put("completedRunCount", 0)
        fun persist() = output.writeText(report.toString(2))
        persist() // Replace any stale result before loading files, validating ROI or initializing QNN.
        try {
        val fixture = loadRecordedHostFixture(context) { report.put("phase", it); persist() }
        val id = fixture.id; val window = fixture.window; val rgb = fixture.rgb; val rgbIndex = fixture.rgbIndex
        val power = context.getSystemService(PowerManager::class.java)
        val requested = InstrumentationRegistry.getArguments().getString("dagrHostPrepareCandidates")
        val candidates = if (requested.isNullOrBlank()) listOf("block1_prepare", "pool_tap_prepare", "combined")
            else requested.split(',')
        require(candidates.isNotEmpty() && candidates.distinct().size == candidates.size &&
            candidates.all { it in listOf("block1_prepare", "pool_tap_prepare", "combined") })
        val pairs = JSONArray()
        val stageComparisons = JSONArray()
        val headComparisons = JSONArray()
        val bufferedBatches = JSONArray()
        report.put("session", id).put("windowStartUs", window.startUs)
            .put("windowEndUs", window.endUs).put("windowUs", 50_000).put("nodes", window.polarity.size)
            .put("rgbIndex", rgbIndex).put("savedRoi", fixture.savedRoi)
            .put("nativeBlockInput", true).put("nativeBlockBridge", true).put("deepPackedEpilogueLanes", 128)
            .put("detailedProfiling", false).put("poolOutputRegions", false)
            .put("referenceFusedBlock1Prepare", false).put("referenceFusedPoolTapPrepare", false)
            .put("expectedAbPairsPerCandidate", 20).put("expectedAaPairsPerCandidate", 5).put("warmRunsPerCandidate", 8)
            .put("normalizedErrorBound", 1e-4).put("cpuBoundaryToleranceNs", CPU_BOUNDARY_NS)
            .put("requestedCandidates", JSONArray(candidates)).put("stageComparisons", stageComparisons)
            .put("untimedHeadComparisons", headComparisons).put("pairedSamples", pairs).put("completed", false)
            .put("bufferedBatches", bufferedBatches)
            .put("scope", "Same original recorded input, event pipeline only; detailed profiling and observer disabled in timed samples. Each candidate has one uninterrupted 50-run block after eight warm runs, with preallocated raw storage and no JSON, tensor validation, head copying or disk writes between arms/pairs. All retained results are checked after the block. Thermal reads are symmetric; screen state is read only at block boundaries. RAW decode, 50 ms building and RGB inference performed once before pairs. No realtime, calibration or detection-accuracy claim.")
        fun requireCool() = assertTrue("Need natural thermal below severe for comparable pairs",
            power.currentThermalStatus < PowerManager.THERMAL_STATUS_SEVERE)

        report.put("phase", "running"); persist()
        try {
            DagrEventPipeline(context.assets, DagrCheckpointSource(context.assets), reuseBuffers = true,
                residentStages = true, residentDescriptors = true, batchHeads = true,
                poolImageSampling = true, nativeBlockInput = true, nativeBlockBridge = true,
                deepPackedEpilogueLanes = 128).use { pipeline ->
                val candidateModes = mapOf("block1_prepare" to (true to false),
                    "pool_tap_prepare" to (false to true), "combined" to (true to true))
                fun run(candidate: String, enabled: Boolean,
                        observer: ((DagrEventStageOutput) -> Unit)? = null) = pipeline.run(
                    window.positions, window.polarity, rgb, detailedProfilingMode = false, detailedKernelProfilingMode = false,
                    fusedBlock1PrepareMode = enabled && candidateModes.getValue(candidate).first,
                    fusedPoolTapPrepareMode = enabled && candidateModes.getValue(candidate).second,
                    observer = observer)
                requireCool()
                val referenceStages = linkedMapOf<String, DagrEventStageOutput>()
                val first = run("block1_prepare", false) { stage ->
                    referenceStages[stage.stage] = stage.copy(values = stage.values.copyOf(),
                        positions = stage.positions.copyOf(), edges = stage.edges?.copyOf(),
                        clusterCounts = stage.clusterCounts?.copyOf())
                }
                val referenceHeads = first.heads.map { it.copy(cls = it.cls.copyOf(), reg = it.reg.copyOf(), obj = it.obj.copyOf()) }
                fun checkObserved(label: String, stage: DagrEventStageOutput) {
                    val ref = referenceStages.getValue(stage.stage)
                    assertEquals("$label ${stage.stage} nodes", ref.nodeCount, stage.nodeCount)
                    assertEquals("$label ${stage.stage} channels", ref.channels, stage.channels)
                    assertEquals("$label ${stage.stage} edges count", ref.edgeCount, stage.edgeCount)
                    assertArrayEquals("$label ${stage.stage} topology", ref.edges, stage.edges)
                    assertArrayEquals("$label ${stage.stage} cluster counts", ref.clusterCounts, stage.clusterCounts)
                    stageComparisons.put(JSONObject().put("arm", label).put("stage", stage.stage)
                        .put("values", difference(ref.values, stage.values, "$label ${stage.stage} values", stage.stage == "block1"))
                        .put("positions", difference(ref.positions, stage.positions, "$label ${stage.stage} positions", stage.stage == "block1")))
                }
                // A/A observer controls disclose the existing atomic pool reduction noise
                // before comparing candidates. No observation cost enters the timing pairs.
                repeat(2) { repeat ->
                    requireCool()
                    val result = run("block1_prepare", false) { checkObserved("baseline_repeat_$repeat", it) }
                    headComparisons.put(JSONObject().put("arm", "baseline_repeat_$repeat")
                        .put("heads", compareHeads(referenceHeads, result.heads)))
                }
                for (candidate in candidates) {
                    requireCool()
                    val seen = linkedSetOf<String>()
                    val candidateResult = run(candidate, true) {
                        seen.add(it.stage)
                        checkObserved(candidate, it)
                    }
                    assertEquals("Every observed stage must be retained", referenceStages.keys, seen)
                    headComparisons.put(JSONObject().put("arm", candidate)
                        .put("heads", compareHeads(referenceHeads, candidateResult.heads)))
                    val batch = RecordedBufferedBatch(includeBb = false)
                    val measuredRun: (Boolean) -> DagrEventResult = { enabled -> run(candidate, enabled) }
                    report.put("phase", "buffered_block").put("activeCandidate", candidate)
                    persist() // Last checkpoint before warmup and the uninterrupted measured block.
                    lateinit var rows: RecordedBufferedRows
                    try {
                        repeat(8) {
                            requireCool()
                            measuredRun(it % 2 == 1)
                            batch.warmCompletedRunCount++
                        }
                        batch.measure(power, measuredRun)
                    } catch (failure: Throwable) {
                        batch.failure = failure
                        throw failure
                    } finally {
                        // Serialize partial clocks/results if warmup, run or thermal guard fails.
                        bufferedBatches.put(batch.metadata(candidate))
                        report.put("completedRunCount", report.getInt("completedRunCount") + batch.completedRunCount)
                        rows = batch.appendRows(pairs, candidate, candidateModes.getValue(candidate), kernel = false)
                        persist()
                    }
                    batch.checkRetainedOwnership(referenceHeads, rows)
                    for (index in batch.results.indices) {
                        val result = requireNotNull(batch.results[index])
                        val sample = rows.samples[index]
                        checkRecordedCaller(batch, index, result)
                        for (stage in result.timings) {
                            assertNull("Detailed CPU profiling must be disabled", stage.threadCpuNs)
                            assertNull("Native pool profiling must be disabled", stage.poolProfile)
                            assertNull("Kernel profiling must be disabled", stage.kernelProfile)
                            checkRecordedStageTimes(stage)
                        }
                        val heads = JSONArray(); sample.put("heads", heads)
                        compareHeads(referenceHeads, result.heads, heads)
                        sample.put("status", "passed")
                    }
                    rows.pairs.forEach { it.put("status", "passed") }
                    persist()

                }
            }
            report.put("completed", true).put("phase", "complete")
        } catch (failure: Throwable) {
            report.put("failure", failure.toString())
            throw failure
        } finally {
            persist()
        }
        } catch (failure: Throwable) {
            report.put("failure", failure.toString()).put("phase", "failed")
            throw failure
        } finally { persist() }
    }
}

private fun difference(a: FloatArray, b: FloatArray, label: String, exact: Boolean = false): JSONObject {
        assertEquals("$label length", a.size, b.size)
        var changed = 0
        var maxAbs = 0f
        var magnitude = 1f
        for (i in a.indices) {
            assertTrue("$label finite at $i", b[i].isFinite())
            if (a[i].toRawBits() != b[i].toRawBits()) changed++
            maxAbs = maxOf(maxAbs, abs(a[i] - b[i]))
            magnitude = maxOf(magnitude, abs(a[i]))
        }
        if (exact) assertEquals("$label must preserve exact bits", 0, changed)
        val normalized = maxAbs / magnitude
        // Frozen existing contract: pool atomic member order can change pooled t by
        // a few low bits even in A/A. Preserve its tolerance and disclose all changes.
        assertTrue("$label exceeds existing normalized 1e-4 contract: normalized=$normalized maxAbs=$maxAbs changedBits=$changed", normalized < 1e-4f)
        return JSONObject().put("elements", a.size).put("changedBits", changed).put("bitExact", changed == 0)
            .put("maxAbs", maxAbs.toDouble()).put("normalizedMax", normalized.toDouble())
    }

private fun compareHeads(reference: List<DagrHeadScale>, actual: List<DagrHeadScale>, result: JSONArray = JSONArray()): JSONArray {
        assertEquals(reference.size, actual.size)
        reference.zip(actual).forEachIndexed { scale, (expected, output) ->
            assertEquals(expected.height, output.height)
            assertEquals(expected.width, output.width)
            assertEquals(expected.stride, output.stride)
            assertEquals(expected.classes, output.classes)
            result.put(JSONObject().put("scale", scale)
                .put("cls", difference(expected.cls, output.cls, "head $scale cls"))
                .put("reg", difference(expected.reg, output.reg, "head $scale reg"))
                .put("obj", difference(expected.obj, output.obj, "head $scale obj")))
        }
        return result
    }

private fun newRaw(folder: File): RandomAccessFile =
        RandomAccessFile(File(folder, "events.raw"), "r").also { file ->
            while (file.readLine() != "% end") check(file.filePointer < 4096) { "Invalid RAW header" }
        }

private const val CPU_BOUNDARY_NS = 100_000L

private val RECORDED_KERNEL_STAGES = listOf("block1", "layer2", "layer3", "layer4", "layer5")

private data class RecordedBufferedRows(val samples: Array<JSONObject>, val pairs: List<JSONObject>)

/** Allocated before warmup. The successful loop only reads clocks/thermal,
 * stores primitive values and retains independently owned pipeline results. */
private class RecordedBufferedBatch(includeBb: Boolean) {
    val enabled = BooleanArray(if (includeBb) 60 else 50) { index ->
        when {
            index >= 50 -> true // BB
            index >= 40 -> false // AA
            (index / 2) % 2 == 0 -> index % 2 == 1 // AB
            else -> index % 2 == 0 // BA
        }
    }
    val results = arrayOfNulls<DagrEventResult>(enabled.size)
    val wallBeginNs = LongArray(enabled.size) { -1L }
    val wallEndNs = LongArray(enabled.size) { -1L }
    val cpuBeginNs = LongArray(enabled.size) { -1L }
    val cpuEndNs = LongArray(enabled.size) { -1L }
    val thermalBefore = IntArray(enabled.size) { -1 }
    val thermalAfter = IntArray(enabled.size) { -1 }
    var attemptedRunCount = 0
    var completedRunCount = 0
    var warmCompletedRunCount = 0
    var activeRunIndex = -1
    var interactiveBefore: Boolean? = null
    var interactiveAfter: Boolean? = null
    var blockStartHostNs = -1L
    var blockEndHostNs = -1L
    var failure: Throwable? = null

    fun measure(power: PowerManager, run: (Boolean) -> DagrEventResult) {
        interactiveBefore = power.isInteractive
        blockStartHostNs = System.nanoTime()
        try {
            var index = 0
            while (index < enabled.size) {
                activeRunIndex = index
                attemptedRunCount = index + 1
                thermalBefore[index] = power.currentThermalStatus
                if (thermalBefore[index] >= PowerManager.THERMAL_STATUS_SEVERE)
                    throw AssertionError("Natural thermal guard before buffered run $index: ${thermalBefore[index]}")
                var result: DagrEventResult? = null
                wallBeginNs[index] = System.nanoTime()
                cpuBeginNs[index] = Debug.threadCpuTimeNanos()
                try {
                    result = run(enabled[index])
                } finally {
                    cpuEndNs[index] = Debug.threadCpuTimeNanos()
                    wallEndNs[index] = System.nanoTime()
                    results[index] = result
                    if (result != null) completedRunCount++
                    thermalAfter[index] = power.currentThermalStatus
                }
                if (thermalAfter[index] >= PowerManager.THERMAL_STATUS_SEVERE)
                    throw AssertionError("Natural thermal guard after buffered run $index: ${thermalAfter[index]}")
                index++
            }
        } finally {
            blockEndHostNs = System.nanoTime()
            interactiveAfter = power.isInteractive
        }
    }

    fun metadata(label: String) = JSONObject().put("label", label)
        .put("measurementProtocol", "buffered_batch_v2")
        .put("plannedRunCount", enabled.size).put("attemptedRunCount", attemptedRunCount)
        .put("completedRunCount", completedRunCount).put("warmCompletedRunCount", warmCompletedRunCount)
        .put("activeRunIndex", activeRunIndex).put("failure", failure?.toString() ?: JSONObject.NULL)
        .put("powerIsInteractiveBefore", interactiveBefore ?: JSONObject.NULL)
        .put("powerIsInteractiveAfter", interactiveAfter ?: JSONObject.NULL)
        .put("blockStartHostNs", blockStartHostNs).put("blockEndHostNs", blockEndHostNs)
        .put("enabled", JSONArray(enabled.toList()))
        .put("wallBeginNs", JSONArray(wallBeginNs.toList())).put("wallEndNs", JSONArray(wallEndNs.toList()))
        .put("cpuBeginNs", JSONArray(cpuBeginNs.toList())).put("cpuEndNs", JSONArray(cpuEndNs.toList()))
        .put("thermalBefore", JSONArray(thermalBefore.toList())).put("thermalAfter", JSONArray(thermalAfter.toList()))
        .put("unstartedSentinel", -1).put("retention", "All returned result references, timings and heads retained until every run is independently validated after the block; no per-arm copies.")

    /** Serialize every raw slot before validating any one of them. Failed receipts
     * retain completed runs, the partially timed failing run and unstarted slots. */
    fun appendRows(output: JSONArray, candidate: String, mask: Pair<Boolean, Boolean>, kernel: Boolean): RecordedBufferedRows {
        val samples = Array(enabled.size) { JSONObject() }
        val pairs = ArrayList<JSONObject>(enabled.size / 2)
        for (pairIndex in 0 until enabled.size / 2) {
            val index = pairIndex * 2
            val control = when { index >= 50 -> "BB"; index >= 40 -> "AA"; else -> "AB" }
            val pair = JSONObject().put("controlAA", control == "AA")
                .put("pair", when (control) { "BB" -> pairIndex - 25; "AA" -> pairIndex - 20; else -> pairIndex })
                .put("order", if (control != "AB") control else if (enabled[index]) "BA" else "AB")
                .put("status", "pending_validation").put("samples", JSONArray())
            if (kernel) pair.put("controlType", control).put("controlBB", control == "BB")
            else pair.put("candidate", candidate)
            pairs.add(pair); output.put(pair)
            for (arm in 0..1) {
                val slot = index + arm
                val sample = samples[slot]
                pair.getJSONArray("samples").put(sample)
                sample.put("enabled", enabled[slot]).put("bufferedRunIndex", slot)
                    .put("status", if (results[slot] != null) "pending_validation"
                        else if (slot < attemptedRunCount) "failed" else "not_started")
                    .put("thermalBefore", thermalBefore[slot]).put("thermalAfter", thermalAfter[slot])
                    .put("callerWallBeginNs", wallBeginNs[slot]).put("callerWallEndNs", wallEndNs[slot])
                    .put("callerCpuBeginNs", cpuBeginNs[slot]).put("callerCpuEndNs", cpuEndNs[slot])
                if (!kernel) sample.put("fusedBlock1Prepare", enabled[slot] && mask.first)
                    .put("fusedPoolTapPrepare", enabled[slot] && mask.second)
                if (wallEndNs[slot] >= 0) sample.put("callerWallNs", wallEndNs[slot] - wallBeginNs[slot])
                    .put("callerThreadCpuNs", cpuEndNs[slot] - cpuBeginNs[slot])
                val result = results[slot] ?: continue
                sample.put("pipelineWallNs", result.wallNs).put("gpuNs", result.gpuNs)
                    .put("poolNodeCounts", JSONArray(result.poolNodeCounts))
                if (!kernel) sample
                    .put("block1PrepareWallNs", result.timings.firstOrNull { it.stage == "block1_native_prepare" }?.wallNs)
                    .put("pool1WallNs", result.timings.firstOrNull { it.stage == "pool1_image" }?.wallNs)
                val stages = JSONArray(); sample.put("stages", stages)
                val occurrences = mutableMapOf<String, Int>()
                for (stage in result.timings) {
                    val occurrence = occurrences.getOrDefault(stage.stage, 0)
                    occurrences[stage.stage] = occurrence + 1
                    val row = JSONObject().put("stage", stage.stage).put("occurrence", occurrence)
                        .put("wallNs", stage.wallNs).put("engineWallNs", stage.engineWallNs)
                        .put("prepareNs", stage.prepareNs).put("dispatchWallNs", stage.dispatchWallNs)
                        .put("gpuNs", stage.gpuNs).put("readbackNs", stage.readbackNs)
                    stages.put(row)
                    if (kernel) {
                        row.put("kernelProfileRaw", stage.kernelProfile?.let { JSONArray(it.toList()) } ?: JSONObject.NULL)
                        row.put("kernelProfile", stage.kernelProfile?.let { values -> JSONObject().also { fields ->
                            DagrGraphNative.KERNEL_PROFILE_NAMES.forEachIndexed { field, name ->
                                fields.put(name, values.getOrNull(field) ?: JSONObject.NULL)
                            }
                        } } ?: JSONObject.NULL)
                    }
                }
            }
        }
        return RecordedBufferedRows(samples, pairs)
    }

    fun checkRetainedOwnership(reference: List<DagrHeadScale>, rows: RecordedBufferedRows) {
        assertEquals("Every planned run returned an independently checked result", enabled.size, completedRunCount)
        val arrays = java.util.IdentityHashMap<FloatArray, String>()
        val timings = java.util.IdentityHashMap<List<DagrEventTiming>, Int>()
        reference.forEachIndexed { scale, head ->
            arrays[head.cls] = "reference $scale cls"
            arrays[head.reg] = "reference $scale reg"
            arrays[head.obj] = "reference $scale obj"
        }
        for (index in results.indices) {
            val result = requireNotNull(results[index])
            assertNull("Retained timing lists must not alias between runs", timings.put(result.timings, index))
            result.heads.forEachIndexed { scale, head ->
                for ((name, values) in listOf("cls" to head.cls, "reg" to head.reg, "obj" to head.obj)) {
                    val label = "run $index head $scale $name"
                    assertNull("$label must own its dense output, never alias a preceding run/reference",
                        arrays.put(values, label))
                }
            }
            rows.samples[index].put("retainedHeadsOwnership", "passed")
        }
    }
}

private fun checkRecordedCaller(batch: RecordedBufferedBatch, index: Int, result: DagrEventResult) {
    val wall = batch.wallEndNs[index] - batch.wallBeginNs[index]
    val cpu = batch.cpuEndNs[index] - batch.cpuBeginNs[index]
    assertTrue("Caller CPU interval", cpu >= 0 && cpu <= wall + CPU_BOUNDARY_NS)
    assertTrue("Caller contains pipeline", result.wallNs >= 0 && wall >= result.wallNs)
    assertTrue("Natural thermal before", batch.thermalBefore[index] in 0 until PowerManager.THERMAL_STATUS_SEVERE)
    assertTrue("Natural thermal after", batch.thermalAfter[index] in 0 until PowerManager.THERMAL_STATUS_SEVERE)
    assertEquals("No observer in timing block", 0L, result.observerNs)
}

private fun checkRecordedStageTimes(stage: DagrEventTiming) {
    listOf(stage.wallNs, stage.engineWallNs, stage.prepareNs, stage.dispatchWallNs, stage.gpuNs, stage.readbackNs)
        .forEach { assertTrue("Nonnegative stage timing", it >= 0) }
}



private data class RecordedHostFixture(
    val id: String, val window: DagrLiveWindow, val rgb: DagrRgbResult,
    val rgbIndex: Int, val savedRoi: String,
)

private fun loadRecordedHostFixture(context: android.content.Context, phase: (String) -> Unit): RecordedHostFixture {
    val id = "20260907_175739"
        val folder = File(context.filesDir, "recordings/$id")
        val anchor = JSONObject(File(folder, "meta.json").readText()).getLong("event_ts_at_start_us")
        val saved = (SavedCommonRoiStore(context).load() as SavedCommonRoiLoadResult.Loaded).profile
        val roi = DagrLiveRoi(CommonViewRoi(1, 1, saved.geometry.rgb.source,
            saved.geometry.event, saved.rgb, saved.event), saved.geometry.eventRotation)
        val builder = DagrLiveWindowBuilder(roiLookup = true).also { it.reset(1) }
        val decoder = Evt3Decoder(anchor)
        var selected: DagrLiveWindow? = null
        newRaw(folder).use { raw ->
            val input = ByteArray(16384)
            val xy = IntArray(150000)
            val ts = IntArray(150000)
            while (selected == null) {
                val length = raw.read(input)
                check(length > 0) { "Fixed recorded benchmark window unavailable" }
                val count = decoder.decode(input, length, xy, ts)
                builder.offer(xy, ts, count, roi, System.nanoTime()) { window ->
                    if (selected == null && window.startUs >= anchor + 1_000_000) selected = window
                }
            }
        }
        val window = requireNotNull(selected)
        assertEquals("Fixed benchmark window changed", 91_656_000L, window.startUs)
        assertEquals("The original 50 ms window must remain intact", 50_000L, window.endUs - window.startUs)
        assertEquals("Saved ROI no longer selects the fixed graph", 89_858, window.polarity.size)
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
        for (pixel in 0 until 320 * 215) for (channel in 0..2) {
            chw[channel * 320 * 215 + pixel] = (bytes[3 * pixel + channel].toInt() and 255) / 255f
        }
        phase("prepare_rgb")
        DagrQnnEnvironment.prepare(context)
        val root = File(context.filesDir, "dagr-rgb")
        val rgb = DagrRgbRunner(File(root, "dagr_rgb.onnx"), 1, DagrRgbBackend.QNN,
            qnn = DagrQnnOptions(strict = true,
                contextCache = File(root, "dagr_rgb_qnn_ctx_test.onnx"))).use { it.run(chw) }
    return RecordedHostFixture(id, window, rgb, rgbIndex, SavedCommonRoiCodec.encode(saved))
}

/** Separate profiling experiment. Host optimization candidates stay OFF in both arms.
 * ON measures serialized dispatch envelopes with diagnostic dependency gates. Each
 * interval includes gate/timestamp costs and may include competition from other GPU
 * queues; it is not an exclusive production-kernel active-time measurement. Parent
 * GPU time and labelled envelopes overlap and must never be summed. */
@RunWith(AndroidJUnit4::class)
class DagrRecordedKernelProfileDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun recordedWindowKernelProfileOverheadAndSegments() {
        val output = File(context.filesDir, "dagr-recorded-kernel-profile.json")
        val report = JSONObject().put("runId", java.util.UUID.randomUUID().toString())
            .put("startedHostNs", System.nanoTime()).put("completed", false).put("phase", "loading_fixture")
            .put("measurementProtocol", "buffered_batch_v2").put("completedRunCount", 0)
        fun persist() = output.writeText(report.toString(2))
        persist()
        try {
            val fixture = loadRecordedHostFixture(context) { report.put("phase", it); persist() }
            val window = fixture.window
            val power = context.getSystemService(PowerManager::class.java)
            fun requireCool() = assertTrue("Need natural thermal below severe during kernel profiling pairs",
                power.currentThermalStatus < PowerManager.THERMAL_STATUS_SEVERE)
            val pairs = JSONArray()
            val bufferedBatches = JSONArray()
            report.put("session", fixture.id).put("windowStartUs", window.startUs).put("windowEndUs", window.endUs)
                .put("windowUs", 50_000).put("nodes", window.polarity.size).put("rgbIndex", fixture.rgbIndex)
                .put("savedRoi", fixture.savedRoi).put("nativeBlockInput", true).put("nativeBlockBridge", true)
                .put("deepPackedEpilogueLanes", 128).put("detailedPoolProfiling", false)
                .put("fusedBlock1Prepare", false).put("fusedPoolTapPrepare", false)
                .put("expectedAbPairs", 20).put("expectedAaPairs", 5).put("expectedBbPairs", 5).put("warmRuns", 8)
                .put("pairedOrder", "alternating AB and BA (concatenated ABBA); separate OFF/OFF AA and ON/ON BB controls")
                .put("controlScope", "AA estimates OFF repeat variation; BB estimates variation with diagnostic gates ON. AA is not evidence of ON noise.")
                .put("measurement", "serialized_dispatch_envelope")
                .put("includesDiagnosticGateAndTimestampCost", true)
                .put("otherGpuQueueCompetitionPossible", true)
                .put("exclusiveProductionKernelActiveTime", false)
                .put("fixedBarrierCostSubtractionAllowed", false)
                .put("normalizedErrorBound", 1e-4).put("cpuBoundaryToleranceNs", CPU_BOUNDARY_NS)
                .put("kernelProfileNames", JSONArray(DagrGraphNative.KERNEL_PROFILE_NAMES.toList()))
                .put("kernelPathNames", JSONArray(DagrGraphNative.KERNEL_PROFILE_PATH_NAMES.toList()))
                .put("kernelSegmentNames", JSONArray(DagrGraphNative.KERNEL_PROFILE_SEGMENT_NAMES.toList()))
                .put("profiledStages", JSONArray(listOf("block1", "layer2", "layer3", "layer4", "layer5")))
                .put("profiledStageCount", 5)
                .put("pairedSamples", pairs).put("bufferedBatches", bufferedBatches).put("phase", "running")
                .put("scope", "Only detailedKernelProfilingMode differs between paired arms. ON records serialized_dispatch_envelope with drain/start/gate/dispatch/end/gate dependencies; these include diagnostic gate/timestamp costs and may reflect other GPU queues. They are not exclusive active times of original production kernels. Caller wall/thread CPU include mode setup and pipeline call. After eight warm runs, all 60 runs are one buffered block with no JSON, validation, head copying or disk writes between arms/pairs; every retained output is validated afterward. Thermal reads are symmetric; screen state is read only at block boundaries. Do not sum coarse parent GPU with child envelopes, assume closure, or subtract a fixed barrier constant. Actual optimization gains require the separate all-profiling-OFF host candidate benchmark. No live/realtime/thermal acceptance.")
            persist()
            DagrEventPipeline(context.assets, DagrCheckpointSource(context.assets), reuseBuffers = true,
                residentStages = true, residentDescriptors = true, batchHeads = true,
                poolImageSampling = true, nativeBlockInput = true, nativeBlockBridge = true,
                deepPackedEpilogueLanes = 128).use { pipeline ->
                fun run(enabled: Boolean) = pipeline.run(window.positions, window.polarity, fixture.rgb,
                    detailedProfilingMode = false, detailedKernelProfilingMode = enabled,
                    fusedBlock1PrepareMode = false, fusedPoolTapPrepareMode = false)
                requireCool()
                report.put("phase", "reference")
                val reference = run(false).heads.map { it.copy(cls = it.cls.copyOf(), reg = it.reg.copyOf(), obj = it.obj.copyOf()) }
                val batch = RecordedBufferedBatch(includeBb = true)
                val measuredRun: (Boolean) -> DagrEventResult = { enabled -> run(enabled) }
                report.put("phase", "buffered_block")
                persist()
                lateinit var rows: RecordedBufferedRows
                try {
                    repeat(8) {
                        requireCool()
                        measuredRun(it % 2 == 1)
                        batch.warmCompletedRunCount++
                    }
                    batch.measure(power, measuredRun)
                } catch (failure: Throwable) {
                    batch.failure = failure
                    throw failure
                } finally {
                    bufferedBatches.put(batch.metadata("kernel_profiling"))
                    report.put("completedRunCount", batch.completedRunCount)
                    rows = batch.appendRows(pairs, "kernel_profiling", false to false, kernel = true)
                    persist()
                }
                batch.checkRetainedOwnership(reference, rows)
                for (index in batch.results.indices) {
                    val result = requireNotNull(batch.results[index])
                    val enabled = batch.enabled[index]
                    val sample = rows.samples[index]
                    checkRecordedCaller(batch, index, result)
                    for (stage in result.timings) {
                        checkRecordedStageTimes(stage)
                        assertNull("Detailed CPU profiling remains OFF", stage.threadCpuNs)
                        assertNull("Detailed pool profiling remains OFF", stage.poolProfile)
                        if (enabled && stage.stage in RECORDED_KERNEL_STAGES) {
                            val profile = requireNotNull(stage.kernelProfile) { "Missing ${stage.stage} kernel profile" }
                            checkRecordedKernelProfile(stage, profile,
                                if (stage.stage == "block1") window.polarity.size
                                else result.poolNodeCounts[stage.stage.removePrefix("layer").toInt() - 2])
                        } else assertNull("No stale kernel profile on unmeasured stage", stage.kernelProfile)
                    }
                    for (name in RECORDED_KERNEL_STAGES) {
                        assertEquals("Exactly one $name measured stage", 1, result.timings.count { it.stage == name })
                    }
                    val heads = JSONArray(); sample.put("heads", heads)
                    compareHeads(reference, result.heads, heads)
                    sample.put("status", "passed")
                }
                rows.pairs.forEach { it.put("status", "passed") }

            }
            report.put("completed", true).put("phase", "complete")
        } catch (failure: Throwable) {
            report.put("failure", failure.toString()).put("phase", "failed")
            throw failure
        } finally { persist() }
    }

    private fun checkRecordedKernelProfile(stage: DagrEventTiming, profile: LongArray, nodes: Int) {
        assertEquals("Kernel snapshot ABI", 23, profile.size)
        assertEquals(DagrGraphNative.KERNEL_PROFILE_COUNT, profile.size)
        assertEquals("Successful query snapshot must be available", 1L, profile[0])
        assertEquals("Profiling is ON", 1L, profile[1])
        assertEquals("Successful nonempty kernel snapshot status", 1L, profile[2])
        assertTrue("Sequence is labelled", profile[3] > 0)
        assertEquals("Selected production kernel path", if (stage.stage == "block1") 1L else 4L, profile[4])
        assertTrue("Slot is labelled", profile[5] >= 0)
        assertEquals("Actual node count", nodes.toLong(), profile[6])
        assertTrue("Timestamp support is explicit", profile[7] in 1L..64L)
        val ids = if (stage.stage == "block1") listOf(1, 6, 7) else listOf(2, 3, 4, 5)
        assertEquals("Actual dispatch count", ids.size.toLong(), profile[8])
        assertEquals("Parent remains coarse GPU duration", stage.gpuNs, profile[9])
        assertTrue("Query read wall nonnegative", profile[10] >= 0)
        assertTrue("CPU availability is a flag", profile[12] in 0L..1L)
        if (profile[12] == 1L) assertTrue("Query read CPU interval", profile[11] >= 0 && profile[11] <= profile[10] + CPU_BOUNDARY_NS)
        else assertEquals("Unavailable CPU is not zero work", -1L, profile[11])
        for (index in 0 until 5) {
            assertEquals("Kernel segment identity", if (index < ids.size) ids[index].toLong() else 0L, profile[13 + 2 * index])
            if (index < ids.size) assertTrue("Kernel GPU duration nonnegative", profile[14 + 2 * index] >= 0)
            else assertEquals("Unused segment unavailable", -1L, profile[14 + 2 * index])
        }
    }
}
