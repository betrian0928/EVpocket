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

private data class GpuCandidateMode(val graphFixedSpiral: Boolean, val conv1Lanes: Int, val conv2Lanes: Int, val vectorizedBlockValidation: Boolean = false, val block1StaticChannels: Boolean = false, val vectorizedPoolEventValidation: Boolean = false, val poolTapCache: Boolean = false, val layer2Mode: Int = 0, val residentPoolEvents: Boolean = false, val validatedPoolHandoff: Boolean = false, val nativeInputValidation: Boolean = false, val poolTapVectorized: Boolean = false, val block1SpecializedPrepare: Boolean = false, val poolArithmeticVectorized: Boolean = false, val deepPoolImage: Boolean = false, val block1PixelCache: Boolean = false) {
    fun json() = JSONObject().put("graphFixedSpiral", graphFixedSpiral)
        .put("conv1Lanes", conv1Lanes).put("conv2Lanes", conv2Lanes)
        .put("vectorizedBlockValidation", vectorizedBlockValidation)
        .put("block1StaticChannels", block1StaticChannels)
        .put("vectorizedPoolEventValidation", vectorizedPoolEventValidation)
        .put("poolTapCache", poolTapCache).put("layer2Mode", layer2Mode).put("residentPoolEvents", residentPoolEvents).put("validatedPoolHandoff", validatedPoolHandoff).put("nativeInputValidation", nativeInputValidation).put("poolTapVectorized",poolTapVectorized).put("block1SpecializedPrepare",block1SpecializedPrepare).put("poolArithmeticVectorized",poolArithmeticVectorized).put("deepPoolImage",deepPoolImage).put("block1PixelCache",block1PixelCache)
}
private val GPU_REFERENCE_MODE = GpuCandidateMode(false, 128, 128)
private val GPU_STATIC_BASE_CANDIDATES = listOf("block1_finite_neon", "pool1_event_finite_neon", "both_finite_neon", "pool1_tap_cache", "layer2_static", "layer2_packed", "pool1_borrow_events", "layer2_fused", "pool1_validated_handoff", "native_input_validation", "layer2_vec4", "pool1_resident_validated", "pool1_taps_neon", "layer2_first_fused", "pool1_resident_vector", "layer2_second_fused", "block1_specialized_prepare", "pool1_arithmetic_neon", "layer2_root_layout", "deep_pool_image_sampling", "block1_pixel_cache")
private val GPU_CANDIDATES = linkedMapOf(
    "block1_pixel_cache" to GpuCandidateMode(false,128,128,block1PixelCache=true),
    "deep_pool_image_sampling" to GpuCandidateMode(false,128,128,deepPoolImage=true),
    "layer2_root_layout" to GpuCandidateMode(false,128,128,layer2Mode=7),
    "pool1_arithmetic_neon" to GpuCandidateMode(false,128,128,poolArithmeticVectorized=true),
    "block1_specialized_prepare" to GpuCandidateMode(false,128,128,block1SpecializedPrepare=true),
    "layer2_second_fused" to GpuCandidateMode(false,128,128,layer2Mode=6),
    "pool1_resident_vector" to GpuCandidateMode(false,128,128,residentPoolEvents=true,validatedPoolHandoff=true,poolTapVectorized=true),
    "layer2_first_fused" to GpuCandidateMode(false,128,128,layer2Mode=5),
    "pool1_taps_neon" to GpuCandidateMode(false,128,128,poolTapVectorized=true),
    "pool1_resident_validated" to GpuCandidateMode(false, 128, 128, residentPoolEvents = true, validatedPoolHandoff = true),
    "layer2_vec4" to GpuCandidateMode(false, 128, 128, layer2Mode = 4),
    "native_input_validation" to GpuCandidateMode(false, 128, 128, nativeInputValidation = true),
    "pool1_validated_handoff" to GpuCandidateMode(false, 128, 128, validatedPoolHandoff = true),
    "layer2_fused" to GpuCandidateMode(false, 128, 128, layer2Mode = 3),
    "pool1_borrow_events" to GpuCandidateMode(false, 128, 128, residentPoolEvents = true),
    "pool1_tap_cache" to GpuCandidateMode(false, 128, 128, poolTapCache = true),
    "layer2_static" to GpuCandidateMode(false, 128, 128, layer2Mode = 1),
    "layer2_packed" to GpuCandidateMode(false, 128, 128, layer2Mode = 2),
    "graph_fixed_spiral" to GpuCandidateMode(true, 128, 128),
    "conv1_64" to GpuCandidateMode(false, 64, 128),
    "conv2_64" to GpuCandidateMode(false, 128, 64),
    "block1_finite_neon" to GpuCandidateMode(false, 128, 128, true),
    "block1_static_channels" to GpuCandidateMode(false, 128, 128, block1StaticChannels = true),
    "pool1_event_finite_neon" to GpuCandidateMode(false, 128, 128, vectorizedPoolEventValidation = true),
    "both_finite_neon" to GpuCandidateMode(false, 128, 128, vectorizedBlockValidation = true, vectorizedPoolEventValidation = true),
    "gpu_static_both_finite" to GpuCandidateMode(false, 128, 128, vectorizedBlockValidation = true,
        block1StaticChannels = true, vectorizedPoolEventValidation = true),
)
private val GPU_RECORDINGS = listOf("20260907_175621", "20260907_175739")

/** New experiment; sealed host/kernel v2 stays unchanged. Both recordings by default.
 * Eight warmups then 50 buffered runs per candidate: no per-arm/pair JSON, validation,
 * head copy or disk write. Each retained result is validated after the complete block. */
@RunWith(AndroidJUnit4::class)
class DagrGpuOptimizationDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun recordedGpuCandidates() = recordedStudy(false)

    @Test fun foregroundRecordedGpuCandidates() {
        androidx.test.core.app.ActivityScenario.launch(DagrBenchmarkActivity::class.java).use {
            InstrumentationRegistry.getInstrumentation().waitForIdleSync()
            check(DagrBenchmarkActivity.resumed) { "Benchmark host is not resumed" }
            recordedStudy(true)
        }
        check(!DagrBenchmarkActivity.resumed) { "Benchmark activity did not close" }
    }

    private fun recordedStudy(foreground: Boolean) {
        val args = InstrumentationRegistry.getArguments()
        val sessions = args.getString("dagrGpuRecordings")?.split(',') ?: GPU_RECORDINGS
        val basePreset = args.getString("dagrGpuBase") ?: "original"
        require(basePreset == "original" || basePreset == "static") { "dagrGpuBase must be original or static" }
        val candidates = args.getString("dagrGpuCandidates")?.split(',')
            ?: if (basePreset == "static") GPU_STATIC_BASE_CANDIDATES else GPU_CANDIDATES.keys.toList()
        require(sessions.isNotEmpty() && sessions.distinct().size == sessions.size && sessions.all { it in GPU_RECORDINGS })
        require(candidates.isNotEmpty() && candidates.distinct().size == candidates.size && candidates.all { it in GPU_CANDIDATES })
        require(basePreset != "static" || candidates.all { it in GPU_STATIC_BASE_CANDIDATES }) {
            "The static baseline permits only the isolated CPU and layer2 candidates"
        }
        val exactStart = args.getString("dagrGpuWindowStartUs")?.toLong()
        val offset = args.getString("dagrGpuWindowOffsetUs")?.toLong() ?: 1_000_000L
        require(offset >= 0 && (exactStart == null || (sessions.size == 1 && exactStart >= 0)))
        for (session in sessions) runSession(session, candidates, exactStart, offset, basePreset, foreground)
    }

    private fun runSession(session: String, candidates: List<String>, exactStart: Long?, offset: Long, basePreset: String, foreground: Boolean) {
        val file = File(context.filesDir, "dagr-gpu-candidates-$session.json")
        val referenceMode = GPU_REFERENCE_MODE.copy(block1StaticChannels = basePreset == "static")
        val candidateModes = candidates.associateWith { candidate ->
            GPU_CANDIDATES.getValue(candidate).let { mode ->
                if (basePreset == "static") mode.copy(block1StaticChannels = true) else mode
            }
        }
        val modeJson = JSONObject()
        candidateModes.forEach { (candidate, mode) -> modeJson.put(candidate, mode.json()) }
        val report = JSONObject().put("schemaVersion", 22).put("benchmarkKind", "gpu_candidates")
            .put("foregroundHarness", foreground)
            .put("basePreset", basePreset).put("poolTapCache", false).put("layer2Mode", 0).put("residentPoolEvents", false).put("validatedPoolHandoff", false).put("nativeInputValidation", false).put("poolTapVectorized",false).put("block1SpecializedPrepare",false).put("poolArithmeticVectorized",false).put("deepPoolImage",false).put("block1PixelCache",false)
            .put("block1StaticChannels", referenceMode.block1StaticChannels).put("vectorizedPoolEventValidation", false)
            .put("referenceMode", referenceMode.json()).put("candidateModes", modeJson)
            .put("runId", java.util.UUID.randomUUID().toString()).put("startedHostNs", System.nanoTime())
            .put("session", session).put("phase", "loading_fixture").put("completed", false)
            .put("measurementProtocol", "buffered_batch_v2").put("completedRunCount", 0)
            .put("requestedCandidates", JSONArray(candidates))
            .put("requestedWindowStartUs", exactStart ?: JSONObject.NULL).put("requestedWindowOffsetUs", offset)
        fun persist() = file.writeText(report.toString(2))
        persist()
        try {
            val fixture = loadGpuFixture(context, session, exactStart, offset) { report.put("phase", it); persist() }
            val window = fixture.window
            require("block1_pixel_cache" !in candidates || window.polarity.size>=8192)
            val power = context.getSystemService(PowerManager::class.java)
            fun foregroundState(): JSONObject {
                val info = android.app.ActivityManager.RunningAppProcessInfo()
                android.app.ActivityManager.getMyMemoryState(info)
                return JSONObject().put("hostNs", System.nanoTime())
                    .put("processImportance", info.importance).put("activityResumed", DagrBenchmarkActivity.resumed)
                    .put("lifecycleEpoch", DagrBenchmarkActivity.lifecycleEpoch).put("interactive", power.isInteractive)
            }
            fun requireForeground(state: JSONObject) {
                if (foreground) check(state.getInt("processImportance") == 100 && state.getBoolean("activityResumed") && state.getBoolean("interactive")) {
                    "Foreground benchmark requires resumed activity, importance100 and an interactive display"
                }
            }
            fun requireCool() = assertTrue("Need natural thermal below severe", power.currentThermalStatus < 3)
            val pairs = JSONArray(); val batches = JSONArray()
            val stageComparisons = JSONArray(); val headComparisons = JSONArray()
            report.put("windowStartUs", window.startUs).put("windowEndUs", window.endUs)
                .put("windowUs", 50_000).put("nodes", window.polarity.size).put("rgbIndex", fixture.rgbIndex)
                .put("savedRoi", fixture.savedRoi).put("fixture", fixture.metadata)
                .put("nativeBlockInput", true).put("nativeBlockBridge", true)
                .put("deepPackedEpilogueLanes", 128).put("roiLookup", true)
                .put("detailedProfiling", false).put("detailedKernelProfiling", false).put("poolOutputRegions", false)
                .put("fusedBlock1Prepare", false).put("fusedPoolTapPrepare", false)
                .put("lanesMeaning", "Rows report actual packed lanes 128/64. JNI receives 0 for original 128 inheritance; only 64 overrides one fused convolution")
                .put("expectedAbPairsPerCandidate", 20).put("expectedAaPairsPerCandidate", 5).put("warmRunsPerCandidate", 8)
                .put("normalizedErrorBound", 1e-4).put("headBitExactRequired", true)
                .put("cpuBoundaryToleranceNs", GPU_CPU_BOUNDARY_NS)
                .put("pairedSamples", pairs).put("bufferedBatches", batches)
                .put("stageComparisons", stageComparisons).put("untimedHeadComparisons", headComparisons)
                .put("scope", "Same original recorded 50ms window per session. Production ROI/decoder/builder and QNN RGB run once before timing. All detailed profiling OFF; each candidate has eight warm runs then 20 alternating AB/BA pairs and 5 AA controls in one uninterrupted 50-run block. basePreset original uses the original reference; static holds static channels ON in both arms and measures only the selected CPU or layer2 increment. Top-level block1StaticChannels is the reference default; per-sample mode is explicit. Mode setup is inside caller wall/CPU; JSON, validation, head copying and disk writes only outside the block. All retained heads checked bit-exact afterward. Block1 values/positions exact; pooled positions retain existing normalized 1e-4 atomic-reduction contract. Graph checks untimed. Caller thread CPU is not process/device CPU; overlapping stages are not additive. No calibration, detection-accuracy, realtime/live or sustained thermal claim.")
            requireCool()
            val graphRows = JSONArray(); report.put("recordedGraphComparisons", graphRows)
            gpuVerifyRecordedGraph(context, fixture, graphRows)
            report.put("phase", "pipeline_setup"); persist()
            DagrEventPipeline(context.assets, DagrCheckpointSource(context.assets), reuseBuffers = true,
                residentStages = true, residentDescriptors = true, batchHeads = true,
                poolImageSampling = true, nativeBlockInput = true, nativeBlockBridge = true,
                deepPackedEpilogueLanes = 128).use { pipeline ->
                fun run(mode: GpuCandidateMode, observer: ((DagrEventStageOutput) -> Unit)? = null): DagrEventResult =
                    pipeline.run(window.positions, window.polarity, fixture.rgb,
                        detailedProfilingMode = false, detailedKernelProfilingMode = false,
                        fusedBlock1PrepareMode = false, fusedPoolTapPrepareMode = false,
                        graphFixedSpiralMode = mode.graphFixedSpiral,
                        block1Conv1LanesMode = if (mode.conv1Lanes == 128) 0 else mode.conv1Lanes,
                        block1Conv2LanesMode = if (mode.conv2Lanes == 128) 0 else mode.conv2Lanes,
                        vectorizedBlockValidationMode = mode.vectorizedBlockValidation,
                        block1StaticChannelsMode = mode.block1StaticChannels,
                        vectorizedPoolEventValidationMode = mode.vectorizedPoolEventValidation,
                        poolTapCacheMode = mode.poolTapCache, layer2ShaderMode = mode.layer2Mode,
                        residentPoolEventsMode = mode.residentPoolEvents, validatedPoolHandoffMode = mode.validatedPoolHandoff, nativeEventValidationMode = mode.nativeInputValidation, poolTapVectorizedMode = mode.poolTapVectorized, specializedBlock1PrepareMode = mode.block1SpecializedPrepare, poolArithmeticVectorizedMode = mode.poolArithmeticVectorized, deepPoolImageMode = mode.deepPoolImage, block1PixelCacheMode = mode.block1PixelCache,
                        observer = observer)
                val referenceStages = linkedMapOf<String, DagrEventStageOutput>()
                requireCool()
                val first = run(referenceMode) { stage ->
                    referenceStages[stage.stage] = stage.copy(values = stage.values.copyOf(),
                        positions = stage.positions.copyOf(), edges = stage.edges?.copyOf(),
                        clusterCounts = stage.clusterCounts?.copyOf())
                }
                val referenceHeads = first.heads.map { it.copy(cls = it.cls.copyOf(), reg = it.reg.copyOf(), obj = it.obj.copyOf()) }
                fun observed(label: String, stage: DagrEventStageOutput) {
                    val ref = referenceStages.getValue(stage.stage)
                    assertEquals("$label ${stage.stage} nodes", ref.nodeCount, stage.nodeCount)
                    assertEquals("$label ${stage.stage} channels", ref.channels, stage.channels)
                    assertEquals("$label ${stage.stage} edge count", ref.edgeCount, stage.edgeCount)
                    assertArrayEquals("$label ${stage.stage} exact ordered topology", ref.edges, stage.edges)
                    assertArrayEquals("$label ${stage.stage} cluster counts", ref.clusterCounts, stage.clusterCounts)
                    stageComparisons.put(JSONObject().put("arm", label).put("stage", stage.stage)
                        .put("values", gpuDifference(ref.values, stage.values, "$label ${stage.stage} values", stage.stage == "block1"))
                        .put("positions", gpuDifference(ref.positions, stage.positions, "$label ${stage.stage} positions", stage.stage == "block1")))
                }
                repeat(2) { repeat ->
                    requireCool()
                    val result = run(referenceMode) { observed("baseline_repeat_$repeat", it) }
                    headComparisons.put(JSONObject().put("arm", "baseline_repeat_$repeat")
                        .put("heads", gpuCompareHeads(referenceHeads, result.heads)))
                }
                val emptyRows = JSONArray(); report.put("emptyWindowChecks", emptyRows)
                for (mode in listOf(referenceMode) + candidates.map { candidateModes.getValue(it) }) {
                    requireCool()
                    val empty = pipeline.run(FloatArray(0), FloatArray(0), fixture.rgb,
                        detailedProfilingMode = false, detailedKernelProfilingMode = false,
                        fusedBlock1PrepareMode = false, fusedPoolTapPrepareMode = false,
                        graphFixedSpiralMode = mode.graphFixedSpiral,
                        block1Conv1LanesMode = if (mode.conv1Lanes == 128) 0 else mode.conv1Lanes,
                        block1Conv2LanesMode = if (mode.conv2Lanes == 128) 0 else mode.conv2Lanes,
                        vectorizedBlockValidationMode = mode.vectorizedBlockValidation,
                        block1StaticChannelsMode = mode.block1StaticChannels,
                        vectorizedPoolEventValidationMode = mode.vectorizedPoolEventValidation,
                        poolTapCacheMode = mode.poolTapCache, layer2ShaderMode = mode.layer2Mode,
                        residentPoolEventsMode = mode.residentPoolEvents, validatedPoolHandoffMode = mode.validatedPoolHandoff, nativeEventValidationMode = mode.nativeInputValidation, poolTapVectorizedMode = mode.poolTapVectorized, specializedBlock1PrepareMode = mode.block1SpecializedPrepare, poolArithmeticVectorizedMode = mode.poolArithmeticVectorized, deepPoolImageMode = mode.deepPoolImage, block1PixelCacheMode = mode.block1PixelCache)
                    for (head in empty.heads) for (values in listOf(head.cls, head.reg, head.obj))
                        assertTrue("Empty window has finite zero heads", values.all { it == 0f && it.isFinite() })
                    assertTrue("Empty window does not dispatch event stages", empty.timings.isEmpty())
                    emptyRows.put(mode.json().put("status", "passed"))
                }
                for (candidate in candidates) {
                    val mode = candidateModes.getValue(candidate)
                    requireCool()
                    val seen = linkedSetOf<String>()
                    val result = run(mode) { seen.add(it.stage); observed(candidate, it) }
                    assertEquals("All observed stages covered", referenceStages.keys, seen)
                    headComparisons.put(JSONObject().put("arm", candidate).put("heads", gpuCompareHeads(referenceHeads, result.heads)))
                    val batch = GpuBufferedBatch(includeBb = false)
                    val measuredRun: (Boolean) -> DagrEventResult = { on -> run(if (on) mode else referenceMode) }
                    report.put("phase", "buffered_block").put("activeCandidate", candidate); persist()
                    lateinit var rows: GpuBufferedRows
                    val inputUsageBefore = DagrImageNative.eventInputValidationCount()
                    val specializedUsageBefore = DagrImageNative.block1SpecializedCount()
                    val pixelCacheBefore = DagrImageNative.block1PixelCacheStats()
                    val usageBefore = LongArray(13)
                    gpuNative(DagrGraphNative.readFollowThroughUsage(usageBefore), "read candidate activation")
                    val foregroundBefore = foregroundState()
                    requireForeground(foregroundBefore)
                    try {
                        repeat(8) { requireCool(); measuredRun(it % 2 == 1); batch.warmCompletedRunCount++ }
                        batch.measure(power, measuredRun)
                    } catch (failure: Throwable) {
                        batch.failure = failure
                        throw failure
                    } finally {
                        val foregroundAfter = foregroundState()
                        val usageAfter = LongArray(13)
                        gpuNative(DagrGraphNative.readFollowThroughUsage(usageAfter), "read candidate activation")
                        batches.put(batch.metadata(candidate).put("block1StaticChannels", mode.block1StaticChannels)
                            .put("foregroundHarness", foreground)
                            .put("foregroundBefore", foregroundBefore).put("foregroundAfter", foregroundAfter)
                            .put("basePreset", basePreset)
                            .put("vectorizedPoolEventValidation", mode.vectorizedPoolEventValidation)
                            .put("candidateMode", mode.json()).put("referenceMode", referenceMode.json())
                            .put("actualUsageBefore", JSONArray(usageBefore)).put("actualUsageAfter", JSONArray(usageAfter))
                            .put("inputValidationUsageBefore",inputUsageBefore)
                            .put("inputValidationUsageAfter",DagrImageNative.eventInputValidationCount())
                            .put("specializedPrepareUsageBefore",specializedUsageBefore)
                            .put("specializedPrepareUsageAfter",DagrImageNative.block1SpecializedCount())
                            .put("pixelCacheBefore",JSONArray(pixelCacheBefore)).put("pixelCacheAfter",JSONArray(DagrImageNative.block1PixelCacheStats())))
                        report.put("completedRunCount", report.getInt("completedRunCount") + batch.completedRunCount)
                        rows = batch.appendRows(pairs, candidate, mode, referenceMode, kernel = false)
                        persist()
                        requireForeground(foregroundAfter)
                        if (foreground) check(foregroundBefore.getLong("lifecycleEpoch") == foregroundAfter.getLong("lifecycleEpoch")) {
                            "Foreground activity lifecycle changed during the measured block"
                        }
                    }
                    val pixelCacheAfter=DagrImageNative.block1PixelCacheStats()
                    val pixelDelta=LongArray(4) { pixelCacheAfter[it]-pixelCacheBefore[it] }
                    assertEquals(if(mode.block1PixelCache)24L else 0L,pixelDelta[0])
                    assertEquals(if(mode.block1PixelCache)24L*window.polarity.size else 0L,pixelDelta.drop(1).sum())
                    if(mode.block1PixelCache)assertTrue("Recorded cache must contain hits",pixelDelta[1]>0)
                    assertEquals("Actual specialized preparation entries", if(mode.block1SpecializedPrepare) 24L else 0L,
                        DagrImageNative.block1SpecializedCount()-specializedUsageBefore)
                    assertEquals("Actual native input validation entries", if(mode.nativeInputValidation) 24L else 0L,
                        DagrImageNative.eventInputValidationCount()-inputUsageBefore)
                    val expectedUsage = longArrayOf(if (mode.poolTapCache) 24 else 0,
                        if (mode.layer2Mode == 1) 24 else 0, if (mode.layer2Mode == 2) 24 else 0, if (mode.residentPoolEvents) 24 else 0, if (mode.layer2Mode == 3) 24 else 0, if (mode.validatedPoolHandoff) 24 else 0, if (mode.layer2Mode == 4) 24 else 0, if(mode.poolTapVectorized) 24 else 0, if(mode.layer2Mode == 5) 24 else 0, if(mode.layer2Mode == 6) 24 else 0, if(mode.poolArithmeticVectorized) 24 else 0, if(mode.layer2Mode==7) 24 else 0, if(mode.deepPoolImage) 72 else 0)
                    val actualUsage = LongArray(13)
                    gpuNative(DagrGraphNative.readFollowThroughUsage(actualUsage), "read candidate activation")
                    assertArrayEquals("Candidate must actually execute for four B warmups and twenty B samples",
                        expectedUsage, LongArray(13) { actualUsage[it] - usageBefore[it] })
                    batch.checkRetainedOwnership(referenceHeads, rows)
                    for (index in batch.results.indices) {
                        val actual = requireNotNull(batch.results[index])
                        val sample = rows.samples[index]
                        checkGpuCaller(batch, index, actual)
                        for (stage in actual.timings) {
                            checkGpuStageTimes(stage)
                            assertNull("CPU profiling OFF", stage.threadCpuNs)
                            assertNull("Pool profiling OFF", stage.poolProfile)
                            assertNull("Kernel profiling OFF", stage.kernelProfile)
                        }
                        val heads = JSONArray(); sample.put("heads", heads)
                        gpuCompareHeads(referenceHeads, actual.heads, heads)
                        sample.put("status", "passed")
                    }
                    rows.pairs.forEach { it.put("status", "passed") }
                    persist()
                }
            }
            report.put("phase", "complete").put("completed", true)
        } catch (failure: Throwable) {
            report.put("failure", failure.toString()).put("phase", "failed")
            throw failure
        } finally { persist() }
    }
}

/** Diagnostic only: hold actual recorded pool4 input fixed and repeat the ORIGINAL mean
 * pool. No layer2 candidate runs during this probe, no timings count as speed evidence. */
@RunWith(AndroidJUnit4::class)
class DagrRecordedPoolMeanProbeDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    @Test fun originalPool4RepeatedOnFixedRecordedInput() {
        val fixture = loadGpuFixture(context, "20260907_175621", 31_100_000L, 0L) { }
        val captured = linkedMapOf<String,DagrEventStageOutput>()
        DagrEventPipeline(context.assets, DagrCheckpointSource(context.assets), reuseBuffers = true,
            residentStages = true, residentDescriptors = true, batchHeads = true,
            poolImageSampling = true, nativeBlockInput = true, nativeBlockBridge = true).use { pipeline ->
            pipeline.run(fixture.window.positions, fixture.window.polarity, fixture.rgb,
                deepPackedEpilogueMode = 128, block1StaticChannelsMode = true, layer2ShaderMode = 0) { stage ->
                if (stage.stage in listOf("layer4","pool4")) captured[stage.stage] = stage.copy(
                    values = stage.values.copyOf(), positions = stage.positions.copyOf(),
                    edges = stage.edges?.copyOf(), clusterCounts = stage.clusterCounts?.copyOf())
            }
        }
        val source = captured.getValue("layer4"); val n = source.nodeCount
        val image = fixture.rgb.features[4]; val channels = source.channels + image.channels
        val input = FloatArray(n * channels)
        DagrImageNative.sampleAlignedInto(image.values,image.channels,image.height,image.width,
            source.positions,215,320,source.values,source.channels,input,channels,source.channels)
        val size = floatArrayOf(8f/56f,8f/40f,1f,1f)
        val end = floatArrayOf(.9999999f,.9999999f,.9999999f,0f)
        val dimensions = IntArray(4) { kotlin.math.floor((end[it]/size[it]).toDouble()).toInt()+1 }
        val strides = intArrayOf(1,0,0,0)
        for (d in 1..3) strides[d] = strides[d-1]*dimensions[d-1]
        val voxels = 1 + (0..3).sumOf { kotlin.math.floor((1f/size[it]).toDouble()).toInt()*strides[it] }
        val cap = minOf(n,voxels); val edgeCap = cap*(cap-1)
        val groups = (0 until n).groupBy { i -> (0..2).sumOf { d ->
            kotlin.math.floor((source.positions[3*i+d]/size[d]).toDouble()).toInt()*strides[d] } }
            .toSortedMap().values.toList()
        val rows = JSONArray(); val report = JSONObject().put("schemaVersion",1)
            .put("scope","Diagnostic original pool4 repeated on one immutable recorded input; no speed or candidate acceptance")
            .put("session",fixture.session).put("windowStartUs",fixture.window.startUs)
            .put("layer2Mode",0).put("nodes",n).put("channels",channels).put("rows",rows)
            .put("completed",false).put("plannedRuns",2000)
        val file = File(context.filesDir,"dagr-original-pool4-repeat-31100000.json")
        val power=context.getSystemService(PowerManager::class.java)
        var differentRuns=0;var maximum=0f;var baseline:FloatArray?=null
        gpuNative(DagrGraphNative.create(context.assets),"Create independent original pool")
        try {
            gpuNative(DagrGraphNative.configure(n,maxOf(16,n),1,215,320,channels,64,5),"Configure diagnostic graph")
            gpuNative(DagrGraphNative.uploadGraph(requireNotNull(source.edges),source.edgeCount,n),"Recorded graph")
            gpuNative(DagrGraphNative.configurePool(n,cap,channels,voxels,edgeCap),"Original mean pool")
            val counts=IntArray(cap);val out=FloatArray(cap*channels);val pos=FloatArray(cap*3)
            val edges=IntArray(2*edgeCap);val attr=FloatArray(3*edgeCap);val summary=IntArray(3)
            val cfg=intArrayOf(n,0,0,channels,voxels,strides[0],strides[1],strides[2],strides[3],1)
            val scales=size+floatArrayOf(1f/320,1f/215,.4f)
            repeat(2000) { iteration ->
                assertTrue("Natural thermal guard",power.currentThermalStatus<3)
                gpuNative(DagrGraphNative.runPool(input,source.positions,IntArray(n),null,cfg,scales,
                    null,counts,out,pos,edges,attr,summary),"Repeat original pool4")
                assertEquals(0,summary[2]);assertEquals(groups.size,summary[0])
                groups.forEachIndexed { i,g -> assertEquals("Recorded membership count",g.size,counts[i]) }
                val active=summary[0]*channels
                if (baseline==null) {
                    baseline=out.copyOf(active)
                    gpuDifference(captured.getValue("pool4").values,baseline!!,"Reconstructed pool4 same recorded input")
                }
                var first=-1;var changed=0;var localMax=0f
                for (i in 0 until active) if (out[i].toRawBits()!=baseline!![i].toRawBits()) {
                    if(first<0)first=i;changed++;localMax=maxOf(localMax,kotlin.math.abs(out[i]-baseline!![i]))
                }
                if(changed>0) {
                    differentRuns++;maximum=maxOf(maximum,localMax)
                    if(rows.length()<32) {
                        val members=groups[first/channels];val ch=first%channels
                        rows.put(JSONObject().put("run",iteration).put("changedValues",changed)
                            .put("maxAbs",localMax.toDouble()).put("firstIndex",first)
                            .put("baselineBits",baseline!![first].toRawBits()).put("actualBits",out[first].toRawBits())
                            .put("memberNodes",JSONArray(members)).put("memberValueBits",JSONArray(members.map { input[it*channels+ch].toRawBits() })))
                    }
                }
                report.put("completedRuns",iteration+1).put("differentRuns",differentRuns).put("maxAbs",maximum.toDouble())
                if(iteration%200==0) file.writeText(report.toString(2))
            }
            report.put("completed",true)
        } catch(failure:Throwable) { report.put("failure",failure.toString());throw failure }
        finally { DagrGraphNative.destroy();file.writeText(report.toString(2)) }
    }
}

private data class GpuRecordedFixture(val session: String, val window: DagrLiveWindow,
    val rgb: DagrRgbResult, val rgbIndex: Int, val savedRoi: String, val metadata: JSONObject)

private fun loadGpuFixture(context: android.content.Context, session: String, exactStart: Long?,
    offset: Long, phase: (String) -> Unit): GpuRecordedFixture {
    val folder = File(context.filesDir, "recordings/$session")
    val meta = JSONObject(File(folder, "meta.json").readText())
    val anchor = meta.getLong("event_ts_at_start_us")
    val saved = (SavedCommonRoiStore(context).load() as? SavedCommonRoiLoadResult.Loaded)?.profile
        ?: error("Saved user ROI required; do not substitute a smaller crop")
    val roi = DagrLiveRoi(CommonViewRoi(1, 1, saved.geometry.rgb.source, saved.geometry.event,
        saved.rgb, saved.event), saved.geometry.eventRotation)
    val builder = DagrLiveWindowBuilder(roiLookup = true).also { it.reset(1) }
    val decoder = Evt3Decoder(anchor)
    var selected: DagrLiveWindow? = null
    var decoded = 0L
    gpuNewRaw(folder).use { raw ->
        val input = ByteArray(16384); val xy = IntArray(150000); val ts = IntArray(150000)
        while (selected == null) {
            val n = raw.read(input)
            check(n > 0) { "Requested complete 50ms window unavailable for $session; exact=$exactStart offset=$offset rejected=${builder.rejectedWindows}" }
            val count = decoder.decode(input, n, xy, ts); decoded += count
            builder.offer(xy, ts, count, roi, System.nanoTime()) { window ->
                if (selected == null) {
                    if (exactStart != null) {
                        check(window.startUs <= exactStart) { "Exact window $exactStart absent or overflowed; next emitted=${window.startUs}" }
                        if (window.startUs == exactStart) selected = window
                    } else if (window.startUs >= anchor + offset) selected = window
                }
            }
        }
    }
    val window = requireNotNull(selected)
    assertEquals("Original window duration", 50_000L, window.endUs - window.startUs)
    assertTrue("No truncated node graph", window.polarity.size in 1..150000)
    if (exactStart != null) assertEquals("Requested exact window", exactStart, window.startUs)
    if (session == "20260907_175739" && exactStart == null && offset == 1_000_000L) {
        assertEquals("Existing clip2 identity", 91_656_000L, window.startUs)
        assertEquals("Existing clip2 node count", 89_858, window.polarity.size)
    }
    val index = JSONObject(File(folder, "rgb-timing-index.json").readText())
    val times = index.getJSONArray("pts_ms")
    val targetMs = (window.startUs + 25000 - anchor) / 1000.0 - index.getDouble("estimated_event_minus_rgb_ms")
    val rgbIndex = (0 until times.length()).lastOrNull { times.getDouble(it) <= targetMs }
        ?: error("No RGB frame precedes requested window")
    require(targetMs <= times.getDouble(times.length() - 1) + 100) { "Requested window exceeds RGB timing input" }
    val bytes = ByteArray(320 * 215 * 3); val chw = FloatArray(bytes.size)
    RandomAccessFile(File(folder, "rgb-timing-input.u8"), "r").use {
        assertEquals("Complete RGB timing input", times.length().toLong() * bytes.size, it.length())
        it.seek(rgbIndex.toLong() * bytes.size); it.readFully(bytes)
    }
    for (pixel in 0 until 320 * 215) for (channel in 0..2)
        chw[channel * 320 * 215 + pixel] = (bytes[3 * pixel + channel].toInt() and 255) / 255f
    phase("prepare_rgb")
    DagrQnnEnvironment.prepare(context)
    val modelRoot = File(context.filesDir, "dagr-rgb")
    val rgb = DagrRgbRunner(File(modelRoot, "dagr_rgb.onnx"), 1, DagrRgbBackend.QNN,
        qnn = DagrQnnOptions(strict = true, contextCache = File(modelRoot, "dagr_rgb_qnn_ctx_test.onnx"))).use { it.run(chw) }
    val receipt = JSONObject().put("recordingFolder", folder.absolutePath).put("anchorUs", anchor)
        .put("rawBytes", File(folder, "events.raw").length()).put("decodedEventsUntilSelection", decoded)
        .put("builderRejectedWindowsBeforeSelection", builder.rejectedWindows)
        .put("rgbTargetMs", targetMs).put("rgbPtsMs", times.getDouble(rgbIndex))
        .put("rgbTimingInputSha256", index.getString("input_sha256"))
        .put("rgbInputFormat", index.getString("format"))
        .put("spatialScope", "Preserved original fixed timing crop; not calibrated common-ROI or accuracy ground truth")
    return GpuRecordedFixture(session, window, rgb, rgbIndex, SavedCommonRoiCodec.encode(saved), receipt)
}

private fun gpuDifference(a: FloatArray, b: FloatArray, label: String, exact: Boolean = false): JSONObject {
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

private fun gpuCompareHeads(reference: List<DagrHeadScale>, actual: List<DagrHeadScale>, result: JSONArray = JSONArray()): JSONArray {
        assertEquals(reference.size, actual.size)
        reference.zip(actual).forEachIndexed { scale, (expected, output) ->
            assertEquals(expected.height, output.height)
            assertEquals(expected.width, output.width)
            assertEquals(expected.stride, output.stride)
            assertEquals(expected.classes, output.classes)
            result.put(JSONObject().put("scale", scale)
                .put("cls", gpuDifference(expected.cls, output.cls, "head $scale cls", exact = true))
                .put("reg", gpuDifference(expected.reg, output.reg, "head $scale reg", exact = true))
                .put("obj", gpuDifference(expected.obj, output.obj, "head $scale obj", exact = true)))
        }
        return result
    }

private fun gpuNewRaw(folder: File): RandomAccessFile =
        RandomAccessFile(File(folder, "events.raw"), "r").also { file ->
            while (file.readLine() != "% end") check(file.filePointer < 4096) { "Invalid RAW header" }
        }

/** Freeze each recorded layer output, then compare the sampled input and pooled output
 * separately. Debug readback and per-run comparisons change scheduling; no timing claims. */
@RunWith(AndroidJUnit4::class)
class DagrDeepPoolRecordedProbeDeviceTest {
    @Test fun separateRecordedSamplingFromPoolReduction() {
        val context=InstrumentationRegistry.getInstrumentation().targetContext
        val fixture=loadGpuFixture(context,"20260907_175621",13_750_000L,0L) { }
        val stages=linkedMapOf<String,DagrEventStageOutput>()
        DagrEventPipeline(context.assets,DagrCheckpointSource(context.assets),reuseBuffers=true,
            residentStages=true,residentDescriptors=true,batchHeads=true,poolImageSampling=true,
            nativeBlockInput=true,nativeBlockBridge=true).use { pipeline ->
            pipeline.run(fixture.window.positions,fixture.window.polarity,fixture.rgb,
                deepPackedEpilogueMode=128,block1StaticChannelsMode=true,layer2ShaderMode=0) { s ->
                if(s.stage in listOf("layer2","layer3","layer4","pool2","pool3","pool4"))
                    stages[s.stage]=s.copy(values=s.values.copyOf(),positions=s.positions.copyOf(),
                        edges=s.edges?.copyOf(),clusterCounts=s.clusterCounts?.copyOf())
            }
        }
        fun diff(a:FloatArray,b:FloatArray,count:Int):JSONObject {
            var first=-1;var changed=0;var maximum=0f
            for(i in 0 until count) {
                check(a[i].isFinite() && b[i].isFinite())
                if(a[i].toRawBits()!=b[i].toRawBits()) {
                    if(first<0)first=i
                    changed++;maximum=maxOf(maximum,abs(a[i]-b[i]))
                }
            }
            return JSONObject().put("elements",count).put("changedBits",changed).put("maxAbs",maximum.toDouble())
                .put("firstIndex",first).put("expectedBits",if(first<0)JSONObject.NULL else a[first].toRawBits())
                .put("actualBits",if(first<0)JSONObject.NULL else b[first].toRawBits())
        }
        val pools=JSONArray();val runsPerPool=2048
        val report=JSONObject().put("schemaVersion",1).put("runId",java.util.UUID.randomUUID().toString())
            .put("completed",false).put("session",fixture.session).put("windowStartUs",fixture.window.startUs)
            .put("sourceEventNodes",fixture.window.polarity.size).put("layer2Mode",0).put("pools",pools)
            .put("scope","Frozen recorded layer2-4 outputs; alternating original pool and GPU image+pool, debug sampled-input readback, per-run comparisons. Diagnostic only; not uninterrupted pipeline, performance or acceptance evidence.")
        val file=File(context.filesDir,"dagr-deep-pool-recorded-probe.json")
        val power=context.getSystemService(PowerManager::class.java)
        try {
            for(k in 2..4) {
                val source=stages.getValue("layer$k");val n=source.nodeCount
                val image=fixture.rgb.features[k];val channels=source.channels+image.channels
                val input=FloatArray(n*channels)
                DagrImageNative.sampleAlignedInto(image.values,image.channels,image.height,image.width,
                    source.positions,215,320,source.values,source.channels,input,channels,source.channels)
                val divisor=(1 shl (k-1)).toFloat();val size=floatArrayOf(divisor/56f,divisor/40f,1f,1f)
                val end=floatArrayOf(.9999999f,.9999999f,.9999999f,0f)
                val dimensions=IntArray(4) { kotlin.math.floor((end[it]/size[it]).toDouble()).toInt()+1 }
                val strides=intArrayOf(1,0,0,0)
                for(d in 1..3)strides[d]=strides[d-1]*dimensions[d-1]
                val voxels=1+(0..3).sumOf { kotlin.math.floor((1f/size[it]).toDouble()).toInt()*strides[it] }
                val cap=minOf(n,voxels);val edgeCap=cap*(cap-1)
                val groups=(0 until n).groupBy { i -> (0..2).sumOf { d ->
                    kotlin.math.floor((source.positions[3*i+d]/size[d]).toDouble()).toInt()*strides[d] } }
                    .toSortedMap().values.toList()
                val rows=JSONArray();val countsByArm=IntArray(2);val featureChangedByArm=IntArray(2)
                val positionChangedByArm=IntArray(2);var sampledChangedRuns=0
                val pool=JSONObject().put("pool",k).put("nodes",n).put("channels",channels)
                    .put("mean",k==4).put("plannedRuns",runsPerPool).put("rows",rows)
                pools.put(pool)
                gpuNative(DagrGraphNative.create(context.assets),"Create independent pool")
                try {
                    gpuNative(DagrGraphNative.configure(n,maxOf(16,n),1,215,320,channels,64,5),"Configure graph")
                    gpuNative(DagrGraphNative.uploadGraph(requireNotNull(source.edges),source.edgeCount,n),"Frozen graph")
                    gpuNative(DagrGraphNative.configurePool(n,cap,channels,voxels,edgeCap),"Configure pool")
                    gpuNative(DagrGraphNative.configurePoolImage(source.channels,image.channels,image.height,image.width,215,320),"Configure sampling")
                    val counts=IntArray(cap);val out=FloatArray(cap*channels);val pos=FloatArray(cap*3)
                    val edges=IntArray(2*edgeCap);val attr=FloatArray(3*edgeCap);val summary=IntArray(3)
                    val sampled=FloatArray(input.size);val zeros=IntArray(n)
                    val cfg=intArrayOf(n,0,0,channels,voxels,strides[0],strides[1],strides[2],strides[3],if(k==4)1 else 0)
                    val scales=size+floatArrayOf(1f/320,1f/215,if(k==2).1f else if(k==3).2f else .4f)
                    var baseX:FloatArray?=null;var basePos:FloatArray?=null;var baseEdges:IntArray?=null
                    repeat(runsPerPool) { iteration ->
                        assertTrue("Natural thermal guard",power.currentThermalStatus<3)
                        val gpu=iteration%2==1;val arm=if(gpu)1 else 0
                        if(gpu)gpuNative(DagrGraphNative.runPoolWithImage(source.values,image.values,source.positions,zeros,
                            null,cfg,scales,null,counts,out,pos,edges,attr,summary,sampled),"Sample and pool")
                        else gpuNative(DagrGraphNative.runPool(input,source.positions,zeros,null,cfg,scales,
                            null,counts,out,pos,edges,attr,summary),"Original pool")
                        assertEquals(0,summary[2]);assertEquals(groups.size,summary[0])
                        groups.forEachIndexed { i,g -> assertEquals(g.size,counts[i]) }
                        if(baseX==null) {
                            baseX=out.copyOf(summary[0]*channels);basePos=pos.copyOf(summary[0]*3)
                            baseEdges=edges.copyOf(summary[1]*2)
                            pool.put("initialVsCaptured",diff(stages.getValue("pool$k").values,baseX!!,baseX!!.size))
                        }
                        assertArrayEquals(baseEdges,edges.copyOf(summary[1]*2))
                        val featureDiff=diff(baseX!!,out,baseX!!.size)
                        val positionDiff=diff(basePos!!,pos,basePos!!.size)
                        val sampleDiff=if(gpu)diff(input,sampled,input.size)else null
                        if(gpu) {
                            val stats=DagrGraphNative.poolImageStats()
                            assertEquals(1L,stats[2]);assertEquals(0L,stats[3])
                            if(sampleDiff!!.getInt("changedBits")>0)sampledChangedRuns++
                        }
                        countsByArm[arm]++
                        if(featureDiff.getInt("changedBits")>0)featureChangedByArm[arm]++
                        if(positionDiff.getInt("changedBits")>0)positionChangedByArm[arm]++
                        if((featureDiff.getInt("changedBits")>0 || (sampleDiff?.getInt("changedBits")?:0)>0) && rows.length()<32) {
                            val row=JSONObject().put("iteration",iteration).put("gpu",gpu).put("feature",featureDiff)
                                .put("positions",positionDiff).put("sampledInput",sampleDiff?:JSONObject.NULL)
                            val first=featureDiff.getInt("firstIndex")
                            if(first>=0) {
                                val members=groups[first/channels];val ch=first%channels
                                row.put("memberNodes",JSONArray(members))
                                    .put("memberValueBits",JSONArray(members.map { input[it*channels+ch].toRawBits() }))
                            }
                            rows.put(row)
                        }
                        pool.put("completedRuns",iteration+1).put("runsByArm",JSONArray(countsByArm))
                            .put("featureChangedRunsByArm",JSONArray(featureChangedByArm))
                            .put("positionChangedRunsByArm",JSONArray(positionChangedByArm))
                            .put("sampledInputChangedRuns",sampledChangedRuns)
                        if(iteration%256==0)file.writeText(report.toString(2))
                    }
                    pool.put("completed",true)
                } finally { DagrGraphNative.destroy() }
            }
            report.put("completed",true)
        } catch(failure:Throwable) { report.put("failure",failure.toString());throw failure }
        finally { file.writeText(report.toString(2)) }
    }
}

private const val GPU_CPU_BOUNDARY_NS = 100_000L

private val GPU_KERNEL_STAGES = listOf("block1", "layer2", "layer3", "layer4", "layer5")

private data class GpuBufferedRows(val samples: Array<JSONObject>, val pairs: List<JSONObject>)

/** Allocated before warmup. The successful loop only reads clocks/thermal,
 * stores primitive values and retains independently owned pipeline results. */
private class GpuBufferedBatch(includeBb: Boolean) {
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
    fun appendRows(output: JSONArray, candidate: String, mode: GpuCandidateMode,
        referenceMode: GpuCandidateMode, kernel: Boolean): GpuBufferedRows {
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
                val actualMode = if (enabled[slot]) mode else referenceMode
                // One serializer for batch metadata and every sample prevents a newly
                // added candidate from silently disappearing from per-sample masks.
                val modeFields = actualMode.json()
                val modeKeys = modeFields.keys()
                while (modeKeys.hasNext()) {
                    val key = modeKeys.next()
                    sample.put(key, modeFields.get(key))
                }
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
        return GpuBufferedRows(samples, pairs)
    }

    fun checkRetainedOwnership(reference: List<DagrHeadScale>, rows: GpuBufferedRows) {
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

private fun checkGpuCaller(batch: GpuBufferedBatch, index: Int, result: DagrEventResult) {
    val wall = batch.wallEndNs[index] - batch.wallBeginNs[index]
    val cpu = batch.cpuEndNs[index] - batch.cpuBeginNs[index]
    assertTrue("Caller CPU interval", cpu >= 0 && cpu <= wall + GPU_CPU_BOUNDARY_NS)
    assertTrue("Caller contains pipeline", result.wallNs >= 0 && wall >= result.wallNs)
    assertTrue("Natural thermal before", batch.thermalBefore[index] in 0 until PowerManager.THERMAL_STATUS_SEVERE)
    assertTrue("Natural thermal after", batch.thermalAfter[index] in 0 until PowerManager.THERMAL_STATUS_SEVERE)
    assertEquals("No observer in timing block", 0L, result.observerNs)
}

private fun checkGpuStageTimes(stage: DagrEventTiming) {
    listOf(stage.wallNs, stage.engineWallNs, stage.prepareNs, stage.dispatchWallNs, stage.gpuNs, stage.readbackNs)
        .forEach { assertTrue("Nonnegative stage timing", it >= 0) }
}





private data class GpuGraphSnapshot(val edges: IntArray, val counts: IntArray)

private fun gpuNative(ok: Boolean, label: String) =
    assertTrue("$label: ${DagrGraphNative.lastError()}", ok)

private fun gpuIntSha256(values: IntArray): String {
    val digest = java.security.MessageDigest.getInstance("SHA-256")
    val buffer = java.nio.ByteBuffer.allocate(4096).order(java.nio.ByteOrder.LITTLE_ENDIAN)
    for (value in values) {
        if (buffer.remaining() < 4) { digest.update(buffer.array(), 0, buffer.position()); buffer.clear() }
        buffer.putInt(value)
    }
    if (buffer.position() > 0) digest.update(buffer.array(), 0, buffer.position())
    return digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) }
}

private fun gpuBuildGraphSnapshot(pos: IntArray, nodes: Int, radius: Int, delta: Int, fixed: Boolean): GpuGraphSnapshot {
    gpuNative(DagrGraphNative.setBlock1GpuCandidates(fixed, 0, 0), "Graph candidate mode")
    gpuNative(DagrGraphNative.buildGraph(pos, nodes, radius, delta), "Build graph")
    // Deliberately poison Java output first: the diagnostic copy must fill every active slot.
    val edges = IntArray(2 * nodes * 16) { Int.MIN_VALUE }
    val counts = IntArray(nodes) { Int.MIN_VALUE }
    gpuNative(DagrGraphNative.copyGraphRaw(nodes, edges, counts), "Copy full active ordered graph")
    return GpuGraphSnapshot(edges, counts)
}

private fun gpuCheckGraphStructure(label: String, graph: GpuGraphSnapshot, nodes: Int) {
    val stride = nodes * 16
    assertEquals("$label full active edge rows", 2 * stride, graph.edges.size)
    assertEquals("$label count length", nodes, graph.counts.size)
    for (dst in 0 until nodes) {
        val count = graph.counts[dst]
        assertTrue("$label node $dst neighbor cap", count in 1..16)
        for (slot in 0 until 16) {
            val offset = dst * 16 + slot
            val src = graph.edges[offset]
            val actualDst = graph.edges[stride + offset]
            if (slot < count) {
                assertEquals("$label destination node $dst slot $slot", dst, actualDst)
                if (slot == 0) assertEquals("$label self first node $dst", dst, src)
                else assertTrue("$label insertion-index causality node $dst slot $slot src=$src", src in 0 until dst)
            } else {
                assertEquals("$label source sentinel $offset", -1, src)
                assertEquals("$label destination sentinel $offset", -1, actualDst)
            }
        }
    }
}

private fun gpuCheckGraphPair(name: String, pos: IntArray, rows: JSONArray, capacity: Int = pos.size / 3,
    radius: Int = 4, delta: Int = 10000, goldenEdges: IntArray? = null) {
    val nodes = pos.size / 3
    require(nodes > 0 && pos.size == nodes * 3 && capacity >= nodes)
    val row = JSONObject().put("case", name).put("nodes", nodes).put("capacity", capacity)
        .put("radius", radius).put("deltaTus", delta).put("inputPositionSha256", gpuIntSha256(pos))
        .put("status", "running")
    rows.put(row)
    gpuNative(DagrGraphNative.configure(capacity, 16, 128, 215, 320, 1, 1, 5), "Graph configure")
    val baseline = gpuBuildGraphSnapshot(pos, nodes, radius, delta, false)
    val candidate = gpuBuildGraphSnapshot(pos, nodes, radius, delta, true)
    val restored = gpuBuildGraphSnapshot(pos, nodes, radius, delta, false)
    for ((label, graph) in listOf("A" to baseline, "B" to candidate, "A_restored" to restored)) {
        row.put(label, JSONObject().put("edgesSha256", gpuIntSha256(graph.edges))
            .put("countsSha256", gpuIntSha256(graph.counts))
            .put("edgeSlots", graph.edges.size).put("countElements", graph.counts.size)
            .put("edgeCount", graph.counts.sum()))
        gpuCheckGraphStructure("$name $label", graph, nodes)
    }
    val mismatch = baseline.edges.indices.firstOrNull { baseline.edges[it] != candidate.edges[it] }
    if (mismatch != null) row.put("firstEdgeMismatch", JSONObject().put("index", mismatch)
        .put("A", baseline.edges[mismatch]).put("B", candidate.edges[mismatch]))
    assertArrayEquals("$name full edge sequence including unused slots", baseline.edges, candidate.edges)
    assertArrayEquals("$name all neighbor counts", baseline.counts, candidate.counts)
    assertArrayEquals("$name mode restore edges", baseline.edges, restored.edges)
    assertArrayEquals("$name mode restore counts", baseline.counts, restored.counts)
    if (goldenEdges != null) {
        val count = baseline.counts.sum()
        assertEquals("Golden exact edge multiplicity", goldenEdges.size / 2, count)
        val compact = IntArray(2 * count)
        var cursor = 0
        for (dst in 0 until nodes) for (slot in 0 until baseline.counts[dst]) {
            compact[cursor] = baseline.edges[dst * 16 + slot]
            compact[count + cursor] = dst
            cursor++
        }
        assertArrayEquals("Independently exported golden ordered edges", goldenEdges, compact)
        row.put("goldenEdgeSequence", "passed")
    }
    row.put("fullEdgesExact", true).put("allCountsExact", true).put("status", "passed")
}

private fun gpuVerifyRecordedGraph(context: android.content.Context, fixture: GpuRecordedFixture, rows: JSONArray) {
    val pos = fixture.window.positions
    val quantized = IntArray(pos.size)
    for (node in fixture.window.polarity.indices) {
        quantized[3 * node] = (pos[3 * node] * 320 + 1e-3f).toInt()
        quantized[3 * node + 1] = (pos[3 * node + 1] * 215 + 1e-3f).toInt()
        quantized[3 * node + 2] = (pos[3 * node + 2] * 1_000_000 + 1e-3f).toInt()
    }
    gpuNative(DagrGraphNative.create(context.assets), "Create graph verification engine")
    try {
        gpuCheckGraphPair("recorded_${fixture.session}_${fixture.window.startUs}", quantized, rows)
    } finally { DagrGraphNative.destroy() }
}

/** Correctness-only native graph and finite-check contracts. No timed measurements,
 * no phone state changes, no synthetic accuracy/realtime claims. */
@RunWith(AndroidJUnit4::class)
class DagrGpuGraphOptimizationDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun graphCandidateExactEdgesBoundariesAndLifetime() {
        val file = File(context.filesDir, "dagr-gpu-graph-correctness.json")
        val rows = JSONArray()
        val report = JSONObject().put("schemaVersion", 1).put("benchmarkKind", "gpu_graph_correctness")
            .put("runId", java.util.UUID.randomUUID().toString()).put("completed", false)
            .put("phase", "setup").put("cases", rows)
        fun save() = file.writeText(report.toString(2))
        save()
        var created = false
        val power = context.getSystemService(PowerManager::class.java)
        try {
            gpuNative(DagrGraphNative.create(context.assets), "Create graph test"); created = true
            val flags = IntArray(3)
            gpuNative(DagrGraphNative.readBlock1GpuCandidates(flags), "Read default flags")
            assertArrayEquals("Fresh engine defaults OFF", intArrayOf(0, 0, 0), flags)
            gpuNative(DagrGraphNative.setBlock1GpuCandidates(true, 64, 0), "Set cross-slot candidates")
            gpuNative(DagrGraphNative.selectSlot(73), "New slot")
            gpuNative(DagrGraphNative.configure(257, 16, 128, 215, 320, 1, 1, 5), "Configure candidate slot")
            gpuNative(DagrGraphNative.readBlock1GpuCandidates(flags), "Read preserved flags")
            assertArrayEquals("Flags engine-wide across slot/configure", intArrayOf(1, 64, 0), flags)
            for ((c1, c2) in listOf(-1 to 0, 128 to 0, 0 to -1, 0 to 128)) {
                assertFalse("Invalid lane widths reject", DagrGraphNative.setBlock1GpuCandidates(false, c1, c2))
                gpuNative(DagrGraphNative.readBlock1GpuCandidates(flags), "Read flags after rejected width")
                assertArrayEquals("Rejected width leaves all flags unchanged", intArrayOf(1, 64, 0), flags)
            }
            val shortFlags = intArrayOf(71, 72)
            assertFalse("Short mode receipt rejects", DagrGraphNative.readBlock1GpuCandidates(shortFlags))
            assertArrayEquals("Rejected short receipt unchanged", intArrayOf(71, 72), shortFlags)
            val paddedFlags = intArrayOf(71, 72, 73, 74, 75)
            gpuNative(DagrGraphNative.readBlock1GpuCandidates(paddedFlags), "Read padded flags")
            assertArrayEquals("Mode receipt preserves padding", intArrayOf(1, 64, 0, 74, 75), paddedFlags)
            gpuNative(DagrGraphNative.selectSlot(0), "Return slot")
            gpuNative(DagrGraphNative.setBlock1GpuCandidates(false, 0, 0), "Reset candidates")
            gpuNative(DagrGraphNative.configure(257, 16, 128, 215, 320, 1, 1, 5), "Configure zero-input test")
            var emptyError: String? = null
            for (fixed in listOf(false, true)) {
                gpuNative(DagrGraphNative.setBlock1GpuCandidates(fixed, 0, 0), "Empty mode")
                assertFalse("Native zero graph must reject without dispatch", DagrGraphNative.buildGraph(IntArray(0), 0, 4, 10000))
                val error = DagrGraphNative.lastError()
                assertTrue("Zero rejection diagnostic", error.isNotEmpty())
                if (emptyError == null) emptyError = error else assertEquals("Same empty error", emptyError, error)
                rows.put(JSONObject().put("case", "empty_rejected").put("fixedSpiral", fixed)
                    .put("error", error).put("status", "passed"))
            }
            gpuCheckGraphPair("after_empty_recovery", intArrayOf(0, 0, 0), rows, capacity = 257)
            // Independent desktop edge sequence, rather than only agreement between two shaders.
            val golden = DagrGolden("golden_block1_small")
            assertEquals(320, golden.manifest.getInt("width")); assertEquals(215, golden.manifest.getInt("height"))
            val norm = golden.floats("00_pos")
            val pos = IntArray(norm.size)
            for (node in 0 until norm.size / 3) {
                pos[3 * node] = (norm[3 * node] * 320 + 1e-3f).toInt()
                pos[3 * node + 1] = (norm[3 * node + 1] * 215 + 1e-3f).toInt()
                pos[3 * node + 2] = (norm[3 * node + 2] * 1_000_000 + 1e-3f).toInt()
            }
            gpuCheckGraphPair("independent_small_golden", pos, rows, goldenEdges = golden.ints("01_edge_index"))
            for (n in intArrayOf(1, 5, 63, 64, 65, 127, 128, 129, 257)) {
                assertTrue("Natural thermal guard", power.currentThermalStatus < 3)
                // Exact boundary pixels, repeated timestamps and partial final 64-lane groups.
                val corners = intArrayOf(0, 0, 319, 0, 0, 214, 319, 214, 4, 4, 315, 210)
                val input = IntArray(n * 3)
                for (i in 0 until n) {
                    input[3 * i] = corners[(i % 6) * 2]
                    input[3 * i + 1] = corners[(i % 6) * 2 + 1]
                    input[3 * i + 2] = (i / 6) * 1000
                }
                gpuCheckGraphPair("tail_boundary_$n", input, rows, capacity = 300)
                save()
            }
            val timed = intArrayOf(
                10,10,0, 10,10,0, 14,10,0, 15,10,0, 10,14,1, 10,15,1,
                10,10,9999, 10,10,10000, 10,10,10001, 10,10,20001,
            )
            gpuCheckGraphPair("spatial_radius_and_delta_t_boundaries", timed, rows)
            val queue = IntArray(300 * 3) { i -> when(i % 3) { 0 -> 100; 1 -> 100; else -> 0 } }
            gpuCheckGraphPair("queue_overflow_300_same_pixel_equal_timestamp", queue, rows)
            for (radius in intArrayOf(0, 3, 5))
                gpuCheckGraphPair("non4_radius_legacy_fallback_$radius", timed, rows, radius = radius)
            assertTrue("Natural thermal guard", power.currentThermalStatus < 3)
            val large = IntArray(150000 * 3)
            for (i in 0 until 150000) {
                large[3 * i] = (i * 73) % 320
                large[3 * i + 1] = ((i / 320) * 37 + i / 3) % 215
                large[3 * i + 2] = i / 4
            }
            gpuCheckGraphPair("high_load_150000", large, rows)
            gpuCheckGraphPair("capacity_shrink_after_150000", timed, rows, capacity = 150000)
            for (fixed in listOf(false, true)) {
                gpuNative(DagrGraphNative.setBlock1GpuCandidates(fixed, 0, 0), "Invalid-position mode")
                for ((axis, value) in listOf(0 to -1, 0 to 320, 1 to -1, 1 to 215)) {
                    val bad = intArrayOf(0, 0, 0); bad[axis] = value
                    assertFalse("Out-of-FOV rejects", DagrGraphNative.buildGraph(bad, 1, 4, 10000))
                    rows.put(JSONObject().put("case", "invalid_position_rejected").put("fixedSpiral", fixed)
                        .put("axis", axis).put("value", value).put("error", DagrGraphNative.lastError()).put("status", "passed"))
                }
            }
            gpuCheckGraphPair("after_invalid_position_recovery", intArrayOf(319,214,10000), rows)
            gpuNative(DagrGraphNative.setBlock1GpuCandidates(true, 64, 64), "Before destroy flags")
            DagrGraphNative.destroy(); created = false
            gpuNative(DagrGraphNative.create(context.assets), "Recreate graph engine"); created = true
            gpuNative(DagrGraphNative.readBlock1GpuCandidates(flags), "Read recreated defaults")
            assertArrayEquals("Destroy/create clears candidates", intArrayOf(0, 0, 0), flags)
            report.put("defaultAndLifetimeChecks", "passed").put("completed", true).put("phase", "complete")
        } catch (failure: Throwable) {
            report.put("failure", failure.toString()).put("phase", "failed")
            throw failure
        } finally { if (created) DagrGraphNative.destroy(); save() }
    }

    @Test fun finiteCheckCoversEveryLaneTailAndInvalidArguments() {
        val file = File(context.filesDir, "dagr-gpu-finite-correctness.json")
        val rows = JSONArray()
        val report = JSONObject().put("schemaVersion", 1).put("runId", java.util.UUID.randomUUID().toString())
            .put("benchmarkKind", "block1_finite_correctness").put("completed", false).put("cases", rows)
            .put("supportedAbis", JSONArray(android.os.Build.SUPPORTED_ABIS.toList()))
            .put("processIs64Bit", android.os.Process.is64Bit())
        fun save() = file.writeText(report.toString(2))
        save()
        try {
            assertTrue("Exercise actual ARM64 NEON path", android.os.Process.is64Bit() &&
                android.os.Build.SUPPORTED_ABIS.contains("arm64-v8a"))
            fun check(label: String, values: FloatArray, offset: Int, count: Int, expected: Int) {
                val row = JSONObject().put("case", label).put("length", values.size).put("offset", offset)
                    .put("count", count).put("expected", expected).put("status", "running")
                rows.put(row)
                val scalar = DagrGraphNative.blockOutputFiniteCheckForTest(values, offset, count, false)
                val vector = DagrGraphNative.blockOutputFiniteCheckForTest(values, offset, count, true)
                row.put("scalar", scalar).put("vectorized", vector).put("lastError", DagrGraphNative.lastError())
                assertEquals("$label scalar contract", expected, scalar)
                assertEquals("$label vectorized contract", expected, vector)
                row.put("status", "passed")
            }
            val finite = floatArrayOf(0f, -0f, Float.MAX_VALUE, -Float.MAX_VALUE,
                Float.MIN_VALUE, -Float.MIN_VALUE, 1f, -1f)
            for (count in 0..17) {
                val values = FloatArray(count + 4) { Float.NaN }
                for (i in 0 until count) values[i + 1] = finite[i % finite.size]
                check("finite_dirty_padding_$count", values, 1, count, 1)
                for (bad in floatArrayOf(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)) {
                    for (index in 0 until count) {
                        val restore = values[index + 1]
                        values[index + 1] = bad
                        check("nonfinite_every_lane_tail_count_${count}_index_${index}_bits_${bad.toRawBits()}", values, 1, count, 0)
                        values[index + 1] = restore
                    }
                }
            }
            check("empty_array", FloatArray(0), 0, 0, 1)
            check("empty_end_offset_dirty_padding", floatArrayOf(Float.NaN), 1, 0, 1)
            for ((offset, count) in listOf(-1 to 0, 0 to -1, 2 to 0, 1 to 1, Int.MAX_VALUE to 1, 0 to Int.MAX_VALUE))
                check("invalid_offset_${offset}_count_$count", floatArrayOf(0f), offset, count, -1)
            report.put("completed", true).put("phase", "complete")
        } catch (failure: Throwable) {
            report.put("failure", failure.toString()).put("phase", "failed")
            throw failure
        } finally { save() }
    }

    @Test fun fusedBlock1Independent64LanesOverwritePoisonAndPreserveTails() {
        val file = File(context.filesDir, "dagr-gpu-block1-poisoned-correctness.json")
        val rows = JSONArray()
        val report = JSONObject().put("schemaVersion", 1).put("benchmarkKind", "block1_poisoned_correctness")
            .put("runId", java.util.UUID.randomUUID().toString()).put("completed", false)
            .put("phase", "loading_goldens").put("cases", rows)
            .put("scope", "Correctness only. Every reference and candidate run follows native poisonOutputs, which fills block intermediates/output/readback with NaN. Test checks every active output bit plus 31 untouched Java output-capacity floats. GPU allocation padding beyond active N is not exposed by these APIs. No poisoned operation is timed.")
        fun save() = file.writeText(report.toString(2))
        save()
        var created = false
        try {
            val weights = DagrCheckpointSource(context.assets)
            val spline = weights.floats("golden_block1", "W_spline")
            val root = weights.floats("golden_block1", "W_root")
            val lut = weights.floats("lut_layer1", "LUT_layer1")
            val lut2 = weights.floats("block1_params", "LUT_conv2")
            val root2 = weights.floats("block1_params", "R_conv2")
            val skip = weights.floats("block1_params", "W_skip_lin")
            val bn1 = weights.floats("block1_params", "BN1")
            val bn2 = weights.floats("block1_params", "BN2")
            val bnSkip = weights.floats("block1_params", "BN_skip")
            val power = context.getSystemService(PowerManager::class.java)
            gpuNative(DagrGraphNative.create(context.assets), "Create poisoned block engine"); created = true
            gpuNative(DagrGraphNative.setDetailedPoolProfiling(false), "Pool profiling OFF")
            gpuNative(DagrGraphNative.setDetailedKernelProfiling(false), "Kernel profiling OFF")
            gpuNative(DagrGraphNative.setBlockOutputFiniteCheckMode(false), "Original finite validation")
            for (bundle in listOf("golden_block1_small", "golden_block1")) {
                val golden = DagrGolden(bundle)
                val fullNodes = golden.shape("00_x_in")[0]
                assertEquals("Block1 input channels", 19, golden.shape("00_x_in")[1])
                val allInput = golden.floats("00_x_in")
                val allPos = golden.floats("00_pos")
                assertEquals("Full position shape", fullNodes * 3, allPos.size)
                val layer = DagrGolden(if (bundle == "golden_block1_small") "golden_block1_full" else "golden_block1_layer")
                assertEquals("Matching full-layer reference rows", fullNodes, layer.shape("17_block_out")[0])
                val fullExpected = layer.floats("17_block_out")
                val sizes = if (bundle == "golden_block1_small") listOf(5, 63, 65, fullNodes).distinct()
                    else listOf(fullNodes)
                for (nodes in sizes) {
                    assertTrue("Natural thermal guard", power.currentThermalStatus < 3)
                    val input = allInput.copyOf(nodes * 19)
                    val pos = allPos.copyOf(nodes * 3)
                    val ints = IntArray(nodes * 3)
                    for (i in 0 until nodes) {
                        ints[3 * i] = (pos[3 * i] * 320 + 1e-3f).toInt()
                        ints[3 * i + 1] = (pos[3 * i + 1] * 215 + 1e-3f).toInt()
                        ints[3 * i + 2] = (pos[3 * i + 2] * 1_000_000 + 1e-3f).toInt()
                    }
                    // Non-multiple capacity forces active-N dispatch guards, even for full inputs.
                    val capacity = minOf(150000, maxOf(nodes + 17, nodes))
                    gpuNative(DagrGraphNative.configure(capacity, 16, 128, 215, 320, 19, 16, 5), "Poisoned block configure")
                    gpuNative(DagrGraphNative.uploadWeights(spline, root), "Poisoned block weights")
                    gpuNative(DagrGraphNative.uploadOffsetLut(lut, 4), "Poisoned block LUT1")
                    gpuNative(DagrGraphNative.uploadBlock1Params(lut2, root2, skip, bn1, bn2, bnSkip,
                        4, 16, 16, 1e-5f), "Poisoned block parameters")
                    val packed = java.nio.ByteBuffer.allocateDirect((input.size + 31) * 4).order(java.nio.ByteOrder.nativeOrder())
                    val packedInts = java.nio.ByteBuffer.allocateDirect((ints.size + 31) * 4).order(java.nio.ByteOrder.nativeOrder())
                    val inputWords = packed.asIntBuffer(); val posWords = packedInts.asIntBuffer()
                    for (i in 0 until inputWords.capacity()) inputWords.put(i, 0x7fc11223)
                    for (i in input.indices) inputWords.put(i, input[i].toRawBits())
                    for (i in 0 until posWords.capacity()) posWords.put(i, -12345)
                    for (i in ints.indices) posWords.put(i, ints[i])
                    val row = JSONObject().put("bundle", bundle).put("nodes", nodes).put("capacity", capacity)
                        .put("inputShapeFullNodes", fullNodes).put("status", "running").put("runs", JSONArray())
                    rows.put(row)
                    var reference: FloatArray? = null
                    val modes = listOf(GPU_REFERENCE_MODE, GPU_CANDIDATES.getValue("conv1_64"),
                        GPU_CANDIDATES.getValue("conv2_64"), GPU_CANDIDATES.getValue("block1_static_channels"))
                    for (mode in modes) for (directResident in listOf(false, true)) {
                        assertTrue("Natural thermal guard", power.currentThermalStatus < 3)
                        val output = FloatArray(nodes * 16 + 31) { Float.fromBits(0x7fc11223) }
                        val runRow = mode.json().put("directResident", directResident).put("nativePoisoned", false)
                            .put("status", "running")
                        row.getJSONArray("runs").put(runRow)
                        gpuNative(DagrGraphNative.setBlock1GpuCandidates(false,
                            if (mode.conv1Lanes == 128) 0 else 64,
                            if (mode.conv2Lanes == 128) 0 else 64), "Select independent lane candidate")
                        gpuNative(DagrGraphNative.setBlock1StaticChannels(mode.block1StaticChannels),
                            "Select static channel candidate independently")
                        gpuNative(DagrGraphNative.poisonOutputs(), "Poison all native intermediates/output/readback")
                        runRow.put("nativePoisoned", true)
                        if (directResident) {
                            gpuNative(DagrGraphNative.runBlock1Direct(packedInts, packed, pos, nodes,
                                null, true), "Poisoned direct resident fused block")
                            gpuNative(DagrGraphNative.copyResidentBlock1(nodes, output), "Read poisoned resident output")
                        } else {
                            gpuNative(DagrGraphNative.runBlock1(ints, input, pos, nodes, 4, 10000,
                                320f, 215f, 4, output, 128, true), "Poisoned fused block")
                        }
                        val actual = output.copyOf(nodes * 16)
                        runRow.put("activeOutputBitsSha256", gpuIntSha256(IntArray(actual.size) { actual[it].toRawBits() }))
                            .put("finiteActiveElements", actual.count { it.isFinite() })
                        assertTrue("Every active output overwritten with finite value", actual.all { it.isFinite() })
                        for (i in actual.size until output.size)
                            assertEquals("JNI output capacity tail $i", 0x7fc11223, output[i].toRawBits())
                        for (i in input.indices) assertEquals("Direct packed input immutable $i", input[i].toRawBits(), inputWords.get(i))
                        for (i in input.size until inputWords.capacity()) assertEquals("Direct input tail $i", 0x7fc11223, inputWords.get(i))
                        for (i in ints.indices) assertEquals("Direct positions immutable $i", ints[i], posWords.get(i))
                        for (i in ints.size until posWords.capacity()) assertEquals("Direct position tail $i", -12345, posWords.get(i))
                        if (reference == null) {
                            reference = actual
                            // Only the complete shape is compared with its independent full-layer golden.
                            // Prefixes are rebuilt graphs; no induced-prefix claim across bounded queues.
                            if (nodes == fullNodes) runRow.put("desktopGolden",
                                gpuDifference(fullExpected, actual, "$bundle full layer vs desktop"))
                        } else runRow.put("reference128", gpuDifference(reference!!, actual,
                            "$bundle N=$nodes lanes=${mode.conv1Lanes}/${mode.conv2Lanes} direct=$directResident", exact = true))
                        runRow.put("outputCapacityTailElements", 31).put("capacityTailsPreserved", true).put("status", "passed")
                        save()
                    }
                    row.put("status", "passed")
                }
            }
            report.put("completed", true).put("phase", "complete")
        } catch (failure: Throwable) {
            report.put("failure", failure.toString()).put("phase", "failed")
            throw failure
        } finally { if (created) DagrGraphNative.destroy(); save() }
    }


    @Test fun residentPoolFiniteValidationPreservesErrorsAndMappedInputRange() = residentPoolValidationContract(false)

    @Test fun borrowedPoolEventsPreserveErrorsAndMappedInputRange() = residentPoolValidationContract(true)

    @Test fun validatedPoolHandoffPreservesErrorsAndMappedInputRange() = residentPoolValidationContract(true, true)

    private fun residentPoolValidationContract(borrowed: Boolean, validated: Boolean = false) {
        val file = File(context.filesDir, if (validated) "dagr-pool-validated-handoff-correctness.json" else if (borrowed) "dagr-pool-borrow-event-correctness.json" else "dagr-pool-event-finite-correctness.json")
        val rows = JSONArray()
        val report = JSONObject().put("schemaVersion", 1).put("benchmarkKind", "resident_pool_finite_correctness")
            .put("runId", java.util.UUID.randomUUID().toString()).put("completed", false)
            .put("phase", "loading").put("cases", rows)
            .put("scope", "Actual resident block1 handoff to pool image event validation. Debug injection only after a valid block. Check unchanged rejection strings/output arrays, finite-error precedence over position errors, consumed failure token, recovery and stale mapped pool-event padding outside the smaller active range. Event and feature finite failures intentionally share an error string, so their internal order is not independently distinguishable from that string.")
        fun save() = file.writeText(report.toString(2))
        save()
        var created = false
        val poison = Float.fromBits(0x7fc11223)
        try {
            val capacity = 16; val channels = 17
            val golden = DagrGolden("golden_block1_small")
            val sourceInput = golden.floats("00_x_in")
            val sourcePositions = golden.floats("00_pos")
            val weights = DagrCheckpointSource(context.assets)
            gpuNative(DagrGraphNative.create(context.assets), "Create pool validation engine"); created = true
            gpuNative(DagrGraphNative.setResidentPoolEvents(borrowed), "Pool borrowed event mode")
            report.put("residentPoolEvents", borrowed).put("validatedPoolHandoff", validated)
            gpuNative(DagrGraphNative.setValidatedPoolHandoff(validated), "Validated producer contents")
            gpuNative(DagrGraphNative.setBlock1GpuCandidates(false, 0, 0), "Legacy GPU modes")
            gpuNative(DagrGraphNative.setBlock1StaticChannels(false), "Dynamic original channels")
            gpuNative(DagrGraphNative.setBlockOutputFiniteCheckMode(false), "Original block finite check")
            gpuNative(DagrGraphNative.configure(capacity, 16, 128, 215, 320, 19, 16, 5), "Pool validation block shape")
            gpuNative(DagrGraphNative.uploadWeights(weights.floats("golden_block1", "W_spline"),
                weights.floats("golden_block1", "W_root")), "Pool validation weights")
            gpuNative(DagrGraphNative.uploadOffsetLut(weights.floats("lut_layer1", "LUT_layer1"), 4), "Pool validation LUT")
            gpuNative(DagrGraphNative.uploadBlock1Params(weights.floats("block1_params", "LUT_conv2"),
                weights.floats("block1_params", "R_conv2"), weights.floats("block1_params", "W_skip_lin"),
                weights.floats("block1_params", "BN1"), weights.floats("block1_params", "BN2"),
                weights.floats("block1_params", "BN_skip"), 4, 16, 16, 1e-5f), "Pool validation block params")
            gpuNative(DagrGraphNative.configurePool(capacity, capacity, channels, 128, capacity), "Pool capacity")
            gpuNative(DagrGraphNative.configurePoolImage(16, 1, 2, 2, 215, 320), "Pool image shape")
            val power = context.getSystemService(PowerManager::class.java)
            fun freshBlock(n: Int): FloatArray {
                assertTrue("Natural thermal guard", power.currentThermalStatus < 3)
                val pos = sourcePositions.copyOf(3 * n)
                val ints = IntArray(3 * n)
                for (i in 0 until n) {
                    ints[3 * i] = (pos[3 * i] * 320 + 1e-3f).toInt()
                    ints[3 * i + 1] = (pos[3 * i + 1] * 215 + 1e-3f).toInt()
                    ints[3 * i + 2] = (pos[3 * i + 2] * 1_000_000 + 1e-3f).toInt()
                }
                gpuNative(DagrGraphNative.runBlock1Resident(ints, sourceInput.copyOf(n * 19), pos,
                    n, 4, 10000, 320f, 215f, 4, 128, true), "Create actual finite resident producer")
                return pos
            }
            data class Output(val ok: Boolean, val error: String, val counts: IntArray,
                val x: FloatArray, val pos: FloatArray, val edges: IntArray,
                val attr: FloatArray, val summary: IntArray, val witnessUses: Long)
            fun pool(n: Int, pos: FloatArray, feature: FloatArray = floatArrayOf(1f,2f,3f,4f),
                     resident: Boolean = true): Output {
                val counts = IntArray(capacity) { -7 }
                val x = FloatArray(capacity * channels) { poison }
                val outputPos = FloatArray(capacity * 3) { poison }
                val edges = IntArray(capacity * 2) { -7 }
                val attr = FloatArray(capacity * 3) { poison }
                val summary = IntArray(3) { -7 }
                val cfg = intArrayOf(n, 0, 0, channels, 128, 1, 4, 16, 64, 0)
                val scales = floatArrayOf(1f, 1f, 1f, 1f, 1f / 320, 1f / 215, .1f)
                val before = LongArray(7)
                gpuNative(DagrGraphNative.readFollowThroughUsage(before), "Witness before")
                val ok = if (resident) DagrGraphNative.runPoolWithResidentBlock1Image(feature, pos, IntArray(n), cfg, scales,
                    counts, x, outputPos, edges, attr, summary)
                else {
                    val events = FloatArray(n * 16)
                    gpuNative(DagrGraphNative.copyResidentBlock1(n, events), "Copy nonresident reference input")
                    DagrGraphNative.runPoolWithImage(events, feature, pos, IntArray(n), null, cfg, scales,
                        null, counts, x, outputPos, edges, attr, summary, null)
                }
                val error = DagrGraphNative.lastError()
                val after = LongArray(7)
                gpuNative(DagrGraphNative.readFollowThroughUsage(after), "Witness after")
                return Output(ok, error, counts, x, outputPos, edges, attr, summary, after[5] - before[5])
            }
            fun untouched(out: Output) {
                for (values in listOf(out.counts, out.edges, out.summary)) assertTrue("Failure integer output unchanged", values.all { it == -7 })
                for (values in listOf(out.x, out.pos, out.attr)) assertTrue("Failure float output unchanged",
                    values.all { it.toRawBits() == poison.toRawBits() })
            }
            fun sameActive(label: String, reference: Output, actual: Output) {
                assertTrue("$label successful pool: ${actual.error}", actual.ok)
                assertArrayEquals("$label exact summary", reference.summary, actual.summary)
                val n = reference.summary[0]; val e = reference.summary[1]
                assertTrue("$label valid pool summary", n > 0 && reference.summary[2] == 0)
                assertArrayEquals("$label cluster counts", reference.counts.copyOf(n), actual.counts.copyOf(n))
                gpuDifference(reference.x.copyOf(n * channels), actual.x.copyOf(n * channels), "$label event/image values", exact = true)
                gpuDifference(reference.pos.copyOf(n * 3), actual.pos.copyOf(n * 3), "$label pool reduction positions")
                assertArrayEquals("$label complete active edges", reference.edges.copyOf(e * 2), actual.edges.copyOf(e * 2))
                gpuDifference(reference.attr.copyOf(e * 3), actual.attr.copyOf(e * 3), "$label attributes")
            }
            gpuNative(DagrGraphNative.setPoolEventFiniteCheckMode(false), "Reference pool validation")
            val reference = pool(5, freshBlock(5))
            assertTrue("Clean reference pool: ${reference.error}", reference.ok)
            assertEquals("Fresh producer checked contents used exactly once", if (validated) 1L else 0L, reference.witnessUses)
            if (borrowed) {
                for (subnormal in listOf(false, true)) {
                    val feature = if (subnormal) FloatArray(4) { Float.MIN_VALUE } else floatArrayOf(1f,2f,3f,4f)
                    gpuNative(DagrGraphNative.setResidentPoolEvents(false), "Copied baseline")
                    val a = pool(5, freshBlock(5), feature)
                    assertTrue(a.error, a.ok)
                    val beforeStats = DagrGraphNative.poolImageStats()
                    gpuNative(DagrGraphNative.setResidentPoolEvents(true), "Borrow original GPU output")
                    val b = pool(5, freshBlock(5), feature)
                    val borrowedStats = DagrGraphNative.poolImageStats()
                    sameActive("Borrowed buffer subnormal=$subnormal", a, b)
                    assertEquals("Exactly N*16*4 fewer host-written bytes", 320L, beforeStats[1] - borrowedStats[1])
                    if (subnormal) {
                        assertEquals("Subnormal input preserves CPU sampling fallback", 0L, borrowedStats[2])
                        assertTrue("Subnormal fallback bit", borrowedStats[3] and 2L != 0L)
                    }
                    sameActive("Switch descriptor back to copied nonresident input", a,
                        pool(5, freshBlock(5), feature, resident = false))
                    sameActive("Rebind original GPU buffer after nonresident call", a,
                        pool(5, freshBlock(5), feature))
                    rows.put(JSONObject().put("case", "borrow_copy_borrow_transition")
                        .put("subnormalCpuFallback", subnormal).put("savedHostWriteBytes", 320)
                        .put("status", "passed"))
                }
            }
            // The debug injector must reject invalid state/ranges before modifying a valid token.
            val hookPos = freshBlock(5)
            val hookBefore = FloatArray(80)
            gpuNative(DagrGraphNative.copyResidentBlock1(5, hookBefore), "Read injector guard baseline")
            for ((n, index) in listOf(6 to 0, 5 to -1, 5 to (capacity * 16))) {
                assertFalse("Injector rejects invalid state/range", DagrGraphNative.patchResidentBlock1ForTest(n, index, Float.NaN.toRawBits()))
            }
            val hookAfter = FloatArray(80)
            gpuNative(DagrGraphNative.copyResidentBlock1(5, hookAfter), "Rejected injector preserved token")
            gpuDifference(hookBefore, hookAfter, "Rejected injector kept active bytes", exact = true)
            sameActive("Rejected injector kept usable producer", reference, pool(5, hookPos))
            report.put("injectorInvalidStateAndRangeChecks", "passed")
            val expectedErrors = mutableMapOf<String, String>()
            for (vectorized in listOf(false, true)) {
                gpuNative(DagrGraphNative.setPoolEventFiniteCheckMode(vectorized), "Pool event finite candidate")
                for (case in listOf("event_first_nan", "event_last_posinf", "event_last_neginf",
                    "event_and_bad_position", "feature_and_bad_position", "event_and_feature_and_bad_position", "bad_position_only")) {
                    val row = JSONObject().put("case", case).put("vectorizedPoolEventValidation", vectorized).put("status", "running")
                    rows.put(row)
                    val pos = freshBlock(5)
                    val feature = floatArrayOf(1f, 2f, 3f, 4f)
                    when (case) {
                        "event_first_nan" -> gpuNative(DagrGraphNative.patchResidentBlock1ForTest(5, 0, Float.NaN.toRawBits()), "Patch first event")
                        "event_last_posinf" -> gpuNative(DagrGraphNative.patchResidentBlock1ForTest(5, 79, Float.POSITIVE_INFINITY.toRawBits()), "Patch last event +Inf")
                        "event_last_neginf" -> gpuNative(DagrGraphNative.patchResidentBlock1ForTest(5, 79, Float.NEGATIVE_INFINITY.toRawBits()), "Patch last event -Inf")
                        "event_and_bad_position", "event_and_feature_and_bad_position" -> {
                            gpuNative(DagrGraphNative.patchResidentBlock1ForTest(5, 79, Float.NaN.toRawBits()), "Patch event before position error")
                            pos[pos.lastIndex] = Float.NaN
                            if (case == "event_and_feature_and_bad_position") feature[3] = Float.POSITIVE_INFINITY
                        }
                        "feature_and_bad_position" -> { feature[3] = Float.NaN; pos[pos.lastIndex] = Float.NaN }
                        "bad_position_only" -> pos[pos.lastIndex] = Float.NaN
                    }
                    val out = pool(5, pos, feature)
                    row.put("returned", out.ok).put("error", out.error)
                    assertFalse("$case must reject", out.ok)
                    val expected = if (case == "bad_position_only") "pool image positions or batch are outside the model domain"
                        else "pool image features and events must be finite"
                    assertEquals("$case original error precedence", expected, out.error)
                    assertEquals("Mutation revokes witness; unchanged producer retains it", 
                        if (validated && !case.startsWith("event_")) 1L else 0L, out.witnessUses)
                    if (!vectorized) expectedErrors[case] = out.error
                    else assertEquals("$case OFF/ON error identity", expectedErrors.getValue(case), out.error)
                    untouched(out)
                    assertFalse("Failed handoff token already consumed", DagrGraphNative.copyResidentBlock1(5, FloatArray(80)))
                    sameActive("Fresh block recovery after $case", reference, pool(5, freshBlock(5)))
                    row.put("allFailureOutputsUntouched", true).put("failureTokenConsumed", true).put("recovered", true).put("status", "passed")
                }
                // Seed the effective mapped event buffer via a larger failed call, then
                // validate only the smaller active prefix without reconfiguring this pool.
                val row = JSONObject().put("case", "stale_mapped_event_padding_outside_smaller_range")
                    .put("vectorizedPoolEventValidation", vectorized).put("status", "running")
                rows.put(row)
                val largePos = freshBlock(6)
                gpuNative(DagrGraphNative.patchResidentBlock1ForTest(6, 80, Float.NaN.toRawBits()), "Seed future mapped padding")
                val seed = pool(6, largePos)
                assertFalse("Larger active nonfinite transfer rejected", seed.ok)
                assertEquals("Seed exact error", "pool image features and events must be finite", seed.error)
                untouched(seed)
                val smallPos = freshBlock(5)
                gpuNative(DagrGraphNative.patchResidentBlock1ForTest(5, 80, Float.POSITIVE_INFINITY.toRawBits()), "Poison resident source padding")
                sameActive("Ignore source and mapped padding beyond 80 active floats", reference, pool(5, smallPos))
                row.put("activeEventFloats", 80).put("poisonedMappedOffset", 80).put("largerSeedFloats", 96)
                    .put("activeSourceCopyAndValidationRangePreserved", true).put("status", "passed")
                save()
            }
            report.put("completed", true).put("phase", "complete")
        } catch (failure: Throwable) {
            report.put("failure", failure.toString()).put("phase", "failed")
            throw failure
        } finally { if (created) DagrGraphNative.destroy(); save() }
    }

}


/** Pool host breakdown only. All four arms have the same detailed profiler ON.
 * These measurements cannot substitute for the separate profiling-OFF AB/BA run. */
@RunWith(AndroidJUnit4::class)
class DagrPoolHostHandoffProfileDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    @Test fun recordedPoolHostBreakdown() = runStudy(false)
    @Test fun foregroundHostTrace() {
        androidx.test.core.app.ActivityScenario.launch(DagrBenchmarkActivity::class.java).use {
            InstrumentationRegistry.getInstrumentation().waitForIdleSync()
            check(DagrBenchmarkActivity.resumed)
            assertTrue(DagrImageNative.setBlock1PreparationTrace(true))
            try { runStudy(true) } finally { assertTrue(DagrImageNative.setBlock1PreparationTrace(false)) }
        }
        check(!DagrBenchmarkActivity.resumed)
    }
    private fun runStudy(foreground: Boolean) {
        for(id in GPU_RECORDINGS) {
            val suffix=if(foreground) "-foreground" else ""
            val file=File(context.filesDir,"dagr-pool-host-breakdown-$id$suffix.json")
            val report=JSONObject().put("schemaVersion",if(foreground)2 else 1).put("benchmarkKind","pool_host_handoff_diagnostic")
                .put("foregroundHarness",foreground).put("block1PreparationTrace",foreground)
                .put("runId",java.util.UUID.randomUUID().toString()).put("session",id)
                .put("completed",false).put("performanceEvidence",false)
                .put("scope","Detailed CPU/pool profiling ON in all four arms; no observer, JSON, validation or disk I/O inside 40-run block. Diagnostic attribution only; detailed phase costs overlap parent wall and cannot be summed with parents. Production gains require profiling-OFF paired repetition.")
                .put("traceSections",true).put("modeNames",JSONArray(listOf("reference","borrow","validated",if(foreground)"borrow_validated_vector" else "borrow_and_validated")))
                .put("poolProfileNames",JSONArray(DagrGraphNative.POOL_PROFILE_NAMES.toList()))
            fun persist()=file.writeText(report.toString(2))
            persist()
            try {
                val fixture=loadGpuFixture(context,id,null,1_000_000L) {}
                val window=fixture.window
                report.put("fixture",fixture.metadata).put("windowStartUs",window.startUs)
                    .put("windowEndUs",window.endUs).put("nodes",window.polarity.size)
                val power=context.getSystemService(PowerManager::class.java)
                fun cool()=assertTrue("Natural thermal below severe",power.currentThermalStatus<3)
                DagrEventPipeline(context.assets,DagrCheckpointSource(context.assets),reuseBuffers=true,
                    residentStages=true,residentDescriptors=true,batchHeads=true,poolImageSampling=true,
                    nativeBlockInput=true,nativeBlockBridge=true,deepPackedEpilogueLanes=128).use { pipeline ->
                    fun run(mode:Int)=pipeline.run(window.positions,window.polarity,fixture.rgb,
                        block1StaticChannelsMode=true,detailedProfilingMode=true,detailedKernelProfilingMode=false,
                        residentPoolEventsMode=mode==1 || mode==3,validatedPoolHandoffMode=mode==2 || mode==3,
                        poolTapVectorizedMode=foreground && mode==3,
                        poolTapCacheMode=false,layer2ShaderMode=0,nativeEventValidationMode=false,
                        fusedBlock1PrepareMode=false,fusedPoolTapPrepareMode=false)
                    cool();val reference=run(0)
                    val before=LongArray(13);gpuNative(DagrGraphNative.readFollowThroughUsage(before),"Profile counters")
                    repeat(8){cool();run(it%4)}
                    val modes=IntArray(40){intArrayOf(0,1,2,3,3,2,1,0)[it%8]}
                    val results=arrayOfNulls<DagrEventResult>(40)
                    val starts=LongArray(40);val ends=LongArray(40)
                    fun state():JSONObject {
                        val info=android.app.ActivityManager.RunningAppProcessInfo()
                        android.app.ActivityManager.getMyMemoryState(info)
                        return JSONObject().put("hostNs",System.nanoTime()).put("processImportance",info.importance)
                            .put("activityResumed",DagrBenchmarkActivity.resumed).put("lifecycleEpoch",DagrBenchmarkActivity.lifecycleEpoch)
                            .put("interactive",power.isInteractive)
                    }
                    val stateBefore=state();report.put("foregroundBefore",stateBefore)
                    if(foreground)check(stateBefore.getInt("processImportance")==100 && stateBefore.getBoolean("activityResumed") && stateBefore.getBoolean("interactive"))
                    for(i in modes.indices){
                        cool();android.os.Trace.beginSection("DAGR_measured_${id}_${modes[i]}_$i")
                        try { starts[i]=System.nanoTime();results[i]=run(modes[i]);ends[i]=System.nanoTime() }
                        finally { android.os.Trace.endSection() }
                    }
                    val stateAfter=state();report.put("foregroundAfter",stateAfter)
                    if(foreground)check(stateAfter.getInt("processImportance")==100 && stateAfter.getBoolean("activityResumed") && stateAfter.getBoolean("interactive") &&
                        stateBefore.getLong("lifecycleEpoch")==stateAfter.getLong("lifecycleEpoch"))
                    val after=LongArray(13);gpuNative(DagrGraphNative.readFollowThroughUsage(after),"Profile counters")
                    val delta=LongArray(13){after[it]-before[it]}
                    assertArrayEquals("Actual borrowed/witness/vector arms",longArrayOf(0,0,0,24,0,24,0,if(foreground)12 else 0,0,0,0,0,0),delta)
                    val rows=JSONArray();report.put("samples",rows).put("usageDelta",JSONArray(delta))
                    for(i in modes.indices){
                        val result=requireNotNull(results[i]);val pool=result.timings.single{it.stage=="pool1_image"}
                        val profile=requireNotNull(pool.poolProfile);assertEquals(1L,profile[0])
                        assertEquals(0L,result.observerNs)
                        if(i>0)assertTrue(starts[i]>=ends[i-1])
                        val heads=gpuCompareHeads(reference.heads,result.heads)
                        rows.put(JSONObject().put("mode",modes[i]).put("callerStartNs",starts[i]).put("callerEndNs",ends[i])
                            .put("callerWallNs",ends[i]-starts[i]).put("poolWallNs",pool.wallNs)
                            .put("poolProfile",JSONArray(profile)).put("heads",heads))
                    }
                }
                report.put("completed",true);persist()
            } catch(failure:Throwable){report.put("failure",failure.stackTraceToString());persist();throw failure}
        }
    }
}


/** Scheduling experiment only. Same static baseline in both arms; no live policy change.
 * Long blocks avoid recreating a hint session per inference. No per-run JSON or head
 * comparison in the measured loop. Inter-block carryover remains a stated limitation. */
@RunWith(AndroidJUnit4::class)
class DagrSchedulingHintDeviceTest {
    @Test fun recordedPeriodicHintBlocks() = runStudy(listOf(false,true,true,false),"abba")
    @Test fun recordedPeriodicHintBlocksReverse() = runStudy(listOf(true,false,false,true),"baab")
    @Test fun foregroundPeriodicHintBlocks() = foregroundStudy(listOf(false,true,true,false),"abba")
    @Test fun foregroundPeriodicHintBlocksReverse() = foregroundStudy(listOf(true,false,false,true),"baab")
    private fun foregroundStudy(order:List<Boolean>,name:String) {
        androidx.test.core.app.ActivityScenario.launch(DagrBenchmarkActivity::class.java).use {
            InstrumentationRegistry.getInstrumentation().waitForIdleSync()
            check(DagrBenchmarkActivity.resumed) { "Benchmark host is not resumed" }
            runStudy(order,name,true)
        }
        check(!DagrBenchmarkActivity.resumed) { "Benchmark activity did not close" }
    }
    private fun runStudy(order:List<Boolean>,orderName:String,foreground:Boolean=false) {
        val context=InstrumentationRegistry.getInstrumentation().targetContext
        val args=InstrumentationRegistry.getArguments()
        val ids=args.getString("dagrGpuRecordings")?.split(',') ?: GPU_RECORDINGS
        require(ids.isNotEmpty() && ids.distinct().size==ids.size && ids.all { it in GPU_RECORDINGS })
        check(android.os.Build.VERSION.SDK_INT>=35) { "WorkDuration experiment requires API35" }
        val manager=requireNotNull(context.getSystemService(android.os.PerformanceHintManager::class.java))
        val power=context.getSystemService(PowerManager::class.java)
        val tid=android.os.Process.myTid()
        val periodNs=200_000_000L
        val targetNs=100_000_000L
        fun importance():Int {
            val info=android.app.ActivityManager.RunningAppProcessInfo()
            android.app.ActivityManager.getMyMemoryState(info);return info.importance
        }
        val warmCount=8
        val measuredCount=24
        for (id in ids) {
            val suffix=if(foreground) "foreground-$orderName" else orderName
            val file=File(context.filesDir,"dagr-scheduling-hint-$id-$suffix.json")
            val report=JSONObject().put("schemaVersion",if(foreground)2 else 1).put("benchmarkKind","scheduling_hint_diagnostic")
                .put("foregroundHarness",foreground)
                .put("runId",java.util.UUID.randomUUID().toString()).put("session",id)
                .put("completed",false).put("productionPerformanceAccepted",false)
                .put("periodNs",periodNs).put("targetNs",targetNs).put("warmCountPerBlock",warmCount)
                .put("measuredCountPerBlock",measuredCount).put("threadId",tid)
                .put("threadNice",android.os.Process.getThreadPriority(tid))
                .put("preferredUpdateRateNs",manager.preferredUpdateRateNanos)
                .put("modeOrder",JSONArray(order)).put("orderName",orderName)
                .put("staticChannels",true).put("poolCandidates",false).put("layer2Mode",0)
                .put("scope","Offline scheduling diagnostic on one fixed 50ms input. Four counterbalanced blocks, eight warm and 24 measured cycles each, same 200ms start-to-start minimum period. Hint sessions target 100ms work and close after each block. No production/live/realtime/thermal acceptance. No pinning, priority change or thermal override. CPU is the session calling thread; GPU is summed selected timestamp envelopes, not exclusive active cycles. Session effects may carry across blocks; independent reverse-order validation is required before causal or production claims.")
            val blocks=JSONArray();report.put("blocks",blocks)
            fun persist()=file.writeText(report.toString(2))
            fun cool()=check(power.currentThermalStatus<3) { "Thermal severe: scheduling test stopped" }
            fun pace(start:Long) {
                val remaining=periodNs-(android.os.SystemClock.uptimeNanos()-start)
                if(remaining>0) Thread.sleep(remaining/1_000_000L,(remaining%1_000_000L).toInt())
            }
            try {
                report.put("phase","fixture");persist()
                val fixture=loadGpuFixture(context,id,null,1_000_000L) {}
                run {
                    report.put("fixture",fixture.metadata).put("nodes",fixture.window.polarity.size)
                        .put("savedRoi",fixture.savedRoi).put("rgbIndex",fixture.rgbIndex)
                    DagrEventPipeline(context.assets,DagrCheckpointSource(context.assets),reuseBuffers=true,
                        residentStages=true,residentDescriptors=true,batchHeads=true,poolImageSampling=true,
                        nativeBlockInput=true,nativeBlockBridge=true,deepPackedEpilogueLanes=128).use { pipeline ->
                        fun infer()=pipeline.run(fixture.window.positions,fixture.window.polarity,fixture.rgb,
                            block1StaticChannelsMode=true,detailedProfilingMode=false,detailedKernelProfilingMode=false)
                        cool()
                        val reference=infer().heads.map { it.copy(cls=it.cls.copyOf(),reg=it.reg.copyOf(),obj=it.obj.copyOf()) }
                        for ((blockIndex,enabled) in order.withIndex()) {
                            cool()
                            val block=JSONObject().put("index",blockIndex).put("enabled",enabled)
                                .put("completed",false).put("sessionClosed",!enabled)
                                .put("processImportanceBefore",importance()).put("powerIsInteractiveBefore",power.isInteractive)
                            block.put("activityResumedBefore",DagrBenchmarkActivity.resumed)
                            blocks.put(block);report.put("phase","block_$blockIndex");persist()
                            if(foreground) check(DagrBenchmarkActivity.resumed && importance()==100 && power.isInteractive) {
                                "Foreground benchmark requires resumed activity, importance100 and an interactive display"
                            }
                            val results=arrayOfNulls<DagrEventResult>(warmCount+measuredCount)
                            val clocks=Array(warmCount+measuredCount) { LongArray(10) }
                            var reports=0
                            val hint=if(enabled) requireNotNull(manager.createHintSession(intArrayOf(tid),targetNs)) else null
                            block.put("sessionCreated",hint!=null)
                            try {
                                for(i in results.indices) {
                                    cool()
                                    val row=clocks[i]
                                    row[0]=power.currentThermalStatus.toLong()
                                    row[1]=android.os.SystemClock.uptimeNanos()
                                    row[2]=Debug.threadCpuTimeNanos()
                                    val result=infer()
                                    row[3]=Debug.threadCpuTimeNanos()
                                    row[4]=android.os.SystemClock.uptimeNanos()
                                    results[i]=result
                                    row[5]=power.currentThermalStatus.toLong()
                                    row[6]=android.os.SystemClock.uptimeNanos()
                                    if(hint!=null) {
                                        if(row[5]>=3) error("Thermal severe: do not submit further work hints")
                                        val duration=android.os.WorkDuration()
                                        duration.setWorkPeriodStartTimestampNanos(row[1])
                                        duration.setActualTotalDurationNanos(row[4]-row[1])
                                        duration.setActualCpuDurationNanos(row[3]-row[2])
                                        duration.setActualGpuDurationNanos(result.gpuNs)
                                        hint.reportActualWorkDuration(duration);reports++
                                    }
                                    row[7]=android.os.SystemClock.uptimeNanos()
                                    pace(row[1]);row[8]=android.os.SystemClock.uptimeNanos()
                                    row[9]=android.os.Process.myTid().toLong()
                                }
                            } finally {
                                hint?.close();block.put("sessionClosed",true).put("reportedWorkCount",reports)
                                val samples=JSONArray();block.put("samples",samples)
                                for(i in results.indices) {
                                    val result=results[i] ?: continue
                                    val c=clocks[i]
                                    samples.put(JSONObject().put("index",i).put("warmup",i<warmCount)
                                        .put("clocks",JSONArray(c)).put("callerWallNs",c[4]-c[1])
                                        .put("callerThreadCpuNs",c[3]-c[2]).put("gpuNs",result.gpuNs)
                                        .put("pipelineWallNs",result.wallNs).put("observerNs",result.observerNs)
                                        .put("hintOverheadNs",c[7]-c[6]).put("cycleNs",c[8]-c[1])
                                        .put("stages",JSONArray(result.timings.map { stage -> JSONObject().put("stage",stage.stage)
                                            .put("wallNs",stage.wallNs).put("prepareNs",stage.prepareNs).put("gpuNs",stage.gpuNs) })))
                                }
                                persist()
                            }
                            val comparisons=JSONArray()
                            for(result in results) comparisons.put(gpuCompareHeads(reference,requireNotNull(result).heads))
                            block.put("headComparisons",comparisons).put("completed",true)
                                .put("processImportanceAfter",importance()).put("powerIsInteractiveAfter",power.isInteractive)
                                .put("activityResumedAfter",DagrBenchmarkActivity.resumed)
                            if(foreground) check(DagrBenchmarkActivity.resumed && importance()==100 && power.isInteractive) { "Foreground host changed during block" }
                            assertEquals(if(enabled) warmCount+measuredCount else 0,reports)
                            cool();persist()
                        }
                    }
                }
                report.put("phase","complete").put("completed",true)
            } catch(t:Throwable) {
                report.put("failure",t.toString());throw t
            } finally { persist() }
        }
    }
}
