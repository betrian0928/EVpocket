package com.example.handyevent

import android.os.Debug
import android.os.PowerManager
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.io.RandomAccessFile
import kotlin.math.abs

private const val AHEAD_REPLAY_WINDOW_US = 50_000L
private const val AHEAD_REPLAY_CAPACITY = 150_000
private const val AHEAD_REPLAY_BUDGET_NS = 50_000_000L
private val AHEAD_REPLAY_EXPECTED = linkedMapOf(
    "20260907_175621" to longArrayOf(227_651_331L, 12_500_000L, 51_439_999L),
    "20260907_175739" to longArrayOf(149_527_776L, 90_656_000L, 117_294_521L),
)
private data class AheadReplayMode(val staticChannels: Boolean, val blockFinite: Boolean, val poolFinite: Boolean,
    val layer2Mode: Int = 0, val validatedPoolHandoff: Boolean = false, val baseStatic: Boolean = false, val residentPoolEvents: Boolean = false, val poolTapVectorized: Boolean = false, val combined: Boolean = false) {
    fun json() = JSONObject().put("block1StaticChannels", staticChannels)
        .put("vectorizedBlockValidation", blockFinite).put("vectorizedPoolEventValidation", poolFinite)
        .put("layer2Mode", layer2Mode).put("validatedPoolHandoff", validatedPoolHandoff).put("residentPoolEvents",residentPoolEvents).put("poolTapVectorized",poolTapVectorized).put("combined",combined).put("poolPrepareAheadMode",if(combined)2 else 0).put("nativeEventValidation",combined)
    fun reference() = AheadReplayMode(baseStatic, false, false, layer2Mode=if(combined)6 else 0)
}
private val AHEAD_REPLAY_MODES = linkedMapOf(
    "pool_ahead_combined" to AheadReplayMode(true,true,false,layer2Mode=6,validatedPoolHandoff=true,baseStatic=true,residentPoolEvents=true,combined=true),
    "layer2_second_fused" to AheadReplayMode(true,false,false,layer2Mode=6,baseStatic=true),
    "pool1_resident_vector" to AheadReplayMode(true,false,false,validatedPoolHandoff=true,baseStatic=true,residentPoolEvents=true,poolTapVectorized=true),
    "pool1_taps_neon" to AheadReplayMode(true,false,false,baseStatic=true,poolTapVectorized=true),
    "layer2_first_fused" to AheadReplayMode(true,false,false,layer2Mode=5,baseStatic=true),
    "pool1_resident_validated" to AheadReplayMode(true,false,false,validatedPoolHandoff=true,baseStatic=true,residentPoolEvents=true),
    "static_repeat" to AheadReplayMode(true, false, false, baseStatic = true),
    "layer2_fused" to AheadReplayMode(true, false, false, layer2Mode = 3, baseStatic = true),
    "pool1_validated_handoff" to AheadReplayMode(true, false, false, validatedPoolHandoff = true, baseStatic = true),
    "gpu_static" to AheadReplayMode(true, false, false),
    "block1_finite" to AheadReplayMode(false, true, false),
    "pool1_finite" to AheadReplayMode(false, false, true),
    "both_finite" to AheadReplayMode(false, true, true),
    "gpu_static_block1_finite" to AheadReplayMode(true, true, false),
    "gpu_static_pool1_finite" to AheadReplayMode(true, false, true),
    "gpu_static_both_finite" to AheadReplayMode(true, true, true),
)

/** A latch is shared across the requested clips: cooling during RAW audit does not resume
 * model work. A separate invocation after natural cooling creates a fresh latch. */
private class AheadReplayStop {
    var kind: String? = null
    var detail: String? = null
    var session: String? = null
    var windowStartUs: Long? = null
    fun latch(why: String, message: String, clip: String, window: Long? = null) {
        if (kind == null) { kind = why; detail = message; session = clip; windowStartUs = window }
    }
    fun json() = JSONObject().put("kind", kind ?: JSONObject.NULL)
        .put("detail", detail ?: JSONObject.NULL).put("session", session ?: JSONObject.NULL)
        .put("windowStartUs", windowStartUs ?: JSONObject.NULL)
}

/** Cumulative work at whole decode/offer batch boundaries. Span differences for adjacent
 * windows can overlap a boundary batch; they are never summed as exclusive window cost. */
private data class AheadReplayProducerTotals(
    var rawReadWallNs: Long = 0, var rawReadCpuNs: Long = 0,
    var decodeWallNs: Long = 0, var decodeCpuNs: Long = 0,
    var timestampAuditWallNs: Long = 0, var timestampAuditCpuNs: Long = 0,
    var builderOfferWallNs: Long = 0, var builderExclusiveWallNs: Long = 0,
    var builderExclusiveCpuNs: Long = 0, var builderCopyWallNs: Long = 0,
    var builderCallbackWallNs: Long = 0, var builderCallbackCpuNs: Long = 0,
    var bytesRead: Long = 0, var decodedEvents: Long = 0,
) {
    fun json() = JSONObject().put("rawReadWallNs", rawReadWallNs).put("rawReadThreadCpuNs", rawReadCpuNs)
        .put("decodeWallNs", decodeWallNs).put("decodeThreadCpuNs", decodeCpuNs)
        .put("timestampAuditWallNs", timestampAuditWallNs).put("timestampAuditThreadCpuNs", timestampAuditCpuNs)
        .put("builderOfferWallNs", builderOfferWallNs).put("builderExclusiveWallNs", builderExclusiveWallNs)
        .put("builderExclusiveThreadCpuNs", builderExclusiveCpuNs).put("builderCopyWallNs", builderCopyWallNs)
        .put("builderCallbackWallNs", builderCallbackWallNs).put("builderCallbackThreadCpuNs", builderCallbackCpuNs)
        .put("bytesRead", bytesRead).put("decodedEvents", decodedEvents)
}

private class AheadReplayWindowAudit(val startUs: Long) {
    var rawEvents = 0L
    var firstBatch = -1L
    var lastBatch = -1L
    var emissionBatch = -1L
    var producerBefore: AheadReplayProducerTotals? = null
    var producerAfter: AheadReplayProducerTotals? = null
    var emitted = false
    var status = "raw_pending"
    val data = JSONObject()
}

private class AheadReplayArmTotals {
    val eventWall = ArrayList<Long>()
    val eventCpu = ArrayList<Long>()
    val eventGpu = ArrayList<Long>()
    val rgbEventPost = ArrayList<Long>()
    fun add(wall: Long, cpu: Long, gpu: Long, combined: Long) {
        eventWall.add(wall); eventCpu.add(cpu); eventGpu.add(gpu); rgbEventPost.add(combined)
    }
    fun json(denominator: Long): JSONObject {
        fun distribution(values: List<Long>): JSONObject {
            val sorted = values.sorted()
            fun percentile(p: Double): Any {
                if (sorted.isEmpty()) return JSONObject.NULL
                val at = (sorted.size - 1) * p; val lo = at.toInt()
                return sorted[lo].toDouble() + (sorted[minOf(lo + 1, sorted.lastIndex)] - sorted[lo]) * (at - lo)
            }
            return JSONObject().put("count", sorted.size)
                .put("meanNs", if (sorted.isEmpty()) JSONObject.NULL else sorted.sumOf { it.toDouble() } / sorted.size)
                .put("p50Ns", percentile(.5)).put("p90Ns", percentile(.9))
                .put("minNs", sorted.firstOrNull() ?: JSONObject.NULL).put("maxNs", sorted.lastOrNull() ?: JSONObject.NULL)
        }
        fun budget(values: List<Long>): JSONObject {
            val passed = values.count { it <= AHEAD_REPLAY_BUDGET_NS }
            return JSONObject().put("passedWindows", passed).put("fullTimelineDenominator", denominator)
                .put("ratio", if (denominator == 0L) JSONObject.NULL else passed.toDouble() / denominator)
        }
        return JSONObject().put("acceptedComparedWindows", eventWall.size)
            .put("eventCallerWall", distribution(eventWall)).put("eventCallerThreadCpu", distribution(eventCpu))
            .put("eventGpu", distribution(eventGpu)).put("rgbPreparePlusRgbCallerPlusEventCallerPlusPost", distribution(rgbEventPost))
            .put("eventOnly50ms", budget(eventWall)).put("sharedRgbEventPost50ms", budget(rgbEventPost))
    }
}

/** Full original RAW numerical regression with per-window matched input A/B. This is
 * deliberately serial, instrumented offline work, not an APP throughput/live heat test.
 * Source RAW decode and production ROI construction happen once. Both event arms see
 * the same position/polarity arrays and the same one-per-window QNN result. */
@RunWith(AndroidJUnit4::class)
class DagrAheadRawDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun fullRawCandidateAheadReplay() {
        val args = InstrumentationRegistry.getArguments()
        val sessions = args.getString("dagrAheadReplayRecordings")?.split(',') ?: AHEAD_REPLAY_EXPECTED.keys.toList()
        val candidate = args.getString("dagrAheadReplayCandidate") ?: "pool_ahead_combined"
        require(sessions.isNotEmpty() && sessions.distinct().size == sessions.size && sessions.all { it in AHEAD_REPLAY_EXPECTED })
        val mode = requireNotNull(AHEAD_REPLAY_MODES[candidate]) { "Unknown dagrAheadReplayCandidate $candidate" }
        val stop = AheadReplayStop()
        val receipts = ArrayList<Pair<String, Boolean>>()
        // A failed/hot first clip still allows the second clip's complete RAW audit.
        for (session in sessions) receipts.add(session to runClip(session, candidate, mode, stop))
        assertTrue("Recorded regression not accepted; inspect per-clip kernel replay receipts: $receipts", receipts.all { it.second })
    }

    fun fullRawLayer2StageProbe() {
        val accepted = runClip("20260907_175621", "layer2_fused", AHEAD_REPLAY_MODES.getValue("layer2_fused"), AheadReplayStop(), true)
        assertTrue("Diagnostic stage probe found a difference or stopped; inspect its separate receipt", accepted)
    }

    private fun runClip(id: String, candidate: String, mode: AheadReplayMode, stop: AheadReplayStop, stageProbe: Boolean = false): Boolean {
        val output = File(requireNotNull(context.getExternalFilesDir(null)), "dagr-ahead-replay-$id-$candidate${if(stageProbe) "-stage-probe" else ""}.json")
        val folder = File(context.filesDir, "recordings/$id")
        val expected = AHEAD_REPLAY_EXPECTED.getValue(id)
        val startedWall = System.nanoTime(); val startedCpu = Debug.threadCpuTimeNanos()
        val report = JSONObject().put("schemaVersion", 4).put("poolPrepareAheadStudy",true).put("benchmarkKind", if(stageProbe) "kernel_replay_stage_diagnostic" else "kernel_replay_acceptance")
            .put("diagnosticObserver",stageProbe)
            .put("runId", java.util.UUID.randomUUID().toString()).put("session", id).put("candidate", candidate)
            .put("candidateMode", mode.json()).put("referenceMode", mode.reference().json())
            .put("basePreset", if (mode.baseStatic) "static" else "original")
            .put("poolTapCache", false).put("residentPoolEvents", mode.residentPoolEvents).put("poolTapVectorized",false)
            .put("phase", "setup").put("completed", false).put("completeRawAudit", false)
            .put("recordedRegressionAccepted", false).put("continuousRealtimeAccepted", false)
            .put("windowUs", AHEAD_REPLAY_WINDOW_US).put("capacity", AHEAD_REPLAY_CAPACITY)
            .put("decoderMaxEventsPer16384ByteChunk", 98_304).put("decoderOutputCapacity", AHEAD_REPLAY_CAPACITY)
            .put("roiLookup", true).put("nativeBlockInput", true).put("nativeBlockBridge", true)
            .put("deepPackedEpilogueLanes", 128).put("poolOutputRegions", false)
            .put("fusedBlock1Prepare", false).put("fusedPoolTapPrepare", false)
            .put("detailedProfiling", false).put("detailedKernelProfiling", false)
            .put("expectedEvents", expected[0]).put("expectedFirstEventUs", expected[1]).put("expectedLastEventUs", expected[2])
            .put("measurementProtocol", "per_window_AB_BA_after_one_first_valid_window_8_run_warmup")
            .put("scope", "Serial offline full RAW regression. Two event runs per eligible window; shared RGB runs once. Event-arm clocks exclude decoding, builder, RGB, postprocessing, comparison and JSON. Between the two arms only model calls, clocks, thermal guard and primitive/reference retention occur. Different windows are separated by validation, RGB work and periodic disk writes, so neither elapsed wall nor summed per-arm rates is APP throughput. Caller CPU is only the calling thread; not process, NPU or device CPU.")
            .put("coverageDefinition", "Full completed 50ms grid anchored to first decoded RAW event. Overflow, unpaired RGB, heat/failure skips and no-RAW gaps stay in both arm budget denominators. Final partial grid is recorded separately and never flushed into an invented full window. Only complete head-bit-exact pairs earn budget credit.")
            .put("producerTimingScope", "Cumulative whole-decode/offer-batch boundaries per RAW window plus its emission batch. A chunk may cross windows; boundary spans overlap and are not additive/exclusive per-window costs. Builder exclusive wall is production offerNs minus emitNs, including model-window copies. Builder exclusive thread CPU is caller offer CPU minus measured callbacks. No producer cost is hidden in event-only budget labels.")
            .put("budgetScope", "eventOnly50ms counts event caller wall only. sharedRgbEventPost50ms adds shared RGB input preparation, QNN caller wall and that arm's postprocessing once per counterfactual arm; it excludes producer work. Neither metric includes live sensor/USB/UI scheduling nor establishes continuous realtime acceptance.")
        if(stageProbe) report.put("scope", "DIAGNOSTIC ONLY: retains every event stage through observers, including block1 CPU observation transport. These changed timings and memory residency are not performance evidence. Locate first stage differences; preserve strict head comparison and full RAW/thermal accounting.")
            .put("performanceEvidence",false)
        val builder = DagrLiveWindowBuilder(roiLookup = true).also { it.reset(1) }
        val totals = AheadReplayProducerTotals()
        val windows = linkedMapOf<Long, AheadReplayWindowAudit>()
        val arms = arrayOf(AheadReplayArmTotals(), AheadReplayArmTotals())
        val power = context.getSystemService(PowerManager::class.java)
        var first = -1L; var last = -1L; var regressions = 0L; var batchId = 0L
        var bytesExpected = -1L; var eof = false; var rawMatched = false; var accepted = false
        var compared = 0L; var nonEmptyCompared = 0L; var pairAttempts = 0L; var callbackCount = 0L
        var warmRuns = 0; var warmed = false; var nextSaveGrid = 100L
        var sessionFailure: String? = null
        var raw: RandomAccessFile? = null; var rgbFile: RandomAccessFile? = null
        var rgbRunner: DagrRgbRunner? = null; var pipeline: DagrEventPipeline? = null
        fun checkHeat(window: Long? = null): Int {
            val thermal = power.currentThermalStatus
            if (thermal >= 3) stop.latch("thermal", "Natural thermal status $thermal; model work remains stopped for this invocation", id, window)
            return thermal
        }
        fun completeGrids(): Long = if (first < 0 || last < first) 0 else (last - first) / AHEAD_REPLAY_WINDOW_US
        fun windowJson(w: AheadReplayWindowAudit, complete: Boolean): JSONObject {
            val status = if (w.emitted) w.status else if (!complete) "partial_not_emitted"
                else if (w.rawEvents == 0L) "no_raw_events" else "overflow_rejected"
            val row = JSONObject(w.data.toString()).put("windowStartUs", w.startUs)
                .put("windowEndUs", w.startUs + AHEAD_REPLAY_WINDOW_US).put("status", status)
                .put("rawEvents", w.rawEvents).put("modelWindowEmitted", w.emitted)
                .put("firstDecodeBatchId", w.firstBatch).put("lastDecodeBatchId", w.lastBatch)
                .put("emissionBatchId", w.emissionBatch)
                .put("producerBeforeFirstTouchingBatch", w.producerBefore?.json() ?: JSONObject.NULL)
                .put("producerAfterLastTouchingBatch", w.producerAfter?.json() ?: JSONObject.NULL)
            if (status == "overflow_rejected") row.put("nodes", JSONObject.NULL).put("nodesLowerBound", AHEAD_REPLAY_CAPACITY + 1)
            return row
        }
        fun save(final: Boolean) {
            val gridCount = completeGrids(); val rows = JSONArray(); val counts = linkedMapOf<String, Long>()
            for (grid in 0 until gridCount) {
                val start = first + grid * AHEAD_REPLAY_WINDOW_US
                val w = windows[start] ?: AheadReplayWindowAudit(start)
                val row = windowJson(w, true); rows.put(row)
                val status = row.getString("status"); counts[status] = (counts[status] ?: 0L) + 1
            }
            val stats = builder.stats()
            val partial = if (first < 0) null else windows[first + gridCount * AHEAD_REPLAY_WINDOW_US]
            val closure = gridCount == counts.values.sum() &&
                (counts["overflow_rejected"] ?: 0L) == stats.windowsRejected &&
                windows.values.count { it.emitted }.toLong() == stats.windowsEmitted && callbackCount == stats.windowsEmitted
            val allEligibleCompared = stats.windowsEmitted == compared + (counts["unpaired_rgb"] ?: 0L)
            accepted = final && eof && rawMatched && closure && allEligibleCompared && nonEmptyCompared > 0 && stop.kind == null && sessionFailure == null
            val receiptStatus = when {
                stop.kind == "thermal" -> "not_accepted_thermal"
                stop.kind != null || sessionFailure != null -> "not_accepted_failure"
                !final || !eof -> "in_progress_not_accepted"
                !rawMatched || !closure -> "not_accepted_raw_or_coverage_mismatch"
                !allEligibleCompared -> "not_accepted_uncompared_eligible_windows"
                nonEmptyCompared == 0L -> "not_accepted_no_nonempty_compared_windows"
                else -> "recorded_numerical_regression_accepted"
            }
            report.put("completed", final).put("completeRawAudit", eof).put("rawExpectationsMatched", rawMatched)
                .put("recordedRegressionAccepted", accepted).put("continuousRealtimeAccepted", false)
                .put("phase", if (final) receiptStatus else report.optString("phase", "running"))
                .put("receipt", JSONObject().put("status", receiptStatus).put("accepted", accepted)
                    .put("scope", "Same-input recorded numerical regression at unchanged overflow and RGB-pairing rules; no realtime or full model coverage claim"))
                .put("stopLatch", stop.json()).put("failure", sessionFailure ?: JSONObject.NULL)
                .put("firstEventUs", first).put("lastEventUs", last).put("timestampRegressions", regressions)
                .put("decodedEvents", totals.decodedEvents).put("rawPayloadBytesExpected", bytesExpected)
                .put("completedRawBatches", batchId).put("complete50msGridDenominator", gridCount)
                .put("windows", rows).put("classificationCounts", JSONObject(counts as Map<*, *>))
                .put("finalPartialWindow", partial?.let { windowJson(it, false) } ?: JSONObject.NULL)
                .put("warmRunsCompleted", warmRuns).put("warmupComplete", warmed)
                .put("pairAttempts", pairAttempts).put("comparedWindows", compared)
                .put("nonEmptyComparedWindows", nonEmptyCompared)
                .put("coverageClosure", closure).put("allEligibleEmittedWindowsCompared", allEligibleCompared)
                .put("producerTotals", totals.json())
                .put("builderStats", JSONObject().put("eventsOffered", stats.eventsOffered).put("eventsInRoi", stats.eventsInRoi)
                    .put("eventsOutsideRoi", stats.eventsOutsideRoi).put("eventsOverflowed", stats.eventsOverflowed)
                    .put("invalidTimestamps", stats.invalidTimestamps).put("windowsEmitted", stats.windowsEmitted)
                    .put("windowsRejected", stats.windowsRejected).put("offerNs", stats.offerNs).put("emitNs", stats.emitNs)
                    .put("copyNs", stats.copyNs).put("maxWindowNodes", stats.maxWindowNodes))
                .put("referenceArm", arms[0].json(gridCount)).put("candidateArm", arms[1].json(gridCount))
                .put("elapsedOfflineHarnessWallNs", System.nanoTime() - startedWall)
                .put("elapsedOfflineHarnessThreadCpuNs", Debug.threadCpuTimeNanos() - startedCpu)
                .put("serialHarnessThroughputReported", false)
            output.writeText(report.toString(2))
        }
        save(false)
        try {
            val meta = JSONObject(File(folder, "meta.json").readText())
            val index = JSONObject(File(folder, "rgb-timing-index.json").readText())
            val anchor = meta.getLong("event_ts_at_start_us")
            val offsetMs = index.getDouble("estimated_event_minus_rgb_ms")
            check(offsetMs == 200.0) { "Frozen RGB pairing must retain the existing 200ms offset" }
            val pts = index.getJSONArray("pts_ms").let { a -> DoubleArray(a.length()) { a.getDouble(it) } }
            check(pts.isNotEmpty() && pts.all { it.isFinite() }) { "Missing/invalid RGB PTS" }
            for (i in 1 until pts.size) check(pts[i] >= pts[i - 1]) { "RGB PTS are not ordered" }
            val saved = (SavedCommonRoiStore(context).load() as? SavedCommonRoiLoadResult.Loaded)?.profile
                ?: error("Saved event ROI is required; no substituted crop is permitted")
            val roi = DagrLiveRoi(CommonViewRoi(1, 1, saved.geometry.rgb.source, saved.geometry.event,
                saved.rgb, saved.event), saved.geometry.eventRotation)
            report.put("savedRoi", SavedCommonRoiCodec.encode(saved)).put("rgbInput", index)
                .put("anchorUs", anchor).put("eventMinusRgbMs", offsetMs).put("rgbLastPtsTailAllowanceMs", 100)
                .put("spatialScope", "Saved event ROI and original fixed RGB timing input. Uncalibrated screen crop; no detection accuracy claim.")
            raw = RandomAccessFile(File(folder, "events.raw"), "r")
            while (true) {
                val line = raw.readLine() ?: error("RAW header ended before % end")
                check(raw.filePointer <= 4096) { "Invalid RAW header" }
                if (line == "% end") break
            }
            bytesExpected = raw.length() - raw.filePointer
            check(bytesExpected >= 0 && bytesExpected % 2 == 0L) { "RAW payload must contain complete EVT3 tokens" }
            rgbFile = RandomAccessFile(File(folder, "rgb-timing-input.u8"), "r")
            val frameBytes = ByteArray(320 * 215 * 3); val chw = FloatArray(frameBytes.size)
            check(rgbFile.length() == pts.size.toLong() * frameBytes.size) { "RGB timing data length mismatch" }
            var frameIndex = -1
            checkHeat()
            if (stop.kind == null) {
                try {
                    DagrQnnEnvironment.prepare(context)
                    val modelRoot = File(context.filesDir, "dagr-rgb")
                    rgbRunner = DagrRgbRunner(File(modelRoot, "dagr_rgb.onnx"), 1, DagrRgbBackend.QNN,
                        qnn = DagrQnnOptions(strict = true, contextCache = File(modelRoot, "dagr_rgb_qnn_ctx_test.onnx")))
                    pipeline = DagrEventPipeline(context.assets, DagrCheckpointSource(context.assets), reuseBuffers = true,
                        residentStages = true, residentDescriptors = true, batchHeads = true, poolImageSampling = true,
                        nativeBlockInput = true, nativeBlockBridge = true, deepPackedEpilogueLanes = 128)
                } catch (failure: Throwable) {
                    sessionFailure = "Model setup: $failure"
                    stop.latch("failure", sessionFailure!!, id)
                }
            }
            val stageCaptures = arrayOf(linkedMapOf<String,DagrEventStageOutput>(),linkedMapOf<String,DagrEventStageOutput>())
            fun eventRun(w: DagrLiveWindow, rgb: DagrRgbResult, enabled: Boolean): DagrEventResult {
                val capture = stageCaptures[if(enabled)1 else 0]
                capture.clear()
                return requireNotNull(pipeline).run(w.positions, w.polarity, rgb,
                    nativeBlockInputMode = true, nativeBlockBridgeMode = true,
                    deepPackedEpilogueMode = 128, detailedProfilingMode = false, detailedKernelProfilingMode = false,
                    fusedBlock1PrepareMode = false, fusedPoolTapPrepareMode = false,
                    graphFixedSpiralMode = false, block1Conv1LanesMode = 0, block1Conv2LanesMode = 0,
                    block1StaticChannelsMode = if (enabled) mode.staticChannels else mode.baseStatic,
                    vectorizedBlockValidationMode = enabled && mode.blockFinite,
                    vectorizedPoolEventValidationMode = enabled && mode.poolFinite,
                    layer2ShaderMode = if(mode.combined) 6 else if (enabled) mode.layer2Mode else 0,
                    nativeEventValidationMode = enabled && mode.combined,
                    poolPrepareAheadMode = if(enabled && mode.combined) 2 else 0,
                    validatedPoolHandoffMode = enabled && mode.validatedPoolHandoff,
                    poolTapCacheMode = false, residentPoolEventsMode = enabled && mode.residentPoolEvents,
                    poolTapVectorizedMode = enabled && mode.poolTapVectorized,
                    // Stage arrays are owned by these individual calls; retain references
                    // without modifying them. This observer deliberately changes timing,
                    // including block1 observation transport: diagnostic evidence only.
                    observer = if(stageProbe) { stage -> capture[stage.stage]=stage } else null)
            }
            fun handleWindow(w: DagrLiveWindow) {
                callbackCount++
                val record = windows.getOrPut(w.startUs) { AheadReplayWindowAudit(w.startUs) }
                record.emitted = true; record.emissionBatch = batchId; record.status = "emitted_pending"
                val row = record.data.put("nodes", w.polarity.size).put("generation", w.generation)
                    .put("samePositionPolarityAndRgbReferencesForBothArms", true)
                try {
                    val thermal = checkHeat(w.startUs)
                    val targetMs = (w.startUs + 25_000 - anchor) / 1000.0 - offsetMs
                    var ix = pts.binarySearch(targetMs); if (ix < 0) ix = -ix - 2
                    row.put("rgbTargetMs", targetMs).put("thermalBeforeWindow", thermal)
                    if (ix < 0 || targetMs > pts.last() + 100) {
                        record.status = "unpaired_rgb"; row.put("rgbIndex", JSONObject.NULL); return
                    }
                    row.put("rgbIndex", ix).put("rgbPtsMs", pts[ix])
                    if (stop.kind != null) {
                        record.status = if (stop.kind == "thermal") "thermal_skipped" else "failure_skipped"; return
                    }
                    val prepStart = System.nanoTime(); val prepCpu = Debug.threadCpuTimeNanos()
                    if (ix != frameIndex) {
                        requireNotNull(rgbFile).seek(ix.toLong() * frameBytes.size)
                        requireNotNull(rgbFile).readFully(frameBytes)
                        for (p in 0 until 320 * 215) for (c in 0..2)
                            chw[c * 320 * 215 + p] = (frameBytes[3 * p + c].toInt() and 255) / 255f
                        frameIndex = ix
                    }
                    val prepCpuNs = Debug.threadCpuTimeNanos() - prepCpu; val prepNs = System.nanoTime() - prepStart
                    val rgbStart = System.nanoTime(); val rgbCpu = Debug.threadCpuTimeNanos()
                    val rgb = requireNotNull(rgbRunner).run(chw)
                    val rgbCpuNs = Debug.threadCpuTimeNanos() - rgbCpu; val rgbNs = System.nanoTime() - rgbStart
                    row.put("rgbInputPrepareWallNs", prepNs).put("rgbInputPrepareThreadCpuNs", prepCpuNs)
                        .put("rgbCallerWallNs", rgbNs).put("rgbCallerThreadCpuNs", rgbCpuNs)
                        .put("rgbRunner", JSONObject().put("totalNs", rgb.totalNs).put("prepareNs", rgb.prepareNs)
                            .put("inferenceNs", rgb.inferenceNs).put("outputCopyNs", rgb.outputCopyNs).put("validationNs", rgb.validationNs))
                    if (!warmed && w.polarity.isNotEmpty()) {
                        for (i in 0 until 8) {
                            if (checkHeat(w.startUs) >= 3 || stop.kind != null) break
                            eventRun(w, rgb, i % 2 == 1); warmRuns++
                        }
                        warmed = warmRuns == 8
                        row.put("warmRunsOnThisWindow", warmRuns)
                    }
                    if (checkHeat(w.startUs) >= 3 || stop.kind != null) {
                        record.status = if (stop.kind == "thermal") "thermal_skipped" else "failure_skipped"; return
                    }
                    val aheadBefore=DagrGraphNative.poolPrepareAheadStats()
                    val orderAB = pairAttempts % 2 == 0L; val pairIndex = pairAttempts++
                    val enabled = booleanArrayOf(!orderAB, orderAB)
                    val results = arrayOfNulls<DagrEventResult>(2)
                    val wallBegin = LongArray(2) { -1 }; val wallEnd = LongArray(2) { -1 }
                    val cpuBegin = LongArray(2) { -1 }; val cpuEnd = LongArray(2) { -1 }
                    val thermalsBefore = IntArray(2) { -1 }; val thermalsAfter = IntArray(2) { -1 }
                    var armFailure: Throwable? = null
                    // No JSON, comparison, hashing, copies, disk work or postprocessing
                    // occurs between these two model calls. Arrays are allocated above.
                    for (arm in 0..1) {
                        thermalsBefore[arm] = power.currentThermalStatus
                        if (thermalsBefore[arm] >= 3) break
                        wallBegin[arm] = System.nanoTime(); cpuBegin[arm] = Debug.threadCpuTimeNanos()
                        try { results[arm] = eventRun(w, rgb, enabled[arm]) }
                        catch (failure: Throwable) { armFailure = failure }
                        finally {
                            cpuEnd[arm] = Debug.threadCpuTimeNanos(); wallEnd[arm] = System.nanoTime()
                        }
                        thermalsAfter[arm] = power.currentThermalStatus
                        if (armFailure != null || thermalsAfter[arm] >= 3) break
                    }
                    // All observer work begins after the two-arm interval (or a failed/heat stop).
                    row.put("pair", pairIndex).put("order", if (orderAB) "AB" else "BA")
                    val aheadAfter=DagrGraphNative.poolPrepareAheadStats()
                    row.put("aheadUsageBefore",JSONArray(aheadBefore)).put("aheadUsageAfter",JSONArray(aheadAfter))
                    if(mode.combined && results.all { it!=null }) check((0..4).all { aheadAfter[it]-aheadBefore[it]==if(w.polarity.isNotEmpty() && it<=2) 1L else 0L })
                    val captures = JSONArray(); row.put("arms", captures)
                    for (i in 0..1) {
                        val result = results[i]
                        val capture = JSONObject().put("arm", if (enabled[i]) "B" else "A").put("enabled", enabled[i])
                            .put("actualMode", if (enabled[i]) mode.json() else mode.reference().json())
                            .put("thermalBefore", thermalsBefore[i]).put("thermalAfter", thermalsAfter[i])
                            .put("started", wallBegin[i] >= 0).put("completed", result != null)
                            .put("callerWallBeginNs", wallBegin[i]).put("callerWallEndNs", wallEnd[i])
                            .put("callerCpuBeginNs", cpuBegin[i]).put("callerCpuEndNs", cpuEnd[i])
                        if (wallEnd[i] >= 0) capture.put("callerWallNs", wallEnd[i] - wallBegin[i])
                            .put("callerThreadCpuNs", cpuEnd[i] - cpuBegin[i])
                        if (result != null) capture.put("pipelineWallNs", result.wallNs).put("eventGpuNs", result.gpuNs)
                            .put("observerNs", result.observerNs).put("stages", replaySelectedStages(result))
                            .put("poolNodeCounts", JSONArray(result.poolNodeCounts)).put("poolEdgeCounts", JSONArray(result.poolEdgeCounts))
                        captures.put(capture)
                    }
                    if (thermalsBefore.any { it >= 3 } || thermalsAfter.any { it >= 3 })
                        stop.latch("thermal", "Thermal status reached severe during paired event calls", id, w.startUs)
                    if (armFailure != null) {
                        record.status = "model_failed"; row.put("failure", armFailure.toString())
                        stop.latch("failure", armFailure.toString(), id, w.startUs); return
                    }
                    if (results.any { it == null }) {
                        record.status = "thermal_partial_pair"; return
                    }
                    val a = requireNotNull(results[if (orderAB) 0 else 1])
                    val b = requireNotNull(results[if (orderAB) 1 else 0])
                    val validTiming = results.indices.all { i ->
                        val result = requireNotNull(results[i])
                        val callerWall = wallEnd[i] - wallBegin[i]; val callerCpu = cpuEnd[i] - cpuBegin[i]
                        callerWall >= 0 && callerCpu >= 0 && callerCpu <= callerWall + 100_000 &&
                            (stageProbe || result.observerNs == 0L) && result.wallNs >= 0 && result.gpuNs >= 0 &&
                            result.timings.all { t -> t.wallNs >= 0 && t.engineWallNs >= 0 && t.prepareNs >= 0 &&
                                t.dispatchWallNs >= 0 && t.gpuNs >= 0 && t.readbackNs >= 0 }
                    }
                    row.put("timingBoundaryChecksPassed", validTiming)
                    if (!validTiming) {
                        record.status = "timing_invalid"
                        stop.latch("failure", "Observer/negative duration/CPU clock boundary invalid", id, w.startUs); return
                    }
                    val comparison = replayCompareHeads(a, b, rgb)
                    if(stageProbe) {
                        val changes=JSONArray()
                        for((name,left) in stageCaptures[0]) {
                            val right=stageCaptures[1][name]
                            if(right==null) { changes.put(JSONObject().put("stage",name).put("missing",true));continue }
                            var firstValue=-1;var changedValues=0;var maxAbs=0f
                            val shape=left.values.size==right.values.size
                            if(shape) for(i in left.values.indices) if(left.values[i].toRawBits()!=right.values[i].toRawBits()) {
                                if(firstValue<0)firstValue=i;changedValues++
                                maxAbs=maxOf(maxAbs,abs(left.values[i]-right.values[i]))
                            }
                            val positionChanges=IntArray(3)
                            if(left.positions.size==right.positions.size) for(i in left.positions.indices)
                                if(left.positions[i].toRawBits()!=right.positions[i].toRawBits())positionChanges[i%3]++
                            val graphExact=left.edges.contentEquals(right.edges)
                            val item=JSONObject().put("stage",name).put("sameValueShape",shape)
                                .put("changedValues",changedValues).put("maxValueAbs",maxAbs.toDouble())
                                .put("firstValueIndex",firstValue).put("positionChangedByDimension",JSONArray(positionChanges))
                                .put("edgesExact",graphExact).put("nodesA",left.nodeCount).put("nodesB",right.nodeCount)
                            if(firstValue>=0)item.put("aValueBits",left.values[firstValue].toRawBits())
                                .put("bValueBits",right.values[firstValue].toRawBits())
                            changes.put(item)
                        }
                        row.put("stageProbe",changes)
                    }
                    row.put("headComparison", comparison)
                    if (!comparison.getBoolean("bitExactAndFinite")) {
                        record.status = "head_mismatch"
                        stop.latch("failure", "Event heads differ for matched input window ${w.startUs}", id, w.startUs); return
                    }
                    // Postprocessing runs once per result only after both event arms and
                    // the head check. Execution order follows the same alternating arms.
                    for (i in 0..1) {
                        val result = requireNotNull(results[i])
                        val postStart = System.nanoTime(); val postCpu = Debug.threadCpuTimeNanos()
                        val fused = result.heads.zip(rgb.heads).map { (event, image) -> DagrHeadPostprocessor.fuseAligned(event, image) }
                        val detections = DagrHeadPostprocessor.decode(fused, 320, 215, confidenceThreshold = .3f)
                        val postCpuNs = Debug.threadCpuTimeNanos() - postCpu; val postNs = System.nanoTime() - postStart
                        val callerNs = wallEnd[i] - wallBegin[i]; val callerCpuNs = cpuEnd[i] - cpuBegin[i]
                        val combined = prepNs + rgbNs + callerNs + postNs
                        captures.getJSONObject(i).put("postWallNs", postNs).put("postThreadCpuNs", postCpuNs)
                            .put("detections", detections.size).put("sharedRgbPrepareEventPostNs", combined)
                            .put("eventOnly50ms", callerNs <= AHEAD_REPLAY_BUDGET_NS)
                            .put("sharedRgbEventPost50ms", combined <= AHEAD_REPLAY_BUDGET_NS)
                    }
                    // Both post calls must finish before either arm receives budget credit.
                    for (i in 0..1) {
                        val capture = captures.getJSONObject(i); val result = requireNotNull(results[i])
                        arms[if (enabled[i]) 1 else 0].add(wallEnd[i] - wallBegin[i], cpuEnd[i] - cpuBegin[i],
                            result.gpuNs, capture.getLong("sharedRgbPrepareEventPostNs"))
                    }
                    record.status = "compared"; compared++
                    if (w.polarity.isNotEmpty()) nonEmptyCompared++
                } catch (failure: Throwable) {
                    record.status = "callback_failed"; row.put("failure", failure.toString())
                    stop.latch("failure", failure.toString(), id, w.startUs)
                    // Catch here, not around offer: production counters commit only after
                    // emit callbacks return. RAW audit must continue after model failure.
                }
            }
            val decoder = Evt3Decoder(anchor)
            val rawBytes = ByteArray(16_384); val xy = IntArray(AHEAD_REPLAY_CAPACITY); val ts = IntArray(AHEAD_REPLAY_CAPACITY)
            report.put("phase", "decoding_and_pairing"); save(false)
            while (totals.bytesRead < bytesExpected) {
                val before = totals.copy()
                val length = minOf(rawBytes.size.toLong(), bytesExpected - totals.bytesRead).toInt()
                val readStart = System.nanoTime(); val readCpu = Debug.threadCpuTimeNanos()
                raw.readFully(rawBytes, 0, length)
                totals.rawReadCpuNs += Debug.threadCpuTimeNanos() - readCpu
                totals.rawReadWallNs += System.nanoTime() - readStart; totals.bytesRead += length
                val decodeStart = System.nanoTime(); val decodeCpu = Debug.threadCpuTimeNanos()
                val count = decoder.decode(rawBytes, length, xy, ts)
                totals.decodeCpuNs += Debug.threadCpuTimeNanos() - decodeCpu
                totals.decodeWallNs += System.nanoTime() - decodeStart; totals.decodedEvents += count
                val touched = ArrayList<AheadReplayWindowAudit>()
                val emittedThisBatch = ArrayList<AheadReplayWindowAudit>()
                if (count > 0) {
                    val auditStart = System.nanoTime(); val auditCpu = Debug.threadCpuTimeNanos()
                    if (first < 0) first = ts[0].toLong()
                    var active: AheadReplayWindowAudit? = null
                    for (i in 0 until count) {
                        val t = ts[i].toLong()
                        if (last >= 0 && t < last) regressions++
                        last = t
                        check(t >= first) { "RAW timestamps precede first epoch" }
                        val start = if (active != null && t >= active.startUs && t < active.startUs + AHEAD_REPLAY_WINDOW_US)
                            active.startUs else first + ((t - first) / AHEAD_REPLAY_WINDOW_US) * AHEAD_REPLAY_WINDOW_US
                        if (active?.startUs != start) {
                            active = windows.getOrPut(start) { AheadReplayWindowAudit(start) }
                            if (active.lastBatch != batchId) touched.add(active)
                            if (active.firstBatch < 0) { active.firstBatch = batchId; active.producerBefore = before }
                            active.lastBatch = batchId
                        }
                        requireNotNull(active).rawEvents++
                    }
                    totals.timestampAuditCpuNs += Debug.threadCpuTimeNanos() - auditCpu
                    totals.timestampAuditWallNs += System.nanoTime() - auditStart
                    val builderBefore = builder.stats(); val offerCpu = Debug.threadCpuTimeNanos()
                    var callbackCpuNs = 0L
                    builder.offer(xy, ts, count, roi, System.nanoTime()) { window ->
                        val callbackCpu = Debug.threadCpuTimeNanos()
                        try {
                            handleWindow(window)
                            emittedThisBatch.add(windows.getValue(window.startUs))
                        }
                        finally { callbackCpuNs += Debug.threadCpuTimeNanos() - callbackCpu }
                    }
                    val offerCpuNs = Debug.threadCpuTimeNanos() - offerCpu
                    val builderAfter = builder.stats()
                    val offerNs = builderAfter.offerNs - builderBefore.offerNs
                    val emitNs = builderAfter.emitNs - builderBefore.emitNs
                    check(offerNs >= emitNs && offerCpuNs >= callbackCpuNs) { "Producer timer boundary is invalid" }
                    totals.builderOfferWallNs += offerNs; totals.builderExclusiveWallNs += offerNs - emitNs
                    totals.builderExclusiveCpuNs += offerCpuNs - callbackCpuNs
                    totals.builderCopyWallNs += builderAfter.copyNs - builderBefore.copyNs
                    totals.builderCallbackWallNs += emitNs; totals.builderCallbackCpuNs += callbackCpuNs
                }
                val after = totals.copy(); touched.forEach { it.producerAfter = after }
                // The just-emitted old window may close on a batch containing only next-window events.
                for (emitted in emittedThisBatch) emitted.data.put("producerAfterEmissionBatch", after.json())
                batchId++
                if (completeGrids() >= nextSaveGrid) {
                    save(false); nextSaveGrid = (completeGrids() / 100 + 1) * 100
                    println("KERNEL_AHEAD_REPLAY_PROGRESS $id grids=${completeGrids()} compared=$compared rejected=${builder.rejectedWindows} stop=${stop.kind}")
                }
            }
            eof = raw.filePointer == raw.length() && totals.bytesRead == bytesExpected
            rawMatched = eof && totals.decodedEvents == expected[0] && first == expected[1] && last == expected[2] &&
                regressions == 0L && builder.stats().invalidTimestamps == 0L && builder.stats().eventsOffered == totals.decodedEvents
            report.put("phase", "raw_audit_finished")
        } catch (failure: Throwable) {
            sessionFailure = failure.toString(); stop.latch("failure", sessionFailure!!, id)
        } finally {
            // Closing failures also produce a not-accepted receipt, without erasing the
            // RAW/window evidence already collected from an earlier error.
            for (close in listOf<() -> Unit>({ pipeline?.close() }, { rgbRunner?.close() }, { raw?.close() }, { rgbFile?.close() })) {
                try { close() } catch (failure: Throwable) {
                    sessionFailure = listOfNotNull(sessionFailure, "Cleanup: $failure").joinToString("; ")
                    stop.latch("failure", failure.toString(), id)
                }
            }
            save(true)
        }
        println("KERNEL_AHEAD_REPLAY_RESULT $id accepted=$accepted raw=$eof compared=$compared denominator=${completeGrids()} stop=${stop.kind}")
        return accepted
    }
}

private fun replaySelectedStages(result: DagrEventResult): JSONArray {
    val names = setOf("block1_native_prepare", "block1", "pool1_image", "pool2", "pool3", "pool4",
        "layer2", "layer3", "layer4", "layer5", "head1_prepare", "head2_prepare", "head1_batch", "head2_batch")
    val seen = HashMap<String, Int>(); val rows = JSONArray()
    for (t in result.timings) {
        val occurrence = seen[t.stage] ?: 0; seen[t.stage] = occurrence + 1
        if (t.stage !in names) continue
        rows.put(JSONObject().put("stage", t.stage).put("occurrence", occurrence)
            .put("wallNs", t.wallNs).put("engineWallNs", t.engineWallNs).put("prepareNs", t.prepareNs)
            .put("dispatchWallNs", t.dispatchWallNs).put("gpuNs", t.gpuNs).put("readbackNs", t.readbackNs))
    }
    return rows
}

private fun replayCompareHeads(a: DagrEventResult, b: DagrEventResult, rgb: DagrRgbResult): JSONObject {
    val rows = JSONArray()
    var passed = a.heads.size == 2 && b.heads.size == 2 && rgb.heads.size == 2
    for (scale in 0 until minOf(a.heads.size, b.heads.size)) {
        val aa = a.heads[scale]; val bb = b.heads[scale]
        val image = rgb.heads.getOrNull(scale)
        val shapeMatch = aa.height == bb.height && aa.width == bb.width && aa.stride == bb.stride && aa.classes == bb.classes &&
            image != null && aa.height == image.height && aa.width == image.width && aa.stride == image.stride && aa.classes == image.classes
        if (!shapeMatch) passed = false
        for ((name, arrays) in listOf("cls" to (aa.cls to bb.cls), "reg" to (aa.reg to bb.reg), "obj" to (aa.obj to bb.obj))) {
            val (x, y) = arrays
            var changed = 0; var nonfinite = 0; var firstMismatch = -1; var maxAbs = 0.0
            for (i in 0 until minOf(x.size, y.size)) {
                if (!x[i].isFinite() || !y[i].isFinite()) nonfinite++
                else maxAbs = maxOf(maxAbs, abs(x[i].toDouble() - y[i].toDouble()))
                if (x[i].toRawBits() != y[i].toRawBits()) { changed++; if (firstMismatch < 0) firstMismatch = i }
            }
            val aliases = x === y
            val exact = shapeMatch && x.size == y.size && changed == 0 && nonfinite == 0 && !aliases
            if (!exact) passed = false
            rows.put(JSONObject().put("scale", scale).put("tensor", name).put("aElements", x.size).put("bElements", y.size)
                .put("changedBits", changed).put("nonfiniteElements", nonfinite).put("firstMismatch", firstMismatch)
                .put("maxAbs", maxAbs).put("sameArrayReference", aliases).put("headShapeMatches", shapeMatch)
                .put("bitExactAndFinite", exact))
        }
    }
    return JSONObject().put("aScaleCount", a.heads.size).put("bScaleCount", b.heads.size).put("rgbScaleCount", rgb.heads.size)
        .put("bitExactAndFinite", passed).put("tensors", rows)
}
