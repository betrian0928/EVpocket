package com.example.handyevent

import android.content.Context
import android.util.Log
import org.json.JSONObject
import org.json.JSONArray
import java.io.File
import java.security.MessageDigest

internal data class DagrLiveWork(val window: DagrLiveWindow, val frame: OwnedRgbFrame,
    val roi: DagrLiveRoi, val rgbReceivedNs: Long, val rgbCaptureHostNs: Long? = null)

internal data class DagrLiveResult(val rgb: RgbDetectionObservation, val event: AlgorithmFrame,
    val gpuNs: Long, val processingNs: Long, val eventNodes: Int)

internal interface DagrLiveInference : AutoCloseable { fun process(work: DagrLiveWork): DagrLiveResult }

/** Output of the RGB stage, handed from the RGB worker to the event worker. */
internal class DagrLiveRgbStage(val work: DagrLiveWork, val input: DagrImageInput, val image: DagrRgbResult,
    val beginNs: Long, val preprocessedNs: Long, val imageDoneNs: Long, val qnnPostRunMode: String? = null, val rgbCacheHit: Boolean = false, val rgbReadyNs: Long = imageDoneNs)

/**
 * Two-stage form of [DagrLiveInference]: [prepareRgb] (preprocess + ORT) runs on the RGB
 * worker while [processEvents] (event branch, fusion, decode) of the PREVIOUS window runs on
 * the event worker, so the window cadence is bounded by the slower stage instead of their sum.
 * Each stage is thread-confined to its worker; the two never run the same window at once.
 */
internal interface DagrLiveStagedInference : DagrLiveInference {
    fun prepareRgb(work: DagrLiveWork): DagrLiveRgbStage
    fun processEvents(stage: DagrLiveRgbStage): DagrLiveResult
    override fun process(work: DagrLiveWork): DagrLiveResult = processEvents(prepareRgb(work))
}

/** RGB-only output owns its feature arrays and never fabricates an event timestamp. */
internal class DagrLiveRgbFrameStage(val frame: OwnedRgbFrame, val roi: DagrLiveRoi,
    val input: DagrImageInput, val image: DagrRgbResult, val observation: RgbDetectionObservation,
    val readyNs: Long, val qnnPostRunMode: String? = null)
internal interface DagrLiveRgbPrefetchInference : DagrLiveStagedInference {
    fun prepareRgbFrame(frame: OwnedRgbFrame, roi: DagrLiveRoi): DagrLiveRgbFrameStage
}

/** The RGB stage owns the ORT session, the event stage the Vulkan pipeline; both are created
 * and closed by the session's workers. No EventDetector/YOLO fallback. */
internal class DagrLiveProcessor(context: Context, private val interframe: Boolean = false,
    private val poolPrepareAheadMode: Int = 0, private val validatedTransfer: Boolean = false,
    private val interframePrototypeMode: Int = 0, private val threadAttribution: Boolean = false, private val retainNativeCapacity: Boolean = false, private val splitInputEpochs: Boolean = false, private val hostTransferMode: Int = 0, private val nativeTailMode: Int = 0) : DagrLiveRgbPrefetchInference {
    internal var lastThreadAttribution: JSONObject? = null; private set
    private val detailedProfiling = DagrDiagnostics.enabled(context)
    private val rgb: DagrRgbRunner
    val rgbBackend: DagrRgbBackend get() = rgb.requestedBackend
    private val event: DagrEventPipeline
    private val poolImageSamplingEnabled = true
    // Same RAW window, strict input bits and topology, alternating A/B device test:
    // direct input preparation + native block1/pool1 handoff reduce host allocations.
    private val nativeBlockDirectEnabled = true
    // 2026-09-07 fixed recorded A/B: unchanged stage/head bits; lower GPU and wall time.
    private val deepPackedEpilogueLanes = 128
    // 2026-09-08 repeated matched-input A/B: exact heads and lower block1 GPU time.
    // Native dispatch guards the 19->16 / 16->16 shapes and keeps the generic fallback.
    private val block1StaticChannelsEnabled = true
    // 2026-09-08: four fixed-input repeats reduce layer2 GPU by 0.94-0.98 ms;
    // both complete recordings preserve 933 matched windows / 5598 head tensors bitwise.
    // Only the second convolution and residual tail are fused; other shapes stay generic.
    // This accepts a GPU-stage improvement, not a whole-window realtime/thermal claim.
    private val layer2ShaderMode = 6
    // Each field is confined to its existing worker. RGB results own their arrays,
    // so a subsequent RGB inference cannot mutate an in-flight event stage's maps.
    private var cachedRgbStage: DagrLiveRgbStage? = null
    private var previousEventWork: DagrLiveWork? = null
    private var sequence = 0L
    init {
        require(interframePrototypeMode in 0..3)
        require(hostTransferMode in 0..3)
        require(nativeTailMode in 0..2)
        require(!splitInputEpochs || (interframe && interframePrototypeMode>=1))
        require(!retainNativeCapacity || (interframe && interframePrototypeMode>=1))
        require(interframePrototypeMode!=3 || (interframe && validatedTransfer && poolPrepareAheadMode==0))
        val model = File(context.filesDir, "dagr-rgb/dagr_rgb.onnx")
        require(model.isFile) { "完整 DAGr 图像模型尚未安装" }
        val digest = MessageDigest.getInstance("SHA-256")
        model.inputStream().use { input ->
            val buffer = ByteArray(65536)
            while (true) { val n = input.read(buffer); if (n < 0) break; digest.update(buffer, 0, n) }
        }
        require(digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) } ==
            "e0dbff59236769ee178b5a8d29675502495b22c05d68c9c3178e491af8aac8a9") { "DAGr 图像模型校验失败" }
        // Deployment choice (2026-09-06): the RGB subnetwork runs on the NPU (QNN / HTP, fp16)
        // when this build and device provide it; otherwise the CPU provider. The actual
        // backend and any fallback reason are logged with every window.
        DagrQnnEnvironment.prepare(context.applicationContext)
        rgb = DagrRgbRunner.open(model, threads = 4,
            preference = listOf(DagrRgbBackend.QNN, DagrRgbBackend.XNNPACK, DagrRgbBackend.CPU),
            qnn = DagrQnnOptions(performanceMode = "sustained_high_performance",
                strict = true,
                contextCache = File(context.filesDir, "dagr-rgb/dagr_rgb_qnn_ctx.onnx")))
        Log.i("DagrLive", "DAGR_RGB_BACKEND_JSON " + JSONObject().put("requested", "QNN")
            .put("actual", rgb.requestedBackend.name).put("sessionCreateNs", rgb.sessionCreateNs)
            .put("contextCacheHit", rgb.contextCacheHit).put("fallbackReasons", JSONArray(rgb.fallbackReasons))
            .put("strictHtp", rgb.requestedBackend == DagrRgbBackend.QNN)
            .put("cacheRecoveryReason", rgb.cacheRecoveryReason)
            .put("providers", JSONArray(rgb.availableProviders)))
        try { event = DagrEventPipeline(context.assets, DagrCheckpointSource(context.assets),
            reuseBuffers=true, residentStages=true, residentDescriptors=true, batchHeads=true,
            poolImageSampling=poolImageSamplingEnabled,
            nativeBlockInput=nativeBlockDirectEnabled, nativeBlockBridge=nativeBlockDirectEnabled,
            deepPackedEpilogueLanes=deepPackedEpilogueLanes, detailedProfiling=detailedProfiling) }
        catch (t: Throwable) { rgb.close(); throw t }
    }
    override fun prepareRgbFrame(frame: OwnedRgbFrame, roi: DagrLiveRoi): DagrLiveRgbFrameStage {
        val begin=System.nanoTime()
        val input=DagrImagePreprocessor.prepare(frame,roi.imageRoi(frame))
        val preprocessed=System.nanoTime()
        val postMode=if(rgb.requestedBackend==DagrRgbBackend.QNN)DagrThermalPolicy.qnnPostRunMode() else null
        val image=rgb.run(input.bgrChw,postRunPerformanceMode=postMode)
        val inferred=System.nanoTime()
        val boxes=DagrHeadPostprocessor.decode(image.heads,320,215,confidenceThreshold=.3f).mapNotNull { d ->
            input.transform.clipToSourceRoi(input.transform.modelToSource(AlgorithmBox(d.x1,d.y1,d.x2,d.y2)))?.let { b ->
                AlgorithmDetection(d.classId,when(d.classId){0->"car";1->"pedestrian";else->error("Unknown DAGr class")},d.score,b)
            }
        }
        val ready=System.nanoTime()
        val observation=RgbDetectionObservation(frame.streamGeneration,frame.timestampNs,frame.timestampSource,
            SensorGeometry(frame.sourceWidth,frame.sourceHeight),boxes,ready-begin,frame.previewTransform)
        Log.i("DagrLive","DAGR_INTERFRAME_RGB_JSON "+JSONObject().put("rgbTimestampNs",frame.timestampNs)
            .put("rgbGeneration",frame.streamGeneration).put("beginNs",begin).put("readyNs",ready)
            .put("preprocessNs",preprocessed-begin).put("rgbWallNs",inferred-preprocessed)
            .put("inferenceNs",image.inferenceNs).put("postprocessNs",ready-inferred)
            .put("rgbBackend",rgb.requestedBackend.name).put("detections",boxes.size))
        return DagrLiveRgbFrameStage(frame,roi,input,image,observation,ready,postMode)
    }

    override fun prepareRgb(work: DagrLiveWork): DagrLiveRgbStage {
        val begin = System.nanoTime()
        val frame = work.frame
        val cached=cachedRgbStage
        if(interframe && cached != null && cached.work.frame === frame && cached.work.roi==work.roi) {
            return DagrLiveRgbStage(work,cached.input,cached.image,begin,begin,begin,cached.qnnPostRunMode,true)
        }
        val input = DagrImagePreprocessor.prepare(frame, work.roi.imageRoi(frame))
        val preprocessed = System.nanoTime()
        val postRunMode = if (rgb.requestedBackend == DagrRgbBackend.QNN) DagrThermalPolicy.qnnPostRunMode() else null
        val imageOutput = rgb.run(input.bgrChw, postRunPerformanceMode = postRunMode)
        return DagrLiveRgbStage(work, input, imageOutput, begin, preprocessed, System.nanoTime(), postRunMode).also { if(interframe)cachedRgbStage=it }
    }

    val nativeTailStats: JSONObject get()=JSONObject().put("calls",event.interframeNativeTailCalls)
        .put("fallbacks",event.interframeNativeTailFallbacks).put("prunedLayers",event.interframeNativeTailPrunedLayers)

    override fun processEvents(stage: DagrLiveRgbStage): DagrLiveResult {
        val work = stage.work; val frame = work.frame; val input = stage.input; val imageOutput = stage.image
        val begin = stage.beginNs; val preprocessed = stage.preprocessedNs; val imageDone = stage.imageDoneNs
        lastThreadAttribution=null
        val threadBefore=if(threadAttribution)DagrImageNative.currentThreadExecution() else null
        event.interframeThreadDiagnostics=threadAttribution
        val eventBegin = System.nanoTime()
        val eventCpuBegin = if (detailedProfiling) android.os.Debug.threadCpuTimeNanos() else 0L
        val previous=previousEventWork
        val sameInputEpoch=interframe && previous != null && previous.window.generation==work.window.generation &&
            previous.window.startUs==work.window.startUs && previous.roi==work.roi &&
            previous.window.endUs<work.window.endUs
        val sameEpoch=sameInputEpoch && previous!!.frame === work.frame
        previousEventWork=null
        event.interframePrefixReuse=sameEpoch
        event.interframeNativeTail=nativeTailMode>0
        event.interframeVerifiedPrefixWork=nativeTailMode==2
        event.interframeTopologyWitness=hostTransferMode and 2 != 0
        event.interframeInputPrefixReuse=splitInputEpochs && sameInputEpoch
        event.interframeRetainNativeCapacity=retainNativeCapacity
        event.interframeHostPrefixReuse=interframe
        event.interframePoolImagePrefixReuse=interframe
        event.interframeNativeInputCache=interframe && interframePrototypeMode>0
        event.interframePoolMaxIncremental=interframe && interframePrototypeMode>=2
        event.interframeLayerPruning=interframe && interframePrototypeMode>=2
        event.interframeNativeEquality=interframe && interframePrototypeMode==3
        val eventOutput = event.run(work.window.positions, work.window.polarity, imageOutput,
            block1StaticChannelsMode = block1StaticChannelsEnabled, layer2ShaderMode = layer2ShaderMode,
            poolOutputRegionMode=hostTransferMode and 1 != 0,
            poolPrepareAheadMode=poolPrepareAheadMode,vectorizedBlockValidationMode=validatedTransfer,
            validatedPoolHandoffMode=validatedTransfer,residentPoolEventsMode=validatedTransfer,
            nativeEventValidationMode=validatedTransfer,
            poolArithmeticVectorizedMode=interframe && interframePrototypeMode==3)
        if(interframe)previousEventWork=work
        val eventCpuDone = if (detailedProfiling) android.os.Debug.threadCpuTimeNanos() else 0L
        val eventDone = System.nanoTime()
        val fused = eventOutput.heads.zip(imageOutput.heads).map { (a, b) -> DagrHeadPostprocessor.fuseAligned(a, b) }
        val detections = DagrHeadPostprocessor.decode(fused, 320, 215, confidenceThreshold = .3f)
        fun detection(d: DagrDetection, box: AlgorithmBox) = AlgorithmDetection(d.classId,
            when (d.classId) { 0 -> "car"; 1 -> "pedestrian"; else -> error("Unknown DAGr class") }, d.score, box)
        val rgbBoxes = detections.mapNotNull { d ->
            input.transform.clipToSourceRoi(input.transform.modelToSource(AlgorithmBox(d.x1, d.y1, d.x2, d.y2)))
                ?.let { detection(d, it) }
        }
        val eventBoxes = detections.mapNotNull { d ->
            work.roi.modelToEvent(AlgorithmBox(d.x1, d.y1, d.x2, d.y2))?.let { detection(d, it) }
        }
        val coreDone = System.nanoTime()
        if(threadBefore!=null) {
            val threadAfter=DagrImageNative.currentThreadExecution()
            lastThreadAttribution=JSONObject().put("before",JSONArray(threadBefore.toList())).put("after",JSONArray(threadAfter.toList()))
                .put("scope","Event run, fusion, decode and projection; excludes diagnostic JSON assembly and Log output after this clock. Phase clocks add overhead. No physical USB timing.")
                .put("sameEpoch",sameEpoch).put("threadPhases",JSONArray(event.interframeThreadPhases.map {t->
                    JSONObject().put("stage",t.stage).put("before",JSONArray(t.before.toList())).put("after",JSONArray(t.after.toList()))
                })).put("stages",JSONArray(eventOutput.timings.map {t->JSONObject().put("stage",t.stage)
                    .put("wallNs",t.wallNs).put("gpuNs",t.gpuNs).put("engineWallNs",t.engineWallNs)
                    .put("prepareNs",t.prepareNs).put("dispatchWallNs",t.dispatchWallNs).put("readbackNs",t.readbackNs)}))
        }
        val coreCpuDone = if (detailedProfiling) android.os.Debug.threadCpuTimeNanos() else 0L
        val wall = coreDone - begin
        // Both overlays project ONE fused prediction through the explicit coarse mapping.
        // Their equality is never used as evidence of cross-camera instance recognition.
        val result = DagrLiveResult(RgbDetectionObservation(frame.streamGeneration, frame.timestampNs,
            frame.timestampSource, SensorGeometry(frame.sourceWidth, frame.sourceHeight), rgbBoxes, wall, frame.previewTransform),
            AlgorithmFrame(if(interframe)"dagr_interframe_fused_coarse_roi" else "dagr_s_50_fused_coarse_roi", work.window.generation, work.window.startUs,
                work.window.endUs, work.roi.regions.eventGeometry, eventBoxes, wall / 1_000_000),
            eventOutput.gpuNs, wall, work.window.polarity.size)
        Log.i("DagrLive", "DAGR_LIVE_JSON " + JSONObject().put("backend", "dagr_s_50_rgb_ort_event_vulkan")
            .put("rgbBackend", rgb.requestedBackend.name)
            .put("interframe",interframe).put("rgbCacheHit",stage.rgbCacheHit)
            .put("interframePrototypeMode",interframePrototypeMode)
            .put("nativeInputCacheStats",if(interframePrototypeMode>0)org.json.JSONArray(DagrImageNative.block1NativeInputCacheStats().toList()) else JSONObject.NULL)
            .put("poolMaxStats",if(interframePrototypeMode>=2)org.json.JSONArray(DagrGraphNative.poolMaxStats().toList()) else JSONObject.NULL)
            .put("prunedLayers",event.interframePrunedLayers)
            .put("nativeEqualityCalls",event.interframeNativeEqualityCalls)
            .put("poolArithmeticVectorized",interframe && interframePrototypeMode==3)
            .put("rgbReadyNs",stage.rgbReadyNs)
            .put("rgbInferenceExecutedNs",if(stage.rgbCacheHit)0L else imageOutput.inferenceNs)
            .put("eventPrefixUs",work.window.endUs-work.window.startUs)
            .put("sameEventEpoch",sameEpoch).put("hostTransferMode",hostTransferMode).put("sameInputEpoch",sameInputEpoch).put("splitInputEpochs",splitInputEpochs).put("retainNativeCapacity",retainNativeCapacity)
            .put("rgbQnnPostRunMode", stage.qnnPostRunMode ?: JSONObject.NULL)
            .put("nodes", result.eventNodes).put("gpuNs", result.gpuNs).put("processingNs", wall)
            .put("rgbInferenceNs", imageOutput.inferenceNs).put("detections", detections.size)
            .put("imagePreprocessNs", preprocessed - begin).put("rgbTotalNs", imageDone - preprocessed)
            .put("rgbPrepareNs",imageOutput.prepareNs).put("rgbCopyNs",imageOutput.outputCopyNs)
            .put("rgbValidationNs",imageOutput.validationNs).put("rgbInputCopyNs",imageOutput.inputCopyNs)
            .put("rgbTensorCreateNs",imageOutput.tensorCreateNs)
            .put("rgbOutputArraysTaken",imageOutput.outputArraysTaken)
            .put("eventResidentDescriptors",true).put("eventBatchHeads",true)
            .put("eventPoolImageSampling",poolImageSamplingEnabled)
            .put("eventNativeBlockDirect",nativeBlockDirectEnabled).put("eventDirectBlockBytes",event.directBlockBytes)
            .put("eventDeepPackedEpilogueLanes",deepPackedEpilogueLanes)
            .put("eventBlock1StaticChannels",block1StaticChannelsEnabled)
            .put("eventLayer2ShaderMode",layer2ShaderMode)
            .put("eventPoolImageGpuUsed",eventOutput.poolImageStats?.gpuUsed ?: JSONObject.NULL)
            .put("eventPoolImageFallbackMask",eventOutput.poolImageStats?.fallbackReasonMask ?: JSONObject.NULL)
            .put("eventPoolImageHostWriteBytes",eventOutput.poolImageStats?.activeHostWriteBytes ?: JSONObject.NULL)
            .put("eventPoolImageTapsNs",eventOutput.poolImageStats?.tapsNs ?: JSONObject.NULL)
            .put("eventPoolImageCpuSampleNs",eventOutput.poolImageStats?.cpuSampleNs ?: JSONObject.NULL)
            .put("eventWallNs",eventDone-eventBegin).put("stageGapNs",eventBegin-imageDone)
            // Same host monotonic clock as decode arrival; not sensor exposure latency.
            .put("eventStartAfterArrivalNs", eventBegin - work.window.receivedNs)
            .put("completedAfterArrivalNs", begin + wall - work.window.receivedNs)
            .put("postprocessNs",begin+wall-eventDone)
            .put("eventGeneration", work.window.generation).put("rgbGeneration", frame.streamGeneration)
            .put("windowStartUs", work.window.startUs).put("windowEndUs", work.window.endUs)
            .put("arrivalDifferenceNs", work.window.receivedNs - work.rgbReceivedNs)
            .put("rgbDeliveryNs",work.rgbCaptureHostNs?.let { work.rgbReceivedNs-it })
            .put("estimatedPairOffsetNs",work.rgbCaptureHostNs?.let { work.window.receivedNs-(work.window.endUs-work.window.startUs)*1000L-it })
            .put("spatialEvidence", "manual_rectangular_roi_approximation")
            .put("temporalEvidence", if(work.rgbCaptureHostNs!=null)
                "rgb_realtime_capture_event_arrival_usb_delay_unknown" else "host_arrival_only_sensor_skew_unknown"))
        val extraDiagnostics = sequence++ % 20 == 0L
        if (extraDiagnostics) {
            // Compare the SAME input pair. Diagnostic scores are not ground truth or an alternate output.
            val rgbOnly = DagrHeadPostprocessor.decode(imageOutput.heads,320,215,confidenceThreshold=.05f)
            val lowFused = DagrHeadPostprocessor.decode(fused,320,215,confidenceThreshold=.05f)
            fun boxes(list: List<DagrDetection>) = JSONArray(list.take(12).map { d -> JSONObject()
                .put("class",d.classId).put("score",d.score.toDouble())
                .put("box",JSONArray(listOf(d.x1,d.y1,d.x2,d.y2))) })
            Log.i("DagrLive", "DAGR_LIVE_DIAGNOSTIC_JSON " + JSONObject().put("windowStartUs",work.window.startUs)
                .put("rgbOnlyCandidates",boxes(rgbOnly)).put("fusedCandidates",boxes(lowFused))
                .put("displayThreshold",.3).put("spatialMapping","manual_roi"))
            // Each record stays below logcat's payload limit even with many candidates/stages.
            eventOutput.timings.forEach { t ->
                Log.i("DagrLive", "DAGR_LIVE_STAGE_JSON " + JSONObject().put("windowStartUs",work.window.startUs)
                    .put("stage",t.stage).put("wallNs",t.wallNs).put("gpuNs",t.gpuNs).put("prepareNs",t.prepareNs)
                    .put("dispatchWallNs",t.dispatchWallNs).put("readbackNs",t.readbackNs)
                    .put("engineWallNs",t.engineWallNs).put("threadCpuNs",t.threadCpuNs ?: JSONObject.NULL)
                    .put("poolProfile", t.poolProfile?.let { JSONArray(it.toList()) } ?: JSONObject.NULL))
            }
        }
        if (detailedProfiling) {
            val doneCpu = android.os.Debug.threadCpuTimeNanos()
            val done = System.nanoTime()
            fun cpu(a: Long, b: Long): Any = if (a > 0 && b >= a) b - a else JSONObject.NULL
            Log.i("DagrLive", "DAGR_PROCESSOR_PROFILE_JSON " + JSONObject()
                .put("windowStartUs",work.window.startUs).put("hostStartNs",eventBegin).put("hostEndNs",done)
                .put("eventRunWallNs",eventDone-eventBegin).put("eventRunCpuNs",cpu(eventCpuBegin,eventCpuDone))
                .put("corePostWallNs",coreDone-eventDone).put("corePostCpuNs",cpu(eventCpuDone,coreCpuDone))
                .put("tailWallNs",done-coreDone).put("tailCpuNs",cpu(coreCpuDone,doneCpu))
                .put("methodWallNs",done-eventBegin).put("methodCpuNs",cpu(eventCpuBegin,doneCpu))
                .put("extraDiagnostics",extraDiagnostics).put("excludesThisProfileLog",true))
        }
        return result
    }
    override fun close() { try { event.close() } finally { rgb.close() } }
}
