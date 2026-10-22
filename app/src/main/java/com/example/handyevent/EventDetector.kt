package com.example.handyevent

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.TensorInfo
import android.content.Context
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

internal class EventDetector(
    context: Context,
    private val resultSink: (AlgorithmFrame) -> Unit,
    private val failureSink: (Long, Throwable) -> Unit,
    /** Optional synchronous diagnostic; arrays are borrowed only during this callback. */
    private val inferenceObserver: ((FloatArray, Array<FloatArray>) -> Unit)? = null
) : EventAlgorithmProcessor {

    companion object {
        private const val CAM_W = 1280
        private const val CAM_H = 720
        private const val MODEL_W = 384
        private const val MODEL_H = 640
        private const val DELTA_T_US = 80_000L
        private const val CONF_THRESH = 0.3f
        private const val IOU_THRESH  = 0.45f
        private const val MAX_PREFILTER = 300   // 安全上限：过阈值的 box 太多时只保留 top-N

        private const val SCALE     = 0.3f
        private const val PAD_LEFT  = 0
        private const val PAD_TOP   = 212
        private const val INV_SCALE = 1f / SCALE
    }

    // 诊断
    @Volatile var lastInferenceMs = 0L
    @Volatile var inferenceStarts = 0L
    @Volatile var inferenceCompletions = 0L
    @Volatile var lastErrorMsg: String? = null
    @Volatile var lastPhase: String = "idle"
    @Volatile var feedCalls = 0L          // feedEvents 调用次数
    @Volatile var lastMaxTs = 0L          // 最近收到的最大时间戳
    @Volatile var lastWindowAge = 0L      // 当前窗口已积累的微秒数
    @Volatile var tsResets = 0L           // 时间戳回绕检测计数
    private var lastSubmitWallMs = 0L     // 上次提交的墙钟时间

    // 双缓冲：A/B 两组 FloatArray 轮换使用，零分配
    private val bufA_on  = FloatArray(CAM_W * CAM_H)
    private val bufA_off = FloatArray(CAM_W * CAM_H)
    private val bufB_on  = FloatArray(CAM_W * CAM_H)
    private val bufB_off = FloatArray(CAM_W * CAM_H)
    private var bufOn:  FloatArray = bufA_on
    private var bufOff: FloatArray = bufA_off
    private var windowStartUs = -1L
    private val bufLock = Any()

    // ONNX
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String

    // 直接缓冲，避免 native 拷贝
    private val inputBuf: FloatBuffer = ByteBuffer
        .allocateDirect(3 * MODEL_H * MODEL_W * 4)
        .order(ByteOrder.nativeOrder())
        .asFloatBuffer()
    private val inputShape = longArrayOf(1L, 3L, MODEL_H.toLong(), MODEL_W.toLong())

    // Preprocess 中间数组（zero alloc per inference），一次性 put 到 inputBuf 减少 JNI
    private val preprocessArr = FloatArray(3 * MODEL_H * MODEL_W)
    // srcX/srcY/inBounds LUT（一次性，避免每像素 (dst - PAD) * INV_SCALE 反复算）
    private val srcXLut = IntArray(MODEL_W)
    private val srcYLut = IntArray(MODEL_H)
    private val srcXOk  = BooleanArray(MODEL_W)
    private val srcYOk  = BooleanArray(MODEL_H)

    private val busy = AtomicBoolean(false)
    @Volatile private var busyStartMs = 0L
    @Volatile private var watchdogReported = false
    @Volatile private var closed = false

    @Volatile private var inferenceThread: Thread? = null
    private val executor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "event-detector").also { it.isDaemon = true; inferenceThread = it }
    }

    init {
        val bytes = context.assets.open("model.onnx").readBytes()
        val opts  = OrtSession.SessionOptions().apply {
            // 给 USB、RAW 写盘和渲染线程留出调度余量；真机压测后再决定是否上调。
            setIntraOpNumThreads(2)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setMemoryPatternOptimization(true)
            setCPUArenaAllocator(true)
            // 不加 NNAPI/XNNPACK：YOLOv8 的 Split op NNAPI 不支持，图被切碎反而更慢，
            // 且推理抢满 CPU 会饿死 USB 读线程（实测吞吐 ~100MB/s → ~1MB/s）
        }
        session = try {
            env.createSession(bytes, opts)
        } finally {
            opts.close()
        }
        try {
            require(session.inputNames.size == 1) { "Person YOLO must have one input" }
            inputName = session.inputNames.single()
            val inputInfo = session.inputInfo.getValue(inputName).info as TensorInfo
            val outputInfo = session.outputInfo.values.single().info as TensorInfo
            require(session.inputNames.size == 1 && inputInfo.type == OnnxJavaType.FLOAT &&
                inputInfo.shape.contentEquals(inputShape) && outputInfo.type == OnnxJavaType.FLOAT &&
                outputInfo.shape.contentEquals(longArrayOf(1, 5, 5040))) {
                "Bundled person YOLO must be fp32 [1,3,640,384] -> [1,5,5040]"
            }
        } catch (failure: Throwable) { session.close(); throw failure }
        android.util.Log.i("EventDetector",
            "ONNX session up, providers=CPU only, " +
            "input=$inputName shape=${inputShape.contentToString()}")

        // 一次性算 srcX/srcY 映射 + 越界标记
        for (x in 0 until MODEL_W) {
            val sx = ((x - PAD_LEFT) * INV_SCALE).toInt()
            srcXLut[x] = sx
            srcXOk[x]  = sx in 0 until CAM_W
        }
        for (y in 0 until MODEL_H) {
            val sy = ((y - PAD_TOP) * INV_SCALE).toInt()
            srcYLut[y] = sy
            srcYOk[y]  = sy in 0 until CAM_H
        }
    }

    // ── Event ingestion (AlgorithmCoordinator worker) ────────────────────

    override fun processEvents(
        xyp: IntArray,
        timestamps: IntArray,
        count: Int,
        streamGeneration: Long
    ) {
        if (closed || count == 0) return
        feedCalls++

        synchronized(bufLock) {
            if (closed) return
            var maxTs = 0L
            for (i in 0 until count) {
                val packed = xyp[i]
                val x   = packed ushr 11
                val y   = (packed ushr 1) and 0x3FF
                val ts = timestamps[i].toLong() and 0xFFFFFFFFL
                if (ts > maxTs) maxTs = ts
                if (x >= CAM_W || y >= CAM_H) continue
                val idx = y * CAM_W + x
                if (packed and 1 == 1) bufOn[idx] += 1f else bufOff[idx] += 1f
            }

            lastMaxTs = maxTs
            if (windowStartUs < 0) {
                windowStartUs = maxTs
                lastSubmitWallMs = System.currentTimeMillis()
                return
            }

            val elapsed = maxTs - windowStartUs
            lastWindowAge = elapsed

            // 时间戳回绕/重置检测：往回跳超过 100ms 就重置窗口
            if (elapsed < -100_000L) {
                tsResets++
                windowStartUs = maxTs
                return
            }

            // 触发条件：时间戳满足窗口，或墙钟超过 200ms（兜底）
            val wallElapsed = System.currentTimeMillis() - lastSubmitWallMs
            val shouldSubmit = elapsed >= DELTA_T_US || wallElapsed >= 200

            if (shouldSubmit) {
                // 只报警，不强制释放 busy。native 推理仍可能持有 snapshot；强行复用会造成
                // producer/inference 双重写读同一数组，进而污染结果甚至触发 native 崩溃。
                if (busy.get() && !watchdogReported &&
                    System.currentTimeMillis() - busyStartMs > 10_000L
                ) {
                    watchdogReported = true
                    lastErrorMsg = "session.run: busy >10s"
                    android.util.Log.w("EventDetector", "watchdog: busy stuck >10s")
                    failureSink(streamGeneration, IllegalStateException(lastErrorMsg))
                }

                if (busy.compareAndSet(false, true)) {
                    // 双缓冲切换：snap 是当前累积的，切到另一组（另一组之前已被 executor 清零）
                    // 不在 USB 线程的锁内做 14MB 的 fill；移到 executor 末尾，下次 swap 时就是零
                    val snapOn  = bufOn
                    val snapOff = bufOff
                    val nextOn  = if (bufOn  === bufA_on)  bufB_on  else bufA_on
                    val nextOff = if (bufOff === bufA_off) bufB_off else bufA_off
                    bufOn  = nextOn
                    bufOff = nextOff
                    val submittedWindowStartUs = windowStartUs
                    val submittedWindowEndUs = maxTs
                    windowStartUs = maxTs
                    busyStartMs = System.currentTimeMillis()
                    watchdogReported = false
                    lastSubmitWallMs = System.currentTimeMillis()

                    // teardown 时 executor 已 shutdown → execute 抛 RejectedExecutionException
                    // 不能让它顺着 USB 回调线程往上爬，包住 + 退出 busy 状态
                    val submitted = runCatching {
                        executor.execute {
                            try {
                                runInference(
                                    snapOn,
                                    snapOff,
                                    streamGeneration,
                                    submittedWindowStartUs,
                                    submittedWindowEndUs
                                )
                            }
                            catch (e: Throwable) {
                                lastErrorMsg = "executor: ${e.javaClass.simpleName}: ${e.message}"
                                android.util.Log.e("EventDetector", "inference failed", e)
                                failureSink(streamGeneration, e)
                            }
                            finally {
                                // 在 executor 线程清零，下次 coordinator swap 时这组已经是零
                                java.util.Arrays.fill(snapOn,  0f)
                                java.util.Arrays.fill(snapOff, 0f)
                                busy.set(false)
                                watchdogReported = false
                            }
                        }
                    }
                    if (submitted.isFailure) {
                        // snap 已经与 producer 脱离，当前线程可安全归零并归还 ownership。
                        java.util.Arrays.fill(snapOn, 0f)
                        java.util.Arrays.fill(snapOff, 0f)
                        busy.set(false)
                    }
                }
                // 忙：不替换缓冲，不更新 windowStartUs，继续累积到下一次提交
            }
        }
    }

    // ── Inference (detector thread) ───────────────────────────────────────

    private fun runInference(
        snapOn: FloatArray,
        snapOff: FloatArray,
        streamGeneration: Long,
        windowStartTimestampUs: Long,
        windowEndTimestampUs: Long
    ) {
        inferenceStarts++
        try {
            lastPhase = "normalize"
            var maxOn = 0f; var maxOff = 0f
            for (v in snapOn)  if (v > maxOn)  maxOn  = v
            for (v in snapOff) if (v > maxOff) maxOff = v
            val invOn  = if (maxOn  > 0f) 1f / maxOn  else 0f
            val invOff = if (maxOff > 0f) 1f / maxOff else 0f

            lastPhase = "preprocess"
            val arr    = preprocessArr
            val chSize = MODEL_H * MODEL_W
            val ch2Off = chSize * 2
            // ch1 (G) 全为 0；ch0/ch2 默认是 0，循环里只写入 in-bounds 区域 → 先把整 arr 清零
            java.util.Arrays.fill(arr, 0f)

            for (dstY in 0 until MODEL_H) {
                if (!srcYOk[dstY]) continue
                val srcRowOff = srcYLut[dstY] * CAM_W
                val rowOff = dstY * MODEL_W
                for (dstX in 0 until MODEL_W) {
                    if (!srcXOk[dstX]) continue
                    val camIdx = srcRowOff + srcXLut[dstX]
                    val out = rowOff + dstX
                    arr[out]          = snapOn[camIdx]  * invOn
                    arr[out + ch2Off] = snapOff[camIdx] * invOff
                }
            }
            // 1 次 JNI 批量 put 代替 ~737k 次 .put(idx, val)
            inputBuf.clear()
            inputBuf.put(arr)
            inputBuf.rewind()

            lastPhase = "session.run"
            val ortTensor = OnnxTensor.createTensor(env, inputBuf, inputShape)
            val raw: Array<*>
            val t0 = System.currentTimeMillis()
            try {
                session.run(mapOf(inputName to ortTensor)).use { output ->
                    lastInferenceMs = System.currentTimeMillis() - t0
                    raw = output[0].value as Array<*>
                }
            } finally {
                ortTensor.close()
            }

            lastPhase = "postprocess"
            val dets = postprocess(raw)

            lastPhase = "callback"
            if (!closed) resultSink(
                AlgorithmFrame(
                    algorithmId = "event-person-yolov8",
                    streamGeneration = streamGeneration,
                    windowStartTimestampUs = windowStartTimestampUs,
                    windowEndTimestampUs = windowEndTimestampUs,
                    geometry = SensorGeometry(CAM_W, CAM_H),
                    detections = dets,
                    inferenceMs = lastInferenceMs
                )
            )

            inferenceCompletions++
            lastPhase = "idle"
            lastErrorMsg = null

        } catch (e: Throwable) {
            lastErrorMsg = "${lastPhase}: ${e.javaClass.simpleName}: ${e.message}"
            android.util.Log.e("EventDetector", "runInference error in phase=$lastPhase", e)
            failureSink(streamGeneration, e)
        }
    }

    // ── YOLO post-process ─────────────────────────────────────────────────

    private fun postprocess(raw: Array<*>): List<AlgorithmDetection> {
        require(raw.size == 1 && raw[0] is Array<*>) { "Person YOLO output must have one batch" }
        val channels = raw[0] as Array<*>
        require(channels.size == 5 && channels.all { it is FloatArray }) {
            "Person YOLO output must have five float channels"
        }
        @Suppress("UNCHECKED_CAST")
        val prediction = channels as Array<FloatArray>
        inferenceObserver?.invoke(preprocessArr, prediction)
        return EventPersonPostprocessor.decode(prediction,
            CONF_THRESH, IOU_THRESH, MAX_PREFILTER)
    }

    override fun reset() {
        synchronized(bufLock) {
            // 只清 producer 当前拥有的 buffer。另一组可能仍由 inference executor 持有，
            // 它会在 finally 中自行归零并释放 busy。
            java.util.Arrays.fill(bufOn, 0f)
            java.util.Arrays.fill(bufOff, 0f)
            windowStartUs = -1L
            lastSubmitWallMs = 0L
            lastWindowAge = 0L
        }
        lastErrorMsg = null
        lastPhase = "idle"
    }

    override fun metricsSnapshot(): AlgorithmEngineMetrics = AlgorithmEngineMetrics(
        lastInferenceMs = lastInferenceMs,
        inferenceStarts = inferenceStarts,
        inferenceCompletions = inferenceCompletions,
        lastWindowAgeUs = lastWindowAge,
        lastError = lastErrorMsg
    )

    override fun close() {
        synchronized(bufLock) {
            if (closed) return
            closed = true
            // Native ORT calls cannot be interrupted safely. Queue release behind any active
            // inference; a timeout must never close the session underneath session.run().
            executor.execute { runCatching { session.close() } }
            executor.shutdown()
        }
        if (Thread.currentThread() !== inferenceThread) {
            // A diagnostic/result callback may close its own processor; never join ourselves.
            try { executor.awaitTermination(2, TimeUnit.SECONDS) }
            catch (_: InterruptedException) { Thread.currentThread().interrupt() }
        }
        // OrtEnvironment.getEnvironment() is process-global and is reused after AI off/on.
    }
}
