package com.example.handyevent

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import ai.onnxruntime.providers.NNAPIFlags
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.EnumSet

internal enum class DagrRgbBackend { CPU, NNAPI, XNNPACK, QNN }

/**
 * QNN (Qualcomm HTP, the NPU) session settings. fp32 models execute at fp16 precision on
 * the HTP; that is a numerical change the caller must accept explicitly, and it is why the
 * QNN path is validated at detection level rather than against the 1e-4 tensor contract.
 *
 * @property performanceMode QNN htp_performance_mode. `burst` for benchmarks only; the live
 *   path uses `sustained_high_performance`. This is a performance vote, not a guarantee
 *   of low power; an optional post-run vote can release it between inference windows.
 * @property contextCache when set, the compiled HTP graph is stored here after the first
 *   session (ep.context_enable) and later sessions load it instead of recompiling. The file
 *   is specific to this QNN version and SoC; a stale one is deleted and regenerated.
 * @property strict refuse the session unless EVERY node runs on QNN
 *   (session.disable_cpu_ep_fallback). Production uses this too; backend fallback is explicit.
 */
internal data class DagrQnnOptions(
    val performanceMode: String = "sustained_high_performance",
    val contextCache: File? = null,
    val strict: Boolean = false,
    val graphOptimizationMode: String = "3",
    /** Null preserves the existing QNN vote. Candidate must be device-validated. */
    val postRunPerformanceMode: String? = null,
)

internal data class DagrFeatureMap(
    val channels: Int, val height: Int, val width: Int, val values: FloatArray,
)

internal data class DagrRgbResult(
    val features: List<DagrFeatureMap>,
    val heads: List<DagrHeadScale>,
    val prepareNs: Long,
    val inferenceNs: Long,
    val outputCopyNs: Long,
    val totalNs: Long,
    val validationNs: Long = 0,
    val inputCopyNs: Long = 0,
    val tensorCreateNs: Long = 0,
    val outputArraysTaken: Int = 0,
)

/**
 * Official DAGr RGB subnetwork: learned projected ResNet features and raw CNN head maps.
 * Input is planar BGR [0,1] at the exported model resolution, without ImageNet standardization.
 * Upstream reads the nominal RGB image with OpenCV imread and keeps its BGR channel order.
 * This class neither warps images into another sensor's plane nor associates objects.
 * The owner supplies an appropriately paired input and closes this persistent session.
 */
internal class DagrRgbRunner(
    modelFile: File,
    threads: Int = 2,
    val requestedBackend: DagrRgbBackend = DagrRgbBackend.CPU,
    profilePrefix: File? = null,
    val allowSpinning: Boolean = false,
    val qnn: DagrQnnOptions = DagrQnnOptions(),
) : AutoCloseable {
    companion object {
        const val MODEL_HEIGHT = 215
        const val MODEL_WIDTH = 320
        val OUTPUT_NAMES = (0..4).map { "feature_$it" } +
            (0..1).flatMap { listOf("cls_$it", "reg_$it", "obj_$it") }

        /**
         * Opens the first backend of [preference] that this ONNX Runtime build and this
         * device can actually create a session for. Each failure is recorded so the caller
         * can log WHY the RGB branch is not where it was expected to be.
         */
        fun open(
            modelFile: File, threads: Int, preference: List<DagrRgbBackend>,
            qnn: DagrQnnOptions = DagrQnnOptions(), allowSpinning: Boolean = false,
        ): DagrRgbRunner {
            val failures = ArrayList<String>()
            for (backend in preference) {
                try {
                    return DagrRgbRunner(modelFile, threads, backend, null, allowSpinning, qnn)
                        .also { it.fallbackReasons = failures.toList() }
                } catch (t: Throwable) {
                    failures.add("$backend: ${t.message?.lineSequence()?.firstOrNull() ?: t.javaClass.simpleName}")
                }
            }
            throw IllegalStateException("No DAGr RGB backend could be opened: $failures")
        }
    }

    private val environment = OrtEnvironment.getEnvironment()
    val availableProviders: List<String> = OrtEnvironment.getAvailableProviders().map { it.toString() }
    private val inputShape = longArrayOf(1, 3, MODEL_HEIGHT.toLong(), MODEL_WIDTH.toLong())
    private val inputSize = 3 * MODEL_HEIGHT * MODEL_WIDTH
    private val input = ByteBuffer.allocateDirect(inputSize * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val session: OrtSession
    private val qnnRunOptions = HashMap<String, OrtSession.RunOptions>()
    private var closed = false
    private var profiling = profilePrefix != null
    /** Wall time of session creation; for QNN this is the HTP graph compile (or cache load). */
    val sessionCreateNs: Long
    /** True when a QNN session was created from an existing compiled-context file. */
    val contextCacheHit: Boolean
    var cacheRecoveryReason: String? = null; private set
    /** Backends [open] tried before this one, with the reason each was rejected. */
    var fallbackReasons: List<String> = emptyList(); private set

    init {
        require(modelFile.isFile) { "DAGr RGB ONNX model is missing: $modelFile" }
        require(threads > 0)
        val started = System.nanoTime()
        var cacheHit = false
        var cacheStore: DagrQnnContextCache? = null
        val options = OrtSession.SessionOptions()
        try {
            // XNNPACK owns its own workers, and QNN runs on the HTP: neither wants a
            // competing ORT worker pool.
            val ownThreads = requestedBackend == DagrRgbBackend.XNNPACK || requestedBackend == DagrRgbBackend.QNN
            options.setIntraOpNumThreads(if (ownThreads) 1 else threads)
            options.addConfigEntry("session.intra_op.allow_spinning", if (allowSpinning) "1" else "0")
            options.addConfigEntry("session.inter_op.allow_spinning", if (allowSpinning) "1" else "0")
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            var modelPath = modelFile.absolutePath
            when (requestedBackend) {
                DagrRgbBackend.CPU -> Unit
                // Disable NNAPI's reference CPU device; unsupported partitions may still use ORT CPU.
                // No relaxed fp16 flag: every backend must pass the fp32 reference independently.
                DagrRgbBackend.NNAPI -> options.addNnapi(EnumSet.of(NNAPIFlags.CPU_DISABLED))
                DagrRgbBackend.XNNPACK -> {
                    check("XNNPACK" in availableProviders) {
                        "XNNPACK is not part of this ONNX Runtime build (providers: $availableProviders)"
                    }
                    options.addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
                }
                DagrRgbBackend.QNN -> {
                    check("QNN" in availableProviders) {
                        "QNN is not part of this ONNX Runtime build (providers: $availableProviders)"
                    }
                    check(DagrQnnEnvironment.prepared) { "DagrQnnEnvironment.prepare(context) was not called" }
                    // fp32 model, fp16 execution on the HTP: the documented numerical change.
                    options.addQnn(mapOf(
                        "backend_path" to "libQnnHtp.so",
                        "enable_htp_fp16_precision" to "1",
                        "htp_performance_mode" to qnn.performanceMode,
                        "htp_graph_finalization_optimization_mode" to qnn.graphOptimizationMode,
                    ))
                    if (qnn.strict) options.addConfigEntry("session.disable_cpu_ep_fallback", "1")
                    val cache = qnn.contextCache
                    if (cache != null) {
                        cacheStore = DagrQnnContextCache(cache, modelFile,
                            "ort-1.20.0/qnn-2.27.0/HTP/" + android.os.Build.FINGERPRINT,
                            "fp16=1/strict=${qnn.strict}/finalization=${qnn.graphOptimizationMode}")
                        if (cacheStore.matches()) {
                            modelPath = cache.absolutePath
                            cacheHit = true
                        } else {
                            cacheStore.invalidate()
                            cache.parentFile?.mkdirs()
                            options.addConfigEntry("ep.context_enable", "1")
                            options.addConfigEntry("ep.context_file_path", cache.absolutePath)
                            options.addConfigEntry("ep.context_embed_mode", "1")
                        }
                    }
                }
            }
            if (profilePrefix != null) options.enableProfiling(profilePrefix.absolutePath)
            session = try {
                environment.createSession(modelPath, options)
            } catch (failure: Exception) {
                if (cacheHit) {
                    // Rebuild on this attempt before the caller considers another backend.
                    cacheRecoveryReason = failure.message?.lineSequence()?.firstOrNull()
                    cacheStore!!.invalidate()
                    cacheHit = false
                    options.addConfigEntry("ep.context_enable", "1")
                    options.addConfigEntry("ep.context_file_path", cacheStore.file.absolutePath)
                    options.addConfigEntry("ep.context_embed_mode", "1")
                    environment.createSession(modelFile.absolutePath, options)
                } else {
                    throw failure
                }
            }
        } finally { options.close() }
        contextCacheHit = cacheHit
        sessionCreateNs = System.nanoTime() - started
        try {
            require(session.inputNames == setOf("image")) { "Unexpected DAGr RGB inputs: ${session.inputNames}" }
            val info = session.inputInfo.getValue("image").info as TensorInfo
            require(info.type == OnnxJavaType.FLOAT && info.shape.contentEquals(inputShape)) {
                "DAGr RGB input must be fp32 ${inputShape.contentToString()}"
            }
            require(session.outputNames.toSet() == OUTPUT_NAMES.toSet()) {
                "Unexpected DAGr RGB outputs: ${session.outputNames}"
            }
            cacheStore?.publishIdentity()
        } catch (failure: Throwable) {
            session.close()
            throw failure
        }
    }

    @Synchronized
    fun run(imageChw: FloatArray, validationMode: DagrRgbInputValidation = DagrRgbInputValidation.NATIVE,
            outputCopyMode: DagrRgbOutputCopy = DagrRgbOutputCopy.OWNED_ARRAY,
            postRunPerformanceMode: String? = qnn.postRunPerformanceMode): DagrRgbResult {
        val start = System.nanoTime()
        check(!closed) { "DAGr RGB runner is closed" }
        require(imageChw.size == inputSize && validationMode.accepts(imageChw)) {
            "DAGr image input must contain $inputSize finite BGR values in [0,1]"
        }
        val validated = System.nanoTime()
        input.clear()
        input.put(imageChw)
        input.rewind()
        val inputCopied = System.nanoTime()
        OnnxTensor.createTensor(environment, input, inputShape).use { image ->
            val prepared = System.nanoTime()
            // ORT 1.20.0 keys: before each run restore the requested compute vote,
            // then use an explicit idle vote. "default" would not reset it in this EP.
            val runOptions = if (requestedBackend == DagrRgbBackend.QNN && postRunPerformanceMode != null)
                qnnRunOptions.getOrPut(postRunPerformanceMode) {
                    OrtSession.RunOptions().apply {
                        addRunConfigEntry("qnn.htp_perf_mode", qnn.performanceMode)
                        addRunConfigEntry("qnn.htp_perf_mode_post_run", postRunPerformanceMode)
                    }
                } else null
            session.run(mapOf("image" to image), runOptions).use { outputs ->
                val inferred = System.nanoTime()
                var outputArraysTaken = 0
                fun tensor(name: String, channels: Int): DagrFeatureMap {
                    val value = outputs.get(name).orElseThrow { IllegalStateException("Missing $name") }
                    require(value is OnnxTensor) { "$name is not a tensor" }
                    val info = value.info
                    val shape = info.shape
                    require(info.type == OnnxJavaType.FLOAT && shape.size == 4 &&
                        shape[0] == 1L && shape[1] == channels.toLong() && shape[2] > 0 && shape[3] > 0)
                    val h = Math.toIntExact(shape[2]); val w = Math.toIntExact(shape[3])
                    val elements = Math.multiplyExact(channels, Math.multiplyExact(h, w))
                    val values: FloatArray
                    if (outputCopyMode == DagrRgbOutputCopy.REFERENCE) {
                        // Keep the original allocation/copy order as the measurement reference.
                        values = FloatArray(elements)
                        val buffer = value.floatBuffer
                        buffer.rewind()
                        require(buffer.remaining() == values.size)
                        buffer.get(values)
                    } else {
                        // getFloatBuffer() already copies this FLOAT output into an independent
                        // heap buffer. Transfer only its complete array; other layouts still copy.
                        val buffer = value.floatBuffer
                        val owned = outputCopyMode.takeOwnedArrayOrNull(buffer, elements)
                        buffer.rewind()
                        require(buffer.remaining() == elements)
                        if (owned != null) {
                            values = owned
                            outputArraysTaken++
                        } else {
                            values = FloatArray(elements)
                            buffer.get(values)
                        }
                    }
                    require(DagrImageNative.allFinite(values)) { "$name contains non-finite output" }
                    return DagrFeatureMap(channels, h, w, values)
                }
                val features = (0..4).map { tensor("feature_$it", if (it == 0) 16 else 64) }
                val featureSizes = listOf(108 to 160, 54 to 80, 27 to 40, 14 to 20, 7 to 10)
                for ((index, feature) in features.withIndex()) {
                    require(feature.height == featureSizes[index].first && feature.width == featureSizes[index].second) {
                        "feature_$index has unexpected spatial dimensions ${feature.height}x${feature.width}"
                    }
                }
                val heads = (0..1).map { scale ->
                    val cls = tensor("cls_$scale", 2)
                    val reg = tensor("reg_$scale", 4)
                    val obj = tensor("obj_$scale", 1)
                    val h = if (scale == 0) 10 else 5
                    val w = if (scale == 0) 14 else 7
                    require(listOf(cls, reg, obj).all { it.height == h && it.width == w })
                    DagrHeadScale(h, w, if (scale == 0) 22 else 43, 2, cls.values, reg.values, obj.values)
                }
                val copied = System.nanoTime()
                return DagrRgbResult(features, heads, prepared - start, inferred - prepared,
                    copied - inferred, copied - start, validated - start,
                    inputCopied - validated, prepared - inputCopied, outputArraysTaken)
            }
        }
    }

    @Synchronized
    fun endProfiling(): String? {
        check(!closed) { "DAGr RGB runner is closed" }
        if (!profiling) return null
        val path = session.endProfiling()
        profiling = false
        return path
    }

    @Synchronized
    override fun close() {
        if (!closed) {
            closed = true
            try { session.close() } finally {
                qnnRunOptions.values.forEach { it.close() }
                qnnRunOptions.clear()
            }
        }
    }
}
