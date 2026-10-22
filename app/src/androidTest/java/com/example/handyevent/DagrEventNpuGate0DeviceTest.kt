package com.example.handyevent

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.os.Build
import android.os.Debug
import android.os.PowerManager
import android.os.Process
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.util.Locale

/**
 * One synthetic Gate 0 case per instrumentation invocation, so a process/DSP OOM cannot
 * poison the remaining cases. Pass -e dagrNpuCase <case_id>, optionally dagrNpuSamples
 * (default 10), dagrNpuWarmups (default 5), and dagrNpuProfile (default true).
 * dagrNpuContextCache=true opts the unprofiled session into a model/device/options
 * bound embedded context cache (default false). Cache-load errors fail directly.
 *
 * Input: files/npu_event_gate0/<case_id>/manifest.json (schema_version 1).
 * Output: files/npu_event_gate0/results/<case_id>.json plus DAGR_NPU_GATE0_JSON stdout.
 * The manifest supplies model, inputs [{name,shape,dtype,file}], and outputs
 * [{name,shape,dtype}]. Raw inputs are little-endian float32/int32/int64. Buffers are
 * loaded once; the synchronous run includes transfers between these host tensors and
 * the HTP and output allocation, but excludes fixture I/O, graph construction and input
 * packing. No output value/getFloatBuffer call: ORT 1.20 would copy the entire output.
 *
 * There is no numerical acceptance claim here. Gate 1 must validate actual event-layer
 * output against the unchanged graph builder and checkpoint. Profiling uses a SECOND
 * strict session after the unprofiled benchmark session has been closed.
 */
@RunWith(AndroidJUnit4::class)
class DagrEventNpuGate0DeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private val arguments get() = InstrumentationRegistry.getArguments()

    private fun thermal(): Int = if (Build.VERSION.SDK_INT >= 29)
        context.getSystemService(PowerManager::class.java).currentThermalStatus else -1

    private fun memory(): JSONObject {
        val runtime = Runtime.getRuntime()
        val proc = JSONObject()
        try {
            File("/proc/self/status").useLines { lines ->
                lines.filter { it.startsWith("VmHWM:") || it.startsWith("VmRSS:") ||
                    it.startsWith("VmPeak:") || it.startsWith("VmSize:") }.forEach { line ->
                    val pieces = line.split(Regex("\\s+"))
                    proc.put(pieces[0].removeSuffix(":") + "Bytes", pieces[1].toLong() * 1024L)
                }
            }
        } catch (t: Exception) { proc.put("readError", t.toString()) }
        return JSONObject().put("javaUsedBytes", runtime.totalMemory() - runtime.freeMemory())
            .put("javaCommittedBytes", runtime.totalMemory()).put("javaMaxBytes", runtime.maxMemory())
            .put("nativeHeapAllocatedBytes", Debug.getNativeHeapAllocatedSize())
            .put("nativeHeapSizeBytes", Debug.getNativeHeapSize()).put("procSelfStatus", proc)
            .put("scope", "App process only. VmHWM is lifetime RSS high-water, NOT DSP/HTP peak memory. " +
                "Java/native snapshots are not allocator peaks; nativeHeap excludes some direct/mapped allocations.")
    }

    private fun inside(directory: File, relative: String): File {
        require(relative.isNotBlank() && !File(relative).isAbsolute) { "Manifest path must be relative: $relative" }
        val root = directory.canonicalFile
        val result = File(root, relative).canonicalFile
        require(result.path.startsWith(root.path + File.separator)) { "Manifest path escapes case: $relative" }
        return result
    }

    private data class Spec(val name: String, val shape: LongArray, val dtype: String, val file: String?) {
        val type: OnnxJavaType get() = when (dtype) {
            "float32" -> OnnxJavaType.FLOAT
            "int32" -> OnnxJavaType.INT32
            "int64" -> OnnxJavaType.INT64
            else -> error("Unsupported manifest dtype: $dtype")
        }
        val bytes: Long get() = shape.fold(1L) { count, dimension -> Math.multiplyExact(count, dimension) }
            .let { Math.multiplyExact(it, if (dtype == "int64") 8L else 4L) }
    }

    private fun specs(array: JSONArray): List<Spec> = (0 until array.length()).map { index ->
        val row = array.getJSONObject(index)
        val shape = row.getJSONArray("shape")
        Spec(row.getString("name"), LongArray(shape.length()) { shape.getLong(it) },
            row.getString("dtype"), if (row.has("file")) row.getString("file") else null).also {
            require(it.name.isNotBlank() && it.shape.all { dimension -> dimension > 0L }) { "Only positive static shapes are allowed" }
            it.type // Validate dtype before allocating anything.
            require(it.bytes in 1..Int.MAX_VALUE.toLong()) { "A single tensor exceeds the direct-buffer size limit" }
        }
    }.also { rows -> require(rows.map { it.name }.toSet().size == rows.size) { "Duplicate manifest tensor names" } }

    private fun loadInput(environment: OrtEnvironment, directory: File, spec: Spec): OnnxTensor {
        val file = inside(directory, requireNotNull(spec.file) { "Missing input file for ${spec.name}" })
        require(file.isFile && file.length() == spec.bytes) { "${spec.name}: expected ${spec.bytes} bytes at $file, got ${file.length()}" }
        // Channel reads into direct memory avoid a second fixture-sized Java byte array.
        val buffer = ByteBuffer.allocateDirect(spec.bytes.toInt()).order(ByteOrder.LITTLE_ENDIAN)
        file.inputStream().channel.use { channel ->
            while (buffer.hasRemaining()) check(channel.read(buffer) >= 0) { "Short input read: $file" }
        }
        buffer.rewind()
        return when (spec.dtype) {
            "float32" -> OnnxTensor.createTensor(environment, buffer.asFloatBuffer(), spec.shape)
            "int32" -> OnnxTensor.createTensor(environment, buffer.asIntBuffer(), spec.shape)
            "int64" -> OnnxTensor.createTensor(environment, buffer.asLongBuffer(), spec.shape)
            else -> error("Unsupported dtype: ${spec.dtype}")
        }
    }

    private fun verifyInfo(info: TensorInfo, spec: Spec) {
        require(info.type == spec.type && info.shape.contentEquals(spec.shape)) {
            "${spec.name}: manifest ${spec.dtype} ${spec.shape.contentToString()}, " +
                "session ${info.type} ${info.shape.contentToString()}"
        }
    }

    private fun verifySession(session: OrtSession, inputs: List<Spec>, outputs: List<Spec>) {
        require(session.inputNames == inputs.map { it.name }.toSet()) { "ONNX input names differ from manifest" }
        require(session.outputNames == outputs.map { it.name }.toSet()) { "ONNX output names differ from manifest" }
        inputs.forEach { verifyInfo(session.inputInfo.getValue(it.name).info as TensorInfo, it) }
        outputs.forEach { verifyInfo(session.outputInfo.getValue(it.name).info as TensorInfo, it) }
    }

    private fun qnnOptions(profileFile: File?): Map<String, String> = linkedMapOf(
        "backend_path" to "libQnnHtp.so", "enable_htp_fp16_precision" to "1",
        "htp_performance_mode" to "sustained_high_performance",
        "htp_graph_finalization_optimization_mode" to "3",
        "profiling_level" to if (profileFile == null) "off" else "detailed",
    ).also { if (profileFile != null) it["profiling_file_path"] = profileFile.absolutePath }

    private fun openSession(environment: OrtEnvironment, model: File, profilePrefix: File? = null,
                            qnnProfile: File? = null, createContextCache: File? = null): OrtSession = OrtSession.SessionOptions().use { options ->
        options.setIntraOpNumThreads(1)
        options.setInterOpNumThreads(1)
        options.addConfigEntry("session.intra_op.allow_spinning", "0")
        options.addConfigEntry("session.inter_op.allow_spinning", "0")
        options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        options.addConfigEntry("session.disable_cpu_ep_fallback", "1")
        options.addQnn(qnnOptions(qnnProfile))
        if (profilePrefix != null) options.enableProfiling(profilePrefix.absolutePath)
        if (createContextCache != null) {
            require(profilePrefix == null && qnnProfile == null) { "Context cache is only for the unprofiled session" }
            options.addConfigEntry("ep.context_enable", "1")
            options.addConfigEntry("ep.context_file_path", createContextCache.absolutePath)
            options.addConfigEntry("ep.context_embed_mode", "1")
        }
        // Deliberately no CPU session, no alternate backend and no context-cache retry.
        environment.createSession(model.absolutePath, options)
    }

    private fun runOnce(session: OrtSession, inputs: Map<String, OnnxTensor>, index: Int): JSONObject {
        val before = thermal()
        val started = System.nanoTime()
        val result = session.run(inputs)
        val returned = System.nanoTime()
        result.close()
        val released = System.nanoTime()
        // Output type/shape were checked from session metadata, with no host output copy.
        return JSONObject().put("index", index).put("runNs", returned - started)
            .put("outputReleaseNs", released - returned).put("roundTripAndReleaseNs", released - started)
            .put("thermalBefore", before).put("thermalAfter", thermal())
            .put("memoryAfter", memory())
    }

    private fun failure(t: Throwable, phase: String): JSONObject {
        val causes = generateSequence(t) { it.cause }.take(8).toList()
        val message = causes.joinToString("\n") { "${it.javaClass.name}: ${it.message}" }
        val lower = message.lowercase(Locale.ROOT)
        val category = when {
            causes.any { it is OutOfMemoryError } || listOf("out of memory", "bad_alloc", "allocation failed", "failed to allocate").any { it in lower } -> "resource_exhaustion"
            phase == "environment" || causes.any { it is UnsatisfiedLinkError } || listOf("qnn provider missing", "adsp_library_path", "dlopen", "failed to load backend", "failed to initialize backend", "backend initialization", "rpcmem", "fastrpc", "remote_handle", "skeleton", "stub library").any { it in lower } -> "environment_or_backend_initialization"
            phase in setOf("arguments", "manifest", "inputs", "session_metadata") -> "fixture_or_input_error"
            listOf("fallback to cpu ep has been explicitly disabled", "assigned to the default cpu ep", "fallback to cpu", "cpu ep fallback", "cpu execution provider").any { it in lower } -> "strict_partition_rejected"
            listOf("invalid graph", "invalid_graph", "invalid protobuf", "invalid model").any { it in lower } -> "invalid_model"
            phase == "session_create" -> "session_create_failed_unclassified"
            else -> "execution_failed_unclassified"
        }
        return JSONObject().put("phase", phase).put("category", category).put("exception", t.javaClass.name)
            .put("message", message.take(24000)).put("stack", t.stackTrace.take(12).joinToString("\n"))
            .put("operatorUnsupportedConfirmed", false)
            .put("interpretation", "Classification is triage, not proof an operator is unsupported. Inspect ORT/QNN logcat and the separate control case before attributing an HTP failure to a graph operator.")
    }

    private fun profileSummary(path: File): JSONObject {
        val counts = linkedMapOf<String, Int>()
        val events = JSONArray(path.readText())
        for (index in 0 until events.length()) {
            val args = events.optJSONObject(index)?.optJSONObject("args") ?: continue
            val provider = args.optString("provider", "")
            if (provider.isNotBlank()) counts[provider] = (counts[provider] ?: 0) + 1
        }
        return JSONObject().put("providersObserved", JSONArray(counts.keys.toList()))
            .put("providerEventCounts", JSONObject(counts)).put("eventCount", events.length())
            .put("cpuProviderObserved", counts.keys.any { it.contains("CPUExecutionProvider", ignoreCase = true) })
    }

    @Test
    fun strictHtpSyntheticCase() {
        val root = File(context.filesDir, "npu_event_gate0")
        val results = File(root, "results").apply { mkdirs() }
        val report = JSONObject().put("schema_version", 1).put("status", "running")
            .put("pid", Process.myPid()).put("startedUnixMs", System.currentTimeMillis())
            .put("device", JSONObject().put("model", Build.MODEL).put("fingerprint", Build.FINGERPRINT)
                .put("sdk", Build.VERSION.SDK_INT).put("supportedAbis", JSONArray(Build.SUPPORTED_ABIS.toList())))
            .put("strict", true).put("cpuFallbackEnabled", false).put("requestedProvider", "QNNExecutionProvider")
            .put("requestedBackend", "HTP").put("runtimeDependencies", "ORT 1.20.0 / QNN 2.27.0 (build configuration)")
            .put("qnnOptions", JSONObject(qnnOptions(null))).put("executionPrecision", "HTP fp16; float32 floating-point model I/O")
            .put("timingScope", "Unprofiled synchronous OrtSession.run from resident host input tensors through host output allocation/return. Includes EP host-to-HTP and HTP-to-host transfers. Excludes fixture reads, graph construction, input packing, output extraction to Java arrays, and session compilation.")
            .put("numericalAcceptance", "Not evaluated in Gate 0; metadata validation only, Gate 1 required.")
            .put("thermalBefore", thermal()).put("memoryBefore", memory())
        var resultFile = File(results, "invalid_case_${Process.myPid()}.json")
        var phase = "arguments"
        var session: OrtSession? = null
        val inputs = linkedMapOf<String, OnnxTensor>()
        var failureToThrow: Throwable? = null
        fun checkpoint() {
            report.put("phase", phase).put("updatedUnixMs", System.currentTimeMillis())
            val temporary = File(resultFile.parentFile, resultFile.name + ".tmp")
            temporary.writeText(report.toString(2))
            check(temporary.renameTo(resultFile)) { "Cannot publish result checkpoint: $resultFile" }
        }
        try {
            val caseId = requireNotNull(arguments.getString("dagrNpuCase")) { "Pass -e dagrNpuCase <case_id>; run exactly one case per invocation" }
            require(caseId.matches(Regex("[A-Za-z0-9][A-Za-z0-9_.-]*"))) { "Invalid case id" }
            resultFile = File(results, "$caseId.json")
            report.put("case_id", caseId).put("resultPath", resultFile.absolutePath)
            val warmups = (arguments.getString("dagrNpuWarmups") ?: "5").toInt()
            val samples = (arguments.getString("dagrNpuSamples") ?: "10").toInt()
            require(warmups in 1..100 && samples in 1..1000) { "Invalid warmup/sample count" }
            val captureProfile = (arguments.getString("dagrNpuProfile") ?: "true").toBooleanStrict()
            val useContextCache = (arguments.getString("dagrNpuContextCache") ?: "false").toBooleanStrict()
            report.put("warmupCount", warmups).put("sampleCount", samples)
                .put("contextCacheEnabled", useContextCache).put("contextCacheHit", false)
            phase = "manifest"; checkpoint()
            val directory = inside(root, caseId)
            val manifestBytes = inside(directory, "manifest.json").readBytes()
            report.put("manifestSha256", MessageDigest.getInstance("SHA-256").digest(manifestBytes)
                .joinToString("") { "%02x".format(it.toInt() and 255) })
            val manifest = JSONObject(String(manifestBytes, Charsets.UTF_8))
            require(manifest.getInt("schema_version") == 1 && manifest.getString("case_id") == caseId) { "Manifest schema or case identity mismatch" }
            val model = inside(directory, manifest.getString("model"))
            require(model.isFile) { "Missing model: $model" }
            val inputSpecs = specs(manifest.getJSONArray("inputs"))
            val outputSpecs = specs(manifest.getJSONArray("outputs"))
            require(inputSpecs.isNotEmpty() && outputSpecs.isNotEmpty()) { "Empty model interface" }
            require(outputSpecs.all { it.dtype == "float32" }) { "Gate 0 expects FP32 floating-point outputs" }
            report.put("manifest", manifest).put("modelBytes", model.length())
                .put("inputBytes", inputSpecs.sumOf { it.bytes }).put("outputBytes", outputSpecs.sumOf { it.bytes })
            phase = "environment"; checkpoint()
            require(ByteOrder.nativeOrder() == ByteOrder.LITTLE_ENDIAN) { "Gate 0 raw tensor reader requires little-endian host" }
            DagrQnnEnvironment.prepare(context)
            report.put("nativeLibraryDir", DagrQnnEnvironment.nativeLibraryDir)
            val providers = OrtEnvironment.getAvailableProviders().map { it.toString() }
            report.put("availableProviders", JSONArray(providers))
            check("QNN" in providers) { "QNN provider missing from the installed ORT build: $providers" }
            val environment = OrtEnvironment.getEnvironment()
            phase = "inputs"; checkpoint()
            val prepareStart = System.nanoTime()
            inputSpecs.forEach { inputs[it.name] = loadInput(environment, directory, it) }
            report.put("inputPrepareNs", System.nanoTime() - prepareStart).put("memoryAfterInputs", memory())
            val contextCacheFile = if (useContextCache) File(results, "$caseId-ctx.onnx") else null
            val contextCache = contextCacheFile?.let { cacheFile ->
                DagrQnnContextCache(cacheFile, model, "ort-1.20.0/qnn-2.27.0/HTP/" + Build.FINGERPRINT,
                    "fp16=1/strict=1/finalization=3/performance=sustained_high_performance/" +
                        "opt=ALL_OPT/intra=1/inter=1/spin=0/profiling=off/embed=1")
            }
            val cacheMatched = contextCache?.matches() == true
            report.put("contextCacheFile", contextCacheFile?.absolutePath ?: JSONObject.NULL)
                .put("contextCacheMatched", cacheMatched)
                .put("contextCachePolicy", "Opt-in, model hash/runtime/device/options bound; a matched cache load failure is terminal, with no recompilation or backend fallback")
            if (contextCache != null && !cacheMatched) contextCache.invalidate()
            phase = "session_create"; checkpoint()
            val createStart = System.nanoTime()
            try {
                session = openSession(environment, if (cacheMatched) requireNotNull(contextCacheFile) else model,
                    createContextCache = if (contextCache != null && !cacheMatched) contextCacheFile else null)
            }
            finally { report.put("sessionCreateNs", System.nanoTime() - createStart) }
            val active = requireNotNull(session)
            report.put("contextCacheHit", cacheMatched)
            report.put("strictSessionCreated", true).put("memoryAfterSession", memory())
                .put("actualProvider", "QNNExecutionProvider")
                .put("actualProviderEvidence", "Session creation succeeded with only QNN HTP registered and CPU fallback disabled; independent execution profile follows when requested.")
            phase = "session_metadata"; checkpoint()
            verifySession(active, inputSpecs, outputSpecs)
            if (contextCache != null) {
                contextCache.publishIdentity()
                report.put("contextCacheAvailable", contextCache.matches())
                    .put("contextCacheBytes", requireNotNull(contextCacheFile).length())
                check(contextCache.matches()) { "Requested QNN context cache was not published" }
            }
            phase = "warmups"; checkpoint()
            val warmupRows = JSONArray(); report.put("warmups", warmupRows)
            repeat(warmups) { warmupRows.put(runOnce(active, inputs, it)); checkpoint() }
            phase = "samples"; checkpoint()
            val sampleRows = JSONArray(); report.put("samples", sampleRows)
            val cpuStart = Process.getElapsedCpuTime()
            repeat(samples) { sampleRows.put(runOnce(active, inputs, it)); checkpoint() }
            val thermalGatePassed = (0 until sampleRows.length()).all { index ->
                val row = sampleRows.getJSONObject(index)
                row.getInt("thermalBefore") in 0 until PowerManager.THERMAL_STATUS_SEVERE &&
                    row.getInt("thermalAfter") in 0 until PowerManager.THERMAL_STATUS_SEVERE
            }
            report.put("processCpuMsDuringSamples", Process.getElapsedCpuTime() - cpuStart)
                .put("benchmarkCompleted", true).put("memoryAfterBenchmark", memory())
                .put("thermalGatePassed", thermalGatePassed)
                .put("thermalTimingScope", "All measured runs must start and end below Android SEVERE (3). False or unavailable requires a cool rerun before latency decisions; samples remain recorded.")
            val sorted = (0 until sampleRows.length()).map { sampleRows.getJSONObject(it).getLong("runNs") }.sorted()
            report.put("timingSummary", JSONObject().put("medianRunNs", if (sorted.size % 2 == 1)
                sorted[sorted.size / 2].toDouble() else (sorted[sorted.size / 2 - 1].toDouble() + sorted[sorted.size / 2]) / 2.0)
                .put("minRunNs", sorted.first()).put("p90RunNs", sorted[(kotlin.math.ceil(sorted.size * 0.9).toInt() - 1).coerceAtLeast(0)])
                .put("maxRunNs", sorted.last()))
            active.close(); session = null
            phase = "profile"; checkpoint()
            val profile = JSONObject().put("requested", captureProfile).put("includedInBenchmarkTimings", false)
            report.put("profile", profile)
            if (captureProfile) {
                val profileId = "$caseId-${Process.myPid()}-${report.getLong("startedUnixMs") }"
                val qnnFile = File(results, "$profileId-qnn.csv")
                val ortPrefix = File(results, "$profileId-ort")
                profile.put("qnnProfilePath", qnnFile.absolutePath).put("qnnProfilingLevel", "detailed")
                try {
                    val profileStart = System.nanoTime()
                    try { session = openSession(environment, model, ortPrefix, qnnFile) }
                    finally { profile.put("sessionCreateNs", System.nanoTime() - profileStart) }
                    val profiler = requireNotNull(session)
                    profile.put("run", runOnce(profiler, inputs, 0))
                    val ortPath = profiler.endProfiling()
                    profile.put("ortProfilePath", ortPath)
                    profiler.close(); session = null
                    profile.put("ort", profileSummary(File(ortPath)))
                    profile.put("qnnProfileExists", qnnFile.isFile).put("qnnProfileBytes", qnnFile.length())
                    profile.put("status", "completed")
                    check(!profile.getJSONObject("ort").getBoolean("cpuProviderObserved")) { "Strict profile unexpectedly reports CPUExecutionProvider" }
                } catch (t: Throwable) {
                    profile.put("status", "failed").put("failure", failure(t, "profile"))
                    // Profile failure is separate from the already saved, unprofiled measurements.
                }
            }
            report.put("status", if (captureProfile && profile.optString("status") == "failed") "completed_with_profile_error" else "completed")
        } catch (t: Throwable) {
            failureToThrow = t
            report.put("status", "failed").put("failure", failure(t, phase))
        } finally {
            try { session?.close() } catch (t: Throwable) { report.put("sessionCloseError", t.toString()) }
            inputs.values.forEach { try { it.close() } catch (_: Throwable) { } }
            report.put("thermalAfter", thermal()).put("memoryAfter", memory())
                .put("finishedUnixMs", System.currentTimeMillis())
            phase = "finished"
            checkpoint()
            println("DAGR_NPU_GATE0_JSON $report")
        }
        if (failureToThrow != null) throw AssertionError("Gate 0 failed; structured result: ${resultFile.absolutePath}", failureToThrow)
    }
}
