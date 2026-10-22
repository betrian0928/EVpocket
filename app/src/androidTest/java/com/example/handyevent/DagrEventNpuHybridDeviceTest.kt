package com.example.handyevent

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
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
import java.lang.reflect.InvocationTargetException
import java.lang.reflect.Method
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.sqrt

/**
 * Experimental pool1 -> full layer2 hybrid gate, test APK only.
 *
 * -e dagrNpuHybridCase <case_id> (or dagrNpuCase) selects files/npu_event_gate0/case.
 * -e dagrHybridSource dsec_pool1 (default) runs the actual resident Vulkan block1 and
 * pool1; golden_deep consumes the official tiny backbone fixture without a prefix.
 * -e dagrNpuSamples 10, -e dagrNpuWarmups 5, -e dagrNpuContextCache false.
 *
 * The shipped pipeline has no public stage boundary. This test binds its existing
 * private stage methods, verifies their exact signatures, and calls them sequentially
 * under the pipeline's exclusive native-engine ownership. No production code, neighbor
 * builder, capacity rule, weights, pooling or graph ordering is replaced. In particular,
 * an observer is NEVER installed: it would force a full block1 Java readback.
 *
 * Paired arms share the exact same real pool output. HTP input packing, host/device
 * transfer, execution, output extraction to a reusable Java array and release are timed.
 * Numerical comparison is outside the measured region.
 * This only evaluates layer2; it is not an end-to-end mixed-branch deployment claim.
 */
@RunWith(AndroidJUnit4::class)
class DagrEventNpuHybridDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private val args get() = InstrumentationRegistry.getArguments()
    private fun thermal() = context.getSystemService(PowerManager::class.java).currentThermalStatus
    private fun native(ok: Boolean) { check(ok) { DagrGraphNative.lastError() } }

    private fun hash(bytes: ByteArray) = MessageDigest.getInstance("SHA-256").digest(bytes)
        .joinToString("") { "%02x".format(it.toInt() and 255) }

    private fun stagesJson(timings: List<DagrEventTiming>) = JSONArray(timings.map { t ->
        JSONObject().put("stage", t.stage).put("wallNs", t.wallNs).put("engineWallNs", t.engineWallNs)
            .put("prepareNs", t.prepareNs).put("dispatchWallNs", t.dispatchWallNs)
            .put("gpuNs", t.gpuNs).put("readbackNs", t.readbackNs)
    })

    private data class HostGraph(val token: Any, val x: FloatArray, val pos: FloatArray,
                                 val n: Int, val channels: Int, val edges: IntArray, val edgeCount: Int)
    private data class NpuTiming(val runNs: Long, val outputExtractNs: Long, val releaseNs: Long)

    /** Bind once before timing. A mismatched installed APK fails; there is no substitute implementation. */
    private class ExistingStages(private val pipeline: DagrEventPipeline) {
        private val clazz = DagrEventPipeline::class.java
        private val graphClass = Class.forName("com.example.handyevent.DagrEventPipeline\$Graph")
        private val slotClass = Class.forName("com.example.handyevent.DagrEventPipeline\$Slot")
        private fun method(name: String, vararg types: Class<*>): Method =
            clazz.getDeclaredMethod(name, *types).apply { isAccessible = true }
        private val bool = Boolean::class.javaPrimitiveType!!
        private val integer = Int::class.javaPrimitiveType!!
        private val block = method("runBlock1", FloatArray::class.java, FloatArray::class.java,
            DagrFeatureMap::class.java, bool, bool, bool, bool, bool, bool, bool)
        private val slot = method("slot", String::class.java)
        private val pool = method("runPool", integer, graphClass, slotClass, DagrFeatureMap::class.java, bool)
        private val coordinates = method("appendCoordinates", graphClass)
        private val layer = method("runLayer", String::class.java, graphClass, Float::class.javaPrimitiveType!!)
        private val timings = clazz.getDeclaredField("currentTimings").apply { isAccessible = true }
        private val observer = clazz.getDeclaredField("currentObserver").apply { isAccessible = true }
        private val graphFields = listOf("x", "pos", "n", "channels", "edges", "edgeCount").associateWith {
            graphClass.getDeclaredField(it).apply { isAccessible = true }
        }
        private fun invoke(method: Method, vararg values: Any): Any {
            try { return requireNotNull(method.invoke(pipeline, *values)) }
            catch (t: InvocationTargetException) { throw (t.targetException ?: t) }
        }
        fun resetTimings() {
            check(observer.get(pipeline) == null) { "Hybrid timing prohibits stage observers" }
            timings.set(pipeline, mutableListOf<DagrEventTiming>())
        }
        @Suppress("UNCHECKED_CAST")
        fun timings(): List<DagrEventTiming> = (timings.get(pipeline) as List<DagrEventTiming>).toList()
        fun bindings() = JSONArray(listOf(block, slot, pool, coordinates, layer).map { it.toGenericString() })
        fun view(token: Any): HostGraph = HostGraph(token,
            graphFields.getValue("x").get(token) as FloatArray,
            graphFields.getValue("pos").get(token) as FloatArray,
            graphFields.getValue("n").getInt(token), graphFields.getValue("channels").getInt(token),
            requireNotNull(graphFields.getValue("edges").get(token) as IntArray?),
            graphFields.getValue("edgeCount").getInt(token))
        fun pool1(pos: FloatArray, polarity: FloatArray, f0: DagrFeatureMap, f1: DagrFeatureMap): HostGraph {
            val resident = invoke(block, pos, polarity, f0, false, false, true, true, false, false, false)
            return view(invoke(pool, 1, resident, invoke(slot, "block1"), f1, true))
        }
        fun appendCoordinates(graph: HostGraph) = view(invoke(coordinates, graph.token))
        fun layer2(graph: HostGraph) = view(invoke(layer, "layer2", graph.token, 0.0625f))
        fun fixtureGraph(x: FloatArray, pos: FloatArray, edges: IntArray, channels: Int): HostGraph {
            val constructor = graphClass.getDeclaredConstructor(FloatArray::class.java, FloatArray::class.java,
                integer, integer, IntArray::class.java, integer, DagrGraphDegreeCache::class.java, bool)
                .apply { isAccessible = true }
            return view(constructor.newInstance(x, pos, pos.size / 3, channels, edges, edges.size / 2,
                DagrGraphDegreeCache(), false))
        }
    }

    /** Reusable host buffers; every graph edge is packed in its original destination-row order. */
    private class PackedInputs(private val environment: OrtEnvironment, manifest: JSONObject,
                               private val packMode: String) : AutoCloseable {
        val n = manifest.getJSONObject("shape").getInt("n")
        val k = manifest.getJSONObject("shape").getInt("k")
        private val floats = linkedMapOf<String, java.nio.FloatBuffer>()
        private val integers = linkedMapOf<String, java.nio.IntBuffer>()
        val tensors = linkedMapOf<String, OnnxTensor>()
        val bytes: Long
        val mode: String
        private val degree = IntArray(n)
        private val neighborsAudit = IntArray(n * k)
        private val cursor = IntArray(n)
        private val taps = IntArray(4)
        private val coef = FloatArray(4)
        private val heapX: FloatArray
        private val heapBasis: FloatArray
        private val heapCoefficients: FloatArray
        private val heapIndices: IntArray
        private val bulkXBuffer: java.nio.FloatBuffer
        private val bulkFloatBuffer: java.nio.FloatBuffer
        private val bulkIndexBuffer: java.nio.IntBuffer
        init {
            require(packMode in setOf("bulk", "scalar"))
            val inputs = manifest.getJSONArray("inputs")
            var total = 0L
            for (i in 0 until inputs.length()) {
                val spec = inputs.getJSONObject(i)
                val shape = spec.getJSONArray("shape").let { a -> LongArray(a.length()) { a.getLong(it) } }
                val count = shape.fold(1L) { count, dimension -> Math.multiplyExact(count, dimension) }
                require(count > 0 && count <= Int.MAX_VALUE / 4)
                val name = spec.getString("name")
                val buffer = ByteBuffer.allocateDirect(count.toInt() * 4).order(ByteOrder.nativeOrder())
                when (spec.getString("dtype")) {
                    "float32" -> buffer.asFloatBuffer().also {
                        floats[name] = it; tensors[name] = OnnxTensor.createTensor(environment, it, shape)
                    }
                    "int32" -> buffer.asIntBuffer().also {
                        integers[name] = it; tensors[name] = OnnxTensor.createTensor(environment, it, shape)
                    }
                    else -> error("Unsupported hybrid IO type for $name")
                }
                total += count * 4
            }
            mode = when {
                tensors.keys == setOf("x", "neighbors", "basis") -> "a"
                tensors.keys == setOf("x", "projected_indices", "coefficients") -> "b"
                else -> error("Unexpected complete layer2 model inputs: ${tensors.keys}")
            }
            require(floats.getValue("x").capacity() == (n + 1) * 82)
            if (mode == "a") {
                require(integers.getValue("neighbors").capacity() == n * k)
                require(floats.getValue("basis").capacity() == n * 25 * k)
            } else {
                require(integers.getValue("projected_indices").capacity() == n * k * 4)
                require(floats.getValue("coefficients").capacity() == n * k * 4)
            }
            bytes = total
            bulkXBuffer = floats.getValue("x")
            bulkFloatBuffer = floats.getValue(if (mode == "a") "basis" else "coefficients")
            bulkIndexBuffer = integers.getValue(if (mode == "a") "neighbors" else "projected_indices")
            heapX = FloatArray(bulkXBuffer.capacity())
            heapBasis = FloatArray(if (mode == "a") bulkFloatBuffer.capacity() else 0)
            heapCoefficients = FloatArray(if (mode == "b") bulkFloatBuffer.capacity() else 0)
            heapIndices = IntArray(bulkIndexBuffer.capacity())
        }
        fun pack(graph: HostGraph, audit: Boolean = false): JSONObject? {
            if (!audit) {
                if (packMode == "bulk") packBulk(graph) else packScalar(graph)
                return null
            }
            // The unchanged scalar implementation is an independent transport oracle.
            // Compare every input word, including padding and the sentinel, outside
            // all warmup/sample timers on the SAME graph token and values.
            val topology = requireNotNull(packScalar(graph, audit = true))
            val scalarFloats = floats.mapValues { (_, buffer) ->
                val copy = buffer.duplicate(); copy.clear()
                FloatArray(copy.capacity()).also { copy.get(it) }
            }
            val scalarIntegers = integers.mapValues { (_, buffer) ->
                val copy = buffer.duplicate(); copy.clear()
                IntArray(copy.capacity()).also { copy.get(it) }
            }
            packBulk(graph)
            for ((name, expected) in scalarFloats) {
                val actual = floats.getValue(name)
                for (i in expected.indices) check(expected[i].toRawBits() == actual.get(i).toRawBits()) {
                    "Bulk pack float bits differ from scalar: $name[$i]"
                }
            }
            for ((name, expected) in scalarIntegers) {
                val actual = integers.getValue(name)
                for (i in expected.indices) check(expected[i] == actual.get(i)) {
                    "Bulk pack integer differs from scalar: $name[$i]"
                }
            }
            return topology.put("packMode", packMode).put("bulkAgainstScalarBitsMatch", true)
                .put("auditScope", "One untimed same-graph comparison of all transported words, including zero padding and sentinel")
                .put("comparedFloatWords", scalarFloats.values.sumOf { it.size.toLong() })
                .put("comparedIntegerWords", scalarIntegers.values.sumOf { it.size.toLong() })
                .put("additionalReusableHeapBytes", bytes).put("bulkPutsPerPack", tensors.size)
        }

        /** Write reusable heap arrays; perform exactly one bulk direct-buffer put per tensor. */
        private fun packBulk(graph: HostGraph) {
            require(graph.n == n && graph.channels == 82 && graph.x.size == n * 82)
            require(graph.edges.size == 2 * graph.edgeCount)
            val basisMode = mode == "a"
            val degree = this.degree
            val indices = heapIndices
            val basis = heapBasis
            val coefficients = heapCoefficients
            val positions = graph.pos
            val edges = graph.edges
            val edgeCount = graph.edgeCount
            val taps = this.taps
            val coef = this.coef
            degree.fill(0)
            indices.fill(if (basisMode) n else n * 25)
            if (basisMode) basis.fill(0f) else coefficients.fill(0f)
            System.arraycopy(graph.x, 0, heapX, 0, graph.x.size)
            heapX.fill(0f, graph.x.size, heapX.size)
            for (e in 0 until edgeCount) {
                val src = edges[e]; val dst = edges[edgeCount + e]
                require(src in 0 until n && dst in 0 until n)
                val slot = degree[dst]++
                require(slot < k) { "Actual incoming degree ${slot + 1} exceeds NPU capacity $k; refusing to truncate" }
                val vx = ((positions[3 * src] - positions[3 * dst]) / 0.125f + 0.5f).coerceIn(0f, 1f) * 4f
                val vy = ((positions[3 * src + 1] - positions[3 * dst + 1]) / 0.125f + 0.5f).coerceIn(0f, 1f) * 4f
                val ix = floor(vx).toInt(); val iy = floor(vy).toInt()
                val jx = minOf(ix + 1, 4); val jy = minOf(iy + 1, 4)
                val ax = vx - ix; val ay = vy - iy
                taps[0] = ix + 5 * iy; taps[1] = jx + 5 * iy; taps[2] = ix + 5 * jy; taps[3] = jx + 5 * jy
                coef[0] = (1 - ax) * (1 - ay); coef[1] = ax * (1 - ay)
                coef[2] = (1 - ax) * ay; coef[3] = ax * ay
                if (basisMode) {
                    for (tap in 0..3) {
                        val offset = (dst * 25 + taps[tap]) * k + slot
                        basis[offset] += coef[tap]
                    }
                    indices[dst * k + slot] = src
                } else {
                    val offset = (dst * k + slot) * 4
                    val projected = src * 25
                    for (tap in 0..3) {
                        indices[offset + tap] = projected + taps[tap]
                        coefficients[offset + tap] = coef[tap]
                    }
                }
            }
            bulkXBuffer.clear(); bulkXBuffer.put(heapX); bulkXBuffer.rewind()
            bulkIndexBuffer.clear(); bulkIndexBuffer.put(indices); bulkIndexBuffer.rewind()
            bulkFloatBuffer.clear(); bulkFloatBuffer.put(if (basisMode) basis else coefficients); bulkFloatBuffer.rewind()
        }

        /** Original scalar-direct implementation retained verbatim as an optional diagnostic. */
        private fun packScalar(graph: HostGraph, audit: Boolean = false): JSONObject? {
            require(graph.n == n && graph.channels == 82 && graph.x.size == n * 82)
            require(graph.edges.size == 2 * graph.edgeCount)
            degree.fill(0)
            if (audit) neighborsAudit.fill(n)
            // Sum aggregation: coefficients are zero for padded slots; they never
            // alter counts and the extra node's feature row is exactly zero.
            floats.forEach { (name, buffer) -> if (name != "x") for (i in 0 until buffer.capacity()) buffer.put(i, 0f) }
            val xBuffer = floats.getValue("x")
            xBuffer.clear(); xBuffer.put(graph.x)
            for (i in graph.x.size until xBuffer.capacity()) xBuffer.put(i, 0f)
            xBuffer.rewind()
            val packedIndices = integers.getValue(if (mode == "a") "neighbors" else "projected_indices")
            for (i in 0 until packedIndices.capacity()) packedIndices.put(i, if (mode == "a") n else n * 25)
            for (e in 0 until graph.edgeCount) {
                val src = graph.edges[e]; val dst = graph.edges[graph.edgeCount + e]
                require(src in 0 until n && dst in 0 until n)
                val slot = degree[dst]++
                require(slot < k) { "Actual incoming degree ${slot + 1} exceeds NPU capacity $k; refusing to truncate" }
                if (audit) neighborsAudit[dst * k + slot] = src
                val vx = ((graph.pos[3 * src] - graph.pos[3 * dst]) / 0.125f + 0.5f).coerceIn(0f, 1f) * 4f
                val vy = ((graph.pos[3 * src + 1] - graph.pos[3 * dst + 1]) / 0.125f + 0.5f).coerceIn(0f, 1f) * 4f
                val ix = floor(vx).toInt(); val iy = floor(vy).toInt()
                val jx = minOf(ix + 1, 4); val jy = minOf(iy + 1, 4)
                val ax = vx - ix; val ay = vy - iy
                taps[0] = ix + 5 * iy; taps[1] = jx + 5 * iy; taps[2] = ix + 5 * jy; taps[3] = jx + 5 * jy
                coef[0] = (1 - ax) * (1 - ay); coef[1] = ax * (1 - ay)
                coef[2] = (1 - ax) * ay; coef[3] = ax * ay
                for (tap in 0..3) {
                    if (mode == "a") {
                        val offset = (dst * 25 + taps[tap]) * k + slot
                        val basis = floats.getValue("basis")
                        basis.put(offset, basis.get(offset) + coef[tap])
                    } else {
                        val offset = (dst * k + slot) * 4 + tap
                        packedIndices.put(offset, src * 25 + taps[tap])
                        floats.getValue("coefficients").put(offset, coef[tap])
                    }
                }
                if (mode == "a") packedIndices.put(dst * k + slot, src)
            }
            // Verify the packed topology by unpacking in the original edge-column
            // order. No sort, reconstruction, dropped edge or changed slot is allowed.
            if (!audit) return null
            cursor.fill(0)
            for (e in 0 until graph.edgeCount) {
                val dst = graph.edges[graph.edgeCount + e]
                check(neighborsAudit[dst * k + cursor[dst]++] == graph.edges[e]) { "Packed edge order changed" }
            }
            check(degree.sum() == graph.edgeCount)
            return JSONObject().put("nodes", n).put("edges", graph.edgeCount).put("capacityK", k)
                .put("actualMaxIncoming", degree.maxOrNull() ?: 0).put("inputBytes", bytes)
                .put("slotOrderVerified", true).put("edgesTruncated", 0).put("padding", "zero sentinel and zero coefficients")
        }
        override fun close() { tensors.values.forEach { it.close() } }
    }

    private fun errors(reference: FloatArray, actual: FloatArray): JSONObject {
        require(reference.size == actual.size)
        var maxAbs = 0.0; var scale = 1.0; var errorSq = 0.0; var refSq = 0.0
        for (i in reference.indices) {
            require(reference[i].isFinite() && actual[i].isFinite()) { "Non-finite output at $i" }
            val difference = abs(actual[i].toDouble() - reference[i])
            maxAbs = maxOf(maxAbs, difference); scale = maxOf(scale, abs(reference[i].toDouble()))
            errorSq += difference * difference; refSq += reference[i].toDouble() * reference[i]
        }
        return JSONObject().put("elements", reference.size).put("maxAbs", maxAbs)
            .put("normalizedMaxAbs", maxAbs / scale).put("relativeL2", sqrt(errorSq / maxOf(refSq, 1e-30)))
            .put("finite", true).put("acceptance", "Informative tensor comparison; detector-level acceptance remains required")
    }

    @Test fun actualPool1ToStrictHtpLayer2AgainstVulkan() {
        val caseId = requireNotNull(args.getString("dagrNpuHybridCase") ?: args.getString("dagrNpuCase"))
        require(caseId.matches(Regex("[A-Za-z0-9][A-Za-z0-9_.-]*")))
        val root = File(context.filesDir, "npu_event_gate0")
        val folder = File(root, caseId)
        val output = File(root, "results/$caseId-hybrid.json").apply { parentFile!!.mkdirs() }
        val manifestBytes = File(folder, "manifest.json").readBytes()
        val manifest = JSONObject(String(manifestBytes, Charsets.UTF_8))
        require(manifest.getInt("schema_version") == 1 && manifest.getString("case_id") == caseId)
        val source = args.getString("dagrHybridSource") ?: "dsec_pool1"
        require(source in setOf("dsec_pool1", "golden_deep"))
        val samples = (args.getString("dagrNpuSamples") ?: "10").toInt()
        val warmups = (args.getString("dagrNpuWarmups") ?: "5").toInt()
        val layer2Mode = (args.getString("dagrHybridLayer2Mode") ?: "6").toInt()
        val packMode = args.getString("dagrHybridPackMode") ?: "bulk"
        require(samples in 1..100 && warmups in 1..30)
        require(layer2Mode in setOf(0, 6))
        require(packMode in setOf("bulk", "scalar"))
        val report = JSONObject().put("schema_version", 1).put("case_id", caseId).put("status", "running")
            .put("manifestSha256", hash(manifestBytes)).put("source", source).put("strict", true)
            .put("pid", Process.myPid()).put("startedUnixMs", System.currentTimeMillis())
            .put("scope", "Actual Vulkan pool1 host boundary to full strict HTP layer2, with same-input Vulkan layer2 control. Deeper layers and detection heads are not executed by the hybrid arm.")
            .put("boundaryAccounting", "GPU fence/JNI readback/active host copies are already inside pool1 wall/readback. Do not add readback again. hybridTotalNs adds prefix + appendCoordinates + hostPack + synchronous QNN run + required output extraction and release. qnnRunNs alone is only the resident-consumer lower bound.")
            .put("productionChanges", false).put("observerInstalled", false)
            .put("mode", "resident stages/descriptors, native block input and bridge, active pool output regions, deep epilogue128, accepted block1StaticChannels; remaining experiment modes explicitly disabled")
            .put("layer2ShaderMode", layer2Mode).put("vulkanControl", if (layer2Mode == 6) "accepted production mode6" else "optional reference mode0; not the current performance baseline")
            .put("packMode", packMode).put("packTimingScope", "Required coordinate/basis/index computation and transport only; one-time scalar/bulk bit audit is outside timings")
        var session: OrtSession? = null
        var pipeline: DagrEventPipeline? = null
        var packed: PackedInputs? = null
        var phase = "fixture"
        var failed: Throwable? = null
        fun save() { report.put("phase", phase).put("updatedUnixMs", System.currentTimeMillis()); output.writeText(report.toString(2)) }
        try {
            save()
            val rgbRoot = File(args.getString("dagrRgbDir") ?: File(context.filesDir, "dagr-rgb").absolutePath)
            val events = if (source == "dsec_pool1") DagrGolden("golden_event_dsec0", File(rgbRoot, "golden_event_dsec0")) else null
            val rgb = if (source == "dsec_pool1") DagrGolden("golden_rgb_dsec0", File(rgbRoot, "golden_rgb_dsec0")) else null
            val positions = events?.floats("event_pos")
            val polarity = events?.floats("event_polarity")
            val f0 = rgb?.let { DagrFeatureMap(16, 108, 160, it.floats("feature_0")) }
            val f1 = rgb?.let { DagrFeatureMap(64, 54, 80, it.floats("feature_1")) }
            if (positions != null && polarity != null) DagrEventInputValidation.validate(positions, polarity, false)
            val official = if (source == "golden_deep") DagrGolden("golden_deep") else null
            phase = "pipeline_and_bindings"; save()
            pipeline = DagrEventPipeline(context.assets, DagrCheckpointSource(context.assets), reuseBuffers = true,
                residentStages = true, residentDescriptors = true, nativeBlockInput = true,
                nativeBlockBridge = true, poolImageSampling = true, poolOutputRegions = true,
                deepPackedEpilogueLanes = 128)
            val engine = ExistingStages(requireNotNull(pipeline))
            report.put("stageBindings", engine.bindings())
            native(DagrGraphNative.setDeepPackedEpilogue(128))
            native(DagrGraphNative.setDetailedPoolProfiling(false))
            native(DagrGraphNative.setFusedPoolTapPrepare(false))
            native(DagrGraphNative.setDetailedKernelProfiling(false))
            native(DagrGraphNative.setBlock1GpuCandidates(false, 0, 0))
            native(DagrGraphNative.setBlockOutputFiniteCheckMode(false))
            native(DagrGraphNative.setPoolEventFiniteCheckMode(false))
            native(DagrGraphNative.setBlock1StaticChannels(true))
            native(DagrGraphNative.setFollowThroughCandidates(false, layer2Mode))
            native(DagrGraphNative.setResidentPoolEvents(false))
            native(DagrGraphNative.setValidatedPoolHandoff(false))
            native(DagrGraphNative.setVectorizedPoolTaps(false))
            native(DagrGraphNative.setVectorizedPoolArithmetic(false))
            val goldenGraph = official?.let { engine.fixtureGraph(it.floats("layer2_in_x"),
                it.floats("layer2_in_pos"), it.ints("layer2_in_edge"), 82) }
            fun boundary(): Pair<HostGraph, JSONObject> {
                engine.resetTimings()
                val start = System.nanoTime()
                val pooled = if (goldenGraph == null) engine.pool1(requireNotNull(positions), requireNotNull(polarity),
                    requireNotNull(f0), requireNotNull(f1)) else goldenGraph
                val hostVisible = System.nanoTime()
                val input = if (pooled.channels == 80) engine.appendCoordinates(pooled) else pooled
                val appended = System.nanoTime()
                return input to JSONObject().put("prefixNs", if (goldenGraph == null) hostVisible - start else 0L)
                    .put("appendCoordinatesNs", appended - hostVisible).put("prefixStages", stagesJson(engine.timings()))
                    .put("pool1HostFeatureBytes", pooled.n.toLong() * pooled.channels * 4)
                    .put("pool1HostGeometryBytes", pooled.pos.size.toLong() * 4 + pooled.edges.size.toLong() * 4)
            }
            phase = "first_boundary"; save()
            val (firstGraph, firstBoundary) = boundary()
            report.put("firstBoundary", firstBoundary).put("nodeCount", firstGraph.n).put("edgeCount", firstGraph.edgeCount)
            if (events != null) {
                val poolX = events.floats("pool1_x"); val poolPos = events.floats("pool1_pos")
                require(firstGraph.edges.contentEquals(events.ints("pool1_edges"))) { "Actual pool1 topology differs from the DSEC reference" }
                require(poolX.size == firstGraph.n * 80)
                val reference = FloatArray(firstGraph.n * 82)
                repeat(firstGraph.n) { i ->
                    System.arraycopy(poolX, i * 80, reference, i * 82, 80)
                    reference[i * 82 + 80] = poolPos[i * 3]; reference[i * 82 + 81] = poolPos[i * 3 + 1]
                }
                val conformance = errors(reference, firstGraph.x)
                report.put("pool1AgainstDsecReference", conformance).put("pool1TopologyMatchesDsecReference", true)
                    .put("pool1PositionsAgainstDsecReference", errors(poolPos, firstGraph.pos))
                require(conformance.getDouble("normalizedMaxAbs") < 1e-4) { "Actual pool1 violates the existing fp32 tensor contract" }
            }
            DagrQnnEnvironment.prepare(context)
            val available = OrtEnvironment.getAvailableProviders().map { it.toString() }
            report.put("availableProviders", JSONArray(available)); check("QNN" in available) { "QNN provider missing" }
            val environment = OrtEnvironment.getEnvironment()
            packed = PackedInputs(environment, manifest, packMode)
            val inputBuffers = requireNotNull(packed)
            report.put("packing", inputBuffers.pack(firstGraph, audit = true))
            phase = "session_create"; save()
            val model = File(folder, manifest.getString("model")).canonicalFile
            require(model.path.startsWith(folder.canonicalPath + File.separator) && model.isFile)
            val cacheEnabled = (args.getString("dagrNpuContextCache") ?: "false").toBooleanStrict()
            val cacheFile = File(root, "results/$caseId-hybrid-ctx.onnx")
            val cache = if (cacheEnabled) DagrQnnContextCache(cacheFile, model,
                "ort-1.20.0/qnn-2.27.0/HTP/" + android.os.Build.FINGERPRINT,
                "hybrid-layer2/fp16=1/strict=1/finalization=3/sustained/intra1/inter1/spin0/ALL_OPT") else null
            val hit = cache?.matches() == true
            if (cache != null && !hit) cache.invalidate()
            report.put("contextCacheMatched", hit).put("contextCacheHit", false)
                .put("contextCacheFile", if (cacheEnabled) cacheFile.absolutePath else JSONObject.NULL)
            val createStart = System.nanoTime()
            try {
                OrtSession.SessionOptions().use { options ->
                    options.setIntraOpNumThreads(1); options.setInterOpNumThreads(1)
                    options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    options.addConfigEntry("session.intra_op.allow_spinning", "0")
                    options.addConfigEntry("session.inter_op.allow_spinning", "0")
                    options.addConfigEntry("session.disable_cpu_ep_fallback", "1")
                    options.addQnn(mapOf("backend_path" to "libQnnHtp.so", "enable_htp_fp16_precision" to "1",
                        "htp_performance_mode" to "sustained_high_performance",
                        "htp_graph_finalization_optimization_mode" to "3", "profiling_level" to "off"))
                    if (cache != null && !hit) {
                        options.addConfigEntry("ep.context_enable", "1")
                        options.addConfigEntry("ep.context_file_path", cacheFile.absolutePath)
                        options.addConfigEntry("ep.context_embed_mode", "1")
                    }
                    session = environment.createSession(if (hit) cacheFile.absolutePath else model.absolutePath, options)
                }
            } finally { report.put("sessionCreateNs", System.nanoTime() - createStart) }
            val npu = requireNotNull(session)
            require(npu.inputNames == inputBuffers.tensors.keys && npu.outputNames == setOf("out"))
            val outInfo = npu.outputInfo.getValue("out").info as TensorInfo
            require(outInfo.type == OnnxJavaType.FLOAT && outInfo.shape.contentEquals(longArrayOf(firstGraph.n.toLong(), 64)))
            cache?.publishIdentity()
            report.put("strictSessionCreated", true).put("actualProvider", "QNNExecutionProvider")
                .put("actualProviderEvidence", "Only HTP QNN registered with session.disable_cpu_ep_fallback=1; no retry")
                .put("contextCacheHit", hit)
            val npuOutput = FloatArray(firstGraph.n * 64)
            fun npuRun(): NpuTiming {
                val start = System.nanoTime()
                val result = npu.run(inputBuffers.tensors)
                val returned = System.nanoTime()
                var copied = returned
                try {
                    val tensor = result.get("out").get() as OnnxTensor
                    tensor.floatBuffer.get(npuOutput)
                    copied = System.nanoTime()
                } finally { result.close() }
                val released = System.nanoTime()
                return NpuTiming(returned - start, copied - returned, released - copied)
            }
            var lastGraph = firstGraph
            var lastVulkan = FloatArray(0)
            phase = "warmups"; save()
            repeat(warmups) {
                val graph = boundary().first
                inputBuffers.pack(graph); npuRun(); engine.layer2(graph)
            }
            phase = "paired_samples"; save()
            val rows = JSONArray(); report.put("samples", rows)
            repeat(samples) { index ->
                val before = thermal()
                val (graph, row) = boundary()
                val packStart = System.nanoTime()
                inputBuffers.pack(graph)
                val packNs = System.nanoTime() - packStart
                var vulkanNs = 0L
                val qnn: NpuTiming
                var vulkanStages = JSONArray()
                fun vulkan() {
                    engine.resetTimings()
                    val start = System.nanoTime()
                    lastVulkan = engine.layer2(graph).x
                    vulkanNs = System.nanoTime() - start
                    vulkanStages = stagesJson(engine.timings())
                }
                if (index % 2 == 0) { vulkan(); qnn = npuRun() } else { qnn = npuRun(); vulkan() }
                val shared = row.getLong("prefixNs") + row.getLong("appendCoordinatesNs")
                row.put("index", index).put("order", if (index % 2 == 0) "Vulkan,QNN" else "QNN,Vulkan")
                    .put("hostPackNs", packNs).put("qnnRunNs", qnn.runNs).put("outputExtractNs", qnn.outputExtractNs)
                    .put("outputReleaseNs", qnn.releaseNs).put("vulkanLayer2Ns", vulkanNs)
                    .put("hybridTotalNs", shared + packNs + qnn.runNs + qnn.outputExtractNs + qnn.releaseNs)
                    .put("hybridResidentConsumerLowerBoundNs", shared + packNs + qnn.runNs)
                    .put("vulkanPrefixAndLayer2Ns", shared + vulkanNs)
                    .put("vulkanLayer2Stages", vulkanStages).put("thermalBefore", before).put("thermalAfter", thermal())
                rows.put(row); lastGraph = graph; save()
            }
            phase = "untimed_numeric_validation"; save()
            // Both owned outputs came from exactly the same last real pool graph.
            report.put("qnnAgainstSameInputVulkan", errors(lastVulkan, npuOutput))
            if (official != null) report.put("qnnAgainstOfficialGolden", errors(official.floats("layer2_out_x"), npuOutput))
            if (events != null) report.put("qnnAgainstDsecLayer2Reference", errors(events.floats("layer2_x"), npuOutput))
            if (official != null) report.put("vulkanAgainstOfficialGolden", errors(official.floats("layer2_out_x"), lastVulkan))
            fun median(field: String): Double {
                val values = (0 until rows.length()).map { rows.getJSONObject(it).getLong(field) }.sorted()
                return if (values.size % 2 == 1) values[values.size / 2].toDouble()
                else (values[values.size / 2 - 1].toDouble() + values[values.size / 2]) / 2.0
            }
            report.put("medians", JSONObject().put("prefixNs", median("prefixNs"))
                .put("hostPackNs", median("hostPackNs")).put("qnnRunNs", median("qnnRunNs"))
                .put("outputExtractNs", median("outputExtractNs")).put("outputReleaseNs", median("outputReleaseNs"))
                .put("vulkanLayer2Ns", median("vulkanLayer2Ns")).put("hybridTotalNs", median("hybridTotalNs"))
                .put("vulkanPrefixAndLayer2Ns", median("vulkanPrefixAndLayer2Ns")))
                .put("thermalGatePassed", (0 until rows.length()).all { i -> rows.getJSONObject(i).let {
                    it.getInt("thermalBefore") < 3 && it.getInt("thermalAfter") < 3 } })
                .put("status", "completed")
        } catch (t: Throwable) {
            failed = t
            report.put("status", "failed").put("failure", JSONObject().put("phase", phase)
                .put("type", t.javaClass.name).put("message", t.toString())
                .put("operatorUnsupportedConfirmed", false)
                .put("scope", "Use failure phase and QNN logs; environment, binding, geometry and graph-support failures are distinct."))
        } finally {
            try { session?.close() } catch (t: Throwable) { report.put("sessionCloseError", t.toString()) }
            try { packed?.close() } catch (t: Throwable) { report.put("inputCloseError", t.toString()) }
            try { pipeline?.close() } catch (t: Throwable) { report.put("pipelineCloseError", t.toString()) }
            report.put("thermalAfter", thermal()).put("nativeHeapAllocatedBytesAfter", Debug.getNativeHeapAllocatedSize())
                .put("finishedUnixMs", System.currentTimeMillis())
            phase = "finished"; save()
            println("DAGR_NPU_HYBRID_JSON $report")
        }
        if (failed != null) throw AssertionError("Hybrid gate failed; see ${output.absolutePath}", failed)
    }

    /** Select this method explicitly: #validateRawCase; no Vulkan engine is opened. */
    @Test fun validateRawCase() {
        val caseId = requireNotNull(args.getString("dagrNpuCase") ?: args.getString("dagrNpuHybridCase"))
        require(caseId.matches(Regex("[A-Za-z0-9][A-Za-z0-9_.-]*")))
        val root = File(context.filesDir, "npu_event_gate0")
        val folder = File(root, caseId).canonicalFile
        fun file(path: String): File = File(folder, path).canonicalFile.also {
            require(it.path.startsWith(folder.path + File.separator)) { "Path escapes case directory" }
        }
        val resultFile = File(root, "results/$caseId-numerical.json").apply { parentFile!!.mkdirs() }
        val report = JSONObject().put("case_id", caseId).put("schema_version", 1).put("status", "running")
            .put("strict", true).put("pid", Process.myPid()).put("startedUnixMs", System.currentTimeMillis())
            .put("scope", "One strict HTP run against supplied raw reference; output array copy is separate from run timing. No detector-level or whole-branch acceptance claim.")
        var phase = "manifest"
        fun save() { report.put("phase", phase); resultFile.writeText(report.toString(2)) }
        val tensors = linkedMapOf<String, OnnxTensor>()
        var session: OrtSession? = null
        var failure: Throwable? = null
        try {
            save()
            val rawManifest = file("manifest.json").readBytes()
            val manifest = JSONObject(String(rawManifest, Charsets.UTF_8))
            report.put("manifestSha256", hash(rawManifest))
            require(manifest.getString("case_id") == caseId && manifest.getInt("schema_version") == 1)
            val expectedSpec = manifest.optJSONObject("expected")
            val expectedPath = expectedSpec?.getString("file") ?: manifest.getString("expected_file")
            require(expectedSpec == null || expectedSpec.optString("dtype", "float32") == "float32")
            val outputName = expectedSpec?.optString("name", "out") ?: "out"
            DagrQnnEnvironment.prepare(context)
            val providers = OrtEnvironment.getAvailableProviders().map { it.toString() }
            report.put("availableProviders", JSONArray(providers)); check("QNN" in providers) { "QNN provider missing" }
            val environment = OrtEnvironment.getEnvironment()
            phase = "inputs"; save()
            val inputs = manifest.getJSONArray("inputs")
            for (i in 0 until inputs.length()) {
                val spec = inputs.getJSONObject(i)
                val shape = spec.getJSONArray("shape").let { a -> LongArray(a.length()) { a.getLong(it) } }
                val dtype = spec.getString("dtype")
                val elements = shape.fold(1L) { count, dimension -> require(dimension > 0); Math.multiplyExact(count, dimension) }
                val bytes = Math.multiplyExact(elements, if (dtype == "int64") 8L else 4L)
                require(bytes in 1..Int.MAX_VALUE.toLong())
                val input = file(spec.getString("file")); require(input.length() == bytes)
                val buffer = ByteBuffer.allocateDirect(bytes.toInt()).order(ByteOrder.LITTLE_ENDIAN)
                input.inputStream().channel.use { channel -> while (buffer.hasRemaining()) check(channel.read(buffer) >= 0) }
                buffer.rewind()
                tensors[spec.getString("name")] = when (dtype) {
                    "float32" -> OnnxTensor.createTensor(environment, buffer.asFloatBuffer(), shape)
                    "int32" -> OnnxTensor.createTensor(environment, buffer.asIntBuffer(), shape)
                    "int64" -> OnnxTensor.createTensor(environment, buffer.asLongBuffer(), shape)
                    else -> error("Unsupported raw input dtype: $dtype")
                }
            }
            val model = file(manifest.getString("model"))
            val useCache = (args.getString("dagrNpuContextCache") ?: "false").toBooleanStrict()
            val cacheFile = File(root, "results/$caseId-ctx.onnx")
            // Exactly the Gate0 identity: raw numerical verification may reuse that
            // strict, unprofiled compiled graph after cooling without recompiling it.
            val cache = if (useCache) DagrQnnContextCache(cacheFile, model,
                "ort-1.20.0/qnn-2.27.0/HTP/" + android.os.Build.FINGERPRINT,
                "fp16=1/strict=1/finalization=3/performance=sustained_high_performance/" +
                    "opt=ALL_OPT/intra=1/inter=1/spin=0/profiling=off/embed=1") else null
            val cacheMatched = cache?.matches() == true
            if (cache != null && !cacheMatched) cache.invalidate()
            report.put("contextCacheMatched", cacheMatched).put("contextCacheHit", false)
                .put("contextCacheFile", if (useCache) cacheFile.absolutePath else JSONObject.NULL)
            phase = "session_create"; save()
            val createStart = System.nanoTime()
            try {
                OrtSession.SessionOptions().use { options ->
                    options.setIntraOpNumThreads(1); options.setInterOpNumThreads(1)
                    options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    options.addConfigEntry("session.intra_op.allow_spinning", "0")
                    options.addConfigEntry("session.inter_op.allow_spinning", "0")
                    options.addConfigEntry("session.disable_cpu_ep_fallback", "1")
                    options.addQnn(mapOf("backend_path" to "libQnnHtp.so", "enable_htp_fp16_precision" to "1",
                        "htp_performance_mode" to "sustained_high_performance", "htp_graph_finalization_optimization_mode" to "3",
                        "profiling_level" to "off"))
                    if (cache != null && !cacheMatched) {
                        options.addConfigEntry("ep.context_enable", "1")
                        options.addConfigEntry("ep.context_file_path", cacheFile.absolutePath)
                        options.addConfigEntry("ep.context_embed_mode", "1")
                    }
                    // A matched cache-load failure propagates; there is no retry.
                    session = environment.createSession(if (cacheMatched) cacheFile.absolutePath else model.absolutePath, options)
                }
            } finally { report.put("sessionCreateNs", System.nanoTime() - createStart) }
            val active = requireNotNull(session)
            require(active.inputNames == tensors.keys && outputName in active.outputNames)
            cache?.publishIdentity()
            report.put("strictSessionCreated", true).put("actualProvider", "QNNExecutionProvider")
                .put("contextCacheHit", cacheMatched).put("contextCacheAvailable", cache?.matches() == true)
            phase = "run"; save()
            val before = thermal()
            val start = System.nanoTime()
            val results = active.run(tensors)
            val returned = System.nanoTime()
            results.use {
                val tensor = results.get(outputName).get() as OnnxTensor
                require(tensor.info.type == OnnxJavaType.FLOAT)
                val copyStart = System.nanoTime()
                val buffer = tensor.floatBuffer
                val actual = FloatArray(buffer.remaining()); buffer.get(actual)
                report.put("runNs", returned - start).put("outputArrayCopyNs", System.nanoTime() - copyStart)
                // Untimed owned output artifact supports downstream detection-level
                // fusion against fixed RGB logits, not just tensor error summaries.
                val rawActual = ByteBuffer.allocate(Math.multiplyExact(actual.size, 4)).order(ByteOrder.LITTLE_ENDIAN)
                rawActual.asFloatBuffer().put(actual)
                val outputFile = File(root, "results/$caseId-numerical-output.bin")
                outputFile.writeBytes(rawActual.array())
                report.put("outputFile", outputFile.absolutePath).put("outputBytes", rawActual.capacity())
                    .put("outputSha256", hash(rawActual.array())).put("outputDtype", "float32")
                    .put("outputShape", JSONArray(tensor.info.shape.toList()))
                val rawExpected = file(expectedPath).readBytes()
                require(rawExpected.size == actual.size * 4)
                val expectedBuffer = ByteBuffer.wrap(rawExpected).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                val expected = FloatArray(actual.size); expectedBuffer.get(expected)
                report.put("referenceSha256", hash(rawExpected)).put("errors", errors(expected, actual))
            }
            report.put("thermalBefore", before).put("thermalAfter", thermal()).put("status", "completed")
        } catch (t: Throwable) {
            failure = t
            report.put("status", "failed").put("failure", JSONObject().put("phase", phase)
                .put("exception", t.javaClass.name).put("message", t.toString()).put("operatorUnsupportedConfirmed", false))
        } finally {
            try { session?.close() } catch (_: Throwable) { }
            tensors.values.forEach { try { it.close() } catch (_: Throwable) { } }
            report.put("finishedUnixMs", System.currentTimeMillis()); phase = "finished"; save()
            println("DAGR_NPU_NUMERICAL_JSON $report")
        }
        if (failure != null) throw AssertionError("Raw NPU numeric validation failed: ${resultFile.absolutePath}", failure)
    }

    /** Select #vulkanTailReference: the actual whole Vulkan branch on frozen paired DSEC inputs. */
    @Test fun vulkanTailReference() {
        val caseId = args.getString("dagrNpuCase") ?: "dsec0"
        require(caseId.matches(Regex("[A-Za-z0-9][A-Za-z0-9_.-]*")))
        val output = File(context.filesDir, "npu_event_gate0/results/$caseId-vulkan-tail.json")
            .apply { parentFile!!.mkdirs() }
        val report = JSONObject().put("schema_version", 1).put("case_id", caseId).put("status", "running")
            .put("startedUnixMs", System.currentTimeMillis()).put("pid", Process.myPid())
            .put("scope", "Complete existing Vulkan event pipeline on paired frozen DSEC event positions/polarity and fp32 RGB feature maps. No observer. This does not execute the conditional-input ONNX tail, and the call inputs differ from that NPU lower bound.")
            .put("ledgerRule", "Cut after pool1_image. Exclude image_sample[2-4]_alloc/_sample child timings when summing their image_sample parent. All original timings are retained. Native GPU/prepare/readback fields are subcomponents, never added to parent wall times.")
            .put("wholeMinusPrefixScope", "Whole pipeline wall minus summed prefix stages includes all unassigned timing/dispatch/bookkeeping overhead from both prefix and tail; it is not an exact boundary timestamp.")
            .put("mode", "block1StaticChannels=true,layer2ShaderMode=6,deepPackedEpilogue=128,batchHeads=true,residentStages/descriptors=true,nativeBlockInput/Bridge=true,poolImageSampling=true,poolOutputRegions=true; other experimental flags false")
        var phase = "fixture"
        var failed: Throwable? = null
        fun save() { report.put("phase", phase).put("updatedUnixMs", System.currentTimeMillis()); output.writeText(report.toString(2)) }
        try {
            save()
            val rgbRoot = File(args.getString("dagrRgbDir") ?: File(context.filesDir, "dagr-rgb").absolutePath)
            val events = DagrGolden("golden_event_dsec0", File(rgbRoot, "golden_event_dsec0"))
            val goldenRgb = DagrGolden("golden_rgb_dsec0", File(rgbRoot, "golden_rgb_dsec0"))
            val positions = events.floats("event_pos")
            val polarity = events.floats("event_polarity")
            val features = (0..4).map { i ->
                val shape = goldenRgb.shape("feature_$i")
                require(shape.size == 4 && shape[0] == 1)
                DagrFeatureMap(shape[1], shape[2], shape[3], goldenRgb.floats("feature_$i"))
            }
            val rgb = DagrRgbResult(features, emptyList(), prepareNs = 0L, inferenceNs = 0L,
                outputCopyNs = 0L, totalNs = 0L)
            val samples = (args.getString("dagrNpuSamples") ?: "20").toInt()
            val warmups = (args.getString("dagrNpuWarmups") ?: "5").toInt()
            require(samples in 1..100 && warmups in 1..30)
            report.put("events", polarity.size).put("warmupCount", warmups).put("sampleCount", samples)
                .put("eventManifestSha256", hash(File(rgbRoot, "golden_event_dsec0/manifest.json").readBytes()))
                .put("rgbManifestSha256", hash(File(rgbRoot, "golden_rgb_dsec0/manifest.json").readBytes()))
            DagrEventPipeline(context.assets, DagrCheckpointSource(context.assets), reuseBuffers = true,
                residentStages = true, residentDescriptors = true, batchHeads = true, poolImageSampling = true,
                nativeBlockInput = true, nativeBlockBridge = true, poolOutputRegions = true,
                deepPackedEpilogueLanes = 128).use { pipeline ->
                fun run() = pipeline.run(positions, polarity, rgb, block1StaticChannelsMode = true,
                    layer2ShaderMode = 6, deepPackedEpilogueMode = 128)
                phase = "warmups"; save()
                repeat(warmups) { run() }
                val rows = JSONArray(); report.put("samples", rows)
                var last: DagrEventResult? = null
                phase = "samples"; save()
                repeat(samples) { index ->
                    val before = thermal()
                    val start = System.nanoTime()
                    val result = run()
                    val wrapperNs = System.nanoTime() - start
                    require(result.observerNs == 0L)
                    val cut = result.timings.indexOfFirst { it.stage == "pool1_image" }
                    require(cut >= 0 && result.timings.count { it.stage == "pool1_image" } == 1)
                    val childPattern = Regex("image_sample[2-4]_(alloc|sample)")
                    val prefix = result.timings.take(cut + 1).filterNot { childPattern.matches(it.stage) }
                    val tail = result.timings.drop(cut + 1).filterNot { childPattern.matches(it.stage) }
                    val excluded = result.timings.filter { childPattern.matches(it.stage) }
                    val prefixNs = prefix.sumOf { it.wallNs }
                    val tailNs = tail.sumOf { it.wallNs }
                    val unattributed = result.wallNs - prefixNs - tailNs
                    require(unattributed >= 0L) { "Overlapping stage ledger: top-level sum exceeds pipeline wall" }
                    val imageNs = tail.filter { it.stage.matches(Regex("image_sample[2-4]")) }.sumOf { it.wallNs }
                    val poolNs = tail.filter { it.stage.matches(Regex("pool[2-4]")) }.sumOf { it.wallNs }
                    rows.put(JSONObject().put("index", index).put("pipelineWallNs", result.wallNs)
                        .put("wrapperWallNs", wrapperNs).put("observerNs", result.observerNs)
                        .put("prefixExclusiveWallNs", prefixNs).put("tailExclusiveWallNs", tailNs)
                        .put("wholeMinusPrefixNs", result.wallNs - prefixNs).put("unattributedWallNs", unattributed)
                        .put("tailImageSamplingWallNs", imageNs).put("tailPoolWallNs", poolNs)
                        .put("tailGpuNs", tail.sumOf { it.gpuNs })
                        .put("tailLayer2WallNs", tail.single { it.stage == "layer2" }.wallNs)
                        .put("excludedNestedChildren", JSONArray(excluded.map { it.stage }))
                        .put("allOriginalTimings", stagesJson(result.timings))
                        .put("poolNodeCounts", JSONArray(result.poolNodeCounts)).put("poolEdgeCounts", JSONArray(result.poolEdgeCounts))
                        .put("thermalBefore", before).put("thermalAfter", thermal()))
                    last = result; save()
                }
                phase = "head_reference_check"; save()
                val checks = JSONArray()
                requireNotNull(last).heads.forEachIndexed { i, head ->
                    listOf("cls" to head.cls, "reg" to head.reg, "obj" to head.obj).forEach { (name, actual) ->
                        val error = errors(events.floats("event_${name}_$i"), actual)
                        checks.put(JSONObject().put("head", "${name}_$i").put("error", error))
                        require(error.getDouble("normalizedMaxAbs") < 1e-4) { "Vulkan head no longer meets the existing fp32 reference contract" }
                    }
                }
                fun median(key: String): Double {
                    val values = (0 until rows.length()).map { rows.getJSONObject(it).getLong(key) }.sorted()
                    return if (values.size % 2 == 1) values[values.size / 2].toDouble()
                    else (values[values.size / 2 - 1].toDouble() + values[values.size / 2]) / 2.0
                }
                val medians = JSONObject()
                listOf("pipelineWallNs", "prefixExclusiveWallNs", "tailExclusiveWallNs", "wholeMinusPrefixNs",
                    "tailImageSamplingWallNs", "tailPoolWallNs", "tailGpuNs", "tailLayer2WallNs", "unattributedWallNs")
                    .forEach { medians.put(it, median(it)) }
                report.put("medians", medians).put("headChecks", checks)
                    .put("thermalGatePassed", (0 until rows.length()).all { i -> rows.getJSONObject(i).let {
                        it.getInt("thermalBefore") < 3 && it.getInt("thermalAfter") < 3 } })
                    .put("status", "completed")
            }
        } catch (t: Throwable) {
            failed = t
            report.put("status", "failed").put("failure", JSONObject().put("phase", phase)
                .put("exception", t.javaClass.name).put("message", t.toString()))
        } finally {
            report.put("finishedUnixMs", System.currentTimeMillis()); phase = "finished"; save()
            println("DAGR_VULKAN_TAIL_JSON $report")
        }
        if (failed != null) throw AssertionError("Vulkan tail reference failed: ${output.absolutePath}", failed)
    }
}
