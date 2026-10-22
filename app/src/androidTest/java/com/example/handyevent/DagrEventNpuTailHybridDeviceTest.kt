package com.example.handyevent

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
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
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.math.abs
import kotlin.math.floor

/**
 * Actual block1/pool1 Vulkan -> one strict NPU tail call. Select #pairedFullTail.
 * Every pool2-4 graph/membership/position and pooled image is generated on-device by
 * the original pool JNI kernels, using image-only channels. No deep event convolution
 * is executed ahead of the NPU. No neighborhood search, member truncation or capacity
 * cap is introduced. The full existing Vulkan pipeline is the alternating paired arm.
 *
 * Pass dagrNpuCase, optional dagrNpuWarmups=5/dagrNpuSamples=10 and
 * dagrNpuContextCache=true. Inputs are dynamically generated, never loaded from raw
 * files for inference. Supplied raw files are only the untimed fixed-fixture audit.
 */
@RunWith(AndroidJUnit4::class)
class DagrEventNpuTailHybridDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private val args get() = InstrumentationRegistry.getArguments()
    private fun thermal() = context.getSystemService(PowerManager::class.java).currentThermalStatus
    private fun native(ok: Boolean) { check(ok) { DagrGraphNative.lastError() } }
    private fun sha(bytes: ByteArray) = MessageDigest.getInstance("SHA-256").digest(bytes)
        .joinToString("") { "%02x".format(it.toInt() and 255) }
    private data class Graph(val x: FloatArray, val pos: FloatArray, val edges: IntArray, val n: Int, val channels: Int) {
        val e get() = edges.size / 2
    }
    private fun stageRows(items: List<DagrEventTiming>) = JSONArray(items.map {
        JSONObject().put("stage", it.stage).put("wallNs", it.wallNs).put("gpuNs", it.gpuNs)
            .put("prepareNs", it.prepareNs).put("dispatchWallNs", it.dispatchWallNs).put("readbackNs", it.readbackNs)
    })
    private fun errors(a: FloatArray, b: FloatArray): JSONObject {
        require(a.size == b.size)
        var maximum = 0.0; var scale = 1.0; var changed = 0
        for (i in a.indices) {
            require(a[i].isFinite() && b[i].isFinite()) { "Non-finite value at $i" }
            maximum = maxOf(maximum, abs(a[i].toDouble() - b[i]))
            scale = maxOf(scale, abs(a[i].toDouble()))
            if (a[i].toRawBits() != b[i].toRawBits()) changed++
        }
        return JSONObject().put("maxAbs", maximum).put("normalizedMaxAbs", maximum / scale)
            .put("changedFloatWords", changed).put("elements", a.size).put("finite", true)
    }
    private fun flattened(heads: List<DagrHeadScale>): FloatArray {
        val out = FloatArray(heads.sumOf { it.cls.size + it.reg.size + it.obj.size })
        var at = 0
        heads.forEach { head -> listOf(head.cls, head.reg, head.obj).forEach { a ->
            System.arraycopy(a, 0, out, at, a.size); at += a.size
        } }
        return out
    }

    /** Only the original block1 and pool1 private methods are invoked; observer stays null. */
    private class Prefix(private val pipeline: DagrEventPipeline) {
        private val clazz = DagrEventPipeline::class.java
        private val graphType = Class.forName("com.example.handyevent.DagrEventPipeline\$Graph")
        private val slotType = Class.forName("com.example.handyevent.DagrEventPipeline\$Slot")
        private val bool = Boolean::class.javaPrimitiveType!!
        private val block = clazz.getDeclaredMethod("runBlock1", FloatArray::class.java, FloatArray::class.java,
            DagrFeatureMap::class.java, bool, bool, bool, bool, bool, bool, bool).apply { isAccessible = true }
        private val slot = clazz.getDeclaredMethod("slot", String::class.java).apply { isAccessible = true }
        private val pool = clazz.getDeclaredMethod("runPool", Int::class.javaPrimitiveType!!, graphType,
            slotType, DagrFeatureMap::class.java, bool).apply { isAccessible = true }
        private val observer = clazz.getDeclaredField("currentObserver").apply { isAccessible = true }
        private val timing = clazz.getDeclaredField("currentTimings").apply { isAccessible = true }
        private val validateFeatures = clazz.getDeclaredMethod("validateFeatures", List::class.java).apply { isAccessible = true }
        private val fields = listOf("x", "pos", "edges", "n", "channels").associateWith {
            graphType.getDeclaredField(it).apply { isAccessible = true }
        }
        fun run(pos: FloatArray, polarity: FloatArray, features: List<DagrFeatureMap>): Graph {
            check(observer.get(pipeline) == null) { "Timed prefix forbids observer-induced block1 readback" }
            timing.set(pipeline, mutableListOf<DagrEventTiming>())
            try {
                val resident = block.invoke(pipeline, pos, polarity, features[0], false, false, true, true, false, false, false)
                val graph = pool.invoke(pipeline, 1, resident, slot.invoke(pipeline, "block1"), features[1], true)
                return Graph(fields.getValue("x").get(graph) as FloatArray,
                    fields.getValue("pos").get(graph) as FloatArray,
                    fields.getValue("edges").get(graph) as IntArray,
                    fields.getValue("n").getInt(graph), fields.getValue("channels").getInt(graph))
            } catch (t: InvocationTargetException) { throw (t.targetException ?: t) }
        }
        @Suppress("UNCHECKED_CAST")
        fun timings() = (timing.get(pipeline) as List<DagrEventTiming>).toList()
        fun validate(pos: FloatArray, polarity: FloatArray, features: List<DagrFeatureMap>) {
            DagrEventInputValidation.validate(pos, polarity, false)
            try { validateFeatures.invoke(pipeline, features) }
            catch (t: InvocationTargetException) { throw (t.targetException ?: t) }
        }
        fun modes() {
            fun ok(value: Boolean) { check(value) { DagrGraphNative.lastError() } }
            ok(DagrGraphNative.setResidentDescriptors(true))
            ok(DagrGraphNative.setDeepPackedEpilogue(128))
            ok(DagrGraphNative.setDetailedPoolProfiling(false))
            ok(DagrGraphNative.setFusedPoolTapPrepare(false))
            ok(DagrGraphNative.setDetailedKernelProfiling(false))
            ok(DagrGraphNative.setBlock1GpuCandidates(false, 0, 0))
            ok(DagrGraphNative.setBlockOutputFiniteCheckMode(false))
            ok(DagrGraphNative.setPoolEventFiniteCheckMode(false))
            ok(DagrGraphNative.setBlock1StaticChannels(true))
            ok(DagrGraphNative.setFollowThroughCandidates(false, 6))
            ok(DagrGraphNative.setResidentPoolEvents(false))
            ok(DagrGraphNative.setValidatedPoolHandoff(false))
            ok(DagrGraphNative.setVectorizedPoolTaps(false))
            ok(DagrGraphNative.setVectorizedPoolArithmetic(false))
        }
    }

    private data class GenerationTiming(val modeSetupNs: Long, val inputValidationNs: Long,
        val prefixNs: Long, val geometryAndHeapPackNs: Long, val graphBasisPackNs: Long,
        val bulkInputUploadNs: Long, val hostReadyNs: Long)

    /** Static-shape raw tensors, backed by reusable heap arrays and one bulk put per input. */
    private class Inputs(environment: OrtEnvironment, manifest: JSONObject) : AutoCloseable {
        val specs = linkedMapOf<String, JSONObject>()
        val floatArrays = linkedMapOf<String, FloatArray>()
        val intArrays = linkedMapOf<String, IntArray>()
        private val floatBuffers = linkedMapOf<String, java.nio.FloatBuffer>()
        private val intBuffers = linkedMapOf<String, java.nio.IntBuffer>()
        val tensors = linkedMapOf<String, OnnxTensor>()
        val bytes: Long
        init {
            var total = 0L
            val array = manifest.getJSONArray("inputs")
            for (i in 0 until array.length()) {
                val spec = array.getJSONObject(i); val name = spec.getString("name")
                val shape = spec.getJSONArray("shape").let { a -> LongArray(a.length()) { a.getLong(it) } }
                val count = shape.fold(1L) { count, d -> require(d > 0); Math.multiplyExact(count, d) }
                require(count in 1..Int.MAX_VALUE.toLong() / 4)
                val direct = ByteBuffer.allocateDirect(count.toInt() * 4).order(ByteOrder.nativeOrder())
                specs[name] = spec
                when (spec.getString("dtype")) {
                    "float32" -> direct.asFloatBuffer().also { buffer ->
                        floatArrays[name] = FloatArray(count.toInt()); floatBuffers[name] = buffer
                        tensors[name] = OnnxTensor.createTensor(environment, buffer, shape)
                    }
                    "int32" -> direct.asIntBuffer().also { buffer ->
                        intArrays[name] = IntArray(count.toInt()); intBuffers[name] = buffer
                        tensors[name] = OnnxTensor.createTensor(environment, buffer, shape)
                    }
                    else -> error("Unsupported tail input dtype for $name")
                }
                total += count * 4
            }
            bytes = total
        }
        fun shape(name: String) = specs.getValue(name).getJSONArray("shape")
        fun floats(name: String) = floatArrays.getValue(name)
        fun ints(name: String) = intArrays.getValue(name)
        fun upload() {
            floatArrays.forEach { (name, data) -> floatBuffers.getValue(name).apply { clear(); put(data); rewind() } }
            intArrays.forEach { (name, data) -> intBuffers.getValue(name).apply { clear(); put(data); rewind() } }
        }
        fun auditRaw(folder: File): JSONArray {
            val rows = JSONArray()
            specs.forEach { (name, spec) ->
                val raw = File(folder, spec.getString("file")).readBytes()
                val buffer = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
                val row = JSONObject().put("input", name).put("referenceSha256", MessageDigest.getInstance("SHA-256")
                    .digest(raw).joinToString("") { "%02x".format(it.toInt() and 255) })
                if (name in intArrays) {
                    val actual = ints(name); require(raw.size == actual.size * 4)
                    for (i in actual.indices) require(actual[i] == buffer.getInt()) { "Generated integer input differs: $name[$i]" }
                    row.put("integerWordsMatch", true).put("words", actual.size)
                } else {
                    val actual = floats(name); require(raw.size == actual.size * 4)
                    var maxAbs = 0.0; var scale = 1.0; var changed = 0
                    for (i in actual.indices) {
                        val expected = buffer.float
                        require(expected.isFinite() && actual[i].isFinite())
                        maxAbs = maxOf(maxAbs, abs(expected.toDouble() - actual[i]))
                        scale = maxOf(scale, abs(expected.toDouble()))
                        if (expected.toRawBits() != actual[i].toRawBits()) changed++
                    }
                    row.put("maxAbs", maxAbs).put("normalizedMaxAbs", maxAbs / scale).put("changedWords", changed)
                    require(maxAbs / scale < 1e-4) { "Generated float input violates existing fp32 conformance: $name" }
                }
                rows.put(row)
            }
            return rows
        }
        override fun close() { tensors.values.forEach { it.close() } }
    }

    /** Original VoxelLayout capacity/stride arithmetic, without dropping temporal boundary slots. */
    private class ImageGeometryPool(private val number: Int, private val inputs: Inputs, layerInfo: JSONObject) {
        private val n = layerInfo.getInt("n")
        private val expectedEdges = layerInfo.getInt("edges")
        private val clusters = inputs.shape("pool${number}_members").getInt(0)
        private val memberCapacity = inputs.shape("pool${number}_members").getInt(1)
        private val nodeBound = maxOf(n + n / 2, n + 16)
        private val maxDegree = maxOf(16, layerInfo.getInt("max_incoming_degree"))
        private val degreeBound = maxOf(maxDegree + maxDegree / 2, maxDegree + 16)
        private val size = (1 shl (number - 1)).let { floatArrayOf(it / 56f, it / 40f, 1f, 1f) }
        private val strides = IntArray(4)
        private val capacity: Int
        private val clusterBound: Int
        private val edgeBound: Int
        private val sampled = FloatArray(n * 64)
        private val batch = IntArray(n)
        private val inv = IntArray(n)
        private val counts: IntArray
        private val poolX: FloatArray
        private val poolPos: FloatArray
        private val poolEdges: IntArray
        private val attr: FloatArray
        private val actualImage = FloatArray(clusters * 64)
        private val actualPos = FloatArray(clusters * 3)
        private val actualEdges: IntArray
        private val cursor = IntArray(clusters)
        private val intConfig = IntArray(10)
        private val floatConfig = FloatArray(7)
        private val summary = IntArray(3)
        private var prepared = false
        var sampleNs = 0L; private set
        var poolNs = 0L; private set
        var memberPackNs = 0L; private set
        init {
            val end = floatArrayOf(0.9999999f, 0.9999999f, 0.9999999f, 0f)
            val dimensions = IntArray(4) { floor((end[it] / size[it]).toDouble()).toInt() + 1 }
            strides[0] = 1
            for (d in 1..3) strides[d] = Math.multiplyExact(strides[d - 1], dimensions[d - 1])
            var bound = 1L
            for (d in 0..3) bound += floor((1f / size[d]).toDouble()).toLong() * strides[d]
            capacity = Math.toIntExact(bound)
            clusterBound = minOf(nodeBound, capacity)
            edgeBound = maxOf(1, minOf(nodeBound.toLong() * degreeBound, clusterBound.toLong() * (clusterBound - 1)).toInt())
            counts = IntArray(clusterBound); poolX = FloatArray(clusterBound * 64)
            poolPos = FloatArray(clusterBound * 3); poolEdges = IntArray(edgeBound * 2); attr = FloatArray(edgeBound * 3)
            val next = layerInfo.getJSONObject("next")
            actualEdges = IntArray(next.getInt("edges") * 2)
            require(clusters == next.getInt("n") && clusters <= clusterBound)
            intConfig[0] = n; intConfig[1] = expectedEdges; intConfig[2] = expectedEdges
            intConfig[3] = 64; intConfig[4] = capacity
            for (d in 0..3) { intConfig[5 + d] = strides[d]; floatConfig[d] = size[d] }
            intConfig[9] = if (number == 4) 1 else 0
            floatConfig[4] = 1f / 320; floatConfig[5] = 1f / 215
            floatConfig[6] = floatArrayOf(0.0625f, 0.1f, 0.2f, 0.4f)[number - 1]
        }
        fun run(graph: Graph, feature: DagrFeatureMap): Graph {
            require(graph.n == n && graph.e == expectedEdges && feature.channels == 64)
            check(DagrGraphNative.selectSlot(100 + number)) { DagrGraphNative.lastError() }
            if (!prepared) {
                check(DagrGraphNative.configure(nodeBound, degreeBound, 1, 215, 320, 64, 1, 5)) { DagrGraphNative.lastError() }
                check(DagrGraphNative.configurePool(nodeBound, clusterBound, 64, capacity, edgeBound)) { DagrGraphNative.lastError() }
                prepared = true
            }
            val started = System.nanoTime()
            DagrImageNative.sampleAlignedInto(feature.values, feature.channels, feature.height, feature.width,
                graph.pos, 215, 320, null, 0, sampled, 64, 0)
            val sampledAt = System.nanoTime()
            check(DagrGraphNative.runPoolOutputRegions(sampled, graph.pos, batch, graph.edges, intConfig, floatConfig,
                inv, counts, poolX, poolPos, poolEdges, attr, summary)) { DagrGraphNative.lastError() }
            val pooledAt = System.nanoTime()
            require(summary[2] == 0 && summary[0] == clusters && summary[1] * 2 == actualEdges.size) {
                "Actual pool$number shape/capacity differs from compiled model: ${summary.contentToString()}"
            }
            System.arraycopy(poolX, 0, actualImage, 0, actualImage.size)
            System.arraycopy(poolPos, 0, actualPos, 0, actualPos.size)
            System.arraycopy(poolEdges, 0, actualEdges, 0, actualEdges.size)
            check(DagrImageNative.allFinite(actualImage) && DagrImageNative.allFinite(actualPos)) { "Non-finite pool$number output" }
            for (i in 0 until summary[1] * 3) check(attr[i].isFinite()) { "Non-finite pool$number edge attribute" }
            for (endpoint in actualEdges) require(endpoint in 0 until clusters)
            val members = inputs.ints("pool${number}_members"); members.fill(n); cursor.fill(0)
            for (node in 0 until n) {
                val cluster = inv[node]; require(cluster in 0 until clusters)
                val at = cursor[cluster]++
                require(at < memberCapacity) { "pool$number member capacity exceeded; no truncation permitted" }
                members[cluster * memberCapacity + at] = node
            }
            for (cluster in 0 until clusters) require(cursor[cluster] == counts[cluster] && counts[cluster] > 0)
            require(cursor.sum() == n)
            if (number == 4) inputs.floats("pool4_counts").let { dst -> for (c in 0 until clusters) dst[c] = counts[c].toFloat() }
            System.arraycopy(actualImage, 0, inputs.floats("pool${number}_pooled_image"), 0, actualImage.size)
            val xy = inputs.floats("pool${number}_xy")
            for (node in 0 until clusters) { xy[node * 2] = actualPos[node * 3]; xy[node * 2 + 1] = actualPos[node * 3 + 1] }
            sampleNs = sampledAt - started; poolNs = pooledAt - sampledAt; memberPackNs = System.nanoTime() - pooledAt
            return Graph(actualImage, actualPos, actualEdges, clusters, 64)
        }
        fun audit(reference: DagrGolden): JSONObject {
            require(inv.contentEquals(reference.ints("pool${number}_inv"))) { "pool$number inverse membership changed" }
            require(counts.copyOf(clusters).contentEquals(reference.ints("pool${number}_counts"))) { "pool$number counts changed" }
            return JSONObject().put("pool", number).put("inverseAndCountsMatch", true).put("inputNodes", n)
                .put("clusters", clusters).put("memberCapacity", memberCapacity).put("membersWritten", cursor.sum())
                .put("maxActualMembers", cursor.maxOrNull()).put("voxelCapacity", capacity)
                .put("allocatedClusterBound", clusterBound).put("allocatedEdgeBound", edgeBound)
                .put("source", "original runPoolOutputRegions, explicit original edges, image-only 64 channels")
                .put("reductionOrder", "members list preserves source-node order; Vulkan atomic/Kahan mean ordering may differ and is audited numerically")
        }
    }

    private class GraphPack(private val layer: Int, private val inputs: Inputs, metadata: JSONObject) {
        private val n = metadata.getInt("n")
        private val k = metadata.getInt("max_incoming_degree")
        private val degree = IntArray(n)
        private val maxValue = metadata.getDouble("edge_attr_max_value").toFloat()
        private val b = "layer${layer}_projected_indices" in inputs.specs
        private val indices = inputs.ints("layer${layer}_" + if (b) "projected_indices" else "neighbors")
        private val values = inputs.floats("layer${layer}_" + if (b) "coefficients" else "basis")
        private val taps = IntArray(4); private val coef = FloatArray(4)
        fun run(graph: Graph) {
            require(graph.n == n)
            degree.fill(0); indices.fill(if (b) n * 25 else n); values.fill(0f)
            val edges = graph.edges; val pos = graph.pos; val eCount = graph.e
            for (e in 0 until eCount) {
                val src = edges[e]; val dst = edges[eCount + e]
                require(src in 0 until n && dst in 0 until n)
                val slot = degree[dst]++; require(slot < k) { "layer$layer incoming degree exceeds model; refusing truncation" }
                val vx = ((pos[src * 3] - pos[dst * 3]) / (2 * maxValue) + .5f).coerceIn(0f, 1f) * 4f
                val vy = ((pos[src * 3 + 1] - pos[dst * 3 + 1]) / (2 * maxValue) + .5f).coerceIn(0f, 1f) * 4f
                val ix = floor(vx).toInt(); val iy = floor(vy).toInt()
                val jx = minOf(ix + 1, 4); val jy = minOf(iy + 1, 4)
                val ax = vx - ix; val ay = vy - iy
                taps[0] = ix + 5 * iy; taps[1] = jx + 5 * iy; taps[2] = ix + 5 * jy; taps[3] = jx + 5 * jy
                coef[0] = (1-ax)*(1-ay); coef[1] = ax*(1-ay); coef[2] = (1-ax)*ay; coef[3] = ax*ay
                for (t in 0..3) {
                    if (b) { val at = (dst*k+slot)*4+t; indices[at] = src*25+taps[t]; values[at] = coef[t] }
                    else { val at = (dst*25+taps[t])*k+slot; values[at] += coef[t] }
                }
                if (!b) indices[dst*k+slot] = src
            }
            require(degree.sum() == graph.e)
        }
    }

    @Test fun pairedFullTail() {
        val caseId = requireNotNull(args.getString("dagrNpuCase"))
        require(caseId.matches(Regex("[A-Za-z0-9][A-Za-z0-9_.-]*")))
        val root = File(context.filesDir, "npu_event_gate0")
        val folder = File(root, caseId)
        val destination = File(root, "results/$caseId-tail-hybrid.json").apply { parentFile!!.mkdirs() }
        val rawManifest = File(folder, "manifest.json").readBytes()
        val manifest = JSONObject(String(rawManifest, Charsets.UTF_8))
        require(manifest.getString("case_id") == caseId && manifest.getInt("schema_version") == 1)
        val qnnOptions = linkedMapOf("backend_path" to "libQnnHtp.so", "enable_htp_fp16_precision" to "1",
            "htp_performance_mode" to "sustained_high_performance",
            "htp_graph_finalization_optimization_mode" to "3", "profiling_level" to "off")
        val report = JSONObject().put("schema_version", 1).put("case_id", caseId).put("status", "running")
            .put("manifestSha256", sha(rawManifest)).put("pid", Process.myPid()).put("startedUnixMs", System.currentTimeMillis())
            .put("strict", true).put("cpuFallbackEnabled", false).put("requestedBackend", "HTP")
            .put("runtimeDependencies", "ORT 1.20.0 / QNN 2.27.0 (build configuration)")
            .put("qnnOptions", JSONObject(qnnOptions))
            .put("sessionConfig", JSONObject().put("session.disable_cpu_ep_fallback", "1")
                .put("session.intra_op.allow_spinning", "0").put("session.inter_op.allow_spinning", "0")
                .put("intraOpNumThreads", 1).put("interOpNumThreads", 1).put("optimizationLevel", "ALL_OPT"))
            .put("device", JSONObject().put("model", android.os.Build.MODEL).put("manufacturer", android.os.Build.MANUFACTURER)
                .put("hardware", android.os.Build.HARDWARE).put("board", android.os.Build.BOARD)
                .put("fingerprint", android.os.Build.FINGERPRINT).put("sdkInt", android.os.Build.VERSION.SDK_INT))
            .put("scope", "Actual same-window hybrid: original Vulkan block1/pool1, original image sampling and pool2-4 geometry/image kernels, one strict NPU tail invocation, owned output readback. Alternating control runs the complete existing Vulkan pipeline.")
            .put("noDeepConvolutionBeforeNpu", true).put("neighborhoodSearchChanged", false)
            .put("geometryCapacityPolicy", "Original VoxelLayout and resident headroom formulas; fixed fixture/model shapes must match, no edge or cluster membership truncation")
        var phase = "fixtures"
        var pipeline: DagrEventPipeline? = null; var session: OrtSession? = null; var inputs: Inputs? = null
        var failed: Throwable? = null
        fun save() { report.put("phase", phase).put("updatedUnixMs", System.currentTimeMillis()); destination.writeText(report.toString(2)) }
        try {
            save()
            val rgbRoot = File(context.filesDir, "dagr-rgb")
            val reference = DagrGolden("golden_event_dsec0", File(rgbRoot, "golden_event_dsec0"))
            val image = DagrGolden("golden_rgb_dsec0", File(rgbRoot, "golden_rgb_dsec0"))
            val pos = reference.floats("event_pos"); val polarity = reference.floats("event_polarity")
            val features = (0..4).map { i -> val s = image.shape("feature_$i")
                DagrFeatureMap(s[1], s[2], s[3], image.floats("feature_$i")) }
            val rgb = DagrRgbResult(features, emptyList(), 0L, 0L, 0L, 0L)
            pipeline = DagrEventPipeline(context.assets, DagrCheckpointSource(context.assets), reuseBuffers = true,
                residentStages = true, residentDescriptors = true, batchHeads = true, poolImageSampling = true,
                nativeBlockInput = true, nativeBlockBridge = true, poolOutputRegions = true, deepPackedEpilogueLanes = 128)
            val vulkan = requireNotNull(pipeline); val prefix = Prefix(vulkan)
            fun full(observer: ((DagrEventStageOutput) -> Unit)? = null) = vulkan.run(pos, polarity, rgb,
                block1StaticChannelsMode = true, layer2ShaderMode = 6, deepPackedEpilogueMode = 128, observer = observer)
            phase = "untimed_geometry_audit"; save()
            val stages = linkedMapOf<String, DagrEventStageOutput>()
            full { stage -> if (stage.stage in setOf("pool1", "pool2", "pool3", "pool4"))
                stages[stage.stage] = stage.copy(values = stage.values.copyOf(), positions = stage.positions.copyOf(),
                    edges = stage.edges?.copyOf(), clusterCounts = stage.clusterCounts?.copyOf()) }
            DagrQnnEnvironment.prepare(context)
            val available = OrtEnvironment.getAvailableProviders().map { it.toString() }
            report.put("availableProviders", JSONArray(available)); check("QNN" in available) { "QNN provider missing" }
            val environment = OrtEnvironment.getEnvironment()
            inputs = Inputs(environment, manifest)
            val io = requireNotNull(inputs)
            val layers = manifest.getJSONObject("layers")
            val graphPacks = (2..5).associateWith { GraphPack(it, io, layers.getJSONObject("layer$it")) }
            val geometry = (2..4).associateWith { p ->
                val info = JSONObject(layers.getJSONObject("layer$p").toString())
                    .put("next", layers.getJSONObject("layer${p+1}"))
                ImageGeometryPool(p, io, info)
            }
            val generated = linkedMapOf<Int, Graph>()
            fun winners(number: Int, graph: Graph) {
                val width = if (number == 1) 14 else 7; val height = if (number == 1) 10 else 5
                val out = io.ints("head${number}_dense_winners"); require(out.size == width * height)
                out.fill(graph.n)
                for (i in 0 until graph.n) {
                    val x = (graph.pos[i*3] / (1f/width)).toInt(); val y = (graph.pos[i*3+1] / (1f/height)).toInt()
                    require(x in 0 until width && y in 0 until height)
                    out[y*width+x] = i // Original toDense shared last-node-wins rule.
                }
            }
            fun generate(audit: Boolean = false): GenerationTiming {
                val start = System.nanoTime()
                prefix.modes(); val modesAt = System.nanoTime()
                prefix.validate(pos, polarity, features); val validatedAt = System.nanoTime()
                var graph = prefix.run(pos, polarity, features)
                val prefixAt = System.nanoTime()
                require(graph.channels == 80 && graph.n == manifest.getJSONObject("shape").getInt("n"))
                if (audit) generated[1] = graph
                val x = io.floats("x"); require(x.size == (graph.n + 1) * 82)
                for (i in 0 until graph.n) {
                    System.arraycopy(graph.x, i*80, x, i*82, 80)
                    x[i*82+80] = graph.pos[i*3]; x[i*82+81] = graph.pos[i*3+1]
                }
                x.fill(0f, graph.n*82, x.size)
                var graphPackNs = 0L
                for (layer in 2..5) {
                    val packStart = System.nanoTime(); graphPacks.getValue(layer).run(graph)
                    if (layer >= 4) winners(layer - 3, graph)
                    graphPackNs += System.nanoTime() - packStart
                    if (layer < 5) { graph = geometry.getValue(layer).run(graph, features[layer]); if (audit) generated[layer] = graph }
                }
                val generatedAt = System.nanoTime(); io.upload(); val uploaded = System.nanoTime()
                return GenerationTiming(modesAt-start, validatedAt-modesAt, prefixAt-validatedAt,
                    generatedAt-prefixAt, graphPackNs, uploaded-generatedAt, uploaded-start)
            }
            generate(audit = true)
            val audits = JSONArray()
            for (p in 1..4) {
                val got = generated.getValue(p); val original = stages.getValue("pool$p")
                require(got.n == original.nodeCount && got.edges.contentEquals(original.edges)) { "Actual pool$p topology differs from the full Vulkan pipeline" }
                val positionError = errors(original.positions, got.pos)
                require(positionError.getDouble("maxAbs") <= 1e-6) { "Pool$p position drift exceeds existing bound" }
                val expectedImage = if (p == 1) original.values else FloatArray(got.n*64).also { dst ->
                    for (i in 0 until got.n) System.arraycopy(original.values, i*128+64, dst, i*64, 64) }
                val featureError = errors(expectedImage, got.x)
                require(featureError.getDouble("normalizedMaxAbs") < 1e-4)
                audits.put(JSONObject().put("pool", p).put("topologyMatchesFullVulkan", true)
                    .put("positions", positionError).put("imageOrPool1Features", featureError)
                    .put("membership", if (p > 1) geometry.getValue(p).audit(reference) else "original pool1"))
            }
            report.put("poolAudits", audits).put("generatedInputAudit", io.auditRaw(folder))
            phase = "session_create"; save()
            val model = File(folder, manifest.getString("model")).canonicalFile
            require(model.path.startsWith(folder.canonicalPath + File.separator))
            report.put("modelSha256", sha(model.readBytes())).put("inputBytes", io.bytes)
                .put("block1StaticChannels", true).put("layer2ShaderMode", 6).put("deepPackedEpilogueMode", 128)
                .put("deviceFingerprint", android.os.Build.FINGERPRINT)
                .put("executionPrecision", "HTP fp16 compute, fp32 IO").put("cpuFallbackEnabled", false)
                .put("block1StaticCounter", "No public native counter is exposed; identical successful setter and accepted 19->16->16 static shape in both arms")
                .put("followThroughUsageNames", JSONArray(listOf("cache", "staticLayer2", "packedLayer2", "borrowedPool", "fusedLayer2",
                    "validatedPool", "vec4Layer2", "vectorTap", "firstFusedLayer2", "secondFusedLayer2", "vectorArithmetic", "conv1RootLayout", "deepPoolImage")))
                .put("timingLedger", JSONObject()
                    .put("disjointHybridComponents", JSONArray(listOf("modeSetupNs", "inputValidationNs", "prefixNs",
                        "geometryAndHeapPackNs", "bulkInputUploadNs", "qnnRunNs", "outputExtractNs", "outputValidationNs", "outputReleaseNs", "unattributedNs")))
                    .put("geometryAndHeapPackChildren", JSONArray(listOf("graphBasisPackNs", "imageSampleNs", "geometryImagePoolNs", "memberAndActiveCopyNs")))
                    .put("prefixStages", "Diagnostic subcomponents of prefixNs; never add again")
                    .put("hostReadyNs", "modeSetupNs + inputValidationNs + prefixNs + geometryAndHeapPackNs + bulkInputUploadNs")
                    .put("hostPackNs", "Alias of geometryAndHeapPackNs + bulkInputUploadNs; includes required image/geometry work")
                    .put("wallScope", "Thermal queries and JSON diagnostics excluded from both arms; original event and RGB input validations included in both arms"))
            val cacheFile = File(root, "results/$caseId-ctx.onnx")
            val useCache = (args.getString("dagrNpuContextCache") ?: "true").toBooleanStrict()
            val cache = if (useCache) DagrQnnContextCache(cacheFile, model,
                "ort-1.20.0/qnn-2.27.0/HTP/" + android.os.Build.FINGERPRINT,
                "fp16=1/strict=1/finalization=3/performance=sustained_high_performance/" +
                    "opt=ALL_OPT/intra=1/inter=1/spin=0/profiling=off/embed=1") else null
            val hit = cache?.matches() == true
            if (cache != null && !hit) cache.invalidate()
            report.put("contextCacheMatched", hit).put("contextCacheHit", false)
            val createStart = System.nanoTime()
            try {
                OrtSession.SessionOptions().use { options ->
                    options.setIntraOpNumThreads(1); options.setInterOpNumThreads(1)
                    options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    options.addConfigEntry("session.intra_op.allow_spinning", "0")
                    options.addConfigEntry("session.inter_op.allow_spinning", "0")
                    options.addConfigEntry("session.disable_cpu_ep_fallback", "1")
                    options.addQnn(qnnOptions)
                    if (cache != null && !hit) {
                        options.addConfigEntry("ep.context_enable", "1"); options.addConfigEntry("ep.context_embed_mode", "1")
                        options.addConfigEntry("ep.context_file_path", cacheFile.absolutePath)
                    }
                    session = environment.createSession(if (hit) cacheFile.absolutePath else model.absolutePath, options)
                }
            } finally { report.put("sessionCreateNs", System.nanoTime()-createStart) }
            val npu = requireNotNull(session)
            require(npu.inputNames == io.tensors.keys && npu.outputNames == setOf("out"))
            cache?.publishIdentity()
            report.put("strictSessionCreated", true).put("actualProvider", "QNNExecutionProvider")
                .put("actualProviderEvidence", "Session creation succeeded with only QNN HTP registered and session.disable_cpu_ep_fallback=1. The same strict options apply to source-model and identity-matched context-cache loads. Profiling remains disabled for paired timing.")
                .put("contextCacheHit", hit).put("contextCacheFile", if (useCache) cacheFile.absolutePath else JSONObject.NULL)
            val actual = FloatArray(1225)
            fun usage() = LongArray(13).also { native(DagrGraphNative.readFollowThroughUsage(it)) }
            fun usageDelta(before: LongArray, after: LongArray) = JSONArray(after.indices.map { after[it] - before[it] })
            fun candidate(): JSONObject {
                val before = thermal(); val usageBefore = usage(); val start = System.nanoTime()
                val timing = generate()
                val runStart = System.nanoTime(); val output = npu.run(io.tensors); val returned = System.nanoTime()
                var copied = returned
                var validated = returned
                try {
                    (output.get("out").get() as OnnxTensor).floatBuffer.get(actual); copied = System.nanoTime()
                    check(DagrImageNative.allFinite(actual)) { "Non-finite NPU tail output" }; validated = System.nanoTime()
                }
                finally { output.close() }
                val released = System.nanoTime()
                val usageAfter = usage(); require(usageAfter[9] == usageBefore[9]) { "Hybrid unexpectedly ran Vulkan layer2" }
                return JSONObject().put("modeSetupNs", timing.modeSetupNs).put("inputValidationNs", timing.inputValidationNs)
                    .put("prefixNs", timing.prefixNs).put("geometryAndHeapPackNs", timing.geometryAndHeapPackNs)
                    .put("graphBasisPackNs", timing.graphBasisPackNs).put("bulkInputUploadNs", timing.bulkInputUploadNs)
                    .put("hostReadyNs", timing.hostReadyNs).put("hostPackNs", timing.geometryAndHeapPackNs + timing.bulkInputUploadNs)
                    .put("prefixStages", stageRows(prefix.timings()))
                    .put("imageSampleNs", geometry.values.sumOf { it.sampleNs })
                    .put("geometryImagePoolNs", geometry.values.sumOf { it.poolNs })
                    .put("memberAndActiveCopyNs", geometry.values.sumOf { it.memberPackNs })
                    .put("qnnRunNs", returned-runStart).put("outputExtractNs", copied-returned)
                    .put("outputValidationNs", validated-copied).put("outputReleaseNs", released-validated).put("hybridWallNs", released-start)
                    .put("unattributedNs", released-start-timing.hostReadyNs-(released-runStart))
                    .put("followThroughUsageDelta", usageDelta(usageBefore, usageAfter))
                    .put("thermalBefore", before).put("thermalAfter", thermal())
            }
            var lastVulkan = FloatArray(0)
            fun baseline(): JSONObject {
                val before = thermal(); val usageBefore = usage(); val start = System.nanoTime(); val result = full(); val finished = System.nanoTime()
                val usageAfter = usage(); require(usageAfter[9] > usageBefore[9]) { "Vulkan control did not activate layer2 mode6" }
                lastVulkan = flattened(result.heads)
                return JSONObject().put("vulkanWallNs", finished-start).put("pipelineWallNs", result.wallNs)
                    .put("followThroughUsageDelta", usageDelta(usageBefore, usageAfter))
                    .put("stages", stageRows(result.timings)).put("thermalBefore", before).put("thermalAfter", thermal())
            }
            val warmups = (args.getString("dagrNpuWarmups") ?: "5").toInt()
            val samples = (args.getString("dagrNpuSamples") ?: "10").toInt()
            require(warmups in 1..30 && samples in 1..100)
            val first = args.getString("dagrHybridFirst") ?: "baseline"
            require(first == "baseline" || first == "candidate")
            report.put("warmupCount", warmups).put("sampleCount", samples).put("firstArm", first)
            phase = "warmups"; save()
            repeat(warmups) { if (first == "baseline") { baseline(); candidate() } else { candidate(); baseline() } }
            val rows = JSONArray(); report.put("samples", rows)
            phase = "paired_samples"; save()
            repeat(samples) { i ->
                val a: JSONObject; val b: JSONObject
                val baselineFirst = (i%2 == 0) == (first == "baseline")
                if (baselineFirst) { a=baseline(); b=candidate() } else { b=candidate(); a=baseline() }
                rows.put(JSONObject().put("index", i).put("order", if (baselineFirst) "Vulkan,hybrid" else "hybrid,Vulkan")
                    .put("vulkan", a).put("hybrid", b)); save()
            }
            phase = "output_and_conformance"; save()
            report.put("againstSameWindowVulkan", errors(lastVulkan, actual))
            val expectedBytes = File(folder, manifest.getString("expected_file")).readBytes()
            val expectedBuffer = ByteBuffer.wrap(expectedBytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            val expected = FloatArray(expectedBuffer.remaining()); expectedBuffer.get(expected)
            report.put("againstFixedReference", errors(expected, actual))
            val raw = ByteBuffer.allocate(actual.size*4).order(ByteOrder.LITTLE_ENDIAN); raw.asFloatBuffer().put(actual)
            val outputFile = File(root, "results/$caseId-tail-hybrid-output.bin"); outputFile.writeBytes(raw.array())
            report.put("outputFile", outputFile.absolutePath).put("outputBytes", raw.capacity()).put("outputSha256", sha(raw.array()))
                .put("outputDtype", "float32").put("outputShape", JSONArray(listOf(1225)))
            fun median(arm: String, field: String): Double {
                val values=(0 until rows.length()).map { rows.getJSONObject(it).getJSONObject(arm).getLong(field) }.sorted()
                return if(values.size%2==1) values[values.size/2].toDouble() else (values[values.size/2-1].toDouble()+values[values.size/2])/2
            }
            val medians = JSONObject().put("vulkanWallNs", median("vulkan", "vulkanWallNs"))
            listOf("modeSetupNs", "inputValidationNs", "prefixNs", "hostPackNs", "geometryAndHeapPackNs", "bulkInputUploadNs", "imageSampleNs", "geometryImagePoolNs",
                "memberAndActiveCopyNs", "graphBasisPackNs", "qnnRunNs", "outputExtractNs", "outputValidationNs", "outputReleaseNs", "hybridWallNs")
                .forEach { medians.put(it, median("hybrid", it)) }
            report.put("medians", medians).put("thermalGatePassed", (0 until rows.length()).all { i ->
                listOf("vulkan", "hybrid").all { arm -> rows.getJSONObject(i).getJSONObject(arm).let {
                    it.getInt("thermalBefore") < 3 && it.getInt("thermalAfter") < 3 } } })
                .put("status", "completed")
        } catch (t: Throwable) {
            failed = t
            report.put("status", "failed").put("failure", JSONObject().put("phase", phase)
                .put("exception", t.javaClass.name).put("message", t.toString()).put("operatorUnsupportedConfirmed", false))
        } finally {
            try { session?.close() } catch (_: Throwable) { }
            try { inputs?.close() } catch (_: Throwable) { }
            try { pipeline?.close() } catch (_: Throwable) { }
            report.put("finishedUnixMs", System.currentTimeMillis()); phase="finished"; save()
            println("DAGR_NPU_TAIL_HYBRID_JSON $report")
        }
        if (failed != null) throw AssertionError("Actual tail hybrid failed: ${destination.absolutePath}", failed)
    }
}
