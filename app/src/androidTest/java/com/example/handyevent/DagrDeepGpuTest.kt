package com.example.handyevent

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import java.io.FileNotFoundException

/**
 * Everything after block 1, on device, against the desktop: layers 2-5 with the image
 * features injected from the golden, pools 2-4 on the GPU, and the detection head at both
 * scales down to the dense maps -- the "correctness line" that establishes an end-to-end
 * reference for the event branch before any of it is optimised.
 *
 * The original isolation test starts from pool1's official output. The integration test
 * starts from the full-window fused block1 and forwards its actual event features through
 * resident-graph pool1, the later layers and the heads. Both compare each stage with its
 * golden stream. RGB inputs are fixtures in both tests; neither exercises live RGB inference
 * or the final CNN-logit fusion. Layers 2 onward use the ONLINE basis kernel on <= 1,753 nodes.
 *
 * Two upstream facts the assertions encode: pool4 averages (max is off by 4.95), and
 * to_dense keeps an ARBITRARY node when two share a cell (CUDA index_put with duplicate
 * indices), so dense maps are checked per cell against the candidate set.
 */
@RunWith(AndroidJUnit4::class)
class DagrDeepGpuTest {

    private var created = false
    private val maxNeighbors = 16       // pooled graphs measure in-degree <= 8
    private val eps = 1e-5f
    private val maxValueOfPool = mapOf(1 to 0.0625f, 2 to 0.1f, 3 to 0.2f, 4 to 0.4f)
    private val stageMetrics = mutableListOf<JSONObject>()
    private var checkGolden = true
    private var poisonNodes = true
    private var verbose = true
    private var fullPoolInput: FloatArray? = null
    private var traceCapture: MutableMap<String, IntArray>? = null
    private var traceExpected: Map<String, IntArray>? = null
    private val traceSeen = mutableSetOf<String>()
    private val goldenErrors = linkedMapOf<String, Float>()

    private fun trace(label: String, values: FloatArray) {
        if (traceCapture == null && traceExpected == null) return
        assertTrue("$label non-finite trace", values.all { it.isFinite() })
        trace(label, IntArray(values.size) { values[it].toRawBits() })
    }

    private fun trace(label: String, values: IntArray) {
        if (traceCapture == null && traceExpected == null) return
        assertTrue("duplicate trace $label", traceSeen.add(label))
        traceCapture?.put(label, values.copyOf())
        traceExpected?.let { expected ->
            assertTrue("missing oracle stream $label", expected.containsKey(label))
            assertArrayEquals("$label raw-bit oracle mismatch", expected.getValue(label), values)
        }
    }

    // Native poison currently covers nodeOut/nodeA/nodeB/readback, not pool scratch.
    private fun poisonNodeOutputs() { if (poisonNodes) assertTrue(DagrGraphNative.poisonOutputs()) }

    private data class GraphTensors(
        val x: FloatArray, val pos: FloatArray, val edges: IntArray,
        val nodeCount: Int, val channels: Int, val edgeCount: Int,
    )

    private fun requiredBundle(name: String): DagrGolden = try {
        DagrGolden(name)
    } catch (e: FileNotFoundException) {
        throw AssertionError("required integration asset $name is absent", e)
    }

    private fun recordStage(name: String, timing: LongArray) {
        stageMetrics.add(JSONObject().put("stage", name)
            .put("engineWallNs", timing[0]).put("prepareNs", timing[1])
            .put("dispatchWallNs", timing[2]).put("gpuNs", timing[3])
            .put("readbackNs", timing[4]))
    }

    private fun assertClose(label: String, got: FloatArray, ref: FloatArray, tolerance: Float = 1e-4f) {
        if (!checkGolden) return
        assertTrue("$label non-finite output", got.all { it.isFinite() })
        assertTrue("$label non-finite reference", ref.all { it.isFinite() })
        val error = relError(got, ref)
        goldenErrors[label] = maxOf(goldenErrors[label] ?: 0f, error)
        assertTrue("$label relative error $error", error < tolerance)
    }

    private fun columns(x: FloatArray, n: Int, channels: Int, first: Int, count: Int): FloatArray {
        assertEquals("column source shape", n * channels, x.size)
        assertTrue("column range", first >= 0 && count > 0 && first + count <= channels)
        return FloatArray(n * count).also { out ->
            for (i in 0 until n) System.arraycopy(x, i * channels + first, out, i * count, count)
        }
    }

    private fun assertGraph(label: String, graph: GraphTensors) {
        assertEquals("$label features shape", graph.nodeCount * graph.channels, graph.x.size)
        assertEquals("$label positions shape", graph.nodeCount * 3, graph.pos.size)
        assertEquals("$label edge shape", 2 * graph.edgeCount, graph.edges.size)
        assertTrue("$label non-finite features", graph.x.all { it.isFinite() })
        assertTrue("$label non-finite positions", graph.pos.all { it.isFinite() })
        assertTrue("$label invalid edge endpoint", graph.edges.all { it in 0 until graph.nodeCount })
    }

    @Before
    fun setUp() {
        val appAssets = InstrumentationRegistry.getInstrumentation().targetContext.assets
        created = DagrGraphNative.create(appAssets)
        assertTrue("create failed: ${DagrGraphNative.lastError()}", created)
    }

    @After
    fun tearDown() {
        if (created) DagrGraphNative.destroy()
    }

    private fun bundleOrNull(name: String): DagrGolden? = try {
        DagrGolden(name)
    } catch (_: FileNotFoundException) {
        null
    }

    /** (4, C): running_mean, running_var, gamma, beta -- the order the shaders read. */
    private fun bnStats(g: DagrGolden, prefix: String): FloatArray {
        val mean = g.floats("${prefix}_running_mean")
        val v = g.floats("${prefix}_running_var")
        val gamma = g.floats("${prefix}_weight")
        val beta = g.floats("${prefix}_bias")
        return mean + v + gamma + beta
    }

    private fun concatRows(a: FloatArray, ca: Int, b: FloatArray, cb: Int, n: Int): FloatArray {
        val out = FloatArray(n * (ca + cb))
        for (i in 0 until n) {
            System.arraycopy(a, i * ca, out, i * (ca + cb), ca)
            System.arraycopy(b, i * cb, out, i * (ca + cb) + ca, cb)
        }
        return out
    }

    private fun relError(got: FloatArray, ref: FloatArray): Float {
        val (worst, _) = DagrGolden.maxAbsDiff(got, ref)
        val scale = DagrGolden.maxAbs(ref)
        return if (scale > 0f) worst / scale else worst
    }

    /** torch_cluster's mixed-radix layout and the occupancy bound, in fp32 like the shader. */
    private class VoxelLayout(size: FloatArray) {
        val strides = IntArray(4)
        val capacity: Int
        init {
            val end = floatArrayOf(0.9999999f, 0.9999999f, 0.9999999f, 0f)
            val num = IntArray(4) { Math.floor((end[it] / size[it]).toDouble()).toInt() + 1 }
            strides[0] = 1
            for (d in 1 until 4) strides[d] = strides[d - 1] * num[d - 1]
            var cap = 1L
            for (d in 0 until 4) {
                cap += Math.floor((1.0f / size[d]).toDouble()).toLong() * strides[d]
            }
            capacity = cap.toInt()
        }
    }

    /** One residual Layer: configure for its width, upload its weights, run, compare. */
    private fun runLayer(
        deep: DagrGolden, head: DagrGolden, name: String, x: FloatArray, pos: FloatArray,
        edges: IntArray, edgeCount: Int, n: Int, cin: Int, maxValue: Float, height: Int, width: Int,
    ): FloatArray {
        val w1 = deep.floats("W_backbone_${name}_conv_block1_conv_weight")
        val cout = deep.shape("W_backbone_${name}_conv_block1_conv_weight")[2]
        assertTrue(
            "configure($name) failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.configure(n, maxNeighbors, 1, height, width, cin, cout, 5),
        )
        assertTrue(DagrGraphNative.uploadWeights(w1, deep.floats("W_backbone_${name}_conv_block1_conv_lin_weight")))
        assertTrue(
            "uploadLayerParams($name) failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.uploadLayerParams(
                deep.floats("W_backbone_${name}_conv_block2_conv_weight"),
                deep.floats("W_backbone_${name}_conv_block2_conv_lin_weight"),
                head.floats("W_backbone_${name}_conv_block2_lin_mlp_weight"),
                bnStats(deep, "P_backbone_${name}_conv_block1_norm_module"),
                bnStats(deep, "P_backbone_${name}_conv_block2_norm_module"),
                bnStats(deep, "P_backbone_${name}_conv_block2_norm_skip_module"),
                cout, cout, eps,
            ),
        )
        val out = FloatArray(n * cout)
        poisonNodeOutputs()
        assertTrue(
            "runLayer($name) failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.runLayer(edges, edgeCount, x, pos, n, maxValue, false, out),
        )
        val timing = LongArray(DagrGraphNative.TIMING_COUNT)
        assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_BLOCK, timing))
        trace(name, out)
        recordStage(name, timing)
        if (verbose) println("DAGR_DEEP_STAGE_JSON {\"stage\":\"$name\",\"nodes\":$n,\"edges\":$edgeCount,\"cin\":$cin,\"cout\":$cout,\"gpuNs\":${timing[3]},\"engineWallNs\":${timing[0]}}")
        return out
    }

    /** One pooling on the GPU, forwarding actual outputs and the returned dimensions. */
    private fun runPool(
        deep: DagrGolden, k: Int, x: FloatArray, pos: FloatArray, edges: IntArray, edgeCount: Int,
        n: Int, channels: Int, height: Int, width: Int,
    ): GraphTensors {
        val sizeJson = deep.manifest.getJSONObject("pool_voxel_size").getJSONArray("pool$k")
        val size = FloatArray(4) { sizeJson.getDouble(it).toFloat() }
        val layout = VoxelLayout(size)
        val clusters = deep.shape("pool${k}_out_x")[0]
        val outEdges = deep.shape("pool${k}_out_edge")[1]
        // nodeIn_ must hold the pooling input width; the layer buffers are rebuilt anyway.
        assertTrue(DagrGraphNative.configure(n, maxNeighbors, 1, height, width, channels, 1, 5))
        assertTrue(
            "configurePool(pool$k) failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.configurePool(n, clusters, channels, layout.capacity, outEdges),
        )
        val intConfig = IntArray(10).also {
            it[0] = n; it[1] = edgeCount; it[2] = edgeCount; it[3] = channels
            it[4] = layout.capacity
            for (d in 0 until 4) it[5 + d] = layout.strides[d]
            it[9] = if (deep.manifest.getJSONObject("pool_aggr").getString("pool$k") == "mean") 1 else 0
        }
        val floatConfig = FloatArray(7).also {
            for (d in 0 until 4) it[d] = size[d]
            it[4] = 1.0f / width
            it[5] = 1.0f / height
            it[6] = maxValueOfPool.getValue(k)
        }
        val outX = FloatArray(clusters * channels)
        val outPos = FloatArray(clusters * 3)
        val outEdgeBuf = IntArray(2 * outEdges)
        val outAttr = FloatArray(3 * outEdges)
        val outInv = IntArray(n)
        val outCounts = IntArray(clusters)
        val summary = IntArray(3)
        poisonNodeOutputs()
        assertTrue(
            "runPool(pool$k) failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.runPool(
                x, pos, IntArray(n), edges, intConfig, floatConfig, outInv, outCounts, outX, outPos,
                outEdgeBuf, outAttr, summary,
            ),
        )
        assertEquals("pool$k cluster count", clusters, summary[0])
        assertEquals("pool$k edge count", outEdges, summary[1])
        assertEquals("pool$k error flag", 0, summary[2])
        assertPoolMembership("pool$k", outInv, outCounts, n, summary[0])
        trace("pool$k/features", outX); trace("pool$k/positions", outPos)
        trace("pool$k/edges", outEdgeBuf); trace("pool$k/attributes", outAttr)
        trace("pool$k/inverse", outInv); trace("pool$k/counts", outCounts)
        if (checkGolden) assertArrayEquals("pool$k edges", deep.ints("pool${k}_out_edge"), outEdgeBuf)
        assertClose("pool$k positions", outPos, deep.floats("pool${k}_out_pos"), 2e-6f)
        assertClose("pool$k features", outX, deep.floats("pool${k}_out_x"))
        assertClose("pool$k attributes", outAttr, deep.floats("pool${k}_out_attr"), 2e-5f)
        val timing = LongArray(DagrGraphNative.TIMING_COUNT)
        assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_POOL, timing))
        recordStage("pool$k", timing)
        if (verbose) println("DAGR_DEEP_STAGE_JSON {\"stage\":\"pool$k\",\"nodes\":$n,\"clusters\":$clusters,\"edgesOut\":$outEdges,\"gpuNs\":${timing[3]},\"engineWallNs\":${timing[0]}}")
        return GraphTensors(outX, outPos, outEdgeBuf, summary[0], channels, summary[1]).also {
            assertGraph("pool$k", it)
        }
    }

    private fun assertPoolMembership(label: String, inv: IntArray, counts: IntArray, n: Int, clusters: Int) {
        assertEquals("$label membership length", n, inv.size)
        assertEquals("$label counts length", clusters, counts.size)
        assertTrue("$label empty cluster", counts.all { it > 0 })
        assertEquals("$label count conservation", n, counts.sum())
        val histogram = IntArray(clusters)
        for (cluster in inv) {
            assertTrue("$label invalid cluster $cluster", cluster in 0 until clusters)
            histogram[cluster]++
        }
        assertArrayEquals("$label counts vs actual membership", counts, histogram)
    }

    @Test
    fun deepLayersAndHeadMatchDesktop() {
        val deep = bundleOrNull("golden_deep")
        val head = bundleOrNull("golden_head")
        assumeTrue("golden_deep not present", deep != null)
        assumeTrue("golden_head not present", head != null)
        val d = deep!!
        val h = head!!
        runDeepAndHeads(d, h, GraphTensors(
            d.floats("pool1_out_x"), d.floats("pool1_out_pos"), d.ints("pool1_out_edge"),
            d.shape("pool1_out_x")[0], d.shape("pool1_out_x")[1], d.shape("pool1_out_edge")[1],
        ))
    }

    /**
     * Integration gate, not a live RGB detector: golden_block1/00_x_in already contains
     * sampled image features. The missing full-window pre-pool1 RGB fixture is represented
     * by ONLY the 64 pooled RGB columns from pool1_out_x. Channelwise max commutes with
     * concatenation, so all 16 event columns are pooled from the device block1 result.
     * Later RGB injections remain explicit golden fixtures. No event output, graph,
     * position or returned count is replaced by a golden after a stage runs.
     */
    @Test
    fun fusedBlock1ThroughHeadsWithGoldenRgbFixtures() {
        println("DAGR_EVENT_CHAIN_JSON " + runFullWindowChain(128, true))
    }

    private fun runFullWindowChain(lanes: Int, fused: Boolean): JSONObject {
        stageMetrics.clear()
        traceSeen.clear()
        val g = requiredBundle("golden_block1")
        val layer = requiredBundle("golden_block1_layer")
        val p = requiredBundle("block1_params")
        val table = requiredBundle("lut_layer1")
        val d = requiredBundle("golden_deep")
        val h = requiredBundle("golden_head")
        val scale = requiredBundle("golden_pool1_scale")
        for ((name, bundle) in listOf("layer" to layer, "deep" to d, "head" to h)) {
            assertEquals("$name fixture index", g.manifest.getInt("index"), bundle.manifest.getInt("index"))
            assertEquals("$name window duration", g.manifest.getInt("num_us"), bundle.manifest.getInt("num_us"))
            assertEquals("$name width", g.manifest.getInt("width"), bundle.manifest.getInt("width"))
            assertEquals("$name height", g.manifest.getInt("height"), bundle.manifest.getInt("height"))
        }
        assertEquals("block1 fixture provenance", "golden_block1", layer.manifest.getString("inputs_from"))
        val n = g.shape("00_x_in")[0]
        val cin = g.shape("00_x_in")[1]
        val cout = layer.shape("17_block_out")[1]
        val width = g.manifest.getInt("width")
        val height = g.manifest.getInt("height")
        val radius = table.manifest.getInt("radius")
        assertEquals("full-window event channels", 16, cout)
        assertEquals("profiling fixture node count", 114696, n)
        assertEquals("profiling fixture window", 50000, g.manifest.getInt("num_us"))
        assertEquals("block1 row count", n, layer.shape("17_block_out")[0])
        assertEquals("pool1 fixture row count", n, scale.manifest.getInt("n_in"))
        assertEquals("block1 radius", radius, p.manifest.getInt("radius"))
        assertTrue(DagrGraphNative.setMemoryMode(0))
        val chainStart = System.nanoTime()
        assertTrue(DagrGraphNative.configure(n, maxNeighbors, 128, height, width, cin, cout, 5))
        assertTrue(DagrGraphNative.uploadWeights(g.floats("W_spline"), g.floats("W_root")))
        assertTrue(DagrGraphNative.uploadOffsetLut(table.floats("LUT_layer1"), radius))
        assertTrue(DagrGraphNative.uploadBlock1Params(
            p.floats("LUT_conv2"), p.floats("R_conv2"), p.floats("W_skip_lin"),
            p.floats("BN1"), p.floats("BN2"), p.floats("BN_skip"),
            radius, cout, cout, p.manifest.getDouble("bn_eps").toFloat(),
        ))
        val pos = g.floats("00_pos")
        val posInt = IntArray(n * 3)
        for (i in 0 until n) {
            posInt[3 * i] = (pos[3 * i] * width + 1e-3f).toInt()
            posInt[3 * i + 1] = (pos[3 * i + 1] * height + 1e-3f).toInt()
            posInt[3 * i + 2] =
                (pos[3 * i + 2] * g.manifest.optInt("time_window", 1_000_000) + 1e-3f).toInt()
        }
        val blockOut = FloatArray(n * cout)
        poisonNodeOutputs()
        assertTrue("integration block1: ${DagrGraphNative.lastError()}",
            DagrGraphNative.runBlock1(posInt, g.floats("00_x_in"), pos, n, radius, 10_000,
                width.toFloat(), height.toFloat(), radius, blockOut, lanes, fused))
        val blockTiming = LongArray(DagrGraphNative.TIMING_COUNT)
        assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_BLOCK, blockTiming))
        trace("block1", blockOut)
        recordStage("block1", blockTiming)
        assertClose("integration block1", blockOut, layer.floats("17_block_out"))

        // configurePool preserves the resident graph left by runBlock1. Do not call
        // configure/buildGraph/uploadGraph here: pool1 must consume that exact graph.
        val officialInput = fullPoolInput
        val poolChannels = if (officialInput == null) cout else 80
        // Chained evaluation must retain the actual device event result. Only the 64 RGB
        // columns come from the official input. The standalone strict max gate below uses
        // the untouched official 80-channel stream instead.
        val poolInput = if (officialInput == null) blockOut else FloatArray(n * poolChannels).also {
            assertEquals("official pre-pool input shape", n * 80, officialInput.size)
            for (row in 0 until n) {
                System.arraycopy(blockOut, row * cout, it, row * 80, cout)
                System.arraycopy(officialInput, row * 80 + cout, it, row * 80 + cout, 64)
            }
        }
        val pooled = runResidentEventPool1(d, scale, poolInput, pos, n, poolChannels, height, width)
        val fixturePool = d.floats("pool1_out_x")
        val totalChannels = d.shape("pool1_out_x")[1]
        val imageChannels = totalChannels - cout
        assertEquals("pooled RGB fixture channels", 64, imageChannels)
        assertClose("integration pool1 event features",
            columns(pooled.x, pooled.nodeCount, poolChannels, 0, cout),
            columns(fixturePool, pooled.nodeCount, totalChannels, 0, cout))
        val pooledRgbFixture = columns(fixturePool, pooled.nodeCount, totalChannels, cout, imageChannels)
        val input = if (officialInput == null) pooled.copy(
            x = concatRows(pooled.x, cout, pooledRgbFixture, imageChannels, pooled.nodeCount),
            channels = totalChannels) else pooled
        assertClose("integration full pool1", input.x, fixturePool)
        runDeepAndHeads(d, h, input)
        val wallNs = System.nanoTime() - chainStart
        traceExpected?.let { assertEquals("oracle stream coverage", it.keys, traceSeen) }
        return JSONObject()
            .put("nodesIn", n).put("pool1Nodes", pooled.nodeCount).put("pool1Edges", pooled.edgeCount)
            .put("eventIntermediatesFromDevice", true).put("rgbFeaturesFromFixtures", true)
            .put("pool1RgbFixture", if (officialInput == null) "golden_deep/pool1_out_x[:,16:80]" else "golden_pool1_full/00_in_x[:,16:80]")
            .put("block1InputFixture", "golden_block1/00_x_in (includes sampled RGB features)")
            .put("laterRgbFixtures", JSONArray(listOf("img_feat_at_nodes_2", "img_feat_at_nodes_3", "img_feat_at_nodes_4")))
            .put("headScope", "prediction nodes and dense candidate checks, before CNN-logit fusion")
            .put("measurementScope", "one correctness run including setup, uploads, fixture reads and assertions")
            .put("wallNs", wallNs).put("stageGpuNsSum", stageMetrics.sumOf { it.getLong("gpuNs") })
            .put("stages", JSONArray(stageMetrics))
            .put("block1Lanes", lanes).put("block1Fused", fused)
            .put("pool1GpuChannels", poolChannels).put("full80ChannelPool1Measured", officialInput != null)
    }


    /** Full official input, without splicing replayed block output into the strict max gate. */
    @Test
    fun official80ChannelPool1MatchesDesktopBitwise() {
        val g = requiredBundle("golden_block1")
        val d = requiredBundle("golden_deep")
        val scale = requiredBundle("golden_pool1_scale")
        val full = requiredBundle("golden_pool1_full")
        val n = full.manifest.getInt("n_in")
        val width = g.manifest.getInt("width")
        val height = g.manifest.getInt("height")
        assertEquals(114696, n)
        assertEquals(50000, g.manifest.getInt("num_us"))
        assertFalse(full.manifest.getBoolean("sim_derived"))
        assertArrayEquals(intArrayOf(n, 80), full.shape("00_in_x"))
        val input = full.floats("00_in_x") // DagrGolden validates byte count and SHA-256.
        val pos = g.floats("00_pos")
        val posInt = IntArray(3 * n) { i ->
            val scaleFactor = when (i % 3) { 0 -> width; 1 -> height; else -> 1_000_000 }
            (pos[i] * scaleFactor + 1e-3f).toInt()
        }
        assertTrue(DagrGraphNative.setMemoryMode(0))
        assertTrue(DagrGraphNative.configure(n, 16, 128, height, width, 80, 1, 5))
        assertTrue(DagrGraphNative.buildGraph(posInt, n, 4, 10_000))
        val result = runResidentEventPool1(d, scale, input, pos, n, 80, height, width)
        val expected = full.floats("07_x_max")
        assertArrayEquals("official pool1 max raw bits", IntArray(expected.size) { expected[it].toRawBits() },
            IntArray(result.x.size) { result.x[it].toRawBits() })
        println("DAGR_POOL1_FULL_OFFICIAL_JSON " + JSONObject()
            .put("nodes", n).put("channels", 80).put("inputUntouched", true)
            .put("maxBitwiseEqual", true).put("deviceBuiltGraph", true)
            .put("inputSha256_16", full.manifest.getJSONObject("streams").getJSONObject("00_in_x").getString("sha256_16"))
            .put("poolGpuNs", stageMetrics.last().getLong("gpuNs")))
    }

    /** A is packed128, B is fused128. No performance samples are accepted before all gates. */
    @Test
    fun fullWindowEventBranchPairedProfile() {
        fullPoolInput = requiredBundle("golden_pool1_full").floats("00_in_x")
        verbose = false
        checkGolden = false
        poisonNodes = true
        val oracle = linkedMapOf<String, IntArray>()
        traceCapture = oracle
        runFullWindowChain(0, false)
        traceCapture = null
        traceExpected = oracle
        runFullWindowChain(128, false)
        runFullWindowChain(128, true)
        traceExpected = null
        assertTrue("all graph/head traces present", oracle.size >= 40)
        val oracleStreams = oracle.size
        oracle.clear()
        checkGolden = true
        official80ChannelPool1MatchesDesktopBitwise()
        runFullWindowChain(128, true)
        assertTrue("all layer-level golden checks ran", goldenErrors.size >= 25)
        println("DAGR_EVENT_BRANCH_GATE_JSON " + JSONObject()
            .put("oracle", "unpacked block1 + online deep/head kernels")
            .put("compared", JSONArray(listOf("packed128", "fused128")))
            .put("rawBitStreams", oracleStreams).put("nodeOutputsPoisoned", true)
            .put("poolScratchPoisoned", false).put("goldenRelativeErrors", JSONObject(goldenErrors.toMap()))
            .put("pool1GpuChannels", 80).put("eventIntermediatesFromDevice", true)
            .put("strictOfficialPoolMaxGate", "official80ChannelPool1MatchesDesktopBitwise"))
        checkGolden = false
        poisonNodes = false
        val paired = ArrayList<Double>()
        val measured = mapOf(false to ArrayList<Long>(), true to ArrayList<Long>())
        repeat(13) { iteration ->
            val phase = if (iteration < 3) "warmup" else "sample"
            val order = if (iteration % 2 == 0) listOf(false, true) else listOf(true, false)
            val pair = HashMap<Boolean, Long>()
            for ((slot, fused) in order.withIndex()) {
                val run = runFullWindowChain(128, fused)
                val all = run.getJSONArray("stages")
                assertEquals("complete GPU stage count", 21, all.length())
                val stages = JSONArray()
                for (i in 0 until all.length()) {
                    val stage = all.getJSONObject(i)
                    assertTrue("missing GPU timestamp", stage.getLong("gpuNs") > 0L)
                    stages.put(JSONObject().put("stage", stage.getString("stage")).put("gpuNs", stage.getLong("gpuNs")))
                }
                val gpu = run.getLong("stageGpuNsSum")
                pair[fused] = gpu
                if (iteration >= 3) measured.getValue(fused).add(gpu)
                // One compact line per run stays below Android logcat's per-message limit.
                println("DAGR_EVENT_BRANCH_SAMPLE_JSON " + JSONObject()
                    .put("phase", phase).put("iteration", iteration).put("slot", slot)
                    .put("variant", if (fused) "fused128" else "packed128")
                    .put("eventGpuNs", gpu).put("stages", stages))
            }
            if (iteration >= 3) paired.add(pair.getValue(true).toDouble() / pair.getValue(false))
        }
        fun summary(values: List<Long>): JSONObject {
            val sorted = values.sorted()
            assertEquals(10, sorted.size)
            return JSONObject().put("p50Ns", (sorted[4] + sorted[5]) / 2.0)
                .put("minNs", sorted.first()).put("maxNs", sorted.last()).put("samplesNs", JSONArray(values))
        }
        val ratios = paired.sorted()
        println("DAGR_EVENT_BRANCH_PAIRED_JSON " + JSONObject()
            .put("nodes", 114696).put("windowUs", 50000).put("pool1GpuChannels", 80)
            .put("gpuStageCount", 21).put("warmupsPerVariant", 3).put("samplesPerVariant", 10)
            .put("order", "AB,BA alternating per pair; A=packed128 B=fused128")
            .put("packed128", summary(measured.getValue(false))).put("fused128", summary(measured.getValue(true)))
            .put("pairedFusedOverPackedRatios", JSONArray(paired))
            .put("pairedRatioP50", (ratios[4] + ratios[5]) / 2)
            .put("scope", "graph + all event convolutions + 4 pools (pool1 80ch) + 2 prediction heads; RGB features precomputed")
            .put("excludes", "RGB inference/sampling; host prepare/transfers; CPU bias/dense/fusion/decode")
            .put("gpuBudgetNs", 50_000_000))
        assertTrue("fused event GPU budget exceeded in a measured sample", measured.getValue(true).all { it < 50_000_000 })
    }

    private fun runResidentEventPool1(
        d: DagrGolden, scale: DagrGolden, blockOut: FloatArray, pos: FloatArray,
        n: Int, channels: Int, height: Int, width: Int,
    ): GraphTensors {
        val sizeJson = d.manifest.getJSONObject("pool_voxel_size").getJSONArray("pool1")
        val size = FloatArray(4) { sizeJson.getDouble(it).toFloat() }
        val layout = VoxelLayout(size)
        val clusters = d.shape("pool1_out_x")[0]
        val edgeCapacity = d.shape("pool1_out_edge")[1]
        assertEquals("pool1 aggregation", "max", d.manifest.getJSONObject("pool_aggr").getString("pool1"))
        assertEquals("pool1 reference clusters", clusters, scale.manifest.getInt("n_clusters"))
        assertEquals("pool1 reference edges", edgeCapacity, scale.manifest.getInt("n_edges_out"))
        assertTrue("configure resident pool1: ${DagrGraphNative.lastError()}",
            DagrGraphNative.configurePool(n, clusters, channels, layout.capacity, edgeCapacity))
        val intConfig = IntArray(10).also {
            it[0] = n; it[1] = 0; it[2] = 0; it[3] = channels; it[4] = layout.capacity
            for (dim in 0 until 4) it[5 + dim] = layout.strides[dim]
        }
        val floatConfig = FloatArray(7).also {
            for (dim in 0 until 4) it[dim] = size[dim]
            it[4] = 1f / width; it[5] = 1f / height; it[6] = maxValueOfPool.getValue(1)
        }
        val outX = FloatArray(clusters * channels)
        val outPos = FloatArray(clusters * 3)
        val outEdges = IntArray(2 * edgeCapacity)
        val outAttr = FloatArray(3 * edgeCapacity)
        val outInv = IntArray(n)
        val outCounts = IntArray(clusters)
        val summary = IntArray(3)
        val batch = d.ints("pool1_in_batch")
        poisonNodeOutputs()
        assertEquals("pool1 batch shape", n, batch.size)
        assertTrue("single-window fixture batch", batch.all { it == 0 })
        assertTrue("resident pool1: ${DagrGraphNative.lastError()}", DagrGraphNative.runPool(
            blockOut, pos, batch, null, intConfig, floatConfig, outInv, outCounts,
            outX, outPos, outEdges, outAttr, summary,
        ))
        assertEquals("pool1 device clusters", clusters, summary[0])
        assertEquals("pool1 device edges", edgeCapacity, summary[1])
        assertEquals("pool1 device error flag", 0, summary[2])
        assertPoolMembership("integration pool1", outInv, outCounts, n, summary[0])
        trace("pool1/features", outX); trace("pool1/positions", outPos)
        trace("pool1/edges", outEdges); trace("pool1/attributes", outAttr)
        trace("pool1/inverse", outInv); trace("pool1/counts", outCounts)
        if (checkGolden) {
            assertArrayEquals("pool1 official counts", scale.ints("02_counts"), outCounts)
            assertArrayEquals("pool1 official edge sequence", d.ints("pool1_out_edge"), outEdges)
            for ((label, got, expected) in listOf(
                Triple("pool1 positions", outPos, scale.floats("06_pos_round")),
                Triple("pool1 attributes", outAttr, scale.floats("08_edge_attr")))) {
                assertEquals("$label shape", expected.size, got.size)
                for (i in got.indices) {
                    if (i % 3 != 2) assertEquals("$label xy raw bits at $i", expected[i].toRawBits(), got[i].toRawBits())
                    else assertTrue("$label time at $i", kotlin.math.abs(got[i] - expected[i]) < 2e-5f)
                }
            }
        }
        assertClose("pool1 official positions", outPos, d.floats("pool1_out_pos"), 2e-6f)
        assertClose("pool1 official attributes", outAttr, d.floats("pool1_out_attr"), 2e-5f)
        val timing = LongArray(DagrGraphNative.TIMING_COUNT)
        assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_POOL, timing))
        recordStage("pool1_" + channels + "ch", timing)
        return GraphTensors(outX, outPos, outEdges, summary[0], channels, summary[1]).also {
            assertGraph("integration pool1", it)
        }
    }

    private fun runDeepAndHeads(d: DagrGolden, h: DagrGolden, pool1: GraphTensors) {
        val height = d.manifest.getInt("height")
        val width = d.manifest.getInt("width")

        // The legacy oracle test supplies a golden pool1; the integration test supplies
        // actual event features, positions and edges. Never replace them after comparison.
        assertGraph("pool1 chain input", pool1)
        var x = pool1.x
        var pos = pool1.pos
        var edges = pool1.edges
        var edgeCount = pool1.edgeCount
        var n = pool1.nodeCount
        var channels = pool1.channels
        val feats = HashMap<String, GraphTensors>()
        for (k in 2..5) {
            val name = "layer$k"
            // rel_delta: the node's own (x, y), appended before every Layer.
            val relDelta = FloatArray(n * 2) { pos[3 * (it / 2) + (it % 2)] }
            x = concatRows(x, channels, relDelta, 2, n)
            channels += 2
            assertClose("$name input", x, d.floats("${name}_in_x"))
            x = runLayer(d, h, name, x, pos, edges, edgeCount, n, channels, maxValueOfPool.getValue(k - 1), height, width)
            channels = x.size / n
            assertClose("$name output", x, d.floats("${name}_out_x"))
            feats[name] = GraphTensors(x, pos, edges, n, channels, edgeCount)
            if (k < 5) {
                val img = d.floats("img_feat_at_nodes_$k")
                val imgC = d.shape("img_feat_at_nodes_$k")[1]
                x = concatRows(x, channels, img, imgC, n)
                channels += imgC
                val pooled = runPool(d, k, x, pos, edges, edgeCount, n, channels, height, width)
                x = pooled.x; pos = pooled.pos; edges = pooled.edges; edgeCount = pooled.edgeCount
                n = pooled.nodeCount; channels = pooled.channels
            }
        }

        // ---- head at both scales ----
        for ((k, src) in listOf(1 to "layer4", 2 to "layer5")) {
            val features = feats.getValue(src)
            assertGraph("head$k source", features)
            val fx = features.x
            val fpos = features.pos
            val nk = features.nodeCount
            val fedges = features.edges
            val fcount = features.edgeCount
            val maxValue = maxValueOfPool.getValue(k + 2)         // pool3 for scale 1, pool4 for 2
            assertClose("head$k input", fx, h.floats("head${k}_in_x"))
            val stem = runConvBlock(h, "stem$k", fx, fpos, fedges, fcount, nk, maxValue, height, width)
            assertClose("head$k stem", stem, h.floats("head${k}_stem_out"))
            val clsFeat = runConvBlock(h, "cls_conv$k", stem, fpos, fedges, fcount, nk, maxValue, height, width)
            val regFeat = runConvBlock(h, "reg_conv$k", stem, fpos, fedges, fcount, nk, maxValue, height, width)
            assertClose("head$k cls_conv", clsFeat, h.floats("head${k}_cls_conv_out"))
            assertClose("head$k reg_conv", regFeat, h.floats("head${k}_reg_conv_out"))
            val pooling = h.floats("head${k}_pooling")
            for ((pred, feat) in listOf("cls" to clsFeat, "reg" to regFeat, "obj" to regFeat)) {
                val nodes = runPred(h, "${pred}_pred$k", feat, fpos, fedges, fcount, nk, maxValue, height, width)
                assertClose("head$k $pred nodes", nodes, h.floats("head${k}_${pred}_pred_nodes"))
                checkDense("head$k $pred", nodes, fpos, nk, pooling, h.floats("head${k}_${pred}_dense"), h.shape("head${k}_${pred}_dense"))
            }
        }
    }

    /** ConvBlock = conv -> BN -> ReLU (stem / cls_conv / reg_conv). */
    private fun runConvBlock(
        h: DagrGolden, name: String, x: FloatArray, pos: FloatArray, edges: IntArray, edgeCount: Int,
        n: Int, maxValue: Float, height: Int, width: Int,
    ): FloatArray {
        val w = h.floats("W_head_${name}_conv_weight")
        val cin = h.shape("W_head_${name}_conv_weight")[1]
        val cout = h.shape("W_head_${name}_conv_weight")[2]
        assertTrue(DagrGraphNative.configure(n, maxNeighbors, 1, height, width, cin, cout, 5))
        assertTrue(DagrGraphNative.uploadWeights(w, h.floats("W_head_${name}_conv_lin_weight")))
        // conv2 / skip are not dispatched for a ConvBlock; placeholders of the right size.
        assertTrue(
            "uploadLayerParams($name) failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.uploadLayerParams(
                FloatArray(25 * cout * cout), FloatArray(cout * cout), FloatArray(cout * cin),
                bnStats(h, "P_head_${name}_norm_module"), FloatArray(4 * cout), FloatArray(4 * cout),
                cout, cout, eps,
            ),
        )
        val out = FloatArray(n * cout)
        poisonNodeOutputs()
        assertTrue(
            "runLayer($name, convBlockOnly) failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.runLayer(edges, edgeCount, x, pos, n, maxValue, true, out),
        )
        val timing = LongArray(DagrGraphNative.TIMING_COUNT)
        assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_BLOCK, timing))
        trace(name, out)
        recordStage(name, timing)
        if (verbose) println("DAGR_DEEP_STAGE_JSON {\"stage\":\"$name\",\"nodes\":$n,\"edges\":$edgeCount,\"cin\":$cin,\"cout\":$cout,\"gpuNs\":${timing[3]},\"engineWallNs\":${timing[0]}}")
        return out
    }

    /** SplineConvToDense's conv half: online conv + root + bias. The bias is added here --
     *  the spline kernel is bias-free because every backbone conv is -- and the dense
     *  scatter is done in [checkDense]. */
    private fun runPred(
        h: DagrGolden, name: String, x: FloatArray, pos: FloatArray, edges: IntArray, edgeCount: Int,
        n: Int, maxValue: Float, height: Int, width: Int,
    ): FloatArray {
        val w = h.floats("W_head_${name}_weight")
        val cin = h.shape("W_head_${name}_weight")[1]
        val cout = h.shape("W_head_${name}_weight")[2]
        assertTrue(DagrGraphNative.configure(n, maxNeighbors, 1, height, width, cin, cout, 5))
        assertTrue(DagrGraphNative.uploadWeights(w, h.floats("W_head_${name}_lin_weight")))
        assertTrue(DagrGraphNative.uploadGraph(edges, edgeCount, n))
        val out = FloatArray(n * cout)
        poisonNodeOutputs()
        assertTrue(
            "runSpline($name) failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.runSpline(x, pos, n, maxValue, out, null, null),
        )
        val timing = LongArray(DagrGraphNative.TIMING_COUNT)
        assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_SPLINE, timing))
        recordStage(name, timing)
        if (verbose) println("DAGR_DEEP_STAGE_JSON {\"stage\":\"$name\",\"nodes\":$n,\"edges\":$edgeCount,\"cin\":$cin,\"cout\":$cout,\"gpuNs\":${timing[3]},\"engineWallNs\":${timing[0]}}")
        val bias = h.floats("P_head_${name}_bias")
        for (i in 0 until n) for (c in 0 until cout) out[i * cout + c] += bias[c]
        trace(name, out)
        return out
    }

    /**
     * to_dense: dense[:, y, x] = node, with x = trunc(pos_x / pooling_x). When two nodes
     * share a cell upstream keeps an arbitrary one, so each occupied cell must equal ONE of
     * its candidates, and every other cell must be exactly zero.
     */
    private fun checkDense(
        label: String, nodes: FloatArray, pos: FloatArray, n: Int, pooling: FloatArray,
        ref: FloatArray, refShape: IntArray,
    ) {
        if (!checkGolden) return
        val c = refShape[1]
        val hh = refShape[2]
        val ww = refShape[3]
        assertEquals("$label node shape", n * c, nodes.size)
        assertEquals("$label position shape", n * 3, pos.size)
        assertEquals("$label dense shape", c * hh * ww, ref.size)
        assertTrue("$label non-finite prediction nodes", nodes.all { it.isFinite() })
        assertTrue("$label non-finite positions", pos.all { it.isFinite() })
        assertTrue("$label non-finite dense reference", ref.all { it.isFinite() })
        assertTrue("$label invalid pooling", pooling.size >= 2 &&
            pooling[0].isFinite() && pooling[0] > 0f && pooling[1].isFinite() && pooling[1] > 0f)
        val candidates = HashMap<Int, MutableList<Int>>()
        for (i in 0 until n) {
            val ex = (pos[3 * i] / pooling[0]).toInt()
            val ey = (pos[3 * i + 1] / pooling[1]).toInt()
            assertTrue("$label node $i outside the grid ($ex,$ey)", ex in 0 until ww && ey in 0 until hh)
            candidates.getOrPut(ey * ww + ex) { mutableListOf() }.add(i)
        }
        val scale = DagrGolden.maxAbs(ref).let { if (it > 0f) it else 1f }
        var collisions = 0
        for (cell in 0 until hh * ww) {
            val ids = candidates[cell]
            if (ids == null) {
                for (ch in 0 until c) assertEquals("$label empty cell $cell ch $ch", 0f, ref[ch * hh * ww + cell], 0f)
                continue
            }
            if (ids.size > 1) collisions++
            var best = Float.MAX_VALUE
            for (i in ids) {
                var worst = 0f
                for (ch in 0 until c) {
                    worst = maxOf(worst, kotlin.math.abs(ref[ch * hh * ww + cell] - nodes[i * c + ch]))
                }
                best = minOf(best, worst)
            }
            assertTrue("$label cell $cell rel ${best / scale} (candidates ${ids.size})", best / scale < 1e-4f)
        }
        if (verbose) println("DAGR_DENSE_JSON {\"label\":\"$label\",\"grid\":[$hh,$ww],\"occupied\":${candidates.size},\"collisions\":$collisions}")
    }
}
