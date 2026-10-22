package com.example.handyevent

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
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
 * DAGr's pooling layer (K5) on Vulkan, checked stream by stream against the desktop.
 *
 * Pooling is judged more strictly than the convolution, because an error here changes the
 * GRAPH rather than a few activations: every later layer would see different edges, and the
 * damage would surface as a plausible-but-wrong detection instead of a numerical mismatch.
 * So the cluster assignment, the renumbering, the deduplicated edge list and the pooled
 * features are all asserted EXACTLY; only the pooled positions and the t column of the edge
 * attributes carry a tolerance, and only because upstream's own scatter_mean runs on CUDA in
 * an unspecified order (its 05_pos_mean and 08_edge_attr disagree with each other by ~1e-6).
 *
 * Bundle provenance is not uniform and the tests say so: pool1_small/pool2/pool3 are upstream
 * forward passes, while pool1_scale's expected features are derived by the desktop simulator
 * from block1's own 19-channel input (its manifest carries sim_derived: true). The simulator
 * reproduces all four official bundles bit-exactly, and scatter_max is exact in float.
 */
@RunWith(AndroidJUnit4::class)
class DagrPoolGpuTest {

    private var created = false
    private val maxNeighbors = 16
    private val queueDepth = 128
    private val radiusInt = 4
    private val deltaTus = 10000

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

    private fun intConfigOf(g: DagrGolden, nodeCount: Int, edgeCount: Int, channels: Int) =
        IntArray(10).also {
            val strides = g.manifest.getJSONArray("strides")
            it[0] = nodeCount
            it[1] = edgeCount
            it[2] = edgeCount
            it[3] = channels
            it[4] = g.manifest.getInt("voxel_capacity")
            for (d in 0 until 4) it[5 + d] = strides.getInt(d)
            it[9] = if (g.manifest.optString("aggr", "max") == "mean") 1 else 0
        }

    private fun floatConfigOf(g: DagrGolden) = FloatArray(7).also {
        val size = g.manifest.getJSONArray("voxel_size")
        val whInv = g.manifest.getJSONArray("wh_inv")
        for (d in 0 until 4) it[d] = size.getDouble(d).toFloat()
        it[4] = whInv.getDouble(0).toFloat()
        it[5] = whInv.getDouble(1).toFloat()
        it[6] = g.manifest.getDouble("max_value").toFloat()
    }

    /** One official bundle, end to end. */
    private fun checkOfficialBundle(name: String, splineInputChannels: Int? = null) {
        val g = bundleOrNull(name)
        assumeTrue("$name not present in test assets", g != null)
        val bundle = g!!
        assertFalse("$name should be an upstream bundle", bundle.manifest.getBoolean("sim_derived"))

        val n = bundle.shape("00_in_x")[0]
        val channels = bundle.shape("00_in_x")[1]
        val edgeCount = bundle.shape("00_in_edge")[1]
        val clusters = bundle.manifest.getInt("n_clusters")
        val outEdges = bundle.manifest.getInt("n_edges_out")

        // Pool input has its own allocation, so its width may exceed the preceding spline.
        assertTrue(
            "configure failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.configure(
                n, maxNeighbors, queueDepth, bundle.manifest.getInt("height"),
                bundle.manifest.getInt("width"), splineInputChannels ?: channels, 1, 5,
            ),
        )
        assertTrue(
            "configurePool failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.configurePool(
                n, clusters, channels, bundle.manifest.getInt("voxel_capacity"), outEdges,
            ),
        )

        val outX = FloatArray(clusters * channels)
        val outPos = FloatArray(clusters * 3)
        val outEdgeBuf = IntArray(2 * outEdges)
        val outAttr = FloatArray(3 * outEdges)
        val outInv = IntArray(n)
        val outCounts = IntArray(clusters)
        val summary = IntArray(3)
        assertTrue(
            "runPool failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.runPool(
                bundle.floats("00_in_x"), bundle.floats("00_in_pos"),
                bundle.ints("00_in_batch"), bundle.ints("00_in_edge"),
                intConfigOf(bundle, n, edgeCount, channels), floatConfigOf(bundle),
                outInv, outCounts, outX, outPos, outEdgeBuf, outAttr, summary,
            ),
        )
        assertEquals("$name cluster count", clusters, summary[0])
        assertEquals("$name pooled edge count", outEdges, summary[1])
        assertEquals("$name error flag", 0, summary[2])

        // Exact: the cluster assignment and the edge set decide the graph, so a tolerance
        // here would be meaningless -- an off-by-one cluster is not a small error.
        assertArrayEquals("$name inv", bundle.ints("02_inv"), outInv)
        assertArrayEquals("$name counts", bundle.ints("02_counts"), outCounts)
        assertArrayEquals("$name deduplicated edges", bundle.ints("04_edge_dedup"), outEdgeBuf)
        // scatter_max is order-independent and remains bit-exact.  pool4 uses a mean;
        // both its CUDA golden and the device member scatter have unspecified reduction
        // order, so a one-ULP-scale tolerance is the meaningful cross-GPU check.  The
        // measured mean-vs-max gap is ~4.95, far outside this bound.
        val featureTolerance =
            if (bundle.manifest.optString("aggr", "max") == "mean") 1e-6f else 0f
        assertArrayEquals(
            "$name pooled features", bundle.floats("07_x_max"), outX, featureTolerance,
        )

        val (posWorst, posAt) = DagrGolden.maxAbsDiff(outPos, bundle.floats("06_pos_round"))
        assertTrue("$name pooled pos $posWorst at $posAt", posWorst < 2e-6f)

        if (bundle.has("08_edge_attr")) {
            val refAttr = bundle.floats("08_edge_attr")
            // x and y come from the snapped positions and must be bit-exact; only t inherits
            // the mean's nondeterminism, scaled by 1/(2*max_value).
            for (i in 0 until outEdges) {
                assertEquals("$name attr x at $i", refAttr[3 * i], outAttr[3 * i], 0f)
                assertEquals("$name attr y at $i", refAttr[3 * i + 1], outAttr[3 * i + 1], 0f)
                assertEquals("$name attr t at $i", refAttr[3 * i + 2], outAttr[3 * i + 2], 2e-5f)
            }
        }
    }

    @Test
    fun pool1SmallMatchesOfficial() = checkOfficialBundle("golden_pool1_small")

    @Test
    fun poolInputCanBeWiderThanSplineInput() = checkOfficialBundle("golden_pool1_small", 1)

    @Test
    fun poolRejectsNodesBeyondItsOwnAllocation() {
        assertTrue(DagrGraphNative.configure(2, maxNeighbors, 1, 215, 320, 1, 1, 5))
        assertTrue(DagrGraphNative.configurePool(1, 1, 1, 8, 1))
        val config = intArrayOf(2, 1, 1, 1, 8, 1, 2, 4, 4, 0)
        val scales = floatArrayOf(.5f, .5f, 1f, 1f, 1f / 320, 1f / 215, .1f)
        assertFalse(DagrGraphNative.runPool(
            floatArrayOf(1f, 2f), floatArrayOf(.1f, .1f, 0f, .2f, .2f, 0f),
            IntArray(2), intArrayOf(0, 1), config, scales, null, null,
            FloatArray(1), FloatArray(3), IntArray(2), FloatArray(3), IntArray(3)))
        assertTrue(DagrGraphNative.lastError().contains("nodeCount"))
    }

    @Test
    fun pool2MatchesOfficial() = checkOfficialBundle("golden_pool2")

    @Test
    fun pool3MatchesOfficial() = checkOfficialBundle("golden_pool3")

    /**
     * pool4, the layer that averages instead of taking the max.
     *
     * net.py hardcodes aggr='mean' here while pool1..pool3 read args.pooling_aggr ('max' in
     * the shipped config). Running max on this layer is off by 4.95 on the measured window,
     * so this is not a tolerance question -- it is the one pooling layer a max-only port
     * gets wrong while every other test still passes.
     */
    @Test
    fun pool4UsesMeanNotMax() {
        val g = bundleOrNull("golden_pool4")
        assumeTrue("golden_pool4 not present", g != null)
        assertEquals("golden_pool4 must be the mean layer", "mean",
            g!!.manifest.getString("aggr"))
        checkOfficialBundle("golden_pool4")
    }

    /**
     * The full window: 114,696 nodes pooled to 1,753 clusters over the graph the device built
     * itself, with 827 members in the largest cluster and a 377 KiB dedup bitmap.
     *
     * This is the only configuration whose timing belongs in a cost profile, and the only one
     * that exercises the resident-graph path -- the assembled network never hands pooling a
     * host-side edge list.
     */
    @Test
    fun poolAtFullWindowScale() {
        val block = bundleOrNull("golden_block1")
        val expect = bundleOrNull("golden_pool1_scale")
        assumeTrue("golden_block1 not present", block != null)
        assumeTrue("golden_pool1_scale not present", expect != null)
        val g = block!!
        val e = expect!!

        val n = g.shape("00_x_in")[0]
        val channels = g.shape("00_x_in")[1]
        val w = g.manifest.getInt("width")
        val h = g.manifest.getInt("height")
        val clusters = e.manifest.getInt("n_clusters")
        val outEdges = e.manifest.getInt("n_edges_out")
        assertEquals("scale bundle channel count", channels, e.manifest.getInt("channels"))

        assertTrue(DagrGraphNative.configure(n, maxNeighbors, queueDepth, h, w, channels, 1, 5))
        assertTrue(
            "configurePool failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.configurePool(
                n, clusters, channels, e.manifest.getInt("voxel_capacity"), outEdges,
            ),
        )

        val pos = g.floats("00_pos")
        val posInt = IntArray(n * 3)
        for (i in 0 until n) {
            posInt[3 * i] = (pos[3 * i] * w + 1e-3f).toInt()
            posInt[3 * i + 1] = (pos[3 * i + 1] * h + 1e-3f).toInt()
            posInt[3 * i + 2] =
                (pos[3 * i + 2] * g.manifest.optInt("time_window", 1_000_000) + 1e-3f).toInt()
        }
        assertTrue(
            "buildGraph failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.buildGraph(posInt, n, radiusInt, deltaTus),
        )

        val outX = FloatArray(clusters * channels)
        val outPos = FloatArray(clusters * 3)
        val outEdgeBuf = IntArray(2 * outEdges)
        val outAttr = FloatArray(3 * outEdges)
        val outCounts = IntArray(clusters)
        val summary = IntArray(3)
        val intConfig = intConfigOf(e, n, 0, channels).also {
            it[1] = 0                                   // resident graph: strides come from
            it[2] = 0                                   // the engine, not from here
        }
        assertTrue(
            "runPool failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.runPool(
                g.floats("00_x_in"), pos, IntArray(n), null, intConfig, floatConfigOf(e),
                null, outCounts, outX, outPos, outEdgeBuf, outAttr, summary,
            ),
        )
        assertEquals("cluster count", clusters, summary[0])
        assertEquals("pooled edge count", outEdges, summary[1])
        assertEquals("error flag", 0, summary[2])
        assertArrayEquals("counts", e.ints("02_counts"), outCounts)
        // The device's CSR lists a destination's edges in its own order, but the bitmap
        // dedup is order-independent, so the emitted list must still equal the official one
        // element for element -- both are sorted by (src, dst).
        assertArrayEquals("deduplicated edges", e.ints("04_edge_dedup"), outEdgeBuf)
        assertArrayEquals("scatter_max", e.floats("07_x_max"), outX, 0f)
        val (posWorst, posAt) = DagrGolden.maxAbsDiff(outPos, e.floats("06_pos_round"))
        assertTrue("pooled pos $posWorst at $posAt", posWorst < 2e-6f)
        val refAttr = e.floats("08_edge_attr")
        for (i in 0 until outEdges) {
            assertEquals("attr x at $i", refAttr[3 * i], outAttr[3 * i], 0f)
            assertEquals("attr y at $i", refAttr[3 * i + 1], outAttr[3 * i + 1], 0f)
            assertEquals("attr t at $i", refAttr[3 * i + 2], outAttr[3 * i + 2], 2e-5f)
        }

        val timing = LongArray(DagrGraphNative.TIMING_COUNT)
        repeat(3) {
            DagrGraphNative.buildGraph(posInt, n, radiusInt, deltaTus)
            DagrGraphNative.runPool(
                g.floats("00_x_in"), pos, IntArray(n), null, intConfig, floatConfigOf(e),
                null, outCounts, outX, outPos, outEdgeBuf, outAttr, summary,
            )
        }
        val samples = 10
        val poolOuter = LongArray(samples)
        val poolGpu = LongArray(samples)
        val xIn = g.floats("00_x_in")
        val batch = IntArray(n)
        val fcfg = floatConfigOf(e)
        repeat(samples) { sample ->
            val start = System.nanoTime()
            assertTrue(
                DagrGraphNative.runPool(
                    xIn, pos, batch, null, intConfig, fcfg, null, outCounts, outX, outPos,
                    outEdgeBuf, outAttr, summary,
                ),
            )
            poolOuter[sample] = System.nanoTime() - start
            assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_POOL, timing))
            poolGpu[sample] = timing[3]
        }
        println(
            "DAGR_POOL_TIMING_JSON " +
                "{\"nodes\":$n,\"clusters\":$clusters,\"edgesOut\":$outEdges," +
                "\"channels\":$channels,\"warmup\":3,\"samples\":$samples," +
                "\"poolGpuNs\":${poolGpu.contentToString()}," +
                "\"poolOuterNs\":${poolOuter.contentToString()}}"
        )
    }

    /**
     * The occupancy table must be sized by the positions' own bound, not by
     * prod(num_voxels) -- pooled t reaches exactly 1.0 while `end` is 0.9999999, so raw
     * voxel ids run past prod (612 against 560 at pool2). This asserts the shader REPORTS
     * that rather than writing out of bounds, so the trap stays caught if someone later
     * "simplifies" the capacity back to the obvious formula.
     */
    @Test
    fun undersizedVoxelCapacityIsRejected() {
        val g = bundleOrNull("golden_pool2")
        assumeTrue("golden_pool2 not present", g != null)
        val bundle = g!!
        val n = bundle.shape("00_in_x")[0]
        val channels = bundle.shape("00_in_x")[1]
        val edgeCount = bundle.shape("00_in_edge")[1]
        val clusters = bundle.manifest.getInt("n_clusters")
        val outEdges = bundle.manifest.getInt("n_edges_out")
        assertTrue(
            DagrGraphNative.configure(
                n, maxNeighbors, queueDepth, bundle.manifest.getInt("height"),
                bundle.manifest.getInt("width"), channels, 1, 5,
            ),
        )
        assertTrue(
            DagrGraphNative.configurePool(
                n, clusters, channels, bundle.manifest.getInt("voxel_capacity"), outEdges,
            ),
        )
        val strides = bundle.manifest.getJSONArray("strides")
        val size = bundle.manifest.getJSONArray("voxel_size")
        // prod(num_voxels): the tempting, wrong capacity.
        var prod = 1
        for (d in 0 until 4) {
            val num = Math.floor(0.9999999 / size.getDouble(d)).toInt() + 1
            prod *= num
        }
        val intConfig = intConfigOf(bundle, n, edgeCount, channels).also { it[4] = prod }
        assertTrue("prod should be below the real capacity",
            prod < bundle.manifest.getInt("voxel_capacity"))
        assertEquals("stride sanity", 1, strides.getInt(0))

        val ok = DagrGraphNative.runPool(
            bundle.floats("00_in_x"), bundle.floats("00_in_pos"), bundle.ints("00_in_batch"),
            bundle.ints("00_in_edge"), intConfig, floatConfigOf(bundle), null, null,
            FloatArray(clusters * channels), FloatArray(clusters * 3), IntArray(2 * outEdges),
            FloatArray(3 * outEdges), IntArray(3),
        )
        assertFalse("undersized capacity should have been rejected", ok)
        assertTrue(
            "error should name the capacity: ${DagrGraphNative.lastError()}",
            DagrGraphNative.lastError().contains("capacity"),
        )
    }
}
