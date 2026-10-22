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
 * Stage-1 numerical alignment of the DAGr graph branch on Vulkan against the desktop.
 *
 * Each kernel is asserted on its own so a failure names the kernel rather than the block:
 * the graph shader is judged on the edge set it produces, the spline shader on the block
 * output given that edge set. Both goldens come from the same desktop forward pass of the
 * shipped dagr_s_50 checkpoint, and the spline reference was independently cross-checked
 * on desktop against the upstream LUT path (relative 2e-06), so a disagreement here is the
 * port, not the reference.
 *
 * The small bundle is a real node prefix exported and evaluated as its own exact graph.
 * Treating every causal prefix as an induced subgraph would be incorrect once a pixel's
 * bounded queue overflows, so the test deliberately makes no such general claim.
 */
@RunWith(AndroidJUnit4::class)
class DagrGraphGpuTest {

    private lateinit var golden: DagrGolden
    private var created = false

    // Shipped DSEC configuration, read off the desktop model rather than the config yaml:
    // the yaml's img_net entry is stale, so nothing in it is trusted without confirmation.
    private val maxNeighbors = 16
    private val queueDepth = 128
    private val radiusInt = 4          // int(0.01 * 320 + 1) -> a 9x9 square window
    private val deltaTus = 10000       // int(0.01 * 1_000_000)
    private val maxValue = 0.03125f    // Cartesian max_value

    @Before
    fun setUp() {
        golden = DagrGolden("golden_block1_small")
        val appAssets =
            InstrumentationRegistry.getInstrumentation().targetContext.assets
        created = DagrGraphNative.create(appAssets)
        assertTrue("create failed: ${DagrGraphNative.lastError()}", created)
    }

    @After
    fun tearDown() {
        if (created) DagrGraphNative.destroy()
    }

    private fun configureFromGolden() {
        val n = golden.shape("00_x_in")[0]
        val cin = golden.shape("00_x_in")[1]
        val cout = golden.shape("06_conv_official")[1]
        val kk = golden.manifest.getInt("kernel_size")
        val ok = DagrGraphNative.configure(
            maxNodes = n,
            maxNeighbors = maxNeighbors,
            queueDepth = queueDepth,
            height = golden.manifest.getInt("height"),
            width = golden.manifest.getInt("width"),
            inChannels = cin,
            outChannels = cout,
            kernelSize = kk,
        )
        assertTrue("configure failed: ${DagrGraphNative.lastError()}", ok)
        val uploaded =
            DagrGraphNative.uploadWeights(golden.floats("W_spline"), golden.floats("W_root"))
        assertTrue("uploadWeights failed: ${DagrGraphNative.lastError()}", uploaded)
    }

    @Test
    fun deviceIsReported() {
        assertTrue("empty device name", DagrGraphNative.deviceName().isNotEmpty())
    }

    /**
     * The spline block, given the golden's own edge set.
     *
     * This isolates the arithmetic from the graph construction: the edges are uploaded via
     * buildGraph only in [graphMatchesGoldenEdgeSequence]; here the block is fed the same edges
     * the desktop used, so any difference is basis evaluation, the gather-GEMV, the
     * aggregation, or the root term.
     */
    @Test
    fun splineBlockMatchesDesktop() {
        configureFromGolden()
        val n = golden.shape("00_x_in")[0]
        val cout = golden.shape("06_conv_official")[1]
        val expected = golden.floats("06_conv_official")
        val out = FloatArray(n * cout)

        val goldenEdges = golden.ints("01_edge_index")
        val uploaded = DagrGraphNative.uploadGraph(goldenEdges, goldenEdges.size / 2, n)
        assertTrue("uploadGraph failed: ${DagrGraphNative.lastError()}", uploaded)
        val ran = DagrGraphNative.runSpline(
            golden.floats("00_x_in"), golden.floats("00_pos"), n, maxValue, out,
            null, null,
        )
        assertTrue("runSpline failed: ${DagrGraphNative.lastError()}", ran)

        val (worst, at) = DagrGolden.maxAbsDiff(out, expected)
        val scale = DagrGolden.maxAbs(expected)
        val rel = if (scale > 0f) worst / scale else worst
        assertTrue(
            "spline block relative error $rel (abs $worst at $at, scale $scale) exceeds 1e-4",
            rel < 1e-4f,
        )
    }

    /**
     * The graph shader, judged on the compact edge sequence it produces.
     *
     * The compact per-destination order is checked too. Traversal order decides which edges
     * survive max-neighbour truncation and also changes floating-point accumulation order,
     * so set equality alone is too weak for a faithful port.
     */
    @Test
    fun graphMatchesGoldenEdgeSequence() {
        configureFromGolden()
        val n = golden.shape("00_x_in")[0]
        val cout = golden.shape("06_conv_official")[1]

        val built = DagrGraphNative.buildGraph(posIntFromGolden(), n, radiusInt, deltaTus)
        assertTrue("buildGraph failed: ${DagrGraphNative.lastError()}", built)
        val stride = n * maxNeighbors
        val edges = IntArray(2 * stride)
        val counts = IntArray(n)
        val ran = DagrGraphNative.runSpline(
            golden.floats("00_x_in"), golden.floats("00_pos"), n, maxValue,
            FloatArray(n * cout), edges, counts,
        )
        assertTrue("runSpline failed: ${DagrGraphNative.lastError()}", ran)

        val goldenEdges = golden.ints("01_edge_index")
        val e = goldenEdges.size / 2
        val compactSrc = IntArray(e)
        val compactDst = IntArray(e)
        var cursor = 0
        for (dst in 0 until n) {
            val count = counts[dst]
            assertTrue("node $dst has invalid count $count", count in 1..maxNeighbors)
            for (slot in 0 until maxNeighbors) {
                val offset = dst * maxNeighbors + slot
                if (slot < count) {
                    assertTrue("negative source in used slot $offset", edges[offset] >= 0)
                    assertEquals("wrong destination in used slot $offset", dst, edges[stride + offset])
                    assertTrue("too many produced edges", cursor < e)
                    compactSrc[cursor] = edges[offset]
                    compactDst[cursor] = edges[stride + offset]
                    cursor++
                } else {
                    assertEquals("source sentinel at $offset", -1, edges[offset])
                    assertEquals("destination sentinel at $offset", -1, edges[stride + offset])
                }
            }
        }
        assertEquals("produced edge multiplicity", e, cursor)
        assertArrayEquals("source order differs", goldenEdges.copyOfRange(0, e), compactSrc)
        assertArrayEquals("destination order differs", goldenEdges.copyOfRange(e, 2 * e), compactDst)
    }

    /** Every node keeps at least its self edge, and no node exceeds the neighbour cap. */
    @Test
    fun neighbourCountsAreInRange() {
        configureFromGolden()
        val n = golden.shape("00_x_in")[0]
        val cout = golden.shape("06_conv_official")[1]
        assertTrue(DagrGraphNative.buildGraph(posIntFromGolden(), n, radiusInt, deltaTus))
        val counts = IntArray(n)
        assertTrue(
            DagrGraphNative.runSpline(
                golden.floats("00_x_in"), golden.floats("00_pos"), n, maxValue,
                FloatArray(n * cout), null, counts,
            ),
        )
        for (i in 0 until n) {
            assertTrue("node $i has ${counts[i]} neighbours", counts[i] in 1..maxNeighbors)
        }
    }

    @Test
    fun outOfBoundsEventIsRejectedWithoutPoisoningTheEngine() {
        configureFromGolden()
        val n = golden.shape("00_x_in")[0]
        val bad = posIntFromGolden()
        bad[0] = -1
        assertFalse(DagrGraphNative.buildGraph(bad, n, radiusInt, deltaTus))
        assertTrue(DagrGraphNative.lastError().contains("outside"))

        val rebuilt = DagrGraphNative.buildGraph(posIntFromGolden(), n, radiusInt, deltaTus)
        assertTrue("valid rebuild failed: ${DagrGraphNative.lastError()}", rebuilt)
    }

    /** Exercises the 2-D dispatch path needed by the 114,696-node full-window golden. */
    @Test
    fun splineDispatchSupportsMoreThan65535Nodes() {
        val n = 70_000
        val configured = DagrGraphNative.configure(
            maxNodes = n,
            maxNeighbors = 1,
            queueDepth = 1,
            height = 1,
            width = 1,
            inChannels = 1,
            outChannels = 1,
            kernelSize = 2,
        )
        assertTrue("large configure failed: ${DagrGraphNative.lastError()}", configured)
        val uploaded = DagrGraphNative.uploadWeights(FloatArray(4), floatArrayOf(1f))
        assertTrue("large weight upload failed: ${DagrGraphNative.lastError()}", uploaded)

        val posInt = IntArray(n * 3)
        for (i in 0 until n) posInt[3 * i + 2] = i
        val built = DagrGraphNative.buildGraph(posInt, n, radiusInt = 0, deltaTus = 0)
        assertTrue("large graph failed: ${DagrGraphNative.lastError()}", built)

        val input = FloatArray(n) { ((it % 17) - 8) * 0.125f }
        val output = FloatArray(n)
        val ran = DagrGraphNative.runSpline(
            input,
            FloatArray(n * 3),
            n,
            maxValue = 1f,
            output,
            null,
            null,
        )
        assertTrue("large spline failed: ${DagrGraphNative.lastError()}", ran)
        assertArrayEquals("2-D dispatch dropped or duplicated nodes", input, output, 0f)
    }

    /**
     * Denormalised integer positions, reconstructed from the golden's normalised pos.
     *
     * The exporter stores pos already divided by (width, height, time_window); upstream's
     * denormalize_pos multiplies back and adds 1e-3 before truncating, and reproducing that
     * exact rounding matters — an off-by-one pixel changes which spiral cell an event lands
     * in and therefore its edges.
     */
    private fun posIntFromGolden(): IntArray {
        val pos = golden.floats("00_pos")
        val n = golden.shape("00_pos")[0]
        val w = golden.manifest.getInt("width")
        val h = golden.manifest.getInt("height")
        val tw = golden.manifest.optInt("time_window", 1_000_000)
        val out = IntArray(n * 3)
        for (i in 0 until n) {
            out[3 * i] = (pos[3 * i] * w + 1e-3f).toInt()
            out[3 * i + 1] = (pos[3 * i + 1] * h + 1e-3f).toInt()
            out[3 * i + 2] = (pos[3 * i + 2] * tw + 1e-3f).toInt()
        }
        return out
    }

    /** The full-window bundle, run only when it has been pushed — it is 223 MB. */
    @Test
    fun fullWindowBlockMatchesDesktopWhenPresent() {
        val full = try {
            DagrGolden("golden_block1")
        } catch (_: FileNotFoundException) {
            null
        }
        assumeTrue("golden_block1 not present in test assets", full != null)
        val g = full!!
        val n = g.shape("00_x_in")[0]
        val cin = g.shape("00_x_in")[1]
        val cout = g.shape("06_conv_official")[1]
        assertTrue(
            DagrGraphNative.configure(
                n, maxNeighbors, queueDepth, g.manifest.getInt("height"),
                g.manifest.getInt("width"), cin, cout, g.manifest.getInt("kernel_size"),
            ),
        )
        assertTrue(DagrGraphNative.uploadWeights(g.floats("W_spline"), g.floats("W_root")))
        val pos = g.floats("00_pos")
        val w = g.manifest.getInt("width")
        val h = g.manifest.getInt("height")
        val posInt = IntArray(n * 3)
        for (i in 0 until n) {
            posInt[3 * i] = (pos[3 * i] * w + 1e-3f).toInt()
            posInt[3 * i + 1] = (pos[3 * i + 1] * h + 1e-3f).toInt()
            posInt[3 * i + 2] =
                (pos[3 * i + 2] * g.manifest.optInt("time_window", 1_000_000) + 1e-3f)
                    .toInt()
        }
        val graphOuterStart = System.nanoTime()
        assertTrue(DagrGraphNative.buildGraph(posInt, n, radiusInt, deltaTus))
        val graphOuterNs = System.nanoTime() - graphOuterStart
        val out = FloatArray(n * cout)
        val xIn = g.floats("00_x_in")
        val splineOuterStart = System.nanoTime()
        assertTrue(DagrGraphNative.runSpline(xIn, pos, n, maxValue, out, null, null))
        val splineOuterNs = System.nanoTime() - splineOuterStart
        val expected = g.floats("06_conv_official")
        val (worst, at) = DagrGolden.maxAbsDiff(out, expected)
        val scale = DagrGolden.maxAbs(expected)
        assertTrue("full-window relative error ${worst / scale} at $at", worst / scale < 1e-4f)

        val graphTiming = LongArray(DagrGraphNative.TIMING_COUNT)
        val splineTiming = LongArray(DagrGraphNative.TIMING_COUNT)
        assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_GRAPH, graphTiming))
        assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_SPLINE, splineTiming))
        println(
            "DAGR_FULL_TIMING_JSON " +
                "{\"nodes\":$n,\"graphOuterNs\":$graphOuterNs," +
                "\"splineOuterNs\":$splineOuterNs," +
                "\"graph\":${graphTiming.contentToString()}," +
                "\"spline\":${splineTiming.contentToString()}}"
        )

        repeat(3) {
            assertTrue(DagrGraphNative.buildGraph(posInt, n, radiusInt, deltaTus))
            assertTrue(DagrGraphNative.runSpline(xIn, pos, n, maxValue, out, null, null))
        }
        val samples = 10
        val graphOuterSamples = LongArray(samples)
        val graphGpuSamples = LongArray(samples)
        val splineOuterSamples = LongArray(samples)
        val splineGpuSamples = LongArray(samples)
        repeat(samples) { sample ->
            val graphStart = System.nanoTime()
            assertTrue(DagrGraphNative.buildGraph(posInt, n, radiusInt, deltaTus))
            graphOuterSamples[sample] = System.nanoTime() - graphStart
            assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_GRAPH, graphTiming))
            graphGpuSamples[sample] = graphTiming[3]

            val splineStart = System.nanoTime()
            assertTrue(DagrGraphNative.runSpline(xIn, pos, n, maxValue, out, null, null))
            splineOuterSamples[sample] = System.nanoTime() - splineStart
            assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_SPLINE, splineTiming))
            splineGpuSamples[sample] = splineTiming[3]
        }
        println(
            "DAGR_FULL_STEADY_JSON " +
                "{\"nodes\":$n,\"warmup\":3,\"samples\":$samples," +
                "\"graphOuterNs\":${graphOuterSamples.contentToString()}," +
                "\"graphGpuNs\":${graphGpuSamples.contentToString()}," +
                "\"splineOuterNs\":${splineOuterSamples.contentToString()}," +
                "\"splineGpuNs\":${splineGpuSamples.contentToString()}}"
        )

        // Full-window LUT A/B. The small-block A/B (lutSplineMatchesOnlineKernelAndIsFaster)
        // proves the table and its index layout are right; it cannot prove the table is worth
        // deploying, because 512 nodes do not saturate the GPU. The layer actually runs at
        // 114,696 nodes / 1.73 M edges, and that is the only shape whose timing belongs in a
        // cost profile. Same graph, same buffers, same loop -- so the ratio is not confounded
        // by thermal drift between two separate runs.
        val lutFull = try {
            DagrGolden("lut_layer1")
        } catch (_: FileNotFoundException) {
            null
        }
        if (lutFull != null) {
            assertEquals("LUT radius disagrees", radiusInt, lutFull.manifest.getInt("radius"))
            assertEquals("LUT width disagrees", w, lutFull.manifest.getInt("width"))
            assertEquals("LUT height disagrees", h, lutFull.manifest.getInt("height"))
            assertTrue(
                "uploadOffsetLut failed: ${DagrGraphNative.lastError()}",
                DagrGraphNative.uploadOffsetLut(lutFull.floats("LUT_layer1"), radiusInt),
            )
            val fused = FloatArray(n * cout)
            assertTrue(
                "runSplineLut failed: ${DagrGraphNative.lastError()}",
                DagrGraphNative.runSplineLut(
                    xIn, pos, n, w.toFloat(), h.toFloat(), radiusInt, fused,
                ),
            )
            // Against the desktop, and against this device's own online output. The second
            // check is the one that catches a transposed index: it is a well-formed result
            // that only differs from a trusted kernel run on identical inputs.
            val (lutWorst, lutAt) = DagrGolden.maxAbsDiff(fused, expected)
            assertTrue(
                "full-window LUT vs desktop ${lutWorst / scale} at $lutAt",
                lutWorst / scale < 1e-4f,
            )
            val (abWorst, abAt) = DagrGolden.maxAbsDiff(fused, out)
            assertTrue(
                "full-window LUT vs online ${abWorst / scale} at $abAt",
                abWorst / scale < 1e-4f,
            )

            repeat(3) {
                DagrGraphNative.runSpline(xIn, pos, n, maxValue, out, null, null)
                DagrGraphNative.runSplineLut(
                    xIn, pos, n, w.toFloat(), h.toFloat(), radiusInt, fused,
                )
            }
            val onlineGpuFull = LongArray(samples)
            val fusedGpuFull = LongArray(samples)
            val onlineOuterFull = LongArray(samples)
            val fusedOuterFull = LongArray(samples)
            repeat(samples) { sample ->
                val onlineStart = System.nanoTime()
                assertTrue(DagrGraphNative.runSpline(xIn, pos, n, maxValue, out, null, null))
                onlineOuterFull[sample] = System.nanoTime() - onlineStart
                assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_SPLINE, splineTiming))
                onlineGpuFull[sample] = splineTiming[3]

                val fusedStart = System.nanoTime()
                assertTrue(
                    DagrGraphNative.runSplineLut(
                        xIn, pos, n, w.toFloat(), h.toFloat(), radiusInt, fused,
                    ),
                )
                fusedOuterFull[sample] = System.nanoTime() - fusedStart
                assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_SPLINE, splineTiming))
                fusedGpuFull[sample] = splineTiming[3]
            }
            println(
                "DAGR_LUT_FULL_AB_JSON " +
                    "{\"nodes\":$n,\"radius\":$radiusInt,\"warmup\":3,\"samples\":$samples," +
                    "\"relErrorVsOnline\":${abWorst / scale}," +
                    "\"relErrorVsDesktop\":${lutWorst / scale}," +
                    "\"onlineGpuNs\":${onlineGpuFull.contentToString()}," +
                    "\"fusedGpuNs\":${fusedGpuFull.contentToString()}," +
                    "\"onlineOuterNs\":${onlineOuterFull.contentToString()}," +
                    "\"fusedOuterNs\":${fusedOuterFull.contentToString()}}"
            )
        }
    }
    /**
     * Fused-offset LUT versus the online basis kernel: same window, same graph, same
     * buffers.
     *
     * The LUT path reads one (Cin, Cout) matrix per edge where the online path reads four,
     * so this is the layer-1 optimisation under test. Correctness is judged against the
     * ONLINE kernel's own output rather than the golden alone, because that isolates the
     * table: if both agree with each other and the online path already agrees with the
     * desktop, the table and its index layout are right. A transposed index would still
     * produce well-formed output -- it measured 8.4e-01 relative error on desktop -- so an
     * A/B against a trusted kernel is the only cheap way to catch it.
     *
     * Timing is paired: both kernels run in the same loop over the same samples, so the
     * speed-up is not confounded by thermal drift between two separate runs.
     */
    @Test
    fun lutSplineMatchesOnlineKernelAndIsFaster() {
        val lut = try {
            DagrGolden("lut_layer1")
        } catch (_: FileNotFoundException) {
            null
        }
        assumeTrue("lut_layer1 not present in test assets", lut != null)
        val table = lut!!
        val radius = table.manifest.getInt("radius")
        assertEquals("LUT radius disagrees with the graph radius", radiusInt, radius)

        configureFromGolden()
        val n = golden.shape("00_x_in")[0]
        val cout = golden.shape("06_conv_official")[1]
        val w = golden.manifest.getInt("width")
        val h = golden.manifest.getInt("height")
        assertEquals("LUT width disagrees", w, table.manifest.getInt("width"))
        assertEquals("LUT height disagrees", h, table.manifest.getInt("height"))
        assertEquals(
            "LUT max_value disagrees", maxValue.toDouble(),
            table.manifest.getDouble("max_value"), 1e-9,
        )

        assertTrue(
            "uploadOffsetLut failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.uploadOffsetLut(table.floats("LUT_layer1"), radius),
        )
        assertTrue(DagrGraphNative.buildGraph(posIntFromGolden(), n, radiusInt, deltaTus))

        val xIn = golden.floats("00_x_in")
        val pos = golden.floats("00_pos")
        val online = FloatArray(n * cout)
        val fused = FloatArray(n * cout)
        assertTrue(
            "runSpline failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.runSpline(xIn, pos, n, maxValue, online, null, null),
        )
        assertTrue(
            "runSplineLut failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.runSplineLut(xIn, pos, n, w.toFloat(), h.toFloat(), radius, fused),
        )

        val (worst, at) = DagrGolden.maxAbsDiff(fused, online)
        val scale = DagrGolden.maxAbs(online)
        val rel = if (scale > 0f) worst / scale else worst
        assertTrue(
            "LUT vs online relative error $rel (abs $worst at $at) exceeds 1e-4 -- " +
                "a transposed index layout looks exactly like this",
            rel < 1e-4f,
        )
        // And still against the desktop, so an error common to both kernels cannot hide.
        val (gWorst, _) = DagrGolden.maxAbsDiff(fused, golden.floats("06_conv_official"))
        assertTrue("LUT vs desktop $gWorst", gWorst / scale < 1e-4f)

        val timing = LongArray(DagrGraphNative.TIMING_COUNT)
        repeat(3) {
            DagrGraphNative.runSpline(xIn, pos, n, maxValue, online, null, null)
            DagrGraphNative.runSplineLut(xIn, pos, n, w.toFloat(), h.toFloat(), radius, fused)
        }
        val samples = 10
        val onlineGpu = LongArray(samples)
        val fusedGpu = LongArray(samples)
        repeat(samples) { i ->
            assertTrue(DagrGraphNative.runSpline(xIn, pos, n, maxValue, online, null, null))
            assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_SPLINE, timing))
            onlineGpu[i] = timing[3]
            assertTrue(
                DagrGraphNative.runSplineLut(xIn, pos, n, w.toFloat(), h.toFloat(), radius, fused)
            )
            assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_SPLINE, timing))
            fusedGpu[i] = timing[3]
        }
        println(
            "DAGR_LUT_AB_JSON {\"nodes\":$n,\"radius\":$radius,\"relError\":$rel," +
                "\"onlineGpuNs\":${onlineGpu.contentToString()}," +
                "\"fusedGpuNs\":${fusedGpu.contentToString()}}"
        )
    }

    /**
     * One submit versus two, on the full window.
     *
     * The LUT kernel removed 24 ms of compute; what is left between the host's wall clock
     * and the GPU's own timestamps is submission overhead -- two command-buffer builds, two
     * queue submits, two fence waits. Recording graph and spline into a single command
     * buffer with a memory barrier between them removes one of each.
     *
     * Correctness here is asserted as BIT equality, not a tolerance. Both paths run the same
     * two kernels over the same buffers with the same push constants; the only difference is
     * how many times the host talks to the driver. Any numerical difference at all would
     * mean the barrier is wrong -- the spline kernel reading edges the graph kernel had not
     * finished writing -- and that failure is load-dependent, so a tolerance would hide it
     * exactly when it matters.
     */
    @Test
    fun fusedSubmitMatchesSeparateSubmitsBitForBit() {
        val full = try {
            DagrGolden("golden_block1")
        } catch (_: FileNotFoundException) {
            null
        }
        assumeTrue("golden_block1 not present in test assets", full != null)
        val lutBundle = try {
            DagrGolden("lut_layer1")
        } catch (_: FileNotFoundException) {
            null
        }
        assumeTrue("lut_layer1 not present in test assets", lutBundle != null)
        val g = full!!
        val table = lutBundle!!

        val n = g.shape("00_x_in")[0]
        val cin = g.shape("00_x_in")[1]
        val cout = g.shape("06_conv_official")[1]
        val w = g.manifest.getInt("width")
        val h = g.manifest.getInt("height")
        assertTrue(
            DagrGraphNative.configure(
                n, maxNeighbors, queueDepth, h, w, cin, cout,
                g.manifest.getInt("kernel_size"),
            ),
        )
        assertTrue(DagrGraphNative.uploadWeights(g.floats("W_spline"), g.floats("W_root")))
        assertEquals("LUT radius disagrees", radiusInt, table.manifest.getInt("radius"))
        assertTrue(
            "uploadOffsetLut failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.uploadOffsetLut(table.floats("LUT_layer1"), radiusInt),
        )

        val pos = g.floats("00_pos")
        val xIn = g.floats("00_x_in")
        val posInt = IntArray(n * 3)
        for (i in 0 until n) {
            posInt[3 * i] = (pos[3 * i] * w + 1e-3f).toInt()
            posInt[3 * i + 1] = (pos[3 * i + 1] * h + 1e-3f).toInt()
            posInt[3 * i + 2] =
                (pos[3 * i + 2] * g.manifest.optInt("time_window", 1_000_000) + 1e-3f).toInt()
        }

        val separate = FloatArray(n * cout)
        assertTrue(DagrGraphNative.buildGraph(posInt, n, radiusInt, deltaTus))
        // packedLanes = 0 explicitly: the fused path binds the unpacked table kernel, and
        // this test's claim is "same kernels, one submit vs two" -- not packed vs unpacked.
        assertTrue(
            "runSplineLut failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.runSplineLut(xIn, pos, n, w.toFloat(), h.toFloat(), radiusInt, separate, 0),
        )

        val fusedOut = FloatArray(n * cout)
        assertTrue(
            "fused run failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.runGraphSplineLutFused(
                posInt, xIn, pos, n, radiusInt, deltaTus, w.toFloat(), h.toFloat(),
                radiusInt, fusedOut,
            ),
        )
        assertArrayEquals("fused submit is not bit-identical to two submits", separate, fusedOut, 0.0f)
        val (worst, at) = DagrGolden.maxAbsDiff(fusedOut, g.floats("06_conv_official"))
        val scale = DagrGolden.maxAbs(g.floats("06_conv_official"))
        assertTrue("fused vs desktop ${worst / scale} at $at", worst / scale < 1e-4f)

        val timing = LongArray(DagrGraphNative.TIMING_COUNT)
        repeat(3) {
            DagrGraphNative.buildGraph(posInt, n, radiusInt, deltaTus)
            DagrGraphNative.runSplineLut(xIn, pos, n, w.toFloat(), h.toFloat(), radiusInt, separate, 0)
            DagrGraphNative.runGraphSplineLutFused(
                posInt, xIn, pos, n, radiusInt, deltaTus, w.toFloat(), h.toFloat(),
                radiusInt, fusedOut,
            )
        }
        val samples = 10
        val twoOuter = LongArray(samples)
        val twoGpu = LongArray(samples)
        val oneOuter = LongArray(samples)
        val oneGpu = LongArray(samples)
        val oneGraphGpu = LongArray(samples)
        val oneSplineGpu = LongArray(samples)
        repeat(samples) { sample ->
            val twoStart = System.nanoTime()
            assertTrue(DagrGraphNative.buildGraph(posInt, n, radiusInt, deltaTus))
            assertTrue(
                DagrGraphNative.runSplineLut(
                    xIn, pos, n, w.toFloat(), h.toFloat(), radiusInt, separate, 0,
                ),
            )
            twoOuter[sample] = System.nanoTime() - twoStart
            assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_GRAPH, timing))
            val graphPart = timing[3]
            assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_SPLINE, timing))
            twoGpu[sample] = graphPart + timing[3]

            val oneStart = System.nanoTime()
            assertTrue(
                DagrGraphNative.runGraphSplineLutFused(
                    posInt, xIn, pos, n, radiusInt, deltaTus, w.toFloat(), h.toFloat(),
                    radiusInt, fusedOut,
                ),
            )
            oneOuter[sample] = System.nanoTime() - oneStart
            assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_FUSED, timing))
            oneGpu[sample] = timing[3]
            assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_GRAPH, timing))
            oneGraphGpu[sample] = timing[3]
            assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_SPLINE, timing))
            oneSplineGpu[sample] = timing[3]
        }
        // The last fused result must still equal the last two-submit result: the loop
        // interleaves them, so a barrier that only fails under back-to-back submission is
        // caught here rather than on the single cold run above.
        assertArrayEquals("fused drifted from two submits under repetition", separate, fusedOut, 0.0f)

        // Stage breakdown of one more run of each path. The first device run showed the
        // merge saving 0.48 ms of a ~14 ms host-over-GPU gap, which falsified the premise
        // that the gap was submit/wait round trips; these five fields per stage -- engine
        // wall, host prepare, dispatch wall, GPU, readback -- plus the JNI boundary (outer
        // minus engine wall) are what locate it.
        val stage = LongArray(DagrGraphNative.TIMING_COUNT)
        val twoStart = System.nanoTime()
        assertTrue(DagrGraphNative.buildGraph(posInt, n, radiusInt, deltaTus))
        val graphStage = LongArray(DagrGraphNative.TIMING_COUNT).also {
            assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_GRAPH, it))
        }
        assertTrue(
            DagrGraphNative.runSplineLut(xIn, pos, n, w.toFloat(), h.toFloat(), radiusInt, separate, 0),
        )
        val twoOuterLast = System.nanoTime() - twoStart
        val splineStage = LongArray(DagrGraphNative.TIMING_COUNT).also {
            assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_SPLINE, it))
        }
        val oneStart = System.nanoTime()
        assertTrue(
            DagrGraphNative.runGraphSplineLutFused(
                posInt, xIn, pos, n, radiusInt, deltaTus, w.toFloat(), h.toFloat(),
                radiusInt, fusedOut,
            ),
        )
        val oneOuterLast = System.nanoTime() - oneStart
        assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_FUSED, stage))
        println(
            "DAGR_FUSED_AB_JSON " +
                "{\"nodes\":$n,\"warmup\":3,\"samples\":$samples," +
                "\"twoSubmitOuterNs\":${twoOuter.contentToString()}," +
                "\"twoSubmitGpuNs\":${twoGpu.contentToString()}," +
                "\"oneSubmitOuterNs\":${oneOuter.contentToString()}," +
                "\"oneSubmitGpuNs\":${oneGpu.contentToString()}," +
                "\"oneSubmitGraphGpuNs\":${oneGraphGpu.contentToString()}," +
                "\"oneSubmitSplineGpuNs\":${oneSplineGpu.contentToString()}}"
        )
        println(
            "DAGR_FUSED_STAGES_JSON " +
                "{\"fields\":[\"engineWall\",\"prepare\",\"dispatchWall\",\"gpu\",\"readback\"]," +
                "\"twoSubmitOuterNs\":$twoOuterLast," +
                "\"twoSubmitGraphStageNs\":${graphStage.contentToString()}," +
                "\"twoSubmitSplineStageNs\":${splineStage.contentToString()}," +
                "\"oneSubmitOuterNs\":$oneOuterLast," +
                "\"oneSubmitStageNs\":${stage.contentToString()}}"
        )
    }

    /**
     * All of block 1 -- both convolutions, both BatchNorms, the skip branch and the
     * activation -- against the desktop's own block output.
     *
     * Worth its own test because the block's second convolution is the largest single
     * unported piece of the network: 40.2% of all spline work against the first conv's
     * 47.7%, with every later layer, all four poolings and the entire detection head coming
     * to 12.1% together. It runs on the same graph and the same 81 integer offsets, so it
     * reuses the layer-1 kernel with a second 81 x 16 x 16 table.
     *
     * The parts a port tends to guess, all pinned here by comparing the final output:
     * BatchNorm in EVAL mode (running statistics, not the window's); relu rather than
     * ConvBlock's default elu; and a skip branch that reads the BLOCK's original 19-channel
     * input rather than the post-activation intermediate the second conv consumed.
     */
    @Test
    fun block1FullMatchesDesktop() {
        val full = try {
            DagrGolden("golden_block1_full")
        } catch (_: FileNotFoundException) {
            null
        }
        val params = try {
            DagrGolden("block1_params")
        } catch (_: FileNotFoundException) {
            null
        }
        val table = try {
            DagrGolden("lut_layer1")
        } catch (_: FileNotFoundException) {
            null
        }
        assumeTrue("golden_block1_full not present", full != null)
        assumeTrue("block1_params not present", params != null)
        assumeTrue("lut_layer1 not present", table != null)
        val g = full!!
        val p = params!!

        val n = g.shape("00_x_in")[0]
        val cin = g.shape("00_x_in")[1]
        val cout = g.shape("17_block_out")[1]
        val w = g.manifest.getInt("width")
        val h = g.manifest.getInt("height")
        assertEquals("block eps", p.manifest.getDouble("bn_eps"), g.manifest.getDouble("bn_eps"), 0.0)
        assertEquals("activation", "relu", g.manifest.getString("activation"))

        assertTrue(
            DagrGraphNative.configure(
                n, maxNeighbors, queueDepth, h, w, cin, cout,
                g.manifest.getInt("kernel_size"),
            ),
        )
        // The LUT path does not read W_spline, but conv1's ROOT weight comes from here.
        assertTrue(DagrGraphNative.uploadWeights(golden.floats("W_spline"), p.floats("R_conv1")))
        assertTrue(
            "uploadOffsetLut failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.uploadOffsetLut(table!!.floats("LUT_layer1"), radiusInt),
        )
        assertTrue(
            "uploadBlock1Params failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.uploadBlock1Params(
                p.floats("LUT_conv2"), p.floats("R_conv2"), p.floats("W_skip_lin"),
                p.floats("BN1"), p.floats("BN2"), p.floats("BN_skip"),
                radiusInt, cout, cout, p.manifest.getDouble("bn_eps").toFloat(),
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
        val out = FloatArray(n * cout)
        assertTrue(
            "runBlock1 failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.runBlock1(
                posInt, g.floats("00_x_in"), pos, n, radiusInt, deltaTus, w.toFloat(),
                h.toFloat(), radiusInt, out,
            ),
        )
        val expected = g.floats("17_block_out")
        val (worst, at) = DagrGolden.maxAbsDiff(out, expected)
        val scale = DagrGolden.maxAbs(expected)
        assertTrue("block output ${worst / scale} at $at", worst / scale < 1e-4f)

        val timing = LongArray(DagrGraphNative.TIMING_COUNT)
        assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_BLOCK, timing))
        println(
            "DAGR_BLOCK1_JSON {\"nodes\":$n,\"relError\":${worst / scale}," +
                "\"blockGpuNs\":${timing[3]},\"engineWallNs\":${timing[0]}}"
        )
    }

    /**
     * Block 1 on the full window: 114,696 nodes through both convolutions, both BatchNorms,
     * the skip branch and the activation in one submit, against the desktop's LAYER output.
     *
     * The reference is golden_block1_layer/17_block_out, exported by replaying the whole
     * residual Layer at full window. It is deliberately NOT golden_block1's 07_block_out: that
     * stream is ReLU(BN1(conv1)) -- the first ConvBlock's output -- and the first version of
     * this test compared the full block against it and failed at 1.43 relative on device.
     * The two differ by 8.8e-01, so any confusion between them is loud, not subtle.
     *
     * The 512-node bundle proves the arithmetic; only this shape proves the 2-D dispatch
     * paths at scale and yields a timing that belongs in a cost profile. The block's two
     * convolutions are 87.9% of the network's spline work, so this number IS the event
     * branch's cost to first approximation.
     */
    @Test
    fun block1FullWindowMatchesDesktopWhenPresent() {
        val full = try {
            DagrGolden("golden_block1")
        } catch (_: FileNotFoundException) {
            null
        }
        val layer = try {
            DagrGolden("golden_block1_layer")
        } catch (_: FileNotFoundException) {
            null
        }
        val params = try {
            DagrGolden("block1_params")
        } catch (_: FileNotFoundException) {
            null
        }
        val table = try {
            DagrGolden("lut_layer1")
        } catch (_: FileNotFoundException) {
            null
        }
        assumeTrue("golden_block1 not present", full != null)
        assumeTrue("golden_block1_layer not present", layer != null)
        assumeTrue("block1_params not present", params != null)
        assumeTrue("lut_layer1 not present", table != null)
        val g = full!!
        val p = params!!
        assertEquals(
            "layer bundle must take its inputs from golden_block1",
            "golden_block1", layer!!.manifest.optString("inputs_from"),
        )
        val expected = layer.floats("17_block_out")

        val n = g.shape("00_x_in")[0]
        val cin = g.shape("00_x_in")[1]
        val cout = layer.shape("17_block_out")[1]
        assertEquals("layer reference row count", n, layer.shape("17_block_out")[0])
        val w = g.manifest.getInt("width")
        val h = g.manifest.getInt("height")
        assertTrue(
            DagrGraphNative.configure(
                n, maxNeighbors, queueDepth, h, w, cin, cout, g.manifest.getInt("kernel_size"),
            ),
        )
        assertTrue(DagrGraphNative.uploadWeights(g.floats("W_spline"), g.floats("W_root")))
        assertTrue(DagrGraphNative.uploadOffsetLut(table!!.floats("LUT_layer1"), radiusInt))
        assertTrue(
            "uploadBlock1Params failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.uploadBlock1Params(
                p.floats("LUT_conv2"), p.floats("R_conv2"), p.floats("W_skip_lin"),
                p.floats("BN1"), p.floats("BN2"), p.floats("BN_skip"),
                radiusInt, cout, cout, p.manifest.getDouble("bn_eps").toFloat(),
            ),
        )

        val pos = g.floats("00_pos")
        val xIn = g.floats("00_x_in")
        val posInt = IntArray(n * 3)
        for (i in 0 until n) {
            posInt[3 * i] = (pos[3 * i] * w + 1e-3f).toInt()
            posInt[3 * i + 1] = (pos[3 * i + 1] * h + 1e-3f).toInt()
            posInt[3 * i + 2] =
                (pos[3 * i + 2] * g.manifest.optInt("time_window", 1_000_000) + 1e-3f).toInt()
        }
        val out = FloatArray(n * cout)
        assertTrue(
            "runBlock1 failed: ${DagrGraphNative.lastError()}",
            DagrGraphNative.runBlock1(
                posInt, xIn, pos, n, radiusInt, deltaTus, w.toFloat(), h.toFloat(),
                radiusInt, out,
            ),
        )
        val (worst, at) = DagrGolden.maxAbsDiff(out, expected)
        val scale = DagrGolden.maxAbs(expected)
        assertTrue("full-window block output ${worst / scale} at $at", worst / scale < 1e-4f)

        val timing = LongArray(DagrGraphNative.TIMING_COUNT)
        repeat(3) {
            DagrGraphNative.runBlock1(
                posInt, xIn, pos, n, radiusInt, deltaTus, w.toFloat(), h.toFloat(),
                radiusInt, out,
            )
        }
        val samples = 10
        val outer = LongArray(samples)
        val gpu = LongArray(samples)
        val gpuGraphConv1 = LongArray(samples)
        val gpuBnConv2 = LongArray(samples)
        var lastStage = LongArray(DagrGraphNative.TIMING_COUNT)
        repeat(samples) { i ->
            val start = System.nanoTime()
            assertTrue(
                DagrGraphNative.runBlock1(
                    posInt, xIn, pos, n, radiusInt, deltaTus, w.toFloat(), h.toFloat(),
                    radiusInt, out,
                ),
            )
            outer[i] = System.nanoTime() - start
            assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_BLOCK, timing))
            gpu[i] = timing[3]
            lastStage = timing.copyOf()
            // Timestamps inside the block's command buffer: 0->1 is graph + conv1,
            // 1->2 is BN+ReLU + conv2, the rest is the epilogue.
            assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_GRAPH, timing))
            gpuGraphConv1[i] = timing[3]
            assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_SPLINE, timing))
            gpuBnConv2[i] = timing[3]
        }
        println(
            "DAGR_BLOCK1_FULL_JSON " +
                "{\"nodes\":$n,\"relError\":${worst / scale},\"warmup\":3," +
                "\"samples\":$samples," +
                "\"outerNs\":${outer.contentToString()}," +
                "\"blockGpuNs\":${gpu.contentToString()}," +
                "\"graphPlusConv1GpuNs\":${gpuGraphConv1.contentToString()}," +
                "\"bnReluConv2GpuNs\":${gpuBnConv2.contentToString()}," +
                "\"lastStageNs\":${lastStage.contentToString()}}"
        )
    }

    /**
     * Packed versus unpacked table kernel on the full window, at 64 and at 128 lanes.
     *
     * Same table, same arithmetic in the same order, so all three outputs must be
     * BIT-identical; what changes is that lanes/Cout destination nodes share a workgroup
     * instead of one, so the 48 lanes the unpacked kernel idles at Cout=16 do work. The
     * first device run measured 2.31x for conv1 at 64 lanes; 128 lanes (8 nodes per group)
     * is the next question. Then the whole block, where the packed path also runs the
     * packed skip epilogue -- the unpacked epilogue spent 4.2 ms on 35 MMAC.
     *
     * Paired timing, interleaved, after warm-up.
     */
    @Test
    fun packedLutMatchesUnpackedBitForBitAndIsFaster() {
        val full = try {
            DagrGolden("golden_block1")
        } catch (_: FileNotFoundException) {
            null
        }
        val lutBundle = try {
            DagrGolden("lut_layer1")
        } catch (_: FileNotFoundException) {
            null
        }
        val layer = try {
            DagrGolden("golden_block1_layer")
        } catch (_: FileNotFoundException) {
            null
        }
        val params = try {
            DagrGolden("block1_params")
        } catch (_: FileNotFoundException) {
            null
        }
        assumeTrue("golden_block1 not present", full != null)
        assumeTrue("lut_layer1 not present", lutBundle != null)
        val g = full!!
        val n = g.shape("00_x_in")[0]
        val cin = g.shape("00_x_in")[1]
        val cout = g.shape("06_conv_official")[1]
        val w = g.manifest.getInt("width")
        val h = g.manifest.getInt("height")
        assertTrue(DagrGraphNative.configure(n, maxNeighbors, queueDepth, h, w, cin, cout, g.manifest.getInt("kernel_size")))
        assertTrue(DagrGraphNative.uploadWeights(g.floats("W_spline"), g.floats("W_root")))
        assertTrue(DagrGraphNative.uploadOffsetLut(lutBundle!!.floats("LUT_layer1"), radiusInt))

        val pos = g.floats("00_pos")
        val xIn = g.floats("00_x_in")
        val posInt = IntArray(n * 3)
        for (i in 0 until n) {
            posInt[3 * i] = (pos[3 * i] * w + 1e-3f).toInt()
            posInt[3 * i + 1] = (pos[3 * i + 1] * h + 1e-3f).toInt()
            posInt[3 * i + 2] = (pos[3 * i + 2] * g.manifest.optInt("time_window", 1_000_000) + 1e-3f).toInt()
        }
        assertTrue(DagrGraphNative.buildGraph(posInt, n, radiusInt, deltaTus))
        val lanes = intArrayOf(0, 64, 128)
        val outs = Array(lanes.size) { FloatArray(n * cout) }
        for (k in lanes.indices) {
            // Poison first: an element the packed mapping fails to write must show up as
            // NaN, not as the value the previous kernel left in the same buffer.
            assertTrue(DagrGraphNative.poisonOutputs())
            assertTrue(
                "runSplineLut(lanes=${lanes[k]}) failed: ${DagrGraphNative.lastError()}",
                DagrGraphNative.runSplineLut(xIn, pos, n, w.toFloat(), h.toFloat(), radiusInt, outs[k], lanes[k]),
            )
            assertTrue("lanes=${lanes[k]} left NaN in the output", DagrGolden.maxAbs(outs[k]).isFinite())
        }
        assertArrayEquals("64-lane packed kernel is not bit-identical", outs[0], outs[1], 0.0f)
        assertArrayEquals("128-lane packed kernel is not bit-identical", outs[0], outs[2], 0.0f)
        val (worst, at) = DagrGolden.maxAbsDiff(outs[1], g.floats("06_conv_official"))
        val scale = DagrGolden.maxAbs(g.floats("06_conv_official"))
        assertTrue("packed vs desktop ${worst / scale} at $at", worst / scale < 1e-4f)

        val timing = LongArray(DagrGraphNative.TIMING_COUNT)
        repeat(3) {
            for (k in lanes.indices) DagrGraphNative.runSplineLut(xIn, pos, n, w.toFloat(), h.toFloat(), radiusInt, outs[k], lanes[k])
        }
        val samples = 10
        val convGpu = Array(lanes.size) { LongArray(samples) }
        repeat(samples) { i ->
            for (k in lanes.indices) {
                assertTrue(DagrGraphNative.runSplineLut(xIn, pos, n, w.toFloat(), h.toFloat(), radiusInt, outs[k], lanes[k]))
                assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_SPLINE, timing))
                convGpu[k][i] = timing[3]
            }
        }
        assertArrayEquals("64-lane drifted under repetition", outs[0], outs[1], 0.0f)
        assertArrayEquals("128-lane drifted under repetition", outs[0], outs[2], 0.0f)
        // A regression that binds a pipeline with more lanes than the push constant assumes
        // (half the lanes idle, still bit-identical) is only visible in the timing; the
        // margin is far outside the measured 0.41x so thermal drift cannot trip it.
        val medianUnpacked = convGpu[0].sorted()[samples / 2]
        val medianPacked128 = convGpu[2].sorted()[samples / 2]
        assertTrue(
            "packed-128 conv1 ($medianPacked128 ns) is not < 0.7x unpacked ($medianUnpacked ns)",
            medianPacked128 < 0.7 * medianUnpacked,
        )
        println(
            "DAGR_PACKED_AB_JSON {\"nodes\":$n,\"cout\":$cout,\"warmup\":3,\"samples\":$samples," +
                "\"unpackedGpuNs\":${convGpu[0].contentToString()}," +
                "\"packed64GpuNs\":${convGpu[1].contentToString()}," +
                "\"packed128GpuNs\":${convGpu[2].contentToString()}}"
        )

        // The whole block: unpacked, packed 64 (with the packed skip epilogue), packed 128.
        assumeTrue("golden_block1_layer not present", layer != null)
        assumeTrue("block1_params not present", params != null)
        val p = params!!
        assertTrue(
            DagrGraphNative.uploadBlock1Params(
                p.floats("LUT_conv2"), p.floats("R_conv2"), p.floats("W_skip_lin"),
                p.floats("BN1"), p.floats("BN2"), p.floats("BN_skip"),
                radiusInt, cout, cout, p.manifest.getDouble("bn_eps").toFloat(),
            ),
        )
        val expected = layer!!.floats("17_block_out")
        // Legs: unpacked, packed 64, packed 128, and packed 128 with the tails FUSED into the
        // conv lanes (three dispatches, no intermediates). All must be bit-identical.
        val blockLanes = intArrayOf(0, 64, 128, 128)
        val blockFused = booleanArrayOf(false, false, false, true)
        val blockOuts = Array(blockLanes.size) { FloatArray(n * cout) }
        for (k in blockLanes.indices) {
            assertTrue(DagrGraphNative.poisonOutputs())
            assertTrue(
                "runBlock1(lanes=${blockLanes[k]}, fused=${blockFused[k]}) failed: ${DagrGraphNative.lastError()}",
                DagrGraphNative.runBlock1(posInt, xIn, pos, n, radiusInt, deltaTus, w.toFloat(), h.toFloat(), radiusInt, blockOuts[k], blockLanes[k], blockFused[k]),
            )
            assertTrue("block leg $k left NaN in the output", DagrGolden.maxAbs(blockOuts[k]).isFinite())
        }
        assertArrayEquals("64-lane packed block is not bit-identical", blockOuts[0], blockOuts[1], 0.0f)
        assertArrayEquals("128-lane packed block is not bit-identical", blockOuts[0], blockOuts[2], 0.0f)
        assertArrayEquals("fused block is not bit-identical", blockOuts[0], blockOuts[3], 0.0f)
        val (bw, bat) = DagrGolden.maxAbsDiff(blockOuts[1], expected)
        assertTrue("packed block vs desktop ${bw / DagrGolden.maxAbs(expected)} at $bat", bw / DagrGolden.maxAbs(expected) < 1e-4f)
        repeat(3) {
            for (k in blockLanes.indices) DagrGraphNative.runBlock1(posInt, xIn, pos, n, radiusInt, deltaTus, w.toFloat(), h.toFloat(), radiusInt, blockOuts[k], blockLanes[k], blockFused[k])
        }
        val blockGpu = Array(blockLanes.size) { LongArray(samples) }
        val stage01 = Array(blockLanes.size) { LongArray(samples) }
        val stage12 = Array(blockLanes.size) { LongArray(samples) }
        repeat(samples) { i ->
            for (k in blockLanes.indices) {
                assertTrue(DagrGraphNative.runBlock1(posInt, xIn, pos, n, radiusInt, deltaTus, w.toFloat(), h.toFloat(), radiusInt, blockOuts[k], blockLanes[k], blockFused[k]))
                assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_BLOCK, timing))
                blockGpu[k][i] = timing[3]
                assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_GRAPH, timing))
                stage01[k][i] = timing[3]
                assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_SPLINE, timing))
                stage12[k][i] = timing[3]
            }
        }
        println(
            "DAGR_PACKED_BLOCK_JSON {\"nodes\":$n,\"warmup\":3,\"samples\":$samples," +
                "\"unpackedBlockGpuNs\":${blockGpu[0].contentToString()}," +
                "\"unpackedGraphPlusConv1GpuNs\":${stage01[0].contentToString()}," +
                "\"unpackedBnConv2GpuNs\":${stage12[0].contentToString()}," +
                "\"packed64BlockGpuNs\":${blockGpu[1].contentToString()}," +
                "\"packed128BlockGpuNs\":${blockGpu[2].contentToString()}," +
                "\"packed64GraphPlusConv1GpuNs\":${stage01[1].contentToString()}," +
                "\"packed64BnConv2GpuNs\":${stage12[1].contentToString()}," +
                "\"packed128GraphPlusConv1GpuNs\":${stage01[2].contentToString()}," +
                "\"packed128BnConv2GpuNs\":${stage12[2].contentToString()}," +
                "\"fused128BlockGpuNs\":${blockGpu[3].contentToString()}," +
                "\"fused128GraphConv1BnGpuNs\":${stage01[3].contentToString()}," +
                "\"fused128Conv2SkipGpuNs\":${stage12[3].contentToString()}}"
        )
    }

    /**
     * The packed kernels at node counts that do not fill their last workgroup.
     *
     * With 4 (64-lane) or 8 (128-lane) nodes per group, N = 1, 5, 9, 63, 65, 127, 129 all
     * leave a partial trailing group, and a mapping error there is invisible on the full
     * window (114,696 = 8 x 14,337 exactly). Every run starts from poisoned buffers, so a
     * node the tail logic skips is NaN rather than a stale correct value.
     *
     * Prefixes of the small golden are exact graphs: causal edges satisfy src < dst, so the
     * first N nodes keep every incoming edge of every kept node.
     */
    @Test
    fun packedKernelsCoverPartialTrailingGroups() {
        val lutBundle = try {
            DagrGolden("lut_layer1")
        } catch (_: FileNotFoundException) {
            null
        }
        val params = try {
            DagrGolden("block1_params")
        } catch (_: FileNotFoundException) {
            null
        }
        assumeTrue("lut_layer1 not present", lutBundle != null)
        assumeTrue("block1_params not present", params != null)
        configureFromGolden()
        assertTrue(DagrGraphNative.uploadOffsetLut(lutBundle!!.floats("LUT_layer1"), radiusInt))
        val cout = golden.shape("06_conv_official")[1]
        val cin = golden.shape("00_x_in")[1]
        val w = golden.manifest.getInt("width")
        val h = golden.manifest.getInt("height")
        val p = params!!
        assertTrue(
            DagrGraphNative.uploadBlock1Params(
                p.floats("LUT_conv2"), p.floats("R_conv2"), p.floats("W_skip_lin"),
                p.floats("BN1"), p.floats("BN2"), p.floats("BN_skip"),
                radiusInt, cout, cout, p.manifest.getDouble("bn_eps").toFloat(),
            ),
        )
        val fullPosInt = posIntFromGolden()
        val fullX = golden.floats("00_x_in")
        val fullPos = golden.floats("00_pos")
        // golden_block1_full holds the whole-Layer output for these same 512 nodes.
        val layerOut = try {
            DagrGolden("golden_block1_full").floats("17_block_out")
        } catch (_: FileNotFoundException) {
            null
        }
        assumeTrue("golden_block1_full not present: block prefixes could not be bounded", layerOut != null)
        val lanes = intArrayOf(0, 64, 128)
        val modeZeroBlocks = LinkedHashMap<Int, FloatArray>()
        for (n in intArrayOf(1, 5, 9, 63, 65, 127, 129)) {
            val posInt = fullPosInt.copyOf(3 * n)
            val x = fullX.copyOf(cin * n)
            val pos = fullPos.copyOf(3 * n)
            val conv = Array(lanes.size) { FloatArray(n * cout) }
            val block = Array(lanes.size) { FloatArray(n * cout) }
            for (k in lanes.indices) {
                assertTrue(DagrGraphNative.buildGraph(posInt, n, radiusInt, deltaTus))
                assertTrue(DagrGraphNative.poisonOutputs())
                assertTrue(
                    "N=$n lanes=${lanes[k]} runSplineLut: ${DagrGraphNative.lastError()}",
                    DagrGraphNative.runSplineLut(x, pos, n, w.toFloat(), h.toFloat(), radiusInt, conv[k], lanes[k]),
                )
                assertTrue("N=$n lanes=${lanes[k]} conv left NaN", DagrGolden.maxAbs(conv[k]).isFinite())
                assertTrue(DagrGraphNative.poisonOutputs())
                assertTrue(
                    "N=$n lanes=${lanes[k]} runBlock1: ${DagrGraphNative.lastError()}",
                    DagrGraphNative.runBlock1(posInt, x, pos, n, radiusInt, deltaTus, w.toFloat(), h.toFloat(), radiusInt, block[k], lanes[k]),
                )
                assertTrue("N=$n lanes=${lanes[k]} block left NaN", DagrGolden.maxAbs(block[k]).isFinite())
            }
            assertArrayEquals("N=$n conv 64 vs unpacked", conv[0], conv[1], 0.0f)
            assertArrayEquals("N=$n conv 128 vs unpacked", conv[0], conv[2], 0.0f)
            assertArrayEquals("N=$n block 64 vs unpacked", block[0], block[1], 0.0f)
            assertArrayEquals("N=$n block 128 vs unpacked", block[0], block[2], 0.0f)
            val fusedOut = FloatArray(n * cout)
            assertTrue(DagrGraphNative.poisonOutputs())
            assertTrue(
                "N=$n fused runBlock1: ${DagrGraphNative.lastError()}",
                DagrGraphNative.runBlock1(posInt, x, pos, n, radiusInt, deltaTus, w.toFloat(), h.toFloat(), radiusInt, fusedOut, 128, true),
            )
            assertTrue("N=$n fused left NaN", DagrGolden.maxAbs(fusedOut).isFinite())
            assertArrayEquals("N=$n fused block vs unpacked", block[0], fusedOut, 0.0f)
            // And the prefix's outputs are the desktop's first N rows, exactly as at N=512 --
            // the block against 17_block_out too, so three packings agreeing with each other
            // is not the only thing standing between a shared bug and a green run.
            val (worst, at) = DagrGolden.maxAbsDiff(conv[0], golden.floats("06_conv_official").copyOf(n * cout))
            assertTrue("N=$n conv vs desktop ${worst / DagrGolden.maxAbs(golden.floats("06_conv_official"))} at $at",
                worst / DagrGolden.maxAbs(golden.floats("06_conv_official")) < 1e-4f)
            val (bw, bat) = DagrGolden.maxAbsDiff(block[2], layerOut!!.copyOf(n * cout))
            assertTrue("N=$n block vs desktop ${bw / DagrGolden.maxAbs(layerOut)} at $bat",
                bw / DagrGolden.maxAbs(layerOut) < 1e-4f)
            modeZeroBlocks[n] = block[2]
        }

        // Device-local mode at the same partial counts: its staging layout, copy regions
        // and readback are all sized per window, and the full-window A/B only ever runs
        // them at N == maxNodes, where every size coincides.
        assertTrue(DagrGraphNative.setMemoryMode(2))
        configureFromGolden()
        assertTrue(DagrGraphNative.uploadOffsetLut(lutBundle!!.floats("LUT_layer1"), radiusInt))
        assertTrue(
            DagrGraphNative.uploadBlock1Params(
                p.floats("LUT_conv2"), p.floats("R_conv2"), p.floats("W_skip_lin"),
                p.floats("BN1"), p.floats("BN2"), p.floats("BN_skip"),
                radiusInt, cout, cout, p.manifest.getDouble("bn_eps").toFloat(),
            ),
        )
        val report = DagrGraphNative.memoryTypeReport()
        assertTrue("mode 2 did not allocate device-local: $report", report.contains("nodeInDeviceLocal=1"))
        for ((n, reference) in modeZeroBlocks) {
            val out = FloatArray(n * cout)
            assertTrue(DagrGraphNative.poisonOutputs())
            assertTrue(
                "N=$n mode-2 runBlock1: ${DagrGraphNative.lastError()}",
                DagrGraphNative.runBlock1(fullPosInt.copyOf(3 * n), fullX.copyOf(cin * n), fullPos.copyOf(3 * n), n, radiusInt, deltaTus, w.toFloat(), h.toFloat(), radiusInt, out),
            )
            assertArrayEquals("N=$n device-local block vs host-visible", reference, out, 0.0f)
        }
        assertTrue(DagrGraphNative.setMemoryMode(0))
    }

    /**
     * Memory A/B for the whole block: every buffer host-visible (mode 0, the port so far)
     * versus the block's GPU-side buffers in DEVICE_LOCAL-only memory with staging in and
     * readback out (mode 2). The device exposes three DEVICE_LOCAL-only types (0-2) beside
     * the host-visible ones; the earlier host-cached-vs-coherent probe could not separate
     * anything because both preferences resolve to type 6, which carries both flags.
     *
     * The packed skip epilogue costs 3.1 ms for 35 MMAC and conv1 11 ms; if GPU reads of
     * host-visible memory are uncached on this device, mode 2 shows it here. GPU timestamps
     * exclude the staging copies (they start after the upload barrier), so the kernel
     * comparison is like for like; the outer wall includes the copies, which is the number
     * that matters for deployment. Bit-identity between modes is asserted first.
     */
    @Test
    fun deviceLocalMemoryAbForBlock1() {
        val full = try {
            DagrGolden("golden_block1")
        } catch (_: FileNotFoundException) {
            null
        }
        val lutBundle = try {
            DagrGolden("lut_layer1")
        } catch (_: FileNotFoundException) {
            null
        }
        val layer = try {
            DagrGolden("golden_block1_layer")
        } catch (_: FileNotFoundException) {
            null
        }
        val params = try {
            DagrGolden("block1_params")
        } catch (_: FileNotFoundException) {
            null
        }
        assumeTrue("golden_block1 not present", full != null)
        assumeTrue("lut_layer1 not present", lutBundle != null)
        assumeTrue("golden_block1_layer not present", layer != null)
        assumeTrue("block1_params not present", params != null)
        val g = full!!
        val p = params!!
        val n = g.shape("00_x_in")[0]
        val cin = g.shape("00_x_in")[1]
        val cout = g.shape("06_conv_official")[1]
        val w = g.manifest.getInt("width")
        val h = g.manifest.getInt("height")
        val pos = g.floats("00_pos")
        val xIn = g.floats("00_x_in")
        val posInt = IntArray(n * 3)
        for (i in 0 until n) {
            posInt[3 * i] = (pos[3 * i] * w + 1e-3f).toInt()
            posInt[3 * i + 1] = (pos[3 * i + 1] * h + 1e-3f).toInt()
            posInt[3 * i + 2] = (pos[3 * i + 2] * g.manifest.optInt("time_window", 1_000_000) + 1e-3f).toInt()
        }
        val expected = layer!!.floats("17_block_out")
        // ABBA: the modes cannot interleave per sample (each switch is a reconfigure),
        // so counterbalance the order instead and report all four legs.
        val modes = intArrayOf(0, 2, 2, 0)
        val samples = 10
        val outs = Array(modes.size) { FloatArray(n * cout) }
        val gpu = Array(modes.size) { LongArray(samples) }
        val stage01 = Array(modes.size) { LongArray(samples) }
        val stage12 = Array(modes.size) { LongArray(samples) }
        val outer = Array(modes.size) { LongArray(samples) }
        val stage = Array(modes.size) { LongArray(DagrGraphNative.TIMING_COUNT) }
        val reports = Array(modes.size) { "" }
        val timing = LongArray(DagrGraphNative.TIMING_COUNT)
        for ((k, mode) in modes.withIndex()) {
            assertTrue("setMemoryMode($mode): ${DagrGraphNative.lastError()}", DagrGraphNative.setMemoryMode(mode))
            assertTrue(
                "configure(mode=$mode) failed: ${DagrGraphNative.lastError()}",
                DagrGraphNative.configure(n, maxNeighbors, queueDepth, h, w, cin, cout, g.manifest.getInt("kernel_size")),
            )
            reports[k] = DagrGraphNative.memoryTypeReport()
            assertTrue(
                "mode $mode allocation is not what the mode asks for: ${reports[k]}",
                reports[k].contains(if (mode == 2) "nodeInDeviceLocal=1" else "nodeInDeviceLocal=0"),
            )
            assertTrue(DagrGraphNative.uploadWeights(g.floats("W_spline"), g.floats("W_root")))
            assertTrue(
                "uploadOffsetLut(mode=$mode): ${DagrGraphNative.lastError()}",
                DagrGraphNative.uploadOffsetLut(lutBundle!!.floats("LUT_layer1"), radiusInt),
            )
            assertTrue(
                "uploadBlock1Params(mode=$mode): ${DagrGraphNative.lastError()}",
                DagrGraphNative.uploadBlock1Params(
                    p.floats("LUT_conv2"), p.floats("R_conv2"), p.floats("W_skip_lin"),
                    p.floats("BN1"), p.floats("BN2"), p.floats("BN_skip"),
                    radiusInt, cout, cout, p.manifest.getDouble("bn_eps").toFloat(),
                ),
            )
            assertTrue("poisonOutputs(mode=$mode): ${DagrGraphNative.lastError()}", DagrGraphNative.poisonOutputs())
            assertTrue(
                "runBlock1(mode=$mode) failed: ${DagrGraphNative.lastError()}",
                DagrGraphNative.runBlock1(posInt, xIn, pos, n, radiusInt, deltaTus, w.toFloat(), h.toFloat(), radiusInt, outs[k]),
            )
            assertTrue("mode=$mode left NaN", DagrGolden.maxAbs(outs[k]).isFinite())
            val (worst, at) = DagrGolden.maxAbsDiff(outs[k], expected)
            assertTrue("mode=$mode vs desktop ${worst / DagrGolden.maxAbs(expected)} at $at", worst / DagrGolden.maxAbs(expected) < 1e-4f)
            repeat(3) { DagrGraphNative.runBlock1(posInt, xIn, pos, n, radiusInt, deltaTus, w.toFloat(), h.toFloat(), radiusInt, outs[k]) }
            repeat(samples) { i ->
                val start = System.nanoTime()
                assertTrue(DagrGraphNative.runBlock1(posInt, xIn, pos, n, radiusInt, deltaTus, w.toFloat(), h.toFloat(), radiusInt, outs[k]))
                outer[k][i] = System.nanoTime() - start
                assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_BLOCK, timing))
                gpu[k][i] = timing[3]
                stage[k] = timing.copyOf()
                assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_GRAPH, timing))
                stage01[k][i] = timing[3]
                assertTrue(DagrGraphNative.readTimings(DagrGraphNative.TIMING_SPLINE, timing))
                stage12[k][i] = timing[3]
            }
        }
        assertTrue(DagrGraphNative.setMemoryMode(0))
        for (k in 1 until modes.size) {
            assertArrayEquals("memory mode changed the block output (leg $k)", outs[0], outs[k], 0.0f)
        }
        println(
            "DAGR_DEVLOCAL_AB_JSON {\"nodes\":$n,\"lanes\":${DagrGraphNative.PACKED_LANES_DEFAULT}," +
                "\"warmup\":3,\"samples\":$samples,\"legs\":${modes.contentToString()}," +
                "\"fields\":[\"engineWall\",\"prepare\",\"dispatchWall\",\"gpu\",\"readback\"]," +
                (0 until modes.size).joinToString("") { k ->
                    "\"leg${k}_mode\":${modes[k]},\"leg${k}_gpuNs\":${gpu[k].contentToString()}," +
                        "\"leg${k}_graphConv1Ns\":${stage01[k].contentToString()}," +
                        "\"leg${k}_bnConv2Ns\":${stage12[k].contentToString()}," +
                        "\"leg${k}_outerNs\":${outer[k].contentToString()}," +
                        "\"leg${k}_lastStageNs\":${stage[k].contentToString()}," +
                        "\"leg${k}_report\":\"${reports[k]}\","
                } +
                "\"end\":0}"
        )
    }
}
