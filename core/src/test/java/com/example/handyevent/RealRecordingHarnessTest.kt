package com.example.handyevent

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Test
import java.io.File
import java.io.RandomAccessFile
import java.util.Locale

/**
 * The editor chain on a real EVT3 recording, run on the JVM.
 *
 * Skipped unless `-Dhandyevent.realRaw=<path to an EVT3 .raw>` is given (the build script
 * forwards it to the test JVM). Reports go to `-Dhandyevent.realOut=<dir>` (default
 * `app/build/real-data`). Three things are checked that synthetic streams cannot cover:
 *
 * 1. The seek index agrees with a sequential decode of the whole file, at many targets.
 * 2. The layer predicate and the A/B windowing run over a real segment at a known throughput.
 * 3. The identity probe gives its known answer on real event timing: a full-frame blink of
 *    length T removes every box from B for T, and B's identities survive gaps ≤ 200 ms and
 *    switch beyond. MOS_S cannot run here, so [ActivityBlobDetector] stands in; the engine
 *    invariant under test does not depend on what the boxes are, only on when they exist.
 */
class RealRecordingHarnessTest {

    private lateinit var raw: File
    private lateinit var outDir: File
    private val geometry = SensorGeometry(SensorDefaults.CAM_W, SensorDefaults.CAM_H)

    @Before
    fun locateRecording() {
        val path = System.getProperty("handyevent.realRaw").orEmpty()
        assumeTrue("set -Dhandyevent.realRaw=<events.raw> to run the real-recording harness", path.isNotEmpty())
        raw = File(path)
        assumeTrue("no such file: $path", raw.isFile)
        val out = System.getProperty("handyevent.realOut").orEmpty()
        outDir = if (out.isNotEmpty()) File(out) else File("build/real-data")
        outDir.mkdirs()
    }

    // ── 1. seek parity ────────────────────────────────────────────────────

    @Test
    fun `seek index agrees with sequential decode at many targets`() {
        val t0 = System.nanoTime()
        val index = Evt3TimeIndex.build(raw)
        assertNotNull(index)
        index!!
        val buildMs = (System.nanoTime() - t0) / 1_000_000
        report(
            "index: %s events, %.2f s, %d entries, built in %d ms (%.0f MB/s)".format(
                Locale.US, fmt(index.eventCount), index.durationUs / 1e6, index.entryCount, buildMs,
                raw.length() / 1e6 / (buildMs / 1e3)
            )
        )

        val targets = ArrayList<Long>()
        targets += index.firstEventUs
        for (i in 1..12) targets += index.firstEventUs + index.durationUs * i / 13
        targets += index.lastEventUs - 30_000L
        targets += index.firstEventUs + 16_777_216L + 12_345L     // just past the first 24-bit wrap
        targets.sort()
        val perTarget = 4_000

        // Sequential reference: for each target, the first events with ts >= target, in file order.
        val wantXyp = Array(targets.size) { IntArray(perTarget) }
        val wantTs = Array(targets.size) { IntArray(perTarget) }
        val wantN = IntArray(targets.size)
        val t1 = System.nanoTime()
        var decoded = 0L
        decodeFrom(index.dataOffset, Evt3DecoderState.INITIAL) { xyp, ts, count ->
            decoded += count
            var lowest = 0
            while (lowest < targets.size && wantN[lowest] >= perTarget) lowest++
            if (lowest >= targets.size) return@decodeFrom false
            for (i in 0 until count) {
                val t = ts[i].toLong()
                var k = lowest
                while (k < targets.size && t >= targets[k]) {
                    val n = wantN[k]
                    if (n < perTarget) {
                        wantXyp[k][n] = xyp[i]
                        wantTs[k][n] = ts[i]
                        wantN[k] = n + 1
                    }
                    k++
                }
            }
            true
        }
        val seqMs = (System.nanoTime() - t1) / 1_000_000
        report("sequential decode: %s events in %d ms (%.0f Mev/s)".format(Locale.US, fmt(decoded), seqMs, decoded / 1e6 / (seqMs / 1e3)))
        assertEquals("index and decoder disagree on the event count", index.eventCount, decoded)

        var seekNanos = 0L
        for ((k, target) in targets.withIndex()) {
            val gotXyp = IntArray(perTarget)
            val gotTs = IntArray(perTarget)
            var gotN = 0
            val s0 = System.nanoTime()
            val seek = index.locate(target)
            decodeFrom(seek.fileOffset, seek.state) { xyp, ts, count ->
                for (i in 0 until count) {
                    if (ts[i].toLong() < target) continue
                    if (gotN < perTarget) {
                        gotXyp[gotN] = xyp[i]
                        gotTs[gotN] = ts[i]
                        gotN++
                    }
                }
                gotN < perTarget
            }
            seekNanos += System.nanoTime() - s0
            assertEquals("event count after seek to $target", wantN[k], gotN)
            for (i in 0 until gotN) {
                if (wantTs[k][i] != gotTs[i] || wantXyp[k][i] != gotXyp[i]) {
                    throw AssertionError(
                        "seek to $target diverges at event $i: sequential (ts=${wantTs[k][i]}, xyp=${wantXyp[k][i]}) " +
                            "vs seek (ts=${gotTs[i]}, xyp=${gotXyp[i]}); label ${seek.labelUs}, offset ${seek.fileOffset}"
                    )
                }
            }
        }
        report("seek parity: %d targets × %d events identical; mean seek+decode %.1f ms".format(Locale.US, targets.size, perTarget, seekNanos / 1e6 / targets.size))
    }

    // ── 2. layer predicate + windowing throughput ─────────────────────────

    @Test
    fun `layer predicate and A-B windowing run over a real segment`() {
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        val segmentUs = 10_000_000L.coerceAtMost(index.durationUs / 2)
        val start = index.firstEventUs + index.durationUs / 3
        val end = start + segmentUs
        val base = index.firstEventUs
        // One hidden layer over the central third of the frame for the middle third of the segment.
        val layers = LayerSet(baseEventTsUs = base)
            .withLayer(EventLayer(1, "cut", 0xFFFF0000.toInt(), visible = false))
            .withRule(
                LayerRule.BoxTime(
                    1, 1, geometry.width / 3, geometry.height / 3, 2 * geometry.width / 3, 2 * geometry.height / 3,
                    t0Us = start - base + segmentUs / 3, t1Us = start - base + 2 * segmentUs / 3
                )
            )
        val stats = LayerFilterStats()
        var windows = 0
        var aEvents = 0L
        var bEvents = 0L
        var maxStride = 1
        val acc = AbWindowAccumulator(sink = { w ->
            windows++
            aEvents += w.aCount
            bEvents += w.bCount
            if (w.stride > maxStride) maxStride = w.stride
        })
        acc.reset(start)
        // Per-window input/kept counts straight from the predicate, for the PC-side parity check
        // (tools/evt3_layers.py --parity): same RAW, same layers.json, same windows.
        val windowUs = AbWindowAccumulator.DEFAULT_WINDOW_US
        val parityInput = LongArray((segmentUs / windowUs + 1).toInt())
        val parityKept = LongArray(parityInput.size)
        val t0 = System.nanoTime()
        var filterNanos = 0L
        var input = 0L
        val seek = index.locate(start)
        decodeFrom(seek.fileOffset, seek.state) { xyp, ts, count ->
            var from = 0
            while (from < count && ts[from].toLong() < start) from++
            var to = count
            while (to > from && ts[to - 1].toLong() >= end) to--
            if (to > from) {
                input += to - from
                acc.offer(xyp, ts, from, to - from, layers)
                for (i in from until to) {
                    val t = ts[i].toLong()
                    val w = ((t - start) / windowUs).toInt().coerceIn(0, parityInput.size - 1)
                    parityInput[w]++
                    val packed = xyp[i]
                    if (layers.isLayerVisible(layers.layerOf(packed ushr 11, (packed ushr 1) and 0x3FF, packed and 1, t - base))) {
                        parityKept[w]++
                    }
                }
                val f0 = System.nanoTime()
                layers.filterInPlace(xyp, ts, from, to - from, stats)
                filterNanos += System.nanoTime() - f0
            }
            to == count
        }
        acc.flush(complete = false)
        val totalMs = (System.nanoTime() - t0) / 1_000_000
        val prefix = File(outDir, "${raw.nameWithoutExtension}_parity")
        File(prefix.path + "_layers.json").writeText(layers.toJson())
        File(prefix.path + "_segment.json").writeText(
            AbProbeLog.encode(
                linkedMapOf(
                    "raw" to raw.name, "start_us" to start, "end_us" to end, "window_us" to windowUs,
                    "base_event_ts_us" to base, "input" to input, "kept" to stats.kept
                )
            )
        )
        File(prefix.path + "_windows.csv").bufferedWriter().use { w ->
            w.write("w,start_us,input,kept\n")
            for (i in parityInput.indices) {
                if (parityInput[i] == 0L) continue
                w.write("$i,${start + i * windowUs},${parityInput[i]},${parityKept[i]}\n")
            }
        }
        assertEquals("predicate loop and filterInPlace must agree", stats.kept, parityKept.sum())
        report(
            "segment %.1f s: %s events, %d windows (%.0f ev/window, max stride 1/%d), layer filter removed %s (%.1f%%) at %.0f Mev/s; whole pass %d ms".format(
                Locale.US, segmentUs / 1e6, fmt(input), windows, aEvents.toDouble() / windows.coerceAtLeast(1), maxStride,
                fmt(stats.removed), stats.removed * 100.0 / stats.input.coerceAtLeast(1), stats.input / 1e6 / (filterNanos / 1e9).coerceAtLeast(1e-9), totalMs
            )
        )
        assertEquals(input, stats.input)
        assertTrue("the cut should remove something", stats.removed > 0)
        assertTrue("B must be a subset of A", bEvents <= aEvents)
        assertTrue(windows > 0)
    }

    // ── 3. identity probe known answer on real timing ─────────────────────

    @Test
    fun `identity probe gives its known answer under a full-frame blink`() {
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        val windowUs = AbWindowAccumulator.DEFAULT_WINDOW_US
        val segmentUs = 3_000_000L.coerceAtMost(index.durationUs / 2)
        val start = index.firstEventUs + index.durationUs / 3
        val base = index.firstEventUs
        val blinkStart = start + 25 * windowUs                 // 1.0 s in, on the window grid
        val ttlUs = IdentityProbe.defaultConfig().eventTrackInactivityTtlUs
        val region = RegionPresenceDetector(geometry.width, geometry.height)
        val blob = ActivityBlobDetector(geometry.width, geometry.height)
        val summary = StringBuilder()
        val failures = ArrayList<String>()
        for (blinkMs in listOf(80L, 160L, 200L, 360L)) {
            val expectedGapUs = (blinkMs + 40L) * 1000L       // blink + the window that follows it
            val expected = if (expectedGapUs <= ttlUs) IdentityProbe.Outcome.SURVIVED else IdentityProbe.Outcome.SWITCHED
            val layers = LayerSet(baseEventTsUs = base)
                .withLayer(EventLayer(1, "blink", 0xFFFF0000.toInt(), visible = false))
                .withRule(
                    LayerRule.BoxTime(
                        1, 1, 0, 0, geometry.width, geometry.height,
                        t0Us = blinkStart - base, t1Us = blinkStart - base + blinkMs * 1000L
                    )
                )

            // Fixed boxes: only the engine's memory decides, so the known answer must hold exactly.
            val r = runBlink("region", blinkMs, layers, index, start, segmentUs) { xs, ys, n -> region.detect(xs, ys, n) }
            val rEdit = r.episodes.filter { it.editCovered && it.outcome != IdentityProbe.Outcome.LOST }
            val rLine = describeBlink("region", blinkMs, expectedGapUs, expected, r, rEdit)
            report(rLine)
            summary.append(rLine).append('\n')
            for (e in rEdit) {
                if ((e.gapUs <= ttlUs) != (e.outcome == IdentityProbe.Outcome.SURVIVED)) {
                    failures += "blink $blinkMs ms: region episode $e violates the TTL rule"
                }
            }
            // The blink must show up as a gap of exactly blink + one window, unless the recording
            // itself has a hole next to it (a missing 40 ms window makes the gap longer; the
            // episode is then flagged non-contiguous and the TTL rule above still has to hold).
            val onGrid = rEdit.filter { it.gapUs == expectedGapUs }
            if (onGrid.isEmpty() && rEdit.any { it.contiguous }) {
                failures += "blink $blinkMs ms: no region episode of ${expectedGapUs / 1000} ms although the gap was contiguous: ${rEdit.map { it.gapUs / 1000 }}"
            }
            if (onGrid.any { it.outcome != expected }) {
                failures += "blink $blinkMs ms: on-grid outcomes ${onGrid.map { it.outcome }} instead of $expected"
            }

            // Moving boxes: the same gaps, but re-association can fail on a jittery box, so only
            // report how often the TTL rule still held. That number is the engine's tolerance.
            val b = runBlink("blob", blinkMs, layers, index, start, segmentUs) { xs, ys, n -> blob.detect(xs, ys, n) }
            val bEdit = b.episodes.filter { it.editCovered && it.outcome != IdentityProbe.Outcome.LOST }
            val obeyed = bEdit.count { (it.gapUs <= ttlUs) == (it.outcome == IdentityProbe.Outcome.SURVIVED) }
            val bLine = describeBlink("blob", blinkMs, expectedGapUs, expected, b, bEdit) +
                " · TTL rule held in $obeyed/${bEdit.size} edit-covered episodes"
            report(bLine)
            summary.append(bLine).append('\n')
        }
        File(outDir, "${raw.nameWithoutExtension}_blink_summary.txt").writeText(summary.toString())
        assertTrue(failures.joinToString("\n"), failures.isEmpty())
    }

    private class BlinkRun(
        val episodes: List<IdentityProbe.GapEpisode>,
        val windows: Int,
        val aBoxes: Int,
        val bBoxes: Int,
        /** Windows that did not start where the previous one ended: holes in the recording. */
        val holes: Int
    )

    private fun runBlink(
        name: String,
        blinkMs: Long,
        layers: LayerSet,
        index: Evt3TimeIndex,
        start: Long,
        segmentUs: Long,
        detect: (IntArray, IntArray, Int) -> List<AlgorithmDetection>
    ): BlinkRun {
        val probe = IdentityProbe(geometry)
        val log = AbProbeLog(File(outDir, "${raw.nameWithoutExtension}_${name}_blink${blinkMs}ms.jsonl"))
        log.header(
            linkedMapOf(
                "source" to raw.name, "window_us" to AbWindowAccumulator.DEFAULT_WINDOW_US,
                "detector" to linkedMapOf("kind" to name),
                "engine" to linkedMapOf(
                    "event_track_inactivity_ttl_us" to probe.config.eventTrackInactivityTtlUs,
                    "confirmed_track_ttl_us" to probe.config.confirmedTrackTtlUs
                ),
                "blink_ms" to blinkMs
            )
        )
        log.layers(0, layers)
        val episodes = ArrayList<IdentityProbe.GapEpisode>()
        var windows = 0
        var aBoxes = 0
        var bBoxes = 0
        var holes = 0
        val acc = AbWindowAccumulator(sink = { w ->
            val a = detect(w.ax, w.ay, w.aCount)
            val b = detect(w.bx, w.by, w.bCount)
            val frame = probe.onWindow(w.startUs, w.endUs, a, b, w.layers)
            log.window(w, a, b, 0L, 0L, 0L, frame, 0)
            episodes += frame.episodes
            if (windows > 0 && !frame.contiguous) holes++
            windows++
            aBoxes += a.size
            bBoxes += b.size
        })
        acc.reset(start)
        val seek = index.locate(start)
        decodeFrom(seek.fileOffset, seek.state) { xyp, ts, count ->
            var from = 0
            while (from < count && ts[from].toLong() < start) from++
            var to = count
            while (to > from && ts[to - 1].toLong() >= start + segmentUs) to--
            if (to > from) acc.offer(xyp, ts, from, to - from, layers)
            to == count
        }
        acc.flush(complete = false)
        log.close()
        return BlinkRun(episodes, windows, aBoxes, bBoxes, holes)
    }

    private fun describeBlink(
        name: String,
        blinkMs: Long,
        expectedGapUs: Long,
        expected: IdentityProbe.Outcome,
        run: BlinkRun,
        edit: List<IdentityProbe.GapEpisode>
    ): String {
        val gaps = edit.map { it.gapUs / 1000 }.groupingBy { it }.eachCount().toSortedMap()
        return "%s · blink %d ms → expected gap %d ms (%s): %d windows (%d holes), %.1f A / %.1f B boxes per window, %d episodes, %d edit-covered: gaps(ms→n) %s, outcomes %s, contiguous %d".format(
            Locale.US, name, blinkMs, expectedGapUs / 1000, expected, run.windows, run.holes,
            run.aBoxes.toDouble() / run.windows.coerceAtLeast(1), run.bBoxes.toDouble() / run.windows.coerceAtLeast(1),
            run.episodes.size, edit.size, gaps, edit.groupingBy { it.outcome }.eachCount(), edit.count { it.contiguous }
        )
    }

    // ── 4. automatic layering on real events ─────────────────────────────

    @Test
    fun `automatic layering runs on the recording and the PC predicate can follow it`() {
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        val segmentUs = 4_000_000L.coerceAtMost(index.durationUs / 2)
        val start = index.firstEventUs + index.durationUs / 3
        val end = start + segmentUs
        val base = index.firstEventUs
        val analyzer = AutoLayerAnalyzer(baseUs = base, width = geometry.width, height = geometry.height)
        val seek = index.locate(start)
        fun pass(block: (IntArray, IntArray, Int, Int) -> Unit) {
            decodeFrom(seek.fileOffset, seek.state) { xyp, ts, count ->
                var from = 0
                while (from < count && ts[from].toLong() < start) from++
                var to = count
                while (to > from && ts[to - 1].toLong() >= end) to--
                if (to > from) block(xyp, ts, from, to - from)
                to == count
            }
        }
        val t0 = System.nanoTime()
        pass { xyp, ts, off, n -> analyzer.offerStatistics(xyp, ts, off, n) }
        analyzer.finishStatistics()
        pass { xyp, ts, off, n -> analyzer.offerMotion(xyp, ts, off, n) }
        val result = analyzer.finish()
        val wallMs = (System.nanoTime() - t0) / 1_000_000
        report(result.report.describe() + " · 两遍含解码 $wallMs ms")
        for (rule in result.rules.filterIsInstance<LayerRule.Track>()) {
            val layer = result.layers.single { it.id == rule.layerId }
            val first = rule.keys.first()
            val last = rule.keys.last()
            val shaped = rule.keys.count { it.mask != null }
            val pixels = rule.keys.sumOf { (it.mask?.count ?: ((it.x1 - it.x0) * (it.y1 - it.y0))).toLong() }
            val area = rule.keys.sumOf { ((it.x1 - it.x0) * (it.y1 - it.y0)).toLong() }
            report(
                "  %s: %.2f–%.2f s, %d keyframes (%d shaped, shapes fill %.0f%% of their boxes), from (%d,%d)-(%d,%d) to (%d,%d)-(%d,%d)".format(
                    Locale.US, layer.name, rule.t0Us / 1e6, rule.t1Us / 1e6, rule.keys.size, shaped,
                    100.0 * pixels / area.coerceAtLeast(1L),
                    first.x0, first.y0, first.x1, first.y1, last.x0, last.y0, last.x1, last.y1
                )
            )
        }
        assertTrue(result.report.windows > 0)

        // Everything the analysis found, hidden: the PC side must reproduce which events that removes.
        // The noise layer makes the set stateful, so the counts come from a LayerAssigner with warm-up.
        var set = LayerSet(baseEventTsUs = base).withAutoLayers(result)
        for (layer in set.layers) set = set.withLayerVisible(layer.id, false)
        assertTrue("the automatic result should include the noise layer", set.isStateful)
        val windowUs = AbWindowAccumulator.DEFAULT_WINDOW_US
        val counts = assignWindows(index, set, start, end, windowUs)
        val total = counts.input.sum()
        val totalKept = counts.kept.sum()
        writeParity(File(outDir, "${raw.nameWithoutExtension}_autoparity"), set, start, end, windowUs, base, counts)
        report(
            "auto layers hide %s of %s events in the segment (%.1f%%); assignment with the noise rule %.1f Mev/s, warm-up %s events".format(
                Locale.US, fmt(total - totalKept), fmt(total), (total - totalKept) * 100.0 / total.coerceAtLeast(1),
                total / 1e6 / (counts.assignNanos / 1e9).coerceAtLeast(1e-9), fmt(counts.warmed)
            )
        )
    }

    // ── 5. the noise layer: the MLPF verdict as a layer ──────────────────

    @Test
    fun `noise layer is the MLPF verdict, agrees with the research path, and the PC can follow it`() {
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        val segmentUs = 2_000_000L.coerceAtMost(index.durationUs / 2)
        val start = index.firstEventUs + index.durationUs / 3
        val end = start + segmentUs
        val base = index.firstEventUs
        val windowUs = AbWindowAccumulator.DEFAULT_WINDOW_US
        val set = LayerSet(baseEventTsUs = base)
            .withLayer(EventLayer(1, "噪声", 0, visible = false, kind = LayerKind.NOISE))
            .withRule(LayerRule.Noise(id = 1, layerId = 1))
        assertTrue(set.isStateful)
        val counts = assignWindows(index, set, start, end, windowUs)
        val input = counts.input.sum()
        val kept = counts.kept.sum()
        assertTrue(input > 0)
        report(
            "noise layer (MLPF): %s of %s events judged noise (%.2f%%) at %.1f Mev/s; warm-up %s events (%d us)".format(
                Locale.US, fmt(input - kept), fmt(input), (input - kept) * 100.0 / input,
                input / 1e6 / (counts.assignNanos / 1e9).coerceAtLeast(1e-9), fmt(counts.warmed), counts.warmUpUs
            )
        )
        writeParity(File(outDir, "${raw.nameWithoutExtension}_noiseparity"), set, start, end, windowUs, base, counts)

        // The research path (MlpfEventDenoiser.filterInPlace) over the same warm-up and segment,
        // cold at the same point: the layer must be exactly its verdict unless a timestamp
        // regression made the research path clear its surface, which the layer does not do.
        val denoiser = MlpfEventDenoiser(geometry.width, geometry.height)
        val warmFrom = start - MlpfEventDenoiser.MEMORY_US
        val seek = index.locate(warmFrom)
        var acceptedBefore = -1L
        decodeFrom(seek.fileOffset, seek.state) { xyp, ts, count ->
            var from = 0
            while (from < count && ts[from].toLong() < warmFrom) from++
            var warmEnd = from
            while (warmEnd < count && ts[warmEnd].toLong() < start) warmEnd++
            if (warmEnd > from) denoiser.filterInPlace(xyp, ts, warmEnd - from, from, emitAcceptedOnly = false)
            var to = count
            while (to > warmEnd && ts[to - 1].toLong() >= end) to--
            if (to > warmEnd) {
                if (acceptedBefore < 0) acceptedBefore = denoiser.metricsSnapshot().acceptedEvents
                denoiser.filterInPlace(xyp, ts, to - warmEnd, warmEnd, emitAcceptedOnly = false)
            }
            to == count
        }
        val metrics = denoiser.metricsSnapshot()
        val accepted = metrics.acceptedEvents - acceptedBefore.coerceAtLeast(0L)
        report(
            "research path over the same events: accepted %s, regressions %d, %.1f Mev/s".format(
                Locale.US, fmt(accepted), metrics.timestampRegressions, metrics.processingMevPerSecond
            )
        )
        if (metrics.timestampRegressions == 0L) {
            assertEquals("the noise layer must be the research path's verdict", accepted, kept)
        } else {
            report("  (regressions present: equality with the research path not asserted)")
        }
        assertTrue("the recording should contain some noise", kept < input)
    }

    // ── helpers ──────────────────────────────────────────────────────────

    private class WindowCounts(
        val input: LongArray,
        val kept: LongArray,
        val warmed: Long,
        val warmUpUs: Long,
        val assignNanos: Long
    )

    /**
     * Per-window input / kept counts of [set] over `[start, end)` through a [LayerAssigner], with
     * the warm-up a stateful set needs fed from before [start] exactly as the playback engine does.
     */
    // ── 8. automatic layering with the BAF-denoised motion pass ─────────

    @Test
    fun `automatic layering can afford a BAF-denoised motion pass and the PC can follow it`() {
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        val segmentUs = 4_000_000L.coerceAtMost(index.durationUs / 2)
        val start = index.firstEventUs + index.durationUs / 3
        val end = start + segmentUs
        val base = index.firstEventUs
        val config = AutoLayerAnalyzer.Config(noiseModel = LayerRule.Noise.BAF, denoiseMotionPass = true)
        val analyzer = AutoLayerAnalyzer(baseUs = base, width = geometry.width, height = geometry.height, config = config)
        val seek = index.locate(start)
        fun pass(block: (IntArray, IntArray, Int, Int) -> Unit) {
            decodeFrom(seek.fileOffset, seek.state) { xyp, ts, count ->
                var from = 0
                while (from < count && ts[from].toLong() < start) from++
                var to = count
                while (to > from && ts[to - 1].toLong() >= end) to--
                if (to > from) block(xyp, ts, from, to - from)
                to == count
            }
        }
        val t0 = System.nanoTime()
        pass { xyp, ts, off, n -> analyzer.offerStatistics(xyp, ts, off, n) }
        analyzer.finishStatistics()
        pass { xyp, ts, off, n -> analyzer.offerMotion(xyp, ts, off, n) }
        val result = analyzer.finish()
        val wallMs = (System.nanoTime() - t0) / 1_000_000
        report(result.report.describe() + " · 两遍含解码 $wallMs ms（BAF 去噪的运动遍）")
        assertTrue(result.report.windows > 0)
        var set = LayerSet(baseEventTsUs = base).withAutoLayers(result)
        for (layer in set.layers) set = set.withLayerVisible(layer.id, false)
        assertTrue(set.rules.filterIsInstance<LayerRule.Noise>().single().isBaf)
        val windowUs = AbWindowAccumulator.DEFAULT_WINDOW_US
        val counts = assignWindows(index, set, start, end, windowUs)
        val total = counts.input.sum()
        val totalKept = counts.kept.sum()
        writeParity(File(outDir, "${raw.nameWithoutExtension}_autoparity_baf"), set, start, end, windowUs, base, counts)
        report(
            "auto layers (BAF) hide %s of %s events (%.1f%%); assignment %.1f Mev/s, warm-up %s events".format(
                Locale.US, fmt(total - totalKept), fmt(total), (total - totalKept) * 100.0 / total.coerceAtLeast(1),
                total / 1e6 / (counts.assignNanos / 1e9).coerceAtLeast(1e-9), fmt(counts.warmed)
            )
        )
    }

    // ── 7. the BAF noise model on the same surface ──────────────────────

    @Test
    fun `BAF noise rule runs on the recording and the PC can follow it`() {
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        val segmentUs = 2_000_000L.coerceAtMost(index.durationUs / 2)
        val start = index.firstEventUs + index.durationUs / 3
        val end = start + segmentUs
        val base = index.firstEventUs
        val windowUs = AbWindowAccumulator.DEFAULT_WINDOW_US
        for ((radius, dt) in listOf(1 to 8, 2 to 2)) {
            val set = LayerSet(baseEventTsUs = base)
                .withLayer(EventLayer(1, "噪声", 0, visible = false, kind = LayerKind.NOISE))
                .withRule(LayerRule.Noise(id = 1, layerId = 1, model = LayerRule.Noise.BAF, radius = radius, dtTicks = dt, minSupport = 1))
            assertTrue(set.isStateful)
            val counts = assignWindows(index, set, start, end, windowUs)
            val total = counts.input.sum()
            val removed = total - counts.kept.sum()
            writeParity(File(outDir, "${raw.nameWithoutExtension}_bafparity_r${radius}_dt$dt"), set, start, end, windowUs, base, counts)
            report(
                "BAF noise rule (radius %d, dt %d ticks, support >= 1): removes %s of %s (%.2f%%); assignment %.1f Mev/s, warm-up %s events".format(
                    Locale.US, radius, dt, fmt(removed), fmt(total), removed * 100.0 / total.coerceAtLeast(1),
                    total / 1e6 / (counts.assignNanos / 1e9).coerceAtLeast(1e-9), fmt(counts.warmed)
                )
            )
            assertTrue(removed in 1 until total)
        }
    }

    // ── 6. motion-field rules written by the PC: the window-stateful assigner ──

    @Test
    fun `motion field rules written by the PC are reproduced window by window`() {
        // -Dhandyevent.mfSidecar=<layers.json written by tools/motion_field_fit.py>; default: the v3 asset.
        val wanted = System.getProperty("handyevent.mfSidecar").orEmpty()
        // Tests run with the module as working directory: a relative path is tried there and one level up.
        val sidecar = if (wanted.isNotEmpty()) listOf(File(wanted), File("..", wanted)).firstOrNull { it.isFile } else listOf("docs", "../docs")
            .map { File(it, "experiments/assets/2026-11-07-s4-motion-field/s4_v3_layers.json") }
            .firstOrNull { it.isFile }
        // The default asset was fitted on s4; an explicit sidecar is run on whatever recording it was fitted on.
        assumeTrue("needs a motion-field sidecar (the s4 asset, or -Dhandyevent.mfSidecar)", sidecar != null && (wanted.isNotEmpty() || raw.name == "s4_events.raw"))
        val tag = if (wanted.isNotEmpty()) "mfparity_" + sidecar!!.nameWithoutExtension.removeSuffix("_layers") else "mfparity"
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        val set = LayerSet.fromJson(sidecar!!.readText()).rebased(index.firstEventUs)
        val motion = set.rules.filterIsInstance<LayerRule.MotionField>()
        assertEquals("the sidecar carries the background and the object motion-field rules", 2, motion.size)
        assertTrue(set.isStateful)
        val windowUs = motion.first().windowUs
        val base = set.baseEventTsUs
        val start = base + motion.minOf { it.t0Us }
        val end = base + motion.maxOf { it.t1Us }
        val t0 = System.nanoTime()
        val counts = assignWindowsBuffered(index, set, start, end, windowUs)
        val wallMs = (System.nanoTime() - t0) / 1_000_000
        val total = counts.input.sum()
        val kept = counts.kept.sum()
        writeParity(File(outDir, "${raw.nameWithoutExtension}_$tag"), set, start, end, windowUs, base, counts)
        report(
            "motion-field sidecar: %s events in %d windows, visible %s (%.1f%%); %d ms with decode (%.1f Mev/s end to end), caller-side offer/flush %.2f Mev/s (the judge runs on the pool), warm-up %s events".format(
                Locale.US, fmt(total), counts.input.count { it > 0L }, fmt(kept), kept * 100.0 / total.coerceAtLeast(1),
                wallMs, total / 1e6 / (wallMs / 1e3).coerceAtLeast(1e-3),
                total / 1e6 / (counts.assignNanos / 1e9).coerceAtLeast(1e-9), fmt(counts.warmed)
            )
        )
        assertTrue(total > 0L)

        // The same pass without the noise rule: the cost of the motion-field verdicts alone.
        val noiseIds = set.rules.filterIsInstance<LayerRule.Noise>().map { it.id }
        var motionOnly = set
        for (id in noiseIds) motionOnly = motionOnly.withRuleEnabled(id, false)
        val t1 = System.nanoTime()
        val alone = assignWindowsBuffered(index, motionOnly, start, end, windowUs)
        val aloneMs = (System.nanoTime() - t1) / 1_000_000
        assertEquals(total, alone.input.sum())
        report(
            "motion-field rules alone (noise rule off): %d ms with decode (%.1f Mev/s end to end), caller-side offer/flush %.2f Mev/s, warm-up %s us; visible %s".format(
                Locale.US, aloneMs, total / 1e6 / (aloneMs / 1e3).coerceAtLeast(1e-3),
                total / 1e6 / (alone.assignNanos / 1e9).coerceAtLeast(1e-9), fmt(alone.warmUpUs), fmt(alone.kept.sum())
            )
        )

        // The same pass fed by the span-parallel decoder: the window counts must not change.
        val t2 = System.nanoTime()
        val spans = assignWindowsBuffered(index, motionOnly, start, end, windowUs, parallelDecode = true)
        val spansMs = (System.nanoTime() - t2) / 1_000_000
        assertArrayEquals("span-parallel decode feeds the same windows", alone.input, spans.input)
        assertArrayEquals(alone.kept, spans.kept)
        report(
            "motion-field rules alone, span-parallel decode: %d ms end to end (%.1f Mev/s)".format(
                Locale.US, spansMs, total / 1e6 / (spansMs / 1e3).coerceAtLeast(1e-3)
            )
        )
    }

    /**
     * An ego-field sidecar (tools/ego_field_supplier.py: a `translation_grid` camera-field rule plus a
     * masked object track, 2026-11-14) replayed through the window-delayed pass at the recording's own
     * geometry (its `% geometry` header, e.g. EVIMO2's 640x480), once with every layer visible and once
     * per layer shown alone, so `tools/evt3_layers.py parity` checks each layer's events window by window.
     */
    @Test
    fun `ego field sidecars written by the PC are reproduced window by window, layer by layer`() {
        val wanted = System.getProperty("handyevent.egoSidecar").orEmpty()
        assumeTrue("set -Dhandyevent.egoSidecar=<layers.json written by tools/ego_field_supplier.py>", wanted.isNotEmpty())
        val sidecar = listOf(File(wanted), File("..", wanted)).firstOrNull { it.isFile }
        assumeTrue("no such sidecar: $wanted", sidecar != null)
        val geo = EvLayersCli.geometryOf(raw, null)
        val tag = "egoparity_" + sidecar!!.nameWithoutExtension.removeSuffix("_layers")
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        val set = LayerSet.fromJson(sidecar.readText()).rebased(index.firstEventUs)
        val motion = set.rules.filterIsInstance<LayerRule.MotionField>()
        assertTrue("the sidecar carries a camera-field rule", motion.isNotEmpty() && motion.all { it.isGrid })
        val windowUs = motion.first().windowUs
        val base = set.baseEventTsUs
        val start = base + motion.minOf { it.t0Us }
        val end = base + motion.maxOf { it.t1Us }
        val views = ArrayList<Pair<String, LayerSet>>()
        views += "all" to set.showAll()
        for (layer in set.layers) {
            var solo = set.showAll().withBaseVisible(false)
            for (other in set.layers) if (other.id != layer.id) solo = solo.withLayerVisible(other.id, false)
            views += "layer${layer.id}" to solo
        }
        for ((name, view) in views) {
            val t0 = System.nanoTime()
            val counts = assignWindowsBuffered(index, view, start, end, windowUs, geo = geo)
            val wallMs = (System.nanoTime() - t0) / 1_000_000
            writeParity(File(outDir, "${raw.nameWithoutExtension}_${tag}_$name"), view, start, end, windowUs, base, counts)
            report(
                "ego-field sidecar %s, view %s (%dx%d): %s events in %d windows, visible %s; %d ms with decode".format(
                    Locale.US, sidecar.name, name, geo.width, geo.height, fmt(counts.input.sum()), counts.input.count { it > 0L },
                    fmt(counts.kept.sum()), wallMs
                )
            )
            assertTrue(counts.input.sum() > 0L)
        }
    }

    // ── 7. layer ablations as counterfactual probes (research doc §11, PC stand-in version) ──

    /**
     * Every layer of the sidecar is made visible, then hidden one at a time; A (original) and B
     * (one layer hidden) go through the same stand-in detector window by window and are paired
     * at IoU >= 0.5. The "none" ablation is the A/A zero baseline the bit-exact assignment owes.
     * The stand-in only validates the pipeline and the measures; the conclusions need MOS_S on a
     * device. Writes `<raw>_ablation_<tag>.csv` (one row per ablation per window).
     */
    @Test
    fun `hiding one layer at a time moves a stand-in detector's boxes only where that layer is`() {
        val wanted = System.getProperty("handyevent.mfSidecar").orEmpty()
        val sidecar = if (wanted.isNotEmpty()) listOf(File(wanted), File("..", wanted)).firstOrNull { it.isFile } else listOf("docs", "../docs")
            .map { File(it, "experiments/assets/2026-11-07-s4-motion-field/s4_v3_layers.json") }
            .firstOrNull { it.isFile }
        assumeTrue("needs a motion-field sidecar (the s4 asset, or -Dhandyevent.mfSidecar)", sidecar != null && (wanted.isNotEmpty() || raw.name == "s4_events.raw"))
        val tag = if (wanted.isNotEmpty()) sidecar!!.nameWithoutExtension.removeSuffix("_layers") else "v3"
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        val all = LayerSet.fromJson(sidecar!!.readText()).rebased(index.firstEventUs).showAll()
        val motion = all.rules.filterIsInstance<LayerRule.MotionField>()
        assertTrue("the sidecar carries motion-field rules", motion.isNotEmpty())
        val windowUs = motion.first().windowUs
        val base = all.baseEventTsUs
        val start = base + motion.minOf { it.t0Us }
        val end = minOf(base + motion.maxOf { it.t1Us }, start + ABLATION_WINDOWS * windowUs)
        val detector = ActivityBlobDetector(geometry.width, geometry.height)
        class Ablation(val name: String, val set: LayerSet)
        val ablations = ArrayList<Ablation>()
        ablations += Ablation("none", all)
        for (layer in all.layers) ablations += Ablation("hide ${layer.id} ${layer.name}", all.withLayerVisible(layer.id, false))
        val csv = File(outDir, "${raw.nameWithoutExtension}_ablation_$tag.csv").bufferedWriter()
        csv.write("ablation,w,start_us,a_events,b_events,a_boxes,b_boxes,matched,lost,added,mean_iou\n")
        val lines = ArrayList<String>()
        for (ab in ablations) {
            var aBoxes = 0
            var lost = 0
            var added = 0
            var matched = 0
            var iouSum = 0.0
            var aEvents = 0L
            var bEvents = 0L
            var windows = 0
            var changed = 0
            val acc = AbWindowAccumulator(windowUs = windowUs, sink = { w ->
                val a = detector.detect(w.ax, w.ay, w.aCount)
                val b = detector.detect(w.bx, w.by, w.bCount)
                val d = DetectionDiffer.diff(a, b)
                aBoxes += a.size
                lost += d.onlyA.size
                added += d.onlyB.size
                matched += d.matched.size
                iouSum += d.meanIou.toDouble() * d.matched.size
                aEvents += w.aCount
                bEvents += w.bCount
                windows++
                if (!d.unchanged) changed++
                csv.write(
                    "%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.3f\n".format(
                        Locale.US, ab.name, w.index, w.startUs, w.aCount, w.bCount, a.size, b.size, d.matched.size, d.onlyA.size, d.onlyB.size, d.meanIou
                    )
                )
            })
            acc.reset(start)
            assignedStream(index, ab.set, start, end) { xyp, ts, ids, off, n -> acc.offer(xyp, ts, ids, off, n, ab.set) }
            acc.flush(complete = false)
            val dependence = (lost + added).toDouble() / aBoxes.coerceAtLeast(1)
            val line = "ablation %-26s: %d windows, B keeps %5.1f%% of A's events, A %d boxes, lost %d, added %d, matched %d (mean IoU %.3f), changed windows %d, D = %.3f".format(
                Locale.US, ab.name, windows, bEvents * 100.0 / aEvents.coerceAtLeast(1), aBoxes, lost, added, matched,
                if (matched > 0) iouSum / matched else 0.0, changed, dependence
            )
            report(line)
            lines += line
            if (ab.name == "none") {
                assertEquals("A/A must give identical boxes", 0, lost + added)
                assertEquals("A/A must keep every event", aEvents, bEvents)
            }
        }
        csv.close()
        File(outDir, "${raw.nameWithoutExtension}_ablation_${tag}_summary.txt").writeText(lines.joinToString("\n") + "\n")
    }

    // ── 10. preprocessing strength as a swept rule parameter (research doc §11.5c) ──

    /**
     * Today's pipelines denoise and background-filter at one fixed, hard-coded strength. Here the
     * strength is a rule parameter, so each step of a sweep is a sidecar edit over the untouched
     * RAW, and the paired A/B gives the stand-in detector's dependence `D = (lost + added) / A boxes`
     * exactly, with the A/A baseline at zero. `-Dhandyevent.sweep=all` or a comma list of families:
     * `baf_support` (BAF, radius 1, dt 8 ticks, min_support 1..8), `baf_dt` (BAF, radius 1,
     * support 1, dt 64..1 ticks), `mlpf` (threshold_logit128 −128..128), `mf_scale` (the sidecar's
     * background motion-field rule with its per-window thresholds scaled 50–300 %), `mf_fixed` (the
     * same rule with one threshold for every window: the fixed strength against the adaptive one).
     * The motion-field families need a sidecar (the s4 v7+BAF asset, or `-Dhandyevent.mfSidecar`);
     * the segment is the sidecar's grid when there is one, else the noise tests' 2 s segment.
     */
    @Test
    fun `sweeping the strength of a preprocessing rule traces how much the stand-in detector depends on it`() {
        val spec = System.getProperty("handyevent.sweep").orEmpty().trim()
        assumeTrue("set -Dhandyevent.sweep=all (or a comma list of ${StrengthSweep.FAMILIES.joinToString(",")}) to run the strength sweep", spec.isNotEmpty())
        val families = StrengthSweep.families(spec)
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        val base = index.firstEventUs
        val wanted = System.getProperty("handyevent.mfSidecar").orEmpty()
        val sidecar = when {
            wanted.isNotEmpty() -> listOf(File(wanted), File("..", wanted)).firstOrNull { it.isFile }
            raw.name == "s4_events.raw" -> listOf("docs", "../docs")
                .map { File(it, "experiments/assets/2026-11-07-s4-motion-field/s4_v7baf_layers.json") }
                .firstOrNull { it.isFile }
            else -> null
        }
        val all = sidecar?.let { LayerSet.fromJson(it.readText()).rebased(base).showAll() }
        val background = StrengthSweep.backgroundRule(all)
        val needsSidecar = families.any { it.startsWith("mf_") }
        assumeTrue("the mf_* families need a sidecar with a background motion-field rule (the s4 asset or -Dhandyevent.mfSidecar)", !needsSidecar || background != null)
        val segment = StrengthSweep.segment(index, all, ABLATION_WINDOWS)
        val start = segment.start
        val end = segment.end
        val windowUs = segment.windowUs
        val points = StrengthSweep.points(families, base, all, background)

        val detector = ActivityBlobDetector(geometry.width, geometry.height)
        val tag = sidecar?.nameWithoutExtension?.removeSuffix("_layers") ?: "noise"
        val csv = File(outDir, "${raw.nameWithoutExtension}_sweep_$tag.csv").bufferedWriter()
        csv.write("family,strength,param,w,start_us,raw_events,a_events,b_events,a_boxes,b_boxes,matched,lost,added,mean_iou\n")
        val lines = ArrayList<String>()
        report(
            "strength sweep: %d windows of %d us from %d, families %s, sidecar %s".format(
                Locale.US, ((end - start) / windowUs).toInt(), windowUs, start, families.joinToString("+"), sidecar?.name ?: "none"
            )
        )
        for (p in points) {
            val dep = measureDependence(index, p.set, start, end, windowUs, detector, csv, "%s,%s,%d".format(Locale.US, p.family, p.label, p.param))
            val line = "sweep %-11s %-13s: %d windows, B keeps %5.1f%% of A, A %d boxes, B %d, lost %d, added %d, matched %d (mean IoU %.3f), changed windows %d, D = %.3f, %d ms".format(
                Locale.US, p.family, p.label, dep.windows, dep.keptShare * 100.0, dep.aBoxes, dep.bBoxes, dep.lost, dep.added, dep.matched,
                dep.meanIou, dep.changedWindows, dep.d, dep.wallMs
            )
            report(line)
            lines += line
            if (p.family == "none") {
                assertEquals("A/A must give identical boxes", 0, dep.lost + dep.added)
                assertEquals("A/A must keep every event", dep.aEvents, dep.bEvents)
            }
        }
        csv.close()
        File(outDir, "${raw.nameWithoutExtension}_sweep_${tag}_summary.txt").writeText(lines.joinToString("\n") + "\n")
    }

    /** One paired A/B pass through the shared [PairedAbProbe]; one CSV row per window after [rowPrefix]. */
    private fun measureDependence(
        index: Evt3TimeIndex,
        set: LayerSet,
        start: Long,
        end: Long,
        windowUs: Long,
        detector: ActivityBlobDetector,
        csv: java.io.Writer,
        rowPrefix: String
    ): DependenceSummary = PairedAbProbe(raw, index, geometry, windowUs, detector).measure(set, start, end) { pw ->
        val w = pw.window
        csv.write(
            "%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.3f\n".format(
                Locale.US, rowPrefix, w.index, w.startUs, w.rawCount, w.aCount, w.bCount, pw.a.size, pw.b.size, pw.diff.matched.size, pw.diff.onlyA.size, pw.diff.onlyB.size, pw.diff.meanIou
            )
        )
    }

    /** The assignment pass (ids per event, window-delayed) over `[start, end)`, every slice to [sink] in stream order. */
    private fun assignedStream(index: Evt3TimeIndex, set: LayerSet, start: Long, end: Long, sink: LayerAssigner.Sink) =
        AssignedStream.run(raw, index, geometry, set, start, end, sink)

    @Test
    fun `span-parallel decode equals the sequential decode of the whole file`() {
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        fun digest(run: ((IntArray, IntArray, Int) -> Boolean) -> Unit): Pair<Long, Long> {
            var hash = -3750763034362895579L
            var n = 0L
            run { xyp, ts, count ->
                for (i in 0 until count) {
                    hash = (hash xor xyp[i].toLong()) * 1099511628211L
                    hash = (hash xor ts[i].toLong()) * 1099511628211L
                }
                n += count
                true
            }
            return hash to n
        }
        val t0 = System.nanoTime()
        val (seqHash, seqCount) = digest { block -> decodeFrom(index.dataOffset, Evt3DecoderState.INITIAL, block) }
        val seqMs = (System.nanoTime() - t0) / 1_000_000
        val lookahead = LayerAssigner.DEFAULT_PARALLELISM
        val t1 = System.nanoTime()
        val (parHash, parCount) = digest { block -> Evt3ParallelDecoder(raw, index, lookahead).decode(Long.MIN_VALUE, block) }
        val parMs = (System.nanoTime() - t1) / 1_000_000
        assertEquals(seqCount, parCount)
        assertEquals("the span-parallel decode is the sequential decode token for token", seqHash, parHash)
        report(
            "span-parallel decode: %s events in %d index spans; sequential %d ms (%.0f Mev/s), %d spans ahead %d ms (%.0f Mev/s); identical".format(
                Locale.US, fmt(seqCount), index.entryCount, seqMs, seqCount / 1e6 / (seqMs / 1e3).coerceAtLeast(1e-3),
                lookahead, parMs, parCount / 1e6 / (parMs / 1e3).coerceAtLeast(1e-3)
            )
        )
    }

    /** Like [assignWindows] through the window-stateful API: every event comes back once, one window late. */
    private fun assignWindowsBuffered(
        index: Evt3TimeIndex, set: LayerSet, start: Long, end: Long, windowUs: Long, parallelDecode: Boolean = false,
        geo: SensorGeometry = geometry
    ): WindowCounts {
        val assigner = LayerAssigner(set, geo.width, geo.height)
        assertTrue(assigner.isWindowStateful)
        val warmFrom = start - assigner.warmUpUs
        val seek = index.locate(warmFrom)
        val n = ((end - start) / windowUs + 1).toInt()
        val input = LongArray(n)
        val kept = LongArray(n)
        var assignNanos = 0L
        var warmed = 0L
        var offered = 0L
        var emitted = 0L
        val sink = LayerAssigner.Sink { _, ts, ids, off, count ->
            emitted += count
            for (i in off until off + count) {
                val wi = ((ts[i].toLong() - start) / windowUs).toInt().coerceIn(0, n - 1)
                input[wi]++
                if (set.isLayerVisible(ids[i])) kept[wi]++
            }
        }
        val feed: (IntArray, IntArray, Int) -> Boolean = { xyp, ts, count ->
            var from = 0
            while (from < count && ts[from].toLong() < warmFrom) from++
            var warmEnd = from
            while (warmEnd < count && ts[warmEnd].toLong() < start) warmEnd++
            if (warmEnd > from) {
                assigner.warmUp(xyp, ts, from, warmEnd - from)
                warmed += warmEnd - from
            }
            var to = count
            while (to > warmEnd && ts[to - 1].toLong() >= end) to--
            if (to > warmEnd) {
                offered += to - warmEnd
                val t0 = System.nanoTime()
                assigner.offer(xyp, ts, warmEnd, to - warmEnd, sink)
                assignNanos += System.nanoTime() - t0
            }
            to == count
        }
        if (parallelDecode) Evt3ParallelDecoder(raw, index).decode(warmFrom, feed) else decodeFrom(seek.fileOffset, seek.state, feed)
        val t0 = System.nanoTime()
        assigner.flush(sink)
        assignNanos += System.nanoTime() - t0
        assertEquals("every offered event comes back exactly once", offered, emitted)
        return WindowCounts(input, kept, warmed, assigner.warmUpUs, assignNanos)
    }

    private fun assignWindows(index: Evt3TimeIndex, set: LayerSet, start: Long, end: Long, windowUs: Long): WindowCounts {
        val assigner = LayerAssigner(set, geometry.width, geometry.height)
        val warmFrom = start - assigner.warmUpUs
        val seek = index.locate(warmFrom)
        val n = ((end - start) / windowUs + 1).toInt()
        val input = LongArray(n)
        val kept = LongArray(n)
        var ids = IntArray(0)
        var assignNanos = 0L
        var warmed = 0L
        decodeFrom(seek.fileOffset, seek.state) { xyp, ts, count ->
            var from = 0
            while (from < count && ts[from].toLong() < warmFrom) from++
            var warmEnd = from
            while (warmEnd < count && ts[warmEnd].toLong() < start) warmEnd++
            if (warmEnd > from) {
                assigner.warmUp(xyp, ts, from, warmEnd - from)
                warmed += warmEnd - from
            }
            var to = count
            while (to > warmEnd && ts[to - 1].toLong() >= end) to--
            if (to > warmEnd) {
                if (ids.size < to) ids = IntArray(to)
                val t0 = System.nanoTime()
                assigner.assign(xyp, ts, warmEnd, to - warmEnd, ids)
                assignNanos += System.nanoTime() - t0
                for (i in warmEnd until to) {
                    val wi = ((ts[i].toLong() - start) / windowUs).toInt().coerceIn(0, n - 1)
                    input[wi]++
                    if (set.isLayerVisible(ids[i])) kept[wi]++
                }
            }
            to == count
        }
        return WindowCounts(input, kept, warmed, assigner.warmUpUs, assignNanos)
    }

    /** The three files `tools/evt3_layers.py parity <prefix>` reads. */
    private fun writeParity(prefix: File, set: LayerSet, start: Long, end: Long, windowUs: Long, base: Long, counts: WindowCounts) {
        File(prefix.path + "_layers.json").writeText(set.toJson())
        File(prefix.path + "_segment.json").writeText(
            AbProbeLog.encode(
                linkedMapOf(
                    "raw" to raw.name, "start_us" to start, "end_us" to end, "window_us" to windowUs,
                    "base_event_ts_us" to base, "input" to counts.input.sum(), "kept" to counts.kept.sum(),
                    "warm_up_us" to counts.warmUpUs
                )
            )
        )
        File(prefix.path + "_windows.csv").bufferedWriter().use { wr ->
            wr.write("w,start_us,input,kept\n")
            for (i in counts.input.indices) {
                if (counts.input[i] == 0L) continue
                wr.write("$i,${start + i * windowUs},${counts.input[i]},${counts.kept[i]}\n")
            }
        }
    }

    /** Decodes token-aligned chunks from [offset] with [state]; [block] returns false to stop. */
    private fun decodeFrom(offset: Long, state: Evt3DecoderState, block: (IntArray, IntArray, Int) -> Boolean) {
        val decoder = Evt3Decoder()
        decoder.restoreState(state)
        val buf = ByteArray(CHUNK)
        val xyp = IntArray(CHUNK / 2 * 12)
        val ts = IntArray(CHUNK / 2 * 12)
        RandomAccessFile(raw, "r").use { raf ->
            raf.seek(offset)
            while (true) {
                val n = raf.read(buf)
                if (n <= 0) break
                val even = n and 1.inv()
                if (even == 0) break
                val count = decoder.decode(buf, even, xyp, ts)
                if (!block(xyp, ts, count)) break
                if (n != even) raf.seek(raf.filePointer - 1)
            }
        }
    }

    private fun report(line: String) {
        println("[real-data] $line")
        File(outDir, "${raw.nameWithoutExtension}_report.txt").appendText(line + "\n")
    }

    private fun fmt(n: Long): String = String.format(Locale.US, "%,d", n)

    private companion object {
        const val CHUNK = 256 * 1024
        /** Windows of the motion-field grid the ablation probe runs over (2 s at 40 ms). */
        const val ABLATION_WINDOWS = 50L
    }
}
