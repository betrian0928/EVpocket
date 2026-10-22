package com.example.handyevent

import androidx.test.ext.junit.runners.AndroidJUnit4
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Fixed synthetic event streams through the Kotlin reference and the JNI window loop:
 * identical windows (bounds, node order, position and polarity bits) and counters, then an
 * ABBA timing of the two paths. No camera, no USB, no model; timing is device-specific and
 * only comparable within one run.
 */
@RunWith(AndroidJUnit4::class)
class DagrLiveInputDeviceTest {
    private fun roi(rotation: Int, box: AlgorithmBox) = DagrLiveRoi(CommonViewRoi(2, 1, SensorGeometry(640, 480),
        SensorGeometry(1280, 720), AlgorithmBox(0f, 0f, 640f, 480f), box), rotation)

    /** Deterministic stream in 16 KiB-chunk-sized batches: ~2.4M events/s with backward and
     * duplicate timestamps, >50 ms gaps, a 32-bit wrap, and out-of-sensor coordinates. */
    private class Stream(seed: Long, val events: Int, firstTimestamp: Long, wrap: Boolean) {
        val xyp = IntArray(events); val ts = IntArray(events); val cuts: IntArray
        init {
            var s = seed
            fun next(): Int { s = s * 6364136223846793005L + 1442695040888963407L; return (s ushr 33).toInt() }
            fun uniform(bound: Int) = ((next().toLong() and 0xffffffffL) % bound).toInt()
            var t = if (wrap) (0xFFFF_FFFFL - 30_000L) else firstTimestamp
            for (i in 0 until events) {
                val r = uniform(10_000)
                val emitted = when {
                    r < 3 -> t - 1 - uniform(2_000_000_000)            // backward: rejected by the unwrapper
                    r < 300 -> t                                        // duplicate timestamp
                    r < 302 -> { t += 50_000 + uniform(120_000); t }    // gap of one or more windows
                    else -> { t += uniform(2); t }                      // ~0.4 us mean spacing
                }
                ts[i] = emitted.toInt()
                val x = if (uniform(50) == 0) uniform(1400) else uniform(1280)
                val y = if (uniform(50) == 0) uniform(800) else uniform(720)
                xyp[i] = (x shl 11) or (y shl 1) or (next() and 1)
            }
            val list = ArrayList<Int>(); var at = 0
            while (at < events) { list.add(at); at += 300 + uniform(7_900) }
            list.add(events); cuts = list.toIntArray()
        }
    }

    private data class Run(val windows: List<DagrLiveWindow>, val stats: DagrLiveWindowBuilderStats, val ns: Long)

    private fun run(stream: Stream, roi: DagrLiveRoi, capacity: Int, native: Boolean, breakAt: Int,
                    skipOverflowMapping: Boolean = false): Run {
        val builder = DagrLiveWindowBuilder(capacity, native, skipOverflowMapping)
        builder.reset(roi.regions.eventGeneration)
        val windows = ArrayList<DagrLiveWindow>()
        val started = System.nanoTime()
        for (k in 0 until stream.cuts.size - 1) {
            if (k == breakAt) builder.reset(roi.regions.eventGeneration)   // stream break / reconnect
            val begin = stream.cuts[k]
            builder.offer(stream.xyp, stream.ts, begin, stream.cuts[k + 1] - begin, roi, k.toLong(), windows::add)
        }
        return Run(windows, builder.stats(), System.nanoTime() - started)
    }

    private fun assertSame(label: String, a: Run, b: Run) {
        assertEquals("$label window count", a.windows.size, b.windows.size)
        for ((k, pair) in a.windows.zip(b.windows).withIndex()) {
            val (x, y) = pair
            assertEquals("$label window $k generation", x.generation, y.generation)
            assertEquals("$label window $k start", x.startUs, y.startUs)
            assertEquals("$label window $k end", x.endUs, y.endUs)
            assertEquals("$label window $k received", x.receivedNs, y.receivedNs)
            assertArrayEquals("$label window $k positions", x.positions.map { it.toRawBits() }.toIntArray(),
                y.positions.map { it.toRawBits() }.toIntArray())
            assertArrayEquals("$label window $k polarity", x.polarity.map { it.toRawBits() }.toIntArray(),
                y.polarity.map { it.toRawBits() }.toIntArray())
        }
        val sa = a.stats; val sb = b.stats
        assertEquals("$label counters", listOf(sa.eventsOffered, sa.eventsInRoi, sa.eventsOutsideRoi, sa.eventsOverflowed,
            sa.invalidTimestamps, sa.windowsEmitted, sa.windowsRejected, sa.maxWindowNodes.toLong(), sa.lastWindowNodes.toLong()),
            listOf(sb.eventsOffered, sb.eventsInRoi, sb.eventsOutsideRoi, sb.eventsOverflowed,
                sb.invalidTimestamps, sb.windowsEmitted, sb.windowsRejected, sb.maxWindowNodes.toLong(), sb.lastWindowNodes.toLong()))
    }

    @Test
    fun nativeWindowLoopMatchesKotlinReferenceBitwise() {
        val streams = listOf(Stream(0xDA6, 400_000, 0L, wrap = false), Stream(0x7E5, 400_000, 0x7FFF_F000L, wrap = false),
            Stream(0x11, 300_000, 0L, wrap = true))
        val boxes = listOf(AlgorithmBox(0f, 0f, 1280f, 720f), AlgorithmBox(100.5f, 50.25f, 900.75f, 700.5f),
            AlgorithmBox(640f, 360f, 641f, 361f))
        var checked = 0
        val summary = JSONArray()
        for ((si, stream) in streams.withIndex()) for (box in boxes) for (rotation in listOf(0, 90, 180, 270))
            for (capacity in listOf(150_000, 4_096)) {
                val region = roi(rotation, box)
                val reference = run(stream, region, capacity, native = false, breakAt = stream.cuts.size / 2)
                val native = run(stream, region, capacity, native = true, breakAt = stream.cuts.size / 2)
                assertSame("stream $si box $box rotation $rotation capacity $capacity", reference, native)
                checked++
                if (rotation == 90 && capacity == 4_096) summary.put(JSONObject().put("stream", si).put("box", box.toString())
                    .put("windows", reference.windows.size).put("emptyWindows", reference.windows.count { it.polarity.isEmpty() })
                    .put("rejected", reference.stats.windowsRejected).put("invalid", reference.stats.invalidTimestamps)
                    .put("inRoi", reference.stats.eventsInRoi).put("outsideRoi", reference.stats.eventsOutsideRoi)
                    .put("overflowed", reference.stats.eventsOverflowed))
            }
        // Empty and overflowing windows both occurred somewhere in the sweep.
        assertTrue(summary.length() > 0)
        println("DAGR_LIVE_INPUT_PARITY_JSON " + JSONObject().put("configurations", checked).put("bitwiseIdentical", true)
            .put("samples", summary))
    }

    /** No random gaps/invalid timestamps in this benchmark: they would reset the window
     * before saturation and accidentally benchmark only the unsaturated branch. Both
     * workloads use the same coordinates and batch cuts; only event spacing differs. */
    @Test
    fun overflowMappingCandidateParityAndAbba() {
        val region = roi(90, AlgorithmBox(100.5f, 50.25f, 900.75f, 700.5f))
        for (overload in listOf(false, true)) {
            val stream = Stream(0x0F10, 1_200_001, 0L, wrap = false)
            for (i in stream.ts.indices) stream.ts[i] = if (overload) i / 10 else i * 10
            // Close the last observed window, exercising recovery after saturation.
            stream.ts[stream.ts.lastIndex] += 50_000
            for (candidate in listOf(false, true)) run(stream, region, 150_000, false, -1, candidate)
            repeat(3) { group ->
                val legs = listOf(false, true, true, false)
                val runs = legs.map { run(stream, region, 150_000, false, -1, it) }
                runs.drop(1).forEachIndexed { k, result -> assertSame("overload=$overload group=$group leg=${k + 1}", runs[0], result) }
                val reference = runs[0]
                if (overload) {
                    assertTrue("benchmark must hit shortcut", reference.stats.eventsOverflowed > 0)
                    assertTrue(reference.stats.windowsRejected > 0)
                } else {
                    assertEquals(0L, reference.stats.eventsOverflowed)
                    assertEquals(0L, reference.stats.windowsRejected)
                }
                assertTrue("benchmark must also emit accepted windows", reference.stats.windowsEmitted > 0)
                val rows = JSONArray()
                runs.forEachIndexed { k, r -> rows.put(JSONObject().put("leg", k)
                    .put("skipOverflowMapping", legs[k]).put("ns", r.ns).put("offerNs", r.stats.offerNs)
                    .put("copyNs", r.stats.copyNs).put("emitNs", r.stats.emitNs)) }
                println("DAGR_OVERFLOW_MAPPING_ABBA_JSON " + JSONObject().put("group", group)
                    .put("overload", overload).put("events", stream.events).put("capacity", 150_000)
                    .put("bitwiseIdentical", true).put("overflowed", reference.stats.eventsOverflowed)
                    .put("outsideRoi", reference.stats.eventsOutsideRoi).put("windows", reference.stats.windowsEmitted)
                    .put("rejected", reference.stats.windowsRejected).put("legs", rows)
                    .put("referenceOverCandidate", (runs[0].ns.toDouble() + runs[3].ns) / (runs[1].ns.toDouble() + runs[2].ns))
                    .put("scope", "Kotlin builder only; includes window copies; no USB, queue, model or thermal conclusion"))
            }
        }
    }

    @Test
    fun abbaTimingOfKotlinVersusNativeWindowLoop() {
        val stream = Stream(0xABBA, 2_400_000, 0L, wrap = false)   // ~1 s of a saturating sensor
        val region = roi(90, AlgorithmBox(100.5f, 50.25f, 900.75f, 700.5f))
        val legs = listOf(false, true, true, false)
        val runs = legs.map { native -> run(stream, region, 150_000, native, breakAt = -1) }
        for (k in 1 until runs.size) assertSame("leg $k vs leg 0", runs[0], runs[k])
        val rows = JSONArray()
        runs.forEachIndexed { k, r -> rows.put(JSONObject().put("leg", k).put("path", if (legs[k]) "native" else "kotlin")
            .put("ns", r.ns).put("eventsPerSecond", stream.events * 1e9 / r.ns).put("windows", r.windows.size)
            .put("nodes", r.stats.eventsInRoi).put("copyNs", r.stats.copyNs)) }
        val kotlinNs = (runs[0].ns + runs[3].ns) / 2.0; val nativeNs = (runs[1].ns + runs[2].ns) / 2.0
        println("DAGR_LIVE_INPUT_ABBA_JSON " + JSONObject().put("events", stream.events).put("batches", stream.cuts.size - 1)
            .put("legs", rows).put("kotlinOverNative", kotlinNs / nativeNs)
            .put("scope", "window building only (unwrap, ROI mapping, fill, window copies); no USB, no queue, no inference"))
    }
}
