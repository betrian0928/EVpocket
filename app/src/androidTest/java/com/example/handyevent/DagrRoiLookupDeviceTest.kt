package com.example.handyevent

import android.os.PowerManager
import android.os.Process
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.io.RandomAccessFile
import java.security.MessageDigest

/** Actual recorded event order and saved ROI; no model, USB or live/thermal acceptance. */
@RunWith(AndroidJUnit4::class)
class DagrRoiLookupDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private val session = "20260907_175739"
    private val folder get() = File(context.filesDir, "recordings/$session")
    private fun anchor() = JSONObject(File(folder, "meta.json").readText()).getLong("event_ts_at_start_us")
    private fun roi(): Pair<DagrLiveRoi, String> {
        val saved = (SavedCommonRoiStore(context).load() as? SavedCommonRoiLoadResult.Loaded)?.profile
            ?: error("Recorded benchmark requires the actual saved ROI")
        return DagrLiveRoi(CommonViewRoi(1, 1, saved.geometry.rgb.source, saved.geometry.event,
            saved.rgb, saved.event), saved.geometry.eventRotation) to SavedCommonRoiCodec.encode(saved)
    }

    private fun raw() = RandomAccessFile(File(folder, "events.raw"), "r").also { f ->
        while (f.readLine() != "% end") check(f.filePointer < 4096) { "Invalid RAW header" }
    }

    private class Hash {
        private val digest = MessageDigest.getInstance("SHA-256")
        private val buffer = ByteArray(16_384)
        private var filled = 0
        fun integer(value: Int) {
            if (filled + 4 > buffer.size) flush()
            for (shift in 0..24 step 8) buffer[filled++] = (value ushr shift).toByte()
        }
        private fun flush() { digest.update(buffer, 0, filled); filled = 0 }
        fun finish(): String { flush(); return digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) } }
    }

    private data class WindowHash(val generation: Long, val start: Long, val end: Long,
                                  val received: Long, val nodes: Int, val positions: String, val polarity: String) {
        fun json() = JSONObject().put("generation", generation).put("startUs", start).put("endUs", end)
            .put("receivedNs", received).put("nodes", nodes).put("positionsSha256LE", positions)
            .put("polaritySha256LE", polarity)
    }

    private fun hash(window: DagrLiveWindow): WindowHash {
        val p = Hash(); window.positions.forEach { p.integer(it.toRawBits()) }
        val s = Hash(); window.polarity.forEach { s.integer(it.toRawBits()) }
        return WindowHash(window.generation, window.startUs, window.endUs, window.receivedNs,
            window.polarity.size, p.finish(), s.finish())
    }

    private fun counters(s: DagrLiveWindowBuilderStats) = s.copy(offerNs = 0, copyNs = 0, emitNs = 0)
    private fun statsJson(s: DagrLiveWindowBuilderStats) = JSONObject()
        .put("eventsOffered", s.eventsOffered).put("eventsInRoi", s.eventsInRoi)
        .put("eventsOutsideRoi", s.eventsOutsideRoi).put("eventsOverflowed", s.eventsOverflowed)
        .put("invalidTimestamps", s.invalidTimestamps).put("windowsEmitted", s.windowsEmitted)
        .put("windowsRejected", s.windowsRejected).put("maxWindowNodes", s.maxWindowNodes)
        .put("lastWindowNodes", s.lastWindowNodes).put("builderNs", s.offerNs - s.emitNs)
        .put("offerNs", s.offerNs).put("copyNs", s.copyNs).put("emitNs", s.emitNs)

    @Test fun entireSecondRecordingKeepsEveryWindowHashAndOverflowCounter() {
        val (region, encoded) = roi()
        val a = DagrLiveWindowBuilder().also { it.reset(1) }
        val b = DagrLiveWindowBuilder(roiLookup = true).also { it.reset(1) }
        val expected = mutableListOf<WindowHash>(); val actual = mutableListOf<WindowHash>()
        val decoder = Evt3Decoder(anchor())
        var total = 0L; var batch = 0L
        raw().use { file ->
            val bytes = ByteArray(16_384); val x = IntArray(150_000); val t = IntArray(150_000)
            while (true) {
                val read = file.read(bytes); if (read < 0) break
                val n = decoder.decode(bytes, read, x, t)
                a.offer(x, t, n, region, batch) { expected.add(hash(it)) }
                b.offer(x, t, n, region, batch) { actual.add(hash(it)) }
                total += n; batch++
            }
        }
        assertEquals(149_527_776L, total)
        assertEquals(expected, actual)
        assertEquals(counters(a.stats()), counters(b.stats()))
        assertTrue("must exercise actual overflow", a.stats().windowsRejected > 0)
        val result = JSONObject().put("session", session).put("savedRoi", encoded).put("decodedEvents", total)
            .put("allWindowHashesEqual", true).put("allCountersEqual", true)
            .put("hashFormat", "SHA-256 of each Float raw bits in little endian, event insertion order")
            .put("reference", statsJson(a.stats())).put("candidate", statsJson(b.stats()))
            .put("roiLookupBytes", b.roiLookupBytes).put("windows", JSONArray(expected.map { it.json() }))
            .put("scope", "complete original RAW decoder and builder parity; sequential arms are not a speedup measurement")
        File(context.filesDir, "dagr-roi-lookup-full-parity.json").writeText(result.toString(2))
        println("DAGR_ROI_LOOKUP_FULL_PARITY events=$total windows=${expected.size} rejected=${a.rejectedWindows}")
    }

    private data class Batch(val x: IntArray, val t: IntArray)
    private data class Run(val stats: DagrLiveWindowBuilderStats, val windows: List<WindowHash>, val row: JSONObject)

    @Test fun recordedBuilderFortyAlternatingPairsWithFifteenSameArmControls() {
        val (region, encoded) = roi()
        val origin = anchor()
        val decoder = Evt3Decoder(origin)
        val batches = mutableListOf<Batch>()
        var events = 0L
        raw().use { file ->
            val bytes = ByteArray(16_384); val x = IntArray(150_000); val t = IntArray(150_000)
            while (true) {
                val read = file.read(bytes); check(read > 0)
                val n = decoder.decode(bytes, read, x, t)
                if (n == 0) continue
                batches.add(Batch(x.copyOf(n), t.copyOf(n))); events += n
                check(events <= 12_000_000L) { "Bounded decoded fragment exceeded 96 MB" }
                if (t[n - 1].toLong() >= origin + 1_250_000L) break
            }
        }
        val inputHash = Hash()
        batches.forEach { batch -> batch.x.indices.forEach { i -> inputHash.integer(batch.x[i]); inputHash.integer(batch.t[i]) } }
        val inputSha = inputHash.finish()
        val power = context.getSystemService(PowerManager::class.java)
        fun run(enabled: Boolean): Run {
            val windows = mutableListOf<DagrLiveWindow>()
            val builder = DagrLiveWindowBuilder(roiLookup = enabled).also { it.reset(1) }
            val before = power.currentThermalStatus
            assertTrue("Need below severe before builder comparison", before < 3)
            val cpu = Process.getElapsedCpuTime()
            val gc = android.os.Debug.getRuntimeStat("art.gc.gc-count")?.toLongOrNull() ?: -1L
            val started = System.nanoTime()
            batches.forEachIndexed { batch, data -> builder.offer(data.x, data.t, data.x.size,
                region, batch.toLong(), windows::add) }
            val elapsed = System.nanoTime() - started
            val cpuMs = Process.getElapsedCpuTime() - cpu
            val gcCount = (android.os.Debug.getRuntimeStat("art.gc.gc-count")?.toLongOrNull() ?: -1L) - gc
            val after = power.currentThermalStatus
            val stats = builder.stats()
            // Hashing is outside the timed builder runs; both arms still allocate/copy
            // every completed window as production does. No explicit GC or event filtering.
            val hashes = windows.map(::hash)
            val row = statsJson(stats).put("enabled", enabled).put("elapsedNs", elapsed)
                .put("cpuMs", cpuMs).put("gcCount", gcCount).put("thermalBefore", before)
                .put("thermalAfter", after).put("roiLookupBytes", builder.roiLookupBytes)
                .put("windows", JSONArray(hashes.map { it.json() }))
            assertTrue("Need below severe after builder comparison", after < 3)
            return Run(stats, hashes, row)
        }
        val reference = run(false)
        assertTrue(reference.windows.isNotEmpty())
        fun verify(r: Run) {
            assertEquals(reference.windows, r.windows)
            assertEquals(counters(reference.stats), counters(r.stats))
        }
        repeat(8) { verify(run(it % 2 == 0)) }
        val pairs = JSONArray()
        fun save(complete: Boolean) {
            File(context.filesDir, "dagr-roi-lookup-paired.json").writeText(JSONObject()
                .put("session", session).put("savedRoi", encoded).put("complete", complete)
                .put("decodedEvents", events).put("decodedBatchCount", batches.size)
                .put("decodedInputSha256LE", inputSha).put("firstEventUs", batches.first().t.first())
                .put("lastEventUs", batches.last().t.last()).put("windowUs", 50_000).put("capacity", 150_000)
                .put("allWindowHashesEqual", true).put("allCountersEqual", true)
                .put("pairedSamples", pairs)
                .put("scope", "same decoded recorded prefix and saved ROI; 40 alternating AB/BA pairs, 15 AA controls; builder includes first-use table construction and completed-window copies, excludes decoding, post-run hashes, model and live USB")
                .toString(2))
        }
        for (control in listOf(false, true)) repeat(if (control) 15 else 40) { pair ->
            val arms = if (control) listOf(false, false) else if (pair % 2 == 0) listOf(false, true) else listOf(true, false)
            val rows = JSONArray()
            for (enabled in arms) { val r = run(enabled); verify(r); rows.put(r.row) }
            pairs.put(JSONObject().put("controlAA", control).put("pair", pair).put("samples", rows))
            if (pair % 10 == 0) { save(false); println("DAGR_ROI_LOOKUP_PAIR control=$control pair=$pair") }
        }
        save(true)
        println("DAGR_ROI_LOOKUP_PAIRED events=$events windows=${reference.windows.size} allHashesEqual=true")
    }
}
