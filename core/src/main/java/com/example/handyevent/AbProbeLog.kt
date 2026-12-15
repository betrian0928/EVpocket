package com.example.handyevent

import java.io.BufferedWriter
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStreamWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.abs

/**
 * JSON Lines record of one paired detector A/B session, written next to the recording in
 * `probe/ab_<stamp>.jsonl`. Every line is one object with a `type`:
 *
 * - `header`: once; source file, window and detector settings, the association engine's config.
 * - `layers`: whenever the [LayerSet] a window's B side was derived from changes; the full
 *   `layers.json` document is embedded, so the file stands on its own.
 * - `window`: one per detector window; both sides' detections, both engines' identities with
 *   their held/observed flag, the A↔B pairings, the gap episodes resolved in that window and
 *   the open gaps still running, plus timings and the drop counter.
 *
 * Times are sensor microseconds, as everywhere in playback. The PC side (`tools/ab_probe_survival.py`)
 * only needs the `gaps` arrays to draw identity survival against gap length.
 */
class AbProbeLog(val file: File) : AutoCloseable {

    /** Already-serialised JSON to be embedded verbatim. */
    class Raw(val json: String)

    companion object {
        const val VERSION = 1
        const val DIRECTORY_NAME = "probe"
        private const val FLUSH_EVERY = 25

        fun newFile(recordingDir: File, nowMillis: Long = System.currentTimeMillis()): File {
            val dir = File(recordingDir, DIRECTORY_NAME)
            dir.mkdirs()
            val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date(nowMillis))
            var candidate = File(dir, "ab_$stamp.jsonl")
            var n = 1
            while (candidate.exists()) {
                candidate = File(dir, "ab_${stamp}_$n.jsonl")
                n++
            }
            return candidate
        }

        fun encode(value: Any?): String = encode(value, StringBuilder()).toString()

        fun encode(value: Any?, sb: StringBuilder): StringBuilder {
            when (value) {
                null -> sb.append("null")
                is Raw -> sb.append(value.json)
                is String -> sb.append(MiniJson.quote(value))
                is Boolean -> sb.append(value)
                is Int, is Long, is Short, is Byte -> sb.append(value)
                is Float -> number(sb, value.toDouble())
                is Double -> number(sb, value)
                is Enum<*> -> sb.append(MiniJson.quote(value.name))
                is Map<*, *> -> {
                    sb.append('{')
                    var first = true
                    for ((k, v) in value) {
                        if (!first) sb.append(',')
                        first = false
                        sb.append(MiniJson.quote(k.toString())).append(':')
                        encode(v, sb)
                    }
                    sb.append('}')
                }
                is Iterable<*> -> {
                    sb.append('[')
                    var first = true
                    for (v in value) {
                        if (!first) sb.append(',')
                        first = false
                        encode(v, sb)
                    }
                    sb.append(']')
                }
                is FloatArray -> encode(value.asList(), sb)
                is LongArray -> encode(value.asList(), sb)
                is IntArray -> encode(value.asList(), sb)
                else -> sb.append(MiniJson.quote(value.toString()))
            }
            return sb
        }

        private fun number(sb: StringBuilder, d: Double) {
            when {
                d.isNaN() || d.isInfinite() -> sb.append("null")
                d == Math.rint(d) && abs(d) < 1e15 -> sb.append(d.toLong())
                else -> sb.append(String.format(Locale.US, "%.4f", d).trimEnd('0').trimEnd('.'))
            }
        }

        private fun box(b: AlgorithmBox) = listOf(b.x1, b.y1, b.x2, b.y2)

        private fun detection(d: AlgorithmDetection) = linkedMapOf("s" to d.score, "box" to box(d.box))

        private fun track(t: IdentityProbe.Track) = linkedMapOf(
            "id" to t.id,
            "st" to t.state,
            "obs" to t.observed,
            "s" to t.score,
            "box" to box(t.box),
            "first" to t.firstSeenUs,
            "seen" to t.lastSeenUs,
            "hits" to t.hits
        )

        private fun identity(f: IdentityProbe.Frame) = linkedMapOf(
            "skipped" to f.skipped,
            "restarted" to f.restarted,
            "contig" to f.contiguous,
            "a" to f.tracksA.map(::track),
            "b" to f.tracksB.map(::track),
            "pairs" to f.pairings.map { linkedMapOf("a" to it.aId, "b" to it.bId, "iou" to it.iou) },
            "gaps" to f.episodes.map {
                linkedMapOf(
                    "a" to it.aId,
                    "b0" to it.bIdBefore,
                    "b1" to it.bIdAfter,
                    "gap_us" to it.gapUs,
                    "at" to it.resolvedAtUs,
                    "outcome" to it.outcome,
                    "contig" to it.contiguous,
                    "edit" to it.editCovered
                )
            },
            "open" to f.openGaps.map {
                linkedMapOf(
                    "a" to it.aId,
                    "b" to it.bId,
                    "since" to it.sinceUs,
                    "a_obs" to it.aObserved,
                    "edit" to it.editCovered,
                    "contig" to it.contiguous
                )
            },
            "tr_a" to f.transitionsA.map { "${it.type.name}:${it.globalId}" },
            "tr_b" to f.transitionsB.map { "${it.type.name}:${it.globalId}" },
            "totals" to linkedMapOf(
                "survived" to f.survived,
                "switched" to f.switched,
                "lost" to f.lost,
                "unpaired" to f.unpaired,
                "restarts" to f.restarts
            )
        )
    }

    private val writer = BufferedWriter(
        OutputStreamWriter(FileOutputStream(file, false), Charsets.UTF_8), 1 shl 16
    )
    private var closed = false

    var windows: Long = 0L
        private set
    var lines: Long = 0L
        private set

    fun header(fields: Map<String, Any?>) {
        val record = LinkedHashMap<String, Any?>()
        record["type"] = "header"
        record["version"] = VERSION
        record["written_at"] = SimpleDateFormat("yyyy-MM-dd HH:mm:ss Z", Locale.US).format(Date())
        record.putAll(fields)
        line(record)
    }

    /** The layer set in force from window [beforeWindow] on; null means no sidecar was loaded. */
    fun layers(beforeWindow: Int, layers: LayerSet?) {
        // `toJson()` is the pretty-printed sidecar text; re-encode it so the record stays one line.
        val document = layers?.let { MiniJson.parse(it.toJson()) }
        line(
            linkedMapOf(
                "type" to "layers",
                "before_w" to beforeWindow,
                "identity" to (layers?.isIdentity ?: true),
                "layers" to document
            )
        )
    }

    fun window(
        window: MosAbWindow,
        detectionsA: List<AlgorithmDetection>,
        detectionsB: List<AlgorithmDetection>,
        inferenceMsA: Long,
        inferenceMsB: Long,
        droppedPairs: Long,
        identity: IdentityProbe.Frame?,
        probeFailures: Int
    ) {
        val record = linkedMapOf<String, Any?>(
            "type" to "window",
            "w" to window.index,
            "t0" to window.startUs,
            "t1" to window.endUs,
            "first" to window.firstEventUs,
            "last" to window.lastEventUs,
            "complete" to window.complete,
            "raw" to window.rawCount,
            "stride" to window.stride,
            "na" to window.aCount,
            "nb" to window.bCount,
            "na_by_layer" to layerCounts(window.aLayer),
            "ms" to listOf(inferenceMsA, inferenceMsB),
            "dropped" to droppedPairs,
            "det_a" to detectionsA.map(::detection),
            "det_b" to detectionsB.map(::detection),
            "id" to identity?.let(::identity)
        )
        if (probeFailures > 0) record["probe_failures"] = probeFailures
        line(record)
        windows++
        if (windows % FLUSH_EVERY == 0L) writer.flush()
    }

    /** How many of the window's A events the assignment pass gave to each layer (`"0"` = base). */
    private fun layerCounts(ids: IntArray): Map<String, Int> {
        if (ids.isEmpty()) return emptyMap()
        val counts = java.util.TreeMap<Int, Int>()
        for (id in ids) counts[id] = (counts[id] ?: 0) + 1
        return counts.entries.associateTo(LinkedHashMap()) { it.key.toString() to it.value }
    }

    private fun line(record: Map<String, Any?>) {
        check(!closed) { "log closed" }
        writer.write(encode(record))
        writer.newLine()
        lines++
    }

    override fun close() {
        if (closed) return
        closed = true
        writer.flush()
        writer.close()
    }
}
