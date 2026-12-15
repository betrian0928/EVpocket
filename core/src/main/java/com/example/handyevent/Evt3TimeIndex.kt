package com.example.handyevent

import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.io.RandomAccessFile

/**
 * Seek index for an EVT3 RAW file.
 *
 * The decoder is stateful (current Y, vector base X and polarity, the 24-bit time base and its
 * wrap epoch), so a file cannot be entered at an arbitrary byte. This index records, roughly
 * every [stepUs] of recording time, the byte offset of a TIME_HIGH token at which the high time
 * bits change, together with the complete decoder state *before* that token. Restoring that
 * state and decoding from that byte reproduces exactly the events a sequential decode would have
 * produced from the same point; `Evt3TimeIndexTest` checks that parity.
 *
 * Every entry label is a lower bound on the timestamp of every event at or after its offset and
 * a strict upper bound on every event before it. That is what makes "largest label ≤ target,
 * then skip events older than target" an exact seek rather than an approximate one.
 *
 * The index lives in a sidecar (`events.idx`) next to `events.raw`. The RAW file is never
 * modified, and a sidecar whose RAW length or data offset no longer matches is ignored.
 */
class Evt3TimeIndex private constructor(
    val rawLength: Long,
    val dataOffset: Long,
    val stepUs: Long,
    /** Timestamp of the first decoded event, in the decoder's monotonic µs timeline. */
    val firstEventUs: Long,
    val lastEventUs: Long,
    val eventCount: Long,
    private val labels: LongArray,
    private val offsets: LongArray,
    private val stateTs: LongArray,
    private val statePacked: IntArray
) {
    val entryCount: Int get() = labels.size
    val durationUs: Long get() = (lastEventUs - firstEventUs).coerceAtLeast(0L)

    class SeekPoint(val fileOffset: Long, val state: Evt3DecoderState, val labelUs: Long)

    /** Where to resume decoding so that every event with timestamp ≥ [targetUs] is still ahead. */
    fun locate(targetUs: Long): SeekPoint {
        val best = entryAtOrBefore(targetUs)
        if (best < 0) return SeekPoint(dataOffset, Evt3DecoderState.INITIAL, Long.MIN_VALUE)
        return seekPointAt(best)
    }

    /** The last entry whose label is ≤ [targetUs], or -1 when every entry is later. */
    fun entryAtOrBefore(targetUs: Long): Int {
        var lo = 0
        var hi = labels.size - 1
        var best = -1
        while (lo <= hi) {
            val mid = (lo + hi) ushr 1
            if (labels[mid] <= targetUs) {
                best = mid
                lo = mid + 1
            } else {
                hi = mid - 1
            }
        }
        return best
    }

    /** Entry [i] as a seek point: its byte offset, the decoder state before that byte, its label. */
    fun seekPointAt(i: Int): SeekPoint = SeekPoint(offsets[i], stateAt(i), labels[i])

    /** The first byte after entry [i]'s span: the next entry's offset, or the end of the file. */
    fun spanEndAt(i: Int): Long = if (i + 1 < offsets.size) offsets[i + 1] else rawLength

    fun labelAt(index: Int): Long = labels[index]

    /** Byte offset of entry [index] (what [seekPointAt] resumes at), without building its decoder state. */
    fun offsetAt(index: Int): Long = offsets[index]

    private fun stateAt(i: Int): Evt3DecoderState {
        val packed = statePacked[i]
        val ts = stateTs[i]
        return Evt3DecoderState(
            currentY = packed and 0x7FF,
            baseX = (packed ushr 11) and 0xFFF,
            basePolarity = (packed ushr 23) and 1,
            timeHigh = (ts ushr 12) and 0xFFF,
            timeLow = ts and 0xFFF,
            timeHighEpoch = (ts ushr 24) shl 24,
            hasTimeBase = (packed ushr 24) and 1 == 1
        )
    }

    /** Writes the sidecar atomically (temp file + rename). */
    fun save(file: File) {
        val tmp = File(file.parentFile, file.name + ".tmp")
        DataOutputStream(BufferedOutputStream(FileOutputStream(tmp))).use { out ->
            out.writeInt(MAGIC)
            out.writeInt(VERSION)
            out.writeLong(rawLength)
            out.writeLong(dataOffset)
            out.writeLong(stepUs)
            out.writeLong(firstEventUs)
            out.writeLong(lastEventUs)
            out.writeLong(eventCount)
            out.writeInt(labels.size)
            for (i in labels.indices) {
                out.writeLong(labels[i])
                out.writeLong(offsets[i])
                out.writeLong(stateTs[i])
                out.writeInt(statePacked[i])
            }
        }
        if (!tmp.renameTo(file)) {
            file.delete()
            if (!tmp.renameTo(file)) throw IOException("cannot replace ${file.name}")
        }
    }

    companion object {
        const val DEFAULT_STEP_US = 20_000L
        private const val MAGIC = 0x48454958          // "HEIX"
        private const val VERSION = 1
        private const val SCAN_CHUNK = 1 shl 20
        private const val WRAP_US = 1L shl 24
        private const val END_MARKER = "% end\n"

        /** Byte offset where EVT3 tokens start: just after the ASCII header's `% end` line. */
        fun rawDataOffset(file: File): Long {
            val header = ByteArray(4096)
            val n = file.inputStream().use { it.read(header) }
            if (n <= 0) return 0L
            val text = String(header, 0, n, Charsets.US_ASCII)
            val idx = text.indexOf(END_MARKER)
            return if (idx >= 0) (idx + END_MARKER.length).toLong() else 0L
        }

        fun sidecarFor(raw: File): File = File(raw.parentFile, raw.nameWithoutExtension + ".idx")

        /** Loads a matching sidecar or scans the RAW once and writes one; null only when cancelled. */
        fun loadOrBuild(
            raw: File,
            stepUs: Long = DEFAULT_STEP_US,
            onProgress: ((Float) -> Unit)? = null,
            isCancelled: () -> Boolean = { false }
        ): Evt3TimeIndex? {
            val sidecar = sidecarFor(raw)
            runCatching { load(sidecar, raw) }.getOrNull()?.let { return it }
            val built = build(raw, stepUs, onProgress, isCancelled) ?: return null
            runCatching { built.save(sidecar) }
            return built
        }

        /** Returns null when the sidecar is missing, corrupt, or describes a different RAW. */
        fun load(sidecar: File, raw: File): Evt3TimeIndex? {
            if (!sidecar.isFile) return null
            DataInputStream(BufferedInputStream(FileInputStream(sidecar))).use { input ->
                if (input.readInt() != MAGIC || input.readInt() != VERSION) return null
                val rawLength = input.readLong()
                val dataOffset = input.readLong()
                if (rawLength != raw.length() || dataOffset != rawDataOffset(raw)) return null
                val stepUs = input.readLong()
                val first = input.readLong()
                val last = input.readLong()
                val count = input.readLong()
                val n = input.readInt()
                if (n < 0 || n > 50_000_000) return null
                val labels = LongArray(n)
                val offsets = LongArray(n)
                val stateTs = LongArray(n)
                val statePacked = IntArray(n)
                for (i in 0 until n) {
                    labels[i] = input.readLong()
                    offsets[i] = input.readLong()
                    stateTs[i] = input.readLong()
                    statePacked[i] = input.readInt()
                }
                return Evt3TimeIndex(
                    rawLength, dataOffset, stepUs, first, last, count,
                    labels, offsets, stateTs, statePacked
                )
            }
        }

        /**
         * One sequential scan of the token stream. The state machine mirrors [Evt3Decoder]
         * token for token; it only counts events instead of emitting them.
         */
        fun build(
            raw: File,
            stepUs: Long = DEFAULT_STEP_US,
            onProgress: ((Float) -> Unit)? = null,
            isCancelled: () -> Boolean = { false }
        ): Evt3TimeIndex? {
            val dataOffset = rawDataOffset(raw)
            val rawLength = raw.length()
            val dataLength = (rawLength - dataOffset).coerceAtLeast(1L)
            val step = stepUs.coerceAtLeast(4_096L)

            var labels = LongArray(1024)
            var offsets = LongArray(1024)
            var stateTs = LongArray(1024)
            var statePacked = IntArray(1024)
            var entries = 0

            var currentY = 0
            var baseX = 0
            var basePolarity = 0
            var timeHigh = 0L
            var timeLow = 0L
            var epoch = 0L
            var hasTimeBase = false
            var lastLabel = Long.MIN_VALUE
            var firstEvent = -1L
            var lastEvent = -1L
            var eventCount = 0L

            RandomAccessFile(raw, "r").use { raf ->
                raf.seek(dataOffset)
                val buf = ByteArray(SCAN_CHUNK)
                var chunkBase = dataOffset   // absolute offset of buf[0]
                var carry = 0                // odd trailing byte moved to buf[0]
                var lastReported = -1
                while (true) {
                    if (isCancelled()) return null
                    val n = raf.read(buf, carry, buf.size - carry)
                    if (n <= 0) break
                    val end = carry + n
                    var i = 0
                    while (i + 1 < end) {
                        val token = (buf[i].toInt() and 0xFF) or ((buf[i + 1].toInt() and 0xFF) shl 8)
                        val type = (token ushr 12) and 0xF
                        val payload = token and 0xFFF
                        when (type) {
                            0x0 -> currentY = payload and 0x7FF
                            0x2 -> if (hasTimeBase) {
                                val t = epoch + ((timeHigh shl 12) or timeLow)
                                if (firstEvent < 0) firstEvent = t
                                lastEvent = t
                                eventCount++
                            }
                            0x3 -> {
                                basePolarity = (payload ushr 11) and 1
                                baseX = payload and 0x7FF
                            }
                            0x4 -> {
                                if (hasTimeBase) {
                                    val bits = Integer.bitCount(payload)
                                    if (bits > 0) {
                                        val t = epoch + ((timeHigh shl 12) or timeLow)
                                        if (firstEvent < 0) firstEvent = t
                                        lastEvent = t
                                        eventCount += bits
                                    }
                                }
                                baseX += 12
                            }
                            0x5 -> {
                                if (hasTimeBase) {
                                    val bits = Integer.bitCount(payload and 0xFF)
                                    if (bits > 0) {
                                        val t = epoch + ((timeHigh shl 12) or timeLow)
                                        if (firstEvent < 0) firstEvent = t
                                        lastEvent = t
                                        eventCount += bits
                                    }
                                }
                                baseX += 8
                            }
                            0x6 -> timeLow = payload.toLong()
                            0x8 -> {
                                val newTimeHigh = payload.toLong()
                                val wraps = hasTimeBase && newTimeHigh < timeHigh
                                // Only a changing TIME_HIGH separates "every earlier event is
                                // older" from "every later event is newer"; a repeated token
                                // (vendors emit them periodically) does not.
                                if (!hasTimeBase || newTimeHigh != timeHigh) {
                                    val epochAfter = if (wraps) epoch + WRAP_US else epoch
                                    val label = epochAfter + (newTimeHigh shl 12)
                                    if (lastLabel == Long.MIN_VALUE || label - lastLabel >= step) {
                                        if (entries == labels.size) {
                                            val grown = entries * 2
                                            labels = labels.copyOf(grown)
                                            offsets = offsets.copyOf(grown)
                                            stateTs = stateTs.copyOf(grown)
                                            statePacked = statePacked.copyOf(grown)
                                        }
                                        labels[entries] = label
                                        offsets[entries] = chunkBase + i
                                        stateTs[entries] = epoch + ((timeHigh shl 12) or timeLow)
                                        statePacked[entries] = (currentY and 0x7FF) or
                                            ((baseX and 0xFFF) shl 11) or
                                            ((basePolarity and 1) shl 23) or
                                            ((if (hasTimeBase) 1 else 0) shl 24)
                                        entries++
                                        lastLabel = label
                                    }
                                }
                                if (wraps) epoch += WRAP_US
                                timeHigh = newTimeHigh
                                hasTimeBase = true
                            }
                        }
                        i += 2
                    }
                    if (i < end) {
                        buf[0] = buf[i]
                        chunkBase += i
                        carry = 1
                    } else {
                        chunkBase += end
                        carry = 0
                    }
                    if (onProgress != null) {
                        val permille = ((chunkBase - dataOffset) * 1000 / dataLength).toInt()
                        if (permille != lastReported) {
                            lastReported = permille
                            onProgress(permille / 1000f)
                        }
                    }
                }
            }
            onProgress?.invoke(1f)
            return Evt3TimeIndex(
                rawLength = rawLength,
                dataOffset = dataOffset,
                stepUs = step,
                firstEventUs = if (firstEvent < 0) 0L else firstEvent,
                lastEventUs = if (lastEvent < 0) 0L else lastEvent,
                eventCount = eventCount,
                labels = labels.copyOf(entries),
                offsets = offsets.copyOf(entries),
                stateTs = stateTs.copyOf(entries),
                statePacked = statePacked.copyOf(entries)
            )
        }
    }
}
