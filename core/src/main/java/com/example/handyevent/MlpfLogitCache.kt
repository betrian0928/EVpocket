package com.example.handyevent

import java.io.Closeable
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.ShortBuffer
import java.nio.channels.FileChannel
import java.util.zip.CRC32

/**
 * Every event's MLPF logit for one RAW, computed once and kept in a file, so that playback compares a stored number
 * with each noise rule's threshold instead of running the network (about a microsecond an event: on s4, 29 M events
 * a second, a layer set with an MLPF noise rule played at 0.14x real time on the PC, 2026-11-16; since the table judge
 * of 2026-12-11 about 0.16 µs an event and 0.40x; with the engine judging whole spans ahead the same day, 0.99x in the
 * window, so the cache now saves CPU on this PC rather than being needed for real time; see [PlaybackEngine.judgeAhead]).
 *
 * Exact, not an approximation: the logit depends on the event stream alone. The surface ([MlpfEventDenoiser]) takes
 * every in-sensor event, noise or not, and has no parameter of its own (a rule only compares the logit with its
 * threshold); and nothing older than [MlpfEventDenoiser.MEMORY_US] can change a verdict, which is why a seek equals a
 * run from the top of the file ([LayerAssigner]). So event k's logit is a property of the file: one pass from the
 * top gives it for every threshold, every rule span and every later edit of the layer set.
 *
 * Events are numbered in decode order, 0 being the first event after the header. A span of the [Evt3TimeIndex]
 * starts at a known number ([ordinalOf]), so a decoder resumed at an index entry knows the number of every event it
 * produces: [PlaybackEngine] reads the logits of each span it decodes ([read]) and hands them to the [LayerAssigner]
 * with the events. An event outside the sensor has no logit (0 is stored and never read).
 *
 * The file, little-endian: a [HEADER_BYTES] header; the span table, entryCount + 2 longs (the first event number of
 * the stretch before the index's first entry, which is 0, then of every entry's span, then the total); then one
 * 16-bit logit per event (the logit numerator lies in [-557, 358], see [MlpfModelWeights]). The header ties the file
 * to its RAW (length, data offset, a CRC of the first and last 64 KiB), the sensor size, the MLPF's weights and
 * feature code ([SEMANTICS]) and the index's entries: on any mismatch [open] returns null and the cache counts as
 * stale. [build] writes a temporary file and renames it, so a cancelled or failed build leaves nothing behind.
 */
class MlpfLogitCache private constructor(
    /** Where the cache lives. */
    val file: File,
    private val raf: RandomAccessFile,
    /** Events of the RAW, as the decoder produces them. */
    val eventCount: Long,
    private val spanStarts: LongArray,
    private val dataStart: Long
) : Closeable {
    // Reads go through the RandomAccessFile itself, never its channel: a thread interrupted inside a channel read (or
    // while it waits for [read]'s lock and then reads) closes the channel and the file for every thread, and the
    // engine interrupts its playback thread on every seek. A plain read ignores the interrupt.
    private val bytes = ByteArray(IO_BYTES)
    private val shorts: ShortBuffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()

    /** Number of the first event of index span [entry] (-1: the stretch before the first entry). */
    fun ordinalOf(entry: Int): Long = spanStarts[entry + 1]

    /** Events of index span [entry] (-1: the stretch before the first entry). */
    fun eventsOf(entry: Int): Int = (spanStarts[entry + 2] - spanStarts[entry + 1]).toInt()

    /** Bytes the cache takes on disk. */
    val sizeBytes: Long get() = dataStart + 2L * eventCount

    /**
     * The logits of events `[ordinal, ordinal + count)` into [out] from [outOffset]. Safe to call from a thread that
     * may be interrupted (seek + read on the file, not the channel: see [bytes]).
     */
    @Synchronized
    fun read(ordinal: Long, count: Int, out: ShortArray, outOffset: Int = 0) {
        require(ordinal >= 0 && count >= 0 && ordinal + count <= eventCount) {
            "events $ordinal..${ordinal + count} are outside the cache's $eventCount"
        }
        require(outOffset >= 0 && outOffset + count <= out.size) { "the output holds ${out.size}, not $outOffset + $count" }
        var done = 0
        while (done < count) {
            val n = minOf(count - done, bytes.size / 2)
            raf.seek(dataStart + 2L * (ordinal + done))
            raf.readFully(bytes, 0, 2 * n)
            shorts.clear()
            shorts.get(out, outOffset + done, n)
            done += n
        }
    }

    override fun close() = raf.close()

    companion object {
        /** File format; [open] refuses any other. */
        const val FORMAT_VERSION = 1

        /**
         * Version of the feature code behind [MlpfEventDenoiser.logitNumerator128] (ages, polarities, quantization).
         * Bump it whenever that changes: every existing cache then counts as stale. The weights are checked by CRC.
         */
        const val SEMANTICS = 1

        /** The cache sits next to its RAW like the `.idx`: `events.raw` → `events.mlpf`. */
        const val EXTENSION = "mlpf"

        const val HEADER_BYTES = 128
        private val MAGIC = "HEMLPFC\n".toByteArray(Charsets.US_ASCII)
        private const val FINGERPRINT_BYTES = 64 * 1024
        /** Reads and writes go through a direct buffer this big (512 Ki events). */
        private const val IO_BYTES = 1 shl 20
        /** Index spans decoding ahead of the logit pass. */
        private const val LOOKAHEAD = 4

        /** The cache of [raw]: in [dir] when given, else next to the RAW. */
        fun fileFor(raw: File, dir: File? = null): File =
            File(dir ?: raw.absoluteFile.parentFile, raw.nameWithoutExtension + "." + EXTENSION)

        /** Bytes the cache of a recording with [index] takes: the header, the span table, two per event. */
        fun expectedBytes(index: Evt3TimeIndex): Long = dataStartFor(index.entryCount) + 2L * index.eventCount

        private fun dataStartFor(entryCount: Int): Long = HEADER_BYTES + 8L * (entryCount + 2)

        /** The cache in [file] when it was built for this RAW, index, sensor and model; null when missing or stale. */
        fun open(file: File, raw: File, index: Evt3TimeIndex, geometry: SensorGeometry): MlpfLogitCache? {
            if (!file.isFile) return null
            val raf = try {
                RandomAccessFile(file, "r")
            } catch (_: IOException) {
                return null
            }
            var keep = false
            try {
                if (raf.length() < HEADER_BYTES) return null
                val ch = raf.channel
                val header = ByteBuffer.allocate(HEADER_BYTES).order(ByteOrder.LITTLE_ENDIAN)
                readFully(ch, header, 0L, file)
                header.flip()
                val magic = ByteArray(MAGIC.size).also { header.get(it) }
                if (!magic.contentEquals(MAGIC)) return null
                if (header.int != FORMAT_VERSION || header.int != SEMANTICS) return null
                if (header.long != raw.length() || header.long != index.dataOffset) return null
                if (header.long != fingerprint(raw, index.dataOffset)) return null
                if (header.int != geometry.width || header.int != geometry.height) return null
                if (header.long != modelCrc) return null
                val entryCount = header.int
                header.int // reserved
                if (entryCount != index.entryCount || header.long != indexCrc(index)) return null
                val eventCount = header.long
                val dataStart = header.long
                if (eventCount < 0 || dataStart != dataStartFor(entryCount) || raf.length() != dataStart + 2L * eventCount) return null
                val table = ByteBuffer.allocate(8 * (entryCount + 2)).order(ByteOrder.LITTLE_ENDIAN)
                readFully(ch, table, HEADER_BYTES.toLong(), file)
                table.flip()
                val starts = LongArray(entryCount + 2) { table.long }
                if (starts[0] != 0L || starts[entryCount + 1] != eventCount) return null
                for (i in 1 until starts.size) if (starts[i] < starts[i - 1]) return null
                keep = true
                return MlpfLogitCache(file, raf, eventCount, starts, dataStart)
            } catch (_: IOException) {
                return null
            } finally {
                if (!keep) raf.close()
            }
        }

        /**
         * Computes the cache of [raw] in one pass from the top of the file, writes it to [target] (a temporary file
         * renamed at the end) and opens it. The index spans decode ahead on the common pool ([Evt3ParallelDecoder]),
         * the logits of each span on [parallelism] threads ([MlpfLogitPass]). [onProgress] gets the share of events done;
         * returns null when [isCancelled] said so, and leaves nothing behind then or on an error.
         */
        fun build(
            raw: File,
            index: Evt3TimeIndex,
            geometry: SensorGeometry,
            target: File,
            parallelism: Int = Runtime.getRuntime().availableProcessors(),
            onProgress: ((Float) -> Unit)? = null,
            isCancelled: () -> Boolean = { false }
        ): MlpfLogitCache? {
            val entryCount = index.entryCount
            val starts = LongArray(entryCount + 2)
            val dataStart = dataStartFor(entryCount)
            val pass = MlpfLogitPass(geometry.width, geometry.height, parallelism.coerceAtLeast(1))
            val dir = target.absoluteFile.parentFile
            if (dir != null && !dir.isDirectory && !dir.mkdirs()) throw IOException("cannot create $dir")
            val tmp = File(dir, target.name + ".tmp")
            var written = false
            try {
                RandomAccessFile(tmp, "rw").use { out ->
                    out.setLength(0L)
                    val ch = out.channel
                    val io = ByteBuffer.allocateDirect(IO_BYTES).order(ByteOrder.LITTLE_ENDIAN)
                    var logits = ShortArray(1 shl 16)
                    var total = 0L
                    val expected = index.eventCount.coerceAtLeast(1L)
                    var lastPermille = -1
                    Evt3ParallelDecoder(raw, index, LOOKAHEAD).open(Long.MIN_VALUE).use { spans ->
                        while (spans.next()) {
                            if (isCancelled()) return null
                            val n = spans.count
                            starts[spans.entry + 1] = total
                            if (logits.size < n) logits = ShortArray(maxOf(n, logits.size + logits.size / 2))
                            pass.run(spans.xyp, spans.ts, 0, n, logits)
                            writeShorts(ch, io, dataStart + 2L * total, logits, n)
                            total += n
                            if (onProgress != null) {
                                val permille = (total * 1000 / expected).coerceAtMost(1000L).toInt()
                                if (permille != lastPermille) {
                                    lastPermille = permille
                                    onProgress(permille / 1000f)
                                }
                            }
                        }
                    }
                    if (isCancelled()) return null
                    starts[entryCount + 1] = total
                    val head = ByteBuffer.allocate(dataStart.toInt()).order(ByteOrder.LITTLE_ENDIAN)
                    head.put(MAGIC)
                    head.putInt(FORMAT_VERSION)
                    head.putInt(SEMANTICS)
                    head.putLong(raw.length())
                    head.putLong(index.dataOffset)
                    head.putLong(fingerprint(raw, index.dataOffset))
                    head.putInt(geometry.width)
                    head.putInt(geometry.height)
                    head.putLong(modelCrc)
                    head.putInt(entryCount)
                    head.putInt(0)
                    head.putLong(indexCrc(index))
                    head.putLong(total)
                    head.putLong(dataStart)
                    head.position(HEADER_BYTES)
                    for (v in starts) head.putLong(v)
                    head.flip()
                    writeFully(ch, head, 0L)
                }
                if (target.exists() && !target.delete()) throw IOException("cannot replace $target")
                if (!tmp.renameTo(target)) throw IOException("cannot rename ${tmp.name} to ${target.name}")
                written = true
            } finally {
                if (!written) tmp.delete()
            }
            return open(target, raw, index, geometry) ?: throw IOException("${target.name} does not verify after writing")
        }

        /** CRC32 of the first and the last [FINGERPRINT_BYTES] of the RAW's event data. */
        private fun fingerprint(raw: File, dataOffset: Long): Long {
            val crc = CRC32()
            RandomAccessFile(raw, "r").use { f ->
                val length = f.length()
                val buf = ByteArray(FINGERPRINT_BYTES)
                fun take(from: Long) {
                    val n = minOf(FINGERPRINT_BYTES.toLong(), length - from).toInt()
                    if (n <= 0) return
                    f.seek(from)
                    f.readFully(buf, 0, n)
                    crc.update(buf, 0, n)
                }
                take(dataOffset)
                take(maxOf(dataOffset, length - FINGERPRINT_BYTES))
            }
            return crc.value
        }

        /** CRC32 of the index's entries (offset and label each): the span table only holds for the same entries. */
        private fun indexCrc(index: Evt3TimeIndex): Long {
            val crc = CRC32()
            val b = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN)
            for (i in 0 until index.entryCount) {
                b.clear()
                b.putLong(index.offsetAt(i))
                b.putLong(index.labelAt(i))
                crc.update(b.array(), 0, 16)
            }
            return crc.value
        }

        /** CRC32 of the MLPF's parameters: a cache made with other weights is stale. */
        private val modelCrc: Long by lazy {
            val crc = CRC32()
            fun ints(values: IntArray) {
                for (v in values) {
                    crc.update(v and 0xFF)
                    crc.update((v ushr 8) and 0xFF)
                    crc.update((v ushr 16) and 0xFF)
                    crc.update((v ushr 24) and 0xFF)
                }
            }
            ints(intArrayOf(MlpfModelWeights.INPUT_COUNT, MlpfModelWeights.HIDDEN_COUNT, MlpfModelWeights.OUTPUT_BIAS_EIGHTHS))
            ints(MlpfModelWeights.hiddenBiasEighths)
            ints(MlpfModelWeights.outputWeightEighths)
            ints(MlpfModelWeights.inputEdgeOffsets)
            crc.update(MlpfModelWeights.hiddenIndices)
            crc.update(MlpfModelWeights.hiddenWeightEighths)
            crc.value
        }

        private fun writeShorts(ch: FileChannel, io: ByteBuffer, position: Long, values: ShortArray, count: Int) {
            var done = 0
            while (done < count) {
                val n = minOf(count - done, io.capacity() / 2)
                io.clear()
                io.asShortBuffer().put(values, done, n)
                io.limit(2 * n)
                writeFully(ch, io, position + 2L * done)
                done += n
            }
        }

        private fun writeFully(ch: FileChannel, buf: ByteBuffer, position: Long) {
            var pos = position
            while (buf.hasRemaining()) pos += ch.write(buf, pos)
        }

        private fun readFully(ch: FileChannel, buf: ByteBuffer, position: Long, file: File) {
            var pos = position
            while (buf.hasRemaining()) {
                val n = ch.read(buf, pos)
                if (n < 0) throw IOException("${file.name}: unexpected end of file")
                pos += n
            }
        }
    }
}
