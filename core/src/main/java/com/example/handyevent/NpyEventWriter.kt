package com.example.handyevent

import java.io.BufferedOutputStream
import java.io.Closeable
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Writes events as a NumPy `.npy` structured array, dtype
 * `[('t', '<i8'), ('x', '<u2'), ('y', '<u2'), ('p', '|u1')]` (13 packed bytes an event), appended
 * window by window; the shape in the header is patched when the writer closes. On the Python side
 * `numpy.load(path)` gives a record array: `a['t']` (µs, the RAW's own timeline), `a['x']`, `a['y']`,
 * `a['p']`.
 *
 * Polarity is the low byte of the caller's ±1: ON is 1 and OFF is 255 (the byte of −1), because the
 * column is declared unsigned. A reader that tests `p > 0` therefore sees every event as ON; that is
 * what the PC detector path did until the first phone run disagreed with it (2026-11-09). Read the
 * column as signed: `tools/mos_s_pc.py` `signed_polarity`, which also refuses a widened 255.
 */
class NpyEventWriter(private val file: File) : Closeable {
    private val out = BufferedOutputStream(FileOutputStream(file), 1 shl 20)
    private val buf = ByteBuffer.allocate(RECORD * 8192).order(ByteOrder.LITTLE_ENDIAN)

    /** Events written so far: the offset of the next window's first event. */
    var count: Long = 0L
        private set

    init {
        out.write(header(0L))
    }

    fun append(x: IntArray, y: IntArray, t: LongArray, p: IntArray, n: Int) {
        for (i in 0 until n) {
            if (buf.remaining() < RECORD) drain()
            buf.putLong(t[i])
            buf.putShort(x[i].toShort())
            buf.putShort(y[i].toShort())
            buf.put(p[i].toByte())
        }
        count += n
    }

    private fun drain() {
        out.write(buf.array(), 0, buf.position())
        buf.clear()
    }

    override fun close() {
        drain()
        out.close()
        RandomAccessFile(file, "rw").use {
            it.seek(0L)
            it.write(header(count))
        }
    }

    companion object {
        const val RECORD = 13
        const val DTYPE = "[('t', '<i8'), ('x', '<u2'), ('y', '<u2'), ('p', '|u1')]"
        /** Magic + version + length + header: a fixed 192 bytes, so the shape can be patched in place. */
        private const val HEADER_TOTAL = 192

        /** A format 1.0 header for [n] records, space-padded to [HEADER_TOTAL] bytes and ending in a newline. */
        internal fun header(n: Long): ByteArray {
            val dict = "{'descr': $DTYPE, 'fortran_order': False, 'shape': ($n,), }"
            val headerLen = HEADER_TOTAL - 10
            require(dict.length + 1 <= headerLen) { "npy header too long" }
            val bytes = ByteArray(HEADER_TOTAL)
            bytes[0] = 0x93.toByte()
            "NUMPY".toByteArray(Charsets.US_ASCII).copyInto(bytes, 1)
            bytes[6] = 1
            bytes[7] = 0
            bytes[8] = (headerLen and 0xFF).toByte()
            bytes[9] = (headerLen ushr 8).toByte()
            val padded = dict + " ".repeat(headerLen - dict.length - 1) + "\n"
            padded.toByteArray(Charsets.US_ASCII).copyInto(bytes, 10)
            return bytes
        }
    }
}
