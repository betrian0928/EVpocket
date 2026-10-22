package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Test

class Evt3DecoderTest {
    private fun tokens(vararg words: Int): ByteArray = ByteArray(words.size * 2).also { bytes ->
        words.forEachIndexed { i, word -> bytes[2*i] = word.toByte(); bytes[2*i+1] = (word ushr 8).toByte() }
    }

    @Test fun `recording anchor restores epochs before file start`() {
        val anchor = 90_643_999L
        val low = (anchor % (1L shl 24)).toInt()
        val raw = tokens(0x8000 or (low ushr 12), 0x6000 or (low and 4095), 0x0007, 0x200B)
        val xy = IntArray(4); val ts = IntArray(4)
        assertEquals(1, Evt3Decoder(anchor).decode(raw, raw.size, xy, ts))
        assertEquals(anchor.toInt(), ts[0])
        Evt3Decoder().decode(raw, raw.size, xy, ts)
        assertEquals(low, ts[0]) // Live/no-anchor behavior remains file-local.
    }

    @Test fun `recording anchor near wrap keeps pre-roll then crosses epoch once`() {
        val wrap = 1L shl 24
        val raw = tokens(0x8FFF, 0x6FFE, 0x0007, 0x200B, 0x8000, 0x6003, 0x200C)
        val xy = IntArray(4); val ts = IntArray(4)
        assertEquals(2, Evt3Decoder(6 * wrap + 2).decode(raw, raw.size, xy, ts))
        assertEquals((6 * wrap - 2).toInt(), ts[0])
        assertEquals((6 * wrap + 3).toInt(), ts[1])
    }

    @Test fun `recording anchor is applied only once across decode blocks`() {
        val wrap = 1L shl 24
        val decoder = Evt3Decoder(4 * wrap - 1)
        val xy = IntArray(4); val ts = IntArray(4)
        val first = tokens(0x8FFF, 0x6FFF, 0x0007, 0x200B)
        decoder.decode(first, first.size, xy, ts)
        assertEquals((4 * wrap - 1).toInt(), ts[0])
        val second = tokens(0x8000, 0x6004, 0x200C)
        decoder.decode(second, second.size, xy, ts)
        assertEquals((4 * wrap + 4).toInt(), ts[0])
    }

    @Test
    fun `16 KB maximum vector expansion fits playback buffers`() {
        val raw = ByteArray(16 * 1024)
        var word = 0

        fun put(type: Int, payload: Int) {
            val token = (type shl 12) or (payload and 0x0FFF)
            raw[word * 2] = token.toByte()
            raw[word * 2 + 1] = (token ushr 8).toByte()
            word++
        }

        put(0x8, 0)       // TIME_HIGH establishes the time base
        put(0x0, 0)       // Y
        put(0x3, 0)       // VECT_BASE_X
        while (word * 2 < raw.size) put(0x4, 0x0FFF)

        val xyp = IntArray(150_000)
        val ts = IntArray(150_000)
        val count = Evt3Decoder().decode(raw, raw.size, xyp, ts)

        assertEquals((raw.size / 2 - 3) * 12, count)
    }

    @Test
    fun `offset decode starts at requested token`() {
        val raw = ByteArray(10)
        fun put(byteOffset: Int, type: Int, payload: Int) {
            val token = (type shl 12) or (payload and 0x0FFF)
            raw[byteOffset] = token.toByte()
            raw[byteOffset + 1] = (token ushr 8).toByte()
        }
        put(4, 0x8, 1)
        put(6, 0x0, 7)
        put(8, 0x2, 11)

        val xyp = IntArray(4)
        val ts = IntArray(4)
        val count = Evt3Decoder().decode(raw, 4, 6, xyp, ts)

        assertEquals(1, count)
        assertEquals(11, xyp[0] ushr 11)
        assertEquals(7, (xyp[0] ushr 1) and 0x03FF)
    }
}
