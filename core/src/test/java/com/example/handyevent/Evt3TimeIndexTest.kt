package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.Random

class Evt3TimeIndexTest {

    private class Evt3Writer {
        private val out = ByteArrayOutputStream()
        fun put(type: Int, payload: Int) {
            val token = (type shl 12) or (payload and 0xFFF)
            out.write(token and 0xFF)
            out.write((token ushr 8) and 0xFF)
        }
        fun bytes(): ByteArray = out.toByteArray()
    }

    /**
     * Sixteen TIME_HIGH periods that wrap from 4095 to 0 once, with repeated TIME_HIGH tokens,
     * several TIME_LOW slots per period, single CD events and both vector forms.
     */
    private fun syntheticBody(): ByteArray {
        val w = Evt3Writer()
        val random = Random(7)
        val periods = (4090..4095) + (0..9)
        for ((k, th) in periods.withIndex()) {
            w.put(0x8, th)
            if (k % 3 == 0) w.put(0x8, th)          // vendor-style repeated TIME_HIGH
            for (slot in 0 until 4) {
                w.put(0x6, slot * 1000 + random.nextInt(100))
                w.put(0x0, random.nextInt(720))
                repeat(5) { w.put(0x2, random.nextInt(1280) or (random.nextInt(2) shl 11)) }
                w.put(0x3, random.nextInt(1200) or (random.nextInt(2) shl 11))
                w.put(0x4, random.nextInt(0x1000))
                w.put(0x5, random.nextInt(0x100))
                if (slot == 2) w.put(0xE, 0x123)    // unknown token type must be ignored
            }
        }
        return w.bytes()
    }

    private val header = "% evt 3.0\n% format EVT3;height=720;width=1280\n% end\n"
        .toByteArray(Charsets.US_ASCII)

    private fun writeRaw(body: ByteArray): File =
        File.createTempFile("evt3-index", ".raw").apply {
            deleteOnExit()
            writeBytes(header + body)
        }

    @Test
    fun `header scan finds the first data byte`() {
        val raw = writeRaw(syntheticBody())
        assertEquals(header.size.toLong(), Evt3TimeIndex.rawDataOffset(raw))
    }

    @Test
    fun `index statistics match a sequential decode`() {
        val body = syntheticBody()
        val raw = writeRaw(body)
        val index = Evt3TimeIndex.build(raw, stepUs = 8_000L)
        assertNotNull(index)
        index!!

        val xyp = IntArray(200_000)
        val ts = IntArray(200_000)
        val count = Evt3Decoder().decode(body, body.size, xyp, ts)
        assertTrue(count > 100)
        assertEquals(count.toLong(), index.eventCount)
        assertEquals(ts[0].toLong(), index.firstEventUs)
        assertEquals(ts[count - 1].toLong(), index.lastEventUs)
        // 16 periods of 4096 µs with an 8 ms step → about one entry every other period.
        assertTrue("entries=${index.entryCount}", index.entryCount in 6..16)
        // The wrap must have been folded into the labels: they stay strictly increasing.
        for (i in 1 until index.entryCount) assertTrue(index.labelAt(i) > index.labelAt(i - 1))
    }

    @Test
    fun `seeking through the index reproduces the sequential decode from any target`() {
        val body = syntheticBody()
        val raw = writeRaw(body)
        val index = Evt3TimeIndex.build(raw, stepUs = 8_000L)!!

        val xyp = IntArray(200_000)
        val ts = IntArray(200_000)
        val count = Evt3Decoder().decode(body, body.size, xyp, ts)

        val targets = mutableListOf(
            ts[0].toLong() - 1, ts[0].toLong(), ts[count - 1].toLong(), ts[count - 1].toLong() + 1
        )
        for (i in 0 until index.entryCount) {
            targets += index.labelAt(i)
            targets += index.labelAt(i) + 1_500
            targets += index.labelAt(i) + 4_095
        }
        for (target in targets) {
            val seek = index.locate(target)
            assertTrue("label ${seek.labelUs} > target $target", seek.labelUs <= target)
            val decoder = Evt3Decoder().apply { restoreState(seek.state) }
            val start = (seek.fileOffset - index.dataOffset).toInt()
            val x2 = IntArray(200_000)
            val t2 = IntArray(200_000)
            val n2 = decoder.decode(body, start, body.size - start, x2, t2)
            if (n2 > 0 && seek.labelUs != Long.MIN_VALUE) {
                assertTrue("event older than its entry label", t2[0].toLong() >= seek.labelUs)
            }
            val expected = (0 until count).filter { ts[it] >= target }
            val actual = (0 until n2).filter { t2[it] >= target }
            assertEquals("target=$target", expected.size, actual.size)
            for (k in expected.indices) {
                assertEquals("xyp mismatch target=$target k=$k", xyp[expected[k]], x2[actual[k]])
                assertEquals("ts mismatch target=$target k=$k", ts[expected[k]], t2[actual[k]])
            }
        }
    }

    @Test
    fun `sidecar round trip preserves entries and rejects a changed RAW`() {
        val body = syntheticBody()
        val raw = writeRaw(body)
        val built = Evt3TimeIndex.build(raw, stepUs = 8_000L)!!
        val sidecar = Evt3TimeIndex.sidecarFor(raw).apply { deleteOnExit() }
        built.save(sidecar)

        val loaded = Evt3TimeIndex.load(sidecar, raw)
        assertNotNull(loaded)
        loaded!!
        assertEquals(built.entryCount, loaded.entryCount)
        assertEquals(built.eventCount, loaded.eventCount)
        assertEquals(built.firstEventUs, loaded.firstEventUs)
        assertEquals(built.lastEventUs, loaded.lastEventUs)
        for (i in 0 until built.entryCount) assertEquals(built.labelAt(i), loaded.labelAt(i))
        for (target in listOf(built.firstEventUs, built.firstEventUs + 12_345L, built.lastEventUs)) {
            val a = built.locate(target)
            val b = loaded.locate(target)
            assertEquals(a.fileOffset, b.fileOffset)
            assertEquals(a.state, b.state)
            assertEquals(a.labelUs, b.labelUs)
        }

        // Appending to the RAW invalidates the sidecar.
        raw.appendBytes(byteArrayOf(0, 0))
        assertNull(Evt3TimeIndex.load(sidecar, raw))
        // loadOrBuild then rebuilds and rewrites it.
        val rebuilt = Evt3TimeIndex.loadOrBuild(raw, stepUs = 8_000L)
        assertNotNull(rebuilt)
        assertEquals(raw.length(), rebuilt!!.rawLength)
        assertNotNull(Evt3TimeIndex.load(sidecar, raw))
    }

    @Test
    fun `targets before the first entry start from the data offset with a fresh decoder`() {
        val raw = writeRaw(syntheticBody())
        val index = Evt3TimeIndex.build(raw, stepUs = 8_000L)!!
        val seek = index.locate(index.labelAt(0) - 1)
        assertEquals(index.dataOffset, seek.fileOffset)
        assertEquals(Evt3DecoderState.INITIAL, seek.state)
    }
}
