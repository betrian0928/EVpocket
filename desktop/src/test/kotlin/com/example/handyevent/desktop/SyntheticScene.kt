package com.example.handyevent.desktop

import com.example.handyevent.PlaybackEngine
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.file.Files
import kotlin.random.Random

/**
 * A small synthetic EVT3 recording for the desktop tests: 96 × 64 pixels, uniform events over 300 ms plus a dense blob
 * in x 20..39, y 10..29, written as `tools/aedat4_to_evt3.py` encodes EVT3 (as the core tests do).
 */
class SyntheticScene private constructor(val raw: File, val xyp: IntArray, val ts: IntArray) {

    companion object {
        const val W = 96
        const val H = 64

        /** [noise] uniform events (dense enough by default that a tap's flood fill would percolate) plus [blob] in the blob. */
        fun create(seed: Int = 7, noise: Int = 40_000, blob: Int = 30_000): SyntheticScene {
            val rnd = Random(seed)
            val xs = ArrayList<Int>()
            val tss = ArrayList<Int>()
            repeat(noise) {
                xs += (rnd.nextInt(W) shl 11) or (rnd.nextInt(H) shl 1) or rnd.nextInt(2)
                tss += 1_000 + rnd.nextInt(300_000)
            }
            repeat(blob) {
                xs += ((20 + rnd.nextInt(20)) shl 11) or ((10 + rnd.nextInt(20)) shl 1) or rnd.nextInt(2)
                tss += 1_000 + rnd.nextInt(300_000)
            }
            val order = tss.indices.sortedBy { tss[it] }
            val xyp = IntArray(order.size) { xs[order[it]] }
            val ts = IntArray(order.size) { tss[order[it]] }
            val dir = Files.createTempDirectory("desktop-scene").toFile().also { it.deleteOnExit() }
            return SyntheticScene(encode(xyp, ts, dir).also { it.deleteOnExit() }, xyp, ts)
        }

        private fun encode(xyp: IntArray, ts: IntArray, dir: File): File {
            val out = ByteArrayOutputStream()
            fun word(type: Int, payload: Int) {
                val token = (type shl 12) or (payload and 0xFFF)
                out.write(token and 0xFF)
                out.write((token ushr 8) and 0xFF)
            }
            var lastHi = -1
            var lastLo = -1
            var lastY = -1
            for (i in xyp.indices) {
                val t = ts[i]
                val hi = (t ushr 12) and 0xFFF
                val lo = t and 0xFFF
                if (hi != lastHi) { word(0x8, hi); lastHi = hi; lastLo = -1 }
                if (lo != lastLo) { word(0x6, lo); lastLo = lo }
                val y = (xyp[i] ushr 1) and 0x3FF
                if (y != lastY) { word(0x0, y); lastY = y }
                word(0x2, (xyp[i] ushr 11) or ((xyp[i] and 1) shl 11))
            }
            val header = "% evt 3.0\n% format EVT3;height=$H;width=$W\n% geometry ${W}x$H\n% end\n".toByteArray(Charsets.US_ASCII)
            return File(dir, "scene.raw").apply { writeBytes(header + out.toByteArray()) }
        }

        /** The pre-roll the desktop gives a still frame with this accumulation window. */
        fun prerollFor(windowUs: Long) = maxOf(PlaybackEngine.FRAME_PREROLL_US, windowUs + RecordingSession.MAX_FADE_US)
    }

    fun x(i: Int) = xyp[i] ushr 11
    fun y(i: Int) = (xyp[i] ushr 1) and 0x3FF
    fun p(i: Int) = xyp[i] and 1

    /**
     * The frame at [target] straight from the events: per pixel the newest presented event before [target] (the
     * engine presents `[target - preroll, target)`), its colour when at most [windowUs] old, else the background.
     */
    fun expected(
        target: Long,
        windowUs: Long,
        prerollUs: Long = prerollFor(windowUs),
        shown: (i: Int) -> Boolean = { true },
        color: (i: Int) -> Int = { i -> if (p(i) == 1) DesktopPresenter.ACCUM_ON else DesktopPresenter.ACCUM_OFF }
    ): IntArray {
        val newest = IntArray(W * H) { -1 }
        for (i in xyp.indices) {
            val t = ts[i].toLong()
            if (t >= target || t < target - prerollUs || !shown(i)) continue
            newest[y(i) * W + x(i)] = i
        }
        return IntArray(W * H) { px ->
            val i = newest[px]
            if (i < 0 || target - ts[i] > windowUs) DesktopPresenter.ACCUM_BG else color(i)
        }
    }
}
