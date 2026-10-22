package com.example.handyevent

import android.content.Context
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * The golden vectors produced by mos_port/dump_golden.py: a real PEDRo window, the feature
 * grid the trained model produces from it, and the head's raw outputs on that grid.
 *
 * These are trained artefacts and are deliberately not in the repository, so every test that
 * uses them must be able to skip rather than silently pass on nothing.
 */
internal class MosGolden private constructor(
    val pack: ByteArray,
    val count: Int,
    val gridH: Int,
    val gridW: Int,
    val channels: Int,
    val headChannels: Int,
    val headStride: Int,
    val xs: IntArray,
    val ys: IntArray,
    val ts: LongArray,
    val ps: IntArray,
    val grid: FloatArray,
    val head: FloatArray
) {
    companion object {
        const val MISSING = "mos_s_pedro.mosw / mos_s_golden.bin are not bundled; " +
            "regenerate them with mos_port/export_mos_weights.py and dump_golden.py"

        fun isAvailable(context: Context): Boolean {
            val names = context.assets.list("")?.toSet().orEmpty()
            return "mos_s_pedro.mosw" in names && "mos_s_golden.bin" in names
        }

        fun load(context: Context): MosGolden {
            val pack = context.assets.open("mos_s_pedro.mosw").use { it.readBytes() }
            val blob = context.assets.open("mos_s_golden.bin").use { it.readBytes() }
            val buffer = ByteBuffer.wrap(blob).order(ByteOrder.LITTLE_ENDIAN)
            require(buffer.int == 0x4D4F5347) { "golden magic mismatch" }
            val version = buffer.int
            require(version == 2) { "unsupported golden version $version" }
            val count = buffer.int
            val gridH = buffer.int
            val gridW = buffer.int
            val channels = buffer.int
            val headChannels = buffer.int
            val headStride = buffer.int
            val xs = IntArray(count); val ys = IntArray(count)
            val ts = LongArray(count); val ps = IntArray(count)
            for (i in 0 until count) {
                xs[i] = buffer.long.toInt(); ys[i] = buffer.long.toInt()
                ts[i] = buffer.long; ps[i] = buffer.long.toInt()
            }
            val grid = FloatArray(gridH * gridW * channels)
            for (i in grid.indices) grid[i] = buffer.float
            val head = FloatArray(gridH * gridW * headChannels)
            for (i in head.indices) head[i] = buffer.float
            return MosGolden(
                pack, count, gridH, gridW, channels, headChannels, headStride,
                xs, ys, ts, ps, grid, head
            )
        }
    }
}
