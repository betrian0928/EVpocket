package com.example.handyevent.desktop

import com.example.handyevent.EventLayer
import com.example.handyevent.LayerKind
import com.example.handyevent.LayerRule
import com.example.handyevent.LayerSet
import com.example.handyevent.MiniJson
import java.io.File
import kotlin.system.exitProcess

/**
 * A supplier for the tests, run as its own process like a Python one (`{java} -cp ... FakeSupplier {in} {out}
 * {outdir} <mode>`):
 *
 * - `full`: reads `{in}_layers.json` and `{in}_segment.json`, writes `{out}_layers.json` = the input plus a
 *   BACKGROUND layer with a zero-velocity motion-field rule on the segment's grid (lowest priority) and a BAF noise
 *   layer on top, and `{out}_report.txt`;
 * - `additions`: writes a set of its own (another base, its own ids) as `{outdir}/other_layers.json`;
 * - `grid`: like `full` but with a 50 ms grid and without removing anything;
 * - `fail`: exits with 3; `sleep`: waits a minute (to be cancelled).
 */
object FakeSupplier {
    @JvmStatic
    fun main(args: Array<String>) {
        val (inPrefix, outPrefix, outDir, mode) = args
        println("fake supplier: $mode")
        println("进度 1/2")
        when (mode) {
            "fail" -> {
                println("boom")
                exitProcess(3)
            }
            "sleep" -> {
                println("sleeping")
                Thread.sleep(60_000)
                exitProcess(0)
            }
            "full", "grid" -> {
                val input = LayerSet.fromJson(File("${inPrefix}_layers.json").readText())
                val seg = MiniJson.obj(MiniJson.parse(File("${inPrefix}_segment.json").readText()))
                val windowUs = if (mode == "grid") 50_000L else MiniJson.long(seg["window_us"], 0L)
                val start = MiniJson.long(seg["start_us"], 0L)
                val end = MiniJson.long(seg["end_us"], 0L)
                val n = ((end - start) / windowUs).toInt().coerceAtLeast(1)
                val bgId = input.nextLayerId()
                val noiseId = bgId + 1
                val ruleId = input.nextRuleId()
                val result = input
                    .withLayer(EventLayer(bgId, "背景（假）", 0xFF5B7C99.toInt(), kind = LayerKind.BACKGROUND))
                    .withLayer(EventLayer(noiseId, "噪声（假）", 0xFF38E69A.toInt(), kind = LayerKind.NOISE))
                    .withRuleFirst(
                        LayerRule.MotionField(
                            ruleId, bgId, windowUs, start - input.baseEventTsUs,
                            LongArray(n), LongArray(n), BooleanArray(n) { true }, threshold = 2
                        )
                    )
                    .withRule(LayerRule.Noise(id = ruleId + 1, layerId = noiseId, model = LayerRule.Noise.BAF, radius = 1, dtTicks = 8))
                File("${outPrefix}_layers.json").writeText(result.toJson())
                File("${outPrefix}_report.txt").writeText("fake report: $n windows of $windowUs us\n")
            }
            "additions" -> {
                val own = LayerSet(baseEventTsUs = 0L)
                    .withLayer(EventLayer(1, "背景（另一个）", 0xFF5B7C99.toInt(), kind = LayerKind.BACKGROUND))
                    .withLayer(EventLayer(2, "物体（另一个）", 0xFFFF8C42.toInt(), kind = LayerKind.MOTION))
                    .withRule(LayerRule.MotionField(1, 1, 40_000L, 0L, LongArray(8), LongArray(8), BooleanArray(8) { true }, threshold = 2))
                    .withRule(LayerRule.BoxTime(2, 2, 20, 10, 40, 30, 0L, 400_000L))
                File(outDir, "other_layers.json").writeText(own.toJson())
            }
            else -> exitProcess(2)
        }
        println("进度 2/2 done")
    }
}
