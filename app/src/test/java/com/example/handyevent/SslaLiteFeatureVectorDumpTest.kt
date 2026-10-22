package com.example.handyevent

import org.junit.Assume.assumeTrue
import org.junit.Test

/**
 * Dumps a descriptor built by the real scheduler so the Python feature extractor used for
 * MOS_S-lite training can be checked against it rather than against a reading of the code.
 *
 * Skipped unless -DdumpSslaFeatures=true, because its output is a build artefact, not an
 * assertion.
 */
class SslaLiteFeatureVectorDumpTest {
    @Test
    fun `dump a descriptor for the python extractor`() {
        assumeTrue(System.getProperty("dumpSslaFeatures") == "true")

        val config = SslaLiteConfig(
            sensorWidth = 64,
            sensorHeight = 48,
            tileSize = 4,
            microBatchUs = 1_000,
            topK = 6
        )
        val backend = SslaLiteCpuReferenceBackend(config, stateChannels = 12, layerCount = 2)
        val scheduler = SslaLiteScheduler(config, backend)

        // A deterministic spread of events: several tiles, varied counts and polarities.
        val xs = intArrayOf(2, 3, 2, 17, 18, 19, 40, 41, 33, 34, 35, 9, 10, 61, 62, 5)
        val ys = intArrayOf(1, 2, 3, 9, 10, 11, 20, 21, 30, 31, 32, 44, 45, 5, 6, 40)
        val ps = intArrayOf(1, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0)
        val packed = IntArray(xs.size) { (xs[it] shl 11) or (ys[it] shl 1) or ps[it] }
        val timestamps = IntArray(xs.size) { it * 10 }

        scheduler.offer(packed, timestamps, packed.size)
        val descriptor = scheduler.flush()!!.descriptor

        val out = StringBuilder()
        out.append("SENSOR ${config.sensorWidth} ${config.sensorHeight} ${config.tileSize}\n")
        out.append("EVENTS\n")
        for (index in xs.indices) out.append("${xs[index]} ${ys[index]} ${ps[index]} ${timestamps[index]}\n")
        out.append("SEEDS ${descriptor.seedTileIndices.joinToString(" ")}\n")
        out.append("ACTIVE ${descriptor.activeTileIndices.joinToString(" ")}\n")
        out.append("FEATURES\n")
        for (i in descriptor.activeTileIndices.indices) {
            val base = i * SslaLiteDispatchDescriptor.FEATURE_COUNT
            out.append(
                (0 until SslaLiteDispatchDescriptor.FEATURE_COUNT)
                    .joinToString(" ") { "%.9e".format(descriptor.features[base + it]) }
            )
            out.append("\n")
        }
        // The test JVM runs on the host, so an absolute POSIX path is not portable.
        val target = java.io.File("build/ssla_feature_golden.txt").absoluteFile
        target.parentFile?.mkdirs()
        target.writeText(out.toString())
        println("wrote $target")
    }
}
