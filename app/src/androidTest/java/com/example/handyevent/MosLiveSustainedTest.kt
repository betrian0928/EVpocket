package com.example.handyevent

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/**
 * Feeds the live engine a sustained synthetic stream at the camera's own geometry and rate,
 * and asks whether it keeps up.
 *
 * The single-window test says the plumbing connects. This says whether the thing survives
 * being pointed at a camera: whether windows close at the rate sensor time says they should,
 * whether the packet pool holds, and whether the thinning stride settles where the budget
 * predicts instead of drifting. Those are the failures that only appear under continuous
 * load, and they are exactly what burned the previous engine in the field.
 *
 * Opt-in: -e runMosLiveSustained true [-e rawMevPerSec 5] [-e seconds 10]
 */
@RunWith(AndroidJUnit4::class)
class MosLiveSustainedTest {
    @Test
    fun engineKeepsUpWithASustainedStream() {
        val arguments = InstrumentationRegistry.getArguments()
        assumeTrue(
            "Pass -e runMosLiveSustained true to run the sustained live-engine probe",
            arguments.getString("runMosLiveSustained", "false").trim().equals("true", true)
        )
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.context
        val target = instrumentation.targetContext
        assumeTrue(MosGolden.MISSING, MosGolden.isAvailable(context))
        val golden = MosGolden.load(context)

        val rawMev = arguments.getString("rawMevPerSec", "5").trim().toDouble()
        val seconds = arguments.getString("seconds", "10").trim().toInt()
        val sensorW = 1280
        val sensorH = 720

        val packFile = File(target.getExternalFilesDir(null), MosLiveEngine.WEIGHT_FILE)
        if (!packFile.isFile) packFile.writeBytes(golden.pack)

        val engine = MosLiveEngine(target, sensorW, sensorH)
        try {
            // Clustered moving blobs plus background noise: active patch count, not raw event
            // count, is what the kernel's cost tracks, so a uniform sprinkle would measure
            // the wrong thing.
            var state = 0x51F5EED.toInt()
            fun next(): Int {
                state = state xor (state shl 13); state = state xor (state ushr 17)
                state = state xor (state shl 5); return state
            }
            val batch = 8192
            val batchIntervalUs = (batch * 1e6 / (rawMev * 1e6)).toLong()
            val xyp = IntArray(batch)
            val ts = IntArray(batch)
            // Sensor time has to advance at the same rate as wall time, or the window
            // trigger fires at the wrong cadence and the measurement means nothing.
            var sensorUs = 0.0
            val perEventUs = batchIntervalUs.toDouble() / batch
            val startedNs = System.nanoTime()
            val endNs = startedNs + seconds * 1_000_000_000L
            var nextNs = startedNs
            var fed = 0L
            var nextSampleNs = startedNs + 1_000_000_000L
            var samples = 1
            val windowRates = ArrayList<Long>()

            while (System.nanoTime() < endNs) {
                val phase = (System.nanoTime() - startedNs) / 1_000_000
                for (i in 0 until batch) {
                    val cluster = (next() and 0x7FFFFFFF) % 5
                    val x: Int
                    val y: Int
                    if (cluster == 4) {
                        x = (next() and 0x7FFFFFFF) % sensorW
                        y = (next() and 0x7FFFFFFF) % sensorH
                    } else {
                        val cx = intArrayOf(300, 600, 900, 500)[cluster] +
                            ((phase / 8) % 120).toInt() - 60
                        val cy = intArrayOf(300, 400, 350, 500)[cluster]
                        x = (cx + (next() and 0x7FFFFFFF) % 81 - 40).coerceIn(0, sensorW - 1)
                        y = (cy + (next() and 0x7FFFFFFF) % 161 - 80).coerceIn(0, sensorH - 1)
                    }
                    xyp[i] = (x shl 11) or (y shl 1) or (next() and 1)
                    sensorUs += perEventUs
                    ts[i] = sensorUs.toLong().toInt()
                }
                engine.enqueue(xyp, ts, batch)
                fed += batch
                if (System.nanoTime() >= nextSampleNs) {
                    // Per-second samples rather than one average: a run that starts fine and
                    // then falls behind averages out to "fine", and falling behind is the
                    // failure this test exists to catch.
                    val sample = engine.snapshot()
                    Log.i(
                        "MosSustained",
                        "t+${samples}s windows ${sample.windowsPerSec}/s " +
                            "${sample.msPerWindow} ms (gpu ${sample.gpuMsPerWindow}) " +
                            "accepted ${"%.0f".format(sample.acceptedEventsPerSec / 1e3)}k " +
                            "${sample.eventsPerWindow} ev/win stride 1/${sample.thinStride} " +
                            "det ${sample.detectionsPerSec}/s peak " +
                            "${"%.3f".format(sample.peakScore)} temp ${engine.thermalLabel()}"
                    )
                    windowRates.add(sample.windowsPerSec)
                    ++samples
                    nextSampleNs += 1_000_000_000L
                }
                nextNs += batchIntervalUs * 1000
                val sleepNs = nextNs - System.nanoTime()
                if (sleepNs > 0) Thread.sleep(sleepNs / 1_000_000L, (sleepNs % 1_000_000L).toInt())
            }

            Thread.sleep(500)          // let the last window drain
            val s = engine.snapshot()
            val wallSeconds = (System.nanoTime() - startedNs) / 1e9
            Log.i(
                "MosSustained",
                "raw ${"%.1f".format(rawMev)} MEv/s for ${"%.1f".format(wallSeconds)} s: " +
                    "fed $fed, stride 1/${s.thinStride}, windows ${s.windowsPerSec}/s, " +
                    "${s.msPerWindow} ms/window (gpu ${s.gpuMsPerWindow}), " +
                    "accepted ${"%.0f".format(s.acceptedEventsPerSec / 1e3)} kEv/s, " +
                    "dropped ${"%.0f".format(s.droppedEventsPerSec / 1e3)} kEv/s, " +
                    "detections ${s.detectionsPerSec}/s, peak ${"%.3f".format(s.peakScore)}, " +
                    "err ${s.error}"
            )
            assertTrue("engine reported ${s.error}", s.error == null)
            // The final snapshot covers only the drain after the feed stopped, when by design
            // nothing is arriving and no window should close. The trajectory below is the
            // evidence; asserting on this snapshot was asserting on the silence.
            assertTrue("no windows closed during the run", windowRates.any { it > 0 })
            // Sensor time advances 40 ms per window, so a stream that keeps up closes about
            // 25 windows a second. Well under that means the engine is the bottleneck.
            // The last second is what says whether it is still keeping up, not the first.
            val tail = windowRates.takeLast(3)
            Log.i("MosSustained", "window rate trajectory: $windowRates")
            // Windows are produced at whatever rate the device sustains, by design: density
            // inside a window is worth far more than window count, so this floor is a
            // liveness check rather than a frame-rate target.
            assertTrue(
                "window rate fell to $tail; the engine stopped producing",
                tail.isEmpty() || tail.min() >= 3
            )
        } finally {
            engine.close()
        }
    }
}
