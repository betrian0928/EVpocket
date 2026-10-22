package com.example.handyevent

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/**
 * Exercises the live engine the switch actually turns on: real events in through the ingest
 * path, a published frame out. Compiling is not the same as running -- the packet pool, the
 * timestamp unwrapping, the window trigger and the JNI hand-off only meet each other here.
 */
@RunWith(AndroidJUnit4::class)
class MosLiveEngineTest {
    @Test
    fun liveEngineIngestsEventsAndPublishesAFrame() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.context
        val target = instrumentation.targetContext
        assumeTrue(MosGolden.MISSING, MosGolden.isAvailable(context))
        val golden = MosGolden.load(context)

        // The engine loads its weights the way the app does, from the app's own files
        // directory, so the test has to put them there rather than hand them over directly.
        val packFile = File(target.getExternalFilesDir(null), MosLiveEngine.WEIGHT_FILE)
        packFile.writeBytes(golden.pack)

        // Sensor geometry equal to the model's makes the centre crop an identity, which keeps
        // this test about the live plumbing; the resolution mapping has its own test.
        val engine = MosLiveEngine(target, sensorWidth = 346, sensorHeight = 260)
        try {
            val packed = IntArray(golden.count)
            val ts = IntArray(golden.count)
            for (i in 0 until golden.count) {
                packed[i] = (golden.xs[i] shl 11) or (golden.ys[i] shl 1) or
                    (if (golden.ps[i] > 0) 1 else 0)
                ts[i] = golden.ts[i].toInt()
            }
            engine.enqueue(packed, ts, golden.count)

            var frame: AlgorithmFrame? = null
            val deadline = System.currentTimeMillis() + 10_000
            while (System.currentTimeMillis() < deadline) {
                frame = engine.latestFrame
                if (frame != null) break
                Thread.sleep(50)
            }
            val stats = engine.snapshot()
            Log.i(
                "MosLive",
                "frame=${frame != null} detections=${frame?.detections?.size} " +
                    "inferenceMs=${frame?.inferenceMs} peak=${"%.4f".format(stats.peakScore)} " +
                    "accepted=${stats.acceptedEventsPerSec} stride=${stats.thinStride} " +
                    "error=${stats.error}"
            )
            assertTrue("engine reported ${stats.error}", stats.error == null)
            assertNotNull("no frame published within 10 s", frame)
            assertTrue(
                "frame geometry should be the sensor's",
                frame!!.geometry.width == 346 && frame.geometry.height == 260
            )
            // Every published box must be inside the sensor, or the overlay draws off screen.
            for (detection in frame.detections) {
                assertTrue(
                    "box ${detection.box} outside the sensor",
                    detection.box.x1 >= 0f && detection.box.y1 >= 0f &&
                        detection.box.x2 <= 346f && detection.box.y2 <= 260f &&
                        detection.box.x2 >= detection.box.x1 &&
                        detection.box.y2 >= detection.box.y1
                )
            }
        } finally {
            engine.close()
            packFile.delete()
        }
    }
}
