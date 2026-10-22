package com.example.handyevent

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.security.MessageDigest
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference
import java.util.concurrent.atomic.AtomicBoolean

/** Existing bundled event-only model, independently checked at input and all five raw channels.
 * Synthetic windows establish execution parity, not recognition accuracy or RGB association.
 */
@RunWith(AndroidJUnit4::class)
class EventPersonDeviceTest {
    @Test
    fun closingInsideInferenceCallbackDoesNotJoinItselfOrPublishAfterClose() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val closedFromCallback = CountDownLatch(1)
        val resultWasPublished = AtomicBoolean(false)
        val failure = AtomicReference<Throwable?>()
        lateinit var processor: EventDetector
        processor = EventDetector(context, resultSink = { resultWasPublished.set(true) },
            failureSink = { _, error -> failure.set(error); closedFromCallback.countDown() },
            inferenceObserver = { _, _ ->
                val started = System.nanoTime()
                processor.close()
                try {
                    assertTrue("Callback close joined its own worker",
                        System.nanoTime() - started < 500_000_000L)
                } catch (t: Throwable) { failure.set(t) }
                closedFromCallback.countDown()
            })
        try {
            processor.processEvents(intArrayOf(2000 shl 11), intArrayOf(1_000_000), 1, 1)
            processor.processEvents(intArrayOf(2000 shl 11), intArrayOf(1_080_000), 1, 1)
            assertTrue(closedFromCallback.await(15, TimeUnit.SECONDS))
            Thread.sleep(100) // allow the rest of the already-entered callback to unwind
            failure.get()?.let { throw AssertionError("Closing from inference failed", it) }
            assertFalse(resultWasPublished.get())
            processor.close() // idempotent
        } finally { processor.close() }
    }

    @Test
    fun actualEventProcessorPreprocessingAndRawOutputsMatchDesktop() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val golden = DagrGolden("golden_event_person", File(context.filesDir, "event-person"))
        val digest = MessageDigest.getInstance("SHA-256")
        context.assets.open("model.onnx").use { stream ->
            val buffer = ByteArray(64 * 1024)
            while (true) {
                val n = stream.read(buffer)
                if (n < 0) break
                digest.update(buffer, 0, n)
            }
        }
        assertEquals(golden.manifest.getString("model_sha256"),
            digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) })
        val reports = JSONArray()
        for (case in listOf("mixed", "empty")) {
            val expectedImage = golden.floats("${case}_image")
            val expectedRaw = golden.floats("${case}_raw")
            val xyp = golden.ints("${case}_xyp")
            val timestamps = golden.ints("${case}_ts")
            val latch = CountDownLatch(1)
            val failure = AtomicReference<Throwable?>()
            val frame = AtomicReference<AlgorithmFrame?>()
            var observed = false
            var worstError = 0f
            val processor = EventDetector(context,
                resultSink = { frame.set(it); latch.countDown() },
                failureSink = { _, error -> failure.set(error); latch.countDown() },
                inferenceObserver = { image, raw ->
                    assertArrayEquals("$case actual event preprocessing", expectedImage, image, 0f)
                    assertEquals(5, raw.size)
                    println("EVENT_PERSON_SCORE_RANGE_JSON " + JSONObject().put("case", case)
                        .put("minimum", raw[4].minOrNull()!!.toDouble())
                        .put("maximum", raw[4].maxOrNull()!!.toDouble()))
                    for (channel in 0 until 5) {
                        val reference = expectedRaw.copyOfRange(channel * 5040, (channel + 1) * 5040)
                        val error = DagrGolden.maxAbsDiff(raw[channel], reference).first /
                            maxOf(1f, DagrGolden.maxAbs(reference))
                        assertTrue("$case channel $channel normalized error $error", error.isFinite() && error < 1e-4f)
                        worstError = maxOf(worstError, error)
                    }
                    observed = true
                })
            try {
                processor.processEvents(xyp.copyOfRange(0, 1024), timestamps.copyOfRange(0, 1024), 1024, 7)
                processor.processEvents(xyp.copyOfRange(1024, 2048), timestamps.copyOfRange(1024, 2048), 1024, 7)
                assertTrue("$case inference timed out", latch.await(15, TimeUnit.SECONDS))
                failure.get()?.let { throw AssertionError("$case device inference failed", it) }
                assertTrue("No input/raw-output observation", observed)
                val result = requireNotNull(frame.get())
                assertEquals(7L, result.streamGeneration)
                assertEquals(1_000_000L, result.windowStartTimestampUs)
                assertEquals(1_080_000L, result.windowEndTimestampUs)
                assertEquals(SensorGeometry(1280, 720), result.geometry)
                val expectedDetections = EventPersonPostprocessor.decode(
                    Array(5) { c -> expectedRaw.copyOfRange(c * 5040, (c + 1) * 5040) })
                assertEquals(expectedDetections, result.detections)
                reports.put(JSONObject().put("case", case).put("inputBitwiseEqual", true)
                    .put("rawNormalizedMaxError", worstError.toDouble())
                    .put("detections", result.detections.size).put("inferenceMs", result.inferenceMs))
            } finally { processor.close() }
        }
        println("EVENT_PERSON_PARITY_JSON " + JSONObject().put("samples", reports)
            .put("synthetic", true).put("accuracyEvaluated", false).put("associationEvaluated", false))
    }
}
