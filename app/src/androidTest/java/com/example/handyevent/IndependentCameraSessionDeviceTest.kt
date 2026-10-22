package com.example.handyevent

import android.Manifest
import android.os.SystemClock
import android.widget.ImageButton
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

/** Physical RGB plus synthetic event input: exercises the real two-model owner, not association. */
@RunWith(AndroidJUnit4::class)
class IndependentCameraSessionDeviceTest {
    @Test fun independentModelsKeepOwnCoordinatesAndInvalidateResultsAcrossCameraRebind() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        instrumentation.uiAutomation.grantRuntimePermission(context.packageName, Manifest.permission.CAMERA)
        val model = File(context.filesDir, "dagr-rgb/dagr_rgb.onnx")
        assertTrue("Push the validated RGB model first", model.isFile)
        val golden = DagrGolden("golden_event_person", File(context.filesDir, "event-person"))
        val xyp = golden.ints("mixed_xyp")
        val ts = golden.ints("mixed_ts")
        val source = EventSourceEpoch(SensorGeometry(1280, 720))
        val requests = EventRequestEpochs(1, source)
        val decoder = LiveEventDecoder(source::accepts)
        val decodedXyp = IntArray(1024)
        val decodedTs = IntArray(1024)
        fun rawBatch(offset: Int): ByteArray {
            val raw = ByteArray(1024 * 8)
            var position = 0
            fun word(value: Int) {
                raw[position++] = value.toByte()
                raw[position++] = (value ushr 8).toByte()
            }
            for (i in offset until offset + 1024) {
                word(0x8000 or ((ts[i] ushr 12) and 0xFFF))
                word(0x6000 or (ts[i] and 0xFFF))
                word((xyp[i] ushr 1) and 0x3FF)
                word(0x2000 or ((xyp[i] ushr 11) and 0x7FF) or ((xyp[i] and 1) shl 11))
            }
            return raw
        }
        val frames = ArrayBlockingQueue<OwnedRgbFrame>(1)
        val consumer = AtomicReference<IndependentCameraBinding?>()
        val listener = RgbCameraRepository.ColorFrameListener { frame ->
            if (!frames.offer(frame)) { frames.poll(); frames.offer(frame) }
            consumer.get()?.offerRgb(frame)
        }
        val session = IndependentCameraSession(
            { DagrRgbObservationProcessor(model, DagrImageRoi::fullFrame) },
            { sink, failure -> EventDetector(context, sink, failure) }, eventCapacity = 4096)
        val binding = IndependentCameraBinding(session, { source.state },
            { RgbCameraRepository.get().analysisSource.value })
        val samples = JSONArray()
        fun nextFrame() = frames.poll(15, TimeUnit.SECONDS)
            ?: throw AssertionError("No physical RGB frame")
        fun waitFor(condition: (IndependentCameraState) -> Boolean) {
            val deadline = SystemClock.elapsedRealtime() + 20_000
            while (true) {
                val state = session.state.value
                assertNull("RGB branch failed: ${state.rgbError}", state.rgbError)
                assertNull("Event branch failed: ${state.eventError}", state.eventError)
                if (condition(state)) return
                if (SystemClock.elapsedRealtime() >= deadline) throw AssertionError("Session timed out: $state")
                SystemClock.sleep(10)
            }
        }
        fun exercise(first: OwnedRgbFrame): Long {
            val previousRequest = requests.completedGeneration(0)
            val initializing = requireNotNull(source.beginInitialization())
            assertFalse(source.state.active)
            binding.snapshot()
            val active = requireNotNull(source.activate(initializing.generation))
            val eventGeneration = active.generation
            if (previousRequest > 0) {
                // A request submitted before re-init stays old when requeue fails.
                assertFalse(requests.submit(0) { false })
                assertEquals(previousRequest, requests.completedGeneration(0))
                val stale = rawBatch(0)
                assertEquals(0, decoder.decode(previousRequest, stale, 0, stale.size, decodedXyp, decodedTs))
            }
            assertTrue(requests.submit(0) { true })
            assertEquals(eventGeneration, requests.completedGeneration(0))
            binding.snapshot()
            assertEquals(eventGeneration, session.state.value.eventGeneration)
            assertEquals(first.streamGeneration, session.state.value.rgbGeneration)
            assertNull(session.state.value.rgb)
            assertNull(session.state.value.event)
            // Listener may already have offered a newer frame; admission of this one is optional.
            binding.offerRgb(first)
            waitFor { it.rgbPhase == AlgorithmPhase.RUNNING && it.eventPhase == AlgorithmPhase.RUNNING }
            fun offerDecoded(offset: Int) {
                val raw = rawBatch(offset)
                val count = decoder.decode(requests.completedGeneration(0), raw, 0, raw.size, decodedXyp, decodedTs)
                assertEquals(1024, count)
                assertArrayEquals(xyp.copyOfRange(offset, offset + count), decodedXyp)
                assertArrayEquals(ts.copyOfRange(offset, offset + count), decodedTs)
                assertTrue(binding.offerEvents(decodedXyp, decodedTs, count, source.state))
                decodedXyp.fill(-1) // producer is free to reuse storage immediately after offering
                decodedTs.fill(-1)
            }
            offerDecoded(0)
            waitFor { it.eventBatchesProcessed == 1L }
            offerDecoded(1024)
            waitFor { it.event != null && it.rgb != null }
            val state = session.state.value
            val event = requireNotNull(state.event)
            val rgb = requireNotNull(state.rgb)
            assertEquals(eventGeneration, event.streamGeneration)
            assertEquals(1_000_000L, event.windowStartTimestampUs)
            assertEquals(1_080_000L, event.windowEndTimestampUs)
            assertEquals(SensorGeometry(1280, 720), event.geometry)
            assertEquals(first.streamGeneration, rgb.streamGeneration)
            assertEquals(first.timestampSource, rgb.timestampSource)
            assertEquals(SensorGeometry(first.sourceWidth, first.sourceHeight), rgb.geometry)
            assertTrue(rgb.timestampNs >= first.timestampNs)
            for (detection in rgb.detections) {
                assertTrue(detection.classId in 0..1)
                assertTrue(detection.box.x1 >= 0 && detection.box.y1 >= 0)
                assertTrue(detection.box.x2 <= rgb.geometry.width && detection.box.y2 <= rgb.geometry.height)
            }
            samples.put(JSONObject().put("eventGeneration", event.streamGeneration)
                .put("rgbGeneration", rgb.streamGeneration)
                .put("rgbGeometry", JSONArray(listOf(rgb.geometry.width, rgb.geometry.height)))
                .put("eventGeometry", JSONArray(listOf(event.geometry.width, event.geometry.height)))
                .put("rgbTimestampSource", rgb.timestampSource.name).put("rgbTimestampNs", rgb.timestampNs)
                .put("eventStartUs", event.windowStartTimestampUs).put("eventEndUs", event.windowEndTimestampUs)
                .put("rgbProcessingNs", rgb.processingNs).put("eventInferenceMs", event.inferenceMs)
                .put("rgbDetections", rgb.detections.size).put("eventDetections", event.detections.size)
                .put("rgbReplaced", state.rgbReplaced).put("eventReplaced", state.eventReplaced))
            return eventGeneration
        }
        val repository = RgbCameraRepository.get()
        repository.addColorFrameListener(listener)
        consumer.set(binding)
        try {
            ActivityScenario.launch(MainActivity::class.java).use { scenario ->
                fun toggle() = scenario.onActivity {
                    assertTrue(it.findViewById<ImageButton>(R.id.btnRgbToggle).performClick())
                }
                toggle()
                val first = nextFrame()
                val firstEventGeneration = exercise(first)
                toggle()
                binding.snapshot()
                assertEquals(AlgorithmPhase.OFF, session.state.value.rgbPhase)
                assertNull(session.state.value.rgb)
                assertNull(session.state.value.event)
                assertFalse(binding.offerRgb(first))
                SystemClock.sleep(250)
                frames.clear()
                assertNull(frames.poll(500, TimeUnit.MILLISECONDS))
                toggle()
                val rebound = nextFrame()
                assertTrue(rebound.streamGeneration > first.streamGeneration)
                val secondEventGeneration = exercise(rebound)
                assertTrue(secondEventGeneration > firstEventGeneration)
                assertFalse(binding.offerRgb(first))
                assertFalse(binding.offerEvents(xyp, ts, 1024,
                    EventSourceState(firstEventGeneration, true, SensorGeometry(1280, 720))))
                toggle()
                binding.snapshot()
            }
        } finally {
            consumer.set(null)
            source.close()
            repository.removeColorFrameListener(listener)
            binding.close()
            assertTrue("Session teardown timed out", session.awaitClosed(15, TimeUnit.SECONDS))
        }
        assertNull(session.state.value.rgb)
        assertNull(session.state.value.event)
        println("INDEPENDENT_CAMERA_SESSION_JSON " + JSONObject().put("samples", samples)
            .put("physicalRgb", true).put("syntheticEvents", true).put("sameScene", false)
            .put("clockRelationEstablished", false).put("associationEvaluated", false)
            .put("productionEvt3Decoder", true).put("simulatedUsbReset", true)
            .put("productionSourceBinding", true)
            .put("rebindPassed", true).put("videoRecorded", false))
    }
}
