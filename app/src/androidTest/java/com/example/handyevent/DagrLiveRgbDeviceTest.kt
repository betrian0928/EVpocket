package com.example.handyevent

import android.Manifest
import android.os.SystemClock
import android.widget.ImageButton
import androidx.camera.view.PreviewView
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.security.MessageDigest
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit

/** Opt-in physical rear-camera test. Keeps frames in bounded RAM; writes no photos/video. */
@RunWith(AndroidJUnit4::class)
class DagrLiveRgbDeviceTest {
    @Test
    fun previewDeliversOwnedFramesToRgbInferenceAndStopsAcrossRebinds() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        instrumentation.uiAutomation.grantRuntimePermission(context.packageName, Manifest.permission.CAMERA)
        val root = File(InstrumentationRegistry.getArguments().getString("dagrRgbDir") ?:
            File(context.filesDir, "dagr-rgb").absolutePath)
        val model = File(root, "dagr_rgb.onnx")
        assertTrue("Push the validated DAGr RGB model first", model.isFile)
        val digest = MessageDigest.getInstance("SHA-256")
        model.inputStream().use { input ->
            val bytes = ByteArray(1 shl 18)
            while (true) {
                val count = input.read(bytes)
                if (count < 0) break
                digest.update(bytes, 0, count)
            }
        }
        assertEquals("e0dbff59236769ee178b5a8d29675502495b22c05d68c9c3178e491af8aac8a9",
            digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) })

        val frames = ArrayBlockingQueue<OwnedRgbFrame>(1)
        val listener = RgbCameraRepository.ColorFrameListener { frame ->
            // Never run inference on CameraX's analyzer executor, and never build a backlog.
            if (!frames.offer(frame)) { frames.poll(); frames.offer(frame) }
        }
        fun nextFrame(): OwnedRgbFrame = frames.poll(15, TimeUnit.SECONDS)
            ?: throw AssertionError("Live preview supplied no RGB frame in 15 s")
        val repo = RgbCameraRepository.get()
        val samples = JSONArray()
        repo.addColorFrameListener(listener)
        try {
            ActivityScenario.launch(MainActivity::class.java).use { scenario ->
                fun toggle() = scenario.onActivity {
                    assertTrue(it.findViewById<ImageButton>(R.id.btnRgbToggle).performClick())
                }
                toggle()
                val first = nextFrame()
                fun verifyPreviewMapping(frame: OwnedRgbFrame) {
                    assertNotNull("Live analysis must preserve its shared ViewPort transform", frame.previewTransform)
                    val deadline = System.nanoTime() + 10_000_000_000L
                    var checked = false
                    while (!checked && System.nanoTime() < deadline) {
                        scenario.onActivity {
                            val preview = it.findViewById<PreviewView>(R.id.previewViewRgb)
                            val target = preview.outputTransform
                            if (target != null && preview.previewStreamState.value == PreviewView.StreamState.STREAMING) {
                                val box = AlgorithmBox(frame.cropLeft.toFloat(), frame.cropTop.toFloat(),
                                    (frame.cropLeft + frame.width).toFloat(), (frame.cropTop + frame.height).toFloat())
                                val observation = RgbDetectionObservation(frame.streamGeneration, frame.timestampNs,
                                    frame.timestampSource, SensorGeometry(frame.sourceWidth, frame.sourceHeight),
                                    listOf(AlgorithmDetection(1, "viewport landmark", 1f, box)), 0, frame.previewTransform)
                                val mapped = RgbPreviewMapper.map(observation, target, frame.streamGeneration,
                                    preview.width, preview.height).single().box
                                // CameraX rounds crop rects to integral pixels at each use-case resolution.
                                assertEquals(0f, mapped.x1, 4f)
                                assertEquals(0f, mapped.y1, 4f)
                                assertEquals(preview.width.toFloat(), mapped.x2, 4f)
                                assertEquals(preview.height.toFloat(), mapped.y2, 4f)
                                assertTrue(RgbPreviewMapper.map(observation, target, frame.streamGeneration + 1,
                                    preview.width, preview.height).isEmpty())
                                checked = true
                            }
                        }
                        if (!checked) Thread.sleep(20)
                    }
                    assertTrue("Actual preview transform never became ready", checked)
                }
                verifyPreviewMapping(first)
                val snapshot = first.copyRgbBytes()
                assertTrue(first.streamGeneration > 0L)
                assertTrue(first.timestampNs > 0L)
                assertEquals(first.width * first.height * 3, snapshot.size)
                assertTrue(first.rgbBuffer().isReadOnly)
                var previous = first
                repeat(5) {
                    val frame = nextFrame()
                    assertEquals(first.streamGeneration, frame.streamGeneration)
                    assertEquals(first.timestampSource, frame.timestampSource)
                    assertTrue("Camera timestamps must advance", frame.timestampNs > previous.timestampNs)
                    previous = frame
                }
                assertArrayEquals("Camera buffer reuse changed an owned frame", snapshot, first.copyRgbBytes())

                DagrRgbRunner(model).use { runner ->
                    repeat(2) {
                        val frame = nextFrame()
                        val started = SystemClock.elapsedRealtimeNanos()
                        val prepared = DagrImagePreprocessor.prepare(frame,
                            DagrImageRoi(0, 0, frame.width, frame.height))
                        assertEquals(frame.streamGeneration, prepared.streamGeneration)
                        assertEquals(frame.timestampNs, prepared.timestampNs)
                        val result = runner.run(prepared.bgrChw)
                        val detections = DagrHeadPostprocessor.decode(result.heads,
                            DagrRgbRunner.MODEL_WIDTH, DagrRgbRunner.MODEL_HEIGHT,
                            confidenceThreshold = 0.3f)
                        val ended = SystemClock.elapsedRealtimeNanos()
                        assertEquals(5, result.features.size)
                        assertEquals(2, result.heads.size)
                        val sample = JSONObject().put("sourceWidth", frame.sourceWidth)
                            .put("sourceHeight", frame.sourceHeight)
                            .put("crop", JSONArray(listOf(frame.cropLeft, frame.cropTop, frame.width, frame.height)))
                            .put("rotationDegrees", frame.rotationDegrees)
                            .put("timestampSource", frame.timestampSource.name)
                            .put("timestampNs", frame.timestampNs)
                            .put("streamGeneration", frame.streamGeneration)
                            .put("preprocessNs", prepared.preprocessNs)
                            .put("rgbInferenceNs", result.inferenceNs)
                            .put("processingNs", ended - started)
                            .put("detections", detections.size)
                        if (frame.timestampSource == RgbTimestampSource.REALTIME) {
                            val inputAge = started - frame.timestampNs
                            assertTrue("REALTIME frame timestamp is in the future", inputAge >= 0L)
                            assertTrue("Latest-frame input is stale by over 2 s", inputAge < 2_000_000_000L)
                            sample.put("inputAgeNs", inputAge).put("captureToResultNs", ended - frame.timestampNs)
                        }
                        samples.put(sample)
                    }
                }
                assertArrayEquals(snapshot, first.copyRgbBytes())
                toggle()
                // Allow a callback already entered before close; retained frames keep their generation.
                SystemClock.sleep(250)
                frames.clear()
                assertNull("RGB frames continued after camera off", frames.poll(750, TimeUnit.MILLISECONDS))
                toggle()
                val rebound = nextFrame()
                verifyPreviewMapping(rebound)
                assertTrue("A rebind reused the previous camera generation",
                    rebound.streamGeneration > first.streamGeneration)
                assertTrue(rebound.timestampNs > previous.timestampNs)
                toggle()
                SystemClock.sleep(250)
                frames.clear()
                // A start immediately followed by stop must invalidate the pending provider callback.
                scenario.onActivity {
                    val button = it.findViewById<ImageButton>(R.id.btnRgbToggle)
                    button.performClick()
                    button.performClick()
                    assertFalse(button.isSelected)
                }
                assertNull("A cancelled camera start still delivered frames",
                    frames.poll(750, TimeUnit.MILLISECONDS))
            }
        } finally { repo.removeColorFrameListener(listener) }
        println("DAGR_LIVE_RGB_JSON " + JSONObject().put("samples", samples)
            .put("ownedBufferStable", true).put("rebindAndCancellationPassed", true)
            .put("sharedPreviewViewPortMappingPassed", true)
            .put("associationEvaluated", false).put("videoRecorded", false))
    }
}
