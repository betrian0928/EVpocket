package com.example.handyevent

import android.Manifest
import android.content.Context
import android.hardware.usb.UsbManager
import android.widget.ImageButton
import android.widget.TextView
import android.view.MotionEvent
import androidx.camera.view.PreviewView
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.google.android.material.button.MaterialButton
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

/** Opt-in: requires the physical event camera and rear RGB camera. No fixture injection. */
@RunWith(AndroidJUnit4::class)
class IndependentPhysicalCameraDeviceTest {
    private fun waitFor(description: String, seconds: Int = 30, condition: () -> Boolean) {
        val deadline = System.nanoTime() + seconds * 1_000_000_000L
        while (!condition()) {
            if (System.nanoTime() >= deadline) throw AssertionError("Timed out: $description; " +
                "source=${EventStreamRepository.get().connectionState.value}; " +
                "mode=${AlgorithmModeController.state.value}")
            Thread.sleep(25)
        }
    }

    @Test fun physicalSourcesDeliverRepeatedDagrResultsThroughApplicationMode() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        assertFalse("Unlock the phone before physical camera checks",
            context.getSystemService(android.app.KeyguardManager::class.java).isKeyguardLocked)
        val usb = context.getSystemService(Context.USB_SERVICE) as UsbManager
        assertTrue("Attach the physical event camera before this test", usb.deviceList.isNotEmpty())
        instrumentation.uiAutomation.grantRuntimePermission(context.packageName, Manifest.permission.CAMERA)
        val repo = EventStreamRepository.get()
        val samples = JSONArray()
        AlgorithmModeController.select(AlgorithmMode.OFF, context)
        waitFor("algorithm off") { AlgorithmModeController.state.value.phase == AlgorithmPhase.OFF }
        try {
            ActivityScenario.launch(MainActivity::class.java).use { scenario ->
                scenario.onActivity {
                    it.window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                }
                waitFor("USB permission (allow the prompt on the phone)") {
                    usb.deviceList.values.any { usb.hasPermission(it) }
                }
                var rendererReady = false
                waitFor("event renderer") {
                    scenario.onActivity { rendererReady = it.renderer != null }
                    rendererReady
                }
                waitFor("automatic physical event initialization") {
                    repo.sourceState.value.active && repo.connectionState.value.phase == EventStreamRepository.Phase.STREAMING
                }
                val eventSource = repo.sourceState.value
                assertEquals(SensorGeometry(1280, 720), eventSource.geometry)
                val connectedReader = repo.reader
                assertNotNull(connectedReader)
                scenario.onActivity { activity -> repeat(6) { activity.scanDevices(); activity.connectReader() } }
                assertSame(connectedReader, repo.reader)
                assertEquals(eventSource.generation, repo.sourceState.value.generation)
                scenario.onActivity {
                    it.findViewById<MaterialButton>(R.id.btnModeDualDetection).performClick()
                }
                waitFor("physical RGB analysis") { RgbCameraRepository.get().analysisSource.value.active }
                val rgbSource = RgbCameraRepository.get().analysisSource.value
                waitFor("ROI metadata") { AlgorithmModeController.independentSnapshot()?.rgb?.previewTransform != null }
                var initialRoiApplied = false
                waitFor("initial DAGr common ROI") {
                    scenario.onActivity {
                        val edit = it.findViewById<MaterialButton>(R.id.btnCommonRoiEdit)
                        if (edit.text != "应用") edit.performClick()
                        if (edit.text == "应用") { edit.performClick(); initialRoiApplied = edit.text == "调整区域" }
                    }
                    initialRoiApplied
                }
                waitFor("full DAGr running") {
                    AlgorithmModeController.independentSnapshot()?.phase == AlgorithmPhase.RUNNING
                }
                var lastRgb = Long.MIN_VALUE
                var lastEvent = Long.MIN_VALUE
                repeat(5) {
                    var view: IndependentCameraView? = null
                    waitFor("fresh RGB and event outputs") {
                        view = AlgorithmModeController.independentSnapshot()
                        val rgb = view?.rgb
                        val event = view?.event
                        rgb != null && event?.algorithmId == "dagr_s_50_fused_coarse_roi" && rgb.timestampNs > lastRgb &&
                            event.windowEndTimestampUs > lastEvent
                    }
                    val rgb = view!!.rgb!!
                    val event = view!!.event!!
                    assertEquals(rgbSource.generation, rgb.streamGeneration)
                    assertEquals(eventSource.generation, event.streamGeneration)
                    assertEquals(rgbSource.timestampSource, rgb.timestampSource)
                    assertNotNull(rgb.previewTransform)
                    assertTrue(event.windowEndTimestampUs >= event.windowStartTimestampUs)
                    lastRgb = rgb.timestampNs
                    lastEvent = event.windowEndTimestampUs
                    scenario.onActivity {
                        val preview = it.findViewById<PreviewView>(R.id.previewViewRgb)
                        assertNotNull(preview.outputTransform)
                        assertEquals(PreviewView.StreamState.STREAMING, preview.previewStreamState.value)
                        // Empty real detections are valid execution output, but do not show accuracy.
                        val visible = RgbPreviewMapper.map(rgb, preview.outputTransform,
                            rgbSource.generation, preview.width, preview.height)
                        for (detection in visible) {
                            assertTrue(detection.box.x1 >= 0 && detection.box.y1 >= 0)
                            assertTrue(detection.box.x2 <= preview.width && detection.box.y2 <= preview.height)
                        }
                    }
                    samples.put(JSONObject().put("rgbTimestampNs", rgb.timestampNs)
                        .put("rgbTimestampSource", rgb.timestampSource.name)
                        .put("rgbGeneration", rgb.streamGeneration)
                        .put("eventGeneration", event.streamGeneration)
                        .put("eventStartUs", event.windowStartTimestampUs)
                        .put("eventEndUs", event.windowEndTimestampUs)
                        .put("rgbProcessingNs", rgb.processingNs).put("eventInferenceMs", event.inferenceMs)
                        .put("rgbDetections", rgb.detections.size).put("eventDetections", event.detections.size)
                        .put("usbTotalBytes", repo.stats.value.totalBytes))
                }
                assertTrue("No USB payload reached repository statistics", repo.stats.value.totalBytes > 0)
                scenario.onActivity { it.findViewById<MaterialButton>(R.id.btnCommonRoiReset).performClick() }
                // Exercise the real main-screen controls without saving any camera pixels.
                var roiReady = false
                waitFor("ROI edit ready") {
                    scenario.onActivity {
                        assertTrue(it.findViewById<ImageButton>(R.id.btnRgbToggle).isSelected)
                        val edit = it.findViewById<MaterialButton>(R.id.btnCommonRoiEdit)
                        if (edit.text != "应用") edit.performClick()
                        roiReady = edit.text == "应用"
                    }
                    roiReady
                }
                scenario.onActivity {
                    it.findViewById<MaterialButton>(R.id.btnCommonRoiReset).performClick()
                    assertFalse(it.findViewById<MaterialButton>(R.id.btnCommonRoiReset).isEnabled)
                    it.findViewById<MaterialButton>(R.id.btnCommonRoiEdit).performClick()
                    for (id in listOf(R.id.rgbCommonRoi, R.id.eventCommonRoi)) {
                        val overlay = it.findViewById<CommonRoiOverlay>(id)
                        val before = overlay.selectedRect()!!
                        val time = android.os.SystemClock.uptimeMillis()
                        for ((action, dx, dy) in listOf(Triple(MotionEvent.ACTION_DOWN, 0f, 0f),
                            Triple(MotionEvent.ACTION_MOVE, 20f, 15f), Triple(MotionEvent.ACTION_UP, 20f, 15f))) {
                            MotionEvent.obtain(time, time + 16, action, before.left + dx, before.top + dy, 0).also { e ->
                                assertTrue(overlay.onTouchEvent(e)); e.recycle()
                            }
                        }
                        assertEquals(before.left + 20f, overlay.selectedRect()!!.left, .01f)
                        assertEquals(before.top + 15f, overlay.selectedRect()!!.top, .01f)
                    }
                    it.findViewById<MaterialButton>(R.id.btnCommonRoiEdit).performClick()
                    assertEquals("调整区域", it.findViewById<MaterialButton>(R.id.btnCommonRoiEdit).text.toString())
                    assertTrue(it.findViewById<TextView>(R.id.tvCommonRoiStatus).text.contains("身份尚未验证"))
                    it.findViewById<MaterialButton>(R.id.btnCommonRoiReset).performClick()
                    assertNull(it.findViewById<CommonRoiOverlay>(R.id.rgbCommonRoi).selectedRect())
                    it.findViewById<MaterialButton>(R.id.btnCommonRoiEdit).performClick()
                    it.findViewById<MaterialButton>(R.id.btnCommonRoiEdit).performClick()
                    it.findViewById<ImageButton>(R.id.btnRgbToggle).performClick()
                }
                var cleared = false
                waitFor("ROI invalidated after RGB close") {
                    scenario.onActivity {
                        cleared = !it.findViewById<MaterialButton>(R.id.btnCommonRoiReset).isEnabled &&
                            !RgbCameraRepository.get().analysisSource.value.active
                    }
                    cleared
                }
                // Re-tapping the selected dual button must reopen manually closed RGB.
                scenario.onActivity { it.findViewById<MaterialButton>(R.id.btnModeDualDetection).performClick() }
                waitFor("RGB auto reopen in selected dual mode") {
                    val source = RgbCameraRepository.get().analysisSource.value
                    source.active && source.generation != rgbSource.generation &&
                        AlgorithmModeController.independentSnapshot()?.rgb?.streamGeneration == source.generation
                }
                scenario.onActivity { it.findViewById<MaterialButton>(R.id.btnModeOff).performClick() }
                waitFor("mode teardown") { AlgorithmModeController.state.value.phase == AlgorithmPhase.OFF }
                assertNull(AlgorithmModeController.independentSnapshot())
                scenario.onActivity { it.findViewById<ImageButton>(R.id.btnRgbToggle).performClick() }
                scenario.onActivity { it.disconnectReader(); it.connectReader(); it.disconnectReader() }
                assertTrue("Connection worker did not finish cancellation", repo.awaitConnectionWork(8, java.util.concurrent.TimeUnit.SECONDS))
                assertNull(repo.reader)
                assertFalse(repo.sourceState.value.active)
                assertEquals(EventStreamRepository.Phase.IDLE, repo.connectionState.value.phase)
                scenario.recreate()
                waitFor("automatic event reconnect after Activity recreation") {
                    repo.sourceState.value.active && repo.sourceState.value.generation != eventSource.generation &&
                        repo.connectionState.value.phase == EventStreamRepository.Phase.STREAMING
                }
                println("DAGR_PHYSICAL_LIFECYCLE_JSON " + JSONObject().put("samples", samples)
                    .put("physicalRgb", true).put("physicalEvents", true).put("syntheticInputs", false)
                    .put("applicationMode", true).put("associationEvaluated", false)
                    .put("dualAutoOpensRgb", true).put("selectedDualReopensRgb", true)
                    .put("roiEditCancelApplyClearAndSourceInvalidation", true)
                    .put("eventAutoConnectOnLaunch", true).put("duplicateConnectPreservesReaderAndGeneration", true)
                    .put("pendingConnectCancellation", true).put("eventAutoConnectAfterRecreation", true)
                    .put("clockRelationEstablished", false).put("sameSceneVerified", false)
                    .put("sensorImagesSaved", false).put("videoRecorded", false))
            }
        } finally {
            AlgorithmModeController.select(AlgorithmMode.OFF, context)
            waitFor("final teardown") { AlgorithmModeController.state.value.phase == AlgorithmPhase.OFF }
            assertTrue("USB teardown did not finish", repo.awaitConnectionWork(8, java.util.concurrent.TimeUnit.SECONDS))
        }
    }
}
