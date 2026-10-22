package com.example.handyevent

import android.Manifest
import android.app.KeyguardManager
import android.graphics.BitmapFactory
import android.hardware.usb.UsbManager
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.google.android.material.button.MaterialButton
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

@RunWith(AndroidJUnit4::class)
class DagrLiveDeviceTest {
    private val instrumentation get() = InstrumentationRegistry.getInstrumentation()
    private val context get() = instrumentation.targetContext
    private fun waitFor(label: String, seconds: Int = 40, check: () -> Boolean) {
        val end = System.nanoTime() + seconds * 1_000_000_000L
        while (!check()) {
            if (System.nanoTime() >= end) throw AssertionError("$label: ${AlgorithmModeController.independentSnapshot()}")
            Thread.sleep(25)
        }
    }
    private fun off() {
        AlgorithmModeController.select(AlgorithmMode.OFF, context)
        waitFor("off") { AlgorithmModeController.state.value.phase == AlgorithmPhase.OFF }
    }

    private fun requirePhysicalSources() {
        assertFalse("Unlock phone", context.getSystemService(KeyguardManager::class.java).isKeyguardLocked)
        assertTrue("Attach and authorize event camera", context.getSystemService(UsbManager::class.java).deviceList.values
            .any { context.getSystemService(UsbManager::class.java).hasPermission(it) })
        instrumentation.uiAutomation.grantRuntimePermission(context.packageName, Manifest.permission.CAMERA)
    }

    private fun enterPhysicalModeWithRoi(scenario: ActivityScenario<MainActivity>, useSavedRoi: Boolean = false) {
        scenario.onActivity { it.window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) }
        waitFor("USB stream") { EventStreamRepository.get().sourceState.value.active }
        scenario.onActivity {
            it.findViewById<android.view.View>(R.id.btnPreviewDrawer).performClick()
            it.findViewById<MaterialButton>(R.id.btnModeDualDetection).performClick()
        }
        waitFor("DAGr camera focus layout") {
            var focused = false
            scenario.onActivity {
                focused = !it.findViewById<android.view.View>(R.id.previewTopBar).isShown &&
                    !it.findViewById<android.view.View>(R.id.previewBottomBar).isShown &&
                    it.findViewById<android.view.View>(R.id.btnPreviewDrawer).isShown
            }
            focused
        }
        waitFor("RGB metadata before model load") { AlgorithmModeController.independentSnapshot()?.rgb?.previewTransform != null }
        if (useSavedRoi) {
            waitFor("Saved ROI restored for physical sources") {
                var restored = false
                scenario.onActivity {
                    restored = it.findViewById<android.widget.TextView>(R.id.tvCommonRoiStatus)
                        .text.toString().contains("已使用保存的粗 ROI")
                }
                restored
            }
            return
        }
        assertEquals("dagr_waiting_for_roi", AlgorithmModeController.independentSnapshot()!!.event!!.algorithmId)
        var applied = false
        scenario.onActivity { it.findViewById<android.view.View>(R.id.btnPreviewDrawer).performClick() }
        waitFor("ROI editor") {
            scenario.onActivity {
                val button = it.findViewById<MaterialButton>(R.id.btnCommonRoiEdit)
                fun editing() = button.text == "应用" || button.text == "保存并应用"
                if (!editing()) button.performClick()
                if (editing()) { button.performClick(); applied = button.text == "调整区域" }
            }
            applied
        }
        scenario.onActivity { it.findViewById<android.view.View>(R.id.btnPreviewCollapse).performClick() }
    }

    /** The reset button cancels a draft or clears a selection; verify the actual clear branch. */
    private fun clearRoiThroughUi(scenario: ActivityScenario<MainActivity>): Boolean {
        var paused = false
        scenario.onActivity { activity ->
            activity.findViewById<android.view.View>(R.id.btnPreviewDrawer).performClick()
            val reset = activity.findViewById<MaterialButton>(R.id.btnCommonRoiReset)
            assertEquals("Clear an applied ROI, not cancel an editor draft", "清除", reset.text.toString())
            assertTrue("An applied ROI must be present before clear", reset.isEnabled)
            assertTrue("ROI clear click dispatched", reset.performClick())
            assertFalse("ROI selection was removed", reset.isEnabled)
            assertEquals("设置区域", activity.findViewById<MaterialButton>(R.id.btnCommonRoiEdit).text.toString())
            assertTrue("Clear action acknowledged", activity.findViewById<android.widget.TextView>(R.id.tvCommonRoiStatus)
                .text.toString().contains("ROI 已清除"))
            paused = activity.suspendMainConsumers
        }
        return paused
    }

    private fun observeClearedRoi(scenario: ActivityScenario<MainActivity>, phase: String,
        pausePreviouslyObserved: Boolean, durationMs: Long = 1_000): JSONObject {
        val samples = JSONArray()
        var pauseSeen = pausePreviouslyObserved
        var resumed = false
        var activeNoRoiObserved = false
        var completed = false
        val report = JSONObject().put("phase", phase).put("durationMs", durationMs)
            .put("pausePreviouslyObserved", pausePreviouslyObserved).put("samples", samples)
            .put("clearUiAcknowledged", true).put("clearedWhilePaused", pausePreviouslyObserved)
        try {
            val until = System.nanoTime() + durationMs * 1_000_000L
            do {
                var paused = false
                var snapshot: IndependentCameraView? = null
                // Read suspension and snapshot together on the UI thread, so a thermal callback
                // cannot interleave these two reads and make a valid transition look inconsistent.
                scenario.onActivity { activity ->
                    paused = activity.suspendMainConsumers
                    snapshot = AlgorithmModeController.independentSnapshot()
                    assertFalse("Cleared ROI must not be restored during observation",
                        activity.findViewById<MaterialButton>(R.id.btnCommonRoiReset).isEnabled)
                }
                val view = requireNotNull(snapshot) { "DAGr mode disappeared after ROI clear" }
                samples.put(JSONObject().put("hostNs", System.nanoTime()).put("paused", paused)
                    .put("phase", view.phase.name).put("status", view.message)
                    .put("algorithmId", view.event?.algorithmId ?: JSONObject.NULL)
                    .put("rgbNull", view.rgb == null).put("eventNull", view.event == null))
                assertNotEquals("ROI clear must not turn off the mode", AlgorithmPhase.OFF, view.phase)
                assertNotEquals("ROI clear must not hide a runtime failure: ${view.message}", AlgorithmPhase.ERROR, view.phase)
                assertNotEquals("Old fusion republished after ROI clear", "dagr_s_50_fused_coarse_roi", view.event?.algorithmId)
                if (paused) {
                    pauseSeen = true
                    assertEquals(AlgorithmPhase.LOADING, view.phase)
                    assertNull("Paused RGB output", view.rgb)
                    assertNull("Paused event output", view.event)
                } else {
                    assertTrue("Unpaused session must explicitly wait for ROI: ${view.message}", view.message.contains("未推理"))
                    activeNoRoiObserved = true
                    if (pauseSeen) resumed = true
                }
                Thread.sleep(25)
            } while (System.nanoTime() < until)
            completed = true
        } finally {
            report.put("completed", completed).put("pauseObserved", pauseSeen)
                .put("activeNoRoiObserved", activeNoRoiObserved).put("resumeObserved", resumed)
                .put("resumeObservation", if (resumed) "observed with ROI still clear"
                    else if (pauseSeen) "resume not observed" else "no pause observed")
                .put("noFusionRepublishedDuringObservation", completed)
            File(context.filesDir, "dagr-roi-clear-$phase.json").writeText(report.toString(2))
        }
        return report
    }

    @Test fun productionProcessorMatchesPreparedReplayWithActualRgbAndPackagedParameters() {
        off()
        val root = File(context.filesDir, "dagr-rgb")
        val golden = DagrGolden("golden_event_dsec0", File(root, "golden_event_dsec0"))
        val bitmap = requireNotNull(BitmapFactory.decodeFile(File(root, "dsec_replay_0/image_source.png").path))
        val frame = try {
            val pixels = IntArray(bitmap.width * bitmap.height)
            bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
            val bytes = ByteArray(pixels.size * 3)
            for (i in pixels.indices) {
                bytes[3*i] = (pixels[i] ushr 16).toByte(); bytes[3*i+1] = (pixels[i] ushr 8).toByte(); bytes[3*i+2] = pixels[i].toByte()
            }
            OwnedRgbFrame.takeOwnership(bytes, bitmap.width, bitmap.height, bitmap.width, bitmap.height,
                0, 0, 0, 1_000_000_000L, RgbTimestampSource.REALTIME, 2)
        } finally { bitmap.recycle() }
        val region = DagrLiveRoi(CommonViewRoi(2, 1, SensorGeometry(frame.sourceWidth, frame.sourceHeight),
            SensorGeometry(320, 215), AlgorithmBox(0f, 0f, frame.sourceWidth.toFloat(), 430f),
            AlgorithmBox(0f, 0f, 320f, 215f)), 0)
        val input = DagrImagePreprocessor.prepare(frame, region.imageRoi(frame))
        assertArrayEquals(golden.floats("image"), input.bgrChw, 0f)
        val expectedHeads = (0..1).map { k -> DagrHeadScale(if(k==0)10 else 5, if(k==0)14 else 7,
            if(k==0)22 else 43, 2, golden.floats("fused_cls_$k"), golden.floats("fused_reg_$k"), golden.floats("fused_obj_$k")) }
        val expected = DagrHeadPostprocessor.decode(expectedHeads, 320, 215, confidenceThreshold=.3f)
        DagrLiveProcessor(context).use { processor ->
            val window = DagrLiveWindow(1, 0, 50_000, golden.floats("event_pos"), golden.floats("event_polarity"), 1_050_000_000L)
            val usageBefore = LongArray(10)
            assertTrue(DagrGraphNative.lastError(), DagrGraphNative.readFollowThroughUsage(usageBefore))
            val output = processor.process(DagrLiveWork(window, frame, region, 1_000_000_000L))
            val usageAfter = LongArray(10)
            assertTrue(DagrGraphNative.lastError(), DagrGraphNative.readFollowThroughUsage(usageAfter))
            assertArrayEquals("Production must use only validated second-layer tail fusion",
                longArrayOf(0,0,0,0,0,0,0,0,0,1), LongArray(10) { usageAfter[it]-usageBefore[it] })
            val expectedEvent = expected.mapNotNull { d -> region.modelToEvent(AlgorithmBox(d.x1,d.y1,d.x2,d.y2))?.let { d to it } }
            assertEquals(expectedEvent.size, output.event.detections.size)
            if (processor.rgbBackend == DagrRgbBackend.QNN) {
                // The deployment fp16 contract applies only to an actual strict HTP session.
                // Keep the original fp32 assertions below for every CPU fallback.
                fun iou(a: AlgorithmBox, b: AlgorithmBox): Float {
                    val intersection = maxOf(0f,minOf(a.x2,b.x2)-maxOf(a.x1,b.x1)) *
                        maxOf(0f,minOf(a.y2,b.y2)-maxOf(a.y1,b.y1))
                    val union = (a.x2-a.x1)*(a.y2-a.y1)+(b.x2-b.x1)*(b.y2-b.y1)-intersection
                    return if (union > 0f) intersection / union else 0f
                }
                val unmatched = output.event.detections.toMutableList()
                expectedEvent.forEach { (d,box) ->
                    val match = unmatched.filter { it.classId == d.classId }.maxByOrNull { iou(box,it.box) }
                    assertNotNull("missing same-label fp16 detection",match)
                    val actual = requireNotNull(match)
                    assertTrue("fp16 replay IoU",iou(box,actual.box)>=.9f)
                    assertEquals("fp16 replay score",d.score,actual.score,.02f)
                    unmatched.remove(actual)
                }
                assertTrue("extra fp16 detections",unmatched.isEmpty())
            } else {
                expectedEvent.zip(output.event.detections).forEach { (e,a) ->
                    assertEquals(e.first.classId, a.classId); assertEquals(e.first.score, a.score, 1e-4f)
                    assertArrayEquals(floatArrayOf(e.second.x1,e.second.y1,e.second.x2,e.second.y2),
                        floatArrayOf(a.box.x1,a.box.y1,a.box.x2,a.box.y2), .01f)
                }
            }
            assertEquals("dagr_s_50_fused_coarse_roi", output.event.algorithmId)
            assertEquals(70773, output.eventNodes); assertTrue(output.gpuNs > 0)
            println("DAGR_LIVE_REPLAY_JSON " + JSONObject().put("passed",true).put("nodes",output.eventNodes)
                .put("rgbBackend",processor.rgbBackend.name)
                .put("productionProcessor",true).put("productionWeightPack",true).put("testActivationsAsInputs",false)
                .put("layer2ShaderMode",6).put("layer2SecondFusionActualCount",usageAfter[9]-usageBefore[9])
                .put("detections",output.event.detections.size).put("gpuNs",output.gpuNs).put("processingNs",output.processingNs)
                .put("scope","prepared aligned replay; no physical association accuracy claim"))
        }
    }

    @Test fun mainModeRunsFullDagrOnPhysicalSourcesAndRoiClearStopsFusion() {
        requirePhysicalSources()
        val roiStore = SavedCommonRoiStore(context)
        val savedRoiRaw = roiStore.readRaw()
        val useSavedRoi = InstrumentationRegistry.getArguments().getString("dagrPhysicalUseSavedRoi") == "true"
        if (useSavedRoi) assertTrue("A valid saved ROI is required; never silently replace it with test rectangles",
            roiStore.load() is SavedCommonRoiLoadResult.Loaded)
        val roiDescription = if (useSavedRoi) "user saved coarse ROI; calibration/accuracy not measured"
            else "default test rectangles; accuracy not measured"
        val profilePrefs = context.getSharedPreferences(DagrDiagnostics.PREFERENCES, android.content.Context.MODE_PRIVATE)
        val profileWasPresent = profilePrefs.contains(DagrDiagnostics.KEY)
        val savedProfile = profilePrefs.getBoolean(DagrDiagnostics.KEY, false)
        val samples = JSONArray()
        var roiClear: JSONObject? = null
        try {
            // Test default rectangles must neither reuse nor overwrite the user's saved ROI.
            check(profilePrefs.edit().putBoolean(DagrDiagnostics.KEY,
                InstrumentationRegistry.getArguments().getString("dagrDetailedProfile") == "true").commit())
            if (!useSavedRoi) roiStore.clear()
            off()
            ActivityScenario.launch(MainActivity::class.java).use { scenario ->
                enterPhysicalModeWithRoi(scenario, useSavedRoi)
                var last = -1L
                repeat(3) {
                    waitFor("full DAGr physical result") {
                        val view = AlgorithmModeController.independentSnapshot()
                        if (view?.phase == AlgorithmPhase.ERROR) throw AssertionError(view.message)
                        val event = view?.event
                        if (event?.algorithmId == "dagr_s_50_fused_coarse_roi" && event.windowEndTimestampUs != last) {
                            last = event.windowEndTimestampUs
                            assertEquals(50_000L, event.windowEndTimestampUs - event.windowStartTimestampUs)
                            assertTrue(event.inferenceMs > 0)
                            assertNotNull(view.rgb)
                            samples.put(JSONObject().put("windowStartUs",event.windowStartTimestampUs)
                                .put("windowEndUs",last).put("algorithmId",event.algorithmId)
                                .put("observationHostNs",System.nanoTime())
                                .put("processingMs",event.inferenceMs).put("detections",event.detections.size)
                                .put("status",view.message))
                            true
                        } else false
                    }
                }
                val duration=(InstrumentationRegistry.getArguments().getString("dagrPhysicalDurationSeconds")?.toInt() ?: 0).coerceIn(0,900)
                if (duration>0) {
                    val until=System.nanoTime()+duration*1_000_000_000L
                    val sustained=JSONArray()
                    val sustainedReport=JSONObject().put("durationSeconds",duration).put("roi",roiDescription)
                        .put("savedRoiUsed",useSavedRoi).put("completed",false).put("samples",sustained)
                    val sustainedFile=File(context.filesDir,"dagr-sustained.json")
                    sustainedFile.writeText(sustainedReport.toString(2))
                    try {
                    while (System.nanoTime()<until) {
                        val view=AlgorithmModeController.independentSnapshot()
                        val event=view?.event
                        val sample = JSONObject().put("hostNs",System.nanoTime())
                            .put("status",view?.message).put("windowEndUs",event?.windowEndTimestampUs)
                            .put("processingMs",event?.inferenceMs).put("detections",event?.detections?.size)
                            .put("thermal",context.getSystemService(android.os.PowerManager::class.java).currentThermalStatus)
                            .put("algorithmId",event?.algorithmId).put("phase",view?.phase?.name)
                            .put("rgbObservationTimestampNs",view?.rgb?.timestampNs)
                            .put("eventSourceActive",EventStreamRepository.get().sourceState.value.active)
                        if (DagrDiagnostics.enabled(context)) scenario.onActivity { activity ->
                            activity.renderer?.let { renderer ->
                                val perf = renderer.performanceSnapshot
                                sample.put("preview", JSONObject().put("fps",perf.fps.toDouble())
                                    .put("frameWorkMs",perf.frameWorkMs.toDouble()).put("maxFrameGapMs",perf.maxFrameGapMs.toDouble())
                                    .put("displayLagMs",perf.displayLagMs.toDouble()).put("latestBatchAgeMs",perf.latestBatchAgeMs.toDouble())
                                    .put("queueDepth",perf.queueDepth).put("queueOverflows",perf.queueOverflows)
                                    .put("stalePreviewEventsDiscarded",perf.stalePreviewEventsDiscarded)
                                    .put("latestInputUs",renderer.nowTs).put("lastPresentationNs",renderer.lastPresentationWallNs)
                                    .put("thermalTargetFps",renderer.thermalTargetFps))
                            }
                        }
                        sustained.put(sample)
                        if (sustained.length()%10==0) sustainedFile.writeText(sustainedReport.toString(2))
                        assertNotEquals("sustained runtime failed: ${view?.message}",AlgorithmPhase.ERROR,view?.phase)
                        Thread.sleep(500)
                    }
                    sustainedReport.put("completed",true)
                    } catch (failure: Throwable) {
                        sustainedReport.put("failure",failure.toString())
                        throw failure
                    } finally { sustainedFile.writeText(sustainedReport.toString(2)) }
                    println("DAGR_SUSTAINED_FILE "+File(context.filesDir,"dagr-sustained.json"))
                }
                val pausedAtClear = clearRoiThroughUi(scenario)
                roiClear = observeClearedRoi(scenario, "physical-tail", pausedAtClear)
                    .put("clearUiAcknowledged", true).put("clearedWhilePaused", pausedAtClear)
                scenario.onActivity { it.findViewById<MaterialButton>(R.id.btnDagrExit).performClick() }
                waitFor("main mode close") { AlgorithmModeController.independentSnapshot() == null }
                scenario.onActivity { assertTrue(it.findViewById<android.view.View>(R.id.btnPreviewDrawer).isShown) }
            }
        } finally {
            try { off() } finally {
                roiStore.restoreRaw(savedRoiRaw)
                val edit = profilePrefs.edit()
                if (profileWasPresent) edit.putBoolean(DagrDiagnostics.KEY, savedProfile) else edit.remove(DagrDiagnostics.KEY)
                check(edit.commit())
            }
        }
        println("DAGR_LIVE_PHYSICAL_JSON " + JSONObject().put("samples",samples).put("physicalRgb",true)
            .put("physicalEvents",true).put("actualMainMode",true).put("oldEventYoloUsed",false)
            .put("roiClearStopsFusion",true).put("roiClear", roiClear).put("roiSelection",roiDescription)
            .put("sensorSynchronizationMeasured",false).put("identityAccuracyEvaluated",false))
    }

}
