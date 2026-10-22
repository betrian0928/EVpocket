package com.example.handyevent

import android.Manifest
import android.app.KeyguardManager
import android.graphics.RectF
import android.hardware.usb.UsbManager
import android.view.View
import android.widget.Button
import android.widget.TextView
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

@RunWith(AndroidJUnit4::class)
class SavedCommonRoiDeviceTest {
    private val instrumentation get() = InstrumentationRegistry.getInstrumentation()
    private val context get() = instrumentation.targetContext
    private fun waitFor(label: String, check: () -> Boolean) {
        val end = System.nanoTime() + 40_000_000_000L
        while (!check()) {
            if (System.nanoTime() > end) throw AssertionError("$label: mode=${AlgorithmModeController.state.value}; ${AlgorithmModeController.independentSnapshot()}")
            Thread.sleep(50)
        }
    }
    private fun off() {
        AlgorithmModeController.select(AlgorithmMode.OFF, context)
        waitFor("off") { AlgorithmModeController.state.value.phase == AlgorithmPhase.OFF }
    }

    @Test fun mainPreviewSaveRecreationAutoInferenceMismatchAndPausedClear() {
        assertFalse("Unlock phone", context.getSystemService(KeyguardManager::class.java).isKeyguardLocked)
        val usb = context.getSystemService(UsbManager::class.java)
        assertTrue("Attach and authorize event camera", usb.deviceList.values.any(usb::hasPermission))
        instrumentation.uiAutomation.grantRuntimePermission(context.packageName, Manifest.permission.CAMERA)
        val store = SavedCommonRoiStore(context)
        val backup = store.readRaw()
        off()
        var originalRotation: Int? = null
        var resumeObserved = false
        try {
            assertTrue(store.clear())
            ActivityScenario.launch(MainActivity::class.java).use { scenario ->
                scenario.onActivity {
                    it.window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                    originalRotation = it.renderer?.manualRotation ?: 0
                    it.findViewById<Button>(R.id.btnCommonRoiSetup).performClick()
                }
                waitFor("main ROI editor without inference") {
                    var editing = false
                    scenario.onActivity {
                        val button = it.findViewById<Button>(R.id.btnCommonRoiEdit)
                        if (button.text != "保存并应用") button.performClick()
                        editing = button.text == "保存并应用"
                    }
                    editing
                }
                assertEquals(AlgorithmMode.OFF, AlgorithmModeController.state.value.mode)
                assertNull("no DAGr session while aligning", AlgorithmModeController.independentSnapshot())
                assertFalse("metadata editor does not request RGB pixels", RgbCameraRepository.get().hasColorFrameListeners)
                val oldGeneration = RgbCameraRepository.get().analysisSource.value.generation
                scenario.onActivity {
                    // Small temporary test rectangles reduce scene load; this is not user calibration.
                    for (id in listOf(R.id.rgbCommonRoi, R.id.eventCommonRoi)) {
                        val overlay = it.findViewById<CommonRoiOverlay>(id)
                        val box = requireNotNull(overlay.selectedRect())
                        val w = box.width() * .25f; val h = box.height() * .25f
                        overlay.show(RectF(box.centerX()-w, box.centerY()-h, box.centerX()+w, box.centerY()+h), true, "ROI test")
                    }
                    it.findViewById<Button>(R.id.btnCommonRoiEdit).performClick()
                    assertTrue(it.findViewById<TextView>(R.id.tvCommonRoiStatus).text.contains("已保存"))
                }
                val saved = (store.load() as SavedCommonRoiLoadResult.Loaded).profile
                val raw = store.readRaw()
                scenario.recreate()
                scenario.onActivity {
                    it.window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                    val fragment = requireNotNull(it.supportFragmentManager.findFragmentById(R.id.mainContainer))
                    val button = it.findViewById<com.google.android.material.button.MaterialButton>(R.id.btnModeDualDetection)
                    assertSame(fragment.requireView().findViewById(R.id.btnModeDualDetection), button)
                    println("DAGR_ROI_RECREATION before=${AlgorithmModeController.state.value} checked=${button.isChecked} enabled=${button.isEnabled}")
                    assertTrue(button.performClick())
                    println("DAGR_ROI_RECREATION after=${AlgorithmModeController.state.value} checked=${button.isChecked}")
                }
                waitFor("saved ROI starts real inference after recreation") {
                    val view = AlgorithmModeController.independentSnapshot()
                    assertNotEquals(view?.message, AlgorithmPhase.ERROR, view?.phase)
                    view?.event?.algorithmId == "dagr_s_50_fused_coarse_roi"
                }
                assertNotEquals(oldGeneration, RgbCameraRepository.get().analysisSource.value.generation)
                assertTrue("A restored active ROI requests RGB pixels", RgbCameraRepository.get().hasColorFrameListeners)
                assertEquals(raw, store.readRaw())
                scenario.onActivity {
                    assertTrue(it.findViewById<TextView>(R.id.tvCommonRoiStatus).text.contains("保存的粗 ROI"))
                    it.findViewById<Button>(R.id.btnDagrRotateEvent).performClick()
                }
                waitFor("rotation mismatch refuses saved ROI") {
                    var mismatch = false
                    scenario.onActivity { mismatch = it.findViewById<TextView>(R.id.tvCommonRoiStatus).text.contains("重新对齐") }
                    mismatch && AlgorithmModeController.independentSnapshot()?.message?.contains("未推理") == true
                }
                assertEquals(raw, store.readRaw())
                assertFalse("DAGr awaiting a matching ROI must stop requesting RGB pixels",
                    RgbCameraRepository.get().hasColorFrameListeners)
                scenario.onActivity { repeat(3) { _ -> it.findViewById<Button>(R.id.btnDagrRotateEvent).performClick() } }
                waitFor("matching rotation restores inference") {
                    AlgorithmModeController.independentSnapshot()?.event?.algorithmId == "dagr_s_50_fused_coarse_roi"
                }
                scenario.onActivity {
                    it.suspendMainConsumers = true
                    val clear = it.findViewById<Button>(R.id.btnCommonRoiReset)
                    assertTrue(clear.isEnabled)
                    assertEquals("清除", clear.text.toString())
                    clear.performClick()
                    assertFalse(clear.isEnabled)
                    assertTrue(it.findViewById<TextView>(R.id.tvCommonRoiStatus).text.contains("ROI 已清除"))
                    it.suspendMainConsumers = false // The real thermal reason remains authoritative.
                }
                assertEquals(SavedCommonRoiLoadResult.Missing, store.load())
                val until = System.nanoTime() + 1_500_000_000L
                while (System.nanoTime() < until) {
                    val view = requireNotNull(AlgorithmModeController.independentSnapshot())
                    assertNotEquals(view.message, AlgorithmPhase.ERROR, view.phase)
                    assertNotEquals("dagr_s_50_fused_coarse_roi", view.event?.algorithmId)
                    if (view.message.contains("未推理")) resumeObserved = true
                    assertFalse("Cleared ROI must not request pixels, paused or resumed",
                        RgbCameraRepository.get().hasColorFrameListeners)
                    Thread.sleep(25)
                }
                scenario.onActivity { it.findViewById<Button>(R.id.btnDagrExit).performClick() }
                waitFor("exit") { AlgorithmModeController.independentSnapshot() == null }
                scenario.recreate()
                scenario.onActivity { it.findViewById<Button>(R.id.btnCommonRoiSetup).performClick() }
                Thread.sleep(750)
                scenario.onActivity {
                    assertEquals("设置区域", it.findViewById<Button>(R.id.btnCommonRoiEdit).text.toString())
                    assertFalse(it.findViewById<Button>(R.id.btnCommonRoiReset).isEnabled)
                }
                val report = JSONObject().put("passed", true).put("mainPreviewNoInference", true)
                    .put("metadataOnly", true).put("savedAcrossActivityRecreation", true)
                    .put("newSourceGeneration", true).put("automaticRealInference", true)
                    .put("rotationMismatchRejected", true).put("matchingRotationRestored", true)
                    .put("activeRoiRequestsPixels", true).put("mismatchedRoiNoPixels", true).put("clearedRoiNoPixels", true)
                    .put("pausedClearPersisted", true).put("resumeObserved", resumeObserved)
                    .put("rgbSourceWidth", saved.geometry.rgb.source.width)
                    .put("rgbSourceHeight", saved.geometry.rgb.source.height)
                    .put("scope", "temporary rectangles; no alignment accuracy or physical mounting identity claim")
                File(context.filesDir, "dagr-saved-roi-device.json").writeText(report.toString(2))
                println("DAGR_SAVED_ROI_DEVICE_JSON $report")
            }
        } finally {
            try { off() } finally {
                // The rotation should have returned to the original after the four UI clicks.
                originalRotation?.let { value ->
                    kotlinx.coroutines.runBlocking { SettingsRepository.get(context).setEventRotation(value).join() }
                }
                assertTrue("restore user's saved ROI", store.restoreRaw(backup))
            }
        }
    }
}
