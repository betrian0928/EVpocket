package com.example.handyevent

import android.Manifest
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.widget.ImageButton
import android.widget.TextView
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.google.android.material.button.MaterialButton
import com.google.android.material.button.MaterialButtonToggleGroup
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/** Real application controls with no attached event camera. No sensor images are saved. */
@RunWith(AndroidJUnit4::class)
class IndependentCameraModeDeviceTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val context = instrumentation.targetContext

    private fun waitFor(condition: () -> Boolean) {
        val deadline = System.nanoTime() + 15_000_000_000L
        while (!condition()) {
            if (System.nanoTime() > deadline) throw AssertionError("Mode did not reach expected state: ${AlgorithmModeController.state.value}")
            Thread.sleep(20)
        }
    }

    private fun off() {
        AlgorithmModeController.select(AlgorithmMode.OFF, context)
        waitFor { AlgorithmModeController.state.value.mode == AlgorithmMode.OFF &&
            AlgorithmModeController.state.value.phase == AlgorithmPhase.OFF }
    }

    @Test fun actualSelectorWaitsForMissingEventCameraAndSurvivesRecreation() {
        assertFalse("This check requires the event camera to be detached", EventStreamRepository.get().sourceState.value.active)
        instrumentation.uiAutomation.grantRuntimePermission(context.packageName, Manifest.permission.CAMERA)
        off()
        try {
            ActivityScenario.launch(MainActivity::class.java).use { scenario ->
                scenario.onActivity { it.findViewById<MaterialButton>(R.id.btnModeDualDetection).performClick() }
                waitFor { AlgorithmModeController.state.value.mode == AlgorithmMode.DUAL_DETECTION &&
                    AlgorithmModeController.independentSnapshot() != null }
                assertEquals(AlgorithmPhase.LOADING, AlgorithmModeController.state.value.phase)
                waitFor { RgbCameraRepository.get().analysisSource.value.active }
                scenario.onActivity { assertTrue("Selecting dual detection must enable RGB",
                    it.findViewById<ImageButton>(R.id.btnRgbToggle).isSelected) }
                waitFor { AlgorithmModeController.state.value.message == "等待事件相机" }
                assertFalse("Missing event input must not pay for RGB pixel copies", RgbCameraRepository.get().hasColorFrameListeners)
                assertNull(AlgorithmModeController.independentSnapshot()!!.rgb)
                assertNull(AlgorithmModeController.independentSnapshot()!!.event)
                assertNull(EventStreamRepository.get().mosLive)
                assertEquals(AlgorithmPhase.OFF, MainActivity.ensureSharedAlgorithms(context).status.value.phase)
                scenario.onActivity { it.suspendMainConsumers = true }
                waitFor { AlgorithmModeController.state.value.message == "检测已暂停" }
                assertFalse(RgbCameraRepository.get().hasColorFrameListeners)
                scenario.onActivity { it.suspendMainConsumers = false }
                waitFor { AlgorithmModeController.state.value.message == "等待事件相机" }
                Thread.sleep(150) // let the main-thread StateFlow collector paint the final status
                scenario.onActivity {
                    val group = it.findViewById<MaterialButtonToggleGroup>(R.id.algorithmModeGroup)
                    val status = it.findViewById<TextView>(R.id.tvStats)
                    assertTrue(it.findViewById<MaterialButton>(R.id.btnModeDualDetection).isChecked)
                    assertTrue(status.text.contains("等待事件相机"))
                    // Render only the controls/status; no camera pixels enter this artifact.
                    val bitmap = Bitmap.createBitmap(group.width, group.height + status.height + 24, Bitmap.Config.ARGB_8888)
                    val canvas = Canvas(bitmap)
                    canvas.drawColor(Color.rgb(16, 20, 28))
                    group.draw(canvas)
                    canvas.translate(0f, group.height + 24f)
                    status.draw(canvas)
                    File(context.filesDir, "dual-mode-controls.png").outputStream().use { output ->
                        assertTrue(bitmap.compress(Bitmap.CompressFormat.PNG, 100, output))
                    }
                    bitmap.recycle()
                }
                scenario.recreate()
                waitFor { AlgorithmModeController.state.value.mode == AlgorithmMode.DUAL_DETECTION }
                scenario.onActivity { assertTrue(it.findViewById<MaterialButton>(R.id.btnModeDualDetection).isChecked) }
                scenario.onActivity { it.findViewById<MaterialButton>(R.id.btnModeOff).performClick() }
                waitFor { AlgorithmModeController.state.value.phase == AlgorithmPhase.OFF }
                assertNull(AlgorithmModeController.independentSnapshot())
                assertFalse(RgbCameraRepository.get().hasColorFrameListeners)
            }
        } finally { off() }
        println("INDEPENDENT_MODE_UI_JSON " + JSONObject().put("actualSelector", true)
            .put("missingEventCameraWait", true).put("recreationPassed", true)
            .put("idleColorCopiesAvoided", true).put("sensorImagesSaved", false)
            .put("consumerSuspensionPassed", true)
            .put("associationEvaluated", false))
    }

    @Test fun switchingToVibrationAndRapidCancellationRemoveTheDualOwner() {
        assertFalse(EventStreamRepository.get().sourceState.value.active)
        off()
        try {
            AlgorithmModeController.select(AlgorithmMode.DUAL_DETECTION, context)
            waitFor { AlgorithmModeController.independentSnapshot() != null }
            AlgorithmModeController.select(AlgorithmMode.VIBRATION, context)
            waitFor { AlgorithmModeController.state.value.mode == AlgorithmMode.VIBRATION &&
                AlgorithmModeController.state.value.phase == AlgorithmPhase.RUNNING }
            assertNull(AlgorithmModeController.independentSnapshot())
            assertFalse(RgbCameraRepository.get().hasColorFrameListeners)
            repeat(10) {
                AlgorithmModeController.select(AlgorithmMode.DUAL_DETECTION, context)
                AlgorithmModeController.select(AlgorithmMode.OFF, context)
            }
            waitFor { AlgorithmModeController.state.value.mode == AlgorithmMode.OFF &&
                AlgorithmModeController.state.value.phase == AlgorithmPhase.OFF }
            Thread.sleep(200)
            assertNull(AlgorithmModeController.independentSnapshot())
            assertEquals(AlgorithmPhase.OFF, MainActivity.ensureSharedAlgorithms(context).status.value.phase)
        } finally { off() }
    }
}
