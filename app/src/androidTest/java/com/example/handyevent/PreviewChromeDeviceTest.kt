package com.example.handyevent

import android.Manifest
import android.content.pm.ActivityInfo
import android.graphics.Bitmap
import android.os.PowerManager
import android.view.MotionEvent
import android.view.View
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

@RunWith(AndroidJUnit4::class)
class PreviewChromeDeviceTest {
    private val instrumentation get() = InstrumentationRegistry.getInstrumentation()
    private val context get() = instrumentation.targetContext
    private fun waitFor(label: String, check: () -> Boolean) {
        val until = System.nanoTime() + 30_000_000_000L
        while (!check()) {
            kotlin.check(System.nanoTime() < until) { label }
            Thread.sleep(50)
        }
    }
    private fun screenshot(name: String) {
        instrumentation.waitForIdleSync()
        Thread.sleep(700) // SurfaceFlinger rotation and drawer animation finish after UI-thread idle.
        val bitmap = requireNotNull(instrumentation.uiAutomation.takeScreenshot())
        File(context.filesDir, name).outputStream().use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
        bitmap.recycle()
    }
    @Test fun landscapeDrawerDoesNotResizePreviewAndRoiKeepsUsableCanvas() {
        instrumentation.uiAutomation.grantRuntimePermission(context.packageName, Manifest.permission.CAMERA)
        AlgorithmModeController.select(AlgorithmMode.OFF, context)
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            var original = ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
            scenario.onActivity { original = it.requestedOrientation; it.requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_LANDSCAPE }
            try {
                waitFor("landscape layout") {
                    var ready = false
                    scenario.onActivity { val root = it.findViewById<View>(R.id.previewRoot); ready = root.width > root.height && root.height > 0 }
                    ready
                }
                Thread.sleep(700)
                var width = 0; var height = 0
                scenario.onActivity {
                    val panes = it.findViewById<View>(R.id.cameraPanes)
                    val root = it.findViewById<View>(R.id.previewRoot)
                    width = panes.width; height = panes.height
                    assertTrue("preview uses whole height", height >= root.height * .95f)
                    assertFalse(it.findViewById<View>(R.id.previewTopBar).isShown)
                    assertFalse(it.findViewById<View>(R.id.previewBottomBar).isShown)
                    val handle = it.findViewById<View>(R.id.btnPreviewDrawer)
                    val now = android.os.SystemClock.uptimeMillis()
                    listOf(MotionEvent.obtain(now, now, MotionEvent.ACTION_DOWN, 20f, 5f, 0),
                        MotionEvent.obtain(now, now + 150, MotionEvent.ACTION_UP, 20f, 100f, 0)).forEach { event ->
                        handle.dispatchTouchEvent(event); event.recycle()
                    }
                }
                instrumentation.waitForIdleSync()
                scenario.onActivity {
                    assertTrue(it.findViewById<View>(R.id.previewControlSheet).isShown)
                    assertEquals(width, it.findViewById<View>(R.id.cameraPanes).width)
                    assertEquals(height, it.findViewById<View>(R.id.cameraPanes).height)
                    it.findViewById<View>(R.id.btnPreviewCapture).performClick()
                    assertTrue(it.findViewById<View>(R.id.btnRecord).isShown)
                    it.findViewById<View>(R.id.btnPreviewData).performClick()
                    assertTrue(it.findViewById<View>(R.id.eventPreviewHud).isShown)
                    it.findViewById<View>(R.id.btnPreviewControls).performClick()
                }
                screenshot("preview-drawer-landscape.png")
                scenario.onActivity { it.findViewById<View>(R.id.btnPreviewCollapse).performClick() }
                screenshot("preview-clean-landscape.png")
                scenario.onActivity {
                    it.findViewById<View>(R.id.btnCommonRoiSetup).performClick()
                    it.requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_LANDSCAPE
                }
                Thread.sleep(700)
                instrumentation.waitForIdleSync()
                scenario.onActivity {
                    val root = it.findViewById<View>(R.id.previewRoot)
                    assertTrue("ROI retains at least 75 percent canvas", it.findViewById<View>(R.id.cameraPanes).height >= root.height * .75f)
                    assertTrue(it.findViewById<View>(R.id.btnCommonRoiEdit).isShown)
                    assertTrue(it.findViewById<View>(R.id.tvCommonRoiStatus).isShown)
                    assertFalse(it.findViewById<View>(R.id.previewTopBar).isShown)
                    assertFalse(it.findViewById<View>(R.id.previewBottomBar).isShown)
                }
                screenshot("preview-roi-landscape.png")
                scenario.onActivity {
                    it.findViewById<View>(R.id.btnPreviewDrawer).performClick()
                    it.findViewById<View>(R.id.btnOpenSettings).performClick()
                }
                instrumentation.waitForIdleSync()
                scenario.onActivity {
                    assertTrue(it.findViewById<View>(R.id.overlayContainer).isShown)
                    it.onBackPressedDispatcher.onBackPressed()
                }
                waitFor("settings exit animation completed") {
                    var closed = false
                    scenario.onActivity { closed = !it.findViewById<View>(R.id.overlayContainer).isShown }
                    closed
                }
                scenario.onActivity {
                    assertFalse(it.findViewById<View>(R.id.overlayContainer).isShown)
                    assertTrue("return to ongoing ROI editor", it.findViewById<View>(R.id.btnCommonRoiEdit).isShown)
                }
                scenario.onActivity { it.findViewById<View>(R.id.btnDagrExit).performClick() }
            } finally { scenario.onActivity { it.requestedOrientation = original } }
        }
    }

    @Test fun criticalPauseReleasesRgbAndStableModerateReopensOnlyWhenStillWanted() {
        val power = context.getSystemService(PowerManager::class.java)
        assumeTrue("Real phone must be moderate or cooler", power.currentThermalStatus <= 2)
        instrumentation.uiAutomation.grantRuntimePermission(context.packageName, Manifest.permission.CAMERA)
        AlgorithmModeController.select(AlgorithmMode.OFF, context)
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            val images = RgbCameraRepository.get()
            try {
                scenario.onActivity { it.findViewById<View>(R.id.btnRgbToggle).performClick() }
                waitFor("RGB active") { images.analysisSource.value.active }
                val before = images.analysisSource.value.generation
                scenario.onActivity { it.suspendMainConsumers = true; it.applyThermalStatus(4) }
                waitFor("camera released during thermal pause") { !images.analysisSource.value.active }
                scenario.onActivity {
                    assertTrue(it.thermalCameraPaused.value)
                    assertFalse("critical cooldown cannot restart RAW recording", it.startRecording())
                    assertTrue(it.findViewById<View>(R.id.tvRgbThermalPause).isShown)
                    it.applyThermalStatus(2)
                    assertTrue("moderate remains in cooling hysteresis", it.thermalCameraPaused.value)
                }
                Thread.sleep(300)
                assertFalse(images.analysisSource.value.active)
                waitFor("RGB reopened with new generation") { images.analysisSource.value.active && images.analysisSource.value.generation != before }
                scenario.onActivity {
                    assertTrue("cooling must preserve manual pause", it.suspendMainConsumers)
                    it.suspendMainConsumers = false
                    assertFalse("thermal inference pause recovered", it.suspendMainConsumers)
                    it.applyThermalStatus(4)
                }
                waitFor("second pause") { !images.analysisSource.value.active }
                scenario.onActivity { it.findViewById<View>(R.id.btnRgbToggle).performClick(); it.applyThermalStatus(2) }
                waitFor("critical thermal state recovered") {
                    var cooled = false
                    scenario.onActivity { cooled = !it.thermalCameraPaused.value }
                    cooled
                }
                assertFalse("user cancelled pending reopen", images.analysisSource.value.active)
            } finally { scenario.onActivity { it.applyThermalStatus(power.currentThermalStatus) } }
        }
    }

    @Test fun severeHeatKeepsFreshCameraFramesAndCapsCaptureRate() {
        val power = context.getSystemService(PowerManager::class.java)
        assumeTrue("Do not start RGB under real severe heat", power.currentThermalStatus < 3)
        instrumentation.uiAutomation.grantRuntimePermission(context.packageName, Manifest.permission.CAMERA)
        AlgorithmModeController.select(AlgorithmMode.OFF, context)
        val images = RgbCameraRepository.get()
        val lastFrame = java.util.concurrent.atomic.AtomicReference<RgbRoiMetadata?>()
        val listener = RgbCameraRepository.RoiMetadataListener(lastFrame::set)
        images.addRoiMetadataListener(listener)
        try {
            ActivityScenario.launch(MainActivity::class.java).use { scenario ->
                try {
                    scenario.onActivity { it.findViewById<View>(R.id.btnRgbToggle).performClick() }
                    waitFor("real RGB metadata frame") { lastFrame.get() != null && images.analysisSource.value.active }
                    scenario.onActivity { it.applyThermalStatus(3) }
                    val generation = images.analysisSource.value.generation
                    val before = requireNotNull(lastFrame.get()).timestampNs
                    waitFor("fresh camera frames survive severe heat") {
                        (lastFrame.get()?.timestampNs ?: 0) > before + 1_000_000_000L
                    }
                    scenario.onActivity {
                        assertFalse(it.findViewById<View>(R.id.tvRgbThermalPause).isShown)
                        assertFalse(it.thermalCameraPaused.value)
                        assertTrue("heavy inference is cooling", it.suspendMainConsumers)
                        assertNull("preview must not be covered by pause panel", it.previewPauseMessage.value)
                        it.applyThermalStatus(2)
                        assertTrue("brief drop cannot restart heavy inference", it.suspendMainConsumers)
                    }
                    waitFor("supported low FPS request applied") {
                        var applied = false
                        scenario.onActivity {
                            val fragment = it.supportFragmentManager.findFragmentById(R.id.mainContainer) as PreviewFragment
                            applied = fragment.thermalCaptureRange?.upper?.let { fps -> fps <= 15 } == true
                        }
                        applied
                    }
                    assertTrue(images.analysisSource.value.active)
                    assertEquals("no camera rebind or ROI source loss", generation, images.analysisSource.value.generation)
                    screenshot("preview-thermal-live.png")
                } finally {
                    scenario.onActivity {
                        // Cancel pending RGB before removing the imposed test pause.
                        it.findViewById<View>(R.id.btnRgbToggle).performClick()
                        it.applyThermalStatus(power.currentThermalStatus)
                    }
                }
            }
        } finally { images.removeRoiMetadataListener(listener) }
    }
}
