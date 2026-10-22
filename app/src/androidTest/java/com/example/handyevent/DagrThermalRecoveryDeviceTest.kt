package com.example.handyevent

import android.os.PowerManager
import android.view.View
import android.widget.TextView
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

/** Only imposes stricter app pauses. Never overrides Android's actual thermal service. */
@RunWith(AndroidJUnit4::class)
class DagrThermalRecoveryDeviceTest {
    private fun await(label: String, check: () -> Boolean) {
        val deadline = System.nanoTime() + 40_000_000_000L
        while (!check()) {
            check(System.nanoTime() < deadline) { label }
            Thread.sleep(50)
        }
    }

    @Test fun thermalPauseIsVisibleAndPreviewRecoversWithoutUsbRestart() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val pm = context.getSystemService(PowerManager::class.java)
        assertTrue("Cool phone below MODERATE before recovery test", pm.currentThermalStatus < 2)
        AlgorithmModeController.select(AlgorithmMode.OFF, context)
        await("algorithm off") { AlgorithmModeController.state.value.phase == AlgorithmPhase.OFF }
        val repo = EventStreamRepository.get()
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            var renderer: EventRenderer? = null
            scenario.onActivity { it.window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) }
            await("physical preview updates") {
                scenario.onActivity { renderer = it.renderer }
                repo.sourceState.value.active && (renderer?.nowTs ?: 0) > 0 &&
                    (renderer?.lastPresentationWallNs ?: 0) > 0
            }
            val reader = repo.reader
            val generation = repo.sourceState.value.generation
            try {
                scenario.onActivity { it.applyThermalStatus(PowerManager.THERMAL_STATUS_SEVERE) }
                var labelShown = false
                await("persistent pause label") {
                    scenario.onActivity {
                        val label = it.findViewById<TextView>(R.id.tvEventPauseStatus)
                        labelShown = label.isShown && label.text.contains("自动恢复")
                    }
                    labelShown
                }
                Thread.sleep(250) // Let the one in-flight presentation finish.
                val pausedTs = renderer!!.nowTs
                val pausedPresentation = renderer!!.lastPresentationWallNs
                val beforeBytes = repo.stats.value.totalBytes
                Thread.sleep(1_200)
                assertEquals(pausedTs, renderer!!.nowTs)
                assertEquals("Paused renderer must sleep", pausedPresentation, renderer!!.lastPresentationWallNs)
                assertTrue("USB still drains while preview is paused", repo.stats.value.totalBytes > beforeBytes)
                scenario.onActivity { it.applyThermalStatus(PowerManager.THERMAL_STATUS_MODERATE) }
                assertTrue(renderer!!.consumerSuspended)
                scenario.onActivity { it.applyThermalStatus(PowerManager.THERMAL_STATUS_NONE) }
                await("cooling resumes actual event timestamps and presentation") {
                    !renderer!!.consumerSuspended && renderer!!.nowTs > pausedTs &&
                        renderer!!.lastPresentationWallNs > pausedPresentation
                }
                scenario.onActivity {
                    assertEquals(View.GONE, it.findViewById<View>(R.id.tvEventPauseStatus).visibility)
                }
                assertSame(reader, repo.reader)
                assertEquals(generation, repo.sourceState.value.generation)
                println("DAGR_THERMAL_RECOVERY_JSON {\"passed\":true,\"sameUsbReader\":true," +
                    "\"sameSourceGeneration\":true,\"pausedRenderSleeps\":true,\"automaticResume\":true," +
                    "\"androidThermalOverride\":false,\"controlledStricterAppPause\":true}")
            } finally {
                scenario.onActivity { it.applyThermalStatus(pm.currentThermalStatus) }
            }
        }
    }
}
