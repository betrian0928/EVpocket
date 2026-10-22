package com.example.handyevent

import android.content.Context
import android.os.PowerManager
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

@RunWith(AndroidJUnit4::class)
class ThermalPreviewFreshnessDeviceTest {
    @Test fun severePreviewSamplesRecentEventsWithoutReplayBacklog() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val power = context.getSystemService(Context.POWER_SERVICE) as PowerManager
        assertTrue("Wait until below critical heat", power.currentThermalStatus < 4)
        AlgorithmModeController.select(AlgorithmMode.OFF, context)
        val rows = JSONArray()
        var frames = 0
        var previousPresentation = 0L
        var previousInput = 0
        var changingInputs = 0
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            val deadline = System.nanoTime() + 40_000_000_000L
            var ready = false
            while (!ready && System.nanoTime() < deadline) {
                scenario.onActivity { activity -> ready = (activity.renderer?.nowTs ?: 0) > 0 }
                Thread.sleep(100)
            }
            assertTrue("Physical event camera must be producing data", ready)
            scenario.onActivity {
                it.renderer!!.accumulationMs = 10
                it.applyThermalStatus(3)
            }
            try {
                Thread.sleep(1_500)
                repeat(40) {
                    scenario.onActivity { activity ->
                        // Keep the app policy at severe during this diagnostic. The real
                        // OS level remains separately recorded; its cool recovery timer
                        // must not switch the final sample back to the 60 FPS policy.
                        activity.applyThermalStatus(3)
                        val renderer = requireNotNull(activity.renderer)
                        val perf = renderer.performanceSnapshot
                        if (renderer.lastPresentationWallNs != previousPresentation) frames++
                        if (renderer.nowTs != previousInput) changingInputs++
                        previousPresentation = renderer.lastPresentationWallNs
                        previousInput = renderer.nowTs
                        rows.put(JSONObject().put("hostNs", System.nanoTime()).put("targetFps", renderer.thermalTargetFps)
                            .put("fps", perf.fps.toDouble()).put("latestAcceptedTimestampUs", renderer.nowTs)
                            .put("displayLagMs", perf.displayLagMs.toDouble()).put("latestBatchAgeMs", perf.latestBatchAgeMs.toDouble())
                            .put("queueDepth", perf.queueDepth).put("stalePreviewEventsDiscarded", perf.stalePreviewEventsDiscarded)
                            .put("accumulationWindowMs", perf.accumulationWindowMs).put("thermal", power.currentThermalStatus))
                    }
                    Thread.sleep(250)
                }
                val report = JSONObject().put("rows", rows).put("observedNewPresentations", frames)
                    .put("observedChangingInputs", changingInputs)
                    .put("scope", "preview queue age relative to decoded accepted events; not sensor-to-photon latency")
                File(context.filesDir, "thermal-preview-freshness.json").writeText(report.toString(2))
                assertTrue("Preview must continue presenting", frames >= 30)
                assertTrue("Need fresh physical event input", changingInputs >= 20)
                val lags = (0 until rows.length()).map { rows.getJSONObject(it).getDouble("displayLagMs") }.sorted()
                assertTrue("P90 preview queue lag exceeds 100 ms: $lags", lags[35] <= 100.0)
                assertTrue("Default accumulation must not become a 400 ms trail",
                    (0 until rows.length()).all { rows.getJSONObject(it).getInt("accumulationWindowMs") <= 50 })
                assertTrue("All samples must use the severe 10 FPS policy",
                    (0 until rows.length()).all { rows.getJSONObject(it).getInt("targetFps") == 10 })
                println("THERMAL_PREVIEW_FRESHNESS_JSON " + JSONObject().put("samples", rows.length())
                    .put("p90QueueLagMs", lags[35]).put("observedNewPresentations", frames))
            } finally { scenario.onActivity { it.applyThermalStatus(power.currentThermalStatus) } }
        }
    }
}
