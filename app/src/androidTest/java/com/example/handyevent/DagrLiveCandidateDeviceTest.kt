package com.example.handyevent

import android.Manifest
import android.app.KeyguardManager
import android.hardware.usb.UsbManager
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
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

/** One physical leg per invocation. Run A/B/B/A externally; never changes production defaults. */
@RunWith(AndroidJUnit4::class)
class DagrLiveCandidateDeviceTest {
    @Test fun physicalLegReportsActualCandidatePathsAndSavedRoi() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        val args = InstrumentationRegistry.getArguments()
        val requested = args.getString("dagrCandidate") ?: "baseline"
        val report = JSONObject().put("runId", args.getString("dagrCandidateRunId"))
            .put("requestedCandidate", requested).put("passed", false)
            .put("scope", "isolated production runtime; physical sources; includes model startup; not main UI or accuracy acceptance")
        val output = File(context.filesDir, "dagr-candidate-leg.json")
        output.writeText(report.toString(2)) // A failed precondition cannot leave an old successful report.
        val samples = JSONArray()
        report.put("samples", samples)
        try {
            require(requested in setOf("baseline", "overflow", "backpressure", "combined"))
            val overflow = requested == "overflow" || requested == "combined"
            val backpressure = requested == "backpressure" || requested == "combined"
            val seconds = (args.getString("dagrPhysicalDurationSeconds") ?: "60").toInt()
            require(seconds in 1..180)
            assertFalse("Unlock phone", context.getSystemService(KeyguardManager::class.java).isKeyguardLocked)
            val usb = context.getSystemService(UsbManager::class.java)
            assertTrue("Attach and authorize event camera", usb.deviceList.values.any(usb::hasPermission))
            val profile = (SavedCommonRoiStore(context).load() as? SavedCommonRoiLoadResult.Loaded)?.profile
                ?: error("Save the fixed rig's coarse ROI in the main preview before candidate acceptance")
            report.put("savedRoi", SavedCommonRoiCodec.encode(profile))
            instrumentation.uiAutomation.grantRuntimePermission(context.packageName, Manifest.permission.CAMERA)
            fun waitFor(label: String, predicate: () -> Boolean) {
                val deadline = System.nanoTime() + 40_000_000_000L
                while (!predicate()) {
                    check(System.nanoTime() < deadline) { label }
                    Thread.sleep(25)
                }
            }
            ActivityScenario.launch(MainActivity::class.java).use { scenario ->
                scenario.onActivity { it.window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) }
                AlgorithmModeController.select(AlgorithmMode.OFF, context)
                waitFor("Other inference must stop before the isolated runtime") {
                    AlgorithmModeController.state.value.phase == AlgorithmPhase.OFF &&
                        AlgorithmModeController.independentSnapshot() == null
                }
                val images = RgbCameraRepository.get()
                val events = EventStreamRepository.get()
                val metadata = AtomicReference<RgbRoiMetadata?>()
                val listener = RgbCameraRepository.RoiMetadataListener(metadata::set)
                images.addRoiMetadataListener(listener)
                var runtime: DagrLiveRuntime? = null
                try {
                    waitFor("Active event/RGB sources and fresh ROI metadata") {
                        val rgb = images.analysisSource.value
                        events.sourceState.value.active && rgb.active &&
                            metadata.get()?.streamGeneration == rgb.generation
                    }
                    val meta = requireNotNull(metadata.get())
                    val event = events.sourceState.value
                    val geometry = CommonRoiGeometry(meta.geometry, requireNotNull(event.geometry),
                        SettingsRepository.get(context).eventRotation)
                    val restored = profile.restore(geometry, meta.streamGeneration, event.generation)
                    val roi = (restored as? CommonRoiRestoreResult.Applied)?.roi
                        ?: error("Saved ROI does not match current sources: $restored")
                    val live = DagrLiveRuntime(context, AlgorithmModeController.dagrSuspended,
                        skipOverflowMapping = overflow, rgbBackpressure = backpressure)
                    runtime = live
                    val actual = live.inputStats()
                    assertEquals(overflow, actual.overflowMappingEnabled)
                    assertEquals(backpressure, actual.rgbBackpressureEnabled)
                    report.put("actualOverflowMapping", actual.overflowMappingEnabled)
                        .put("actualRgbBackpressure", actual.rgbBackpressureEnabled)
                        .put("startInput", JSONObject(actual.toJson())).put("durationSeconds", seconds)
                    live.setRoi(roi)
                    val start = System.nanoTime()
                    report.put("startHostNs", start)
                    while (System.nanoTime() - start < seconds * 1_000_000_000L) {
                        val latestMeta = requireNotNull(metadata.get())
                        assertEquals("RGB source changed; this is no longer the same workload", meta.streamGeneration, latestMeta.streamGeneration)
                        assertEquals("RGB geometry changed", meta.geometry, latestMeta.geometry)
                        assertEquals("Event source changed", event, events.sourceState.value)
                        assertEquals("Event rotation changed", geometry.eventRotation, SettingsRepository.get(context).eventRotation)
                        val view = live.snapshot()
                        assertNotEquals(view.message, AlgorithmPhase.ERROR, view.phase)
                        samples.put(JSONObject().put("hostNs", System.nanoTime()).put("phase", view.phase.name)
                            .put("status", view.message).put("windowEndUs", view.event?.windowEndTimestampUs)
                            .put("thermal", context.getSystemService(PowerManager::class.java).currentThermalStatus)
                            .put("suspended", AlgorithmModeController.dagrSuspended.value))
                        Thread.sleep(500)
                    }
                    val end = live.inputStats()
                    report.put("endHostNs", System.nanoTime()).put("endInput", JSONObject(end.toJson()))
                        .put("overflowShortcutExercised", overflow && end.builder.eventsOverflowed > 0)
                    assertTrue("No events reached the builder", end.builder.eventsOffered > 0)
                    assertTrue("No completed inference; inspect rejected windows and thermal samples", end.windowsProcessed > 0)
                } finally {
                    try {
                        runtime?.let {
                            it.close()
                            val closed = it.awaitClosed(10, TimeUnit.SECONDS)
                            report.put("runtimeClosed", closed).put("finalInput", JSONObject(it.inputStats().toJson()))
                            assertTrue("Isolated runtime must release its workers", closed)
                        }
                    } finally {
                        images.removeRoiMetadataListener(listener)
                    }
                }
            }
            report.put("passed", true)
        } catch (failure: Throwable) {
            report.put("failure", failure.toString())
            throw failure
        } finally {
            output.writeText(report.toString(2))
            println("DAGR_CANDIDATE_LEG_FILE " + output.path)
        }
    }
}
