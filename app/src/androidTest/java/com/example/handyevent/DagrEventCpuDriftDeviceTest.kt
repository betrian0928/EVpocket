package com.example.handyevent

import android.os.Debug
import android.os.PowerManager
import android.os.Process
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/** Read-only diagnostics around unchanged synchronous runs. No GC request, affinity or clock changes. */
@RunWith(AndroidJUnit4::class)
class DagrEventCpuDriftDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private val root get() = File(context.filesDir, "dagr-rgb")
    private val statNames = listOf("art.gc.gc-count", "art.gc.gc-time", "art.gc.blocking-gc-count",
        "art.gc.blocking-gc-time", "art.gc.bytes-allocated", "art.gc.bytes-freed")

    private fun readText(path: String): String? = runCatching { File(path).readText().trim() }.getOrNull()

    /** comm (field 2) may itself contain spaces and parentheses; processor is field 39. */
    private fun processor(stat: String?): Int? {
        if (stat == null) return null
        val end = stat.lastIndexOf(')')
        if (end < 0 || end + 1 >= stat.length) return null
        val fromState = stat.substring(end + 1).trim().split(Regex("\\s+"))
        return fromState.getOrNull(39 - 3)?.toIntOrNull()
    }

    private data class Snapshot(val json: JSONObject, val gc: Map<String, Long?>)

    private fun snapshot(tid: Int): Snapshot {
        val started = System.nanoTime()
        val runtime = runCatching { Debug.getRuntimeStats() }.getOrNull()
        val gc = statNames.associateWith { runtime?.get(it)?.toLongOrNull() }
        val gcJson = JSONObject()
        for ((name, value) in gc) gcJson.put(name, value ?: JSONObject.NULL)
        val stat = readText("/proc/self/task/$tid/stat")
        val policies = JSONObject()
        for (policy in listOf(0, 2, 5, 7)) {
            val path = "/sys/devices/system/cpu/cpufreq/policy$policy"
            policies.put("policy$policy", JSONObject()
                .put("curKHz", readText("$path/scaling_cur_freq")?.toLongOrNull() ?: JSONObject.NULL)
                .put("maxKHz", readText("$path/scaling_max_freq")?.toLongOrNull() ?: JSONObject.NULL))
        }
        val thermal = runCatching {
            context.getSystemService(PowerManager::class.java).currentThermalStatus
        }.getOrNull()
        val result = JSONObject().put("tid", tid).put("lastCpu", processor(stat) ?: JSONObject.NULL)
            .put("statReadable", stat != null).put("cpuPolicies", policies).put("art", gcJson)
            .put("thermalStatus", thermal ?: JSONObject.NULL).put("startedNs", started)
            .put("finishedNs", System.nanoTime())
        return Snapshot(result, gc)
    }

    private fun delta(before: Long?, after: Long?): Any =
        if (before != null && after != null && after >= before) after - before else JSONObject.NULL

    @Test
    fun unchangedWarmPipelineReportsCpuGcAndFrequencyFor24Windows() {
        // Check the field offset against a synthetic comm containing both whitespace and ')'.
        val fields = MutableList(37) { "0" }.also { it[0] = "R"; it[36] = "7" }
        assertEquals(7, processor("123 (test ) nested (name)) ${fields.joinToString(" ")}"))
        assertNull(processor("123 (truncated) R 0"))

        val g = DagrGolden("golden_event_dsec0", File(root, "golden_event_dsec0"))
        val pos = g.floats("event_pos")
        val polarity = g.floats("event_polarity")
        assertEquals("Fixed recorded window", 70_773, polarity.size)
        assertEquals(3 * polarity.size, pos.size)
        // RGB is evaluated once before pipeline creation, then kept fixed for the whole test.
        // No RGB session or observer runs concurrently with the measured event branch.
        val rgb = DagrRgbRunner(File(root, "dagr_rgb.onnx"), requestedBackend = DagrRgbBackend.CPU).use {
            it.run(g.floats("image"), DagrRgbInputValidation.NATIVE, DagrRgbOutputCopy.REFERENCE)
        }
        val tid = Process.myTid()
        val samples = JSONArray()
        val warmups = JSONArray()
        val report = JSONObject().put("nodeCount", polarity.size).put("pid", Process.myPid()).put("tid", tid)
            .put("config", JSONObject().put("reuseBuffers", true).put("residentStages", true)
                .put("reuseHostScratch", false).put("poolInputRegions", false).put("residentDescriptors", false)
                .put("observer", false).put("rgbBackendBeforeMeasurement", "CPU")
                .put("rgbInputValidation", "NATIVE").put("rgbOutputCopy", "REFERENCE"))
            .put("scope", "one fixed 70773-node input and one pipeline; 3 unmeasured warmups, then 24 consecutive windows; no toggles or resizing")
            .put("wallScope", "wallNs/stages are the unchanged event runner timers; callWallNs brackets run only")
            .put("cpuScope", "thread/process CPU bracket run; CPU reads themselves are outside callWallNs")
            .put("probeScope", "ART, procfs, cpufreq and thermal snapshots plus JSON construction are outside run and CPU intervals; ART deltas also enclose snapshot overhead")
            .put("frequencyScope", "cur/max are before/after scaling frequency snapshots in kHz, not clocks observed during execution; lastCpu is proc stat field 39")
            .put("missingScope", "unavailable counters, invalid deltas and unreadable files are null")
            .put("warmups", warmups).put("samples", samples).put("completed", false)
        val output = File(context.filesDir, "dagr-event-cpu-drift.json")
        try {
            DagrEventPipeline(context.assets, DagrCheckpointSource(context.assets), reuseBuffers = true,
                residentStages = true, reuseHostScratch = false).use { pipeline ->
                assertTrue("Disable pool input regions: ${DagrGraphNative.lastError()}",
                    DagrGraphNative.setPoolInputRegions(false))
                assertTrue("Disable resident descriptors: ${DagrGraphNative.lastError()}",
                    DagrGraphNative.setResidentDescriptors(false))
                repeat(3) { index ->
                    val result = pipeline.run(pos, polarity, rgb)
                    warmups.put(JSONObject().put("window", index).put("wallNs", result.wallNs).put("gpuNs", result.gpuNs))
                }
                repeat(24) { index ->
                    assertEquals("Keep all calls on the same test thread", tid, Process.myTid())
                    val before = snapshot(tid)
                    val processBefore = Process.getElapsedCpuTime()
                    val threadBefore = Debug.threadCpuTimeNanos().takeIf { it >= 0 }
                    val started = System.nanoTime()
                    val result = pipeline.run(pos, polarity, rgb)
                    val finished = System.nanoTime()
                    val threadAfter = Debug.threadCpuTimeNanos().takeIf { it >= 0 }
                    val processAfter = Process.getElapsedCpuTime()
                    val after = snapshot(tid)
                    val gcDelta = JSONObject()
                    for (name in statNames) gcDelta.put(name, delta(before.gc[name], after.gc[name]))
                    samples.put(JSONObject().put("window", index).put("startedNs", started).put("finishedNs", finished)
                        .put("callWallNs", finished - started).put("wallNs", result.wallNs).put("gpuNs", result.gpuNs)
                        .put("observerNs", result.observerNs).put("threadCpuNs", delta(threadBefore, threadAfter))
                        .put("processCpuMs", processAfter - processBefore).put("before", before.json).put("after", after.json)
                        .put("artDelta", gcDelta).put("stages", JSONArray(result.timings.map { stage ->
                            JSONObject().put("stage", stage.stage).put("wallNs", stage.wallNs)
                                .put("engineWallNs", stage.engineWallNs).put("prepareNs", stage.prepareNs)
                                .put("dispatchWallNs", stage.dispatchWallNs).put("gpuNs", stage.gpuNs).put("readbackNs", stage.readbackNs)
                        })))
                }
            }
            report.put("completed", true)
        } catch (failure: Throwable) {
            report.put("failure", failure.javaClass.simpleName + ": " + failure.message)
            throw failure
        } finally {
            report.put("finishedNs", System.nanoTime())
            output.writeText(report.toString(2))
            println("DAGR_EVENT_CPU_DRIFT_FILE $output")
            println("DAGR_EVENT_CPU_DRIFT_SUMMARY_JSON " + JSONObject().put("completed", report.getBoolean("completed"))
                .put("windows", samples.length()).put("file", output.absolutePath))
        }
    }
}
