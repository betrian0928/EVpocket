package com.example.handyevent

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
import java.util.concurrent.locks.LockSupport

/** Fixed inputs, same persistent strict QNN session, no claim of measured watts. */
@RunWith(AndroidJUnit4::class)
class DagrQnnIdleVoteDeviceTest {
    @Test fun postRunPowerSaverPreservesOutputsAndReportsPacedAbba() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val root = File(context.filesDir, "dagr-rgb")
        val g = DagrGolden("golden_rgb_dsec0", File(root, "golden_rgb_dsec0"))
        val input = g.floats("image")
        val power = context.getSystemService(PowerManager::class.java)
        assertTrue("Cool phone required", power.currentThermalStatus < 3)
        DagrQnnEnvironment.prepare(context)
        val rows = JSONArray()
        fun tensors(r: DagrRgbResult) = r.features.map { it.values } + r.heads.flatMap { listOf(it.cls, it.reg, it.obj) }
        DagrRgbRunner(File(root, "dagr_rgb.onnx"), 1, DagrRgbBackend.QNN,
            qnn = DagrQnnOptions(strict = true, contextCache = File(root, "dagr_rgb_qnn_ctx_test.onnx"))).use { runner ->
            val reference = tensors(runner.run(input))
            for ((leg, idle) in listOf(false, true, true, false).withIndex()) {
                val mode = if (idle) "power_saver" else null
                // Restore the original high vote before A; B must not leak into A.
                runner.run(input, postRunPerformanceMode = "sustained_high_performance")
                repeat(2) { runner.run(input, postRunPerformanceMode = mode) }
                val got = tensors(runner.run(input, postRunPerformanceMode = mode))
                reference.indices.forEach { j ->
                    assertEquals(reference[j].size, got[j].size)
                    reference[j].indices.forEach { i ->
                        if (reference[j][i].toRawBits() != got[j][i].toRawBits())
                            fail("QNN output differs at tensor $j element $i, leg $leg")
                    }
                }
                val thermalBefore = power.currentThermalStatus
                val cpuStart = Process.getElapsedCpuTime()
                val samples = JSONArray()
                var deadline = System.nanoTime()
                repeat(100) {
                    val result = runner.run(input, postRunPerformanceMode = mode)
                    samples.put(JSONObject().put("totalNs", result.totalNs).put("inferenceNs", result.inferenceNs))
                    deadline += 50_000_000L
                    val remaining = deadline - System.nanoTime()
                    if (remaining > 0) LockSupport.parkNanos(remaining)
                }
                rows.put(JSONObject().put("leg", leg).put("postRunPowerSaver", idle).put("samples", samples)
                    .put("cpuMs", Process.getElapsedCpuTime() - cpuStart).put("thermalBefore", thermalBefore)
                    .put("thermalAfter", power.currentThermalStatus))
            }
        }
        val report = JSONObject().put("legs", rows).put("rawOutputBitsMatch", true)
            .put("scope", "20 Hz paced QNN RGB branch only; not sustained live thermal or end-to-end DAGR")
        File(context.filesDir, "dagr-qnn-idle-vote.json").writeText(report.toString(2))
        println("DAGR_QNN_IDLE_VOTE_JSON " + JSONObject().put("legs", rows.length()).put("rawOutputBitsMatch", true))
    }
}
