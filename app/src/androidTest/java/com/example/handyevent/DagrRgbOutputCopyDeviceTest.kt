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
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.security.MessageDigest

/** Output ownership only: fixed fp16/strict HTP settings, native input validation in both modes. */
@RunWith(AndroidJUnit4::class)
class DagrRgbOutputCopyDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private val root get() = File(context.filesDir, "dagr-rgb")
    private fun thermal() = context.getSystemService(PowerManager::class.java).currentThermalStatus
    private fun golden() = DagrGolden("golden_rgb_dsec0", File(root, "golden_rgb_dsec0"))

    private fun runner(g: DagrGolden): DagrRgbRunner {
        val model = File(root, "dagr_rgb.onnx")
        val digest = MessageDigest.getInstance("SHA-256")
        model.inputStream().use { input ->
            val block = ByteArray(256 * 1024)
            while (true) {
                val n = input.read(block)
                if (n < 0) break
                digest.update(block, 0, n)
            }
        }
        assertEquals(g.manifest.getString("model_sha256"),
            digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) })
        DagrQnnEnvironment.prepare(context)
        return DagrRgbRunner(model, threads = 1, requestedBackend = DagrRgbBackend.QNN,
            qnn = DagrQnnOptions(strict = true, contextCache = File(root, "dagr_rgb_qnn_output_ctx.onnx")))
    }

    private fun arrays(result: DagrRgbResult): List<Pair<String, FloatArray>> {
        assertEquals("Five projected feature maps", 5, result.features.size)
        assertEquals("Two three-output head scales", 2, result.heads.size)
        val arrays = result.features.mapIndexed { i, feature -> "feature_$i" to feature.values } +
            result.heads.flatMapIndexed { i, head -> listOf("cls_$i" to head.cls,
                "reg_$i" to head.reg, "obj_$i" to head.obj) }
        assertEquals(11, arrays.size)
        return arrays
    }

    private fun bits(label: String, expected: FloatArray, actual: FloatArray) {
        assertEquals("$label length", expected.size, actual.size)
        for (i in expected.indices) if (expected[i].toRawBits() != actual[i].toRawBits()) {
            fail("$label raw bits differ at $i")
        }
    }

    private fun same(expected: DagrRgbResult, actual: DagrRgbResult) {
        assertEquals(expected.features.map { listOf(it.channels, it.height, it.width) },
            actual.features.map { listOf(it.channels, it.height, it.width) })
        assertEquals(expected.heads.map { listOf(it.height, it.width, it.stride, it.classes) },
            actual.heads.map { listOf(it.height, it.width, it.stride, it.classes) })
        arrays(expected).zip(arrays(actual)).forEach { (left, right) ->
            assertEquals(left.first, right.first)
            bits(left.first, left.second, right.second)
        }
    }

    private fun snapshot(result: DagrRgbResult) = arrays(result).map { (name, values) ->
        name to IntArray(values.size) { values[it].toRawBits() }
    }

    private fun unchanged(label: String, before: List<Pair<String, IntArray>>, result: DagrRgbResult) {
        before.zip(arrays(result)).forEach { (left, right) ->
            assertEquals(left.first, right.first)
            assertArrayEquals("$label ${left.first}", left.second,
                IntArray(right.second.size) { right.second[it].toRawBits() })
        }
    }

    private fun independent(left: DagrRgbResult, right: DagrRgbResult) {
        for ((leftName, leftValues) in arrays(left)) for ((rightName, rightValues) in arrays(right)) {
            assertNotSame("Different frames must own $leftName / $rightName", leftValues, rightValues)
        }
        val current = arrays(right)
        for (i in current.indices) for (j in i + 1 until current.size) {
            assertNotSame("Different outputs must own different arrays", current[i].second, current[j].second)
        }
    }

    private fun taken(mode: DagrRgbOutputCopy, result: DagrRgbResult) {
        assertEquals("The experiment must exercise its intended path", if (mode == DagrRgbOutputCopy.OWNED_ARRAY) 11 else 0,
            result.outputArraysTaken)
    }

    private fun rejected(type: Class<out Throwable>, block: () -> Unit) {
        val thrown = runCatching(block).exceptionOrNull()
        assertTrue("Expected ${type.simpleName}, got $thrown", type.isInstance(thrown))
    }

    @Test
    fun ownedArrayGuardRejectsPartialDirectAndReadOnlyBuffers() {
        val original = floatArrayOf(-0f, 0f, 0.5f, 1f)
        val full = FloatBuffer.wrap(original)
        assertSame(original, DagrRgbOutputCopy.OWNED_ARRAY.takeOwnedArrayOrNull(full, original.size))
        assertNull(DagrRgbOutputCopy.REFERENCE.takeOwnedArrayOrNull(full, original.size))
        assertNull(DagrRgbOutputCopy.OWNED_ARRAY.takeOwnedArrayOrNull(full, original.size - 1))
        assertNull(DagrRgbOutputCopy.OWNED_ARRAY.takeOwnedArrayOrNull(full.asReadOnlyBuffer(), original.size))
        val direct = ByteBuffer.allocateDirect(original.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        direct.put(original).rewind()
        assertNull(DagrRgbOutputCopy.OWNED_ARRAY.takeOwnedArrayOrNull(direct, original.size))
        full.position(1)
        assertNull(DagrRgbOutputCopy.OWNED_ARRAY.takeOwnedArrayOrNull(full, original.size))
        assertNull(DagrRgbOutputCopy.OWNED_ARRAY.takeOwnedArrayOrNull(full.slice(), original.size - 1))
        full.rewind()
        full.limit(original.size - 1)
        assertNull(DagrRgbOutputCopy.OWNED_ARRAY.takeOwnedArrayOrNull(full, original.size - 1))
        // A zero-offset prefix slice still covers only part of its backing array.
        assertNull(DagrRgbOutputCopy.OWNED_ARRAY.takeOwnedArrayOrNull(full.slice(), original.size - 1))
        bits("Guard must not alter any values", floatArrayOf(-0f, 0f, 0.5f, 1f), original)
    }

    @Test
    fun changingInputsRetainAllOutputsAcrossFramesRejectionAndClose() {
        val g = golden()
        val input = g.floats("image")
        val original = input.copyOf()
        val changed = FloatArray(input.size) { 1f - input[it] }
        val changedBefore = changed.copyOf()
        val retained = ArrayList<Pair<DagrRgbResult, List<Pair<String, IntArray>>>>()
        val runner = runner(g)
        runner.use {
            val reference = runner.run(input, DagrRgbInputValidation.NATIVE, DagrRgbOutputCopy.REFERENCE)
            val changedReference = runner.run(changed, DagrRgbInputValidation.NATIVE, DagrRgbOutputCopy.REFERENCE)
            assertTrue("Changing the image must change at least one output",
                arrays(reference).zip(arrays(changedReference)).any { (left, right) ->
                    left.second.indices.any { left.second[it].toRawBits() != right.second[it].toRawBits() }
                })
            for (mode in DagrRgbOutputCopy.entries) {
                val first = runner.run(input, DagrRgbInputValidation.NATIVE, mode)
                taken(mode, first)
                same(reference, first)
                val firstBefore = snapshot(first)
                val second = runner.run(changed, DagrRgbInputValidation.NATIVE, mode)
                taken(mode, second)
                same(changedReference, second)
                independent(first, second)
                unchanged("Previous frame after a changed input", firstBefore, first)
                val secondBefore = snapshot(second)

                // A caller owns its returned arrays; mutating one frame must not affect others.
                first.features.first().values[0] = Float.NaN
                unchanged("Caller mutation of a previous frame", secondBefore, second)
                val invalid = input.copyOf().also { it[it.lastIndex] = Float.NaN }
                rejected(IllegalArgumentException::class.java) { runner.run(invalid, DagrRgbInputValidation.NATIVE, mode) }
                rejected(IllegalArgumentException::class.java) { runner.run(input.copyOf(input.size - 1), DagrRgbInputValidation.NATIVE, mode) }
                val restored = runner.run(input, DagrRgbInputValidation.NATIVE, mode)
                taken(mode, restored)
                same(reference, restored)
                independent(second, restored)
                unchanged("Previous frame after rejection and restoration", secondBefore, second)
                retained.add(second to secondBefore)
                retained.add(restored to snapshot(restored))
            }
            bits("Original input unchanged", original, input)
            bits("Changed input unchanged", changedBefore, changed)
        }
        runner.close() // Owner close remains idempotent after successful runs and rejections.
        for (mode in DagrRgbOutputCopy.entries) {
            rejected(IllegalStateException::class.java) { runner.run(input, DagrRgbInputValidation.NATIVE, mode) }
        }
        for ((result, before) in retained) unchanged("Result survives runner close", before, result)
        println("DAGR_RGB_OUTPUT_COPY_CORRECTNESS_JSON " + JSONObject().put("outputs", 11)
            .put("rawBitsIdentical", true).put("strictHtp", true).put("distinctFramesOwnArrays", true)
            .put("callerMutationIsolated", true).put("rejectionRecovered", true).put("resultsSurviveClose", true))
    }

    @Test
    fun pairedOutputCopyTimingOnOneStrictHtpSession() {
        val g = golden()
        val input = g.floats("image")
        val legs = JSONArray()
        runner(g).use { runner ->
            val reference = runner.run(input, DagrRgbInputValidation.NATIVE, DagrRgbOutputCopy.REFERENCE)
            val order = listOf(DagrRgbOutputCopy.REFERENCE, DagrRgbOutputCopy.OWNED_ARRAY,
                DagrRgbOutputCopy.OWNED_ARRAY, DagrRgbOutputCopy.REFERENCE)
            for ((leg, mode) in order.withIndex()) {
                assertTrue("Cool phone before RGB output ABBA", thermal() < PowerManager.THERMAL_STATUS_SEVERE)
                val compared = runner.run(input, DagrRgbInputValidation.NATIVE, mode)
                taken(mode, compared)
                same(reference, compared)
                repeat(4) { runner.run(input, DagrRgbInputValidation.NATIVE, mode) }
                val before = thermal()
                val cpuBefore = Process.getElapsedCpuTime()
                val samples = JSONArray()
                repeat(10) {
                    val start = System.nanoTime()
                    val result = runner.run(input, DagrRgbInputValidation.NATIVE, mode)
                    val callWallNs = System.nanoTime() - start
                    taken(mode, result)
                    samples.put(JSONObject().put("validationNs", result.validationNs).put("inputCopyNs", result.inputCopyNs)
                        .put("tensorCreateNs", result.tensorCreateNs).put("prepareNs", result.prepareNs)
                        .put("inferenceNs", result.inferenceNs).put("outputCopyNs", result.outputCopyNs)
                        .put("totalNs", result.totalNs).put("callWallNs", callWallNs)
                        .put("outputArraysTaken", result.outputArraysTaken))
                }
                val cpuAfter = Process.getElapsedCpuTime()
                val after = thermal()
                val row = JSONObject().put("leg", leg).put("mode", mode.name)
                    .put("thermalBefore", before).put("thermalAfter", after).put("perfThermalStable", before == after)
                    .put("processCpuMs", cpuAfter - cpuBefore).put("samples", samples)
                legs.put(row)
                println("DAGR_RGB_OUTPUT_COPY_ROW_JSON $row")
                assertTrue("RGB output ABBA reached severe thermal", after < PowerManager.THERMAL_STATUS_SEVERE)
            }
        }
        val report = JSONObject().put("legs", legs).put("strictHtp", true).put("inputValidation", "NATIVE")
            .put("scope", "fixed DSEC image, one HTP session; output extraction only changes; 4 warmups and 10 samples per leg")
            .put("totalNsScope", "runner stages before resource close; callWallNs also includes close and return")
            .put("processCpuMsScope", "whole process during the leg, including test bookkeeping")
        val file = File(context.filesDir, "dagr-rgb-output-copy-abba.json")
        file.writeText(report.toString(2))
        println("DAGR_RGB_OUTPUT_COPY_ABBA_FILE $file")
    }

    @Test
    fun interleavedOutputCopyAbbaReports12ShortMatchedGroups() {
        val g = golden()
        val input = g.floats("image")
        val groups = JSONArray()
        val order = listOf(DagrRgbOutputCopy.REFERENCE, DagrRgbOutputCopy.OWNED_ARRAY,
            DagrRgbOutputCopy.OWNED_ARRAY, DagrRgbOutputCopy.REFERENCE)
        runner(g).use { runner ->
            val reference = runner.run(input, DagrRgbInputValidation.NATIVE, DagrRgbOutputCopy.REFERENCE)
            for (mode in DagrRgbOutputCopy.entries) {
                repeat(8) { warmup ->
                    val checked = runner.run(input, DagrRgbInputValidation.NATIVE, mode)
                    if (warmup == 7) {
                        // Keep correctness checks separate from every measured group.
                        taken(mode, checked)
                        same(reference, checked)
                    }
                }
            }
            val results = arrayOfNulls<DagrRgbResult>(4)
            val callWallNs = LongArray(4)
            repeat(12) { group ->
                val thermalBefore = thermal()
                assertTrue("Cool phone before matched output-copy group", thermalBefore < PowerManager.THERMAL_STATUS_SEVERE)
                val processBefore = Process.getElapsedCpuTime()
                val groupStarted = System.nanoTime()
                for (index in order.indices) {
                    val started = System.nanoTime()
                    val result = runner.run(input, DagrRgbInputValidation.NATIVE, order[index])
                    val finished = System.nanoTime()
                    results[index] = result
                    callWallNs[index] = finished - started
                }
                val groupFinished = System.nanoTime()
                val processAfter = Process.getElapsedCpuTime()
                val thermalAfter = thermal()
                val samples = JSONArray()
                for (index in order.indices) {
                    val result = requireNotNull(results[index])
                    taken(order[index], result)
                    samples.put(JSONObject().put("index", index).put("mode", order[index].name)
                        .put("outputCopyNs", result.outputCopyNs).put("callWallNs", callWallNs[index])
                        .put("prepareNs", result.prepareNs).put("inferenceNs", result.inferenceNs)
                        .put("totalNs", result.totalNs).put("outputArraysTaken", result.outputArraysTaken))
                }
                val aOutput = (results[0]!!.outputCopyNs.toDouble() + results[3]!!.outputCopyNs) / 2
                val bOutput = (results[1]!!.outputCopyNs.toDouble() + results[2]!!.outputCopyNs) / 2
                val aWall = (callWallNs[0].toDouble() + callWallNs[3]) / 2
                val bWall = (callWallNs[1].toDouble() + callWallNs[2]) / 2
                groups.put(JSONObject().put("group", group).put("startedNs", groupStarted).put("finishedNs", groupFinished)
                    .put("groupWallNs", groupFinished - groupStarted).put("processCpuMs", processAfter - processBefore)
                    .put("thermalBefore", thermalBefore).put("thermalAfter", thermalAfter)
                    .put("perfThermalStable", thermalBefore == thermalAfter)
                    .put("referenceOutputCopyMeanNs", aOutput).put("ownedOutputCopyMeanNs", bOutput)
                    .put("referenceCallWallMeanNs", aWall).put("ownedCallWallMeanNs", bWall)
                    .put("outputCopySavedNs", aOutput - bOutput).put("callWallSavedNs", aWall - bWall)
                    .put("outputCopyReferenceOverOwned", aOutput / bOutput)
                    .put("callWallReferenceOverOwned", aWall / bWall).put("samples", samples))
                assertTrue("Matched output-copy group reached severe thermal", thermalAfter < PowerManager.THERMAL_STATUS_SEVERE)
            }
        }
        val report = JSONObject().put("groups", groups).put("strictHtp", true).put("inputValidation", "NATIVE")
            .put("scope", "one session/input; each mode warmed 8 times then checked; 12 mini ABBA groups, one run per leg, 48 measured runs")
            .put("comparison", "within each group: reference=(A1+A2)/2, owned=(B1+B2)/2; report group pairs instead of combining distant legs")
            .put("timingScope", "outputCopyNs uses runner stage timer; callWallNs includes resource close; CPU/thermal reads and JSON are outside group timer")
            .put("processCpuMsScope", "whole process over one four-run group, including timing-result storage")
        val file = File(context.filesDir, "dagr-rgb-output-copy-interleaved-abba.json")
        file.writeText(report.toString(2))
        println("DAGR_RGB_OUTPUT_MINI_ABBA_FILE $file")
    }
}
