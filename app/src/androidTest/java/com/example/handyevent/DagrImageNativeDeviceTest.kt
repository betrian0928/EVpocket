package com.example.handyevent

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.lang.reflect.InvocationTargetException
import kotlin.random.Random

/** Bitwise JNI/Kotlin parity, independent of Vulkan and RGB inference/backend selection. */
@RunWith(AndroidJUnit4::class)
class DagrImageNativeDeviceTest {
    @Test fun scratchSamplingPreservesBitsAndUnusedCapacityAcrossWindowSizes() {
        val feature=FloatArray(3*4*5) { (it-17)*0.125f }
        val scratch=FloatArray(40*7+13) { Float.fromBits(0x7fc01234) }
        for(n in listOf(31,0,1,12,3,40)) {
            val pos=FloatArray(3*n) { i -> when(i%3) { 0 -> (i%11-2)/9f; 1 -> (i%7)/6f; else -> 0f } }
            val events=FloatArray(n*2) { if(it%3==0) -0f else it*0.25f }
            val before=scratch.copyOf()
            val expected=before.copyOf(n*7)
            DagrImageNative.sampleAlignedInto(feature,3,4,5,pos,215,320,events,2,expected,7,3)
            DagrImageNative.sampleAlignedIntoScratch(feature,3,4,5,pos,215,320,events,2,scratch,7,3)
            for(i in expected.indices) assertEquals("n=$n prefix $i",expected[i].toRawBits(),scratch[i].toRawBits())
            for(i in expected.size until scratch.size) assertEquals("n=$n untouched tail $i",before[i].toRawBits(),scratch[i].toRawBits())
        }
        fun rejects(body: () -> Unit) {
            try { body(); fail("Expected IllegalArgumentException") } catch(_: IllegalArgumentException) { }
        }
        val pos=floatArrayOf(0.2f,0.4f,0f)
        rejects { DagrImageNative.sampleAlignedIntoScratch(feature,3,4,5,pos,215,320,null,0,FloatArray(2),3,0) }
        rejects { DagrImageNative.sampleAlignedIntoScratch(feature,3,4,5,pos,215,320,null,0,pos,3,0) }
        // The original entry point keeps its exact-length contract.
        rejects { DagrImageNative.sampleAlignedInto(feature,3,4,5,pos,215,320,null,0,FloatArray(4),3,0) }
    }
    private fun sameBits(label: String, expected: FloatArray, actual: FloatArray) {
        assertEquals("$label length", expected.size, actual.size)
        for (i in expected.indices) {
            val expectedBits = expected[i].toRawBits()
            val actualBits = actual[i].toRawBits()
            if (expectedBits != actualBits) {
                fail("$label at $i: expected=${expected[i]} (0x${expectedBits.toUInt().toString(16)}), " +
                    "actual=${actual[i]} (0x${actualBits.toUInt().toString(16)})")
            }
        }
    }

    private fun compare(
        label: String, feature: FloatArray, channels: Int, h: Int, w: Int,
        positions: FloatArray, modelH: Int = 215, modelW: Int = 320,
    ) {
        val featureBefore = feature.copyOf()
        val positionsBefore = positions.copyOf()
        val expected = DagrImageSampling.sampleAligned(feature, channels, h, w, positions, modelH, modelW)
        val actual = DagrImageNative.sampleAligned(feature, channels, h, w, positions, modelH, modelW)
        sameBits(label, expected, actual)
        sameBits("$label unchanged features", featureBefore, feature)
        sameBits("$label unchanged positions", positionsBefore, positions)
    }

    @Test
    fun deterministicMultichannelSamplesAreBitwiseIdentical() {
        val random = Random(0xDA617)
        val shapes = listOf(Triple(1, 1, 1), Triple(3, 1, 7), Triple(5, 9, 1),
            Triple(7, 2, 2), Triple(17, 7, 11), Triple(64, 54, 80))
        for ((c, h, w) in shapes) {
            val feature = FloatArray(c * h * w) { (random.nextFloat() - 0.5f) * 31f }
            val positions = FloatArray(257 * 3) { i ->
                if (i % 3 == 2) random.nextFloat() else random.nextFloat() * 1.6f - 0.3f
            }
            compare("random $c/$h/$w", feature, c, h, w, positions, 217, 321)
        }
    }

    @Test
    fun bordersDegenerateAxesAndEmptyInputsMatchReference() {
        val modelH = 4
        val modelW = 5
        val xs = floatArrayOf(-2f, -0.25f, -Float.MIN_VALUE, -0f, 0f, Float.MIN_VALUE,
            0.4f, 0.8f, Math.nextDown(1f), 1f, Math.nextUp(1f), 2f)
        val ys = floatArrayOf(-2f, -0.25f, -0f, 0f, 0.5f, 0.75f, 1f, 2f)
        val positions = FloatArray(xs.size * ys.size * 3)
        var n = 0
        for (x in xs) for (y in ys) {
            positions[3 * n] = x
            positions[3 * n + 1] = y
            positions[3 * n + 2] = n.toFloat()
            n++
        }
        val values = floatArrayOf(-0f, 0f, Float.MIN_VALUE, -Float.MIN_VALUE, 1.25f, -2.75f)
        for ((h, w) in listOf(1 to 1, 1 to 5, 4 to 1, 4 to 5)) {
            val feature = FloatArray(3 * h * w) { values[it % values.size] }
            compare("borders 3/$h/$w", feature, 3, h, w, positions, modelH, modelW)
            compare("empty 3/$h/$w", feature, 3, h, w, FloatArray(0), modelH, modelW)
        }
        // The fully invalid sample must retain NewFloatArray's positive zero bits.
        val outside = DagrImageNative.sampleAligned(floatArrayOf(1f, 2f, 3f, 4f), 1, 2, 2,
            floatArrayOf(-10f, -10f, 0f, 10f, 10f, 0f), modelH, modelW)
        sameBits("outside positive zeros", FloatArray(2), outside)

        // Input finiteness is not a guarantee of finite intermediate arithmetic.
        // A singleton feature axis can multiply an overflowed coordinate by zero.
        // Kotlin handles floor(NaN).toInt() as zero; native must avoid undefined casts.
        val extremes = floatArrayOf(Float.MAX_VALUE, Float.MAX_VALUE, 0f,
            -Float.MAX_VALUE, -Float.MAX_VALUE, 0f, Float.MAX_VALUE, 0.5f, 0f)
        for ((h, w) in listOf(1 to 1, 1 to 2, 2 to 1, 2 to 2)) {
            val feature = FloatArray(h * w) { 1f }
            val expected = DagrImageSampling.sampleAligned(feature, 1, h, w, extremes, 215, 320)
            val actual = DagrImageNative.sampleAligned(feature, 1, h, w, extremes, 215, 320)
            assertEquals(expected.size, actual.size)
            for (i in expected.indices) {
                if (expected[i].isNaN()) {
                    // NaN payload bits are not part of Kotlin's arithmetic contract.
                    assertTrue("finite overflow $h/$w at $i", actual[i].isNaN())
                } else {
                    assertEquals("finite overflow $h/$w at $i", expected[i].toRawBits(), actual[i].toRawBits())
                }
            }
        }
    }

    private fun rejected(type: Class<out Throwable> = IllegalArgumentException::class.java, call: () -> Unit) {
        val thrown = runCatching(call).exceptionOrNull()
        val cause = if (thrown is InvocationTargetException) thrown.targetException else thrown
        assertNotNull("Expected ${type.simpleName}", cause)
        assertTrue("Expected ${type.simpleName}, got $cause", type.isInstance(cause))
    }

    @Test
    fun invalidLengthsDimensionsOverflowAndNonfiniteInputsAreRejected() {
        val one = floatArrayOf(1f)
        val point = floatArrayOf(0f, 0f, 0f)
        rejected { DagrImageNative.sampleAligned(one, 0, 1, 1, point, 215, 320) }
        rejected { DagrImageNative.sampleAligned(one, -1, 1, 1, point, 215, 320) }
        rejected { DagrImageNative.sampleAligned(one, 1, 0, 1, point, 215, 320) }
        rejected { DagrImageNative.sampleAligned(one, 1, 1, -1, point, 215, 320) }
        rejected { DagrImageNative.sampleAligned(one, 1, 1, 1, point, 1, 320) }
        rejected { DagrImageNative.sampleAligned(one, 1, 1, 1, point, 215, Int.MIN_VALUE) }
        rejected { DagrImageNative.sampleAligned(FloatArray(0), 1, 1, 1, point, 215, 320) }
        rejected { DagrImageNative.sampleAligned(floatArrayOf(1f, 2f), 1, 1, 1, point, 215, 320) }
        rejected { DagrImageNative.sampleAligned(one, 1, 1, 1, floatArrayOf(0f), 215, 320) }
        rejected(ArithmeticException::class.java) {
            DagrImageNative.sampleAligned(one, 1, 46_341, 46_341, point, 215, 320)
        }
        rejected(ArithmeticException::class.java) {
            DagrImageNative.sampleAligned(one, Int.MAX_VALUE, 1, 2, point, 215, 320)
        }
        // Valid input shapes exceed the output-array bound, using only 640 KiB of input.
        rejected(ArithmeticException::class.java) {
            DagrImageNative.sampleAligned(FloatArray(65_536), 65_536, 1, 1,
                FloatArray(32_768 * 3), 215, 320)
        }
        for (bad in floatArrayOf(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)) {
            rejected { DagrImageNative.sampleAligned(floatArrayOf(bad), 1, 1, 1, point, 215, 320) }
            rejected { DagrImageNative.sampleAligned(floatArrayOf(bad), 1, 1, 1, FloatArray(0), 215, 320) }
            for (axis in 0..2) {
                val pos = point.copyOf()
                pos[axis] = bad
                rejected { DagrImageNative.sampleAligned(one, 1, 1, 1, pos, 215, 320) }
            }
        }
        // Java callers can bypass Kotlin nullability; the JNI boundary still validates it.
        val method = DagrImageNative::class.java.getDeclaredMethod("sampleAligned",
            FloatArray::class.java, Int::class.javaPrimitiveType!!, Int::class.javaPrimitiveType!!,
            Int::class.javaPrimitiveType!!, FloatArray::class.java,
            Int::class.javaPrimitiveType!!, Int::class.javaPrimitiveType!!)
        rejected {
            method.invoke(DagrImageNative, *arrayOf<Any?>(null, 1, 1, 1, point, 215, 320))
        }
        rejected {
            method.invoke(DagrImageNative, *arrayOf<Any?>(one, 1, 1, 1, null, 215, 320))
        }
        // Error paths must leave no pending JNI exception or corrupted subsequent state.
        compare("valid after rejection", one, 1, 1, 1, point)
    }

    @Test
    fun allFiniteMatchesKotlinOnRealLargeFeaturesAndDoesNotMutateInputs() {
        fun checkValues(label: String, values: FloatArray, expected: Boolean) {
            val before = values.copyOf()
            assertEquals("$label Kotlin reference", expected, values.all { it.isFinite() })
            assertEquals("$label JNI", expected, DagrImageNative.allFinite(values))
            sameBits("$label unchanged input", before, values)
        }
        checkValues("empty", FloatArray(0), true)
        checkValues("finite IEEE extremes", floatArrayOf(-0f, 0f, Float.MIN_VALUE, -Float.MIN_VALUE,
            java.lang.Float.MIN_NORMAL, -java.lang.Float.MIN_NORMAL, Float.MAX_VALUE, -Float.MAX_VALUE), true)
        val nullCall = DagrImageNative::class.java.getDeclaredMethod("allFinite", FloatArray::class.java)
        rejected { nullCall.invoke(DagrImageNative, *arrayOf<Any?>(null)) }

        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val directory = File(InstrumentationRegistry.getArguments().getString("dagrRgbDir") ?:
            File(instrumentation.targetContext.filesDir, "dagr-rgb").absolutePath)
        val eventDir = File(directory, "golden_event_dsec0")
        assertTrue("Push required real event fixture: $eventDir", File(eventDir, "manifest.json").isFile)
        val events = DagrGolden("golden_event_dsec0", eventDir)
        assertFalse("Requires recorded events", events.manifest.getJSONObject("event_source").getBoolean("synthetic"))
        assertArrayEquals(intArrayOf(70_773, 16), events.shape("block1_x"))
        val realFeature = events.floats("block1_x")
        checkValues("real block1 features", realFeature, true)
        val damaged = realFeature.copyOf()
        val indices = intArrayOf(0, realFeature.size / 2, realFeature.lastIndex)
        for (bad in floatArrayOf(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)) {
            for (index in indices) {
                damaged[index] = bad
                checkValues("non-finite $bad at $index", damaged, false)
                damaged[index] = realFeature[index]
            }
        }
        checkValues("finite after rejected values", damaged, true)
        println("DAGR_ALL_FINITE_JSON " + JSONObject().put("fixture", "golden_event_dsec0/block1_x")
            .put("elements", realFeature.size).put("nonfiniteCases", 9).put("kotlinEquivalent", true)
            .put("inputsUnchanged", true))
    }

    @Test
    fun real70773NodeImageFeaturesMatchAndReportOneTimingPair() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val directory = File(InstrumentationRegistry.getArguments().getString("dagrRgbDir") ?:
            File(instrumentation.targetContext.filesDir, "dagr-rgb").absolutePath)
        val eventDir = File(directory, "golden_event_dsec0")
        val rgbDir = File(directory, "golden_rgb_dsec0")
        assertTrue("Push required real event fixture: $eventDir", File(eventDir, "manifest.json").isFile)
        assertTrue("Push required real RGB fixture: $rgbDir", File(rgbDir, "manifest.json").isFile)
        val events = DagrGolden("golden_event_dsec0", eventDir)
        val rgb = DagrGolden("golden_rgb_dsec0", rgbDir)
        assertFalse("Requires recorded events", events.manifest.getJSONObject("event_source").getBoolean("synthetic"))
        assertFalse("Requires recorded RGB image", rgb.manifest.getBoolean("synthetic"))
        assertEquals("Checkpoint identity", events.manifest.getString("model_sha256"),
            rgb.manifest.getString("model_sha256"))
        val eventImage = events.manifest.getJSONObject("streams").getJSONObject("image")
        val rgbImage = rgb.manifest.getJSONObject("streams").getJSONObject("image")
        assertEquals("Event/RGB image identity", eventImage.getString("sha256"), rgbImage.getString("sha256"))
        assertArrayEquals(intArrayOf(70_773, 3), events.shape("event_pos"))
        val positions = events.floats("event_pos")
        val rows = JSONArray()
        for (index in 0..1) {
            val name = "feature_$index"
            val shape = rgb.shape(name)
            val expectedShape = if (index == 0) intArrayOf(1, 16, 108, 160) else intArrayOf(1, 64, 54, 80)
            assertArrayEquals(name, expectedShape, shape)
            val feature = rgb.floats(name)
            val c = shape[1]; val h = shape[2]; val w = shape[3]
            // Small untimed warmups exclude library loading and exercise both paths.
            val prefix = positions.copyOf(32 * 3)
            compare("$name warmup", feature, c, h, w, prefix)
            lateinit var reference: FloatArray
            lateinit var native: FloatArray
            var kotlinNs = 0L
            var nativeNs = 0L
            fun runKotlin() {
                val started = System.nanoTime()
                reference = DagrImageSampling.sampleAligned(feature, c, h, w, positions, 215, 320)
                kotlinNs = System.nanoTime() - started
            }
            fun runNative() {
                val started = System.nanoTime()
                native = DagrImageNative.sampleAligned(feature, c, h, w, positions, 215, 320)
                nativeNs = System.nanoTime() - started
            }
            if (index == 0) { runKotlin(); runNative() } else { runNative(); runKotlin() }
            sameBits("$name actual 70773 positions", reference, native)
            rows.put(JSONObject().put("feature", name).put("channels", c).put("height", h).put("width", w)
                .put("nodeCount", positions.size / 3).put("outputElements", native.size)
                .put("kotlinNs", kotlinNs).put("nativeNs", nativeNs).put("bitwiseEqual", true)
                .put("order", if (index == 0) "kotlin,native" else "native,kotlin"))
        }
        println("DAGR_IMAGE_NATIVE_JSON " + JSONObject().put("fixture", "golden_event_dsec0 + golden_rgb_dsec0")
            .put("samplesPerFeature", 1).put("timings", rows)
            .put("scope", "sampling recorded RGB feature maps at recorded 70773 event positions; full calls include validation, allocation and JNI array access/copy; exclude fixture loading and RGB inference")
            .put("interpretation", "single paired observation per feature; no device speed assertion"))
    }

    // ---- sampleAlignedInto: direct strided write, bitwise against the Kotlin reference ----

    /** The path DagrEventPipeline.appendImage used until cd5e760: sample, then per-node copies. */
    private fun oldSampleThenConcat(
        feature: FloatArray, c: Int, h: Int, w: Int, positions: FloatArray,
        eventX: FloatArray?, eventChannels: Int, stride: Int, imageOffset: Int,
    ): FloatArray {
        val sampled = DagrImageNative.sampleAligned(feature, c, h, w, positions, 215, 320)
        val n = positions.size / 3
        val out = FloatArray(n * stride)
        for (i in 0 until n) {
            if (eventX != null) System.arraycopy(eventX, i * eventChannels, out, i * stride, eventChannels)
            System.arraycopy(sampled, i * c, out, i * stride + imageOffset, c)
        }
        return out
    }

    /** Expected [N, stride] rows from the Kotlin reference; foreign columns stay poisoned (NaN). */
    private fun expectedRows(
        feature: FloatArray, c: Int, h: Int, w: Int, positions: FloatArray, modelH: Int, modelW: Int,
        eventX: FloatArray?, eventChannels: Int, stride: Int, imageOffset: Int,
    ): FloatArray {
        val n = positions.size / 3
        val image = DagrImageSampling.sampleAligned(feature, c, h, w, positions, modelH, modelW)
        val out = FloatArray(n * stride) { Float.NaN }
        for (i in 0 until n) {
            if (eventX != null) System.arraycopy(eventX, i * eventChannels, out, i * stride, eventChannels)
            System.arraycopy(image, i * c, out, i * stride + imageOffset, c)
        }
        return out
    }

    private fun compareInto(
        label: String, feature: FloatArray, c: Int, h: Int, w: Int, positions: FloatArray,
        eventChannels: Int, stride: Int, imageOffset: Int, modelH: Int = 215, modelW: Int = 320,
        nanTolerant: Boolean = false,
    ) {
        val n = positions.size / 3
        val random = Random(label.hashCode())
        val eventX = if (eventChannels > 0) FloatArray(n * eventChannels) { (random.nextFloat() - 0.5f) * 7f } else null
        val expected = expectedRows(feature, c, h, w, positions, modelH, modelW, eventX, eventChannels, stride, imageOffset)
        val actual = FloatArray(n * stride) { Float.NaN }
        val featureBefore = feature.copyOf(); val positionsBefore = positions.copyOf(); val eventBefore = eventX?.copyOf()
        DagrImageNative.sampleAlignedInto(feature, c, h, w, positions, modelH, modelW, eventX, eventChannels,
            actual, stride, imageOffset)
        if (nanTolerant) {
            assertEquals(expected.size, actual.size)
            for (i in expected.indices) {
                if (expected[i].isNaN()) assertTrue("$label at $i", actual[i].isNaN())
                else assertEquals("$label at $i", expected[i].toRawBits(), actual[i].toRawBits())
            }
        } else assertArrayEquals("$label rows", expected.map { it.toRawBits() }.toIntArray(), actual.map { it.toRawBits() }.toIntArray())
        sameBits("$label unchanged features", featureBefore, feature)
        sameBits("$label unchanged positions", positionsBefore, positions)
        if (eventX != null) sameBits("$label unchanged events", eventBefore!!, eventX)
    }

    @Test
    fun sampleAlignedIntoMatchesReferenceAndLeavesForeignColumnsUntouched() {
        val random = Random(0x1D70)
        val shapes = listOf(Triple(1, 1, 1), Triple(3, 1, 7), Triple(5, 9, 1), Triple(7, 2, 2),
            Triple(17, 7, 11), Triple(16, 108, 160), Triple(64, 54, 80), Triple(65, 3, 5))
        val counts = intArrayOf(0, 1, 2, 3, 5, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257)
        var cases = 0
        for ((c, h, w) in shapes) {
            val feature = FloatArray(c * h * w) { (random.nextFloat() - 0.5f) * 31f }
            for (n in counts) {
                val positions = FloatArray(n * 3) { i -> if (i % 3 == 2) random.nextFloat() else random.nextFloat() * 1.6f - 0.3f }
                // plain [N, C]; block1 layout (polarity | image | x y); pooled layout (16 event | image); a gap
                compareInto("plain $c/$h/$w n=$n", feature, c, h, w, positions, 0, c, 0, 217, 321)
                compareInto("block1 $c/$h/$w n=$n", feature, c, h, w, positions, 0, c + 3, 1, 217, 321)
                compareInto("pooled $c/$h/$w n=$n", feature, c, h, w, positions, 16, 16 + c, 16, 217, 321)
                compareInto("gap $c/$h/$w n=$n", feature, c, h, w, positions, 3, c + 9, 5, 217, 321)
                cases += 4
            }
        }
        // Borders, degenerate axes and empty input, as for sampleAligned.
        val xs = floatArrayOf(-2f, -0.25f, -Float.MIN_VALUE, -0f, 0f, Float.MIN_VALUE, 0.4f, 0.8f, Math.nextDown(1f), 1f, Math.nextUp(1f), 2f)
        val ys = floatArrayOf(-2f, -0.25f, -0f, 0f, 0.5f, 0.75f, 1f, 2f)
        val border = FloatArray(xs.size * ys.size * 3)
        var k = 0
        for (x in xs) for (y in ys) { border[3 * k] = x; border[3 * k + 1] = y; border[3 * k + 2] = k.toFloat(); k++ }
        val values = floatArrayOf(-0f, 0f, Float.MIN_VALUE, -Float.MIN_VALUE, 1.25f, -2.75f)
        for ((h, w) in listOf(1 to 1, 1 to 5, 4 to 1, 4 to 5)) {
            val feature = FloatArray(3 * h * w) { values[it % values.size] }
            compareInto("border 3/$h/$w", feature, 3, h, w, border, 2, 7, 3, 4, 5)
            compareInto("border empty 3/$h/$w", feature, 3, h, w, FloatArray(0), 2, 7, 3, 4, 5)
            cases += 2
        }
        // Overflowed coordinates: NaN where the reference produces NaN, identical bits elsewhere.
        val extremes = floatArrayOf(Float.MAX_VALUE, Float.MAX_VALUE, 0f, -Float.MAX_VALUE, -Float.MAX_VALUE, 0f, Float.MAX_VALUE, 0.5f, 0f)
        for ((h, w) in listOf(1 to 1, 1 to 2, 2 to 1, 2 to 2)) {
            compareInto("overflow $h/$w", FloatArray(h * w) { 1f }, 1, h, w, extremes, 0, 1, 0, nanTolerant = true)
            cases++
        }
        println("DAGR_IMAGE_INTO_PARITY_JSON " + JSONObject().put("cases", cases).put("bitwiseIdentical", true))
    }

    @Test
    fun sampleAlignedIntoRejectsBadLayoutsLengthsAndNonfiniteInputs() {
        val feature = floatArrayOf(1f, 2f, 3f, 4f)
        val point = floatArrayOf(0.5f, 0.5f, 0f)
        val ok = FloatArray(4)
        DagrImageNative.sampleAlignedInto(feature, 1, 2, 2, point, 215, 320, null, 0, ok, 4, 2)
        assertEquals(0f, ok[0], 0f)
        rejected { DagrImageNative.sampleAlignedInto(feature, 1, 2, 2, point, 215, 320, null, 0, FloatArray(1), 1, 1) }  // offset + C > stride
        rejected { DagrImageNative.sampleAlignedInto(feature, 1, 2, 2, point, 215, 320, null, 0, FloatArray(1), 0, 0) }  // stride 0
        rejected { DagrImageNative.sampleAlignedInto(feature, 1, 2, 2, point, 215, 320, null, 0, FloatArray(3), 2, 0) }  // out != N*stride
        rejected { DagrImageNative.sampleAlignedInto(feature, 1, 2, 2, point, 215, 320, null, 1, FloatArray(2), 2, 1) }  // events without array
        rejected { DagrImageNative.sampleAlignedInto(feature, 1, 2, 2, point, 215, 320, FloatArray(1), 0, FloatArray(2), 2, 1) }  // array without events
        rejected { DagrImageNative.sampleAlignedInto(feature, 1, 2, 2, point, 215, 320, FloatArray(2), 2, FloatArray(3), 3, 1) }  // overlap
        rejected { DagrImageNative.sampleAlignedInto(feature, 1, 2, 2, point, 215, 320, FloatArray(3), 2, FloatArray(3), 3, 2) }  // events != N*eventChannels
        rejected { DagrImageNative.sampleAlignedInto(floatArrayOf(1f, 2f, 3f), 1, 2, 2, point, 215, 320, null, 0, FloatArray(1), 1, 0) }
        rejected { DagrImageNative.sampleAlignedInto(feature, 1, 2, 2, floatArrayOf(0f, 0f), 215, 320, null, 0, FloatArray(1), 1, 0) }
        rejected { DagrImageNative.sampleAlignedInto(feature, 1, 2, 2, point, 1, 320, null, 0, FloatArray(1), 1, 0) }
        rejected(ArithmeticException::class.java) {
            DagrImageNative.sampleAlignedInto(feature, 1, 2, 2, FloatArray(3 * 65_536), 215, 320, null, 0, FloatArray(1), 65_536, 0)
        }
        for (bad in floatArrayOf(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)) {
            rejected { DagrImageNative.sampleAlignedInto(floatArrayOf(bad, 2f, 3f, 4f), 1, 2, 2, point, 215, 320, null, 0, FloatArray(1), 1, 0) }
            rejected { DagrImageNative.sampleAlignedInto(floatArrayOf(bad, 2f, 3f, 4f), 1, 2, 2, FloatArray(0), 215, 320, null, 0, FloatArray(0), 1, 0) }
            for (axis in 0..2) {
                val pos = point.copyOf(); pos[axis] = bad
                rejected { DagrImageNative.sampleAlignedInto(feature, 1, 2, 2, pos, 215, 320, null, 0, FloatArray(1), 1, 0) }
            }
        }
        val method = DagrImageNative::class.java.getDeclaredMethod("sampleAlignedInto",
            FloatArray::class.java, Int::class.javaPrimitiveType!!, Int::class.javaPrimitiveType!!, Int::class.javaPrimitiveType!!,
            FloatArray::class.java, Int::class.javaPrimitiveType!!, Int::class.javaPrimitiveType!!,
            FloatArray::class.java, Int::class.javaPrimitiveType!!,
            FloatArray::class.java, Int::class.javaPrimitiveType!!, Int::class.javaPrimitiveType!!)
        rejected { method.invoke(DagrImageNative, *arrayOf<Any?>(null, 1, 2, 2, point, 215, 320, null, 0, ok, 4, 2)) }
        rejected { method.invoke(DagrImageNative, *arrayOf<Any?>(feature, 1, 2, 2, null, 215, 320, null, 0, ok, 4, 2)) }
        rejected { method.invoke(DagrImageNative, *arrayOf<Any?>(feature, 1, 2, 2, point, 215, 320, null, 0, null, 4, 2)) }
        // Error paths leave no pending exception and no corrupted scratch state.
        compareInto("valid after rejection", feature, 1, 2, 2, point, 0, 1, 0)
    }

    @Test
    fun realWindowsViaDirectWriteMatchOldPathAndReportAbba() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val directory = File(InstrumentationRegistry.getArguments().getString("dagrRgbDir") ?:
            File(instrumentation.targetContext.filesDir, "dagr-rgb").absolutePath)
        val eventDir = File(directory, "golden_event_dsec0")
        val rgbDir = File(directory, "golden_rgb_dsec0")
        assertTrue("Push required real event fixture: $eventDir", File(eventDir, "manifest.json").isFile)
        assertTrue("Push required real RGB fixture: $rgbDir", File(rgbDir, "manifest.json").isFile)
        val events = DagrGolden("golden_event_dsec0", eventDir)
        val rgb = DagrGolden("golden_rgb_dsec0", rgbDir)
        val windows = listOf("golden_event_dsec0/event_pos" to events.floats("event_pos"),
            "golden_block1/00_pos" to DagrGolden("golden_block1").floats("00_pos"))   // 70,773 and 114,696 nodes
        assertEquals(70_773 * 3, windows[0].second.size); assertEquals(114_696 * 3, windows[1].second.size)
        val rows = JSONArray()
        for ((name, positions) in windows) for (level in 0..1) {
            val shape = rgb.shape("feature_$level")
            val feature = rgb.floats("feature_$level")
            val c = shape[1]; val h = shape[2]; val w = shape[3]
            val n = positions.size / 3
            // Level 0 feeds block1's 19-channel layout; level 1 is concatenated after 16 event channels.
            val eventChannels = if (level == 0) 0 else 16
            val stride = if (level == 0) 19 else 16 + c
            val imageOffset = if (level == 0) 1 else 16
            val eventX = if (eventChannels > 0) events.floats("block1_x").let { x ->
                if (x.size == n * 16) x else FloatArray(n * 16) { x[it % x.size] } } else null
            fun old(): FloatArray = oldSampleThenConcat(feature, c, h, w, positions, eventX, eventChannels, stride, imageOffset)
            fun new(): FloatArray = FloatArray(n * stride).also {
                DagrImageNative.sampleAlignedInto(feature, c, h, w, positions, 215, 320, eventX, eventChannels, it, stride, imageOffset)
            }
            old(); new()   // untimed warmup
            val legs = listOf("old", "new", "new", "old")
            val outputs = ArrayList<FloatArray>(); val timings = LongArray(4)
            for ((k, leg) in legs.withIndex()) {
                val started = System.nanoTime()
                outputs.add(if (leg == "old") old() else new())
                timings[k] = System.nanoTime() - started
            }
            val reference = outputs[0].map { it.toRawBits() }.toIntArray()
            for (k in 1..3) assertArrayEquals("$name level $level leg $k", reference, outputs[k].map { it.toRawBits() }.toIntArray())
            // Image columns also against the Kotlin reference (the old native path is itself checked above).
            val kotlin = DagrImageSampling.sampleAligned(feature, c, h, w, positions, 215, 320)
            for (i in 0 until n) for (ch in 0 until c) {
                val a = outputs[1][i * stride + imageOffset + ch].toRawBits(); val b = kotlin[i * c + ch].toRawBits()
                if (a != b) fail("$name level $level node $i channel $ch: native 0x${a.toUInt().toString(16)} vs kotlin 0x${b.toUInt().toString(16)}")
            }
            rows.put(JSONObject().put("window", name).put("nodes", n).put("level", level).put("channels", c)
                .put("stride", stride).put("eventChannels", eventChannels)
                .put("legs", JSONArray(legs.mapIndexed { k, leg -> JSONObject().put("leg", k).put("path", leg).put("ns", timings[k]) }))
                .put("oldOverNew", (timings[0] + timings[3]).toDouble() / (timings[1] + timings[2])))
        }
        println("DAGR_IMAGE_INTO_ABBA_JSON " + JSONObject().put("rows", rows).put("bitwiseIdentical", true)
            .put("scope", "old = sampleAligned + per-node System.arraycopy into the pipeline layout (allocations included); new = sampleAlignedInto into a fresh buffer; one paired ABBA per window/level, no fixture loading, no Vulkan"))
    }
}
