package com.example.handyevent

import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.lang.reflect.InvocationTargetException
import kotlin.random.Random

/** Pure validation contract: requires the JNI library, no camera/model/GPU fixtures. */
@RunWith(AndroidJUnit4::class)
class DagrRgbInputValidationDeviceTest {
    private fun checkValues(label: String, values: FloatArray, expected: Boolean) {
        val before = IntArray(values.size) { values[it].toRawBits() }
        assertEquals("$label Kotlin reference", expected, values.all { it.isFinite() && it in 0f..1f })
        for (mode in DagrRgbInputValidation.entries) {
            assertEquals("$label $mode", expected, mode.accepts(values))
            assertArrayEquals("$label $mode unchanged input", before,
                IntArray(values.size) { values[it].toRawBits() })
        }
    }

    @Test
    fun ieeeBoundariesAndArbitraryBitPatternsMatchKotlinWithoutMutation() {
        checkValues("empty", floatArrayOf(), true)
        val valid = floatArrayOf(-0f, 0f, Float.MIN_VALUE, java.lang.Float.MIN_NORMAL,
            0.5f, Math.nextDown(1f), 1f)
        checkValues("valid IEEE boundaries", valid, true)
        val invalid = floatArrayOf(-Float.MIN_VALUE, -java.lang.Float.MIN_NORMAL, -1f,
            Math.nextUp(1f), Float.MAX_VALUE, -Float.MAX_VALUE, Float.POSITIVE_INFINITY,
            Float.NEGATIVE_INFINITY, Float.NaN, Float.fromBits(0x7f800001),
            Float.fromBits(0xff800001.toInt()), Float.fromBits(0xffc12345.toInt()))
        for (value in invalid) checkValues("invalid bits ${value.toRawBits().toUInt()}", floatArrayOf(value), false)

        val random = Random(0xDAB601)
        repeat(4096) { index ->
            val value = Float.fromBits(random.nextInt())
            checkValues("random bits $index", floatArrayOf(value), value.isFinite() && value in 0f..1f)
        }
    }

    @Test
    fun fullRgbInputRejectsInvalidValuesAtEveryPositionClassAndRecovers() {
        val values = FloatArray(3 * 215 * 320) { (it % 256) / 255f }
        checkValues("full RGB input", values, true)
        val invalid = floatArrayOf(-Float.MIN_VALUE, Math.nextUp(1f), Float.NaN,
            Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)
        for (index in intArrayOf(0, values.size / 2, values.lastIndex)) {
            val original = values[index]
            for (value in invalid) {
                values[index] = value
                checkValues("invalid $value at $index", values, false)
            }
            values[index] = original
            checkValues("restored input after $index", values, true)
        }
    }

    @Test
    fun javaNullIsRejectedWithTheSameExceptionContractAsAllFinite() {
        for (name in listOf("allUnitInterval", "allFinite")) {
            val method = DagrImageNative::class.java.getDeclaredMethod(name, FloatArray::class.java)
            val thrown = runCatching { method.invoke(DagrImageNative, *arrayOf<Any?>(null)) }.exceptionOrNull()
            val cause = if (thrown is InvocationTargetException) thrown.targetException else thrown
            assertTrue("$name Java null must throw IllegalArgumentException, got $cause",
                cause is IllegalArgumentException)
        }
        checkValues("valid after null", floatArrayOf(0f, 1f), true)
    }
}
