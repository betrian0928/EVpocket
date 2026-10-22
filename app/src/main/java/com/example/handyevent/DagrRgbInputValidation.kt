package com.example.handyevent

/** Equivalent validation paths retained for paired device measurements. No path changes
 * the input values. Ordered bounds reject NaN and either infinity, and accept signed zero. */
internal enum class DagrRgbInputValidation {
    REFERENCE, KOTLIN_BOUNDS, NATIVE;

    fun accepts(values: FloatArray): Boolean = when (this) {
        REFERENCE -> values.all { it.isFinite() && it in 0f..1f }
        KOTLIN_BOUNDS -> orderedBounds(values)
        NATIVE -> DagrImageNative.allUnitInterval(values)
    }

    private fun orderedBounds(values: FloatArray): Boolean {
        for (value in values) if (!(value >= 0f && value <= 1f)) return false
        return true
    }
}
