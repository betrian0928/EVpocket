package com.example.handyevent

import androidx.annotation.Keep

/**
 * Native hot loop of [DagrLiveWindowBuilder]: timestamp unwrap, ROI/rotation mapping and
 * window fill for one contiguous range of a batch. The window policy stays in Kotlin, so
 * the call returns at a window boundary or an invalid timestamp instead of handling them.
 *
 * [state] is the builder's LongArray of size [STATE_SIZE] laid out as the constants below;
 * the caller owns it and resets it exactly like the Kotlin path resets its fields.
 * The arrays are pinned for the duration of the call and must not be touched concurrently.
 * Invalid ranges, sizes, rotations or inconsistent state throw IllegalArgumentException.
 */
@Keep
internal object DagrInputNative {
    init {
        System.loadLibrary("ssla_lite")
    }

    const val LAST_LOW = 0
    const val LAST_UNWRAPPED = 1
    const val START = 2
    const val COUNT = 3
    const val OVERFLOW = 4
    const val CAPACITY = 5
    const val STATUS = 6
    const val NEXT_START = 7
    const val IN_ROI = 8
    const val OUTSIDE_ROI = 9
    const val OVERFLOWED = 10
    const val STATE_SIZE = 11

    const val STATUS_DONE = 0L
    const val STATUS_BOUNDARY = 1L
    const val STATUS_INVALID = 2L

    /** Returns the index at which processing stopped; see the status in [state]. */
    external fun advance(
        xyp: IntArray, ts: IntArray, begin: Int, end: Int,
        roiX1: Float, roiY1: Float, roiX2: Float, roiY2: Float, rotation: Int,
        state: LongArray, pos: FloatArray, pol: FloatArray,
    ): Int
}
