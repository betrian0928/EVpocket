package com.example.handyevent

import androidx.annotation.Keep

/**
 * JNI surface of the native pyramid port. The Kotlin SslaLiteScalePyramid remains the
 * reference implementation; a device test holds this one to bit-identical rows.
 */
@Keep
object SslaLiteNativePyramid {
    init {
        System.loadLibrary("ssla_lite")
    }

    external fun create(width: Int, height: Int, baseTile: Int, scaleCount: Int): Long

    /** Accumulates a batch of raw (packed, int-timestamp) events; fills batchRangeOut with
     *  the batch's first and last unwrapped microsecond timestamps. */
    external fun accumulate(
        handle: Long,
        xyp: IntArray,
        ts: IntArray,
        count: Int,
        batchRangeOut: LongArray
    )

    external fun reduce(handle: Long)

    external fun fetch(
        handle: Long,
        scale: Int,
        tiles: IntArray,
        counts: LongArray,
        polarity: LongArray,
        localX: LongArray,
        localY: LongArray,
        minTs: LongArray
    ): Int

    external fun resetWindow(handle: Long)

    external fun destroy(handle: Long)
}
