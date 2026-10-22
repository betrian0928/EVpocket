package com.example.handyevent

import androidx.annotation.Keep

/**
 * Native CPU sampling and finite-value validation.
 *
 * Inputs are borrowed and must not be mutated during the call. Output is a new row-major
 * [node, channel] array. Coordinates must already share the RGB model's image plane;
 * this sampler performs no calibration or association.
 *
 * For [sampleAligned], invalid dimensions, lengths or non-finite inputs throw IllegalArgumentException.
 * Shapes exceeding the JVM array-index range throw ArithmeticException. Finite inputs
 * retain the reference's FP32 arithmetic, including any overflow of intermediate results.
 * Calls have no shared mutable native state and do not use the Vulkan engine.
 */
@Keep
internal object DagrImageNative {
    init {
        System.loadLibrary("ssla_lite")
    }

    external fun sampleAligned(
        feature: FloatArray, channels: Int, featureHeight: Int, featureWidth: Int,
        nodePos: FloatArray, modelHeight: Int, modelWidth: Int,
    ): FloatArray

    /**
     * [sampleAligned] written straight into the caller's row-major [N, stride] buffer: image
     * channels at [imageOffset, imageOffset + channels) and, when [eventValues] is non-null, its
     * [N, eventChannels] rows copied verbatim (bits preserved, not validated) into columns
     * [0, eventChannels). Other columns are left untouched; every node gets its image columns
     * written (zeros when it samples nothing), so a reused buffer needs no clearing.
     * Bit-identical to [sampleAligned] plus per-node System.arraycopy. Same validation and
     * exceptions as [sampleAligned]; additionally IllegalArgumentException when the row does not
     * fit (imageOffset + channels > stride), the event columns overlap the image columns, or
     * out/eventValues lengths do not match N.
     */
    external fun sampleAlignedInto(
        feature: FloatArray, channels: Int, featureHeight: Int, featureWidth: Int,
        nodePos: FloatArray, modelHeight: Int, modelWidth: Int,
        eventValues: FloatArray?, eventChannels: Int,
        out: FloatArray, stride: Int, imageOffset: Int,
    )

    /** Same arithmetic as [sampleAlignedInto], but out may have spare capacity beyond
     * N * stride. The unused tail is untouched, as are unassigned columns. No input may
     * alias out. For exclusively owned pipeline scratch; input lengths remain exact. */
    external fun sampleAlignedIntoScratch(
        feature: FloatArray, channels: Int, featureHeight: Int, featureWidth: Int,
        nodePos: FloatArray, modelHeight: Int, modelWidth: Int,
        eventValues: FloatArray?, eventChannels: Int,
        out: FloatArray, stride: Int, imageOffset: Int,
    )

    /** Per-call cache for repeated integer model pixels in feature_0; subpixel inputs
     * retain reference sampling. Same FP32 operations, output columns and scratch contract. */
    external fun sampleAlignedIntoGridCached(
        feature: FloatArray, channels: Int, featureHeight: Int, featureWidth: Int,
        nodePos: FloatArray, modelHeight: Int, modelWidth: Int,
        out: FloatArray, stride: Int, imageOffset: Int,
    )

    /** Fixed model's sampler + polarity/xy packing + graph integer coordinates, written
     * into independent native-order direct ByteBuffers. No large Java output arrays. */
    fun prepareBlock1Direct(feature: FloatArray, nodePos: FloatArray, polarity: FloatArray,
                            packed: java.nio.ByteBuffer, positions: java.nio.ByteBuffer,
                            fusedPrepare: Boolean = false, specializedPrepare: Boolean = false, pixelCache: Boolean = false) {
        require(!(fusedPrepare && specializedPrepare) && !(pixelCache && (fusedPrepare || specializedPrepare)))
        require(packed.isDirect && positions.isDirect && !packed.isReadOnly && !positions.isReadOnly)
        require(packed.order() == java.nio.ByteOrder.nativeOrder() && positions.order() == java.nio.ByteOrder.nativeOrder())
        prepareBlock1DirectNative(feature, nodePos, polarity, packed, positions, fusedPrepare, specializedPrepare, pixelCache)
    }
    private external fun prepareBlock1DirectNative(feature: FloatArray, nodePos: FloatArray, polarity: FloatArray,
                                                  packed: java.nio.ByteBuffer, positions: java.nio.ByteBuffer,
                                                  fusedPrepare: Boolean, specializedPrepare: Boolean, pixelCache: Boolean)
    /** Default-off GPU preparation: original validation, integer graph positions and CPU
     * tap geometry only. Returns the conservative arithmetic fallback mask; a nonzero mask
     * requires the caller to replay prepareBlock1Direct unchanged. No feature samples here. */
    fun prepareBlock1GpuTaps(feature: FloatArray, nodePos: FloatArray, polarity: FloatArray,
                            positions: java.nio.ByteBuffer, taps: java.nio.ByteBuffer): Int {
        require(positions.isDirect && taps.isDirect && !positions.isReadOnly && !taps.isReadOnly)
        require(positions.order() == java.nio.ByteOrder.nativeOrder() && taps.order() == java.nio.ByteOrder.nativeOrder())
        return prepareBlock1GpuTapsNative(feature, nodePos, polarity, positions, taps)
    }
    private external fun prepareBlock1GpuTapsNative(feature: FloatArray, nodePos: FloatArray, polarity: FloatArray,
                                                   positions: java.nio.ByteBuffer, taps: java.nio.ByteBuffer): Int
    /** Internal cache contract: direct outputs must still contain the previous successful
     * prepare, and snapshots must be owned immutable copies. All current inputs are validated. */
    external fun currentThreadExecution(): LongArray
    external fun rawFloatArraysEqual(a: FloatArray, b: FloatArray): Boolean
    external fun clearBlock1NativeInputCache()
    external fun invalidateBlock1NativeInputCacheRetainingCapacity()
    external fun block1NativeInputCacheCapacity(): LongArray
    external fun block1NativeInputCacheStats(): LongArray
    external fun block1NativeGeometryStats(): LongArray
    external fun prepareBlock1CachedDirectNative(feature: FloatArray, nodePos: FloatArray, polarity: FloatArray,
        packed: java.nio.ByteBuffer, integerPositions: java.nio.ByteBuffer, allowReuse: Boolean): Int
    external fun prepareBlock1PrefixDirectNative(feature: FloatArray, nodePos: FloatArray, polarity: FloatArray,
        packed: java.nio.ByteBuffer, positions: java.nio.ByteBuffer,
        oldFeature: FloatArray, oldPos: FloatArray, oldPolarity: FloatArray): Int
    external fun block1SpecializedCount(): Long
    /** Cumulative calls, hits, misses and arbitrary-coordinate fallbacks; read outside timing. */
    external fun block1PixelCacheStats(): LongArray
    /** Debug-only trace opt-in on the calling thread; no production timing or scheduling change. */
    external fun setBlock1PreparationTrace(enabled: Boolean): Boolean

    /**
     * Matches values.all { it.isFinite() }, including true for an empty array.
     * The array is borrowed read-only and must not be mutated during the call.
     * Java null callers are rejected with IllegalArgumentException; allocation failures
     * preserve the JNI exception. NaN and either infinity return false.
     */
    external fun allFinite(values: FloatArray): Boolean
    /** -1 valid, -2 invalid polarity, -3 nonfinite position, >=0 first bad domain node. */
    external fun validateEventInput(positions: FloatArray, polarity: FloatArray): Int
    external fun eventInputValidationCount(): Long

    /**
     * Matches values.all { it.isFinite() && it in 0f..1f }, including true for an empty
     * array and either signed zero. The array is borrowed read-only and must not be
     * mutated during the call. Java null callers are rejected with IllegalArgumentException;
     * allocation failures preserve the JNI exception. No values are clamped or rewritten.
     */
    external fun allUnitInterval(values: FloatArray): Boolean

    /** BT.601 integer conversion, byte-identical to Yuv420RgbConverter.
     * Metadata: crop L/T/W/H, then each plane's position/rowStride/pixelStride/limit.
     */
    external fun yuv420Rgb(y: java.nio.ByteBuffer, u: java.nio.ByteBuffer,
                          v: java.nio.ByteBuffer, metadata: IntArray): ByteArray
}
