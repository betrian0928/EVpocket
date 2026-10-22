package com.example.handyevent

import androidx.annotation.Keep

/**
 * JNI surface for the trained MOS_S (SSLA) engine.
 *
 * This runs the real network -- 3x3 scatter/gather with a distinct projection per patch
 * offset, per-patch recurrent state advanced one event at a time, SparseMaxPool, and the
 * inference-time TemporalDropout -- rather than the MOS_S-lite approximation, whose dropped
 * spatial mixing measured mAP 0 on the validation split.
 */
@Keep
internal object MosNative {
    init {
        System.loadLibrary("ssla_lite")
    }

    /** Builds an engine from a MOSW pack. Throws if the pack is malformed. */
    external fun create(pack: ByteArray, sensorWidth: Int, sensorHeight: Int): Long

    external fun destroy(handle: Long)

    /** Clears every recurrent state; for tests and stream restarts only. */
    external fun reset(handle: Long)

    /** [frameH, frameW, gridH, gridW, channels, headStride] */
    external fun describe(handle: Long): IntArray

    /**
     * Runs one micro-batch and fills [gridOut] with the dense head input. Events must be
     * non-decreasing in time and already in model coordinates. Returns the number of floats
     * written, or throws if [gridOut] is too small.
     */
    /**
     * Runs one MosAttention layer on both the CPU reference and the GPU from the same zeroed
     * state and reports how far apart they landed. Both sides consume identical grouping, so
     * any difference belongs to the kernel rather than to the algorithm.
     *
     * statsOut receives [maxAbsDiff * 1e9, gpuNanos, events, activePatches, entries].
     */
    external fun compareLayerOnGpu(
        handle: Long,
        assetManager: android.content.res.AssetManager,
        layerIndex: Int,
        xs: IntArray,
        ys: IntArray,
        ts: LongArray,
        ps: IntArray,
        count: Int,
        statsOut: LongArray
    )

    /**
     * Confine the calling thread to this phone's large cores; returns how many it was given.
     *
     * Call it from whatever thread runs a window. The scheduler otherwise moves the work onto
     * a capacity-369 core often enough to swing the grouping phase of a 32000-event window
     * between 10 and 27 ms, which is wider than any kernel optimisation measured so far.
     */
    external fun pinToLargeCores(): Int

    /** Half-precision capability of the compute device, for the record and for planning. */
    external fun describeFloat16(assetManager: android.content.res.AssetManager): String

    /**
     * Times a tiled matrix product of the given shape. Diagnostic: it bounds what a batched
     * formulation of the layer projections could reach before one is written.
     */
    external fun probeGemm(
        assetManager: android.content.res.AssetManager,
        m: Int,
        n: Int,
        k: Int,
        iterations: Int,
        variant: Int
    ): Long

    /**
     * One window end to end: events in, detections out as [score, cx, cy, w, h] tuples in
     * SENSOR pixels, already mapped back through the centre crop so they land where the user
     * is looking. Returns the number of detections written.
     */
    external fun detect(
        handle: Long,
        assetManager: android.content.res.AssetManager,
        xs: IntArray,
        ys: IntArray,
        ts: LongArray,
        ps: IntArray,
        count: Int,
        scoreThreshold: Float,
        maxDetections: Int,
        detectionsOut: FloatArray,
        phasesOut: LongArray
    ): Int

    /**
     * Full-window inference with the attention layers on the GPU. [phasesOut] receives
     * nanoseconds for grouping, GPU, the host LayerNorm tail, pooling/decimation, and the
     * whole call.
     */
    external fun processGpu(
        handle: Long,
        assetManager: android.content.res.AssetManager,
        xs: IntArray,
        ys: IntArray,
        ts: LongArray,
        ps: IntArray,
        count: Int,
        gridOut: FloatArray,
        headOut: FloatArray?,
        phasesOut: LongArray
    ): Int

    /**
     * Same as [processGpu] but continues from the previous window's recurrent state instead
     * of starting from zero. The trained model has never seen this -- its scan primitive
     * takes no initial state -- so it exists to measure what continuity across windows would
     * buy, not as a mode to run in.
     */
    external fun processGpuKeepingState(
        handle: Long,
        assetManager: android.content.res.AssetManager,
        xs: IntArray,
        ys: IntArray,
        ts: LongArray,
        ps: IntArray,
        count: Int,
        gridOut: FloatArray,
        headOut: FloatArray?,
        phasesOut: LongArray
    ): Int

    external fun process(
        handle: Long,
        xs: IntArray,
        ys: IntArray,
        ts: LongArray,
        ps: IntArray,
        count: Int,
        gridOut: FloatArray,
        headOut: FloatArray?
    ): Int
}
