package com.example.handyevent

import android.content.Context
import android.content.res.AssetManager
import androidx.annotation.Keep

/**
 * Headless Vulkan backend for the fixed sparse-state feasibility path.
 *
 * Construction is intentionally explicit and has no CPU fallback. If Vulkan setup or the
 * compiled shader is unavailable, construction fails and the benchmark must report that fact.
 * This prevents a CPU path from being mislabeled as a Galaxy S24 GPU result.
 */
class SslaLiteVulkanBackend(
    context: Context,
    private val config: SslaLiteConfig = SslaLiteConfig(),
    weightSeed: Int = DEFAULT_WEIGHT_SEED,
    // Shape is configurable so one kernel can time each MOS_S stage (hidden 12/24/48/96,
    // 2 layers). Defaults keep the parity-verified 3x32 path byte-for-byte unchanged.
    private val stateChannels: Int = STATE_CHANNELS,
    private val layerCount: Int = LAYER_COUNT
) : SslaLiteBackend, AutoCloseable {
    override val name: String = "vulkan-fixed-state"

    private var strictValidation: Boolean = true

    private val maxActiveTiles = minOf(
        config.tileCount,
        Math.multiplyExact(config.topK, SslaLiteConfig.MAX_ACTIVE_TILES_PER_SEED)
    )

    private var nativeHandle: Long = SslaLiteVulkanNative.create(
        assetManager = context.applicationContext.assets,
        tileCount = config.tileCount,
        maxActiveTiles = maxActiveTiles,
        stateChannels = stateChannels,
        featureChannels = SslaLiteDispatchDescriptor.FEATURE_COUNT,
        layers = layerCount,
        weightSeed = weightSeed
    )

    /** Number of weights this shape expects, in the kernel's layout order. */
    val weightCount: Int
        @Synchronized get() = SslaLiteVulkanNative.weightCount(requireOpenHandle())

    /**
     * Replaces the seed-generated weights with a trained checkpoint, in the kernel's
     * layout order. Clears persistent state, which was accumulated under the old weights.
     */
    @Synchronized
    fun loadWeights(weights: FloatArray) {
        SslaLiteVulkanNative.loadWeights(requireOpenHandle(), weights)
        pendingActiveCount = -1
        pendingEvents = false
    }

    /** Accumulated submit->fence wall time: the dispatch cost that is neither GPU nor marshalling. */
    val submitWaitNanos: Long
        @Synchronized get() = SslaLiteVulkanNative.submitWaitNanos(requireOpenHandle())

    val deviceDescription: String
        @Synchronized get() = SslaLiteVulkanNative.describe(requireOpenHandle())

    override val supportsDeferredExecution: Boolean get() = true

    /** Active count of the submitted-but-unharvested dispatch, or -1 when none. */
    private var pendingActiveCount: Int = -1

    @Synchronized
    override fun beginExecute(descriptor: SslaLiteDispatchDescriptor) {
        require(descriptor.activeCount <= maxActiveTiles) {
            "${descriptor.activeCount} active tiles exceed the fixed Vulkan budget $maxActiveTiles"
        }
        check(pendingActiveCount < 0) { "a dispatch is already in flight" }
        SslaLiteVulkanNative.submitDispatch(
            handle = requireOpenHandle(),
            tileIds = descriptor.activeTileIndices,
            features = descriptor.features,
            activeCount = descriptor.activeCount
        )
        pendingActiveCount = descriptor.activeCount
    }

    @Synchronized
    override fun finishExecute(): SslaLiteBackendResult {
        val activeCount = pendingActiveCount
        check(activeCount >= 0) { "no dispatch is in flight" }
        pendingActiveCount = -1
        // Allocate the owned output before native state can change. Once the await returns,
        // any Kotlin-side contract/allocation failure poisons the native engine so the same
        // scheduler seed can never be applied twice.
        val headOutputs = FloatArray(
            activeCount * SslaLiteBackendResult.HEAD_OUTPUT_COUNT
        )
        val handle = requireOpenHandle()
        var nativeCommitted = false
        try {
            val reportedGpuNanos = SslaLiteVulkanNative.awaitDispatch(
                handle = handle,
                output = headOutputs
            )
            nativeCommitted = activeCount > 0
            if (strictValidation) {
                check(headOutputs.all(Float::isFinite)) {
                    "Native backend produced a non-finite local head value"
                }
            }
            val gpuNanos = reportedGpuNanos.takeIf { it >= 0L }
            return SslaLiteBackendResult.success(
                backendName = name,
                activeTileCount = activeCount,
                headOutputs = headOutputs,
                gpuNanos = gpuNanos
            )
        } catch (failure: Throwable) {
            if (nativeCommitted) {
                try {
                    SslaLiteVulkanNative.poison(handle)
                } catch (_: Throwable) {
                    // Preserve the original post-commit failure. The benchmark stops on it;
                    // native dispatch itself poisons all failures after queue submission.
                }
            }
            throw failure
        }
    }

    /** Hard cap on GPU-visible active tiles; fused callers size their output arrays by this. */
    val maxActiveTileBudget: Int get() = maxActiveTiles

    /** Marks the in-flight dispatch as a fused-frontend one (raw events, GPU-side count). */
    private var pendingEvents: Boolean = false

    /** Tile geometry for the GPU frontend. Must be called once before beginExecuteEvents. */
    @Synchronized
    fun setFrontendGeometry(gridX: Int, tilePx: Int, sensorWidth: Int, sensorHeight: Int) {
        SslaLiteVulkanNative.setFrontendGeometry(
            requireOpenHandle(), gridX, tilePx, sensorWidth, sensorHeight
        )
    }

    /**
     * Fused-frontend submission: packed events go straight up; binning, the 3x3 merge,
     * feature construction, compaction and the layer/head passes all run on the GPU in one
     * command buffer. The layer arithmetic is the identical parity-locked pipeline the
     * descriptor path dispatches -- only who builds the descriptor changes.
     */
    @Synchronized
    fun beginExecuteEvents(xyp: IntArray, count: Int) {
        check(pendingActiveCount < 0) { "a dispatch is already in flight" }
        SslaLiteVulkanNative.submitEvents(requireOpenHandle(), xyp, count)
        pendingActiveCount = maxActiveTiles
        pendingEvents = true
    }

    /**
     * Completes a fused submission. [tileIdsOut] and [headOut] must be sized for
     * [maxActiveTileBudget] tiles; returns the GPU-determined active tile count, with
     * [statsOut] receiving [gpuNanos, hostBlockedNanos]. Post-commit Kotlin failures poison
     * the native engine, matching [finishExecute]'s no-replay contract.
     */
    @Synchronized
    fun finishExecuteEvents(tileIdsOut: IntArray, headOut: FloatArray, statsOut: LongArray): Int {
        check(pendingEvents) { "no fused dispatch is in flight" }
        pendingActiveCount = -1
        pendingEvents = false
        val handle = requireOpenHandle()
        var nativeCommitted = false
        try {
            val activeCount = SslaLiteVulkanNative.awaitEvents(
                handle, tileIdsOut, headOut, statsOut
            )
            check(activeCount >= 0) { "fused await failed without raising" }
            nativeCommitted = activeCount > 0
            if (strictValidation) {
                for (i in 0 until activeCount * SslaLiteBackendResult.HEAD_OUTPUT_COUNT) {
                    check(headOut[i].isFinite()) {
                        "Fused backend produced a non-finite local head value"
                    }
                }
            }
            return activeCount
        } catch (failure: Throwable) {
            if (nativeCommitted) {
                try {
                    SslaLiteVulkanNative.poison(handle)
                } catch (_: Throwable) {
                    // Preserve the original post-commit failure.
                }
            }
            throw failure
        }
    }

    /**
     * Relaxes the per-element upload/readback contract checks for throughput measurement.
     * Strict is the default; correctness tests must not relax it, and any run that does has
     * to say so. Relaxing changes nothing the shader computes -- it stops re-proving on every
     * dispatch what the scheduler establishes by construction on the way in.
     */
    @Synchronized
    fun setStrictValidation(strict: Boolean) {
        strictValidation = strict
        SslaLiteVulkanNative.setStrictValidation(requireOpenHandle(), strict)
    }

    /**
     * Spin on the fence for up to this long before blocking. A dispatch is a few hundred
     * microseconds of GPU work, so the sleep/wake round trip of a blocking wait costs more
     * than the job; zero restores the blocking path.
     */
    @Synchronized
    fun setSpinWaitBudgetNs(budgetNs: Long) {
        SslaLiteVulkanNative.setSpinWaitBudgetNs(requireOpenHandle(), budgetNs)
    }

    @Synchronized
    override fun execute(descriptor: SslaLiteDispatchDescriptor): SslaLiteBackendResult {
        beginExecute(descriptor)
        return finishExecute()
    }

    @Synchronized
    override fun reset() {
        pendingActiveCount = -1
        pendingEvents = false
        SslaLiteVulkanNative.reset(requireOpenHandle())
    }

    @Synchronized
    override fun close() {
        val handle = nativeHandle
        if (handle == 0L) return
        nativeHandle = 0L
        SslaLiteVulkanNative.destroy(handle)
    }

    private fun requireOpenHandle(): Long = nativeHandle.also {
        check(it != 0L) { "Vulkan SSLA-lite backend is closed" }
    }

    companion object {
        const val STATE_CHANNELS = 32
        const val LAYER_COUNT = 3
        const val DEFAULT_WEIGHT_SEED = 0x53534C41

    }
}

/** JNI surface kept as a narrow implementation detail so R8 cannot rename its symbols. */
@Keep
internal object SslaLiteVulkanNative {
    init {
        System.loadLibrary("ssla_lite")
    }

    external fun create(
        assetManager: AssetManager,
        tileCount: Int,
        maxActiveTiles: Int,
        stateChannels: Int,
        featureChannels: Int,
        layers: Int,
        weightSeed: Int
    ): Long

    external fun reset(handle: Long)

    external fun setStrictValidation(handle: Long, strict: Boolean)

    external fun submitWaitNanos(handle: Long): Long

    external fun setSpinWaitBudgetNs(handle: Long, budgetNs: Long)

    external fun weightCount(handle: Long): Int

    external fun loadWeights(handle: Long, weights: FloatArray)

    external fun submitDispatch(
        handle: Long,
        tileIds: IntArray,
        features: FloatArray,
        activeCount: Int
    )

    external fun awaitDispatch(handle: Long, output: FloatArray): Long

    external fun setFrontendGeometry(
        handle: Long,
        gridX: Int,
        tilePx: Int,
        width: Int,
        height: Int
    )

    external fun submitEvents(handle: Long, xyp: IntArray, count: Int)

    external fun awaitEvents(
        handle: Long,
        idsOut: IntArray,
        headOut: FloatArray,
        statsOut: LongArray
    ): Int

    external fun describe(handle: Long): String

    external fun poison(handle: Long)

    external fun destroy(handle: Long)
}
