package com.example.handyevent

import android.content.res.AssetManager
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/** Checkpoint tensors only. Returned arrays are borrowed and must remain immutable.
 * Bundle names retain the current weight-pack namespaces; no golden activations are read.
 */
internal interface DagrTensorSource {
    fun floats(bundle: String, name: String): FloatArray
    fun shape(bundle: String, name: String): IntArray
}

/** Frozen geometry of the shipped dagr_s_50 checkpoint and its precomputed block1 LUTs. */
internal data class DagrEventModelConfig(
    val width: Int = 320,
    val height: Int = 215,
    val radius: Int = 4,
    val queueDepth: Int = 128,
    val maxNeighbors: Int = 16,
    val kernelSize: Int = 5,
    val timeWindowUs: Int = 1_000_000,
    val deltaTus: Int = 10_000,
    val bnEps: Float = 1e-5f,
) {
    init {
        require(width == 320 && height == 215 && radius == 4 && queueDepth == 128 &&
            maxNeighbors == 16 && kernelSize == 5 && timeWindowUs == 1_000_000 &&
            deltaTus == 10_000 && bnEps == 1e-5f) { "This weight/LUT contract is frozen to dagr_s_50" }
    }
}

/** Actual output of a stage. Arrays are borrowed read-only during the observer callback.
 * edges is null only for block1, whose graph is still resident on the GPU; edgeCount=-1
 * then means unavailable, never zero. Pool counts are the device's runtime cluster sizes.
 */
internal data class DagrEventStageOutput(
    val stage: String,
    val values: FloatArray,
    val positions: FloatArray,
    val nodeCount: Int,
    val channels: Int,
    val edges: IntArray?,
    val edgeCount: Int,
    val clusterCounts: IntArray? = null,
)

internal data class DagrThreadPhase(val stage:String,val before:LongArray,val after:LongArray)

internal data class DagrEventTiming(
    val stage: String,
    val wallNs: Long,
    val engineWallNs: Long = 0,
    val prepareNs: Long = 0,
    val dispatchWallNs: Long = 0,
    val gpuNs: Long = 0,
    val readbackNs: Long = 0,
    val threadCpuNs: Long? = null,
    val poolProfile: LongArray? = null,
    val kernelProfile: LongArray? = null,
)

internal data class DagrEventResult(
    /** Raw event-contribution maps. Add aligned RGB head logits before decoding. */
    val heads: List<DagrHeadScale>,
    val timings: List<DagrEventTiming>,
    val wallNs: Long,
    val observerNs: Long,
    val poolNodeCounts: List<Int>,
    val poolEdgeCounts: List<Int>,
    val poolImageStats: DagrPoolImageStats? = null,
) {
    val gpuNs: Long get() = timings.sumOf { it.gpuNs }
}

/** Actual pool1 route for this result; absent when disabled or the event window is empty. */
internal data class DagrPoolImageStats(
    val tapsNs: Long, val activeHostWriteBytes: Long, val gpuUsed: Boolean,
    val fallbackReasonMask: Long, val cpuSampleNs: Long,
)

/**
 * Correctness-first event backbone and prediction heads with real supplied RGB features.
 * RGB features and event positions MUST already share the checkpoint's image plane and
 * time pairing. This class performs no calibration or cross-camera association.
 *
 * This object exclusively owns the process-wide DagrGraphNative instance until close().
 * Other direct users of that singleton must not create, configure or destroy it meanwhile.
 * run/close are serialized; multiple pipeline owners are rejected. The shared ORT RGB
 * session is owned separately by DagrRgbRunner.
 *
 * With residentStages, stage buffers/weights are configured only on first use or growth;
 * graph outputs still pass through the host. Without it each stage reconfigures the shared
 * slot. Stage wall includes host work and cache misses; native GPU timestamps do not.
 * Total wall also includes validation and observer callbacks, and excludes the RGB
 * inference that produced the supplied result.
 * Requires configurePool's independent pool input buffer for the 19 -> 80 channel boundary.
 */
internal class DagrEventPipeline(
    assets: AssetManager,
    private val source: DagrTensorSource,
    private val config: DagrEventModelConfig = DagrEventModelConfig(),
    private val reuseBuffers: Boolean = false,
    /**
     * Keep every stage's engine state (buffers, weights, LUTs, BN, pool layout) resident in
     * its own engine slot, sized with headroom above the first window that used it, and
     * skip configure/upload while a window fits. False = the pre-slot behaviour: one engine
     * slot reconfigured and re-uploaded for every stage of every window.
     */
    private val residentStages: Boolean = false,
    /** Reuse only transient CPU inputs consumed by the next synchronous JNI call.
     * Public stage/result arrays keep their existing ownership and exact lengths. */
    private val reuseHostScratch: Boolean = false,
    /** Keep each resident stage's descriptor sets bound to its own buffers. */
    private val residentDescriptors: Boolean = false,
    /** Experimental: one submission per head; intermediate values and FP32 arithmetic stay
     * unchanged. Observer callbacks and finite checks run in stage order after the head fence. */
    private val batchHeads: Boolean = false,
    /** Candidate: sample feature_1 into the resident pool input; guarded RTE GPU arithmetic,
     * or the original CPU loop when the device/input cannot preserve that arithmetic. */
    private val poolImageSampling: Boolean = false,
    /** Candidate: copy only active pool outputs through JNI, avoiding full scratch-array
     * input/output views. Arithmetic and every stage validation remain unchanged. */
    private val poolOutputRegions: Boolean = false,
    /** Candidate: reuse feature_0 samples at repeated quantized pixels within one window. */
    private val imageGridCache: Boolean = false,
    private val blockOutputRegions: Boolean = false,
    /** Keep block1 values in native memory until pool1; still one native mapped copy,
     * not a claim that the entire graph stays on GPU. */
    private val nativeBlockBridge: Boolean = false,
    private val nativeBlockInput: Boolean = false,
    /** Candidate: same deep-layer epilogue arithmetic, one lane per output channel. */
    private val deepPackedEpilogueLanes: Int = 0,
    private val detailedProfiling: Boolean = false,
) : AutoCloseable {
    companion object {
        private val ownerLock = Any()
        private var owner: DagrEventPipeline? = null
        private val poolMaxValues = floatArrayOf(0.0625f, 0.1f, 0.2f, 0.4f)
        private val featureShapes = listOf(108 to 160, 54 to 80, 27 to 40, 14 to 20, 7 to 10)
    }

    // Private to one graph lifetime. Feature-only copies share read-only topology.
    // New pooled graphs receive new witnesses; no cross-run or RGB-epoch reuse.
    private class GraphValidationWitness {
        var positions: FloatArray? = null
        var edges: IntArray? = null
        var nodes: Int = -1
        var edgeCount: Int = -1
    }
    var interframeTopologyWitness: Boolean = false
    var interframeSkippedPositionElements: Long = 0; private set
    var interframeSkippedEdgeElements: Long = 0; private set

    private data class Graph(
        val x: FloatArray, val pos: FloatArray, val n: Int, val channels: Int,
        val edges: IntArray?, val edgeCount: Int,
        // Feature-only copy() retains the same immutable topology and its integer metadata.
        val degreeCache: DagrGraphDegreeCache = DagrGraphDegreeCache(),
        val validation: GraphValidationWitness = GraphValidationWitness(),
        val residentBlock1: Boolean = false,
    )

    private class VoxelLayout(val size: FloatArray) {
        val strides = IntArray(4)
        val capacity: Int
        init {
            val end = floatArrayOf(0.9999999f, 0.9999999f, 0.9999999f, 0f)
            val dimensions = IntArray(4) { floor((end[it] / size[it]).toDouble()).toInt() + 1 }
            strides[0] = 1
            for (d in 1..3) strides[d] = Math.multiplyExact(strides[d - 1], dimensions[d - 1])
            var bound = 1L
            for (d in 0..3) bound += floor((1f / size[d]).toDouble()).toLong() * strides[d]
            capacity = Math.toIntExact(bound)
        }
    }

    /** Engine slot bookkeeping for [residentStages]; capacities are what the engine holds. */
    private class Slot(val id: Int) {
        var maxNodes = 0; var maxNeighbors = 0; var inChannels = 0; var outChannels = 0
        var prepared = false            // weights/LUT/params uploaded for the current dimensions
        var poolClusters = 0; var poolChannels = 0; var poolEdges = 0; var poolVoxels = 0
        var poolConfigured = false
        var poolImageConfigured = false
        var poolX = FloatArray(0); var poolPos = FloatArray(0); var poolEdgeOut = IntArray(0)
        var poolAttr = FloatArray(0); var poolCounts = IntArray(0); var batchZeros = IntArray(0)
    }
    private val slots = HashMap<String, Slot>()
    private fun slot(name: String): Slot = if (residentStages) slots.getOrPut(name) { Slot(slots.size) }
        else slots.getOrPut("shared") { Slot(0) }
    private fun headroom(value: Int, cap: Int, factor: Int): Int =
        min(cap, max(value + value / factor, value + 16))

    /**
     * Selects the stage's slot and returns true when the caller must (re)upload weights and
     * parameters: first use, a bigger window than the slot's capacity, or non-resident mode.
     */
    private fun ensureConfigured(s: Slot, nodes: Int, neighbors: Int, queueDepth: Int,
                                 cin: Int, cout: Int, nodeCap: Int, factor: Int,
                                 preserveNeighborLimit: Boolean = false): Boolean {
        native(DagrGraphNative.selectSlot(s.id), "select slot ${s.id}")
        if (residentStages && s.prepared && nodes <= s.maxNodes && neighbors <= s.maxNeighbors &&
            cin == s.inChannels && cout == s.outChannels) return false
        val capNodes = if (residentStages) headroom(nodes, nodeCap, factor) else nodes
        // The online graph uses maxNeighbors as a semantic truncation limit.
        // Only imported deep graphs may grow their storage degree independently.
        val capNeighbors = if (residentStages && !preserveNeighborLimit)
            headroom(neighbors, Int.MAX_VALUE, factor) else neighbors
        native(DagrGraphNative.configure(capNodes, capNeighbors, queueDepth, config.height, config.width,
            cin, cout, config.kernelSize), "configure slot ${s.id}")
        s.maxNodes = capNodes; s.maxNeighbors = capNeighbors; s.inChannels = cin; s.outChannels = cout
        s.prepared = false; s.poolConfigured = false; s.poolImageConfigured = false
        return true
    }

    private val weights = HashMap<String, FloatArray>()
    private val hostFloats = HashMap<String, FloatArray>()
    private var hostPositions = IntArray(0)
    private var directBlockInput: java.nio.ByteBuffer? = null
    private var directBlockPositions: java.nio.ByteBuffer? = null
    private var directBlockTaps: java.nio.ByteBuffer? = null
    private var currentBlock1GpuPreparation = false
    internal var block1GpuPrepareRequests = 0L; private set
    internal var block1GpuPrepareFallbacks = 0L; private set
    internal var block1GpuPrepareLastMask = 0; private set
    internal val directBlockBytes: Long get() = (directBlockInput?.capacity()?.toLong() ?: 0L) +
        (directBlockPositions?.capacity()?.toLong() ?: 0L) + (directBlockTaps?.capacity()?.toLong() ?: 0L)
    internal var hostScratchGrowths = 0L
        private set
    internal val hostScratchBytes: Long get() =
        4L * (hostFloats.values.sumOf { it.size.toLong() } + hostPositions.size)

    private fun scratchFloats(name: String, required: Int, limit: Int): FloatArray {
        if (!reuseHostScratch) return FloatArray(required)
        require(required in 0..limit) { "Host scratch exceeds the admitted window capacity" }
        val old = hostFloats[name]
        if (old != null && old.size >= required) return old
        val fresh = FloatArray(headroom(required, limit, 4))
        hostFloats[name] = fresh
        hostScratchGrowths++
        return fresh
    }

    private fun scratchPositions(required: Int): IntArray {
        if (!reuseHostScratch) return IntArray(required)
        require(required in 0..450_000)
        if (hostPositions.size < required) {
            hostPositions = IntArray(headroom(required, 450_000, 4))
            hostScratchGrowths++
        }
        return hostPositions
    }
    private var closed = false
    private var running = false
    private var currentTimings = mutableListOf<DagrEventTiming>()
    private var currentObserver: ((DagrEventStageOutput) -> Unit)? = null
    private var observerNs = 0L

    init {
        require(!batchHeads || residentStages) { "Batched heads require resident stage slots" }
        require(!residentDescriptors || residentStages) { "Resident descriptors require resident stage slots" }
        synchronized(ownerLock) {
            check(owner == null) { "Another DAGr event pipeline owns the native engine" }
            native(DagrGraphNative.create(assets), "create")
            owner = this
            try {
                native(DagrGraphNative.setMemoryMode(0), "setMemoryMode(0)")
                native(DagrGraphNative.setBufferReuse(reuseBuffers), "setBufferReuse")
                if (residentDescriptors || batchHeads)
                    native(DagrGraphNative.setResidentDescriptors(true), "descriptor residency")
            } catch (failure: Throwable) {
                DagrGraphNative.destroy()
                owner = null
                throw failure
            }
        }
    }

    /** Positions are (x/320,y/215,t/1e6), in event insertion order; polarity is -1 or +1.
     * An empty event window yields zero event maps, so aligned fusion reduces to RGB alone.
     */
    @Synchronized
    fun run(
        normalizedEventPos: FloatArray,
        polarity: FloatArray,
        rgb: DagrRgbResult,
        batchHeadMode: Boolean = batchHeads,
        poolImageMode: Boolean = poolImageSampling,
        poolOutputRegionMode: Boolean = poolOutputRegions,
        imageGridCacheMode: Boolean = imageGridCache,
        blockOutputRegionMode: Boolean = blockOutputRegions,
        nativeBlockBridgeMode: Boolean = nativeBlockBridge,
        nativeBlockInputMode: Boolean = nativeBlockInput,
        residentPoolOutputRegionMode: Boolean = poolOutputRegionMode,
        deepPackedEpilogueMode: Int = deepPackedEpilogueLanes,
        detailedProfilingMode: Boolean = detailedProfiling,
        fusedBlock1PrepareMode: Boolean = false,
        fusedPoolTapPrepareMode: Boolean = false,
        detailedKernelProfilingMode: Boolean = false,
        graphFixedSpiralMode: Boolean = false,
        block1Conv1LanesMode: Int = 0,
        block1Conv2LanesMode: Int = 0,
        vectorizedBlockValidationMode: Boolean = false,
        vectorizedPoolEventValidationMode: Boolean = false,
        block1StaticChannelsMode: Boolean = false,
        poolTapCacheMode: Boolean = false,
        layer2ShaderMode: Int = 0,
        residentPoolEventsMode: Boolean = false,
        validatedPoolHandoffMode: Boolean = false,
        nativeEventValidationMode: Boolean = false,
        poolTapVectorizedMode: Boolean = false,
        specializedBlock1PrepareMode: Boolean = false,
        poolArithmeticVectorizedMode: Boolean = false,
        deepPoolImageMode: Boolean = false,
        block1PixelCacheMode: Boolean = false,
        block1GpuPrepareMode: Boolean = false,
        poolPrepareAheadMode: Int = 0,
        observer: ((DagrEventStageOutput) -> Unit)? = null,
    ): DagrEventResult {
        check(!closed) { "DAGr event pipeline is closed" }
        check(!running) { "Reentrant DAGr event inference is not supported" }
        require(!nativeBlockBridgeMode || poolImageMode) { "Native block handoff requires pool1 image sampling" }
        require(!nativeBlockInputMode || !imageGridCacheMode) { "Direct preparation and grid cache are separate candidates" }
        require(!specializedBlock1PrepareMode || (nativeBlockInputMode && !fusedBlock1PrepareMode))
        require(!block1PixelCacheMode || (nativeBlockInputMode && !fusedBlock1PrepareMode && !specializedBlock1PrepareMode))
        require(!block1GpuPrepareMode || (nativeBlockInputMode && !fusedBlock1PrepareMode && !specializedBlock1PrepareMode && !block1PixelCacheMode))
        currentBlock1GpuPreparation = block1GpuPrepareMode
        DagrGraphNative.setPoolImagePrefix(interframePoolImagePrefixReuse)
        DagrGraphNative.setVerifiedPrefixWork(interframeVerifiedPrefixWork)
        require(!fusedBlock1PrepareMode || nativeBlockInputMode) { "Fused block1 preparation requires direct input" }
        require(!fusedPoolTapPrepareMode || poolImageMode) { "Fused tap preparation requires pool image sampling" }
        require(block1Conv1LanesMode == 0 || block1Conv1LanesMode == 64)
        require(block1Conv2LanesMode == 0 || block1Conv2LanesMode == 64)
        require(!batchHeadMode || residentStages) { "Batched heads require resident stage slots" }
        if (batchHeadMode) native(DagrGraphNative.setResidentDescriptors(true), "head descriptor residency")
        require(deepPackedEpilogueMode in listOf(0, 64, 128))
        native(DagrGraphNative.setDeepPackedEpilogue(deepPackedEpilogueMode), "deep epilogue lane mapping")
        native(DagrGraphNative.setDetailedPoolProfiling(detailedProfilingMode), "pool profiling mode")
        native(DagrGraphNative.setFusedPoolTapPrepare(fusedPoolTapPrepareMode), "pool tap preparation mode")
        native(DagrGraphNative.setDetailedKernelProfiling(detailedKernelProfilingMode), "kernel profiling mode")
        native(DagrGraphNative.setBlock1GpuCandidates(graphFixedSpiralMode, block1Conv1LanesMode,
            block1Conv2LanesMode), "block1 GPU scheduling candidates")
        native(DagrGraphNative.setBlockOutputFiniteCheckMode(vectorizedBlockValidationMode), "block1 output validation mode")
        native(DagrGraphNative.setPoolEventFiniteCheckMode(vectorizedPoolEventValidationMode), "pool1 event validation mode")
        native(DagrGraphNative.setBlock1StaticChannels(block1StaticChannelsMode), "block1 static channel shapes")
        native(DagrGraphNative.setFollowThroughCandidates(poolTapCacheMode, layer2ShaderMode), "pool and layer2 candidates")
        native(DagrGraphNative.setResidentPoolEvents(residentPoolEventsMode), "resident pool event input")
        native(DagrGraphNative.setValidatedPoolHandoff(validatedPoolHandoffMode), "validated pool handoff")
        require(!poolTapVectorizedMode || (!poolTapCacheMode && !fusedPoolTapPrepareMode))
        native(DagrGraphNative.setVectorizedPoolTaps(poolTapVectorizedMode), "pool vector taps")
        require(!poolArithmeticVectorizedMode || !fusedPoolTapPrepareMode)
        native(DagrGraphNative.setVectorizedPoolArithmetic(poolArithmeticVectorizedMode), "pool vector arithmetic guard")
        require(poolPrepareAheadMode in 0..2)
        require(poolPrepareAheadMode == 0 || (nativeBlockInputMode && nativeBlockBridgeMode && poolImageMode && residentStages))
        native(DagrGraphNative.setPoolPrepareAheadMode(poolPrepareAheadMode), "pool preparation schedule")
        currentDetailedProfiling = detailedProfilingMode
        currentDetailedKernelProfiling = detailedKernelProfilingMode
        resetLayerPruning("$layer2ShaderMode/$deepPackedEpilogueMode")
        native(DagrGraphNative.setOnlineRowIncremental(interframeOnlineRows,!interframePrefixReuse),"online row incremental mode")
        native(DagrGraphNative.setPoolMaxIncremental(interframePoolMaxIncremental,!interframePrefixReuse),"pool max incremental mode")
        if(!interframeNativeInputCache || !(interframePrefixReuse || interframeInputPrefixReuse) || !nativeBlockInputMode ||
            fusedBlock1PrepareMode || specializedBlock1PrepareMode || block1PixelCacheMode || block1GpuPrepareMode)
            if(interframeRetainNativeCapacity) DagrImageNative.invalidateBlock1NativeInputCacheRetainingCapacity()
            else DagrImageNative.clearBlock1NativeInputCache()
        val start = System.nanoTime()
        currentTimings = mutableListOf()
        interframeNativeTailCalls=0;interframeNativeTailFallbacks=0;interframeNativeTailPrunedLayers=0
        interframeSkippedPositionElements=0;interframeSkippedEdgeElements=0
        threadPhases.clear()
        val n = phase("event_input_validation") {
            DagrEventInputValidation.validate(normalizedEventPos,polarity,nativeEventValidationMode)
        }
        phase("rgb_feature_validation") { validateFeatures(rgb.features) }
        currentObserver = observer
        observerNs = 0L
        running = true
        try {
            if (n == 0) return DagrEventResult(zeroHeads(), emptyList(), System.nanoTime() - start,
                0, emptyList(), emptyList())

            var graph = runBlock1(normalizedEventPos, polarity, rgb.features[0], imageGridCacheMode,
                blockOutputRegionMode, nativeBlockBridgeMode && poolImageMode, nativeBlockInputMode, fusedBlock1PrepareMode, specializedBlock1PrepareMode, block1PixelCacheMode,
                if(poolPrepareAheadMode>0) rgb.features[1] else null)
            emit("block1", graph)
            val poolNodes = ArrayList<Int>(4)
            val poolEdges = ArrayList<Int>(4)
            graph = if (poolImageMode) runPool(1, graph, slot("block1"), rgb.features[1],
                if (nativeBlockBridgeMode) residentPoolOutputRegionMode else poolOutputRegionMode) else {
                runPool(1, appendImage(graph, rgb.features[1], "image_sample1"), slot("block1"), outputRegions = poolOutputRegionMode)
            }
            val imageStats = if (poolImageMode) DagrGraphNative.poolImageStats().let {
                check(it.size >= 5 && it[2] in 0L..1L && it[3] >= 0L) { "Invalid pool image statistics" }
                DagrPoolImageStats(it[0], it[1], it[2] == 1L, it[3], it[4])
            } else null
            poolNodes.add(graph.n); poolEdges.add(graph.edgeCount)
            tryNativeTail(graph,rgb,poolNodes,poolEdges)?.let {heads ->
                return DagrEventResult(heads,currentTimings.toList(),System.nanoTime()-start,
                    observerNs,poolNodes,poolEdges,imageStats)
            }
            val headInputs = HashMap<Int, Graph>()
            for (layer in 2..5) {
                graph = runLayer("layer$layer", appendCoordinates(graph), poolMaxValues[layer - 2])
                emit("layer$layer", graph)
                if (layer >= 4) headInputs[layer - 3] = graph
                if (layer < 5) {
                    graph = if (deepPoolImageMode) {
                        runPool(layer, graph, slot("layer$layer"), rgb.features[layer], outputRegions = poolOutputRegionMode)
                    } else {
                        runPool(layer, appendImage(graph, rgb.features[layer], "image_sample$layer"),
                            slot("layer$layer"), outputRegions = poolOutputRegionMode)
                    }
                    poolNodes.add(graph.n); poolEdges.add(graph.edgeCount)
                }
            }
            val heads = (1..2).map { runHead(it, headInputs.getValue(it), batchHeadMode) }
            return DagrEventResult(heads, currentTimings.toList(), System.nanoTime() - start,
                observerNs, poolNodes, poolEdges, imageStats)
        } catch(failure:Throwable) {
            layerStates.clear()
            throw failure
        } finally {
            DagrGraphNative.setPoolPrepareAheadMode(0)
            currentObserver = null
            running = false
        }
    }

    var interframePoolImagePrefixReuse: Boolean = false
    var interframeRetainNativeCapacity: Boolean = false
    var interframeInputPrefixReuse: Boolean = false
    var interframePrefixReuse: Boolean = false

    var interframeHostPrefixReuse: Boolean = false
    var interframeNativeInputCache: Boolean = false
    var interframePreparedNodes: Int = 0; private set
    private var prefixHostPos = FloatArray(0)
    private var prefixHostFeature = FloatArray(0)
    private var prefixHostPacked = FloatArray(0)
    private var prefixHostIntegers = IntArray(0)
    private var prefixHostNodes = 0
    private var prefixDirectPacked: java.nio.ByteBuffer? = null
    private var prefixDirectPositions: java.nio.ByteBuffer? = null
    private var prefixDirectFeature = FloatArray(0)
    private var prefixDirectPos = FloatArray(0)
    private var prefixDirectPol = FloatArray(0)

    private fun runBlock1(pos: FloatArray, polarity: FloatArray, feature: DagrFeatureMap, cacheGrid: Boolean, outputRegions: Boolean, bridge: Boolean, directInput: Boolean, fusedPrepare: Boolean, specializedPrepare: Boolean, pixelCache: Boolean, nextFeature: DagrFeatureMap?): Graph {
        val n = polarity.size
        val input: FloatArray
        val posInt: IntArray
        var gpuPrepared = false
        if (directInput) {
            input = FloatArray(0); posInt = IntArray(0)
            phase("block1_native_prepare") {
                if ((directBlockInput?.capacity() ?: 0) < n * 19 * 4) {
                    val nodes = headroom(n, 150_000, 4)
                    directBlockInput = java.nio.ByteBuffer.allocateDirect(nodes * 19 * 4).order(java.nio.ByteOrder.nativeOrder())
                    directBlockPositions = java.nio.ByteBuffer.allocateDirect(nodes * 3 * 4).order(java.nio.ByteOrder.nativeOrder())
                }
                if (currentBlock1GpuPreparation) {
                    block1GpuPrepareRequests++
                    if ((directBlockTaps?.capacity() ?: 0) < n * 32) {
                        directBlockTaps = java.nio.ByteBuffer.allocateDirect(headroom(n, 150_000, 4) * 32).order(java.nio.ByteOrder.nativeOrder())
                    }
                    block1GpuPrepareLastMask = if (DagrGraphNative.block1ImageGpuAvailable())
                        DagrImageNative.prepareBlock1GpuTaps(feature.values, pos, polarity, directBlockPositions!!, directBlockTaps!!) else 1
                    gpuPrepared = block1GpuPrepareLastMask == 0
                    if (!gpuPrepared) block1GpuPrepareFallbacks++
                }
                val samePrefixBuffers=prefixDirectPacked === directBlockInput && prefixDirectPositions === directBlockPositions
                // A failed preparation may partially write the direct outputs. Invalidate
                // before entering native code, and only commit cache ownership on success.
                prefixDirectPacked=null;prefixDirectPositions=null
                var saved=0
                if (!gpuPrepared) {
                    if(interframeNativeInputCache && !fusedPrepare && !specializedPrepare && !pixelCache) {
                        saved=DagrImageNative.prepareBlock1CachedDirectNative(feature.values,pos,polarity,
                            directBlockInput!!,directBlockPositions!!,interframeHostPrefixReuse && (interframePrefixReuse || interframeInputPrefixReuse))
                    } else if (interframeHostPrefixReuse && interframePrefixReuse &&
                            !fusedPrepare && !specializedPrepare && !pixelCache &&
                            samePrefixBuffers) {
                        saved=DagrImageNative.prepareBlock1PrefixDirectNative(feature.values,pos,polarity,
                            directBlockInput!!,directBlockPositions!!,prefixDirectFeature,prefixDirectPos,prefixDirectPol)
                    } else DagrImageNative.prepareBlock1Direct(feature.values,pos,polarity,
                        directBlockInput!!,directBlockPositions!!,fusedPrepare,specializedPrepare,pixelCache)
                }
                interframePreparedNodes=n-saved
                if (interframeHostPrefixReuse && !interframeNativeInputCache && !gpuPrepared && !fusedPrepare && !specializedPrepare && !pixelCache) {
                    prefixDirectFeature=feature.values.copyOf();prefixDirectPos=pos.copyOf();prefixDirectPol=polarity.copyOf()
                    prefixDirectPacked=directBlockInput;prefixDirectPositions=directBlockPositions
                } else { prefixDirectPacked=null;prefixDirectPositions=null }

            }
        } else {
            input = phase("block1_pack_alloc") { scratchFloats("pack", Math.multiplyExact(n, 19), 150_000 * 19) }
            posInt = scratchPositions(pos.size)
            var saved = 0
            if (interframeHostPrefixReuse && interframePrefixReuse && prefixHostNodes in 1..n &&
                    java.util.Arrays.equals(prefixHostFeature, feature.values)) {
                var equal = true
                for (i in 0 until prefixHostNodes) {
                    if (prefixHostPacked[19*i].toRawBits() != polarity[i].toRawBits() ||
                        (0..2).any { c -> prefixHostPos[3*i+c].toRawBits() != pos[3*i+c].toRawBits() }) {
                        equal = false; break
                    }
                }
                if (equal) saved = prefixHostNodes
            }
            if (saved > 0) {
                if (input !== prefixHostPacked) prefixHostPacked.copyInto(input,0,0,saved*19)
                if (posInt !== prefixHostIntegers) prefixHostIntegers.copyInto(posInt,0,0,saved*3)
            }
            interframePreparedNodes = n-saved
            phase("image_sample0") {
                if (saved == 0) {
                    if (cacheGrid) DagrImageNative.sampleAlignedIntoGridCached(feature.values,feature.channels,
                        feature.height,feature.width,pos,config.height,config.width,input,19,1)
                    else sampleInto(feature,pos,null,0,input,19,1)
                } else if (saved < n) {
                    val newPos=pos.copyOfRange(saved*3,n*3)
                    val packed=FloatArray((n-saved)*19)
                    sampleInto(feature,newPos,null,0,packed,19,1)
                    packed.copyInto(input,saved*19)
                }
            }
            phase("block1_pack") {
                for (i in saved until n) {
                    input[19*i]=polarity[i];input[19*i+17]=pos[3*i];input[19*i+18]=pos[3*i+1]
                    posInt[3*i]=(pos[3*i]*config.width+1e-3f).toInt()
                    posInt[3*i+1]=(pos[3*i+1]*config.height+1e-3f).toInt()
                    posInt[3*i+2]=(pos[3*i+2]*config.timeWindowUs+1e-3f).toInt()
                    require(posInt[3*i] in 0 until config.width && posInt[3*i+1] in 0 until config.height)
                }
            }
            if (interframeHostPrefixReuse) {
                prefixHostPos=pos.copyOf();prefixHostFeature=feature.values.copyOf()
                prefixHostPacked=input;prefixHostIntegers=posInt;prefixHostNodes=n
            } else prefixHostNodes=0
        }
        return phase("block1", DagrGraphNative.TIMING_BLOCK) {
            val s = slot("block1")
            if (ensureConfigured(s, n, config.maxNeighbors, config.queueDepth, 19, 16, 150_000, 4, preserveNeighborLimit = true)) {
                native(DagrGraphNative.uploadWeights(tensor("golden_block1", "W_spline", 25, 19, 16),
                    tensor("golden_block1", "W_root", 16, 19)), "upload block1 weights")
                native(DagrGraphNative.uploadOffsetLut(tensor("lut_layer1", "LUT_layer1", 81, 19, 16), config.radius), "upload block1 LUT")
                native(DagrGraphNative.uploadBlock1Params(
                    tensor("block1_params", "LUT_conv2", 81, 16, 16), tensor("block1_params", "R_conv2", 16, 16),
                    tensor("block1_params", "W_skip_lin", 16, 19), tensor("block1_params", "BN1", 4, 16),
                    tensor("block1_params", "BN2", 4, 16), tensor("block1_params", "BN_skip", 4, 16),
                    config.radius, 16, 16, config.bnEps), "upload block1 parameters")
                s.prepared = true
            }
            DagrGraphNative.setBlock1Prefix(interframePrefixReuse)
            if(nextFeature != null) native(DagrGraphNative.armPoolPrepareAhead(nextFeature.values,pos,n,
                nextFeature.channels,nextFeature.height,nextFeature.width), "snapshot pool preparation inputs")
            val out = if (bridge && currentObserver == null) FloatArray(0) else FloatArray(Math.multiplyExact(n, 16))
            val ok = if (gpuPrepared) DagrGraphNative.runBlock1ImageGpu(directBlockPositions!!, directBlockTaps!!,
                feature.values, pos, polarity, n, if (bridge) null else out, bridge)
            else if (directInput) DagrGraphNative.runBlock1Direct(directBlockPositions!!, directBlockInput!!, pos, n,
                if (bridge) null else out, bridge)
            else if (bridge) DagrGraphNative.runBlock1Resident(posInt, input, pos, n, config.radius,
                config.deltaTus, config.width.toFloat(), config.height.toFloat(), config.radius, 128, true)
            else if (outputRegions) DagrGraphNative.runBlock1OutputRegions(posInt, input, pos, n, config.radius,
                config.deltaTus, config.width.toFloat(), config.height.toFloat(), config.radius, out, 128, true)
            else DagrGraphNative.runBlock1(posInt, input, pos, n, config.radius, config.deltaTus,
                config.width.toFloat(), config.height.toFloat(), config.radius, out, 128, true)
            native(ok, "fused block1")
            if (bridge && out.isNotEmpty()) native(DagrGraphNative.copyResidentBlock1(n, out), "observe resident block1")
            checked(Graph(out, pos, n, 16, null, -1, residentBlock1 = bridge))
        }
    }

    /** Exact whole-layer no-change pruning. This is not per-message incremental execution. */
    var interframeLayerPruning: Boolean = false
    var interframeNativeEquality: Boolean = false
    var interframeThreadDiagnostics: Boolean = false
    private val threadPhases=ArrayList<DagrThreadPhase>()
    val interframeThreadPhases: List<DagrThreadPhase> get()=threadPhases.toList()
    var interframeNativeEqualityCalls: Int = 0; private set
    var interframeOnlineRows: Boolean = false
    var interframePoolMaxIncremental: Boolean = false
    var interframePrunedLayers: Int = 0; private set
    var interframePrunedRows: Int = 0; private set
    private data class LayerState(val x:FloatArray,val pos:FloatArray,val edges:IntArray,
        val nodes:Int,val channels:Int,val maxBits:Int,val out:FloatArray)
    private val layerStates=HashMap<String,LayerState>()
    private var layerPruningProfile=""
    private fun resetLayerPruning(profile:String) {
        interframePrunedLayers=0;interframePrunedRows=0;interframeNativeEqualityCalls=0
        if(!interframeLayerPruning || !interframePrefixReuse || profile!=layerPruningProfile)layerStates.clear()
        layerPruningProfile=profile
    }
    private fun rawEqual(a:FloatArray,b:FloatArray):Boolean {
        if(interframeNativeEquality) {interframeNativeEqualityCalls++;return DagrImageNative.rawFloatArraysEqual(a,b)}
        return a.size==b.size && a.indices.all { a[it].toRawBits()==b[it].toRawBits() }
    }

    var ownedSpatialStats=LongArray(0);private set
    var ownedSpatialOptimize=false
    var residentPipelineMode=0
    var residentPipelineStats=LongArray(0);private set
    internal fun runOwnedSpatial(handle:Long):DagrEventResult {
        check(!closed && !running);require(residentPipelineMode in 0..1);running=true
        residentPipelineStats=LongArray(16).also{it[0]=1}
        val begin=System.nanoTime()
        try {
            val n=DagrSpatialNative.stats(handle)[0].toInt()
            if(n==0){ownedSpatialStats=LongArray(29);return DagrEventResult(zeroHeads(),emptyList(),System.nanoTime()-begin,0,emptyList(),emptyList())}
            val names=(2..5).map{"layer$it"}+(1..2).flatMap{k->listOf("stem$k","cls_conv$k","reg_conv$k","cls_pred$k","reg_pred$k","obj_pred$k")}
            check(slots["block1"]?.poolImageConfigured==true && names.all{slots[it]?.prepared==true}) {"Owned network requires warmed model slots"}
            layerStates.clear()
            val layout=VoxelLayout(floatArrayOf(1f/56,1f/40,1f,1f))
            val ints=layout.strides+intArrayOf(layout.capacity,0)+nativeTailPoolInts
            val floats=floatArrayOf(1f/56,1f/40,1f,1f,1f/config.width,1f/config.height,poolMaxValues[0])+nativeTailPoolFloats
            val bias=(1..2).flatMap{k->listOf("cls_pred$k" to 2,"reg_pred$k" to 4,"obj_pred$k" to 1)}
                .flatMap{(name,c)->tensor("golden_head","P_head_${name}_bias",c).toList()}.toFloatArray()
            val out=arrayOf(FloatArray(280),FloatArray(560),FloatArray(140),FloatArray(70),FloatArray(140),FloatArray(35))
            ownedSpatialStats=if(residentPipelineMode==1) DagrGraphNative.runResidentSpatialNetwork(handle,slots.getValue("block1").id,names.map{slots.getValue(it).id}.toIntArray(),
                ints,floats,bias,out[0],out[1],out[2],out[3],out[4],out[5],residentPipelineStats)
            else DagrGraphNative.runSpatialNetwork(handle,slots.getValue("block1").id,names.map{slots.getValue(it).id}.toIntArray(),
                ints,floats,bias,out[0],out[1],out[2],out[3],out[4],out[5],ownedSpatialOptimize)
            val wall=System.nanoTime()-begin;val s=ownedSpatialStats
            return DagrEventResult(listOf(DagrHeadScale(10,14,22,2,out[0],out[1],out[2]),DagrHeadScale(5,7,43,2,out[3],out[4],out[5])),
                listOf(DagrEventTiming("owned_network",wall,gpuNs=s[0])),wall,0,(6..9).map{s[it].toInt()},(10..13).map{s[it].toInt()})
        } finally {running=false}
    }

    var interframeNativeTail: Boolean = false
    var interframeVerifiedPrefixWork: Boolean = false
    var interframeNativeTailCalls: Int = 0; private set
    var interframeNativeTailFallbacks: Int = 0; private set
    var interframeNativeTailPrunedLayers: Int = 0; private set
    private val nativeTailPoolInts by lazy {
        IntArray(18).also {out->for(k in 2..4) {
            val d=1 shl(k-1);val layout=VoxelLayout(floatArrayOf(d/56f,d/40f,1f,1f));val j=(k-2)*6
            for(c in 0..3)out[j+c]=layout.strides[c]
            out[j+4]=layout.capacity;out[j+5]=if(k==4)1 else 0
        }}
    }
    private val nativeTailPoolFloats by lazy {
        FloatArray(21).also {out->for(k in 2..4) {
            val d=1 shl(k-1);val j=(k-2)*7
            out[j]=d/56f;out[j+1]=d/40f;out[j+2]=1f;out[j+3]=1f
            out[j+4]=1f/config.width;out[j+5]=1f/config.height;out[j+6]=poolMaxValues[k-1]
        }}
    }
    private fun tryNativeTail(input:Graph,rgb:DagrRgbResult,poolNodes:MutableList<Int>,poolEdges:MutableList<Int>):List<DagrHeadScale>? {
        if(!interframeNativeTail || currentObserver!=null || !residentStages)return null
        val names=(2..5).map{"layer$it"}+(1..2).flatMap{k->listOf("stem$k","cls_conv$k","reg_conv$k","cls_pred$k","reg_pred$k","obj_pred$k")}
        val ready=names.all{slots[it]?.prepared==true} && (2..4).all{slots["layer$it"]?.poolConfigured==true}
        if(!ready) {interframeNativeTailFallbacks++;return null}
        layerStates.clear() // no stale Kotlin pruning output survives a native-only update
        val ids=names.map{slots.getValue(it).id}.toIntArray()
        val bias=(1..2).flatMap{k->listOf("cls_pred$k" to 2,"reg_pred$k" to 4,"obj_pred$k" to 1)}
            .flatMap{(name,c)->tensor("golden_head","P_head_${name}_bias",c).toList()}.toFloatArray()
        val outputs=arrayOf(FloatArray(280),FloatArray(560),FloatArray(140),FloatArray(70),FloatArray(140),FloatArray(35))
        val stats=LongArray(12)
        val status=phase("native_tail") {DagrGraphNative.runNativeTail(ids,input.x,input.pos,requireNotNull(input.edges),
            input.n,input.channels,input.edgeCount,interframePrefixReuse && interframeLayerPruning,
            rgb.features[2].values,rgb.features[3].values,rgb.features[4].values,
            nativeTailPoolInts,nativeTailPoolFloats,bias,outputs[0],outputs[1],outputs[2],outputs[3],outputs[4],outputs[5],stats)}
        currentTimings[currentTimings.lastIndex]=currentTimings.last().copy(gpuNs=stats[0])
        if(status==1){interframeNativeTailFallbacks++;return null}
        check(status==0){"native tail failed: ${DagrGraphNative.lastError()}"}
        interframeNativeTailCalls++
        interframeNativeTailPrunedLayers=stats[10].toInt()
        for(j in 0..2){poolNodes.add(Math.toIntExact(stats[2+j]));poolEdges.add(Math.toIntExact(stats[5+j]))}
        return listOf(DagrHeadScale(10,14,22,2,outputs[0],outputs[1],outputs[2]),
            DagrHeadScale(5,7,43,2,outputs[3],outputs[4],outputs[5]))
    }

    private fun runLayer(name:String,input:Graph,maxValue:Float):Graph {
        if(!interframeLayerPruning || !residentStages)return runLayerFull(name,input,maxValue)
        val before=layerStates.remove(name) // no stale state survives a failed call
        val same=phase("${name}_change_check") {
            before!=null && before.nodes==input.n && before.channels==input.channels &&
                before.maxBits==maxValue.toRawBits() && before.edges.contentEquals(requireNotNull(input.edges)) &&
                rawEqual(before.x,input.x) && (0 until input.n).all { i ->
                    // Spline basis has exactly two dimensions. Do NOT reuse old times in
                    // the returned graph: later pooling must still see current positions.
                    before.pos[3*i].toRawBits()==input.pos[3*i].toRawBits() &&
                    before.pos[3*i+1].toRawBits()==input.pos[3*i+1].toRawBits()
                }
        }
        if(same) {
            val result=phase("${name}_pruned") {
                val s=slot(name)
                check(s.prepared && s.inChannels==input.channels && s.maxNodes>=input.n)
                native(DagrGraphNative.selectSlot(s.id),"select pruned $name")
                // Downstream pooling consumes the resident adjacency of this slot.
                native(DagrGraphNative.uploadGraph(requireNotNull(input.edges),input.edgeCount,input.n),"pruned $name graph")
                checked(input.copy(x=before!!.out.copyOf(),channels=64))
            }
            layerStates[name]=before!!
            interframePrunedLayers++;interframePrunedRows+=input.n
            return result
        }
        val result=runLayerFull(name,input,maxValue)
        phase("${name}_state_commit") {
            layerStates[name]=LayerState(input.x.copyOf(),input.pos.copyOf(),requireNotNull(input.edges).copyOf(),
                input.n,input.channels,maxValue.toRawBits(),result.x.copyOf())
        }
        return result
    }

    private fun runLayerFull(name: String, input: Graph, maxValue: Float): Graph = phase(name, DagrGraphNative.TIMING_BLOCK) {
        val shape = source.shape("golden_deep", "W_backbone_${name}_conv_block1_conv_weight")
        require(shape.size == 3 && shape[0] == 25 && shape[1] == input.channels && shape[2] == 64)
        val cout = shape[2]
        val s = slot(name)
        if (configureForGraph(s, input, cout)) {
            native(DagrGraphNative.uploadWeights(tensor("golden_deep", "W_backbone_${name}_conv_block1_conv_weight", *shape),
                tensor("golden_deep", "W_backbone_${name}_conv_block1_conv_lin_weight", cout, input.channels)), "upload $name weights")
            native(DagrGraphNative.uploadLayerParams(
                tensor("golden_deep", "W_backbone_${name}_conv_block2_conv_weight", 25, cout, cout),
                tensor("golden_deep", "W_backbone_${name}_conv_block2_conv_lin_weight", cout, cout),
                tensor("golden_head", "W_backbone_${name}_conv_block2_lin_mlp_weight", cout, input.channels),
                bn("golden_deep", "P_backbone_${name}_conv_block1_norm_module", cout),
                bn("golden_deep", "P_backbone_${name}_conv_block2_norm_module", cout),
                bn("golden_deep", "P_backbone_${name}_conv_block2_norm_skip_module", cout),
                cout, cout, config.bnEps), "upload $name parameters")
            s.prepared = true
        }
        val out = FloatArray(Math.multiplyExact(input.n, cout))
        native(DagrGraphNative.runLayer(requireNotNull(input.edges), input.edgeCount, input.x, input.pos,
            input.n, maxValue, false, out), name)
        checked(input.copy(x = out, channels = cout))
    }

    /** Pool the exact resident graph left by block1/runLayer (same engine slot); no graph
     * reconstruction. In resident mode the pool is sized once from the slot's capacity and its
     * host output scratch is reused; the returned graph is copied to its exact size as before. */
    private fun runPool(k: Int, input: Graph, s: Slot, feature: DagrFeatureMap? = null,
                        outputRegions: Boolean = false): Graph {
        // The input graph keeps its existing ownership and channel count. Only the GPU
        // pool input and returned pooled graph include the optional image columns.
        require(k in 1..4) { "Pool index outside backbone" }
        val poolChannels = Math.addExact(input.channels, feature?.channels ?: 0)
        var actualCounts = IntArray(0)
        val output = phase(if (feature == null || k > 1) "pool$k" else "pool${k}_image", DagrGraphNative.TIMING_POOL) {
            val divisor = 1 shl (k - 1)
            val size = floatArrayOf(divisor / 56f, divisor / 40f, 1f, 1f)
            val layout = VoxelLayout(size)
            val nodeBound = if (residentStages) s.maxNodes else input.n
            val neighborBound = if (residentStages) s.maxNeighbors else config.maxNeighbors
            val clusterCapacity = min(nodeBound, layout.capacity)
            val inputEdgeBound = if (!residentStages && input.edgeCount >= 0) input.edgeCount.toLong()
                else nodeBound.toLong() * neighborBound
            val edgeCapacity = max(1, Math.toIntExact(min(inputEdgeBound,
                clusterCapacity.toLong() * (clusterCapacity - 1))))
            check(input.n <= nodeBound)
            if (!residentStages || !s.poolConfigured || s.poolClusters != clusterCapacity ||
                s.poolChannels != poolChannels || s.poolEdges != edgeCapacity || s.poolVoxels != layout.capacity) {
                native(DagrGraphNative.configurePool(nodeBound, clusterCapacity, poolChannels,
                    layout.capacity, edgeCapacity), "configure pool$k")
                s.poolClusters = clusterCapacity; s.poolChannels = poolChannels
                s.poolEdges = edgeCapacity; s.poolVoxels = layout.capacity; s.poolConfigured = true
                s.poolImageConfigured = false
                s.poolX = FloatArray(Math.multiplyExact(clusterCapacity, poolChannels))
                s.poolPos = FloatArray(Math.multiplyExact(clusterCapacity, 3))
                s.poolEdgeOut = IntArray(Math.multiplyExact(edgeCapacity, 2))
                s.poolAttr = FloatArray(Math.multiplyExact(edgeCapacity, 3))
                s.poolCounts = IntArray(clusterCapacity)
                s.batchZeros = IntArray(nodeBound)
            }
            if (feature != null && !s.poolImageConfigured) {
                native(DagrGraphNative.configurePoolImage(input.channels, feature.channels,
                    feature.height, feature.width, config.height, config.width), "configure pool$k image sampling")
                s.poolImageConfigured = true
            }
            val integers = IntArray(10).also {
                it[0] = input.n; it[3] = poolChannels; it[4] = layout.capacity
                for (d in 0..3) it[5 + d] = layout.strides[d]
                it[9] = if (k == 4) 1 else 0
            }
            val floats = FloatArray(7).also {
                for (d in 0..3) it[d] = size[d]
                it[4] = 1f / config.width; it[5] = 1f / config.height; it[6] = poolMaxValues[k - 1]
            }
            val outX = s.poolX; val outPos = s.poolPos; val outEdges = s.poolEdgeOut
            val outAttr = s.poolAttr; val outCounts = s.poolCounts
            val batch = if (s.batchZeros.size >= input.n) s.batchZeros else IntArray(input.n)
            val summary = IntArray(3)
            if (feature == null) {
                val ok = if (outputRegions) DagrGraphNative.runPoolOutputRegions(input.x, input.pos, batch,
                    null, integers, floats, null, outCounts, outX, outPos, outEdges, outAttr, summary)
                else DagrGraphNative.runPool(input.x, input.pos, batch, null, integers, floats,
                    null, outCounts, outX, outPos, outEdges, outAttr, summary)
                native(ok, "pool$k")
            } else {
                val ok = if (input.residentBlock1 && outputRegions) DagrGraphNative.runPoolWithResidentBlock1ImageOutputRegions(feature.values,
                    input.pos, batch, integers, floats, outCounts, outX, outPos, outEdges, outAttr, summary)
                else if (input.residentBlock1) DagrGraphNative.runPoolWithResidentBlock1Image(feature.values,
                    input.pos, batch, integers, floats, outCounts, outX, outPos, outEdges, outAttr, summary)
                else if (outputRegions) DagrGraphNative.runPoolWithImageOutputRegions(input.x,
                    feature.values, input.pos, batch, null, integers, floats, null, outCounts,
                    outX, outPos, outEdges, outAttr, summary, null)
                else DagrGraphNative.runPoolWithImage(input.x, feature.values, input.pos, batch, null,
                    integers, floats, null, outCounts, outX, outPos, outEdges, outAttr, summary, null)
                native(ok, "pool$k with image sampling")
            }
            val n = summary[0]; val e = summary[1]
            check(summary[2] == 0 && n in 1..clusterCapacity && e in 0..edgeCapacity) { "Invalid pool$k summary ${summary.contentToString()}" }
            actualCounts = outCounts.copyOf(n)
            check(actualCounts.all { it > 0 } && actualCounts.sumOf { it.toLong() } == input.n.toLong()) { "pool$k lost input nodes" }
            for (i in 0 until 3 * e) check(outAttr[i].isFinite()) { "pool$k non-finite attributes" }
            checked(Graph(outX.copyOf(n * poolChannels), outPos.copyOf(n * 3), n, poolChannels,
                outEdges.copyOf(2 * e), e))
        }
        emit("pool$k", output, actualCounts)
        return output
    }

    private fun runHead(k: Int, input: Graph, batch: Boolean): DagrHeadScale {
        val maxValue = poolMaxValues[k + 1]
        val (clsNodes, regNodes, objNodes) = if (batch) runBatchedHead(k, input, maxValue) else {
            val stem = runConvBlock("stem$k", input, maxValue)
            val cls = runConvBlock("cls_conv$k", stem, maxValue)
            val reg = runConvBlock("reg_conv$k", stem, maxValue)
            Triple(runPred("cls_pred$k", cls, maxValue, 2),
                runPred("reg_pred$k", reg, maxValue, 4), runPred("obj_pred$k", reg, maxValue, 1))
        }
        return phase("head${k}_dense") {
            val height = if (k == 1) 10 else 5
            val width = if (k == 1) 14 else 7
            val poolingX = 1f / width; val poolingY = 1f / height
            val winners = IntArray(height * width) { -1 }
            for (i in 0 until input.n) {
                val x = (input.pos[3 * i] / poolingX).toInt()
                val y = (input.pos[3 * i + 1] / poolingY).toInt()
                check(x in 0 until width && y in 0 until height) { "head$k node $i outside dense grid" }
                winners[y * width + x] = i
            }
            fun scatter(nodes: Graph): FloatArray {
                val dense = FloatArray(height * width * nodes.channels)
                for (cell in winners.indices) {
                    val node = winners[cell]
                    if (node >= 0) for (c in 0 until nodes.channels)
                        dense[c * winners.size + cell] = nodes.x[node * nodes.channels + c]
                }
                return dense
            }
            // One shared winner per cell for cls/reg/obj. Upstream CUDA chooses an
            // arbitrary colliding node; deterministic last-node-wins is one valid candidate.
            DagrHeadScale(height, width, if (k == 1) 22 else 43, 2,
                scatter(clsNodes), scatter(regNodes), scatter(objNodes))
        }
    }

    private fun prepareConvBlock(name: String, input: Graph): Slot {
        val cout = 64
        val s = slot(name)
        if (configureForGraph(s, input, cout)) {
            native(DagrGraphNative.uploadWeights(tensor("golden_head", "W_head_${name}_conv_weight", 25, input.channels, cout),
                tensor("golden_head", "W_head_${name}_conv_lin_weight", cout, input.channels)), "upload $name weights")
            native(DagrGraphNative.uploadLayerParams(FloatArray(25 * cout * cout), FloatArray(cout * cout),
                FloatArray(cout * input.channels), bn("golden_head", "P_head_${name}_norm_module", cout),
                FloatArray(4 * cout), FloatArray(4 * cout), cout, cout, config.bnEps), "upload $name parameters")
            s.prepared = true
        }
        return s
    }

    private fun preparePred(name: String, input: Graph, cout: Int): Slot {
        val s = slot(name)
        if (configureForGraph(s, input, cout)) {
            native(DagrGraphNative.uploadWeights(tensor("golden_head", "W_head_${name}_weight", 25, input.channels, cout),
                tensor("golden_head", "W_head_${name}_lin_weight", cout, input.channels)), "upload $name weights")
            s.prepared = true
        }
        return s
    }

    private fun runBatchedHead(k: Int, input: Graph, maxValue: Float): Triple<Graph, Graph, Graph> {
        check(input.channels == 64)
        val names = listOf("stem$k", "cls_conv$k", "reg_conv$k", "cls_pred$k", "reg_pred$k", "obj_pred$k")
        val channels = intArrayOf(64, 64, 64, 2, 4, 1)
        val (ids, outputs) = phase("head${k}_prepare") {
            val arrays = Array(6) { FloatArray(Math.multiplyExact(input.n, channels[it])) }
            val slotIds = IntArray(6) { i ->
                if (i < 3) prepareConvBlock(names[i], input).id else preparePred(names[i], input, channels[i]).id
            }
            slotIds to arrays
        }
        phase("head${k}_batch", DagrGraphNative.TIMING_HEAD) {
            native(DagrGraphNative.runHeadBatch(ids, requireNotNull(input.edges), input.edgeCount,
                input.x, input.pos, input.n, maxValue, outputs[0], outputs[1], outputs[2],
                outputs[3], outputs[4], outputs[5]), "head$k batch")
        }
        // The fence completed all six GPU stages. Preserve the reference bias operations,
        // first failing finite check and callback order before making any dense result public.
        val graphs = ArrayList<Graph>(6)
        for (i in names.indices) {
            val graph = phase(names[i]) {
                if (i >= 3) {
                    val bias = tensor("golden_head", "P_head_${names[i]}_bias", channels[i])
                    for (n in 0 until input.n) for (c in 0 until channels[i])
                        outputs[i][n * channels[i] + c] += bias[c]
                }
                checked(input.copy(x = outputs[i], channels = channels[i]))
            }
            graphs.add(graph)
            emit(names[i], graph)
        }
        return Triple(graphs[3], graphs[4], graphs[5])
    }

    private fun runConvBlock(name: String, input: Graph, maxValue: Float): Graph {
        val output = phase(name, DagrGraphNative.TIMING_BLOCK) {
            val cout = 64
            prepareConvBlock(name, input)
            val out = FloatArray(input.n * cout)
            native(DagrGraphNative.runLayer(requireNotNull(input.edges), input.edgeCount, input.x, input.pos,
                input.n, maxValue, true, out), name)
            checked(input.copy(x = out, channels = cout))
        }
        emit(name, output)
        return output
    }

    private fun runPred(name: String, input: Graph, maxValue: Float, cout: Int): Graph {
        val output = phase(name, DagrGraphNative.TIMING_SPLINE) {
            preparePred(name, input, cout)
            native(DagrGraphNative.uploadGraph(requireNotNull(input.edges), input.edgeCount, input.n), "upload $name graph")
            val out = FloatArray(input.n * cout)
            native(DagrGraphNative.runSpline(input.x, input.pos, input.n, maxValue, out, null, null), name)
            val bias = tensor("golden_head", "P_head_${name}_bias", cout)
            for (i in 0 until input.n) for (c in 0 until cout) out[i * cout + c] += bias[c]
            checked(input.copy(x = out, channels = cout))
        }
        emit(name, output)
        return output
    }

    /** Returns true when the slot was (re)configured and needs its uploads. */
    private fun configureForGraph(s: Slot, input: Graph, cout: Int): Boolean {
        val edges = requireNotNull(input.edges)
        val capacity = max(config.maxNeighbors,
            input.degreeCache.maximumIncoming(edges, input.n, input.edgeCount))
        return ensureConfigured(s, input.n, capacity, 1, input.channels, cout, Int.MAX_VALUE, 2)
    }

    private fun appendCoordinates(input: Graph): Graph = phase("relative_coordinates") {
        val out = FloatArray(input.n * (input.channels + 2))
        for (i in 0 until input.n) {
            System.arraycopy(input.x, i * input.channels, out, i * (input.channels + 2), input.channels)
            out[i * (input.channels + 2) + input.channels] = input.pos[3 * i]
            out[i * (input.channels + 2) + input.channels + 1] = input.pos[3 * i + 1]
        }
        input.copy(x = out, channels = input.channels + 2)
    }

    /** Sub-rows split the stage: `_alloc` is the [N, Cev + C] allocation, `_sample` the single
     * JNI call that copies the event channels and samples the image channels after them
     * (validation, channel-last transposition, sampling). The unsuffixed row is the total. */
    private fun appendImage(input: Graph, feature: DagrFeatureMap, label: String): Graph = phase(label) {
        val channels = input.channels + feature.channels
        // A single image scratch suffices: runPool consumes it synchronously before the
        // next appendImage. It is never exposed as a stage/result or a retained head input.
        val out = phase("${label}_alloc") { scratchFloats("image", Math.multiplyExact(input.n, channels), 150_000 * 80) }
        phase("${label}_sample") { sampleInto(feature, input.pos, input.x, input.channels, out, channels, input.channels) }
        // No full finiteness scan here (it was ~5.6M floats at 70k nodes, inside this stage's
        // wall): the event columns were validated by the stage that produced them, the image
        // columns are bilinear combinations (weights in [0,1]) of features validateFeatures()
        // proved finite, and the consuming layer's checked() still validates its own output.
        check(out.size >= Math.multiplyExact(input.n, channels))
        input.copy(x = out, channels = channels)
    }

    private fun sampleInto(feature: DagrFeatureMap, pos: FloatArray, eventValues: FloatArray?, eventChannels: Int,
                           out: FloatArray, stride: Int, imageOffset: Int) {
        if (reuseHostScratch) DagrImageNative.sampleAlignedIntoScratch(feature.values, feature.channels,
            feature.height, feature.width, pos, config.height, config.width, eventValues, eventChannels,
            out, stride, imageOffset)
        else DagrImageNative.sampleAlignedInto(feature.values, feature.channels, feature.height, feature.width,
            pos, config.height, config.width, eventValues, eventChannels, out, stride, imageOffset)
    }

    private fun validateFeatures(features: List<DagrFeatureMap>) {
        require(features.size == 5)
        for (k in 0..4) {
            val f = features[k]
            val channels = if (k == 0) 16 else 64
            require(f.channels == channels && f.height == featureShapes[k].first && f.width == featureShapes[k].second)
            require(f.values.size == channels * f.height * f.width && DagrImageNative.allFinite(f.values))
        }
    }

    private fun tensor(bundle: String, name: String, vararg shape: Int): FloatArray {
        val key = "$bundle/$name"
        return weights.getOrPut(key) {
            require(source.shape(bundle, name).contentEquals(shape)) { "Wrong checkpoint shape for $key" }
            val value = source.floats(bundle, name)
            val size = shape.fold(1) { a, b -> Math.multiplyExact(a, b) }
            require(value.size == size && DagrImageNative.allFinite(value)) { "Invalid checkpoint tensor $key" }
            value
        }
    }

    private fun bn(bundle: String, prefix: String, channels: Int): FloatArray =
        tensor(bundle, "${prefix}_running_mean", channels) + tensor(bundle, "${prefix}_running_var", channels) +
            tensor(bundle, "${prefix}_weight", channels) + tensor(bundle, "${prefix}_bias", channels)

    private fun checked(graph: Graph): Graph {
        check(graph.n > 0 && graph.channels > 0 && (graph.x.size == graph.n * graph.channels ||
            (graph.residentBlock1 && graph.x.isEmpty())) && graph.pos.size == graph.n * 3)
        val witness=graph.validation
        // Observers receive array references: conservatively keep full checks whenever
        // one is installed, even though the observer contract requires read-only use.
        val reuse=interframeTopologyWitness && currentObserver==null && witness.nodes==graph.n
        val samePositions=reuse && witness.positions===graph.pos
        check(DagrImageNative.allFinite(graph.x) && (samePositions || DagrImageNative.allFinite(graph.pos))) { "Non-finite event stage output" }
        if(samePositions)interframeSkippedPositionElements+=graph.pos.size
        if (graph.edges != null) {
            check(graph.edgeCount >= 0 && graph.edges.size == graph.edgeCount * 2)
            val sameEdges=reuse && witness.edges===graph.edges && witness.edgeCount==graph.edgeCount
            check(sameEdges || graph.edges.all { it in 0 until graph.n }) { "Invalid runtime graph endpoint" }
            if(sameEdges)interframeSkippedEdgeElements+=graph.edges.size
        } else check(graph.edgeCount == -1)
        // Commit only after all checks succeed; x is always checked on every output.
        if(interframeTopologyWitness && currentObserver==null) {
            witness.nodes=graph.n;witness.positions=graph.pos
            witness.edges=graph.edges;witness.edgeCount=graph.edgeCount
        }
        return graph
    }

    private fun emit(name: String, graph: Graph, counts: IntArray? = null) {
        val observer = currentObserver ?: return
        val start = System.nanoTime()
        try {
            observer(DagrEventStageOutput(name, graph.x, graph.pos, graph.n, graph.channels,
                graph.edges, graph.edgeCount, counts))
        } finally { observerNs += System.nanoTime() - start }
    }

    private var currentDetailedProfiling = false
    private var currentDetailedKernelProfiling = false
    private fun <T> phase(name: String, nativeStage: Int? = null, body: () -> T): T {
        val start = System.nanoTime()
        val cpuStart = if (currentDetailedProfiling) android.os.Debug.threadCpuTimeNanos() else 0L
        val threadBefore=if(interframeThreadDiagnostics)DagrImageNative.currentThreadExecution() else null
        val result = body()
        val threadAfter=if(threadBefore!=null)DagrImageNative.currentThreadExecution() else null
        if(threadBefore!=null)threadPhases.add(DagrThreadPhase(name,threadBefore,threadAfter!!))
        val cpuEnd = if (currentDetailedProfiling) android.os.Debug.threadCpuTimeNanos() else 0L
        val wall = System.nanoTime() - start
        val timing = LongArray(DagrGraphNative.TIMING_COUNT)
        if (nativeStage != null) native(DagrGraphNative.readTimings(nativeStage, timing), "read $name timings")
        val pool = if (currentDetailedProfiling && name == "pool1_image") {
            LongArray(DagrGraphNative.POOL_PROFILE_COUNT).also {
                native(DagrGraphNative.readDetailedPoolProfile(it), "read pool profile")
            }.takeIf { it[0] == 1L }
        } else null
        val kernel = if (currentDetailedKernelProfiling && nativeStage == DagrGraphNative.TIMING_BLOCK) {
            LongArray(DagrGraphNative.KERNEL_PROFILE_COUNT).also {
                native(DagrGraphNative.readDetailedKernelProfile(it), "read $name kernel profile")
            }
        } else null
        val cpu = if (currentDetailedProfiling && cpuStart > 0 && cpuEnd >= cpuStart) cpuEnd - cpuStart else null
        currentTimings.add(DagrEventTiming(name, wall, timing[0], timing[1], timing[2], timing[3], timing[4], cpu, pool, kernel))
        return result
    }

    private fun zeroHeads() = listOf(Triple(10, 14, 22), Triple(5, 7, 43)).map { (h, w, stride) ->
        DagrHeadScale(h, w, stride, 2, FloatArray(h * w * 2), FloatArray(h * w * 4), FloatArray(h * w))
    }

    private fun native(ok: Boolean, operation: String) {
        check(ok) { "$operation failed: ${DagrGraphNative.lastError()}" }
    }

    @Synchronized
    override fun close() {
        check(!running) { "Cannot close the pipeline from an inference callback" }
        if (!closed) synchronized(ownerLock) {
            check(owner === this)
            DagrImageNative.clearBlock1NativeInputCache()
            try { DagrGraphNative.destroy() }
            finally {
                closed = true; owner = null; weights.clear(); slots.clear(); currentObserver = null
                hostFloats.clear(); hostPositions = IntArray(0)
                directBlockInput = null; directBlockPositions = null; directBlockTaps = null
            }
        }
    }
}
