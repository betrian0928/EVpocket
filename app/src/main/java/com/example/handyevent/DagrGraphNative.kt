package com.example.handyevent

import android.content.res.AssetManager
import androidx.annotation.Keep

/**
 * JNI contract for the DAGr event-graph branch running on Vulkan.
 *
 * Stage 1 of the DAGr phone port: graph construction plus one SplineConv block, the two
 * pieces of DAGr that cannot be exported to ONNX (dynamic edge counts, gather-GEMV over a
 * graph). The RGB half of DAGr stays on ONNX Runtime; this object owns only the graph half.
 *
 * Deliberately separate from [MosNative] and the event-exact oracles: the native side owns
 * a private Vulkan device and its own descriptor layouts, because mos_vulkan's shared
 * 10-binding set is documented as unsafe to extend.
 *
 * Call order is [create] -> [configure] -> [uploadWeights] ->
 * ([buildGraph] or [uploadGraph] -> [runSpline])* -> [destroy]. Every ordinary native
 * validation/runtime failure is reported as false with a human-readable [lastError].
 *
 * The per-pixel event queue is built on the host inside [buildGraph], matching upstream,
 * which fills it before the edge search so an event sees its own index and is rejected only
 * by the causal test.
 */
@Keep
internal object DagrGraphNative {
    external fun setBlock1Prefix(enabled: Boolean)
    external fun setPoolImagePrefix(enabled: Boolean)
    external fun poolImagePrefixStats(): LongArray
    external fun setOnlineRowIncremental(enabled:Boolean,reset:Boolean):Boolean
    external fun onlineRowStats(): LongArray
    external fun setPoolMaxIncremental(enabled: Boolean, reset: Boolean): Boolean
    external fun poolMaxStats(): LongArray
    /** Read-only diagnostic after a completed pool; never called on the timed path. */
    external fun poolVoxelKeys(nodes: Int, clusters: Int): IntArray
    external fun block1PrefixStats(): LongArray

    const val TIMING_GRAPH = 0
    const val TIMING_SPLINE = 1

    /**
     * The single-submit path's own totals. After [runGraphSplineLutFused] the GRAPH and
     * SPLINE stages still carry their per-stage GPU time, read from timestamps written
     * inside the one command buffer -- so a fused run reports the split as well as the sum.
     */
    const val TIMING_FUSED = 2

    /** Summed GPU time of the pooling layer's eight dispatches. */
    const val TIMING_POOL = 3

    /** All of block 1 -- graph, conv1, BN+ReLU, conv2, epilogue -- in one submit. */
    const val TIMING_BLOCK = 4
    /** One complete six-stage event head, including GPU copies, in one submit. */
    const val TIMING_HEAD = 5
    /** Number of fields returned by readTimings; this is not the number of stage indices. */
    const val TIMING_COUNT = 5

    const val POOL_PROFILE_COUNT = 26
    val POOL_PROFILE_NAMES = arrayOf(
        "available", "jniWallNs", "jniChecksNs", "jniOutputAcquireNs", "jniOutputReleaseNs",
        "engineWallNs", "prepareWallNs", "prepareThreadCpuNs", "prepareThreadCpuAvailable",
        "eventCopyNs", "featureCopyNs", "positionsBatchCopyNs", "externalEdgesCopyNs",
        "eventValidationNs", "featureValidationNs", "positionsBatchValidationNs", "externalEdgesValidationNs",
        "tapPrepareNs", "classifyArithmeticNs", "flushNs", "fallbackCpuSampleNs", "prepareResidualNs",
        "dispatchWallNs", "readbackWallNs", "engineResidualNs", "jniResidualNs",
    )

    const val KERNEL_PROFILE_COUNT = 23
    const val KERNEL_PROFILE_MEASUREMENT = "serialized_dispatch_envelope"
    val KERNEL_PROFILE_NAMES = arrayOf(
        "available", "enabled", "status", "sequence", "pathId", "slotId", "nodeCount",
        "timestampValidBits", "segmentCount", "parentGpuNs", "queryReadWallNs",
        "queryReadThreadCpuNs", "queryReadThreadCpuAvailable",
        "segment0Id", "segment0GpuNs", "segment1Id", "segment1GpuNs",
        "segment2Id", "segment2GpuNs", "segment3Id", "segment3GpuNs", "segment4Id", "segment4GpuNs",
    )
    val KERNEL_PROFILE_PATH_NAMES = arrayOf(
        "none", "fusedBlock1", "packedBlock1", "lutBlock1", "onlineResidual", "onlineConvBlock",
    )
    val KERNEL_PROFILE_SEGMENT_NAMES = arrayOf(
        "none", "graph", "conv1", "bnRelu", "conv2", "skipEpilogue", "conv1BnReluFused", "conv2SkipFused",
    )

    /**
     * Workgroup width for the packed kernels. Measured 2026-09-04 on the S24 Ultra: 128
     * lanes beat 64 on conv1, the whole block and the skip epilogue in 10/10 paired samples
     * (5.8% / 3.2% / 3.2%), so 128 ships; 64 stays available for the A/B.
     */
    const val PACKED_LANES_DEFAULT = 128

    init {
        System.loadLibrary("ssla_lite")
    }

    /** Creates the Vulkan device and both pipelines. Shaders come from the APP apk assets. */
    external fun create(assets: AssetManager): Boolean

    external fun destroy()

    /** Reason for the most recent false return. Empty when nothing has failed. */
    external fun lastError(): String

    external fun deviceName(): String

    /**
     * Sizes every buffer for the largest window this instance will run.
     *
     * @param maxNodes upper bound on events in one window
     * @param maxNeighbors upstream `max_neighbors`, 16 for the shipped DSEC config
     * @param queueDepth upstream `max_queue_size`, 128 as hardcoded by EV_TGN
     * @param kernelSize spline kernel size, 5
     */
    external fun configure(
        maxNodes: Int,
        maxNeighbors: Int,
        queueDepth: Int,
        height: Int,
        width: Int,
        inChannels: Int,
        outChannels: Int,
        kernelSize: Int,
    ): Boolean

    /**
     * @param spline row-major (kernelSize*kernelSize, inChannels, outChannels)
     * @param root row-major (outChannels, inChannels); upstream builds the conv with
     *   bias=False, so there is no bias to pass
     */
    external fun uploadWeights(spline: FloatArray, root: FloatArray): Boolean

    /**
     * @param posInt row-major (nodeCount, 3) of denormalised x, y, t_us
     * @param radiusInt already truncated to whole pixels, matching upstream's
     *   `int radius_int = radius`; 4 for the shipped DSEC config, i.e. a 9x9 window
     * @param deltaTus upstream `delta_t_us`, 10000 for the shipped DSEC config
     */
    external fun buildGraph(posInt: IntArray, nodeCount: Int, radiusInt: Int, deltaTus: Int): Boolean

    /** Copies the current complete active graph without dispatching or consuming a
     * resident block token. Requires a successful graph with exactly [nodeCount] nodes
     * in the current slot and host-visible buffers. Empty graphs are rejected.
     * [edgesOut] holds two packed active rows (src, dst), each nodeCount*maxNeighbors
     * elements, including unused -1 slots. Spare configured capacity is omitted.
     * [countsOut] holds nodeCount counts. Arrays must not alias; larger tails stay intact.
     * This diagnostic copy does not reset or contribute to any recorded stage timing. */
    external fun copyGraphRaw(nodeCount: Int, edgesOut: IntArray, countsOut: IntArray): Boolean

    /**
     * Installs a compact (2, edgeCount) graph without invoking [buildGraph].
     *
     * This is primarily a numerical-isolation hook: instrumentation tests can feed the
     * exact desktop edge list to the Vulkan SplineConv pass, so a graph-construction error
     * cannot masquerade as a convolution error. The native side converts it to the same
     * fixed-stride destination layout produced by the graph shader.
     */
    external fun uploadGraph(
        edgeIndex: IntArray,
        edgeCount: Int,
        nodeCount: Int,
    ): Boolean

    /**
     * Installs the layer-1 fused-offset table: one (inChannels, outChannels) matrix per
     * integer spatial offset, `(2*radius+1)^2` of them, row-major with **dx as the slow
     * axis** -- `flat = (dx + radius) * (2*radius+1) + (dy + radius)`.
     *
     * That layout matches upstream's `lut_weights[dx_index, dy_index]`. The transposed
     * form is a silent error: a symmetric 9x9 window hides it from every aggregate check
     * (measured 8.4e-01 relative error against the desktop golden, versus 1.2e-07 correct).
     *
     * The table is a load-time constant but depends on the frozen width, height,
     * Cartesian max_value and radius as well as the checkpoint, so it must be regenerated
     * if any of those change.
     */
    external fun uploadOffsetLut(lut: FloatArray, radius: Int): Boolean

    /**
     * Layer-1 spline through the fused offset table: one matrix read per edge instead of
     * the four the online basis kernel performs.
     *
     * Kept alongside [runSpline] rather than replacing it, so both can run over the same
     * graph and the same buffers for an A/B: the online kernel is the numerical oracle.
     *
     * @param width frame width in pixels, used to recover the integer offset from
     *   normalised positions
     * @param packedLanes 0 for the one-node-per-workgroup kernel, or 64 / 128 for the packed
     *   variant with lanes/Cout destination nodes per workgroup. Same table, same arithmetic
     *   in the same order -- bit-identical output -- only the lane mapping differs; the
     *   unpacked kernel idles 48 of 64 lanes at Cout=16. For [runBlock1] the same value also
     *   selects the packed skip epilogue
     */
    external fun runSplineLut(
        nodeIn: FloatArray,
        nodePos: FloatArray,
        nodeCount: Int,
        width: Float,
        height: Float,
        radius: Int,
        out: FloatArray,
        packedLanes: Int = PACKED_LANES_DEFAULT,
    ): Boolean

    /**
     * Runs the spline block over the graph left by [buildGraph] or [uploadGraph].
     *
     * @param nodeIn row-major (nodeCount, inChannels)
     * @param nodePos row-major (nodeCount, 3) normalised positions
     * @param maxValue the Cartesian transform's max_value, 0.03125 for the shipped config
     * @param out receives (nodeCount, outChannels)
     * @param edgesOut optional, receives the raw (2, maxNodes*maxNeighbors) edge buffer
     *   with -1 in unused slots — for asserting the graph itself, not needed in production
     * @param countsOut optional, receives per-node filled slot counts
     */
    external fun runSpline(
        nodeIn: FloatArray,
        nodePos: FloatArray,
        nodeCount: Int,
        maxValue: Float,
        out: FloatArray,
        edgesOut: IntArray?,
        countsOut: IntArray?,
    ): Boolean

    /**
     * Graph construction plus layer-1 SplineConv in a single submit.
     *
     * Numerically identical to [buildGraph] followed by [runSplineLut] -- same kernels,
     * same buffers -- so the instrumentation test asserts BIT equality rather than a
     * tolerance. What it removes is a submit/wait round trip: on the full window the host
     * wall time exceeded the summed GPU time by about 5 ms, none of it compute.
     *
     * Leaves the graph installed, so a following [runSpline] sees the same edges.
     */
    external fun runGraphSplineLutFused(
        posInt: IntArray,
        nodeIn: FloatArray,
        nodePos: FloatArray,
        nodeCount: Int,
        radiusInt: Int,
        deltaTus: Int,
        width: Float,
        height: Float,
        radius: Int,
        out: FloatArray,
    ): Boolean

    /**
     * Sizes the pooling buffers. Separate from [configure] because pooling runs on a
     * different channel count than the block it follows (80 in at pool1 against that
     * block's 16 out), and because its bitmap is quadratic in the CLUSTER count.
     *
     * @param voxelCapacity `1 + sum_d floor(1/size_d) * stride_d` -- NOT
     *   `prod(num_voxels)`. `end` is 0.9999999 so num_t is 1, but the pooled t coordinate
     *   reaches exactly 1.0, which pushes raw voxel ids past prod: measured 612 against 560
     *   at pool2 and 152 against 140 at pool3. Sizing by prod overruns the table.
     */
    // Default-off scheduling experiment: 1=serial control, 2=overlap block1 GPU.
    external fun setPoolPrepareAheadMode(mode: Int): Boolean
    external fun armPoolPrepareAhead(feature: FloatArray, positions: FloatArray,
        nodes: Int, channels: Int, height: Int, width: Int): Boolean
    external fun poolPrepareAheadStats(): LongArray

    external fun configurePool(
        maxNodes: Int,
        maxClusters: Int,
        maxChannels: Int,
        voxelCapacity: Int,
        maxPoolEdges: Int,
    ): Boolean

    /**
     * Runs one pooling layer: grid_cluster, consecutive renumbering, edge remap with
     * self-loop removal and deduplication, scatter_max over features, mean positions snapped
     * to the pixel grid, and the pooled Cartesian edge attributes.
     *
     * @param edges a compact (2, E) list with `edgeStride == E`, or NULL to pool the graph
     *   already resident on the device from [buildGraph] -- which is how the assembled
     *   network runs, since copying the edge set out to the host and back would cost more
     *   than the pooling itself
     * @param intConfig nodeCount, slotCount, edgeStride, channels, voxelCapacity, the four
     *   mixed-radix strides (x fastest), then 0 for scatter_max or 1 for mean. pool1..pool3
     *   are max in the shipped config; pool4 is hardcoded to mean in net.py, and running max
     *   there is off by 4.95 on the measured window -- a different answer, not a rounding
     *   difference
     * @param floatConfig voxel size x/y/t/batch, 1/width, 1/height, Cartesian max_value
     * @param outX and [outPos] are sized by the CONFIGURED maxima, not by the cluster count,
     *   which the caller cannot know before the run
     * @param outSummary receives clusterCount, edgeCount, errorFlag
     */
    external fun runPool(
        nodeX: FloatArray,
        nodePos: FloatArray,
        nodeBatch: IntArray,
        edges: IntArray?,
        intConfig: IntArray,
        floatConfig: FloatArray,
        outInv: IntArray?,
        outCounts: IntArray?,
        outX: FloatArray,
        outPos: FloatArray,
        outEdges: IntArray,
        outAttr: FloatArray,
        outSummary: IntArray,
    ): Boolean

    /** Per-call candidate: same pool kernels, outputs, and capacity checks as runPool.
     * Copies only active prefixes from mapped buffers after the fence via JNI regions;
     * output arrays must not alias inputs or each other. Spare output tails are untouched. */
    external fun runPoolOutputRegions(
        nodeX: FloatArray, nodePos: FloatArray, nodeBatch: IntArray, edges: IntArray?,
        intConfig: IntArray, floatConfig: FloatArray, outInv: IntArray?, outCounts: IntArray?,
        outX: FloatArray, outPos: FloatArray, outEdges: IntArray, outAttr: FloatArray,
        outSummary: IntArray,
    ): Boolean

    /** Candidate for the selected pool slot. Geometry uses the original CPU taps function;
     * RTE-supported, arithmetically safe inputs are sampled on the GPU, others by the original
     * CPU loop. Both write the same resident input before the original pooling dispatches.
     * Call after configurePool, and again if configure/configurePool replaces its buffers. */
    external fun configurePoolImage(
        eventChannels: Int, imageChannels: Int,
        featureHeight: Int, featureWidth: Int, modelHeight: Int, modelWidth: Int,
    ): Boolean

    /** Same pool contract as runPool, with separate event and CHW image features.
     * intConfig channels is the sum of the event and image channels. One submission includes
     * sampling and pooling when the GPU route is used; CPU fallback still needs just the
     * pooling submission. TIMING_POOL counts GPU work exactly once.
     * outSampledInput is an optional Debug-only readback for raw-bit conformance tests;
     * production/performance calls pass null. All other output ownership stays unchanged. */
    external fun runPoolWithImage(
        eventX: FloatArray, featureCHW: FloatArray, nodePos: FloatArray, nodeBatch: IntArray,
        edges: IntArray?, intConfig: IntArray, floatConfig: FloatArray,
        outInv: IntArray?, outCounts: IntArray?, outX: FloatArray, outPos: FloatArray,
        outEdges: IntArray, outAttr: FloatArray, outSummary: IntArray,
        outSampledInput: FloatArray?,
    ): Boolean

    /** runPoolWithImage with active-prefix JNI output transfer; arithmetic and CPU fallback
     * are identical. The optional debug sampled input retains its existing transport. */
    external fun runPoolWithImageOutputRegions(
        eventX: FloatArray, featureCHW: FloatArray, nodePos: FloatArray, nodeBatch: IntArray,
        edges: IntArray?, intConfig: IntArray, floatConfig: FloatArray,
        outInv: IntArray?, outCounts: IntArray?, outX: FloatArray, outPos: FloatArray,
        outEdges: IntArray, outAttr: FloatArray, outSummary: IntArray, outSampledInput: FloatArray?,
    ): Boolean

    /** Latest runPoolWithImage statistics: CPU tap preparation ns, active host-write bytes,
     * GPU sampler used (0/1), CPU fallback reason mask, CPU reference sampling ns.
     * Mask: 1 missing RTE support, 2 subnormal feature, 4 feature magnitude >= 2^125,
     * 8 non-finite feature, 16 invalid tap weight, 32 subnormal tap, 64 exponent sum < -102,
     * 128 invalid helper storage. Invalid input still fails before submitting.
     * Writes include generated taps and any CPU transpose/output; not flush or bus traffic.
     * Reset at that call's start; later ordinary pools/slot switches leave these diagnostics. */
    external fun poolImageStats(): LongArray

    /**
     * Installs what block 1 needs beyond its first convolution: the second conv's fused
     * offset table (81 x 16 x 16 = 81 KiB, the same 81 offsets as conv1 because it runs on
     * the same graph), that conv's root weight, the skip Linear, and the three BatchNorms.
     *
     * BN arrays are (4, channels): running_mean, running_var, gamma, beta -- EVAL-mode
     * statistics. Both convolutions are bias=False, so the betas are the block's only
     * additive terms.
     */
    external fun uploadBlock1Params(
        lutConv2: FloatArray,
        rootConv2: FloatArray,
        skipWeight: FloatArray,
        bn1: FloatArray,
        bn2: FloatArray,
        bnSkip: FloatArray,
        radius: Int,
        midChannels: Int,
        outChannels: Int,
        eps: Float,
    ): Boolean

    /**
     * All of block 1 in a single submit: graph, conv1, BN+ReLU, conv2, skip epilogue.
     *
     * The block's two convolutions are 87.9% of the network's spline work (47.7% and 40.2%);
     * every later layer, all four poolings and the whole detection head together are 12.1%.
     * Its output is the desktop's 17_block_out.
     *
     * @param fused run conv1 with BN1+ReLU and conv2 with the skip epilogue fused into the
     *   same lanes (three dispatches for the block instead of five, no intermediate
     *   buffers). Needs packed lanes. Same expressions in the same order, so the output
     *   stays bit-identical to the unfused block; the A/B asserts it.
     */
    external fun runBlock1(
        posInt: IntArray,
        nodeIn: FloatArray,
        nodePos: FloatArray,
        nodeCount: Int,
        radiusInt: Int,
        deltaTus: Int,
        width: Float,
        height: Float,
        radius: Int,
        out: FloatArray,
        packedLanes: Int = PACKED_LANES_DEFAULT,
        fused: Boolean = false,
    ): Boolean

    /** Same kernels/output bits; copy mapped active output directly into Java. */
    external fun runBlock1OutputRegions(
        posInt: IntArray, nodeIn: FloatArray, nodePos: FloatArray, nodeCount: Int,
        radiusInt: Int, deltaTus: Int, width: Float, height: Float, radius: Int,
        out: FloatArray, packedLanes: Int, fused: Boolean,
    ): Boolean

    external fun runBlock1Resident(
        posInt: IntArray, nodeIn: FloatArray, nodePos: FloatArray, nodeCount: Int,
        radiusInt: Int, deltaTus: Int, width: Float, height: Float, radius: Int,
        packedLanes: Int, fused: Boolean,
    ): Boolean
    /** Diagnostic observation only; does not consume the single-use native handoff. */
    external fun copyResidentBlock1(nodeCount: Int, out: FloatArray): Boolean
    external fun runBlock1Direct(posInt: java.nio.ByteBuffer, nodeIn: java.nio.ByteBuffer,
                                nodePos: FloatArray, nodeCount: Int, out: FloatArray?, residentOutput: Boolean): Boolean
    /** Default-off fixed block1 sampler, before the unchanged graph/conv dispatches
     * in their existing single submission. Taps must be prepared and guarded from
     * these same immutable inputs by DagrImageNative.prepareBlock1GpuTaps. */
    external fun runBlock1ImageGpu(posInt: java.nio.ByteBuffer, taps: java.nio.ByteBuffer,
                                  feature: FloatArray, nodePos: FloatArray, polarity: FloatArray,
                                  nodeCount: Int, out: FloatArray?, residentOutput: Boolean): Boolean
    external fun block1ImageGpuAvailable(): Boolean
    /** Recorded sampler calls, active nodes, last logical upload bytes, RTE availability. */
    external fun block1ImageGpuStats(): LongArray
    /** Untimed audit only, before another slot is selected. Exact active [N,19] values. */
    external fun copyBlock1PreparedInput(nodeCount: Int, out: FloatArray): Boolean
    external fun runPoolWithResidentBlock1Image(
        feature: FloatArray, nodePos: FloatArray, nodeBatch: IntArray,
        intConfig: IntArray, floatConfig: FloatArray, outCounts: IntArray,
        outX: FloatArray, outPos: FloatArray, outEdges: IntArray,
        outAttr: FloatArray, outSummary: IntArray,
    ): Boolean
    /** Same single-use resident handoff, with active-prefix JNI output transfers. */
    external fun runPoolWithResidentBlock1ImageOutputRegions(
        feature: FloatArray, nodePos: FloatArray, nodeBatch: IntArray,
        intConfig: IntArray, floatConfig: FloatArray, outCounts: IntArray,
        outX: FloatArray, outPos: FloatArray, outEdges: IntArray,
        outAttr: FloatArray, outSummary: IntArray,
    ): Boolean

    /**
     * The deep-layer counterpart of [uploadBlock1Params]: the second conv's ONLINE spline
     * weights (kernelSize^2, mid, out) instead of a fused table. Layers 2-5 run on pooled
     * graphs whose integer offsets are data-dependent and are 12% of the network's spline
     * work, so the four-tap online kernel is the right tool there.
     *
     * `midChannels` must equal [configure]'s outChannels (the first conv's width); for the
     * head's ConvBlocks pass conv2/skip arrays of the right size -- they are uploaded but
     * not dispatched when [runLayer] is called with `convBlockOnly = true`.
     */
    external fun uploadLayerParams(
        splineW2: FloatArray,
        rootConv2: FloatArray,
        skipWeight: FloatArray,
        bn1: FloatArray,
        bn2: FloatArray,
        bnSkip: FloatArray,
        midChannels: Int,
        outChannels: Int,
        eps: Float,
    ): Boolean

    /**
     * One residual Layer (or, with `convBlockOnly`, one ConvBlock = conv -> BN -> ReLU) on
     * an already-pooled graph, in one submit. The graph is a compact (2, E) list -- exactly
     * what [runPool] emits -- converted to the CSR on the host.
     *
     * @param maxValue the Cartesian max_value of the pooling that produced this graph
     *   (0.0625 / 0.1 / 0.2 / 0.4 for pool1..pool4)
     * @param out (nodeCount, outChannels) for a Layer; (nodeCount, midChannels) for a
     *   ConvBlock
     */
    external fun runLayer(
        edgeIndex: IntArray,
        edgeCount: Int,
        nodeIn: FloatArray,
        nodePos: FloatArray,
        nodeCount: Int,
        maxValue: Float,
        convBlockOnly: Boolean,
        out: FloatArray,
    ): Boolean

    /** Experimental single-submit head. Requires resident descriptor sets and six distinct,
     * already configured/uploaded slots ordered stem, cls_conv, reg_conv, cls_pred, reg_pred,
     * obj_pred. All inputs use the same graph, [N,64] features and [N,3] positions.
     * Output widths are 64/64/64/2/4/1; active prefixes are written after the single fence.
     * Outputs must not alias one another or an input. Prediction outputs are raw spline
     * results: the caller retains its existing bias additions and finite validation.
     * TIMING_HEAD reports aggregate GPU work once, including the five GPU input copies. */
    external fun setVerifiedPrefixWork(enabled:Boolean)
    external fun runNativeTail(ids:IntArray,x:FloatArray,pos:FloatArray,edges:IntArray,n:Int,channels:Int,e:Int,allowReuse:Boolean,
        f2:FloatArray,f3:FloatArray,f4:FloatArray,poolInts:IntArray,poolFloats:FloatArray,biases:FloatArray,
        c1:FloatArray,r1:FloatArray,o1:FloatArray,c2:FloatArray,r2:FloatArray,o2:FloatArray,stats:LongArray):Int
    external fun runResidentSpatialNetwork(handle:Long,blockSlot:Int,slots:IntArray,poolInts:IntArray,
        poolFloats:FloatArray,biases:FloatArray,c1:FloatArray,r1:FloatArray,o1:FloatArray,
        c2:FloatArray,r2:FloatArray,o2:FloatArray,ledger:LongArray):LongArray
    external fun runSpatialNetwork(handle:Long,blockSlot:Int,slots:IntArray,poolInts:IntArray,poolFloats:FloatArray,biases:FloatArray,
        c1:FloatArray,r1:FloatArray,o1:FloatArray,c2:FloatArray,r2:FloatArray,o2:FloatArray,optimized:Boolean):LongArray
    external fun runSpatialBlock1(handle:Long,slot:Int,output:FloatArray?):LongArray
    external fun runHeadBatch(
        slotIds: IntArray,
        edgeIndex: IntArray,
        edgeCount: Int,
        nodeIn: FloatArray,
        nodePos: FloatArray,
        nodeCount: Int,
        maxValue: Float,
        outStem: FloatArray,
        outClsConv: FloatArray,
        outRegConv: FloatArray,
        outClsPred: FloatArray,
        outRegPred: FloatArray,
        outObjPred: FloatArray,
    ): Boolean

    /**
     * Memory-type report: every memory type the device exposes, with its property flags,
     * and the index [configure] would pick under the current preference. For the A/B on
     * whether GPU reads of host-visible memory are cached on this device.
     */
    external fun memoryTypeReport(): String

    /**
     * Which host-visible memory type [configure] picks: 0 = HOST_COHERENT first (the
     * original choice), 1 = HOST_CACHED first (falling back to coherent). Takes effect at
     * the next [configure]. Both are correct -- flush/invalidate cover the non-coherent
     * case -- so this is purely a timing experiment.
     */
    external fun setMemoryPreference(mode: Int): Boolean

    /**
     * 0 = every buffer host-visible (the port so far); 2 = the block's GPU-side buffers --
     * edges, counts, node input/intermediates/output, tables, weights, BN -- from a
     * DEVICE_LOCAL-only type (the S24 Ultra exposes three), with the per-window input
     * copied in through staging and the output copied out, all inside [runBlock1]'s single
     * command buffer; the edge sentinel becomes a vkCmdFillBuffer. The event queue stays
     * host-visible in both modes because the CPU builds it. Only [runBlock1] and the
     * upload calls are wired for mode 2; the oracle/pooling/deep entry points refuse it.
     * Takes effect at the next [configure].
     */
    external fun setMemoryMode(mode: Int): Boolean

    /** Bounded allocation reuse; configure still resets every upload/readiness contract. */
    external fun setBufferReuse(enabled: Boolean): Boolean

    /** Experimental pool input transfer only: copy active Java array prefixes directly to
     * mapped GPU inputs with JNI GetArrayRegion. False retains GetArrayElements + memcpy.
     * Arithmetic, flushes, dispatches and output ownership are identical. Defaults to false
     * on create; applies immediately to every slot, without rebuilding any buffers. */
    external fun setPoolInputRegions(enabled: Boolean): Boolean

    /** Experimental online residual tail scheduling: 0 = legacy one lane per node;
     * 64/128 = packed lanes, one lane per (node, output channel). Reuses the exact FP32
     * expressions and weights. Engine-wide across slot selection/configuration, takes
     * effect on the next synchronous runLayer; create resets it to 0. Invalid lane
     * counts are rejected without changing the previous mode. Conv-only heads and
     * block1 retain their existing kernels. */
    external fun setDeepPackedEpilogue(lanes: Int): Boolean

    /** Diagnostic only, false on create. Toggles clear the previous snapshot. Disabled
     * adds no diagnostic clock reads (the pre-existing coarse stage timers remain).
     * Applies engine-wide across slots. Arithmetic, validation and transfer paths do
     * not change. The snapshot is replaced only by an image-pool JNI call. */
    external fun setDetailedPoolProfiling(enabled: Boolean): Boolean

    /** Fixed fields in POOL_PROFILE_NAMES; this read does not clear them. available=1
     * only after a successful image-pool call. Read immediately after pool1. Time fields
     * are wall nanoseconds except prepareThreadCpuNs; CPU unavailable is identified by
     * prepareThreadCpuAvailable=0 and must not be interpreted as zero CPU work.
     *
     * Disjoint partitions (parents must NOT be added again):
     * prepareWall = sum(fields 9..20) + prepareResidual;
     * engineWall = prepareWall + dispatchWall + readbackWall + engineResidual;
     * jniWall = jniChecks + outputAcquire + outputRelease + engineWall + jniResidual.
     * Checks includes cfg/fcfg GetArrayElements, lengths and alias checks; their actual
     * ReleaseArrayElements and small summary writes remain in jniResidual. Output
     * release explicitly times the RAII destructors, not commit() (which only flags
     * the later release). jniWall ends after every JNI array destructor; it excludes
     * mutex acquisition/release, the initial lastError/profile reset, and VM call-boundary
     * overhead. Disabled avoids added clock reads, not all flag/pointer-branch overhead.
     * tapPrepare includes
     * its own complete position validation and tap generation; classify combines
     * feature and tap scans. No claimed split exists inside either function yet. */
    external fun readDetailedPoolProfile(out: LongArray): Boolean

    /** Default false on create; engine-wide across slots. ON lazily allocates a private
     * ten-query pool and serializes each measured dispatch with diagnostic execution
     * gates. OFF records no new Vulkan commands, reads or diagnostic clocks. Toggling
     * clears the snapshot. Existing coarse timestamp positions stay unchanged. */
    external fun setDetailedKernelProfiling(enabled: Boolean): Boolean

    /** Last block1/runLayer call, including validation failures; read immediately after
     * that stage. Other operations and slot changes retain this snapshot, whose slotId
     * identifies its producer. status: 0=cleared, 1=success, 2=unsupported timestamps,
     * 3=query read failure, 4=failed/incomplete call. available=1 only for a complete
     * successful call with timestamps. Never use unavailable/partial durations.
     *
     * measurement=serialized_dispatch_envelope: each (id,gpuNs) uses a profile-only
     * ALL_COMMANDS -> ALL_COMMANDS drain, TOP start, ALL_COMMANDS -> COMPUTE execution
     * gate, original bind/push/dispatch, BOTTOM end, then an ALL_COMMANDS -> ALL_COMMANDS
     * gate. The start gate includes the timestamp write in its first scope, so compute
     * cannot start before it; the end gate holds back later compute/transfer. Original
     * memory dependencies are retained. The elapsed interval contains diagnostic gate
     * and timestamp effects; it is not production kernel active time. Other GPU queues
     * can still contend/preempt. Use only to locate hotspots under serial isolation.
     * Fused arithmetic cannot be split: fused block1 has graph, conv1+BN/ReLU, conv2+skip.
     * parentGpuNs overlaps every child and contains the diagnostic synchronization,
     * gaps and query overhead; do not add it to children or require exact sums. OFF/ON
     * time differences need paired controls; production end-to-end A/B keeps this OFF.
     * queryRead wall/CPU occurs after the original fence and within dispatchWallNs;
     * unavailable CPU is -1 with its flag zero. Segment timestamps use the queue's
     * valid-bit mask (wrap-safe for intervals shorter than one timestamp wrap period).
     * Negative segment/parent GPU durations mean unavailable. No new wait is added. */
    external fun readDetailedKernelProfile(out: LongArray): Boolean

    /** Experimental equivalent CPU preparation; false on create and engine-wide.
     * ON classifies each tap as it is generated and still scans the complete feature
     * tensor. Arithmetic guards, fallback and sampling stay unchanged. When ON,
     * pool tapPrepareNs includes classification; classifyArithmeticNs is zero. */
    external fun setFusedPoolTapPrepare(enabled: Boolean): Boolean

    /** Independent GPU scheduling candidates; false/0/0 on create. [graphFixedSpiral]
     * selects the exact integer offset table only for radius=4 in buildGraph, graph+spline
     * and block1; all other radii retain the original shader. [conv1Lanes]/[conv2Lanes]
     * accept 0 (the existing call's width) or 64, and affect only fused block1.
     * Engine-wide across configure/selectSlot, reset by destroy/create. Invalid widths
     * leave all three flags unchanged. First enable creates a separate graph pipeline;
     * warm it before timing. Setters cannot overlap a synchronous native run. */
    external fun setBlock1GpuCandidates(graphFixedSpiral: Boolean, conv1Lanes: Int, conv2Lanes: Int): Boolean

    /** First three entries are graphFixedSpiral (0/1), conv1Lanes and conv2Lanes.
     * A short array is rejected without modification; any larger tail is preserved. */
    external fun readBlock1GpuCandidates(out: IntArray): Boolean

    /** Exact-shape GPU candidate, false on create; persists across configure/selectSlot.
     * Only fused block1 at 128 lanes opts into static integer channel/tail constants:
     * conv1 19->16, original width 19, BN/ReLU tail; conv2 16->16, original width 19,
     * skip tail. Every other shape/lane width keeps the dynamic shader. Radius,
     * positions, neighbor/input accumulation order and FP32 expressions stay unchanged.
     * First enable lazily creates both pipelines; warm before measuring. No effect on
     * graph construction, unfused runs, deep layers or the other candidate flags. */
    external fun setBlock1StaticChannels(enabled: Boolean): Boolean
    /** Independent exact-coordinate cache and layer2 shader candidates; defaults off.
     * Layer2 mode: 0 original, 1 static 64 lanes, 2 packed 128 lanes, 3 fused tails, 4 four-channel vectors, 5 first-convolution BN/ReLU fusion only, 6 second-convolution residual tail fusion only, 7 first-convolution root layout only. */
    external fun setFollowThroughCandidates(poolTapCache: Boolean, layer2Mode: Int): Boolean
    /** Thirteen cumulative actual cache/static-layer2/packed-layer2/borrowed-pool/fused-layer2/validated-pool/vec4-layer2/vector-tap/first-fused-layer2/second-fused-layer2/vector-arithmetic/conv1-root-layout/deep-pool-image
     * entries (six through twelve-element legacy reads retain their prefix); read outside timed batches. */
    external fun readFollowThroughUsage(out: LongArray): Boolean
    external fun setResidentPoolEvents(enabled: Boolean): Boolean
    external fun setValidatedPoolHandoff(enabled: Boolean): Boolean
    external fun setVectorizedPoolTaps(enabled: Boolean): Boolean
    external fun setVectorizedPoolArithmetic(enabled: Boolean): Boolean

    /** Equivalent integer/NEON finite classification for resident block1 output only.
     * The complete active tensor is still checked before pool handoff; invalidate,
     * failure, output transport and all other validation stay unchanged. False on
     * create, engine-wide across configure/selectSlot; no effect on Java-output runs. */
    external fun setBlockOutputFiniteCheckMode(enabled: Boolean): Boolean

    /** Independent equivalent finite check for the active poolImage event tensor,
     * only when copied from a resident block1 handoff. Copies, token consumption,
     * event-before-feature/position failure order, exception text, and detailed
     * eventValidation timing stay unchanged. Java event-input and feature/position
     * checks retain the original loops. False on create; engine-wide across slots. */
    external fun setPoolEventFiniteCheckMode(enabled: Boolean): Boolean

    /** Debug-only single-value fault injection into a ready, fenced, host-visible
     * resident block1 output. All state/range checks precede the write. [index] may
     * address inactive padding up to the current slot's configured node capacity;
     * allocator-only spare capacity is excluded. Writes raw [bits], invalidates then
     * flushes the mapped buffer, and leaves the token for the real pool to consume.
     * Release builds reject the hook. Failure reason is available in [lastError]. */
    external fun patchResidentBlock1ForTest(nodeCount: Int, index: Int, bits: Int): Boolean

    /** Debug-only, stateless differential hook for the resident block1 finite checker.
     * 1 = finite, 0 = NaN/Inf, -1 = invalid range or unavailable hook (see lastError).
     * Validates exactly the [offset, offset+count) range without modifying the array;
     * count=0 is finite. Does not require/create an engine or change any mode. */
    external fun blockOutputFiniteCheckForTest(
        values: FloatArray, offset: Int, count: Int, vectorized: Boolean,
    ): Int

    /** Experimental per-slot descriptor sets. False retains the shared sets rewritten on
     * every slot change. Mode changes refresh bindings; defaults to false on create. */
    external fun setResidentDescriptors(enabled: Boolean): Boolean

    /** Reset cumulative host descriptor counters without changing buffers or bindings. */
    external fun resetDescriptorStats(): Boolean

    /** select calls, actual switches, select ns, update calls, written bindings, update ns,
     * number of allocated private descriptor pools. Timers include no GPU execution. */
    external fun readDescriptorStats(out: LongArray): Boolean

    /** Debug tests only: fail the next private descriptor pool allocation before Vulkan
     * allocation. One-shot, disabled on create; release builds reject this test hook. */
    external fun failNextDescriptorAllocationForTest(): Boolean

    /**
     * Switches the engine's current layer slot. All of configure / uploadWeights /
     * uploadOffsetLut / uploadBlock1Params / uploadLayerParams / configurePool state belongs
     * to the current slot and stays resident while another slot is selected; slot 0 is the
     * initial one. Lets a pipeline keep every stage configured and uploaded across windows.
     */
    external fun selectSlot(id: Int): Boolean

    /**
     * Fills every node-output buffer with NaN, so an element a kernel fails to write shows
     * up as NaN instead of as the previous run's (correct) value. Call before a run whose
     * output is about to be asserted bit-identical to another kernel's.
     */
    external fun poisonOutputs(): Boolean

    /** engine wall, host prepare/upload, dispatch wall, GPU command, host readback (ns). */
    external fun readTimings(stage: Int, out: LongArray): Boolean
}
