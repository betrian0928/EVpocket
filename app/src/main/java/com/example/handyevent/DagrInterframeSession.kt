package com.example.handyevent

/** One RGB epoch, consumed by a single inference worker. Times are not rescaled per prefix. */
internal class DagrInterframeSession(
    private val pipeline: DagrEventPipeline,
    private val capacity: Int = 150_000,
    private val clock: () -> Long = System::nanoTime,
    private val fastOperators: Boolean = false,
) {
    data class Update(
        val rgbVersion: Long, val eventCutoffUs: Long, val dataCutoffHostNs: Long,
        val startedHostNs: Long, val completedHostNs: Long,
        val event: DagrEventResult, val detections: List<DagrDetection>,
        val prefixStats: LongArray,
    )
    private val positions = FloatArray(Math.multiplyExact(capacity, 3))
    private val polarity = FloatArray(capacity)
    private var count = 0
    private var version = Long.MIN_VALUE
    private var originUs = 0L
    private var captureHostNs = 0L
    private var lastEventUs = Long.MIN_VALUE
    private var lastCutoffUs = Long.MIN_VALUE
    private var image: DagrRgbResult? = null
    private var updates = 0

    @Synchronized fun begin(rgbVersion: Long, eventOriginUs: Long, rgbCaptureHostNs: Long, rgb: DagrRgbResult) {
        require(rgbVersion > version) { "RGB versions must increase; stale epochs cannot replace current state" }
        require(eventOriginUs >= 0 && rgbCaptureHostNs >= 0)
        require(rgb.features.size == 5 && rgb.heads.size == 2) { "Complete RGB feature and head cache required" }
        // Own the cache: producer mutation must not silently change a frame mid-epoch.
        image = rgb.copy(features = rgb.features.map { it.copy(values = it.values.copyOf()) },
            heads = rgb.heads.map { it.copy(cls = it.cls.copyOf(), reg = it.reg.copyOf(), obj = it.obj.copyOf()) })
        version = rgbVersion; originUs = eventOriginUs; captureHostNs = rgbCaptureHostNs
        count = 0; updates = 0; lastEventUs = eventOriginUs; lastCutoffUs = eventOriginUs - 1
        pipeline.interframePrefixReuse = false
    }

    @Synchronized fun append(rgbVersion: Long, pos: FloatArray, pol: FloatArray) {
        check(image != null && rgbVersion == version) { "No matching RGB epoch" }
        require(pos.size == pol.size * 3 && pol.size <= capacity - count) { "Invalid batch or epoch capacity exceeded" }
        var last = lastEventUs
        // Validate the entire batch before mutating state.
        for (i in pol.indices) {
            require(pol[i] == -1f || pol[i] == 1f)
            require(pos[3*i].isFinite() && pos[3*i] >= 0f && pos[3*i] < 1f)
            require(pos[3*i+1].isFinite() && pos[3*i+1] >= 0f && pos[3*i+1] < 1f)
            val t = eventUs(pos[3*i+2])
            require(t >= last && t >= originUs && t <= originUs + 50_000L)
            require(t > lastCutoffUs) { "Late events require reset or an explicit replay, never silent omission" }
            last = t
        }
        pos.copyInto(positions, count*3); pol.copyInto(polarity, count)
        count += pol.size; lastEventUs = last
    }

    @Synchronized fun advance(rgbVersion: Long, cutoffUs: Long,
        observer: ((DagrEventStageOutput) -> Unit)? = null): Update {
        val rgb = checkNotNull(image)
        require(rgbVersion == version && cutoffUs > lastCutoffUs)
        require(cutoffUs in originUs..originUs+50_000L && lastEventUs <= cutoffUs)
        val started = clock()
        pipeline.interframePrefixReuse = updates > 0
        // Whole-prefix API is the oracle-compatible boundary. The GPU skips verified old
        // block1 rows; deeper stages remain complete in this first candidate.
        val event = try {
            pipeline.run(positions.copyOf(count*3), polarity.copyOf(count), rgb,
                block1StaticChannelsMode=fastOperators, layer2ShaderMode=if(fastOperators)6 else 0,
                observer = observer)
        } catch (failure: Throwable) {
            image = null; pipeline.interframePrefixReuse = false
            throw failure
        }
        val heads = event.heads.zip(rgb.heads).map { (a,b) -> DagrHeadPostprocessor.fuseAligned(a,b) }
        val detections = DagrHeadPostprocessor.decode(heads,320,215,confidenceThreshold=.3f)
        val stats = if (count == 0) longArrayOf(0,0,0) else DagrGraphNative.block1PrefixStats()
        lastCutoffUs = cutoffUs; updates++
        return Update(version,cutoffUs,captureHostNs+(cutoffUs-originUs)*1000L,
            started,clock(),event,detections,stats)
    }

    companion object {
        fun eventUs(t: Float): Long {
            require(t.isFinite() && t >= 0f && t <= 1f)
            return (t * 1_000_000f + 1e-3f).toLong()
        }
    }
}
