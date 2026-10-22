package com.example.handyevent

/**
 * Shared aggregation for the multi-scale detector: each event is touched once, at the
 * finest tile size, and every coarser scale is derived by an exact reduction.
 *
 * Exactness is the point, not an optimisation detail. A parent tile of size 2T covers four
 * children of size T, and for any pixel x: x mod 2T = (x mod T) + T * ((x div T) mod 2).
 * Summed over a child tile that is localSum(parent) += localSum(child) + T * (childIndex
 * parity) * count(child) -- integer arithmetic throughout, so a scheduler fed from this
 * pyramid produces bit-identical descriptors to one that aggregated the raw events itself.
 * Without that property, the phone's four scales would each re-scan the event stream
 * (~0.17 us/event per scale), which at the camera's 50-150 MEv/s envelope is the
 * difference between one core and six.
 */
class SslaLiteScalePyramid(
    private val sensorWidth: Int,
    private val sensorHeight: Int,
    val baseTileSize: Int = 4,
    val scaleCount: Int = 4
) {
    class ScaleRows(capacity: Int) {
        var rowCount = 0
        val tileIndices = IntArray(capacity)
        val counts = LongArray(capacity)
        val polaritySums = LongArray(capacity)
        val localXSums = LongArray(capacity)
        val localYSums = LongArray(capacity)
        val minTimestampsUs = LongArray(capacity)
    }

    val tilesX = IntArray(scaleCount)
    val tilesY = IntArray(scaleCount)
    private val tileCounts = IntArray(scaleCount)

    private val counts: Array<LongArray>
    private val polarity: Array<LongArray>
    private val localX: Array<LongArray>
    private val localY: Array<LongArray>
    private val minTs: Array<LongArray>
    /** Generation marks make per-window reset O(touched) instead of O(grid). */
    private val touchedGen: Array<IntArray>
    private val touchedList: Array<IntArray>
    private val touchedCount = IntArray(scaleCount)
    private var generation = 1

    init {
        require(baseTileSize > 0 && scaleCount > 0)
        var tile = baseTileSize
        for (scale in 0 until scaleCount) {
            tilesX[scale] = 1 + (sensorWidth - 1) / tile
            tilesY[scale] = 1 + (sensorHeight - 1) / tile
            tileCounts[scale] = tilesX[scale] * tilesY[scale]
            tile *= 2
        }
        counts = Array(scaleCount) { LongArray(tileCounts[it]) }
        polarity = Array(scaleCount) { LongArray(tileCounts[it]) }
        localX = Array(scaleCount) { LongArray(tileCounts[it]) }
        localY = Array(scaleCount) { LongArray(tileCounts[it]) }
        minTs = Array(scaleCount) { LongArray(tileCounts[it]) }
        touchedGen = Array(scaleCount) { IntArray(tileCounts[it]) }
        touchedList = Array(scaleCount) { IntArray(tileCounts[it]) }
    }

    fun tileSize(scale: Int): Int = baseTileSize shl scale

    /** Accumulates one batch at the base scale. Coordinates must already be in range. */
    fun accumulate(xyp: IntArray, timestampsUs: LongArray, count: Int) {
        val tile = baseTileSize
        val gridX = tilesX[0]
        val marks = touchedGen[0]
        val list = touchedList[0]
        for (index in 0 until count) {
            val packed = xyp[index]
            val x = packed ushr 11
            val y = (packed ushr 1) and 0x3FF
            val tileIndex = (y / tile) * gridX + (x / tile)
            if (marks[tileIndex] != generation) {
                marks[tileIndex] = generation
                list[touchedCount[0]++] = tileIndex
                counts[0][tileIndex] = 0L
                polarity[0][tileIndex] = 0L
                localX[0][tileIndex] = 0L
                localY[0][tileIndex] = 0L
                minTs[0][tileIndex] = Long.MAX_VALUE
            }
            counts[0][tileIndex]++
            polarity[0][tileIndex] += if ((packed and 1) == 1) 1L else -1L
            localX[0][tileIndex] += (x % tile).toLong()
            localY[0][tileIndex] += (y % tile).toLong()
            val ts = timestampsUs[index]
            if (ts < minTs[0][tileIndex]) minTs[0][tileIndex] = ts
        }
    }

    /**
     * Reduces every coarser scale from the base accumulators, fills [sink] (one entry per
     * scale, capacities at least the touched counts), and resets for the next window.
     */
    fun emitAndReset(sink: Array<ScaleRows>) {
        require(sink.size == scaleCount)
        for (scale in 1 until scaleCount) {
            val childTile = tileSize(scale - 1)
            val childGridX = tilesX[scale - 1]
            val parentGridX = tilesX[scale]
            val marks = touchedGen[scale]
            val list = touchedList[scale]
            for (position in 0 until touchedCount[scale - 1]) {
                val child = touchedList[scale - 1][position]
                val childX = child % childGridX
                val childY = child / childGridX
                val parent = (childY shr 1) * parentGridX + (childX shr 1)
                if (marks[parent] != generation) {
                    marks[parent] = generation
                    list[touchedCount[scale]++] = parent
                    counts[scale][parent] = 0L
                    polarity[scale][parent] = 0L
                    localX[scale][parent] = 0L
                    localY[scale][parent] = 0L
                    minTs[scale][parent] = Long.MAX_VALUE
                }
                val childCount = counts[scale - 1][child]
                counts[scale][parent] += childCount
                polarity[scale][parent] += polarity[scale - 1][child]
                // x mod 2T = x mod T + T * ((x div T) mod 2): exact, per the class doc.
                localX[scale][parent] +=
                    localX[scale - 1][child] + childTile.toLong() * (childX and 1) * childCount
                localY[scale][parent] +=
                    localY[scale - 1][child] + childTile.toLong() * (childY and 1) * childCount
                val childMin = minTs[scale - 1][child]
                if (childMin < minTs[scale][parent]) minTs[scale][parent] = childMin
            }
        }
        for (scale in 0 until scaleCount) {
            val rows = sink[scale]
            val touched = touchedCount[scale]
            require(rows.tileIndices.size >= touched) { "sink capacity too small" }
            rows.rowCount = touched
            for (position in 0 until touched) {
                val tileIndex = touchedList[scale][position]
                rows.tileIndices[position] = tileIndex
                rows.counts[position] = counts[scale][tileIndex]
                rows.polaritySums[position] = polarity[scale][tileIndex]
                rows.localXSums[position] = localX[scale][tileIndex]
                rows.localYSums[position] = localY[scale][tileIndex]
                rows.minTimestampsUs[position] = minTs[scale][tileIndex]
            }
            touchedCount[scale] = 0
        }
        generation++
        if (generation == Int.MAX_VALUE) {
            for (scale in 0 until scaleCount) touchedGen[scale].fill(0)
            generation = 1
        }
    }

    fun sinkFor(): Array<ScaleRows> = Array(scaleCount) { ScaleRows(tileCounts[it]) }
}
