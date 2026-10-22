package com.example.handyevent

import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/** One scale's raw NCHW maps, with batch size one. Arrays are borrowed for the call. */
internal data class DagrHeadScale(
    val height: Int,
    val width: Int,
    val stride: Int,
    val classes: Int,
    val cls: FloatArray,
    val reg: FloatArray,
    val obj: FloatArray,
) {
    init {
        require(height > 0 && width > 0 && stride > 0 && classes > 0)
        val cells = Math.multiplyExact(height, width)
        require(cls.size == Math.multiplyExact(cells, classes))
        require(reg.size == Math.multiplyExact(cells, 4) && obj.size == cells)
        require(cls.all { it.isFinite() } && reg.all { it.isFinite() } && obj.all { it.isFinite() })
    }
}

/** A model-space result. Coordinates are not clipped or mapped between sensors. */
internal data class DagrDetection(
    val classId: Int,
    val score: Float,
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val anchorIndex: Int,
)

/**
 * Evaluation semantics from upstream dagr.py / model/utils.py.
 *
 * Upstream's confidence MASK uses objectness * classProbability^2, although the reported
 * score is objectness * classProbability. Keep that behavior for checkpoint parity.
 * With filtering=false upstream returns every anchor, without applying NMS.
 * Equal-score NMS ties use anchor order here; upstream CPU/CUDA tie order can differ.
 */
internal object DagrHeadPostprocessor {
    /**
     * Add corresponding logits BEFORE sigmoid and box decoding. Both inputs MUST already
     * describe the same image plane, time pairing and grid. This is the official aligned
     * DAGr baseline, not an association operation for uncalibrated cameras.
     */
    fun fuseAligned(event: DagrHeadScale, image: DagrHeadScale): DagrHeadScale {
        require(event.height == image.height && event.width == image.width &&
            event.stride == image.stride && event.classes == image.classes)
        fun sum(a: FloatArray, b: FloatArray) = FloatArray(a.size) { a[it] + b[it] }
        return DagrHeadScale(event.height, event.width, event.stride, event.classes,
            sum(event.cls, image.cls), sum(event.reg, image.reg), sum(event.obj, image.obj))
    }

    fun decode(
        scales: List<DagrHeadScale>,
        modelWidth: Int,
        modelHeight: Int,
        confidenceThreshold: Float = 0.001f,
        nmsThreshold: Float = 0.65f,
        filtering: Boolean = true,
    ): List<DagrDetection> {
        require(modelWidth > 0 && modelHeight > 0)
        require(confidenceThreshold.isFinite() && confidenceThreshold in 0f..1f)
        require(nmsThreshold.isFinite() && nmsThreshold in 0f..1f)
        require(scales.isEmpty() || scales.all { it.classes == scales[0].classes })
        val candidates = ArrayList<DagrDetection>()
        var baseAnchor = 0
        for (scale in scales) {
            val cells = scale.height * scale.width
            for (cell in 0 until cells) {
                var label = 0
                var classProbability = sigmoid(scale.cls[cell])
                for (c in 1 until scale.classes) {
                    val p = sigmoid(scale.cls[c * cells + cell])
                    if (p > classProbability) { classProbability = p; label = c }
                }
                val score = sigmoid(scale.obj[cell]) * classProbability
                if (filtering && score * classProbability < confidenceThreshold) continue
                val cx = (scale.reg[cell] + (cell % scale.width).toFloat()) * scale.stride
                val cy = (scale.reg[cells + cell] + (cell / scale.width).toFloat()) * scale.stride
                val w = exp(scale.reg[2 * cells + cell]) * scale.stride
                val h = exp(scale.reg[3 * cells + cell]) * scale.stride
                val x1 = cx - w / 2f
                val y1 = cy - h / 2f
                // Match upstream's in-place cxcywh -> xyxy arithmetic order.
                val x2 = w + x1
                val y2 = h + y1
                // Keep the same short-circuit checks without boxing four floats per candidate.
                require(x1.isFinite() && y1.isFinite() && x2.isFinite() && y2.isFinite()) {
                    "Non-finite decoded box at anchor ${baseAnchor + cell}"
                }
                candidates.add(DagrDetection(label, score, x1, y1, x2, y2, baseAnchor + cell))
            }
            baseAnchor = Math.addExact(baseAnchor, cells)
        }
        if (!filtering) return candidates
        // Reproduce upstream's coordinate-offset NMS, including out-of-frame boxes.
        // Replacing this with independent per-class NMS would change that edge case.
        val classOffset = (max(modelWidth, modelHeight).toLong() + 1).toFloat()
        val ordered = candidates.sortedWith(compareByDescending<DagrDetection> { it.score }
            .thenBy { it.anchorIndex })
        val kept = ArrayList<DagrDetection>()
        for (candidate in ordered) {
            if (kept.none { offsetIou(candidate, it, classOffset) > nmsThreshold }) kept.add(candidate)
        }
        return kept
    }

    private fun sigmoid(x: Float): Float = 1f / (1f + exp(-x))

    private fun offsetIou(a: DagrDetection, b: DagrDetection, offset: Float): Float {
        val da = a.classId * offset
        val db = b.classId * offset
        val ax1 = a.x1 + da; val ay1 = a.y1 + da
        val ax2 = a.x2 + da; val ay2 = a.y2 + da
        val bx1 = b.x1 + db; val by1 = b.y1 + db
        val bx2 = b.x2 + db; val by2 = b.y2 + db
        val intersection = max(0f, min(ax2, bx2) - max(ax1, bx1)) *
            max(0f, min(ay2, by2) - max(ay1, by1))
        val union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
        return if (union > 0f) intersection / union else 0f
    }
}
