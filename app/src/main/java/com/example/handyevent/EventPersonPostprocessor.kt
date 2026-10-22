package com.example.handyevent

import kotlin.math.max
import kotlin.math.min

/** Decoder for the bundled person-only YOLO export, [cx,cy,w,h,score] x anchors.
 * Its existing input contract is 1280x720 events -> 384x216, centered in 384x640.
 * Returns source-camera coordinates only; these boxes have no RGB-camera spatial mapping.
 */
internal object EventPersonPostprocessor {
    fun decode(pred: Array<FloatArray>, confidenceThreshold: Float = 0.3f,
        iouThreshold: Float = 0.45f, maxCandidates: Int = 300): List<AlgorithmDetection> {
        require(confidenceThreshold.isFinite() && confidenceThreshold in 0f..1f)
        require(iouThreshold.isFinite() && iouThreshold in 0f..1f && maxCandidates > 0)
        require(pred.size == 5 && pred.all { it.size == pred[0].size }) {
            "Person YOLO output must be five equal-length channel arrays"
        }
        require(pred.all { channel -> channel.all { it.isFinite() } }) { "Non-finite person YOLO output" }
        val candidates = ArrayList<Candidate>()
        for (i in pred[0].indices) {
            val rawScore = pred[4][i]
            // The measured ORT ARM sigmoid can produce -5.9604645e-8. Permit only
            // one float ULP at 1.0 around the mathematical range, then clamp that fringe.
            // Raw tensor parity is checked BEFORE this; the 0.3 detection threshold is unchanged.
            val roundoff = Math.ulp(1f)
            require(rawScore >= -roundoff && rawScore <= 1f + roundoff) {
                "Person YOLO score is not a probability: $rawScore at anchor $i"
            }
            val score = rawScore.coerceIn(0f, 1f)
            if (score < confidenceThreshold || pred[2][i] <= 0f || pred[3][i] <= 0f) continue
            val x1 = pred[0][i] - pred[2][i] / 2f
            val y1 = pred[1][i] - pred[3][i] / 2f
            val x2 = pred[0][i] + pred[2][i] / 2f
            val y2 = pred[1][i] + pred[3][i] / 2f
            if (!x1.isFinite() || !y1.isFinite() || !x2.isFinite() || !y2.isFinite()) continue
            val inverseScale = 1f / 0.3f
            val box = AlgorithmBox((x1 * inverseScale).coerceIn(0f, 1280f),
                ((y1 - 212f) * inverseScale).coerceIn(0f, 720f),
                (x2 * inverseScale).coerceIn(0f, 1280f),
                ((y2 - 212f) * inverseScale).coerceIn(0f, 720f))
            if (box.x2 <= box.x1 || box.y2 <= box.y1) continue
            candidates.add(Candidate(i, score, x1, y1, x2, y2, box))
        }
        // Apply the safety cap AFTER ranking every anchor, not after scanning the first 300.
        val ordered = candidates.sortedWith(compareByDescending<Candidate> { it.score }.thenBy { it.anchor })
            .take(maxCandidates)
        val kept = ArrayList<Candidate>()
        for (candidate in ordered) {
            if (kept.none { iou(candidate, it) > iouThreshold }) kept.add(candidate)
        }
        return kept.map { AlgorithmDetection(0, "person", it.score, it.sourceBox) }
    }

    private class Candidate(val anchor: Int, val score: Float, val x1: Float, val y1: Float,
        val x2: Float, val y2: Float, val sourceBox: AlgorithmBox)

    private fun iou(a: Candidate, b: Candidate): Double {
        val width = max(0.0, min(a.x2.toDouble(), b.x2.toDouble()) - max(a.x1.toDouble(), b.x1.toDouble()))
        val height = max(0.0, min(a.y2.toDouble(), b.y2.toDouble()) - max(a.y1.toDouble(), b.y1.toDouble()))
        val intersection = width * height
        val areaA = (a.x2.toDouble() - a.x1) * (a.y2.toDouble() - a.y1)
        val areaB = (b.x2.toDouble() - b.x1) * (b.y2.toDouble() - b.y1)
        return intersection / (areaA + areaB - intersection + 1e-9)
    }
}
