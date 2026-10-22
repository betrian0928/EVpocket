package com.example.handyevent

import kotlin.math.floor

/** CPU reference for DAGr's align_corners=True, zero-padded grid_sample (one image).
 * Node positions must ALREADY be in the RGB model's coordinate plane. This sampler does
 * not estimate camera geometry and must not be used to imply calibration-free fusion.
 */
internal object DagrImageSampling {
    fun sampleAligned(
        feature: FloatArray, channels: Int, featureHeight: Int, featureWidth: Int,
        nodePos: FloatArray, modelHeight: Int, modelWidth: Int,
    ): FloatArray {
        require(channels > 0 && featureHeight > 0 && featureWidth > 0)
        require(modelHeight > 1 && modelWidth > 1 && nodePos.size % 3 == 0)
        val plane = Math.multiplyExact(featureHeight, featureWidth)
        require(feature.size == Math.multiplyExact(plane, channels))
        require(feature.all { it.isFinite() } && nodePos.all { it.isFinite() })
        val n = nodePos.size / 3
        val out = FloatArray(Math.multiplyExact(n, channels))
        for (i in 0 until n) {
            // Retain the upstream normalization then grid_sample unnormalization order.
            val gx = 2f * (nodePos[3 * i] * modelWidth) / (modelWidth - 1) - 1f
            val gy = 2f * (nodePos[3 * i + 1] * modelHeight) / (modelHeight - 1) - 1f
            val x = ((gx + 1f) / 2f) * (featureWidth - 1)
            val y = ((gy + 1f) / 2f) * (featureHeight - 1)
            if (x <= -1f || x >= featureWidth.toFloat() || y <= -1f || y >= featureHeight.toFloat()) continue
            val x0 = floor(x).toInt(); val y0 = floor(y).toInt()
            val x1 = x0 + 1; val y1 = y0 + 1
            val nw = (x1 - x) * (y1 - y)
            val ne = (x - x0) * (y1 - y)
            val sw = (x1 - x) * (y - y0)
            val se = (x - x0) * (y - y0)
            for (c in 0 until channels) {
                val base = c * plane
                var value = 0f
                if (x0 in 0 until featureWidth && y0 in 0 until featureHeight) value += feature[base + y0 * featureWidth + x0] * nw
                if (x1 in 0 until featureWidth && y0 in 0 until featureHeight) value += feature[base + y0 * featureWidth + x1] * ne
                if (x0 in 0 until featureWidth && y1 in 0 until featureHeight) value += feature[base + y1 * featureWidth + x0] * sw
                if (x1 in 0 until featureWidth && y1 in 0 until featureHeight) value += feature[base + y1 * featureWidth + x1] * se
                out[i * channels + c] = value
            }
        }
        return out
    }
}
