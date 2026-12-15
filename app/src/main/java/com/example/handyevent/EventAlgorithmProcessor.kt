package com.example.handyevent

/**
 * The live pipeline's algorithm hook (EventDetector, VibrationFrequencyProcessor, run by AlgorithmCoordinator). It stays
 * app-internal; the result types it reports (AlgorithmContracts.kt) moved to :core with the layer code.
 */
internal interface EventAlgorithmProcessor : AutoCloseable {
    fun processEvents(xyp: IntArray, timestamps: IntArray, count: Int, streamGeneration: Long)
    fun reset()
    fun metricsSnapshot(): AlgorithmEngineMetrics
}
