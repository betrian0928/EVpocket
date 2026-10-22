package com.example.handyevent

/** Per-topology host metadata, shared only by feature copies of a pipeline graph.
 * The exact-size edge array is borrowed read-only, as required by stage observers too.
 * A new pooled graph gets a new cache; no window-global retention or cross-run reuse.
 * Pipeline run/close are serialized, so this cache needs no separate synchronization. */
internal class DagrGraphDegreeCache {
    private var previousEdges: IntArray? = null
    private var previousNodes = -1
    private var previousCount = -1
    private var maximum = 0
    internal var calculations = 0
        private set

    fun maximumIncoming(edges: IntArray, nodeCount: Int, edgeCount: Int): Int {
        require(nodeCount > 0 && edgeCount >= 0 && edges.size.toLong() == 2L * edgeCount)
        if (edges === previousEdges && nodeCount == previousNodes && edgeCount == previousCount) return maximum
        val degree = IntArray(nodeCount)
        // Preserve configureForGraph's destination-half convention and integer count order.
        for (e in 0 until edgeCount) degree[edges[edgeCount + e]]++
        val result = degree.maxOrNull() ?: 0
        // Publish only after a complete successful scan.
        maximum = result
        previousEdges = edges; previousNodes = nodeCount; previousCount = edgeCount
        calculations++
        return result
    }
}
