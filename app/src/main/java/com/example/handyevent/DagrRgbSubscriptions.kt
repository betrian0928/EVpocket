package com.example.handyevent

internal enum class DagrRgbDemand { NONE, METADATA, COLOR }

/** Owns only this runtime's listeners; removes the old route before subscribing to the new one. */
internal class DagrRgbSubscriptions(
    private val metadata: (Boolean) -> Unit,
    private val color: (Boolean) -> Unit,
) : AutoCloseable {
    private var current = DagrRgbDemand.NONE
    private var closed = false
    @Synchronized fun update(next: DagrRgbDemand) {
        if (closed || next == current) return
        when (current) {
            DagrRgbDemand.METADATA -> metadata(false)
            DagrRgbDemand.COLOR -> color(false)
            DagrRgbDemand.NONE -> Unit
        }
        current = DagrRgbDemand.NONE
        when (next) {
            DagrRgbDemand.METADATA -> metadata(true)
            DagrRgbDemand.COLOR -> color(true)
            DagrRgbDemand.NONE -> Unit
        }
        current = next
    }
    @Synchronized override fun close() {
        update(DagrRgbDemand.NONE)
        closed = true
    }
}
