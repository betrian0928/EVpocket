package com.example.handyevent

/** A cooling transition must not undo a calibration/user pause, or vice versa. */
internal class ConsumerSuspensionState {
    private var manual = false
    private var thermal = false

    val paused: Boolean @Synchronized get() = manual || thermal
    val pausedByThermal: Boolean @Synchronized get() = thermal
    val pausedManually: Boolean @Synchronized get() = manual

    @Synchronized fun setManual(value: Boolean): Boolean {
        manual = value
        return manual || thermal
    }

    @Synchronized fun setThermal(value: Boolean): Boolean {
        thermal = value
        return manual || thermal
    }
}
