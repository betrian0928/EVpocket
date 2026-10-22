package com.example.handyevent

/** Severe heat retains paced detection; critical heat suspends cameras and inference. */
internal data class PreviewThermalProfile(val reportedStatus: Int = 0, val tier: Int = 0) {
    val inferencePaused: Boolean get() = tier >= 4
    val cameraPaused: Boolean get() = tier >= 4
    val cameraFps: Int get() = if (tier >= 2) 15 else 30
    val eventFps: Int get() = when { tier >= 4 -> 5; tier == 3 -> 10; tier == 2 -> 15; tier == 1 -> 30; else -> 60 }
    // Only presentation is sampled. Raw recording and algorithm event inputs stay unchanged.
    val previewEventsPerSecond: Double get() = when {
        tier >= 3 -> 300_000.0
        tier == 2 -> 1_000_000.0
        tier == 1 -> 3_000_000.0
        else -> 7_000_000.0
    }
}

/** Worsening is immediate. Recovery needs a continuously cooler ten-second interval.
 * Critical camera shutdown cannot reopen into a still-severe condition.
 */
internal class PreviewThermalGovernor(private val recoveryMs: Long = 10_000L) {
    private var tier = 0
    private var coolSince: Long? = null
    private var lastNow: Long? = null
    fun update(reported: Int, nowMs: Long): PreviewThermalProfile {
        require(reported in 0..6)
        if (lastNow?.let { nowMs < it } == true) coolSince = null
        lastNow = nowMs
        if (reported >= tier) {
            tier = reported
            coolSince = null
        } else if (tier >= 4 && reported >= 3) {
            coolSince = null
        } else {
            val start = coolSince ?: nowMs.also { coolSince = it }
            if (nowMs - start >= recoveryMs) {
                tier = reported
                coolSince = null
            }
        }
        return PreviewThermalProfile(reported, tier)
    }
}
