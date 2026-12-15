package com.example.handyevent

/** Fixed sensor-time presentation clock independent of producer batch timing. */
internal class PeriodicPresentationClock {
    var observedFramePeriodUs: Double = 16_667.0
        private set

    private var displayTimestampUs = 0
    private var lastWallNs = 0L
    private var lastInputTimestampUs = 0
    private var remainderUs = 0.0
    private var lastTargetPeriodUs = 0.0
    private var lastInputWallNs = 0L

    fun reset() {
        displayTimestampUs = 0
        lastWallNs = 0L
        lastInputTimestampUs = 0
        remainderUs = 0.0
        lastTargetPeriodUs = 0.0
        lastInputWallNs = 0L
        observedFramePeriodUs = 16_667.0
    }

    fun advance(
        latestInputTimestampUs: Int,
        wallNs: Long,
        targetRefreshHz: Float,
        rate: Float,
        latestFrameMaxExtrapolationUs: Int? = null,
        holdAtInput: Boolean = false
    ): Int {
        if (holdAtInput) {
            // Paused playback: freeze presentation at the newest input. Otherwise the clock
            // keeps running two periods past it and the accumulation window ages the
            // paused frame out to almost nothing within a few refreshes.
            displayTimestampUs = latestInputTimestampUs
            lastWallNs = wallNs
            lastInputTimestampUs = latestInputTimestampUs
            remainderUs = 0.0
            return displayTimestampUs
        }
        val periodUs = 1_000_000.0 / targetRefreshHz.coerceAtLeast(1f)
        val cadenceChanged = periodUs != lastTargetPeriodUs
        if (cadenceChanged) {
            lastTargetPeriodUs = periodUs
            // A 5 Hz frame needs its full 200 ms period immediately, not after an EMA
            // trained at 60 Hz catches up. Keep the sensor-time anchor across the change.
            observedFramePeriodUs = periodUs
            remainderUs = 0.0
        }
        val inputReset = lastInputTimestampUs != 0 &&
            latestInputTimestampUs < lastInputTimestampUs
        if (lastInputWallNs == 0L || latestInputTimestampUs != lastInputTimestampUs || wallNs < lastInputWallNs) {
            lastInputWallNs = wallNs
        }
        if (displayTimestampUs == 0 || inputReset) {
            displayTimestampUs = latestInputTimestampUs
            lastWallNs = wallNs
            lastInputTimestampUs = latestInputTimestampUs
            remainderUs = 0.0
            return displayTimestampUs
        }

        if (latestFrameMaxExtrapolationUs != null) {
            // Live thermal preview samples the newest slice on each paced refresh.
            // A quiet source can age out, but an old frame is never replayed to catch up.
            val quietUs = ((wallNs - lastInputWallNs).coerceAtLeast(0L) / 1_000L)
                .coerceAtMost(latestFrameMaxExtrapolationUs.coerceAtLeast(0).toLong())
            displayTimestampUs = latestInputTimestampUs + quietUs.toInt()
            lastWallNs = wallNs
            lastInputTimestampUs = latestInputTimestampUs
            remainderUs = 0.0
            return displayTimestampUs
        }

        // Preserve the old 50 ms limit at >=60 Hz, but allow three complete periods at
        // lower targets. Clamping every 200 ms refresh to 50 ms otherwise stalls 5 Hz time.
        val maxDeltaUs = maxOf(50_000.0, periodUs * 3.0)
        val wallDeltaUs = if (lastWallNs == 0L) 0.0 else
            ((wallNs - lastWallNs).coerceAtLeast(0L) / 1_000.0).coerceAtMost(maxDeltaUs)
        lastWallNs = wallNs
        lastInputTimestampUs = latestInputTimestampUs
        if (!cadenceChanged && wallDeltaUs in 4_000.0..maxOf(40_000.0, periodUs * 2.4)) {
            observedFramePeriodUs = observedFramePeriodUs * 0.9 + wallDeltaUs * 0.1
        }

        val inputLagUs = latestInputTimestampUs - displayTimestampUs
        if (inputLagUs > periodUs * 3.0) {
            // A resumed USB burst must not leave presentation permanently behind. Keep one
            // complete frame of queued events as safety margin and skip only stale preview time.
            displayTimestampUs = latestInputTimestampUs - periodUs.toInt()
            remainderUs = 0.0
        }
        remainderUs += wallDeltaUs * rate.coerceIn(0.1f, 8f)
        val periods = (remainderUs / periodUs).toInt()
        if (periods > 0) {
            val proposed = displayTimestampUs + (periods * periodUs).toInt()
            // USB transfer completion is bursty. Extrapolating without a bound can run the
            // presentation clock tens of milliseconds past the newest queued event, making
            // every pixel expire for one frame. Playback advances latestInputTimestampUs
            // explicitly through true quiet intervals, so this live cap does not hide them.
            // EventRenderer keeps at least two presentation periods in its effective
            // accumulation window, so this bound permits 120 Hz and 2× catch-up without
            // allowing the visualization to age past every queued event.
            val newestSafeTimestampUs = latestInputTimestampUs + (periodUs * 2.0).toInt()
            displayTimestampUs = minOf(proposed, newestSafeTimestampUs)
            remainderUs -= periods * periodUs
        }
        return displayTimestampUs
    }
}
