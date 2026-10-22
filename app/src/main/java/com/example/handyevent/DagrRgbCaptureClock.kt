package com.example.handyevent

/** Android REALTIME camera timestamps share elapsedRealtimeNanos, not decode-arrival time.
 * This removes RGB delivery delay only; the USB event clock is still uncalibrated.
 */
internal object DagrRgbCaptureClock {
    fun toHostNs(source: RgbTimestampSource, timestampNs: Long, arrivalHostNs: Long,
                 elapsedNowNs: Long): Long? {
        if (source!=RgbTimestampSource.REALTIME || timestampNs<0 || timestampNs>elapsedNowNs) return null
        val age=elapsedNowNs-timestampNs
        return (arrivalHostNs-age).takeIf { it>=0 }
    }
}
