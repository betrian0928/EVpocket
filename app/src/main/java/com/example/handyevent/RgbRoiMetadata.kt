package com.example.handyevent

/** Geometry only: the ROI editor never retains or converts camera pixels. */
internal data class RgbRoiMetadata(
    val streamGeneration: Long,
    val timestampNs: Long,
    val timestampSource: RgbTimestampSource,
    val geometry: RgbRoiGeometry,
    val previewTransform: RgbPreviewTransform,
) {
    fun observation() = RgbDetectionObservation(streamGeneration, timestampNs, timestampSource,
        geometry.source, emptyList(), 0, previewTransform)
}
