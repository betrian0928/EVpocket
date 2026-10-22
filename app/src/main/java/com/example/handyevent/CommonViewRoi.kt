package com.example.handyevent

/** Two independently chosen source-coordinate regions. This is not a camera calibration. */
internal data class CommonViewRoi(
    val rgbGeneration: Long,
    val eventGeneration: Long,
    val rgbGeometry: SensorGeometry,
    val eventGeometry: SensorGeometry,
    val rgb: AlgorithmBox,
    val event: AlgorithmBox,
) {
    init {
        require(rgbGeneration > 0 && eventGeneration > 0)
        require(valid(rgb, rgbGeometry) && valid(event, eventGeometry))
    }

    fun matches(rgbSource: RgbSourceState, eventSource: EventSourceState): Boolean =
        rgbSource.active && eventSource.active && rgbSource.generation == rgbGeneration &&
            eventSource.generation == eventGeneration && eventSource.geometry == eventGeometry

    /** Display candidates only; the original results, model inputs and recordings are untouched. */
    fun filter(view: IndependentCameraView): IndependentCameraView = view.copy(
        rgb = view.rgb?.takeIf { it.streamGeneration == rgbGeneration && it.geometry == rgbGeometry }
            ?.let { it.copy(detections = it.detections.filter { d -> containsCenter(rgb, d.box) }) },
        event = view.event?.takeIf { it.streamGeneration == eventGeneration && it.geometry == eventGeometry }
            ?.let { it.copy(detections = it.detections.filter { d -> containsCenter(event, d.box) }) },
    )

    companion object {
        private fun valid(box: AlgorithmBox, geometry: SensorGeometry): Boolean =
            listOf(box.x1, box.y1, box.x2, box.y2).all(Float::isFinite) &&
                box.x1 >= 0 && box.y1 >= 0 && box.x2 > box.x1 && box.y2 > box.y1 &&
                box.x2 <= geometry.width && box.y2 <= geometry.height

        internal fun containsCenter(roi: AlgorithmBox, box: AlgorithmBox): Boolean {
            if (!listOf(box.x1, box.y1, box.x2, box.y2).all(Float::isFinite) ||
                box.x1 >= box.x2 || box.y1 >= box.y2) return false
            val x = box.x1 / 2f + box.x2 / 2f
            val y = box.y1 / 2f + box.y2 / 2f
            return x >= roi.x1 && x <= roi.x2 && y >= roi.y1 && y <= roi.y2
        }
    }
}
