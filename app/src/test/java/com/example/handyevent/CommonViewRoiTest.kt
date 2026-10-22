package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test

class CommonViewRoiTest {
    private val geometry = SensorGeometry(640, 480)
    private val roi = CommonViewRoi(7, 8, geometry, geometry,
        AlgorithmBox(100f, 80f, 300f, 300f), AlgorithmBox(300f, 100f, 600f, 400f))
    private fun detection(x: Float, y: Float) = AlgorithmDetection(1, "person", .8f,
        AlgorithmBox(x - 20, y - 20, x + 20, y + 20))

    @Test fun eachSourceUsesItsOwnRegionAndRawObservationsArePreserved() {
        val detections = listOf(detection(100f, 80f), detection(200f, 200f), detection(450f, 250f))
        val raw = IndependentCameraView(AlgorithmPhase.RUNNING, "independent",
            RgbDetectionObservation(7, 100, RgbTimestampSource.REALTIME, geometry, detections, 1),
            AlgorithmFrame("event", 8, 10, 20, geometry, detections, 1))
        val filtered = roi.filter(raw)
        assertEquals(detections.take(2), filtered.rgb!!.detections)
        assertEquals(detections.takeLast(1), filtered.event!!.detections)
        assertEquals(3, raw.rgb!!.detections.size)
        assertEquals(3, raw.event!!.detections.size)
        assertEquals(raw.rgb.timestampNs, filtered.rgb.timestampNs)
        assertEquals(raw.event.windowEndTimestampUs, filtered.event.windowEndTimestampUs)
        assertEquals(raw.message, filtered.message)
    }

    @Test fun disconnectOrNewSourceInvalidatesPairEvenWithoutNewResults() {
        val rgb = RgbSourceState(7, true)
        val event = EventSourceState(8, true, geometry)
        assertTrue(roi.matches(rgb, event))
        assertFalse(roi.matches(rgb.copy(active = false), event))
        assertFalse(roi.matches(rgb, event.copy(active = false)))
        assertFalse(roi.matches(rgb.copy(generation = 9), event))
        assertFalse(roi.matches(rgb, event.copy(generation = 9)))
        assertFalse(roi.matches(rgb, event.copy(geometry = SensorGeometry(1280, 720))))
    }

    @Test fun invalidRegionsAndInvalidDetectionBoxesAreRejected() {
        for (bad in listOf(AlgorithmBox(Float.NaN, 0f, 300f, 300f),
            AlgorithmBox(-1f, 0f, 300f, 300f), AlgorithmBox(300f, 0f, 300f, 300f),
            AlgorithmBox(0f, 0f, 641f, 300f))) {
            assertThrows(IllegalArgumentException::class.java) { roi.copy(rgb = bad) }
            assertFalse(CommonViewRoi.containsCenter(roi.rgb,
                AlgorithmBox(Float.NaN, 0f, 200f, 200f)))
        }
        val stale = IndependentCameraView(AlgorithmPhase.RUNNING, "",
            RgbDetectionObservation(70, 100, RgbTimestampSource.REALTIME, geometry, listOf(detection(200f, 200f)), 1))
        assertNull(roi.filter(stale).rgb)
    }
}
