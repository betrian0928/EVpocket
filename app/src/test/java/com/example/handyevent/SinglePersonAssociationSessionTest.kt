package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test
import kotlin.math.cos
import kotlin.math.sin

class SinglePersonAssociationSessionTest {
    private val geometry = SensorGeometry(1000, 1000)
    private val roi = CommonViewRoi(7, 4, geometry, geometry,
        AlgorithmBox(0f, 0f, 1000f, 1000f), AlgorithmBox(0f, 0f, 1000f, 1000f))
    private val rgbAnchor = 400_000_000_000_000L
    private val eventAnchorUs = 1_000_000L
    private val hostAnchor = 5_000_000_000L
    private fun motion(t: Double): Pair<Double, Double> =
        (.5 + .19 * sin(1.9 * t + .07 * t * t) + .06 * sin(4.3 * t)) to
            (.5 + .16 * sin(1.13 * t + .11 * t * t) + .04 * cos(3.1 * t))
    private fun box(x: Double, y: Double) = AlgorithmBox((x * 1000 - 30).toFloat(),
        (y * 1000 - 100).toFloat(), (x * 1000 + 30).toFloat(), (y * 1000).toFloat())
    private fun view(ms: Long, unrelated: Boolean = false): IndependentCameraView {
        val rgbMs = ms / 100 * 100
        val eventMs = ms / 80 * 80
        val (ex, ey) = motion(eventMs / 1000.0)
        val t = rgbMs / 1000.0 - .225
        val (x, y) = if (!unrelated) motion(t) else
            (.5 + .22 * sin(t * 2.71 + .13 * t * t)) to (.5 + .18 * cos(t * 1.37))
        val rgb = RgbDetectionObservation(7, rgbAnchor + rgbMs * 1_000_000,
            RgbTimestampSource.REALTIME, geometry,
            listOf(AlgorithmDetection(1, "pedestrian", .9f, box(.8 * x + .15 * y + .04, -.15 * x + .85 * y + .14))), 10)
        val centreUs = eventAnchorUs + eventMs * 1000
        val event = AlgorithmFrame("event-person", 4, centreUs - 40_000, centreUs + 40_000, geometry,
            listOf(AlgorithmDetection(0, "person", .9f, box(ex, ey))), 80)
        return IndependentCameraView(AlgorithmPhase.RUNNING, "independent", rgb, event)
    }
    private fun run(session: SinglePersonAssociationSession, untilMs: Long = 12_000,
        unrelated: Boolean = false): SinglePersonAssociationSession.State {
        var state: SinglePersonAssociationSession.State? = null
        for (ms in 0L..untilMs step 20) {
            state = session.update(view(ms, unrelated), roi, hostAnchor + ms * 1_000_000)
            if (ms < 5_000 || unrelated) assertNull("Premature/unrelated identity at $ms ms: $state", state.predictedId)
            assertTrue(state.rgbSamples <= 256 && state.eventSamples <= 256)
        }
        return state!!
    }

    @Test fun learnsFromAsynchronousDetectorResultsAndMaintainsOnlyPredictedIdentity() {
        val session = SinglePersonAssociationSession()
        val learned = run(session)
        assertEquals(SinglePersonAssociationSession.Phase.PREDICTED_ASSOCIATION, learned.phase)
        assertNotNull(learned.predictedId)
        assertNotNull(learned.hypothesis)
        for (ms in 12_020L..13_000 step 20) {
            assertEquals(learned.predictedId, session.update(view(ms), roi, hostAnchor + ms * 1_000_000).predictedId)
        }
    }

    @Test fun repeatedCachedResultsDoNotAccumulateEvidenceAndEventuallyWithdrawIdentity() {
        val session = SinglePersonAssociationSession()
        val learned = run(session)
        val snapshot = view(12_000)
        val repeated = session.update(snapshot, roi, hostAnchor + 12_100_000_000)
        assertEquals(learned.rgbSamples, repeated.rgbSamples)
        assertEquals(learned.eventSamples, repeated.eventSamples)
        val expired = session.update(snapshot, roi, hostAnchor + 12_800_000_000)
        assertNull(expired.predictedId)
        assertEquals(SinglePersonAssociationSession.Phase.WAITING, expired.phase)
    }

    @Test fun additionalPersonOrMissingDetectionImmediatelyWithdrawsCorrespondence() {
        for (extra in listOf(true, false)) {
            val session = SinglePersonAssociationSession()
            assertNotNull(run(session).predictedId)
            val next = view(12_100)
            val detections = if (extra) next.event!!.detections + AlgorithmDetection(0, "person", .9f, box(.3, .4)) else emptyList()
            val result = session.update(next.copy(event = next.event!!.copy(detections = detections)), roi,
                hostAnchor + 12_100_000_000)
            assertNull(result.predictedId)
            assertEquals(0, result.eventSamples)
            assertEquals(0, result.rgbSamples)
        }
    }

    @Test fun regionChangeWithdrawsPredictionAndRawDetectionsRemainOwnedByTheirSources() {
        val session = SinglePersonAssociationSession()
        assertNotNull(run(session).predictedId)
        val raw = view(12_100)
        val changed = roi.copy(rgb = AlgorithmBox(20f, 20f, 980f, 980f))
        val state = session.update(raw, changed, hostAnchor + 12_100_000_000)
        assertNull(state.predictedId)
        assertEquals(1, raw.rgb!!.detections.size)
        assertEquals(1, raw.event!!.detections.size)
        assertNull(session.update(raw, null, hostAnchor + 12_120_000_000).predictedId)
    }

    @Test fun backwardSensorTimeRequiresNewSourceGenerationNotAQuietResetOrRoiChange() {
        val session = SinglePersonAssociationSession()
        run(session, untilMs = 2_000)
        val old = view(1_000)
        assertEquals(SinglePersonAssociationSession.Phase.REJECTED,
            session.update(old, roi, hostAnchor + 2_100_000_000).phase)
        val changedRoi = roi.copy(rgb = AlgorithmBox(20f, 20f, 980f, 980f))
        assertEquals(SinglePersonAssociationSession.Phase.REJECTED,
            session.update(view(2_200), changedRoi, hostAnchor + 2_200_000_000).phase)
        val next = view(2_300)
        val reset = next.copy(rgb = next.rgb!!.copy(streamGeneration = 8), event = next.event!!.copy(streamGeneration = 5))
        assertEquals(SinglePersonAssociationSession.Phase.COLLECTING,
            session.update(reset, roi.copy(rgbGeneration = 8, eventGeneration = 5), hostAnchor + 2_300_000_000).phase)
    }

    @Test fun differentMotionAndUnverifiedClocksDoNotProduceAnIdentity() {
        run(SinglePersonAssociationSession(), unrelated = true)
        val v = view(0)
        val session = SinglePersonAssociationSession()
        assertEquals(SinglePersonAssociationSession.Phase.REJECTED,
            session.update(v.copy(rgb = v.rgb!!.copy(timestampSource = RgbTimestampSource.UNKNOWN)), roi, hostAnchor).phase)
        assertEquals(SinglePersonAssociationSession.Phase.REJECTED,
            session.update(v.copy(event = v.event!!.copy(windowStartTimestampUs = 1, windowEndTimestampUs = Long.MAX_VALUE)),
                roi, hostAnchor + 1).phase)
    }
}
