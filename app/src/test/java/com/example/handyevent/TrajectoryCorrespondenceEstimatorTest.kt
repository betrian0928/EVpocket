package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test
import kotlin.math.cos
import kotlin.math.sin

class TrajectoryCorrespondenceEstimatorTest {
    private val estimator = TrajectoryCorrespondenceEstimator()
    private val eventAnchor = 1_000_000_000L
    private val rgbAnchor = 400_000_000_000_000L
    private val affine = TrajectoryCorrespondenceEstimator.Affine(.8, .15, .04, -.15, .85, .14)
    private fun motion(t: Double): Pair<Double, Double> =
        (.5 + .19 * sin(1.9 * t + .07 * t * t) + .06 * sin(4.3 * t)) to
            (.5 + .16 * sin(1.13 * t + .11 * t * t) + .04 * cos(3.1 * t))

    private fun event(start: Int = 0, count: Int = 113, path: (Double) -> Pair<Double, Double> = ::motion): ObjectTrajectory =
        ObjectTrajectory(4, (start until start + count).map { i ->
            val (x, y) = path(i * .08)
            ObjectTrajectory.Point(eventAnchor + i * 80_000_000L, x, y)
        })
    private fun rgb(start: Int = 0, count: Int = 91, shift: Double = .225,
        path: (Double) -> Pair<Double, Double> = ::motion,
        transform: TrajectoryCorrespondenceEstimator.Affine = affine,
    ): ObjectTrajectory = ObjectTrajectory(7, (start until start + count).map { i ->
        val (x, y) = path(i * .1 - shift)
        val (u, v) = transform.map(x, y)
        // Small deterministic detector-coordinate perturbation, not an exact copied fit.
        ObjectTrajectory.Point(rgbAnchor + i * 100_000_000L, u + .0003 * sin(i * 3.7), v + .0003 * cos(i * 2.3))
    })

    @Test fun irregularMotionRecoversIndependentClocksAndSpatialMapThenNeedsNewData() {
        val result = estimator.estimate(event(), rgb())
        assertEquals(TrajectoryCorrespondenceEstimator.Outcome.HYPOTHESIS, result.outcome)
        val h = result.hypothesis!!
        assertEquals(225_000_000L, h.relativeShiftNs)
        val expected = affine.map(.35, .62)
        val actual = h.eventToRgb.map(.35, .62)
        assertEquals(expected.first, actual.first, .004)
        assertEquals(expected.second, actual.second, .004)
        assertTrue(h.trainingRms < .004)
        assertTrue(h.validationRms < .004)
        assertTrue(h.trainedPairs > h.validatedPairs)
        assertEquals(rgbAnchor + 725_000_000L, h.rgbTimeForEvent(eventAnchor + 500_000_000L))
        // Replaying the learning observations cannot provide future confirmation.
        assertEquals(TrajectoryCorrespondenceEstimator.Continuation.NEED_MORE_DATA,
            estimator.checkContinuation(h, event(), rgb()).outcome)
        val future = estimator.checkContinuation(h, event(125, 38), rgb(100, 35))
        assertEquals(TrajectoryCorrespondenceEstimator.Continuation.CONSISTENT, future.outcome)
        assertTrue(future.pairs >= 12)
        println("TRAJECTORY_BASELINE_JSON {\"synthetic\":true,\"relativeShiftNs\":${h.relativeShiftNs}," +
            "\"trainingRms\":${h.trainingRms},\"validationRms\":${h.validationRms}," +
            "\"futureRms\":${future.rms},\"physicalAssociationVerified\":false}")
    }

    @Test fun staticAndStraightMotionCannotDetermineTwoDimensionalCorrespondence() {
        val paths = listOf<(Double) -> Pair<Double, Double>>({ .5 to .5 }, { t -> (.4 + t * .015) to (.3 + t * .01) })
        for (path in paths) assertEquals(TrajectoryCorrespondenceEstimator.Outcome.DEGENERATE_MOTION,
            estimator.estimate(event(path = path), rgb(path = path)).outcome)
    }

    @Test fun circularMotionCannotDisambiguateTimeShiftFromSpatialRotation() {
        val path: (Double) -> Pair<Double, Double> = { t -> (.5 + .2 * cos(t)) to (.5 + .2 * sin(t)) }
        val outcome = estimator.estimate(event(path = path), rgb(path = path)).outcome
        assertEquals(TrajectoryCorrespondenceEstimator.Outcome.AMBIGUOUS_TIME_SHIFT, outcome)
    }

    @Test fun unrelatedMovingPersonIsRejectedDespiteMatchingCategoryAndEnoughPoints() {
        val unrelated: (Double) -> Pair<Double, Double> = { t ->
            (.5 + .22 * sin(t * 2.71 + .13 * t * t)) to (.5 + .18 * cos(t * 1.37)) }
        assertEquals(TrajectoryCorrespondenceEstimator.Outcome.INCONSISTENT_MOTION,
            estimator.estimate(event(), rgb(path = unrelated)).outcome)
    }

    @Test fun bestFitAtBoundaryRequiresExpandingSearchInsteadOfClaimingAnEstimate() {
        assertEquals(TrajectoryCorrespondenceEstimator.Outcome.SHIFT_AT_SEARCH_BOUNDARY,
            estimator.estimate(event(), rgb(shift = 1.0)).outcome)
    }

    @Test fun cameraOrTrajectoryChangeInvalidatesFutureEvidence() {
        val h = estimator.estimate(event(), rgb()).hypothesis!!
        val futureEvent = event(125, 38)
        val futureRgb = rgb(100, 35)
        assertEquals(TrajectoryCorrespondenceEstimator.Continuation.WRONG_SOURCE,
            estimator.checkContinuation(h, ObjectTrajectory(5, futureEvent.points), futureRgb).outcome)
        val different = TrajectoryCorrespondenceEstimator.Affine(.6, .1, .05, -.1, .65, .08)
        assertEquals(TrajectoryCorrespondenceEstimator.Continuation.INCONSISTENT,
            estimator.checkContinuation(h, futureEvent, rgb(100, 35, transform = different)).outcome)
    }

    @Test fun missingIntervalsAreNotBridgedAndShortHistoryIsInsufficient() {
        val whole = rgb()
        val gap = ObjectTrajectory(7, whole.points.filter { it.timeNs !in rgbAnchor + 4_000_000_000L..rgbAnchor + 5_000_000_000L })
        assertEquals(TrajectoryCorrespondenceEstimator.Outcome.INSUFFICIENT_HISTORY,
            estimator.estimate(event(), gap).outcome)
        assertEquals(TrajectoryCorrespondenceEstimator.Outcome.INSUFFICIENT_HISTORY,
            estimator.estimate(event(count = 15), rgb(count = 15)).outcome)
    }

    @Test fun trajectoryOwnsItsMetadataAndRejectsInvalidOrUnboundedInput() {
        val borrowed = event().points.toMutableList()
        val owned = ObjectTrajectory(4, borrowed)
        borrowed.clear()
        assertEquals(113, owned.points.size)
        assertThrows(IllegalArgumentException::class.java) { ObjectTrajectory(0, emptyList()) }
        assertThrows(IllegalArgumentException::class.java) { ObjectTrajectory(1,
            listOf(ObjectTrajectory.Point(1, Double.NaN, .5))) }
        assertThrows(IllegalArgumentException::class.java) { ObjectTrajectory(1,
            listOf(ObjectTrajectory.Point(1, .5, .5), ObjectTrajectory.Point(1, .6, .5))) }
        assertThrows(IllegalArgumentException::class.java) { ObjectTrajectory(1,
            listOf(ObjectTrajectory.Point(1, .5, .5), ObjectTrajectory.Point(61_000_000_002, .6, .5))) }
    }
}
