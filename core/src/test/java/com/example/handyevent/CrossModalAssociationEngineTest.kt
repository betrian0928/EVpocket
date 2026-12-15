package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class CrossModalAssociationEngineTest {
    private val geometry = SensorGeometry(1_000, 1_000)

    @Test
    fun coarseRoiAssociatesEventUpdateWithRgbIdentityWithoutProjectingBoxes() {
        val engine = engine()
        val rgb = engine.process(
            batch(
                modality = CrossModalModality.RGB,
                captureUs = 10_000,
                availableUs = 20_000,
                detections = listOf(person(box(260f, 340f, 360f, 540f)))
            )
        )
        val globalId = rgb.tracks.single().globalId

        val eventNativeBox = box(360f, 360f, 460f, 560f)
        val update = engine.process(
            batch(
                modality = CrossModalModality.EVENT,
                captureUs = 30_000,
                availableUs = 35_000,
                detections = listOf(person(eventNativeBox))
            )
        )

        assertEquals(1, update.tracks.size)
        val track = update.tracks.single()
        assertEquals(globalId, track.globalId)
        assertEquals(CrossModalTrackState.RGB_CONFIRMED, track.state)
        assertEquals(eventNativeBox, track.event?.box)
        assertEquals(box(260f, 340f, 360f, 540f), track.rgb?.box)
        assertTrue(update.transitions.any {
            it.type == CrossModalTransitionType.EVENT_TRACK_UPDATED && it.globalId == globalId
        })
    }

    @Test
    fun unmatchedEventCreatesCandidateAndLaterRgbResultConfirmsSameId() {
        val engine = engine()
        val event = engine.process(
            batch(
                modality = CrossModalModality.EVENT,
                captureUs = 50_000,
                availableUs = 60_000,
                detections = listOf(person(box(720f, 300f, 820f, 520f)))
            )
        )
        val provisionalId = event.tracks.single().globalId
        assertEquals(CrossModalTrackState.EVENT_CANDIDATE, event.tracks.single().state)
        assertTrue(event.transitions.any {
            it.type == CrossModalTransitionType.EVENT_CANDIDATE_ALERTED
        })

        // This RGB frame was captured before the event result but became available later.
        val confirmation = engine.process(
            batch(
                modality = CrossModalModality.RGB,
                captureUs = 45_000,
                availableUs = 80_000,
                detections = listOf(person(box(620f, 280f, 720f, 500f)))
            )
        )

        val track = confirmation.tracks.single()
        assertEquals(provisionalId, track.globalId)
        assertEquals(CrossModalTrackState.RGB_CONFIRMED, track.state)
        assertNotNull(track.rgb)
        assertNotNull(track.event)
        assertEquals(50_000L, track.event?.captureTimestampUs)
        assertEquals(45_000L, track.firstSeenCaptureTimestampUs)
        assertEquals(50_000L, track.firstEventCaptureTimestampUs)
        assertTrue(confirmation.transitions.any {
            it.type == CrossModalTransitionType.EVENT_CANDIDATE_LINKED_TO_EARLIER_RGB
        })
    }

    @Test
    fun classMismatchUsesPartialAssignmentInsteadOfForcingFalsePair() {
        val engine = engine()
        engine.process(
            batch(
                CrossModalModality.RGB,
                10_000,
                20_000,
                listOf(person(box(400f, 300f, 500f, 500f)))
            )
        )

        val update = engine.process(
            batch(
                CrossModalModality.EVENT,
                30_000,
                35_000,
                listOf(car(box(500f, 300f, 600f, 500f)))
            )
        )

        assertEquals(2, update.tracks.size)
        assertEquals(1, update.tracks.count { it.state == CrossModalTrackState.RGB_CONFIRMED })
        assertEquals(1, update.tracks.count { it.state == CrossModalTrackState.EVENT_CANDIDATE })
        assertFalse(update.transitions.any {
            it.type == CrossModalTransitionType.EVENT_TRACK_UPDATED
        })
    }

    @Test
    fun HungarianAssignmentKeepsTwoSameClassObjectsOneToOne() {
        val engine = engine()
        val rgb = engine.process(
            batch(
                CrossModalModality.RGB,
                10_000,
                20_000,
                listOf(
                    person(box(180f, 300f, 280f, 500f)),
                    person(box(650f, 300f, 750f, 500f))
                )
            )
        )
        val leftId = rgb.tracks.minByOrNull { it.rgb!!.box.x1 }!!.globalId
        val rightId = rgb.tracks.maxByOrNull { it.rgb!!.box.x1 }!!.globalId

        val event = engine.process(
            batch(
                CrossModalModality.EVENT,
                30_000,
                35_000,
                listOf(
                    person(box(750f, 305f, 850f, 505f)),
                    person(box(280f, 295f, 380f, 495f))
                )
            )
        )

        assertEquals(2, event.tracks.size)
        val leftTrack = event.tracks.single { it.globalId == leftId }
        val rightTrack = event.tracks.single { it.globalId == rightId }
        assertEquals(280f, leftTrack.event?.box?.x1)
        assertEquals(750f, rightTrack.event?.box?.x1)
    }

    @Test
    fun candidateNeedsConfiguredDistinctHitsBeforeAlertAndThenExpires() {
        val engine = engine(minimumCandidateHits = 2, candidateTtlUs = 100_000)
        val first = engine.process(
            batch(
                CrossModalModality.EVENT,
                10_000,
                20_000,
                listOf(person(box(500f, 300f, 600f, 500f)))
            )
        )
        assertFalse(first.tracks.single().candidateAlerted)

        val second = engine.process(
            batch(
                CrossModalModality.EVENT,
                30_000,
                40_000,
                listOf(person(box(510f, 300f, 610f, 500f)))
            )
        )
        assertTrue(second.tracks.single().candidateAlerted)
        assertTrue(second.transitions.any {
            it.type == CrossModalTransitionType.EVENT_CANDIDATE_ALERTED
        })

        val expired = engine.advanceTime(150_001)
        assertTrue(expired.tracks.isEmpty())
        assertTrue(expired.transitions.any {
            it.type == CrossModalTransitionType.EVENT_CANDIDATE_EXPIRED
        })
        assertTrue(expired.transitions.all { it.captureTimestampUs == null })
    }

    @Test
    fun detectionsWhoseCentersAreOutsideOverlapRoiAreIgnored() {
        val engine = engine()
        val update = engine.process(
            batch(
                CrossModalModality.RGB,
                10_000,
                20_000,
                listOf(person(box(5f, 5f, 50f, 80f)))
            )
        )

        assertEquals(1, update.ignoredOutsideRoi)
        assertTrue(update.tracks.isEmpty())
    }

    @Test
    fun rejectsUnavailableOrRegressingTimeInsteadOfMixingClockDomains() {
        assertThrows(IllegalArgumentException::class.java) {
            batch(CrossModalModality.RGB, 20_000, 19_999, emptyList())
        }

        val engine = engine()
        engine.process(batch(CrossModalModality.EVENT, 20_000, 30_000, emptyList()))
        assertThrows(IllegalArgumentException::class.java) {
            engine.process(batch(CrossModalModality.EVENT, 19_000, 31_000, emptyList()))
        }
    }

    @Test
    fun resetClearsIdentityAndTimeEpoch() {
        val engine = engine()
        engine.process(
            batch(
                CrossModalModality.RGB,
                100_000,
                110_000,
                listOf(person(box(300f, 300f, 400f, 500f)))
            )
        )
        engine.reset()

        assertTrue(engine.snapshot().isEmpty())
        val restarted = engine.process(
            batch(
                CrossModalModality.RGB,
                1_000,
                2_000,
                listOf(person(box(300f, 300f, 400f, 500f)))
            )
        )
        assertEquals(1L, restarted.tracks.single().globalId)
        assertNull(restarted.tracks.single().event)
    }

    @Test
    fun laterRgbCaptureConfirmsEventCandidateWithoutClaimingEarlierRgbEvidence() {
        val engine = engine()
        val first = engine.process(
            batch(
                CrossModalModality.EVENT,
                10_000,
                20_000,
                listOf(person(box(500f, 300f, 600f, 500f)))
            )
        )
        val update = engine.process(
            batch(
                CrossModalModality.RGB,
                30_000,
                40_000,
                listOf(person(box(400f, 300f, 500f, 500f)))
            )
        )
        assertEquals(first.tracks.single().globalId, update.tracks.single().globalId)
        assertTrue(update.transitions.any {
            it.type == CrossModalTransitionType.EVENT_CANDIDATE_CONFIRMED_BY_RGB
        })
    }

    @Test
    fun duplicateEventBatchCannotSatisfyCandidateSupportThreshold() {
        val engine = engine(minimumCandidateHits = 2)
        val observation = batch(
            CrossModalModality.EVENT,
            10_000,
            20_000,
            listOf(person(box(500f, 300f, 600f, 500f)))
        )
        engine.process(observation)
        assertThrows(IllegalArgumentException::class.java) { engine.process(observation) }
        assertEquals(1, engine.snapshot().single().eventHitCount)
        assertFalse(engine.snapshot().single().candidateAlerted)
    }

    @Test
    fun heldDisplayBoxesAreRejectedAndEmptyObservedBatchDoesNotRefreshOldBox() {
        val engine = engine()
        val observed = batch(
            CrossModalModality.EVENT,
            10_000,
            20_000,
            listOf(person(box(500f, 300f, 600f, 500f)))
        )
        engine.process(observed)
        assertThrows(IllegalArgumentException::class.java) {
            engine.process(observed.copy(
                captureTimestampUs = 30_000,
                availableTimestampUs = 40_000,
                evidence = DetectionEvidence.HELD
            ))
        }
        val empty = engine.process(batch(CrossModalModality.EVENT, 30_000, 40_000, emptyList()))
        assertEquals(10_000L, empty.tracks.single().event?.captureTimestampUs)
        assertEquals(20_000L, empty.tracks.single().lastAvailableTimestampUs)
        assertEquals(1, empty.tracks.single().eventHitCount)
    }

    @Test
    fun continuingEventObjectIsNotRebornOrRealertedAfterConfirmationTimeout() {
        val engine = engine(candidateTtlUs = 50_000, inactivityTtlUs = 200_000)
        val detection = person(box(500f, 300f, 600f, 500f))
        val first = engine.process(batch(CrossModalModality.EVENT, 10_000, 20_000, listOf(detection)))
        engine.process(batch(CrossModalModality.EVENT, 40_000, 50_000, listOf(detection)))
        val timeout = engine.process(
            batch(CrossModalModality.EVENT, 90_000, 100_000, listOf(detection))
        )

        assertEquals(first.tracks.single().globalId, timeout.tracks.single().globalId)
        assertEquals(CrossModalTrackState.EVENT_UNCONFIRMED, timeout.tracks.single().state)
        assertTrue(timeout.transitions.any {
            it.type == CrossModalTransitionType.EVENT_CANDIDATE_CONFIRMATION_TIMED_OUT
        })
        assertFalse(timeout.transitions.any {
            it.type == CrossModalTransitionType.EVENT_CANDIDATE_CREATED ||
                it.type == CrossModalTransitionType.EVENT_CANDIDATE_ALERTED
        })
    }

    @Test
    fun confirmationDeadlineStartsAtFirstAlertNotBeforeSupportThresholdIsReached() {
        val engine = engine(
            minimumCandidateHits = 2,
            candidateTtlUs = 50_000,
            inactivityTtlUs = 200_000
        )
        val detection = person(box(500f, 300f, 600f, 500f))
        engine.process(batch(CrossModalModality.EVENT, 10_000, 20_000, listOf(detection)))
        val second = engine.process(
            batch(CrossModalModality.EVENT, 90_000, 100_000, listOf(detection))
        )
        assertEquals(CrossModalTrackState.EVENT_CANDIDATE, second.tracks.single().state)
        assertTrue(second.tracks.single().candidateAlerted)
        assertEquals(100_000L, second.tracks.single().candidateAlertAvailableTimestampUs)
        assertTrue(second.transitions.any {
            it.type == CrossModalTransitionType.EVENT_CANDIDATE_ALERTED
        })
    }

    @Test
    fun overAgeResultDoesNotCreateFreshCandidate() {
        val engine = engine()
        val update = engine.process(
            batch(
                CrossModalModality.EVENT,
                10_000,
                2_000_000,
                listOf(person(box(500f, 300f, 600f, 500f)))
            )
        )
        assertTrue(update.rejectedStaleBatch)
        assertTrue(update.tracks.isEmpty())
        assertTrue(update.transitions.isEmpty())
    }

    @Test
    fun failedSameSensorGateFallsBackToRecentCrossSensorObservation() {
        val engine = CrossModalAssociationEngine(CrossModalAssociationConfig(
            rgbRoi = CoarseSensorRoi.fullFrame(),
            eventRoi = CoarseSensorRoi.fullFrame()
        ))
        val first = engine.process(
            batch(CrossModalModality.RGB, 0, 1, listOf(person(box(50f, 300f, 150f, 500f))))
        )
        engine.process(
            batch(CrossModalModality.EVENT, 100_000, 100_001,
                listOf(person(box(300f, 300f, 400f, 500f))))
        )
        val moved = engine.process(
            batch(CrossModalModality.RGB, 200_000, 200_001,
                listOf(person(box(410f, 300f, 510f, 500f))))
        )
        assertEquals(1, moved.tracks.size)
        assertEquals(first.tracks.single().globalId, moved.tracks.single().globalId)
        assertEquals(CrossModalAssociationKind.CROSS_SENSOR, moved.transitions.single().associationKind)
    }

    @Test
    fun nonfiniteMatcherConfigurationAndUnboundedDetectorOutputAreRejected() {
        assertThrows(IllegalArgumentException::class.java) {
            CrossModalAssociationConfig(
                rgbRoi = CoarseSensorRoi.fullFrame(),
                eventRoi = CoarseSensorRoi.fullFrame(),
                maxAssignmentCost = Float.POSITIVE_INFINITY
            )
        }
        val engine = CrossModalAssociationEngine(CrossModalAssociationConfig(
            rgbRoi = CoarseSensorRoi.fullFrame(),
            eventRoi = CoarseSensorRoi.fullFrame(),
            maxDetectionsPerBatch = 1
        ))
        assertThrows(IllegalArgumentException::class.java) {
            engine.process(batch(CrossModalModality.RGB, 0, 1, listOf(
                person(box(100f, 100f, 200f, 200f)),
                person(box(600f, 100f, 700f, 200f))
            )))
        }
    }

    @Test
    fun activeTrackCapacityIsBoundedAndDroppedDetectionsAreCounted() {
        val engine = CrossModalAssociationEngine(CrossModalAssociationConfig(
            rgbRoi = CoarseSensorRoi.fullFrame(),
            eventRoi = CoarseSensorRoi.fullFrame(),
            maxActiveTracks = 1
        ))
        val update = engine.process(batch(CrossModalModality.RGB, 0, 1, listOf(
            person(box(100f, 100f, 200f, 200f)),
            person(box(600f, 100f, 700f, 200f))
        )))
        assertEquals(1, update.tracks.size)
        assertEquals(1, update.ignoredForCapacity)
    }

    @Test
    fun HungarianAvoidsGreedyChoiceThatWouldStrandASecondTrack() {
        val engine = fullFrameEngine()
        val anchors = engine.process(batch(CrossModalModality.RGB, 0, 1, listOf(
            person(box(400f, 300f, 500f, 500f)),
            person(box(50f, 300f, 150f, 500f))
        )))
        val centerId = anchors.tracks.single { it.rgb!!.box.x1 == 400f }.globalId
        val leftId = anchors.tracks.single { it.rgb!!.box.x1 == 50f }.globalId
        val update = engine.process(batch(CrossModalModality.EVENT, 10_000, 10_001, listOf(
            person(box(250f, 300f, 350f, 500f)),
            person(box(600f, 300f, 700f, 500f))
        )))
        assertEquals(2, update.tracks.size)
        assertEquals(600f, update.tracks.single { it.globalId == centerId }.event!!.box.x1, 0f)
        assertEquals(250f, update.tracks.single { it.globalId == leftId }.event!!.box.x1, 0f)
    }

    @Test
    fun sharedEmbeddingsCanDisambiguateNearbySameClassObjects() {
        val engine = fullFrameEngine()
        val firstFeature = floatArrayOf(1f, 0f)
        val secondFeature = floatArrayOf(0f, 1f)
        val anchors = engine.process(batch(CrossModalModality.RGB, 0, 1, listOf(
            person(box(400f, 300f, 500f, 500f)).copy(embedding = firstFeature),
            person(box(420f, 300f, 520f, 500f)).copy(embedding = secondFeature)
        )))
        val firstId = anchors.tracks.single { it.rgb!!.box.x1 == 400f }.globalId
        val update = engine.process(batch(CrossModalModality.EVENT, 10_000, 10_001, listOf(
            person(box(405f, 300f, 505f, 500f)).copy(embedding = secondFeature),
            person(box(425f, 300f, 525f, 500f)).copy(embedding = firstFeature)
        )))
        assertEquals(2, update.tracks.size)
        assertEquals(425f, update.tracks.single { it.globalId == firstId }.event!!.box.x1, 0f)
    }

    @Test
    fun feasibleSameSensorContinuationIsNotStolenByCrossSensorCandidate() {
        val engine = fullFrameEngine()
        engine.process(batch(CrossModalModality.EVENT, 0, 1,
            listOf(person(box(850f, 300f, 950f, 500f)))))
        val rgb = engine.process(batch(CrossModalModality.RGB, 10_000, 10_001,
            listOf(person(box(50f, 300f, 150f, 500f)))))
        val anchorId = rgb.tracks.single { it.state == CrossModalTrackState.RGB_CONFIRMED }.globalId
        engine.process(batch(CrossModalModality.EVENT, 20_000, 20_001,
            listOf(person(box(550f, 300f, 650f, 500f)))))
        engine.process(batch(CrossModalModality.EVENT, 30_000, 30_001,
            listOf(person(box(250f, 300f, 350f, 500f)))))
        val update = engine.process(batch(CrossModalModality.RGB, 40_000, 40_001,
            listOf(person(box(150f, 300f, 250f, 500f)))))

        assertEquals(2, update.tracks.size)
        val refreshed = update.tracks.single { it.globalId == anchorId }
        assertEquals(150f, refreshed.rgb!!.box.x1, 0f)
        assertNull(refreshed.event)
        assertEquals(CrossModalAssociationKind.SAME_SENSOR, update.transitions.single().associationKind)
    }

    private fun fullFrameEngine() = CrossModalAssociationEngine(CrossModalAssociationConfig(
        rgbRoi = CoarseSensorRoi.fullFrame(),
        eventRoi = CoarseSensorRoi.fullFrame()
    ))

    private fun engine(
        minimumCandidateHits: Int = 1,
        candidateTtlUs: Long = 200_000L,
        inactivityTtlUs: Long = candidateTtlUs
    ) = CrossModalAssociationEngine(
        CrossModalAssociationConfig(
            // The two cameras share only a rough overlap rectangle. Their native pixels differ.
            rgbRoi = CoarseSensorRoi(0.10f, 0.10f, 0.90f, 0.90f),
            eventRoi = CoarseSensorRoi(0.20f, 0.10f, 1.00f, 0.90f),
            minimumEventCandidateHits = minimumCandidateHits,
            candidateTtlUs = candidateTtlUs,
            eventTrackInactivityTtlUs = inactivityTtlUs
        )
    )

    private fun batch(
        modality: CrossModalModality,
        captureUs: Long,
        availableUs: Long,
        detections: List<AssociationDetection>
    ) = TimedDetectionBatch(
        modality = modality,
        captureTimestampUs = captureUs,
        availableTimestampUs = availableUs,
        geometry = geometry,
        detections = detections,
        evidence = DetectionEvidence.OBSERVED
    )

    private fun person(box: AlgorithmBox) = AssociationDetection(0, "person", 0.9f, box)
    private fun car(box: AlgorithmBox) = AssociationDetection(1, "car", 0.9f, box)
    private fun box(x1: Float, y1: Float, x2: Float, y2: Float) = AlgorithmBox(x1, y1, x2, y2)
}
