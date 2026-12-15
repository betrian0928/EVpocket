package com.example.handyevent

import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.sqrt

/** The two native image planes stay separate; only the object identity is shared. */
enum class CrossModalModality { RGB, EVENT }

enum class DetectionEvidence { OBSERVED, HELD, PREDICTED }

/**
 * A manually selected overlap region, expressed as fractions of one sensor's full image.
 *
 * This is deliberately weaker than a homography: no point in one image is projected into the
 * other image. The ROI only gives both streams a comparable, coarse 0..1 coordinate system.
 */
data class CoarseSensorRoi(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
) {
    init {
        require(left.isFinite() && top.isFinite() && right.isFinite() && bottom.isFinite())
        require(left in 0f..1f && top in 0f..1f && right in 0f..1f && bottom in 0f..1f)
        require(right > left && bottom > top) { "ROI must have positive area" }
    }

    companion object {
        fun fullFrame() = CoarseSensorRoi(0f, 0f, 1f, 1f)
    }
}

/** A detector result in its own sensor-native pixel coordinates. */
data class AssociationDetection(
    val classId: Int,
    val label: String,
    val score: Float,
    val box: AlgorithmBox,
    /** Optional detector feature. V0 works without it; later learned matching can provide it. */
    val embedding: FloatArray? = null
) {
    init {
        require(score.isFinite())
        require(box.x1.isFinite() && box.y1.isFinite() && box.x2.isFinite() && box.y2.isFinite())
        require(box.x2 > box.x1 && box.y2 > box.y1) { "Detection box must have positive area" }
        require(embedding?.all { it.isFinite() } != false)
    }

}

/**
 * One detector callback. Both timestamps must use the phone's monotonic microsecond timebase.
 *
 * For event data, convert the sensor timestamp with SyncManager's offset before constructing the
 * batch. [captureTimestampUs] is when the source data was captured; [availableTimestampUs] is
 * when the detector result became usable. Keeping both is necessary for AoI measurements and for
 * late RGB results that arrive after a newer event update.
 *
 * The existing MOS UI frame is not a valid source: it can contain display-held boxes. Adapters
 * must use raw detector observations and set [evidence] explicitly. [windowStartTimestampUs]
 * records the causal event-window start; for an RGB frame it equals its capture timestamp.
 */
data class TimedDetectionBatch(
    val modality: CrossModalModality,
    val captureTimestampUs: Long,
    val availableTimestampUs: Long,
    val geometry: SensorGeometry,
    val detections: List<AssociationDetection>,
    val evidence: DetectionEvidence,
    val windowStartTimestampUs: Long = captureTimestampUs
) {
    init {
        require(captureTimestampUs >= 0L)
        require(availableTimestampUs >= captureTimestampUs) {
            "available timestamp must not precede capture timestamp"
        }
        require(geometry.width > 0 && geometry.height > 0)
        require(windowStartTimestampUs in 0L..captureTimestampUs)
    }
}

enum class CrossModalTrackState { RGB_CONFIRMED, EVENT_CANDIDATE, EVENT_UNCONFIRMED }

enum class CrossModalAssociationKind { SAME_SENSOR, CROSS_SENSOR }

data class CrossModalObservation(
    val modality: CrossModalModality,
    val geometry: SensorGeometry,
    val windowStartTimestampUs: Long,
    val captureTimestampUs: Long,
    val availableTimestampUs: Long,
    val classId: Int,
    val label: String,
    val score: Float,
    val box: AlgorithmBox
)

/** One global identity with a separate, never-warped box for each native image plane. */
data class CrossModalTrackSnapshot(
    val globalId: Long,
    val state: CrossModalTrackState,
    val classId: Int,
    val label: String,
    val firstSeenCaptureTimestampUs: Long,
    val firstAvailableTimestampUs: Long,
    val firstRgbCaptureTimestampUs: Long?,
    val firstEventCaptureTimestampUs: Long?,
    val lastAvailableTimestampUs: Long,
    val eventHitCount: Int,
    val candidateAlerted: Boolean,
    val candidateAlertCaptureTimestampUs: Long?,
    val candidateAlertAvailableTimestampUs: Long?,
    val rgb: CrossModalObservation?,
    val event: CrossModalObservation?
)

enum class CrossModalTransitionType {
    RGB_TRACK_CREATED,
    RGB_TRACK_REFRESHED,
    EVENT_TRACK_UPDATED,
    EVENT_CANDIDATE_CREATED,
    EVENT_CANDIDATE_UPDATED,
    EVENT_CANDIDATE_ALERTED,
    EVENT_CANDIDATE_LINKED_TO_EARLIER_RGB,
    EVENT_CANDIDATE_CONFIRMED_BY_RGB,
    EVENT_CANDIDATE_CONFIRMATION_TIMED_OUT,
    EVENT_UNCONFIRMED_UPDATED,
    EVENT_UNCONFIRMED_CONFIRMED_BY_RGB,
    RGB_TRACK_EXPIRED,
    EVENT_CANDIDATE_EXPIRED
}

data class CrossModalTransition(
    val type: CrossModalTransitionType,
    val globalId: Long,
    /** Null for clock-driven expiry: expiry is a decision, not a fresh sensor observation. */
    val captureTimestampUs: Long?,
    val availableTimestampUs: Long,
    /** Null for creation/expiry; populated when a detector result was associated. */
    val associationCost: Float? = null,
    val associationKind: CrossModalAssociationKind? = null
)

data class CrossModalUpdate(
    val tracks: List<CrossModalTrackSnapshot>,
    val transitions: List<CrossModalTransition>,
    val ignoredOutsideRoi: Int,
    val ignoredForCapacity: Int = 0,
    val rejectedStaleBatch: Boolean = false
)

data class CrossModalAssociationConfig(
    val rgbRoi: CoarseSensorRoi,
    val eventRoi: CoarseSensorRoi,
    val candidateTtlUs: Long = 200_000L,
    val eventTrackInactivityTtlUs: Long = 200_000L,
    val confirmedTrackTtlUs: Long = 1_000_000L,
    val maxSameSensorAgeUs: Long = 500_000L,
    val maxCrossSensorAgeUs: Long = 200_000L,
    val maxInputObservationAgeUs: Long = 500_000L,
    val sameSensorCenterGate: Float = 0.35f,
    val crossSensorCenterGate: Float = 0.45f,
    val maxLogAreaRatio: Float = 2.5f,
    val maxAppearanceDistance: Float = 0.65f,
    val maxAssignmentCost: Float = 0.88f,
    val minimumEventCandidateHits: Int = 1,
    val maxDetectionsPerBatch: Int = 128,
    val maxActiveTracks: Int = 256
) {
    init {
        require(candidateTtlUs > 0L && eventTrackInactivityTtlUs > 0L && confirmedTrackTtlUs > 0L)
        require(maxSameSensorAgeUs > 0L && maxCrossSensorAgeUs > 0L)
        require(maxInputObservationAgeUs > 0L)
        require(sameSensorCenterGate.isFinite() && sameSensorCenterGate > 0f)
        require(crossSensorCenterGate.isFinite() && crossSensorCenterGate > 0f)
        require(maxLogAreaRatio.isFinite() && maxLogAreaRatio > 0f)
        require(maxAppearanceDistance.isFinite() && maxAppearanceDistance > 0f)
        require(maxAssignmentCost.isFinite() && maxAssignmentCost > 0f && maxAssignmentCost <= 1f)
        require(minimumEventCandidateHits > 0)
        require(maxDetectionsPerBatch > 0 && maxActiveTracks > 0)
    }
}

/**
 * V0 fixed-rig association and object-memory core.
 *
 * It performs partial one-to-one assignment. An event detection may update an RGB-confirmed
 * identity, or remain an event-only candidate until a later RGB result confirms it. Geometry is
 * compared only after independently normalising both boxes inside their coarse ROIs; this class
 * never consumes calibration parameters and never returns a cross-plane projected box.
 */
class CrossModalAssociationEngine(
    private val config: CrossModalAssociationConfig
) {
    private val tracks = linkedMapOf<Long, MutableTrack>()
    private var nextGlobalId = 1L
    private var lastAvailableTimestampUs = Long.MIN_VALUE
    private val lastCaptureTimestampUs =
        LongArray(CrossModalModality.values().size) { Long.MIN_VALUE }

    @Synchronized
    fun process(batch: TimedDetectionBatch): CrossModalUpdate {
        require(batch.evidence == DetectionEvidence.OBSERVED) {
            "Held/predicted display boxes must not be ingested as fresh observations"
        }
        require(batch.detections.size <= config.maxDetectionsPerBatch) {
            "Detector output exceeds the configured bounded assignment size"
        }
        require(batch.availableTimestampUs >= lastAvailableTimestampUs) {
            "Batches must be processed in result-availability order"
        }
        val modalityIndex = batch.modality.ordinal
        require(batch.captureTimestampUs > lastCaptureTimestampUs[modalityIndex]) {
            "Capture timestamps must be strictly increasing within each modality; no replayed batches"
        }
        lastAvailableTimestampUs = batch.availableTimestampUs
        lastCaptureTimestampUs[modalityIndex] = batch.captureTimestampUs

        val transitions = ArrayList<CrossModalTransition>()
        expireTracks(batch.availableTimestampUs, transitions)
        if (batch.availableTimestampUs - batch.captureTimestampUs > config.maxInputObservationAgeUs) {
            return CrossModalUpdate(
                tracks = tracks.values.map(MutableTrack::snapshot),
                transitions = transitions,
                ignoredOutsideRoi = 0,
                rejectedStaleBatch = true
            )
        }

        val roi = roiFor(batch.modality)
        var ignored = 0
        var capacityIgnored = 0
        val accepted = ArrayList<PreparedDetection>(batch.detections.size)
        for (detection in batch.detections.sortedByDescending { it.score }) {
            val feature = normalise(detection.box, batch.geometry, roi)
            if (feature == null) {
                ignored++
            } else {
                accepted += PreparedDetection(detection, feature)
            }
        }

        val usedDetection = BooleanArray(accepted.size)
        val usedTrack = HashSet<Long>()
        fun associatePass(referenceModality: CrossModalModality) {
            val sameSensor = referenceModality == batch.modality
            val ageLimit = if (sameSensor) config.maxSameSensorAgeUs else config.maxCrossSensorAgeUs
            val candidates = tracks.values.mapNotNull { track ->
                if (track.globalId in usedTrack) return@mapNotNull null
                val previous = track.observationIn(referenceModality) ?: return@mapNotNull null
                if (abs(batch.captureTimestampUs - previous.captureTimestampUs) > ageLimit) {
                    return@mapNotNull null
                }
                PreparedTrack(track, previous)
            }
            val remainingIndices = accepted.indices.filter { !usedDetection[it] }
            val remaining = remainingIndices.map { accepted[it] }
            val assignment = assign(candidates, remaining, batch)
            for (row in candidates.indices) {
                val localDetectionIndex = assignment.detectionForTrack[row]
                if (localDetectionIndex < 0) continue
                val detectionIndex = remainingIndices[localDetectionIndex]
                val track = candidates[row].track
                usedDetection[detectionIndex] = true
                usedTrack += track.globalId
                updateMatchedTrack(
                    track = track,
                    prepared = accepted[detectionIndex],
                    batch = batch,
                    cost = assignment.costForTrack[row],
                    kind = if (sameSensor) {
                        CrossModalAssociationKind.SAME_SENSOR
                    } else {
                        CrossModalAssociationKind.CROSS_SENSOR
                    },
                    transitions = transitions
                )
            }
        }

        // Preserve same-plane tracklets first. Only unmatched observations/identities enter the
        // cross-plane pass; a new candidate cannot steal an already feasible RGB track match.
        associatePass(batch.modality)
        associatePass(if (batch.modality == CrossModalModality.RGB) {
            CrossModalModality.EVENT
        } else {
            CrossModalModality.RGB
        })

        for (index in accepted.indices) {
            if (usedDetection[index]) continue
            if (tracks.size >= config.maxActiveTracks) {
                capacityIgnored++
                continue
            }
            createTrack(accepted[index].detection, batch, transitions)
        }

        return CrossModalUpdate(
            tracks = tracks.values.map(MutableTrack::snapshot),
            transitions = transitions,
            ignoredOutsideRoi = ignored,
            ignoredForCapacity = capacityIgnored
        )
    }

    /** Drive liveness when either stream is silent, without inventing an empty sensor frame. */
    @Synchronized
    fun advanceTime(availableTimestampUs: Long): CrossModalUpdate {
        require(availableTimestampUs >= 0L && availableTimestampUs >= lastAvailableTimestampUs)
        lastAvailableTimestampUs = availableTimestampUs
        val transitions = ArrayList<CrossModalTransition>()
        expireTracks(availableTimestampUs, transitions)
        return CrossModalUpdate(tracks.values.map(MutableTrack::snapshot), transitions, 0)
    }

    @Synchronized
    fun snapshot(): List<CrossModalTrackSnapshot> = tracks.values.map(MutableTrack::snapshot)

    @Synchronized
    fun reset() {
        tracks.clear()
        nextGlobalId = 1L
        lastAvailableTimestampUs = Long.MIN_VALUE
        java.util.Arrays.fill(lastCaptureTimestampUs, Long.MIN_VALUE)
    }

    private fun assign(
        candidates: List<PreparedTrack>,
        detections: List<PreparedDetection>,
        batch: TimedDetectionBatch
    ): Assignment {
        if (candidates.isEmpty() || detections.isEmpty()) {
            return Assignment(IntArray(candidates.size) { -1 }, FloatArray(candidates.size))
        }

        val rowCount = candidates.size
        val realColumnCount = detections.size
        val costs = Array(rowCount) { DoubleArray(realColumnCount + rowCount) }
        for (row in 0 until rowCount) {
            for (column in 0 until realColumnCount) {
                val cost = associationCost(candidates[row].previous, detections[column], batch)
                costs[row][column] = cost?.toDouble() ?: FORBIDDEN_COST
            }
            for (column in realColumnCount until costs[row].size) {
                costs[row][column] = config.maxAssignmentCost.toDouble()
            }
        }

        val columnForRow = hungarian(costs)
        val result = IntArray(rowCount) { -1 }
        val matchedCosts = FloatArray(rowCount)
        for (row in 0 until rowCount) {
            val column = columnForRow[row]
            if (column !in 0 until realColumnCount) continue
            val cost = costs[row][column]
            if (cost >= FORBIDDEN_COST || cost > config.maxAssignmentCost) continue
            result[row] = column
            matchedCosts[row] = cost.toFloat()
        }
        return Assignment(result, matchedCosts)
    }

    private fun associationCost(
        previous: StoredObservation,
        prepared: PreparedDetection,
        batch: TimedDetectionBatch
    ): Float? {
        if (previous.detection.classId != prepared.detection.classId) return null

        val previousFeature = normalise(
            previous.detection.box,
            previous.geometry,
            roiFor(previous.modality)
        ) ?: return null
        val sameSensor = previous.modality == batch.modality
        val centerGate = if (sameSensor) {
            config.sameSensorCenterGate
        } else {
            config.crossSensorCenterGate
        }
        val centerDistance = previousFeature.centerDistance(prepared.feature)
        if (centerDistance > centerGate) return null

        val logAreaRatio = abs(ln(
            (previousFeature.area.toDouble() / prepared.feature.area.toDouble())
                .coerceAtLeast(MIN_AREA_RATIO)
        )).toFloat()
        if (logAreaRatio > config.maxLogAreaRatio) return null

        var weightedCost = 0f
        var totalWeight = 0f
        fun add(value: Float, weight: Float) {
            weightedCost += value.coerceIn(0f, 1f) * weight
            totalWeight += weight
        }

        add(centerDistance / centerGate, CENTER_WEIGHT)
        add(logAreaRatio / config.maxLogAreaRatio, SIZE_WEIGHT)
        if (sameSensor) {
            add(1f - previousFeature.iou(prepared.feature), IOU_WEIGHT)
        }

        val appearanceDistance = cosineDistance(
            previous.detection.embedding,
            prepared.detection.embedding
        )
        if (appearanceDistance != null) {
            if (appearanceDistance > config.maxAppearanceDistance) return null
            add(appearanceDistance / config.maxAppearanceDistance, APPEARANCE_WEIGHT)
        }
        return if (totalWeight > 0f) weightedCost / totalWeight else null
    }

    private fun updateMatchedTrack(
        track: MutableTrack,
        prepared: PreparedDetection,
        batch: TimedDetectionBatch,
        cost: Float,
        kind: CrossModalAssociationKind,
        transitions: MutableList<CrossModalTransition>
    ) {
        val observation = StoredObservation(
            modality = batch.modality,
            windowStartTimestampUs = batch.windowStartTimestampUs,
            captureTimestampUs = batch.captureTimestampUs,
            availableTimestampUs = batch.availableTimestampUs,
            geometry = batch.geometry,
            detection = prepared.detection.copy(embedding = prepared.detection.embedding?.copyOf())
        )
        track.lastAvailableTimestampUs = batch.availableTimestampUs
        track.firstSeenCaptureTimestampUs = minOf(
            track.firstSeenCaptureTimestampUs,
            batch.captureTimestampUs
        )

        val type = when (batch.modality) {
            CrossModalModality.RGB -> {
                val previousState = track.state
                track.rgb = observation
                track.classId = prepared.detection.classId
                track.label = prepared.detection.label
                track.state = CrossModalTrackState.RGB_CONFIRMED
                if (track.firstRgbCaptureTimestampUs == null) {
                    track.firstRgbCaptureTimestampUs = batch.captureTimestampUs
                }
                if (previousState != CrossModalTrackState.RGB_CONFIRMED) {
                    if (batch.captureTimestampUs < (track.firstEventCaptureTimestampUs ?: 0L)) {
                        CrossModalTransitionType.EVENT_CANDIDATE_LINKED_TO_EARLIER_RGB
                    } else if (previousState == CrossModalTrackState.EVENT_UNCONFIRMED) {
                        CrossModalTransitionType.EVENT_UNCONFIRMED_CONFIRMED_BY_RGB
                    } else {
                        CrossModalTransitionType.EVENT_CANDIDATE_CONFIRMED_BY_RGB
                    }
                } else {
                    CrossModalTransitionType.RGB_TRACK_REFRESHED
                }
            }
            CrossModalModality.EVENT -> {
                track.event = observation
                track.eventHitCount++
                if (track.firstEventCaptureTimestampUs == null) {
                    track.firstEventCaptureTimestampUs = batch.captureTimestampUs
                }
                when (track.state) {
                    CrossModalTrackState.EVENT_CANDIDATE ->
                        CrossModalTransitionType.EVENT_CANDIDATE_UPDATED
                    CrossModalTrackState.EVENT_UNCONFIRMED ->
                        CrossModalTransitionType.EVENT_UNCONFIRMED_UPDATED
                    CrossModalTrackState.RGB_CONFIRMED ->
                        CrossModalTransitionType.EVENT_TRACK_UPDATED
                }
            }
        }
        transitions += CrossModalTransition(
            type = type,
            globalId = track.globalId,
            captureTimestampUs = batch.captureTimestampUs,
            availableTimestampUs = batch.availableTimestampUs,
            associationCost = cost,
            associationKind = kind
        )
        maybeAlertCandidate(track, batch, transitions)
    }

    private fun createTrack(
        detection: AssociationDetection,
        batch: TimedDetectionBatch,
        transitions: MutableList<CrossModalTransition>
    ) {
        val stored = StoredObservation(
            modality = batch.modality,
            windowStartTimestampUs = batch.windowStartTimestampUs,
            captureTimestampUs = batch.captureTimestampUs,
            availableTimestampUs = batch.availableTimestampUs,
            geometry = batch.geometry,
            detection = detection.copy(embedding = detection.embedding?.copyOf())
        )
        val isRgb = batch.modality == CrossModalModality.RGB
        val track = MutableTrack(
            globalId = nextGlobalId++,
            state = if (isRgb) {
                CrossModalTrackState.RGB_CONFIRMED
            } else {
                CrossModalTrackState.EVENT_CANDIDATE
            },
            classId = detection.classId,
            label = detection.label,
            firstSeenCaptureTimestampUs = batch.captureTimestampUs,
            firstAvailableTimestampUs = batch.availableTimestampUs,
            firstRgbCaptureTimestampUs = batch.captureTimestampUs.takeIf { isRgb },
            firstEventCaptureTimestampUs = batch.captureTimestampUs.takeIf { !isRgb },
            lastAvailableTimestampUs = batch.availableTimestampUs,
            eventHitCount = if (isRgb) 0 else 1,
            candidateAlerted = false,
            candidateAlertCaptureTimestampUs = null,
            candidateAlertAvailableTimestampUs = null,
            rgb = stored.takeIf { isRgb },
            event = stored.takeIf { !isRgb }
        )
        tracks[track.globalId] = track
        transitions += CrossModalTransition(
            type = if (isRgb) {
                CrossModalTransitionType.RGB_TRACK_CREATED
            } else {
                CrossModalTransitionType.EVENT_CANDIDATE_CREATED
            },
            globalId = track.globalId,
            captureTimestampUs = batch.captureTimestampUs,
            availableTimestampUs = batch.availableTimestampUs
        )
        maybeAlertCandidate(track, batch, transitions)
    }

    private fun maybeAlertCandidate(
        track: MutableTrack,
        batch: TimedDetectionBatch,
        transitions: MutableList<CrossModalTransition>
    ) {
        if (track.state != CrossModalTrackState.EVENT_CANDIDATE || track.candidateAlerted) return
        if (track.eventHitCount < config.minimumEventCandidateHits) return
        track.candidateAlerted = true
        track.candidateAlertCaptureTimestampUs = batch.captureTimestampUs
        track.candidateAlertAvailableTimestampUs = batch.availableTimestampUs
        transitions += CrossModalTransition(
            type = CrossModalTransitionType.EVENT_CANDIDATE_ALERTED,
            globalId = track.globalId,
            captureTimestampUs = batch.captureTimestampUs,
            availableTimestampUs = batch.availableTimestampUs
        )
    }

    private fun expireTracks(
        nowAvailableTimestampUs: Long,
        transitions: MutableList<CrossModalTransition>
    ) {
        val iterator = tracks.values.iterator()
        while (iterator.hasNext()) {
            val track = iterator.next()
            val alertAvailableUs = track.candidateAlertAvailableTimestampUs
            if (track.state == CrossModalTrackState.EVENT_CANDIDATE &&
                alertAvailableUs != null &&
                nowAvailableTimestampUs - alertAvailableUs > config.candidateTtlUs
            ) {
                // Confirmation timeout is not disappearance. Keep the event tracklet (and its
                // alerted flag), so a continuously observed object cannot be reborn each TTL.
                track.state = CrossModalTrackState.EVENT_UNCONFIRMED
                transitions += CrossModalTransition(
                    type = CrossModalTransitionType.EVENT_CANDIDATE_CONFIRMATION_TIMED_OUT,
                    globalId = track.globalId,
                    captureTimestampUs = null,
                    availableTimestampUs = nowAvailableTimestampUs
                )
            }
            val inactivityTtlUs = if (track.state == CrossModalTrackState.RGB_CONFIRMED) {
                config.confirmedTrackTtlUs
            } else {
                config.eventTrackInactivityTtlUs
            }
            if (nowAvailableTimestampUs - track.lastAvailableTimestampUs <= inactivityTtlUs) continue
            iterator.remove()
            transitions += CrossModalTransition(
                type = if (track.state == CrossModalTrackState.RGB_CONFIRMED) {
                    CrossModalTransitionType.RGB_TRACK_EXPIRED
                } else {
                    CrossModalTransitionType.EVENT_CANDIDATE_EXPIRED
                },
                globalId = track.globalId,
                captureTimestampUs = null,
                availableTimestampUs = nowAvailableTimestampUs
            )
        }
    }

    private fun roiFor(modality: CrossModalModality): CoarseSensorRoi = when (modality) {
        CrossModalModality.RGB -> config.rgbRoi
        CrossModalModality.EVENT -> config.eventRoi
    }

    private fun normalise(
        box: AlgorithmBox,
        geometry: SensorGeometry,
        roi: CoarseSensorRoi
    ): NormalisedBox? {
        val fullWidth = geometry.width.toFloat()
        val fullHeight = geometry.height.toFloat()
        val centerX = ((box.x1 + box.x2) * 0.5f) / fullWidth
        val centerY = ((box.y1 + box.y2) * 0.5f) / fullHeight
        if (centerX !in roi.left..roi.right || centerY !in roi.top..roi.bottom) return null

        val roiWidth = roi.right - roi.left
        val roiHeight = roi.bottom - roi.top
        val left = (box.x1 / fullWidth - roi.left) / roiWidth
        val top = (box.y1 / fullHeight - roi.top) / roiHeight
        val right = (box.x2 / fullWidth - roi.left) / roiWidth
        val bottom = (box.y2 / fullHeight - roi.top) / roiHeight
        val width = right - left
        val height = bottom - top
        if (!left.isFinite() || !top.isFinite() || !right.isFinite() || !bottom.isFinite()) return null
        val area = width * height
        if (width <= 0f || height <= 0f || !area.isFinite() || area <= 0f) return null
        return NormalisedBox(left, top, right, bottom)
    }

    private fun cosineDistance(first: FloatArray?, second: FloatArray?): Float? {
        if (first == null || second == null || first.size != second.size || first.isEmpty()) {
            return null
        }
        var dot = 0.0
        var firstNorm = 0.0
        var secondNorm = 0.0
        for (index in first.indices) {
            dot += first[index].toDouble() * second[index].toDouble()
            firstNorm += first[index].toDouble() * first[index].toDouble()
            secondNorm += second[index].toDouble() * second[index].toDouble()
        }
        if (firstNorm <= 0.0 || secondNorm <= 0.0) return null
        val similarity = dot / sqrt(firstNorm * secondNorm)
        return (1.0 - similarity.coerceIn(-1.0, 1.0)).toFloat()
    }

    private data class PreparedDetection(
        val detection: AssociationDetection,
        val feature: NormalisedBox
    )

    private data class PreparedTrack(
        val track: MutableTrack,
        val previous: StoredObservation
    )

    private data class Assignment(
        val detectionForTrack: IntArray,
        val costForTrack: FloatArray
    )

    private data class NormalisedBox(
        val left: Float,
        val top: Float,
        val right: Float,
        val bottom: Float
    ) {
        val centerX: Float get() = (left + right) * 0.5f
        val centerY: Float get() = (top + bottom) * 0.5f
        val area: Float get() = (right - left) * (bottom - top)

        fun centerDistance(other: NormalisedBox): Float {
            val dx = centerX - other.centerX
            val dy = centerY - other.centerY
            return sqrt(dx * dx + dy * dy)
        }

        fun iou(other: NormalisedBox): Float {
            val intersectionWidth = (minOf(right, other.right) - maxOf(left, other.left))
                .coerceAtLeast(0f)
            val intersectionHeight = (minOf(bottom, other.bottom) - maxOf(top, other.top))
                .coerceAtLeast(0f)
            val intersection = intersectionWidth * intersectionHeight
            return intersection / (area + other.area - intersection).coerceAtLeast(1e-9f)
        }
    }

    private data class StoredObservation(
        val modality: CrossModalModality,
        val windowStartTimestampUs: Long,
        val captureTimestampUs: Long,
        val availableTimestampUs: Long,
        val geometry: SensorGeometry,
        val detection: AssociationDetection
    ) {
        fun snapshot() = CrossModalObservation(
            modality = modality,
            geometry = geometry,
            windowStartTimestampUs = windowStartTimestampUs,
            captureTimestampUs = captureTimestampUs,
            availableTimestampUs = availableTimestampUs,
            classId = detection.classId,
            label = detection.label,
            score = detection.score,
            box = detection.box
        )
    }

    private data class MutableTrack(
        val globalId: Long,
        var state: CrossModalTrackState,
        var classId: Int,
        var label: String,
        var firstSeenCaptureTimestampUs: Long,
        val firstAvailableTimestampUs: Long,
        var firstRgbCaptureTimestampUs: Long?,
        var firstEventCaptureTimestampUs: Long?,
        var lastAvailableTimestampUs: Long,
        var eventHitCount: Int,
        var candidateAlerted: Boolean,
        var candidateAlertCaptureTimestampUs: Long?,
        var candidateAlertAvailableTimestampUs: Long?,
        var rgb: StoredObservation?,
        var event: StoredObservation?
    ) {
        fun observationIn(modality: CrossModalModality): StoredObservation? = when (modality) {
            CrossModalModality.RGB -> rgb
            CrossModalModality.EVENT -> event
        }

        fun snapshot() = CrossModalTrackSnapshot(
            globalId = globalId,
            state = state,
            classId = classId,
            label = label,
            firstSeenCaptureTimestampUs = firstSeenCaptureTimestampUs,
            firstAvailableTimestampUs = firstAvailableTimestampUs,
            firstRgbCaptureTimestampUs = firstRgbCaptureTimestampUs,
            firstEventCaptureTimestampUs = firstEventCaptureTimestampUs,
            lastAvailableTimestampUs = lastAvailableTimestampUs,
            eventHitCount = eventHitCount,
            candidateAlerted = candidateAlerted,
            candidateAlertCaptureTimestampUs = candidateAlertCaptureTimestampUs,
            candidateAlertAvailableTimestampUs = candidateAlertAvailableTimestampUs,
            rgb = rgb?.snapshot(),
            event = event?.snapshot()
        )
    }

    private companion object {
        const val CENTER_WEIGHT = 0.55f
        const val SIZE_WEIGHT = 0.15f
        const val IOU_WEIGHT = 0.30f
        const val APPEARANCE_WEIGHT = 0.45f
        const val FORBIDDEN_COST = 1.0e9
        const val MIN_AREA_RATIO = 1.0e-12

        /** Rectangular O(n^3) minimum-cost assignment; columns must be at least rows. */
        fun hungarian(cost: Array<DoubleArray>): IntArray {
            if (cost.isEmpty()) return IntArray(0)
            val rowCount = cost.size
            val columnCount = cost[0].size
            require(columnCount >= rowCount)
            require(cost.all { it.size == columnCount })
            require(cost.all { row -> row.all { it.isFinite() } })

            val u = DoubleArray(rowCount + 1)
            val v = DoubleArray(columnCount + 1)
            val p = IntArray(columnCount + 1)
            val way = IntArray(columnCount + 1)

            for (row in 1..rowCount) {
                p[0] = row
                var column0 = 0
                val minValue = DoubleArray(columnCount + 1) { Double.POSITIVE_INFINITY }
                val used = BooleanArray(columnCount + 1)
                do {
                    used[column0] = true
                    val row0 = p[column0]
                    var delta = Double.POSITIVE_INFINITY
                    var column1 = 0
                    for (column in 1..columnCount) {
                        if (used[column]) continue
                        val current = cost[row0 - 1][column - 1] - u[row0] - v[column]
                        if (current < minValue[column]) {
                            minValue[column] = current
                            way[column] = column0
                        }
                        if (minValue[column] < delta) {
                            delta = minValue[column]
                            column1 = column
                        }
                    }
                    for (column in 0..columnCount) {
                        if (used[column]) {
                            u[p[column]] += delta
                            v[column] -= delta
                        } else {
                            minValue[column] -= delta
                        }
                    }
                    column0 = column1
                } while (p[column0] != 0)

                do {
                    val column1 = way[column0]
                    p[column0] = p[column1]
                    column0 = column1
                } while (column0 != 0)
            }

            val result = IntArray(rowCount) { -1 }
            for (column in 1..columnCount) {
                val row = p[column]
                if (row != 0) result[row - 1] = column - 1
            }
            return result
        }
    }
}
