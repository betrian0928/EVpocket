package com.example.handyevent

import java.util.Locale

/**
 * The stateful subject of the paired detector A/B.
 *
 * MOS_S forgets everything between windows: an object that is cut out for a while and then comes
 * back is, to the detector, merely absent and then present again, and nothing about the length of
 * the absence is measurable. [CrossModalAssociationEngine] is the one component in the app with
 * memory across windows. It keeps an identity alive through an absence shorter than its TTL and
 * issues a new identity after a longer one. Feeding the same detector windows to two engines, A
 * from the original stream and B from the layered one, turns a temporal edit into a measurable
 * question: does B's identity survive the gap the edit created?
 *
 * A is the reference. For every A identity the probe follows which B identity is matched to it
 * (box IoU between the tracks both engines observed in the same window). When B's counterpart goes
 * missing and later resolves, one [GapEpisode] is recorded: the gap length and whether B came back
 * with the same identity ([Outcome.SURVIVED]), a new one ([Outcome.SWITCHED]), or never while A
 * still saw the object ([Outcome.LOST]). With the engine's defaults the answer is known before any
 * data is collected: survival up to a 200 ms gap, a switch beyond it. That known answer is what
 * makes the probe self-validating, and what makes a deviation from it a finding about the engine
 * or the edit chain rather than about the detector.
 *
 * Time is the event stream's own clock: capture = available = the window end, so no wall-clock
 * latency can expire a track. Playback moves backwards too, so a window ending before the last
 * processed one restarts both engines; a window ending exactly at it (the pre-roll re-presented
 * after a pause) is a duplicate and is skipped without touching the engines.
 */
class IdentityProbe(
    private val geometry: SensorGeometry,
    val config: CrossModalAssociationConfig = defaultConfig(),
    private val matchIou: Float = DEFAULT_MATCH_IOU
) {
    companion object {
        const val DEFAULT_MATCH_IOU = 0.5f

        /** Event-only use: both coarse ROIs are the full frame, TTLs are the engine's defaults. */
        fun defaultConfig() = CrossModalAssociationConfig(
            rgbRoi = CoarseSensorRoi.fullFrame(),
            eventRoi = CoarseSensorRoi.fullFrame()
        )
    }

    enum class Outcome { SURVIVED, SWITCHED, LOST }

    /** One identity on one side after a window was processed. */
    data class Track(
        val id: Long,
        val state: CrossModalTrackState,
        val box: AlgorithmBox,
        val score: Float,
        /** True when this window's detector output updated the track; false = held in memory. */
        val observed: Boolean,
        val firstSeenUs: Long,
        val lastSeenUs: Long,
        val hits: Int
    )

    /** An A identity and a B identity observed in the same window on the same object. */
    data class Pairing(val aId: Long, val bId: Long, val iou: Float)

    /** An A identity whose B counterpart has not been seen since [sinceUs]. */
    data class OpenGap(
        val aId: Long,
        val bId: Long,
        val sinceUs: Long,
        /** A observed the object in this very window, so the absence is B-specific. */
        val aObserved: Boolean,
        /** At some window of the gap the A box centre lay inside a hidden layer: the edit did it. */
        val editCovered: Boolean,
        /** No window was dropped or jumped over during the gap. */
        val contiguous: Boolean
    )

    data class GapEpisode(
        val aId: Long,
        val bIdBefore: Long,
        /** Null for [Outcome.LOST]. */
        val bIdAfter: Long?,
        /** Capture-time difference between the last pairing before the gap and its resolution. */
        val gapUs: Long,
        val resolvedAtUs: Long,
        val outcome: Outcome,
        val contiguous: Boolean,
        val editCovered: Boolean
    ) {
        fun describe(): String {
            val gapMs = gapUs / 1000
            val cause = if (editCovered) "剪切区内" else "剪切区外"
            val tail = if (!contiguous) "，有丢窗" else ""
            return when (outcome) {
                Outcome.SURVIVED -> "A#$aId 的 B#$bIdBefore 中断 $gapMs ms 后存活（$cause$tail）"
                Outcome.SWITCHED -> "A#$aId 的 B 身份 #$bIdBefore→#$bIdAfter，中断 $gapMs ms → 切换（$cause$tail）"
                Outcome.LOST -> "A#$aId 结束时 B#$bIdBefore 已缺席 $gapMs ms → 丢失（$cause$tail）"
            }
        }
    }

    class Frame(
        val captureUs: Long,
        val windowStartUs: Long,
        /** Duplicate window; the engines were not fed and the lists repeat the previous frame. */
        val skipped: Boolean,
        /** Time went backwards: both engines and all lineages were restarted before this window. */
        val restarted: Boolean,
        /** This window starts exactly where the last processed one ended. */
        val contiguous: Boolean,
        val tracksA: List<Track>,
        val tracksB: List<Track>,
        val pairings: List<Pairing>,
        val episodes: List<GapEpisode>,
        val openGaps: List<OpenGap>,
        val transitionsA: List<CrossModalTransition>,
        val transitionsB: List<CrossModalTransition>,
        val survived: Int,
        val switched: Int,
        val lost: Int,
        /** A identities that ended without B ever having a counterpart. */
        val unpaired: Int,
        val restarts: Int
    ) {
        val observedA: List<Track> get() = tracksA.filter { it.observed }
        val observedB: List<Track> get() = tracksB.filter { it.observed }

        /** One status line: current identities, the most telling open gap, running totals. */
        fun statusLine(): String = buildString {
            append("ID A{").append(observedA.joinToString(" ") { "#${it.id}" })
            append("} B{").append(observedB.joinToString(" ") { "#${it.id}" }).append('}')
            val heldB = tracksB.count { !it.observed }
            if (heldB > 0) append(" · B 记忆中 ").append(heldB)
            val gap = openGaps.firstOrNull { it.aObserved } ?: openGaps.firstOrNull()
            if (gap != null) {
                append(" · B 缺席 ").append((captureUs - gap.sinceUs) / 1000).append(" ms (A#").append(gap.aId)
                if (gap.editCovered) append("，剪切区内")
                append(')')
            }
            append(" · 存活 ").append(survived).append(" / 切换 ").append(switched).append(" / 丢失 ").append(lost)
            if (unpaired > 0) append(" / 从未配对 ").append(unpaired)
            if (restarts > 0) append(" · 重置 ").append(restarts)
            if (skipped) append(" · 重复窗")
        }
    }

    private class Lineage(val aId: Long) {
        var bId: Long? = null
        var lastPairedUs = Long.MIN_VALUE
        var lastAObservedUs = Long.MIN_VALUE
        var gapDropped = false
        var gapEdit = false
    }

    private val engineA = CrossModalAssociationEngine(config)
    private val engineB = CrossModalAssociationEngine(config)
    private val lineages = LinkedHashMap<Long, Lineage>()
    private var lastCaptureUs = Long.MIN_VALUE
    private var lastFrame: Frame? = null
    private var survived = 0
    private var switched = 0
    private var lost = 0
    private var unpaired = 0
    private var restarts = 0

    val windowsProcessed: Long get() = processed
    private var processed = 0L

    /**
     * One detector window: the same [windowStartUs, windowEndUs) for both sides, A's detections
     * from the original events and B's from the layered subset. [layers] is the snapshot B was
     * derived from; it only serves to tell edit-caused absences from detector flicker.
     */
    fun onWindow(
        windowStartUs: Long,
        windowEndUs: Long,
        detectionsA: List<AlgorithmDetection>,
        detectionsB: List<AlgorithmDetection>,
        layers: LayerSet?
    ): Frame {
        require(windowEndUs >= 0L && windowEndUs >= windowStartUs) { "bad window [$windowStartUs, $windowEndUs)" }
        val captureUs = windowEndUs
        var restarted = false
        if (lastCaptureUs != Long.MIN_VALUE) {
            if (captureUs == lastCaptureUs) return skippedFrame(captureUs, windowStartUs)
            if (captureUs < lastCaptureUs) {
                restart()
                restarted = true
            }
        }
        val previousCaptureUs = lastCaptureUs
        val contiguous = previousCaptureUs != Long.MIN_VALUE && windowStartUs == previousCaptureUs

        val updateA = engineA.process(batch(windowStartUs, captureUs, detectionsA))
        val updateB = engineB.process(batch(windowStartUs, captureUs, detectionsB))
        lastCaptureUs = captureUs
        processed++

        val tracksA = updateA.tracks.mapNotNull { it.toTrack(captureUs) }
        val tracksB = updateB.tracks.mapNotNull { it.toTrack(captureUs) }
        val observedA = tracksA.filter { it.observed }
        val observedB = tracksB.filter { it.observed }
        val pairings = pair(observedA, observedB)
        val pairingByA = HashMap<Long, Pairing>(pairings.size * 2)
        for (p in pairings) pairingByA[p.aId] = p

        val episodes = ArrayList<GapEpisode>()
        for (a in observedA) {
            val lineage = lineages.getOrPut(a.id) { Lineage(a.id) }
            lineage.lastAObservedUs = captureUs
            if (!contiguous) lineage.gapDropped = true
            val pairing = pairingByA[a.id]
            if (pairing != null) {
                val before = lineage.bId
                if (before != null) {
                    val hadGap = lineage.lastPairedUs < previousCaptureUs
                    if (hadGap || pairing.bId != before) {
                        val outcome = if (pairing.bId == before) Outcome.SURVIVED else Outcome.SWITCHED
                        episodes += GapEpisode(
                            aId = a.id,
                            bIdBefore = before,
                            bIdAfter = pairing.bId,
                            gapUs = captureUs - lineage.lastPairedUs,
                            resolvedAtUs = captureUs,
                            outcome = outcome,
                            contiguous = !lineage.gapDropped,
                            editCovered = lineage.gapEdit
                        )
                        if (outcome == Outcome.SURVIVED) survived++ else switched++
                    }
                }
                lineage.bId = pairing.bId
                lineage.lastPairedUs = captureUs
                lineage.gapDropped = false
                lineage.gapEdit = false
            } else if (lineage.bId != null && layers != null &&
                coveredByHiddenLayer(layers, a.box, windowStartUs, captureUs)
            ) {
                lineage.gapEdit = true
            }
        }

        // A identities that ended in this window close their lineage.
        val aliveA = HashSet<Long>(tracksA.size * 2)
        for (t in tracksA) aliveA += t.id
        val iterator = lineages.values.iterator()
        while (iterator.hasNext()) {
            val lineage = iterator.next()
            if (lineage.aId in aliveA) continue
            iterator.remove()
            val before = lineage.bId
            if (before == null) {
                unpaired++
            } else if (lineage.lastAObservedUs > lineage.lastPairedUs) {
                episodes += GapEpisode(
                    aId = lineage.aId,
                    bIdBefore = before,
                    bIdAfter = null,
                    gapUs = lineage.lastAObservedUs - lineage.lastPairedUs,
                    resolvedAtUs = captureUs,
                    outcome = Outcome.LOST,
                    contiguous = !lineage.gapDropped,
                    editCovered = lineage.gapEdit
                )
                lost++
            }
        }

        val openGaps = ArrayList<OpenGap>()
        for (lineage in lineages.values) {
            val bId = lineage.bId ?: continue
            if (lineage.lastPairedUs >= captureUs) continue
            openGaps += OpenGap(
                aId = lineage.aId,
                bId = bId,
                sinceUs = lineage.lastPairedUs,
                aObserved = lineage.lastAObservedUs == captureUs,
                editCovered = lineage.gapEdit,
                contiguous = !lineage.gapDropped
            )
        }

        val frame = Frame(
            captureUs = captureUs,
            windowStartUs = windowStartUs,
            skipped = false,
            restarted = restarted,
            contiguous = contiguous,
            tracksA = tracksA,
            tracksB = tracksB,
            pairings = pairings,
            episodes = episodes,
            openGaps = openGaps,
            transitionsA = updateA.transitions,
            transitionsB = updateB.transitions,
            survived = survived,
            switched = switched,
            lost = lost,
            unpaired = unpaired,
            restarts = restarts
        )
        lastFrame = frame
        return frame
    }

    /** Forgets both engines' identities and every lineage; running totals are kept. */
    fun restart() {
        engineA.reset()
        engineB.reset()
        lineages.clear()
        lastCaptureUs = Long.MIN_VALUE
        lastFrame = null
        restarts++
    }

    private fun skippedFrame(captureUs: Long, windowStartUs: Long): Frame {
        val last = lastFrame
        return Frame(
            captureUs = captureUs,
            windowStartUs = windowStartUs,
            skipped = true,
            restarted = false,
            contiguous = last?.contiguous ?: false,
            tracksA = last?.tracksA ?: emptyList(),
            tracksB = last?.tracksB ?: emptyList(),
            pairings = last?.pairings ?: emptyList(),
            episodes = emptyList(),
            openGaps = last?.openGaps ?: emptyList(),
            transitionsA = emptyList(),
            transitionsB = emptyList(),
            survived = survived,
            switched = switched,
            lost = lost,
            unpaired = unpaired,
            restarts = restarts
        )
    }

    private fun batch(startUs: Long, captureUs: Long, detections: List<AlgorithmDetection>): TimedDetectionBatch {
        val usable = ArrayList<AssociationDetection>(detections.size)
        for (d in detections) {
            val b = d.box
            if (!(b.x2 > b.x1 && b.y2 > b.y1) || !d.score.isFinite()) continue
            usable += AssociationDetection(d.classId, d.label, d.score, b)
            if (usable.size >= config.maxDetectionsPerBatch) break
        }
        return TimedDetectionBatch(
            modality = CrossModalModality.EVENT,
            captureTimestampUs = captureUs,
            availableTimestampUs = captureUs,
            geometry = geometry,
            detections = usable,
            evidence = DetectionEvidence.OBSERVED,
            windowStartTimestampUs = startUs.coerceIn(0L, captureUs)
        )
    }

    private fun CrossModalTrackSnapshot.toTrack(captureUs: Long): Track? {
        val observation = event ?: return null
        return Track(
            id = globalId,
            state = state,
            box = observation.box,
            score = observation.score,
            observed = observation.captureTimestampUs == captureUs,
            firstSeenUs = firstSeenCaptureTimestampUs,
            lastSeenUs = observation.captureTimestampUs,
            hits = eventHitCount
        )
    }

    private fun pair(a: List<Track>, b: List<Track>): List<Pairing> {
        if (a.isEmpty() || b.isEmpty()) return emptyList()
        class Candidate(val i: Int, val j: Int, val iou: Float)
        val candidates = ArrayList<Candidate>()
        for (i in a.indices) for (j in b.indices) {
            val v = DetectionDiffer.iou(a[i].box, b[j].box)
            if (v >= matchIou) candidates += Candidate(i, j, v)
        }
        candidates.sortByDescending { it.iou }
        val usedA = BooleanArray(a.size)
        val usedB = BooleanArray(b.size)
        val out = ArrayList<Pairing>()
        for (c in candidates) {
            if (usedA[c.i] || usedB[c.j]) continue
            usedA[c.i] = true
            usedB[c.j] = true
            out += Pairing(a[c.i].id, b[c.j].id, c.iou)
        }
        return out
    }

    /**
     * A hidden layer touches the detection: one of nine points of the box (centre, quarter and
     * three-quarter positions) is hidden at the window's middle. Several points rather than the
     * centre alone, because a track's pixel shape need not cover a hollow object's centre.
     */
    private fun coveredByHiddenLayer(layers: LayerSet, box: AlgorithmBox, startUs: Long, endUs: Long): Boolean {
        if (layers.isIdentity) return false
        val tRel = (startUs + endUs) / 2 - layers.baseEventTsUs
        for (fy in 1..3) for (fx in 1..3) {
            val cx = (box.x1 + (box.x2 - box.x1) * fx * 0.25f).toInt().coerceIn(0, geometry.width - 1)
            val cy = (box.y1 + (box.y2 - box.y1) * fy * 0.25f).toInt().coerceIn(0, geometry.height - 1)
            if (!layers.isLayerVisible(layers.layerOf(cx, cy, 0, tRel)) ||
                !layers.isLayerVisible(layers.layerOf(cx, cy, 1, tRel))
            ) return true
        }
        return false
    }

    override fun toString(): String = String.format(
        Locale.US, "IdentityProbe(windows=%d, survived=%d, switched=%d, lost=%d, unpaired=%d, restarts=%d)",
        processed, survived, switched, lost, unpaired, restarts
    )
}
