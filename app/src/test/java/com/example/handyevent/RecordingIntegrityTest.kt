package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Guards the RAW integrity verdict.
 *
 * The regression this locks down: the 2026-08-17 samples wrote every byte they received
 * to disk (5063/5063 blocks, 0 dropped) while the camera dropped ~43% of the sensor
 * timeline in periodic ~84 ms holes. The host-path check passed, so the session was
 * reported as "RAW 完整" — exactly the "imply the data is safe when it is not" failure
 * the design system forbids. Source continuity is now a separate, independent gate.
 */
class RecordingIntegrityTest {

    /** A session where the host path did its job; vary only what a test is about. */
    private fun integrity(
        enqueuedBlocks: Long = 5063,
        writtenBlocks: Long = 5063,
        enqueuedBytes: Long = 619_678_744,
        writtenBytes: Long = 619_678_744,
        droppedBlocks: Long = 0,
        writeErrors: Long = 0,
        usbWaitErrors: Long = 0,
        usbRequeueFailures: Long = 0,
        evt3TimeHighJumps: Long = 0,
        maxTimeHighStep: Int = 1,
        drainCompleted: Boolean = true,
        evt3MonitorTokens: Long = 0,
        evt3ContinuationTokens: Long = 0
    ) = RecordingIntegrity(
        sessionId = 1L,
        enqueuedBlocks = enqueuedBlocks,
        enqueuedBytes = enqueuedBytes,
        writtenBlocks = writtenBlocks,
        writtenBytes = writtenBytes,
        droppedBlocks = droppedBlocks,
        droppedBytes = 0,
        writeErrors = writeErrors,
        maxQueueDepth = 4,
        usbWaitErrors = usbWaitErrors,
        usbRequeueFailures = usbRequeueFailures,
        evt3TimeHighTokens = 218_072,
        evt3TimeHighJumps = evt3TimeHighJumps,
        maxTimeHighStep = maxTimeHighStep,
        maxUsbBlockGapMs = 19.910f,
        oddLengthUsbBlocks = 0,
        drainCompleted = drainCompleted,
        evt3MonitorTokens = evt3MonitorTokens,
        evt3ContinuationTokens = evt3ContinuationTokens
    )

    @Test
    fun cleanAndContinuousSessionIsOk() {
        val result = integrity()
        assertTrue(result.isClean)
        assertTrue(result.isSourceContinuous)
        assertEquals("ok", result.status)
        assertEquals(0f, result.maxTimelineGapMs, 0.001f)
    }

    /** The 2026-08-17 full-frame sample: disk path perfect, sensor timeline full of holes. */
    @Test
    fun cleanDiskPathWithTimelineGapsIsNotReportedComplete() {
        val result = integrity(evt3TimeHighJumps = 32, maxTimeHighStep = 21)
        assertTrue("host path was clean", result.isClean)
        assertFalse("timeline skipped 32 times", result.isSourceContinuous)
        assertEquals("source_gaps", result.status)
    }

    /** One skipped TIME_HIGH step is already a 4 ms hole — no tolerance threshold. */
    @Test
    fun singleTimeHighJumpIsEnoughToFlagSource() {
        assertEquals("source_gaps", integrity(evt3TimeHighJumps = 1, maxTimeHighStep = 2).status)
    }

    /** Host-side loss is the more severe defect and must win the label. */
    @Test
    fun hostLossOutranksSourceGaps() {
        val result = integrity(
            writtenBlocks = 5000,
            droppedBlocks = 63,
            evt3TimeHighJumps = 32,
            maxTimeHighStep = 21
        )
        assertFalse(result.isClean)
        assertFalse(result.isSourceContinuous)
        assertEquals("corrupt", result.status)
    }

    @Test
    fun writeErrorsAndUsbErrorsStillReportCorrupt() {
        assertEquals("corrupt", integrity(writeErrors = 1).status)
        assertEquals("corrupt", integrity(usbWaitErrors = 1).status)
        assertEquals("corrupt", integrity(usbRequeueFailures = 1).status)
        assertEquals("corrupt", integrity(drainCompleted = false).status)
    }

    @Test
    fun sessionWithNoBlocksIsEmptyRegardlessOfTimeline() {
        val result = integrity(
            enqueuedBlocks = 0,
            writtenBlocks = 0,
            enqueuedBytes = 0,
            writtenBytes = 0,
            evt3TimeHighJumps = 5
        )
        assertEquals("empty", result.status)
    }

    /** One TIME_HIGH step is 4096 µs; the 08-17 sample's step of 21 is ~86 ms. */
    @Test
    fun maxTimelineGapConvertsTimeHighStepsToMilliseconds() {
        assertEquals(86.016f, integrity(evt3TimeHighJumps = 32, maxTimeHighStep = 21).maxTimelineGapMs, 0.001f)
        assertEquals(8.192f, integrity(evt3TimeHighJumps = 1, maxTimeHighStep = 2).maxTimelineGapMs, 0.001f)
    }

    /** Monitoring telemetry is recorded for offline decoding; it must not sway the verdict. */
    @Test
    fun monitorTokensAreTelemetryOnly() {
        val result = integrity(evt3MonitorTokens = 298_524, evt3ContinuationTokens = 106_602)
        assertEquals("ok", result.status)
        assertEquals(298_524L, result.evt3MonitorTokens)
        assertEquals(106_602L, result.evt3ContinuationTokens)
    }
}
