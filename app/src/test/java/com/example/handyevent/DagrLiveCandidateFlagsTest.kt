package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test
import java.util.concurrent.TimeUnit

class DagrLiveCandidateFlagsTest {
    @Test fun sessionsKeepIndependentFlagsAndDoNotChangeLaterDefaults() {
        fun session(overflow: Boolean = false, backpressure: Boolean = false, native: Boolean = false) =
            DagrLiveSession({ error("No model is needed to read applied paths") }, { EventSourceState() },
                { RgbSourceState() }, nativeInput = native, skipOverflowMapping = overflow, rgbBackpressure = backpressure)
        val default = session()
        val candidate = session(true, true)
        val native = session(true, native = true)
        val later = session()
        try {
            assertTrue(candidate.inputStats().overflowMappingEnabled)
            assertTrue(candidate.inputStats().rgbBackpressureEnabled)
            for (baseline in listOf(default, later)) {
                assertFalse(baseline.inputStats().overflowMappingEnabled)
                assertFalse(baseline.inputStats().rgbBackpressureEnabled)
                assertTrue(baseline.inputStats().toJson().contains("\"overflowMappingEnabled\":false"))
            }
            assertFalse("Kotlin shortcut is not active on the native path", native.inputStats().overflowMappingEnabled)
        } finally {
            for (item in listOf(default, candidate, native, later)) {
                item.close(); assertTrue(item.awaitClosed(5, TimeUnit.SECONDS))
            }
        }
    }
}
