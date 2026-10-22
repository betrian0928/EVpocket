package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test

class DagrThermalPolicyTest {
    @Test fun warmerLevelsReduceDutyCycleWithoutStoppingAtSevere() {
        assertEquals(0L,DagrThermalPolicy.restNs(100_000_000L,0))
        assertEquals(50_000_000L,DagrThermalPolicy.restNs(100_000_000L,1))
        assertEquals(350_000_000L,DagrThermalPolicy.restNs(100_000_000L,2))
        assertEquals(350_000_000L,DagrThermalPolicy.restNs(300_000_000L,2))
        assertEquals(600_000_000L,DagrThermalPolicy.restNs(600_000_000L,2))
        assertEquals(1_000_000_000L,DagrThermalPolicy.restNs(100_000_000L,3))
        assertEquals(1_000_000_000L,DagrThermalPolicy.restNs(600_000_000L,3))
    }
    @Test fun hotIdleVoteIsExplicitlyRestoredAfterCooling() {
        for (level in listOf(0,1,2,3,2,1,0)) assertEquals(
            if(level>=2) "power_saver" else "sustained_high_performance", DagrThermalPolicy.qnnPostRunMode(level))
    }
    @Test fun slowResultsDoNotCreateUnboundedQueuedDelays() {
        assertEquals(1_000_000_000L,DagrThermalPolicy.restNs(20_000_000_000L,2))
    }
}
