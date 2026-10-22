package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test

class DetectionClassCompatibilityTest {
    @Test fun sameLocalClassNumberDoesNotMeanSameSemanticCategory() {
        val dagr = DetectionClassCompatibility.Model.DAGR_DSEC
        val event = DetectionClassCompatibility.Model.EVENT_PERSON_YOLO
        assertFalse(DetectionClassCompatibility.compatible(dagr, 0, event, 0))
        assertTrue(DetectionClassCompatibility.compatible(dagr, 1, event, 0))
        assertEquals(DetectionClassCompatibility.Category.ROAD_VEHICLE,
            DetectionClassCompatibility.category(dagr, 0))
    }

    @Test fun unknownClassCannotMatchEvenTheSameUnknownNumber() {
        val event = DetectionClassCompatibility.Model.EVENT_PERSON_YOLO
        assertFalse(DetectionClassCompatibility.compatible(event, 9, event, 9))
        assertFalse(DetectionClassCompatibility.compatible(event, -1, event, -1))
        assertTrue(DetectionClassCompatibility.compatible(event, 0,
            DetectionClassCompatibility.Model.MOS_PEDRO, 0))
    }
}
