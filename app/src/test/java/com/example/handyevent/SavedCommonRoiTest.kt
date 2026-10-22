package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test

class SavedCommonRoiTest {
    private val rgb = RgbRoiGeometry(SensorGeometry(640, 480), 40, 30, 560, 420, 90, "camera/外部+1")
    private val geometry = CommonRoiGeometry(rgb, SensorGeometry(1280, 720), 270)
    private val profile = SavedCommonRoi(geometry,
        AlgorithmBox(100.25f, 80.75f, 420.125f, 350.5f), AlgorithmBox(-0.0f, 100f, 1000f, 650f))

    private fun decoded(value: SavedCommonRoi): SavedCommonRoi =
        (SavedCommonRoiCodec.decode(SavedCommonRoiCodec.encode(value)) as SavedCommonRoiLoadResult.Loaded).profile

    private fun reasons(current: CommonRoiGeometry = geometry, rgbGeneration: Long = 101, eventGeneration: Long = 202):
        Set<CommonRoiMismatch> = (profile.restore(current, rgbGeneration, eventGeneration) as CommonRoiRestoreResult.Mismatch).reasons

    @Test fun serializationPreservesEveryFieldAndFloatBit() {
        for (rgbRotation in listOf(0, 90, 180, 270)) for (eventRotation in listOf(0, 90, 180, 270)) {
            val expected = profile.copy(geometry = geometry.copy(rgb = rgb.copy(rotationDegrees = rgbRotation), eventRotation = eventRotation))
            val actual = decoded(expected)
            assertEquals(expected, actual)
            assertEquals(expected.event.x1.toRawBits(), actual.event.x1.toRawBits())
            assertEquals(expected.rgb.x1.toRawBits(), actual.rgb.x1.toRawBits())
            assertEquals(expected.rgb.y2.toRawBits(), actual.rgb.y2.toRawBits())
        }
        assertSame(SavedCommonRoiLoadResult.Missing, SavedCommonRoiCodec.decode(null))
    }

    @Test fun captureDoesNotPersistOrRestoreAnOldGeneration() {
        val old = CommonViewRoi(7, 8, rgb.source, geometry.event, profile.rgb, profile.event)
        val saved = decoded(SavedCommonRoi.capture(old, geometry))
        val restored = (saved.restore(geometry, 901, 902) as CommonRoiRestoreResult.Applied).roi
        assertEquals(901L, restored.regions.rgbGeneration)
        assertEquals(902L, restored.regions.eventGeneration)
        assertEquals(profile.rgb, restored.regions.rgb)
        assertEquals(profile.event, restored.regions.event)
        assertEquals(270, restored.eventRotation)
        assertEquals(setOf(CommonRoiMismatch.INACTIVE_SOURCE), reasons(rgbGeneration = 0))
        assertEquals(setOf(CommonRoiMismatch.INACTIVE_SOURCE), reasons(eventGeneration = -1))
        assertThrows(IllegalArgumentException::class.java) {
            SavedCommonRoi.capture(old, geometry.copy(event = SensorGeometry(640, 480)))
        }
    }

    @Test fun resolutionRotationAndCameraChangesHaveExplicitMismatchReasons() {
        assertEquals(setOf(CommonRoiMismatch.RGB_CAMERA), reasons(geometry.copy(rgb = rgb.copy(cameraId = "1"))))
        assertEquals(setOf(CommonRoiMismatch.RGB_GEOMETRY),
            reasons(geometry.copy(rgb = rgb.copy(source = SensorGeometry(1280, 720)))))
        assertEquals(setOf(CommonRoiMismatch.RGB_ROTATION), reasons(geometry.copy(rgb = rgb.copy(rotationDegrees = 0))))
        assertEquals(setOf(CommonRoiMismatch.EVENT_GEOMETRY), reasons(geometry.copy(event = SensorGeometry(640, 480))))
        assertEquals(setOf(CommonRoiMismatch.EVENT_ROTATION), reasons(geometry.copy(eventRotation = 180)))
        val all = geometry.copy(rgb = rgb.copy(cameraId = "1", rotationDegrees = 180), eventRotation = 90)
        assertEquals(setOf(CommonRoiMismatch.RGB_CAMERA, CommonRoiMismatch.RGB_ROTATION,
            CommonRoiMismatch.EVENT_ROTATION, CommonRoiMismatch.INACTIVE_SOURCE), reasons(all, rgbGeneration = 0))
    }

    @Test fun largerOrTighterEquivalentCropRestoresUnchangedSourceCoordinates() {
        val crops = listOf(rgb.copy(cropLeft = 0, cropTop = 0, cropWidth = 640, cropHeight = 480),
            rgb.copy(cropLeft = 100, cropTop = 80, cropWidth = 321, cropHeight = 271))
        for (crop in crops) {
            val result = profile.restore(geometry.copy(rgb = crop), 31, 32) as CommonRoiRestoreResult.Applied
            assertEquals(profile.rgb, result.roi.regions.rgb)
            assertEquals(profile.event, result.roi.regions.event)
            assertEquals(profile.rgb.x1.toRawBits(), result.roi.regions.rgb.x1.toRawBits())
        }
    }

    @Test fun everySideRejectsACropThatWouldClipTheSavedIntegralRoi() {
        val crops = listOf(
            rgb.copy(cropLeft = 101, cropWidth = 499),
            rgb.copy(cropTop = 81, cropHeight = 369),
            rgb.copy(cropWidth = 380),
            rgb.copy(cropHeight = 320),
        )
        for (crop in crops) {
            assertEquals(setOf(CommonRoiMismatch.RGB_CROP), reasons(geometry.copy(rgb = crop)))
            assertThrows(IllegalArgumentException::class.java) { profile.copy(geometry = geometry.copy(rgb = crop)) }
        }
    }

    @Test fun fullFrameAndFractionalPixelBoundaryRulesAreExact() {
        val full = rgb.copy(cropLeft = 0, cropTop = 0, cropWidth = 640, cropHeight = 480)
        val saved = profile.copy(geometry = geometry.copy(rgb = full), rgb = AlgorithmBox(0f, 0f, 640f, 480f),
            event = AlgorithmBox(0f, 0f, 1280f, 720f))
        assertEquals(saved, decoded(saved))
        val exact = profile.copy(rgb = AlgorithmBox(100f, 80f, 420f, 350f))
        val same = geometry.copy(rgb = rgb.copy(cropLeft = 100, cropTop = 80, cropWidth = 320, cropHeight = 270))
        assertTrue(exact.restore(same, 1, 2) is CommonRoiRestoreResult.Applied)
        val fractional = exact.copy(rgb = exact.rgb.copy(x2 = Math.nextUp(420f)))
        assertEquals(setOf(CommonRoiMismatch.RGB_CROP),
            (fractional.restore(same, 1, 2) as CommonRoiRestoreResult.Mismatch).reasons)
    }

    @Test fun invalidCoordinatesGeometryAndRotationAreRejectedBeforeSaving() {
        for (box in listOf(profile.rgb.copy(x1 = Float.NaN), profile.rgb.copy(y2 = Float.POSITIVE_INFINITY),
            profile.rgb.copy(x1 = -1f), profile.rgb.copy(x2 = profile.rgb.x1),
            profile.rgb.copy(y2 = 480.01f), profile.rgb.copy(x2 = 99f))) {
            assertThrows(IllegalArgumentException::class.java) { profile.copy(rgb = box) }
        }
        for (bad in listOf(0, -1)) assertThrows(IllegalArgumentException::class.java) {
            geometry.copy(event = SensorGeometry(bad, 720))
        }
        assertThrows(IllegalArgumentException::class.java) { rgb.copy(cropWidth = Int.MAX_VALUE) }
        assertThrows(IllegalArgumentException::class.java) { rgb.copy(cropLeft = -1) }
        assertThrows(IllegalArgumentException::class.java) { rgb.copy(cropHeight = 0) }
        assertThrows(IllegalArgumentException::class.java) { rgb.copy(rotationDegrees = 360) }
        assertThrows(IllegalArgumentException::class.java) { geometry.copy(eventRotation = -90) }
        assertThrows(IllegalArgumentException::class.java) { rgb.copy(cameraId = "") }
        assertThrows(IllegalArgumentException::class.java) { rgb.copy(cameraId = "a".repeat(129)) }
        assertThrows(IllegalArgumentException::class.java) { rgb.copy(cameraId = "\uD800") }
    }

    @Test fun malformedOrUnsupportedStorageNeverUsesDefaults() {
        val raw = SavedCommonRoiCodec.encode(profile)
        val malformed = listOf("", "{}", "common-roi:1", raw.dropLast(1), "$raw|extra", "x".repeat(4097),
            raw.replaceFirst("640", "640.0"), raw.replaceFirst("640", "+640"))
        for (bad in malformed) assertTrue("accepted malformed value", SavedCommonRoiCodec.decode(bad) is SavedCommonRoiLoadResult.Invalid)
        assertEquals(SavedCommonRoiLoadResult.Invalid(SavedCommonRoiInvalidReason.UNSUPPORTED_VERSION),
            SavedCommonRoiCodec.decode(raw.replaceFirst("common-roi:1", "common-roi:2")))
        fun mutate(index: Int, field: String) = raw.split('|').toMutableList().also { it[index] = field }.joinToString("|")
        for ((index, field) in listOf(1 to "0", 2 to "2147483648", 5 to "2147483647", 7 to "45",
            10 to "360", 11 to "7fc00000", 13 to "7f800000", 15 to "bf800000", 19 to "ff")) {
            assertTrue("accepted invalid field $index", SavedCommonRoiCodec.decode(mutate(index, field)) is SavedCommonRoiLoadResult.Invalid)
        }
    }

    private class MemoryStorage(var raw: Any? = null) : SavedCommonRoiStorage {
        var failNext = false
        var failRead = false
        override fun read(): Any? {
            if (failRead) throw IllegalStateException("read failure")
            return raw
        }
        override fun write(value: Any?): Boolean {
            raw = value // Like SharedPreferences, memory changes before commit reports failure.
            return if (failNext) { failNext = false; false } else true
        }
    }

    @Test fun storeKeepsOneLatestProfileAndClearRemovesIt() {
        val memory = MemoryStorage()
        val store = SavedCommonRoiStore(memory)
        assertSame(SavedCommonRoiLoadResult.Missing, store.load())
        assertTrue(store.save(profile))
        assertEquals(SavedCommonRoiLoadResult.Loaded(profile), store.load())
        val second = profile.copy(event = profile.event.copy(x1 = 20f))
        assertTrue(store.save(second))
        assertEquals(SavedCommonRoiLoadResult.Loaded(second), SavedCommonRoiStore(memory).load())
        assertTrue(store.clear())
        assertNull(store.readRaw())
        assertSame(SavedCommonRoiLoadResult.Missing, store.load())
    }

    @Test fun storageFailuresAreReportedAndDoNotReplaceThePreviousMemoryValue() {
        val memory = MemoryStorage()
        val store = SavedCommonRoiStore(memory)
        assertTrue(store.save(profile))
        val original = store.readRaw()
        memory.failNext = true
        assertFalse(store.save(profile.copy(event = profile.event.copy(x1 = 20f))))
        assertEquals(original, store.readRaw())
        memory.failNext = true
        assertFalse(store.clear())
        assertEquals(original, store.readRaw())
        memory.failRead = true
        assertEquals(SavedCommonRoiLoadResult.Invalid(SavedCommonRoiInvalidReason.STORAGE_READ), store.load())
        assertFalse(store.save(profile))
    }

    @Test fun instrumentationBackupPreservesMissingCorruptAndWrongTypedValues() {
        val memory = MemoryStorage()
        val store = SavedCommonRoiStore(memory)
        for (original in listOf(null, "truncated user's original", 9, 7L, true, .25f, setOf("saved", "other"))) {
            memory.raw = original
            val backup = store.readRaw()
            assertTrue(store.save(profile))
            assertTrue(store.restoreRaw(backup))
            assertEquals(original, memory.raw)
            if (original != null && original !is String)
                assertEquals(SavedCommonRoiLoadResult.Invalid(SavedCommonRoiInvalidReason.STORAGE_TYPE), store.load())
        }
        val mutable = mutableSetOf("saved")
        memory.raw = mutable
        val backup = store.readRaw()
        mutable += "later"
        assertEquals(setOf("saved"), backup)
    }
}
