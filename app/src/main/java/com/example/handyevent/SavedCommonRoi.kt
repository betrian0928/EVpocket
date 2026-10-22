package com.example.handyevent

import kotlin.math.ceil
import kotlin.math.floor

/** Geometry of an unrotated CameraX analysis buffer, independent of any preview widget. */
internal data class RgbRoiGeometry(
    val source: SensorGeometry,
    val cropLeft: Int,
    val cropTop: Int,
    val cropWidth: Int,
    val cropHeight: Int,
    val rotationDegrees: Int,
    /** Android logical camera ID. It is not an external camera or fixture identity. */
    val cameraId: String,
) {
    init {
        require(source.width > 0 && source.height > 0)
        require(cropLeft >= 0 && cropTop >= 0 && cropWidth > 0 && cropHeight > 0)
        require(cropLeft.toLong() + cropWidth <= source.width.toLong())
        require(cropTop.toLong() + cropHeight <= source.height.toLong())
        require(orthogonal(rotationDegrees))
        require(cameraId.isNotBlank() && cameraId.length <= 128)
        require(String(cameraId.toByteArray(Charsets.UTF_8), Charsets.UTF_8) == cameraId)
    }

    /** Mirrors DagrLiveRoi.imageRoi's floor/ceil, without its implicit clipping. */
    internal fun containsIntegralRoi(box: AlgorithmBox): Boolean =
        validRoiBox(box, source) && floor(box.x1.toDouble()) >= cropLeft.toDouble() &&
            floor(box.y1.toDouble()) >= cropTop.toDouble() &&
            ceil(box.x2.toDouble()) <= (cropLeft.toLong() + cropWidth).toDouble() &&
            ceil(box.y2.toDouble()) <= (cropTop.toLong() + cropHeight).toDouble()
}

internal data class CommonRoiGeometry(
    val rgb: RgbRoiGeometry,
    val event: SensorGeometry,
    val eventRotation: Int,
) {
    init {
        require(event.width > 0 && event.height > 0)
        require(orthogonal(eventRotation))
    }
}

internal enum class CommonRoiMismatch {
    RGB_CAMERA, RGB_GEOMETRY, RGB_CROP, RGB_ROTATION, EVENT_GEOMETRY, EVENT_ROTATION, INACTIVE_SOURCE,
}

internal sealed class CommonRoiRestoreResult {
    data class Applied(val roi: DagrLiveRoi) : CommonRoiRestoreResult()
    data class Mismatch(val reasons: Set<CommonRoiMismatch>) : CommonRoiRestoreResult()
}

/** One saved pair of source-coordinate rectangles. No generation, image, or screen matrix is stored. */
internal data class SavedCommonRoi(
    val geometry: CommonRoiGeometry,
    val rgb: AlgorithmBox,
    val event: AlgorithmBox,
) {
    init {
        require(geometry.rgb.containsIntegralRoi(rgb)) { "RGB ROI must be fully inside the analysis crop" }
        require(validRoiBox(event, geometry.event)) { "Event ROI must be inside the source geometry" }
    }

    /**
     * Caller supplies metadata from the currently active sources. Old generation IDs
     * are never restored. A changed crop is safe only if it contains the entire saved
     * integral RGB sampling crop; source coordinates are never scaled or clipped.
     */
    fun restore(current: CommonRoiGeometry, rgbGeneration: Long, eventGeneration: Long): CommonRoiRestoreResult {
        val reasons = linkedSetOf<CommonRoiMismatch>()
        if (rgbGeneration <= 0 || eventGeneration <= 0) reasons += CommonRoiMismatch.INACTIVE_SOURCE
        if (current.rgb.cameraId != geometry.rgb.cameraId) reasons += CommonRoiMismatch.RGB_CAMERA
        if (current.rgb.source != geometry.rgb.source) reasons += CommonRoiMismatch.RGB_GEOMETRY
        if (current.rgb.rotationDegrees != geometry.rgb.rotationDegrees) reasons += CommonRoiMismatch.RGB_ROTATION
        if (!current.rgb.containsIntegralRoi(rgb)) reasons += CommonRoiMismatch.RGB_CROP
        if (current.event != geometry.event) reasons += CommonRoiMismatch.EVENT_GEOMETRY
        if (current.eventRotation != geometry.eventRotation) reasons += CommonRoiMismatch.EVENT_ROTATION
        if (reasons.isNotEmpty()) return CommonRoiRestoreResult.Mismatch(reasons.toSet())
        return CommonRoiRestoreResult.Applied(DagrLiveRoi(CommonViewRoi(
            rgbGeneration, eventGeneration, current.rgb.source, current.event, rgb, event), current.eventRotation))
    }

    companion object {
        fun capture(regions: CommonViewRoi, geometry: CommonRoiGeometry): SavedCommonRoi {
            require(regions.rgbGeometry == geometry.rgb.source && regions.eventGeometry == geometry.event)
            return SavedCommonRoi(geometry, regions.rgb, regions.event)
        }
    }
}

internal enum class SavedCommonRoiInvalidReason { MALFORMED, UNSUPPORTED_VERSION, INVALID_VALUES, STORAGE_TYPE, STORAGE_READ }

internal sealed class SavedCommonRoiLoadResult {
    data object Missing : SavedCommonRoiLoadResult()
    data class Loaded(val profile: SavedCommonRoi) : SavedCommonRoiLoadResult()
    data class Invalid(val reason: SavedCommonRoiInvalidReason) : SavedCommonRoiLoadResult()
}

/**
 * Strict, bounded format for one private preference value. The 20 fields are:
 * version; RGB source W/H, crop L/T/W/H, rotation; event W/H, rotation;
 * RGB/event rectangle coordinates as eight raw float32 hex words; UTF-8 camera ID hex.
 * Integer encodings avoid locale and float decimal round-trip changes. There are no
 * optional defaults: truncated, unknown-version and invalid profiles cannot be applied.
 */
internal object SavedCommonRoiCodec {
    private const val VERSION = "common-roi:1"
    private val integer = Regex("0|[1-9][0-9]{0,9}")
    private val floatWord = Regex("[0-9a-fA-F]{8}")
    private val hex = Regex("[0-9a-fA-F]+")

    fun encode(profile: SavedCommonRoi): String {
        val g = profile.geometry
        val rgb = g.rgb
        val fields = mutableListOf(VERSION)
        fields += listOf(rgb.source.width, rgb.source.height, rgb.cropLeft, rgb.cropTop,
            rgb.cropWidth, rgb.cropHeight, rgb.rotationDegrees, g.event.width, g.event.height,
            g.eventRotation).map(Int::toString)
        fields += listOf(profile.rgb.x1, profile.rgb.y1, profile.rgb.x2, profile.rgb.y2,
            profile.event.x1, profile.event.y1, profile.event.x2, profile.event.y2)
            .map { it.toRawBits().toUInt().toString(16).padStart(8, '0') }
        fields += rgb.cameraId.toByteArray(Charsets.UTF_8).joinToString("") {
            (it.toInt() and 255).toString(16).padStart(2, '0')
        }
        return fields.joinToString("|")
    }

    fun decode(raw: String?): SavedCommonRoiLoadResult {
        if (raw == null) return SavedCommonRoiLoadResult.Missing
        fun invalid(reason: SavedCommonRoiInvalidReason) = SavedCommonRoiLoadResult.Invalid(reason)
        if (raw.isEmpty() || raw.length > 4096) return invalid(SavedCommonRoiInvalidReason.MALFORMED)
        val fields = raw.split('|')
        if (!fields[0].startsWith("common-roi:")) return invalid(SavedCommonRoiInvalidReason.MALFORMED)
        if (fields[0] != VERSION) return invalid(SavedCommonRoiInvalidReason.UNSUPPORTED_VERSION)
        if (fields.size != 20 || (1..10).any { !integer.matches(fields[it]) } ||
            (11..18).any { !floatWord.matches(fields[it]) } ||
            fields[19].isEmpty() || fields[19].length > 1024 || fields[19].length % 2 != 0 || !hex.matches(fields[19]))
            return invalid(SavedCommonRoiInvalidReason.MALFORMED)
        return try {
            fun int(index: Int) = fields[index].toInt()
            fun float(index: Int) = Float.fromBits(fields[index].toLong(16).toInt())
            fun box(index: Int) = AlgorithmBox(float(index), float(index + 1), float(index + 2), float(index + 3))
            val bytes = ByteArray(fields[19].length / 2) { index ->
                fields[19].substring(2 * index, 2 * index + 2).toInt(16).toByte()
            }
            val cameraId = String(bytes, Charsets.UTF_8)
            require(cameraId.toByteArray(Charsets.UTF_8).contentEquals(bytes))
            val rgb = RgbRoiGeometry(SensorGeometry(int(1), int(2)), int(3), int(4), int(5), int(6), int(7), cameraId)
            val geometry = CommonRoiGeometry(rgb, SensorGeometry(int(8), int(9)), int(10))
            SavedCommonRoiLoadResult.Loaded(SavedCommonRoi(geometry, box(11), box(15)))
        } catch (_: IllegalArgumentException) {
            invalid(SavedCommonRoiInvalidReason.INVALID_VALUES)
        }
    }
}

private fun orthogonal(rotation: Int): Boolean = rotation == 0 || rotation == 90 || rotation == 180 || rotation == 270

private fun validRoiBox(box: AlgorithmBox, geometry: SensorGeometry): Boolean =
    box.x1.isFinite() && box.y1.isFinite() && box.x2.isFinite() && box.y2.isFinite() &&
        box.x1 >= 0f && box.y1 >= 0f && box.x2 > box.x1 && box.y2 > box.y1 &&
        box.x2.toDouble() <= geometry.width.toDouble() && box.y2.toDouble() <= geometry.height.toDouble()
