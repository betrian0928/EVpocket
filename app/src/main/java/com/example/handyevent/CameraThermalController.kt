package com.example.handyevent

import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureRequest
import android.util.Log
import android.util.Range
import androidx.camera.camera2.interop.Camera2CameraControl
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.CaptureRequestOptions
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.Camera
import java.util.concurrent.Executor

/** Supported sensor FPS range, separate from android.util.Range for JVM policy tests. */
internal data class CameraThermalFpsRange(val lower: Int, val upper: Int) {
    override fun toString(): String = "$lower..$upper"
}

/** Never invent an unsupported fixed rate: a 15..30 range does not cap the sensor at 15. */
internal fun chooseThermalFpsRange(
    supported: List<CameraThermalFpsRange>, targetFps: Int
): CameraThermalFpsRange? {
    require(targetFps > 0)
    val valid = supported.filter { it.lower > 0 && it.upper >= it.lower }.distinct()
    val capped = valid.filter { it.upper <= targetFps }
    if (capped.isNotEmpty()) {
        return capped.maxWithOrNull(compareBy<CameraThermalFpsRange> { it.upper }.thenBy { it.lower })
    }
    // When the HAL cannot cap this low, choose the smallest supported upper bound, then
    // the lower bound nearest the target without excluding it. Report the actual range.
    val smallestUpper = valid.minOfOrNull { it.upper } ?: return null
    val nearest = valid.filter { it.upper == smallestUpper }
    return nearest.filter { it.lower <= targetFps }.maxByOrNull { it.lower }
        ?: nearest.minByOrNull { it.lower }
}

/**
 * Changes the running camera's AE frame rate without rebinding or changing its geometry.
 * close() only releases this controller's references; the camera owner still owns unbind.
 */
@androidx.annotation.OptIn(ExperimentalCamera2Interop::class)
internal class CameraThermalController : AutoCloseable {
    private val lock = Any()
    private var control: Camera2CameraControl? = null
    private var supported = emptyList<CameraThermalFpsRange>()
    private val requests = CameraThermalRequestGate()

    @Volatile var requestedFps: Int = 30
        private set
    @Volatile var requestedRange: CameraThermalFpsRange? = null
        private set
    /** Repeating capture request confirmed by CameraX; measured sensor FPS may differ. */
    @Volatile var appliedRange: CameraThermalFpsRange? = null
        private set
    @Volatile var requestPending: Boolean = false
        private set
    @Volatile var lastError: String? = null
        private set

    fun attach(camera: Camera) = synchronized(lock) {
        invalidateLocked()
        try {
            control = Camera2CameraControl.from(camera.cameraControl)
            supported = Camera2CameraInfo.from(camera.cameraInfo).getCameraCharacteristic(
                CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES
            )?.map { CameraThermalFpsRange(it.lower, it.upper) }.orEmpty()
            requestLocked()
        } catch (error: Exception) {
            control = null
            reportFailureLocked("attach", error)
        }
    }

    fun setTargetFps(fps: Int) = synchronized(lock) {
        require(fps > 0)
        requestedFps = fps
        requestLocked()
    }

    private fun requestLocked() {
        val cameraControl = control ?: return
        val range = chooseThermalFpsRange(supported, requestedFps)
        if (range == null) {
            requestedRange = null
            lastError = "Camera exposes no valid AE FPS ranges"
            Log.w(TAG, "CAMERA_THERMAL $lastError")
            return
        }
        if (range == requestedRange && requestPending) return
        if (range == appliedRange && !requestPending && lastError == null) {
            requestedRange = range
            return
        }
        requestedRange = range
        lastError = null
        requestPending = true
        val ticket = requests.begin()
        if (range.upper > requestedFps) {
            Log.w(TAG, "CAMERA_THERMAL target=$requestedFps unsupported as a cap; selected=$range")
        }
        try {
            val options = CaptureRequestOptions.Builder().setCaptureRequestOption(
                CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, Range(range.lower, range.upper)
            ).build()
            // setCaptureRequestOptions clears every other interop option first. Merging
            // changes only the FPS key and preserves settings owned by other callers.
            val future = cameraControl.addCaptureRequestOptions(options)
            future.addListener({
                synchronized(lock) {
                    if (!requests.accepts(ticket)) return@synchronized
                    requestPending = false
                    try {
                        future.get() // Listener runs only after completion; this does not block.
                        appliedRange = range
                        lastError = null
                        Log.i(TAG, "CAMERA_THERMAL target=$requestedFps applied=$range")
                    } catch (error: Exception) {
                        reportFailureLocked("apply $range", error)
                    }
                }
            }, DIRECT_EXECUTOR)
        } catch (error: Exception) {
            if (requests.accepts(ticket)) {
                requestPending = false
                reportFailureLocked("submit $range", error)
            }
        }
    }

    private fun reportFailureLocked(operation: String, error: Exception) {
        val cause = error.cause ?: error
        lastError = "$operation: ${cause.javaClass.simpleName}: ${cause.message.orEmpty()}"
        Log.w(TAG, "CAMERA_THERMAL $lastError", cause)
        // Leave appliedRange at the last confirmed range. A later setTargetFps call,
        // including the same target, retries because lastError remains non-null.
    }

    private fun invalidateLocked() {
        requests.invalidate()
        control = null
        supported = emptyList()
        requestedRange = null
        appliedRange = null
        requestPending = false
        lastError = null
    }

    override fun close() = synchronized(lock) { invalidateLocked() }

    private companion object {
        const val TAG = "CameraThermal"
        val DIRECT_EXECUTOR = Executor { it.run() }
    }
}

/** Serialized by the controller lock; old camera futures cannot publish a new binding's state. */
internal class CameraThermalRequestGate {
    private var version = 0L
    fun begin(): Long = ++version
    fun invalidate() { version++ }
    fun accepts(ticket: Long): Boolean = ticket == version
}
