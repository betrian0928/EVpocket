package com.example.handyevent

import android.content.pm.ActivityInfo
import android.view.View
import android.widget.LinearLayout
import androidx.activity.OnBackPressedCallback
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.lifecycle.LifecycleOwner

/** Reuses the actual camera surfaces and ROI editor; never screenshots or a second camera session. */
internal class DagrFocusController(private val activity: MainActivity, private val root: View,
                                   owner: LifecycleOwner, private val exit: () -> Unit) {
    private val panes = root.findViewById<LinearLayout>(R.id.cameraPanes)
    private val controls = root.findViewById<View>(R.id.commonRoiControls)
    private var originalOrientation = activity.requestedOrientation
    private val bars get() = WindowCompat.getInsetsController(activity.window, activity.window.decorView)
    private var active = false
    private var calibrating = false
    private var sensorOrientation = false
    private val back = object : OnBackPressedCallback(false) {
        override fun handleOnBackPressed() {
            if (activity.findViewById<View>(R.id.overlayContainer).visibility == View.VISIBLE) activity.closeOverlay()
            else exit()
        }
    }
    init {
        activity.onBackPressedDispatcher.addCallback(owner,back)
        root.findViewById<View>(R.id.btnDagrExit).setOnClickListener { back.handleOnBackPressed() }
        root.findViewById<View>(R.id.btnDagrRotateEvent).setOnClickListener {
            root.findViewById<View>(R.id.btnRotateEvent).performClick()
        }
        root.addOnLayoutChangeListener { _,_,_,_,_,_,_,_,_ -> arrangePanes() }
    }
    fun setActive(value: Boolean, calibration: Boolean = false) {
        calibrating = calibration
        back.isEnabled = value || calibration
        val useSensor = value || calibration
        if (sensorOrientation != useSensor) {
            sensorOrientation = useSensor
            if (useSensor) {
                originalOrientation = activity.requestedOrientation
                activity.requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_FULL_SENSOR
            } else activity.requestedOrientation = originalOrientation
        }
        if (active==value) { arrangePanes(); return }
        active=value
        if (value) {
            controls.setBackgroundColor(0xD90B1524.toInt())
            // Drawer visibility is owned by PreviewChromeController.
            bars.systemBarsBehavior=WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            bars.hide(WindowInsetsCompat.Type.systemBars())
        } else {
            controls.setBackgroundColor(android.graphics.Color.TRANSPARENT)
            bars.show(WindowInsetsCompat.Type.systemBars())
        }
        arrangePanes()
    }
    private fun arrangePanes() {
        val horizontal=root.width>root.height
        val wanted=if(horizontal)LinearLayout.HORIZONTAL else LinearLayout.VERTICAL
        if (panes.orientation==wanted) return
        panes.orientation=wanted
        for (i in 0 until panes.childCount) panes.getChildAt(i).layoutParams=LinearLayout.LayoutParams(
            if(horizontal)0 else -1,if(horizontal)-1 else 0,1f)
    }
    fun close() { setActive(false); back.remove() }
}
