package com.example.handyevent

import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ScrollView
import androidx.activity.OnBackPressedCallback
import androidx.lifecycle.LifecycleOwner
import com.google.android.material.button.MaterialButton
import kotlin.math.abs

/** Overlay-only controls: opening a drawer never resizes either camera or its ROI transform. */
internal class PreviewChromeController(activity: MainActivity, private val root: FrameLayout,
                                       owner: LifecycleOwner) : AutoCloseable {
    private fun dp(value: Int) = (value * root.resources.displayMetrics.density).toInt()
    private val column = root.findViewById<LinearLayout>(R.id.previewColumn)
    private val roi = root.findViewById<View>(R.id.commonRoiControls)
    private val roiStatus = root.findViewById<android.widget.TextView>(R.id.tvCommonRoiStatus)
    private val sheet = LinearLayout(root.context).apply {
        id = R.id.previewControlSheet
        orientation = LinearLayout.VERTICAL
        setBackgroundColor(0xF5101925.toInt())
        elevation = dp(10).toFloat()
        visibility = View.GONE
        isClickable = true
    }
    private val pages = List(3) { LinearLayout(root.context).apply { orientation = LinearLayout.VERTICAL } }
    private val scroll = ScrollView(root.context).apply { isFillViewport = false }
    private val pageHost = FrameLayout(root.context)
    private val handle = Button(root.context).apply {
        id = R.id.btnPreviewDrawer
        text = "⌄ 控制"
        textSize = 12f
        minHeight = 0
        minimumHeight = 0
        setPadding(dp(8), 0, dp(8), 0)
        setTextColor(0xFFFFFFFF.toInt())
        setBackgroundColor(0xA5101925.toInt())
        contentDescription = "下拉或点按展开预览控制面板"
    }
    private var calibration = false
    private var selected = 0
    private val back = object : OnBackPressedCallback(false) {
        override fun handleOnBackPressed() { collapse() }
    }
    private val layoutListener = View.OnLayoutChangeListener { _, _, _, _, _, _, _, _, _ -> resizeSheet() }

    init {
        // Keep the existing views and listeners, with a single new owner of their placement.
        move(root.findViewById(R.id.previewTopBar), pages[0])
        move(root.findViewById(R.id.algorithmModeGroup), pages[0])
        move(root.findViewById(R.id.btnCommonRoiSetup), pages[0])
        move(root.findViewById(R.id.tvDagrLiveStatus), pages[2])
        move(root.findViewById(R.id.tvCommonRoiStatus), pages[2])
        move(roi, pages[0])
        move(root.findViewById(R.id.previewBottomBar), pages[1])
        move(root.findViewById(R.id.eventPreviewHud), pages[2])
        move(root.findViewById(R.id.tvImuOverlay), pages[2])
        move(root.findViewById(R.id.tvVibrationOverlay), pages[2])

        val tabs = LinearLayout(root.context).apply { orientation = LinearLayout.HORIZONTAL }
        listOf("控制", "拍摄", "数据", "收起 ↑").forEachIndexed { index, label ->
            tabs.addView(MaterialButton(root.context, null, com.google.android.material.R.attr.materialButtonOutlinedStyle).apply {
                id = when (index) { 0 -> R.id.btnPreviewControls; 1 -> R.id.btnPreviewCapture
                    2 -> R.id.btnPreviewData; else -> R.id.btnPreviewCollapse }
                text = label; textSize = 12f
                cornerRadius = dp(10)
                setOnClickListener { if (index == 3) collapse() else showPage(index) }
            }, LinearLayout.LayoutParams(0, dp(48), 1f).apply { marginStart = dp(4); marginEnd = dp(4) })
        }
        sheet.addView(tabs)
        sheet.addView(scroll, LinearLayout.LayoutParams(-1, 0, 1f))
        scroll.addView(pageHost, FrameLayout.LayoutParams(-1, -2))
        pages.forEach { pageHost.addView(it, FrameLayout.LayoutParams(-1, -2)) }
        root.addView(sheet, FrameLayout.LayoutParams(-1, dp(260), Gravity.TOP))
        root.addView(handle, FrameLayout.LayoutParams(dp(116), dp(40), Gravity.TOP or Gravity.CENTER_HORIZONTAL))
        handle.setOnClickListener { expand() }
        // Only the handle and tab strip own this gesture. ROI dragging and preview touches pass through.
        var downY = 0f
        var downX = 0f
        val gesture = View.OnTouchListener { view, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> { downY = event.rawY; downX = event.rawX; true }
                MotionEvent.ACTION_UP -> {
                    val dy = event.rawY - downY
                    if (abs(event.rawX - downX) < dp(80) && abs(dy) > dp(20)) {
                        if (dy > 0) expand() else collapse()
                    } else view.performClick()
                    true
                }
                MotionEvent.ACTION_CANCEL -> true
                else -> true
            }
        }
        handle.setOnTouchListener(gesture)
        tabs.setOnTouchListener(gesture)
        for (i in 0 until tabs.childCount) tabs.getChildAt(i).setOnTouchListener(gesture)
        activity.onBackPressedDispatcher.addCallback(owner, back)
        root.addOnLayoutChangeListener(layoutListener)
        showPage(0)
    }

    private fun move(view: View, parent: LinearLayout) {
        (view.parent as? ViewGroup)?.removeView(view)
        parent.addView(view, LinearLayout.LayoutParams(-1, -2))
    }
    private fun showPage(index: Int) {
        selected = index
        pages.forEachIndexed { i, page -> page.visibility = if (i == index) View.VISIBLE else View.GONE }
        scroll.scrollTo(0, 0)
        resizeSheet()
    }
    private fun resizeSheet() {
        if (root.height <= 0) return
        val wanted = dp(if (selected == 1) 176 else 276).coerceAtMost((root.height * .75f).toInt())
        if (sheet.layoutParams.height != wanted) {
            sheet.layoutParams = (sheet.layoutParams as FrameLayout.LayoutParams).apply { height = wanted }
        }
    }
    fun setCalibration(value: Boolean) {
        if (calibration == value) return
        calibration = value
        if (value) {
            (roi.parent as ViewGroup).removeView(roi)
            (roiStatus.parent as ViewGroup).removeView(roiStatus)
            roiStatus.maxLines = 1
            (roi as LinearLayout).addView(roiStatus, 0, LinearLayout.LayoutParams(-1, -2))
            // The single compact editing row reserves space so all four corner handles remain reachable.
            column.addView(roi, LinearLayout.LayoutParams(-1, -2))
            collapse()
        } else {
            move(roiStatus, pages[2])
            roiStatus.maxLines = 2
            move(roi, pages[0])
        }
    }
    fun expand() {
        sheet.animate().cancel()
        sheet.visibility = View.VISIBLE
        sheet.translationY = -dp(20).toFloat()
        sheet.alpha = 0f
        sheet.animate().translationY(0f).alpha(1f).setDuration(160).start()
        handle.visibility = View.GONE
        back.isEnabled = true
    }
    fun collapse() {
        sheet.animate().cancel()
        sheet.visibility = View.GONE
        sheet.translationY = 0f
        handle.visibility = View.VISIBLE
        back.isEnabled = false
    }
    override fun close() {
        sheet.animate().cancel()
        root.removeOnLayoutChangeListener(layoutListener)
        back.remove()
    }
}
