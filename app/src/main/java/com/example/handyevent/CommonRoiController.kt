package com.example.handyevent

import android.graphics.RectF
import android.view.View
import android.widget.Button
import android.widget.TextView
import android.annotation.SuppressLint
import androidx.annotation.OptIn
import androidx.camera.view.PreviewView
import androidx.camera.view.TransformExperimental
import androidx.camera.view.transform.CoordinateTransform

/** Main-thread manual rectangles. The live DAGr path uses them as an explicit coarse mapping. */
// CameraX exposes the PreviewView/ImageProxy coordinate transforms only as experimental API.
@OptIn(markerClass = [TransformExperimental::class])
@SuppressLint("RestrictedApi")
internal class CommonRoiController(root: View, private val rotation: () -> Int) : AutoCloseable {
    private val row: View = root.findViewById(R.id.commonRoiControls)
    private val status: TextView = root.findViewById(R.id.tvCommonRoiStatus)
    private val edit: Button = root.findViewById(R.id.btnCommonRoiEdit)
    private val reset: Button = root.findViewById(R.id.btnCommonRoiReset)
    private val rgbOverlay: CommonRoiOverlay = root.findViewById(R.id.rgbCommonRoi)
    private val eventOverlay: CommonRoiOverlay = root.findViewById(R.id.eventCommonRoi)
    private val preview: PreviewView = root.findViewById(R.id.previewViewRgb)
    private val hud: View = root.findViewById(R.id.eventPreviewHud)
    private val liveStatus: View = root.findViewById(R.id.tvDagrLiveStatus)
    private val exit: View = root.findViewById(R.id.btnDagrExit)
    private val store = SavedCommonRoiStore(root.context)
    private var saved = (store.load() as? SavedCommonRoiLoadResult.Loaded)?.profile
    private var selectionGeometry: CommonRoiGeometry? = null
    @Volatile private var metadata: Pair<RgbRoiMetadata, Long>? = null
    private val metadataListener = RgbCameraRepository.RoiMetadataListener {
        metadata = it to System.nanoTime()
    }
    private var selection: CommonViewRoi? = null
    private var draft: Projection? = null
    private var draftError: String? = null
    private var visible = false
    private var inference = false
    private var notice = when (store.load()) {
        is SavedCommonRoiLoadResult.Loaded -> "已保存粗 ROI · 等待两路画面自动恢复"
        is SavedCommonRoiLoadResult.Invalid -> "保存的 ROI 无法读取，请重新设置"
        else -> "固定安装后设置一次，保存供 DAGr 自动使用"
    }

    private class Projection(
        val rgb: RgbDetectionObservation,
        val event: AlgorithmFrame,
        val signature: List<Float>,
        val geometry: CommonRoiGeometry,
        val rgbForward: CoordinateTransform,
        val rgbInverse: CoordinateTransform,
        val eventTransform: PreviewGeometryMapper.Transform,
    ) {
        fun rgbToView(box: AlgorithmBox): RectF = rect(box).also { rgbForward.mapRect(it) }
        fun rgbToSource(box: RectF): AlgorithmBox = RectF(box).also { rgbInverse.mapRect(it) }
            .let { clippedBox(it, rgb.geometry) }
        fun eventToView(box: AlgorithmBox): RectF = eventTransform.mapRect(
            PreviewGeometryMapper.Rect(box.x1, box.y1, box.x2, box.y2)).let {
            RectF(it.left, it.top, it.right, it.bottom)
        }
        fun eventToSource(box: RectF): AlgorithmBox {
            val a = eventTransform.unmapPoint(box.left, box.top)
            val b = eventTransform.unmapPoint(box.right, box.bottom)
            return clippedBox(RectF(minOf(a.x, b.x), minOf(a.y, b.y), maxOf(a.x, b.x), maxOf(a.y, b.y)), event.geometry)
        }
    }

    init {
        AlgorithmModeController.setDagrRoi(null)
        edit.setOnClickListener { if (draft == null) begin() else apply() }
        reset.setOnClickListener {
            if (draft != null) {
                draft = null
                notice = if (selection == null) "已取消设置 · DAGr 等待 ROI" else "已取消调整 · DAGr 保留原 ROI"
            } else {
                if (!store.clear()) {
                    notice = "清除未保存，请重试"
                    render()
                    return@setOnClickListener
                }
                saved = null
                selection = null
                selectionGeometry = null
                AlgorithmModeController.setDagrRoi(null)
                notice = "ROI 已清除 · DAGr 等待设置"
            }
            render()
        }
    }

    fun setMode(value: Boolean, forInference: Boolean) {
        if (visible != value) {
            if (value) RgbCameraRepository.get().addRoiMetadataListener(metadataListener)
            else {
                RgbCameraRepository.get().removeRoiMetadataListener(metadataListener)
                metadata = null
            }
        }
        visible = value
        inference = forInference
        row.visibility = if (value) View.VISIBLE else View.GONE
        liveStatus.visibility = if (forInference) View.VISIBLE else View.GONE
        exit.visibility = if (value) View.VISIBLE else View.GONE
        (exit as Button).text = if (forInference) "退出检测" else "完成对齐"
        if (!value) draft = null
        render()
    }

    fun update(view: IndependentCameraView?): IndependentCameraView? {
        val rgbSource = RgbCameraRepository.get().analysisSource.value
        val eventSource = EventStreamRepository.get().sourceState.value
        val current = currentMetadata()
        val geometry = current?.let { frame -> eventSource.geometry?.let {
            CommonRoiGeometry(frame.geometry, it, rotation())
        } }
        if (selection?.let { !it.matches(rgbSource, eventSource) ||
                selectionGeometry?.eventRotation != rotation() ||
                (geometry != null && geometry != selectionGeometry &&
                    saved?.restore(geometry, rgbSource.generation, eventSource.generation)
                    !is CommonRoiRestoreResult.Applied) } == true) {
            selection = null
            selectionGeometry = null
            AlgorithmModeController.setDagrRoi(null)
            notice = "画面已变化，正在检查保存的 ROI"
        }
        if (selection == null && saved != null && geometry != null && eventSource.active) {
            when (val restored = saved!!.restore(geometry, rgbSource.generation, eventSource.generation)) {
                is CommonRoiRestoreResult.Applied -> {
                    selection = restored.roi.regions
                    selectionGeometry = geometry
                    notice = "已使用保存的粗 ROI · 可调整或清除"
                }
                is CommonRoiRestoreResult.Mismatch -> {
                    notice = "相机、分辨率、旋转或裁剪已变化，请重新对齐"
                }
            }
        }
        if (inference) selection?.let { AlgorithmModeController.setDagrRoi(DagrLiveRoi(it, rotation())) }
        val pending = draft
        if (pending != null && (!rgbSource.active || !eventSource.active ||
                pending.rgb.streamGeneration != rgbSource.generation || pending.event.streamGeneration != eventSource.generation ||
                (geometry != null && geometry != pending.geometry) ||
                projectionSignature() != pending.signature)) {
            draft = null
            notice = "画面已变化，已取消本次设置"
        }
        render()
        return view?.let { selection?.filter(it) ?: it }
    }

    private fun currentMetadata(): RgbRoiMetadata? {
        val frame = metadata ?: return null
        val source = RgbCameraRepository.get().analysisSource.value
        return frame.first.takeIf { source.active && source.generation == it.streamGeneration &&
            System.nanoTime() - frame.second in 0..2_000_000_000L }
    }

    private fun projectionSignature(): List<Float>? {
        if (preview.previewStreamState.value != PreviewView.StreamState.STREAMING) return null
        val matrix = preview.outputTransform?.matrix ?: return null
        val values = FloatArray(9)
        matrix.getValues(values)
        return values.toList() + listOf(preview.width.toFloat(), preview.height.toFloat(),
            eventOverlay.width.toFloat(), eventOverlay.height.toFloat(), rotation().toFloat())
    }

    private fun projection(): Projection? {
        val frame = currentMetadata() ?: return null
        val eventSource = EventStreamRepository.get().sourceState.value
        val eventGeometry = eventSource.geometry ?: return null
        val rgb = frame.observation()
        val event = AlgorithmFrame("roi_preview_metadata", eventSource.generation, 0, 0, eventGeometry, emptyList(), 0)
        val source = rgb.previewTransform ?: return null
        val target = preview.outputTransform ?: return null
        val signature = projectionSignature() ?: return null
        val rgbSource = RgbCameraRepository.get().analysisSource.value
        if (!rgbSource.active || !eventSource.active || rgb.streamGeneration != rgbSource.generation ||
            event.streamGeneration != eventSource.generation || preview.width <= 0 || preview.height <= 0 ||
            eventOverlay.width <= 0 || eventOverlay.height <= 0) return null
        return Projection(rgb, event, signature, CommonRoiGeometry(frame.geometry, event.geometry, rotation()),
            CoordinateTransform(source.toOutputTransform(), target), CoordinateTransform(target, source.toOutputTransform()),
            PreviewGeometryMapper.centerCrop(event.geometry.width, event.geometry.height,
                eventOverlay.width, eventOverlay.height, rotation()))
    }

    private fun begin() {
        val p = projection()
        if (p == null) {
            notice = "等待两路画面后再设置"
            render()
            return
        }
        draft = p
        draftError = null
        val existing = selection
        rgbOverlay.show(initialRect(existing?.let { p.rgbToView(it.rgb) }, rgbOverlay), true, "RGB · 拖动角点或框内")
        eventOverlay.show(initialRect(existing?.let { p.eventToView(it.event) }, eventOverlay), true, "事件 · 拖动角点或框内")
        render()
    }

    private fun apply() {
        // Revalidate immediately; a source may change between the display tick and the tap.
        val p = draft ?: return
        draftError = null
        val current = projection()
        if (current == null || current.signature != p.signature ||
            current.rgb.streamGeneration != p.rgb.streamGeneration || current.event.streamGeneration != p.event.streamGeneration ||
            current.geometry != p.geometry ||
            current.rgb.geometry != p.rgb.geometry || current.event.geometry != p.event.geometry) {
            draft = null
            notice = "画面已变化，请重新设置"
            render()
            return
        }
        val rgb = rgbOverlay.selectedRect() ?: return
        val event = eventOverlay.selectedRect() ?: return
        val chosen = CommonViewRoi(p.rgb.streamGeneration, p.event.streamGeneration, p.rgb.geometry, p.event.geometry,
            p.rgbToSource(rgb), p.eventToSource(event))
        val profile = runCatching { SavedCommonRoi.capture(chosen, p.geometry) }.getOrNull()
        if (profile == null) {
            draftError = "区域超出相机分析画面，请调整后重试"
            render()
            return
        }
        if (!store.save(profile)) {
            draftError = "保存失败，请重试"
            render()
            return
        }
        saved = profile
        selection = chosen
        selectionGeometry = p.geometry
        if (inference) AlgorithmModeController.setDagrRoi(DagrLiveRoi(chosen, rotation()))
        draft = null
        notice = "粗 ROI 已保存 · 下次 DAGr 自动使用"
        render()
    }

    private fun render() {
        val editing = visible && draft != null
        // Metrics live in the pull-down data page; they no longer cover ROI handles.
        hud.visibility = View.VISIBLE
        edit.text = if (editing) "保存并应用" else if (selection == null) "设置区域" else "调整区域"
        reset.text = if (editing) "取消" else "清除"
        reset.isEnabled = editing || selection != null || saved != null
        status.text = if (editing) draftError ?: "分别圈出两路共同可见区域" else notice
        if (editing) return
        val p = if (visible && selection != null) projection() else null
        val roi = selection
        rgbOverlay.show(if (p != null && roi != null) p.rgbToView(roi.rgb) else null, false, "RGB · 共同视野")
        eventOverlay.show(if (p != null && roi != null) p.eventToView(roi.event) else null, false, "事件 · 共同视野")
    }

    override fun close() {
        RgbCameraRepository.get().removeRoiMetadataListener(metadataListener)
        metadata = null
        draft = null
    }

    companion object {
        private fun rect(box: AlgorithmBox) = RectF(box.x1, box.y1, box.x2, box.y2)
        private fun clippedBox(rect: RectF, geometry: SensorGeometry) = AlgorithmBox(
            rect.left.coerceIn(0f, geometry.width.toFloat()), rect.top.coerceIn(0f, geometry.height.toFloat()),
            rect.right.coerceIn(0f, geometry.width.toFloat()), rect.bottom.coerceIn(0f, geometry.height.toFloat()))
        private fun initialRect(existing: RectF?, view: View): RectF {
            val clipped = existing?.let(::RectF)
            if (clipped != null && clipped.intersect(0f, 0f, view.width.toFloat(), view.height.toFloat()) &&
                clipped.width() >= view.width / 5f && clipped.height() >= view.height / 5f) return clipped
            return RectF(view.width * .15f, view.height * .15f, view.width * .85f, view.height * .85f)
        }
    }
}
