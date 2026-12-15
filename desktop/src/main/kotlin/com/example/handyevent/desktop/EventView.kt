package com.example.handyevent.desktop

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.CutCornerShape
import androidx.compose.material.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.asComposeImageBitmap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.input.pointer.PointerEventType
import androidx.compose.ui.input.pointer.PointerIcon
import androidx.compose.ui.input.pointer.isPrimaryPressed
import androidx.compose.ui.input.pointer.pointerHoverIcon
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.handyevent.LayerEdits
import com.example.handyevent.PixelMask
import org.jetbrains.skia.Bitmap
import org.jetbrains.skia.ColorAlphaType
import org.jetbrains.skia.ColorType
import org.jetbrains.skia.ImageInfo
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.IdentityHashMap
import java.util.Locale
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * The presenter's frame as a Skia bitmap. [update] draws a new frame only when the presenter moved or the window
 * changed, so a still frame costs nothing per display refresh.
 */
class FrameBuffer(val width: Int, val height: Int) {
    val pixels = IntArray(width * height)
    private val bytes = ByteArray(width * height * 4)
    /** Little-endian ints: ARGB 0xAARRGGBB lands as B, G, R, A, which is Skia's BGRA_8888. */
    private val asInts = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asIntBuffer()
    private val info = ImageInfo(width, height, ColorType.BGRA_8888, ColorAlphaType.OPAQUE)
    private val bitmap = Bitmap().apply { allocPixels(info) }

    var image: ImageBitmap = bitmap.asComposeImageBitmap()
        private set
    /** Time the last frame took to draw (ns), for the status line. */
    var drawNs = 0L
        private set
    var frames = 0L
        private set
    private var drawnVersion = Long.MIN_VALUE
    private var drawnWindow = -1L
    private var drawnFade = -1L

    fun update(presenter: DesktopPresenter, windowUs: Long, fadeUs: Long): Boolean {
        val version = presenter.version
        if (version == drawnVersion && windowUs == drawnWindow && fadeUs == drawnFade) return false
        val t0 = System.nanoTime()
        presenter.render(pixels, windowUs, fadeUs)
        asInts.clear()
        asInts.put(pixels)
        bitmap.installPixels(info, bytes, width * 4)
        image = bitmap.asComposeImageBitmap()
        drawnVersion = version
        drawnWindow = windowUs
        drawnFade = fadeUs
        drawNs = System.nanoTime() - t0
        frames++
        return true
    }
}

/** Counters of the event view since the last [reset]: display refreshes seen, frames redrawn, draw times. */
object FrameStats {
    @Volatile var refreshes = 0L
    @Volatile var drawn = 0L
    @Volatile var drawNsTotal = 0L
    @Volatile var drawNsMax = 0L

    fun reset() {
        refreshes = 0L
        drawn = 0L
        drawNsTotal = 0L
        drawNsMax = 0L
    }

    fun record(redrawn: Boolean, drawNs: Long) {
        refreshes++
        if (redrawn) {
            drawn++
            drawNsTotal += drawNs
            if (drawNs > drawNsMax) drawNsMax = drawNs
        }
    }
}

/** Where the sensor frame sits in a view of [viewW] × [viewH]: aspect-fit and centred. */
data class FitTransform(val scale: Float, val offsetX: Float, val offsetY: Float) {
    fun toSensor(p: Offset): Pair<Int, Int> =
        floor((p.x - offsetX) / scale).toInt() to floor((p.y - offsetY) / scale).toInt()

    fun x(sensorX: Int): Float = offsetX + sensorX * scale
    fun y(sensorY: Int): Float = offsetY + sensorY * scale

    companion object {
        fun of(viewW: Float, viewH: Float, sensorW: Int, sensorH: Int): FitTransform {
            val scale = min(viewW / sensorW, viewH / sensorH).coerceAtLeast(1e-3f)
            return FitTransform(scale, (viewW - sensorW * scale) / 2f, (viewH - sensorH * scale) / 2f)
        }
    }
}

/** White-on-transparent images of the shapes on screen, by identity (a track's keyframe masks are long-lived). */
class MaskImages(private val capacity: Int = 48) {
    private val cache = IdentityHashMap<PixelMask, ImageBitmap>()

    fun of(mask: PixelMask): ImageBitmap {
        cache[mask]?.let { return it }
        if (cache.size >= capacity) cache.clear()
        val w = mask.width
        val bytes = ByteArray(w * mask.height * 4)
        mask.forEachPixel { mx, my ->
            val i = (my * w + mx) * 4
            bytes[i] = -1
            bytes[i + 1] = -1
            bytes[i + 2] = -1
            bytes[i + 3] = -1
        }
        val info = ImageInfo(w, mask.height, ColorType.BGRA_8888, ColorAlphaType.PREMUL)
        val image = Bitmap().apply {
            allocPixels(info)
            installPixels(info, bytes, w * 4)
        }.asComposeImageBitmap()
        cache[mask] = image
        return image
    }
}

/** The phone's overlay alphas (`EditOverlayView.MASK_ALPHA_*`) and the editor's cyan. */
private const val MASK_ALPHA_ACTIVE = 0x78
private const val MASK_ALPHA_IDLE = 0x3C
private const val MASK_ALPHA_PENDING = 0x66
private val PENDING_COLOR = Color(0xFF2ADDF5)
private val LABEL_BG = Color(0xB3060914)

/**
 * The event frame, aspect-fit, with the rules' outlines, the edit selection, the time, the view settings and the
 * pixel under the cursor on top. In edit mode a click selects the cluster under it and a drag draws a box.
 */
@Composable
fun EventView(session: RecordingSession, modifier: Modifier = Modifier) {
    val presenter = session.presenter
    Box(modifier.background(Hud.surface0)) {
        if (presenter == null) {
            Text(
                session.notice,
                color = Hud.textTertiary,
                fontSize = 15.sp,
                modifier = Modifier.align(Alignment.Center).padding(24.dp)
            )
            return@Box
        }
        val buffer = remember(presenter) { FrameBuffer(presenter.width, presenter.height) }
        val masks = remember(presenter) { MaskImages() }
        val measurer = rememberTextMeasurer()
        var tick by remember(presenter) { mutableStateOf(0L) }
        var hover by remember(presenter) { mutableStateOf<Pair<Int, Int>?>(null) }
        var marquee by remember(presenter) { mutableStateOf<Pair<Offset, Offset>?>(null) }
        LaunchedEffect(presenter) {
            var lastNs = 0L
            while (true) {
                withFrameNanos { ns ->
                    val period = if (lastNs == 0L) 16_666_667L else (ns - lastNs).coerceIn(1_000_000L, 100_000_000L)
                    lastNs = ns
                    val (window, fade) = session.frameWindow(period)
                    val redrawn = buffer.update(presenter, window, fade)
                    FrameStats.record(redrawn, buffer.drawNs)
                    if (redrawn) tick++
                }
            }
        }
        val w = presenter.width
        val h = presenter.height
        Canvas(
            Modifier.fillMaxSize()
                .pointerHoverIcon(if (session.editMode) PointerIcon.Crosshair else PointerIcon.Default)
                .pointerInput(presenter) {
                    val slop = 4.dp.toPx()
                    awaitPointerEventScope {
                        var down: Offset? = null
                        var dragging = false
                        while (true) {
                            val event = awaitPointerEvent()
                            val p = event.changes.firstOrNull()?.position ?: continue
                            val fit = FitTransform.of(size.width.toFloat(), size.height.toFloat(), w, h)
                            when (event.type) {
                                PointerEventType.Press -> if (session.editMode && event.buttons.isPrimaryPressed) {
                                    down = p
                                    dragging = false
                                }
                                PointerEventType.Move -> {
                                    hover = fit.toSensor(p).takeIf { (x, y) -> x in 0 until w && y in 0 until h }
                                    val d = down
                                    if (d != null) {
                                        if (!dragging && (p - d).getDistance() > slop) dragging = true
                                        if (dragging) marquee = d to p
                                    }
                                }
                                PointerEventType.Release -> {
                                    val d = down
                                    down = null
                                    if (d != null && session.editMode) {
                                        val (ax, ay) = fit.toSensor(d)
                                        val (bx, by) = fit.toSensor(p)
                                        if (dragging) {
                                            val x0 = min(ax, bx).coerceIn(0, w - 1)
                                            val y0 = min(ay, by).coerceIn(0, h - 1)
                                            val x1 = (max(ax, bx) + 1).coerceIn(x0 + 1, w)
                                            val y1 = (max(ay, by) + 1).coerceIn(y0 + 1, h)
                                            session.selectBox(x0, y0, x1, y1)
                                        } else {
                                            session.selectAt(bx.coerceIn(0, w - 1), by.coerceIn(0, h - 1))
                                        }
                                    }
                                    dragging = false
                                    marquee = null
                                }
                                PointerEventType.Exit -> hover = null
                            }
                        }
                    }
                }
        ) {
            @Suppress("UNUSED_EXPRESSION") tick
            val t = FitTransform.of(size.width, size.height, w, h)
            drawImage(
                buffer.image,
                srcOffset = IntOffset.Zero,
                srcSize = IntSize(w, h),
                dstOffset = IntOffset(t.offsetX.roundToInt(), t.offsetY.roundToInt()),
                dstSize = IntSize((w * t.scale).roundToInt(), (h * t.scale).roundToInt()),
                filterQuality = if (t.scale >= 1f) FilterQuality.None else FilterQuality.Low
            )
            val set = session.layerSet
            if (set != null && session.showOutlines) {
                val base = session.index?.firstEventUs
                val now = presenter.nowUs
                val tRel = if (base != null && now != DesktopPresenter.NO_EVENT) now - base else session.positionRelUs
                drawOutlines(LayerEdits.outlinesAt(set, tRel, session.selectedLayerId, w, h), t, masks, measurer)
            }
            session.pendingBox?.let { drawPending(it, session.pendingT0, session.pendingT1, t, masks, measurer) }
            marquee?.let { (a, b) ->
                drawRect(
                    Color.White,
                    topLeft = Offset(min(a.x, b.x), min(a.y, b.y)),
                    size = Size(kotlin.math.abs(a.x - b.x), kotlin.math.abs(a.y - b.y)),
                    style = Stroke(1.5.dp.toPx(), pathEffect = PathEffect.dashPathEffect(floatArrayOf(6.dp.toPx(), 4.dp.toPx())))
                )
            }
        }
        Column(
            Modifier.align(Alignment.TopStart).padding(10.dp)
                .background(LABEL_BG, CutCornerShape(topStart = 6.dp, bottomEnd = 6.dp))
                .padding(horizontal = 10.dp, vertical = 6.dp)
        ) {
            Text(
                String.format(Locale.US, "t %.3f s", session.positionRelUs / 1e6),
                style = Hud.monoSmall.copy(color = Hud.cyan, fontSize = 15.sp)
            )
            val modeText = if (session.mode == DesktopPresenter.Mode.ACCUMULATION) {
                "累积窗 ${session.windowUs / 1000} ms"
            } else {
                "时间面 τ ${presenter.tauMs.roundToInt()} ms"
            }
            Text(
                listOf(
                    modeText,
                    if (session.layersApplied) "B 编辑后" else "A 原始",
                    if (session.colorByLayer) "按图层着色" else "按极性着色"
                ).joinToString(" · "),
                style = Hud.monoSmall
            )
            hover?.let { (x, y) ->
                val set = session.layerSet
                val layerText = set?.let { s ->
                    val id = s.layerOf(x, y, 1, session.positionRelUs)
                    if (id == 0) "原始层" else s.layer(id)?.name ?: "层 $id"
                }
                Text(
                    "x $x  y $y" + (layerText?.let { "  ·  无状态规则：$it" } ?: ""),
                    style = Hud.monoSmall.copy(color = Hud.textTertiary)
                )
            }
        }
        if (session.editMode) {
            Text(
                "编辑：点选集团，或拖动框选 · 设定时间窗 · 剪掉 / 隔离 / 标注",
                style = Hud.monoSmall.copy(color = Hud.cyan),
                modifier = Modifier.align(Alignment.BottomStart).padding(8.dp)
                    .background(LABEL_BG, CutCornerShape(topStart = 4.dp, bottomEnd = 4.dp))
                    .padding(horizontal = 8.dp, vertical = 4.dp)
            )
        }
        @Suppress("UNUSED_EXPRESSION") tick
        Text(
            String.format(Locale.US, "%d×%d · 绘制 %.1f ms", w, h, buffer.drawNs / 1e6) +
                (session.playRate?.let { String.format(Locale.US, " · 实时 %.2f×", it) } ?: ""),
            style = Hud.monoSmall.copy(color = Hud.textTertiary, fontSize = 11.sp),
            modifier = Modifier.align(Alignment.BottomEnd).padding(8.dp)
                .background(LABEL_BG, CutCornerShape(topStart = 4.dp, bottomEnd = 4.dp))
                .padding(horizontal = 6.dp, vertical = 2.dp)
        )
    }
}

/** A sensor box in view coordinates. */
private fun FitTransform.rect(x0: Int, y0: Int, x1: Int, y1: Int): Pair<Offset, Size> =
    Offset(x(x0), y(y0)) to Size((x1 - x0) * scale, (y1 - y0) * scale)

/** A short label on a dark plate with its lower-left corner at ([x], [y]). */
private fun DrawScope.drawLabel(measurer: TextMeasurer, text: String, x: Float, y: Float, color: Color) {
    val layout = measurer.measure(text, TextStyle(fontFamily = Hud.mono, fontSize = 12.sp, fontWeight = FontWeight.Bold, color = color))
    val pad = 3.dp.toPx()
    val top = (y - layout.size.height - pad).coerceAtLeast(0f)
    drawRect(LABEL_BG, Offset(x - pad, top - pad), Size(layout.size.width + 2 * pad, layout.size.height + 2 * pad))
    drawText(layout, topLeft = Offset(x, top))
}

/** The shape stretched over the box, tinted, nearest-neighbour (as the phone draws it). */
private fun DrawScope.drawMask(masks: MaskImages, mask: PixelMask, topLeft: Offset, size: Size, color: Color, alpha: Int) {
    drawImage(
        masks.of(mask),
        srcOffset = IntOffset.Zero,
        srcSize = IntSize(mask.width, mask.height),
        dstOffset = IntOffset(topLeft.x.roundToInt(), topLeft.y.roundToInt()),
        dstSize = IntSize(size.width.roundToInt().coerceAtLeast(1), size.height.roundToInt().coerceAtLeast(1)),
        alpha = alpha / 255f,
        colorFilter = ColorFilter.tint(color),
        filterQuality = FilterQuality.None
    )
}

/**
 * The rules' outlines as the phone's overlay draws them: an active rule's box filled lightly in its layer's colour
 * (hatched when the layer is hidden), its shape on top, the outline (dim when inactive, bold when its layer is
 * selected) and the layer's name (with ✂ when hidden).
 */
private fun DrawScope.drawOutlines(outlines: List<LayerEdits.Outline>, t: FitTransform, masks: MaskImages, measurer: TextMeasurer) {
    for (o in outlines) {
        val (topLeft, size) = t.rect(o.x0, o.y0, o.x1, o.y1)
        val color = Color(o.color)
        if (o.active) {
            drawRect(color.copy(alpha = (if (o.hidden) 0x30 else 0x18) / 255f), topLeft, size)
            if (o.hidden) {
                val hatch = color.copy(alpha = 0x90 / 255f)
                val step = 10.dp.toPx()
                clipRect(topLeft.x, topLeft.y, topLeft.x + size.width, topLeft.y + size.height) {
                    var x = topLeft.x - size.height
                    while (x < topLeft.x + size.width) {
                        drawLine(hatch, Offset(x, topLeft.y + size.height), Offset(x + size.height, topLeft.y), strokeWidth = 1.5.dp.toPx())
                        x += step
                    }
                }
            }
        }
        val mask = o.mask
        if (mask != null && (o.active || o.selected)) {
            drawMask(masks, mask, topLeft, size, color, if (o.active) MASK_ALPHA_ACTIVE else MASK_ALPHA_IDLE)
        }
        drawRect(
            color.copy(alpha = if (o.active) 1f else 70 / 255f),
            topLeft,
            size,
            style = Stroke((if (o.selected) 4 else 2).dp.toPx())
        )
        if ((o.active || o.selected) && o.label.isNotEmpty()) {
            drawLabel(measurer, if (o.hidden) "${o.label} ✂" else o.label, topLeft.x, topLeft.y, color)
        }
    }
}

/** The pending selection: dashed cyan box with corner handles, its shape, and its time window underneath. */
private fun DrawScope.drawPending(
    box: LayerEdits.Selection,
    t0Us: Long,
    t1Us: Long,
    t: FitTransform,
    masks: MaskImages,
    measurer: TextMeasurer
) {
    val (topLeft, size) = t.rect(box.x0, box.y0, box.x1, box.y1)
    box.shape?.let { drawMask(masks, it, topLeft, size, PENDING_COLOR, MASK_ALPHA_PENDING) }
    drawRect(
        PENDING_COLOR,
        topLeft,
        size,
        style = Stroke(2.5.dp.toPx(), pathEffect = PathEffect.dashPathEffect(floatArrayOf(10.dp.toPx(), 6.dp.toPx())))
    )
    val r = 5.dp.toPx()
    for (corner in listOf(
        topLeft,
        Offset(topLeft.x + size.width, topLeft.y),
        Offset(topLeft.x, topLeft.y + size.height),
        Offset(topLeft.x + size.width, topLeft.y + size.height)
    )) {
        drawCircle(PENDING_COLOR, r, corner)
    }
    if (t0Us >= 0) {
        drawLabel(
            measurer,
            String.format(Locale.US, "%.3f s → %.3f s", t0Us / 1e6, t1Us / 1e6),
            topLeft.x,
            topLeft.y + size.height + 26.dp.toPx(),
            PENDING_COLOR
        )
    }
}
