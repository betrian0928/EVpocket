package com.example.handyevent.desktop

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.material.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawWithCache
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.PointerEventType
import androidx.compose.ui.input.pointer.PointerIcon
import androidx.compose.ui.input.pointer.isAltPressed
import androidx.compose.ui.input.pointer.isCtrlPressed
import androidx.compose.ui.input.pointer.isPrimaryPressed
import androidx.compose.ui.input.pointer.isShiftPressed
import androidx.compose.ui.input.pointer.isTertiaryPressed
import androidx.compose.ui.input.pointer.pointerHoverIcon
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.boundsInWindow
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Constraints
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.handyevent.Evt3EventHistogram
import com.example.handyevent.LayerEdits
import com.example.handyevent.LayerRule
import kotlinx.coroutines.delay
import java.util.Locale
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * What the timeline shows of the recording: the viewport, whether it follows the playhead, the lane scroll. Compose
 * state, written on the UI thread; [RecordingSession] holds one and resets it when a recording opens or closes.
 */
class TimelineState {
    var viewport by mutableStateOf(TimelineViewport.whole(0L))
    /** While playing, page the view after the playhead. */
    var follow by mutableStateOf(true)
    /** Lane scroll offset in px. */
    var laneScrollPx by mutableStateOf(0f)
    /** Width of the time axis in px when last laid out (keys and scripts zoom against it). */
    var widthPx: Float = 1_000f
    /** True while a drag on the timeline goes on: following the playhead waits, so the time under the pointer stays. */
    var dragging: Boolean = false
    /** Where the time area is in the window (px), once laid out: for scripts and tests that point at it. */
    var bodyBounds: androidx.compose.ui.geometry.Rect = androidx.compose.ui.geometry.Rect.Zero

    fun reset(durationUs: Long) {
        viewport = TimelineViewport.whole(durationUs)
        laneScrollPx = 0f
        follow = true
    }

    fun fit() {
        viewport = viewport.whole()
    }

    /** Zooms by [factor] about [anchorUs] when it is on show (it keeps its place), else about the view's centre. */
    fun zoomAbout(anchorUs: Double, factor: Double) {
        val v = viewport
        val x = if (anchorUs >= v.startUs && anchorUs <= v.endUs) v.xOf(anchorUs, widthPx) else widthPx / 2
        viewport = v.zoomedAt(x, widthPx, factor)
    }
}

/** Sizes of the timeline (dp) and its bands from the top of the time area. */
private object Tl {
    val header = 172.dp
    val gutter = 8.dp
    val overview = 12.dp
    val ruler = 22.dp
    val rate = 34.dp
    val row = 18.dp
    val gapAfterOverview = 2.dp
    val gapAfterRate = 4.dp
    const val MIN_ROWS = 2
    const val MAX_ROWS = 7
    /** How near (dp) an edge of the edit window or of the picked rule the pointer grabs it. */
    val edgeReach = 5.dp
    /** How near (dp) a dragged edge snaps to the playhead, a rule's edge or the recording's ends (Alt: no snapping). */
    val snapReach = 6.dp
    val slop = 4.dp
    const val DOUBLE_CLICK_MS = 400L
    /** One wheel notch pans this much of the view. */
    const val WHEEL_PAN = 0.12

    fun lanesTop(): androidx.compose.ui.unit.Dp = overview + gapAfterOverview + ruler + rate + gapAfterRate
}

private enum class Band { OVERVIEW, RULER, RATE, LANES, NONE }

/**
 * Counters of the timeline's drawing since the last [reset]: the bands and lanes are meant to be drawn again only when
 * the view, the data or the layers change, the overlay with the playhead; `--smoke` prints them.
 */
object TimelineDrawStats {
    @Volatile var staticBuilds = 0L
    @Volatile var staticDraws = 0L
    @Volatile var overlayDraws = 0L

    fun reset() {
        staticBuilds = 0L
        staticDraws = 0L
        overlayDraws = 0L
    }
}

/** The rule's kind and what tells it apart, for a block's label and the tooltip. */
fun ruleShortLabel(rule: LayerRule): String = when (rule) {
    is LayerRule.BoxTime -> "框 ${rule.x1 - rule.x0}×${rule.y1 - rule.y0}"
    is LayerRule.PixelSet -> String.format(Locale.US, "像素集 %,d 格", rule.cells.size)
    is LayerRule.Track -> "轨迹 · ${rule.keys.size} 帧"
    is LayerRule.Noise -> if (rule.isBaf) "BAF r${rule.radius} dt${rule.dtTicks} s${rule.minSupport}" else "MLPF <${rule.thresholdLogit128}"
    is LayerRule.MotionField -> "运动场 ${rule.windowUs / 1000} ms ×${rule.windows}"
}

private fun spanSeconds(t0: Double, t1: Double): String = String.format(Locale.US, "%.3f–%.3f s", t0 / 1e6, t1 / 1e6)

private fun rateText(evPerS: Double): String = when {
    evPerS >= 1e6 -> String.format(Locale.US, "%.1f M/s", evPerS / 1e6)
    evPerS >= 1e3 -> String.format(Locale.US, "%.1f k/s", evPerS / 1e3)
    else -> String.format(Locale.US, "%.0f /s", evPerS)
}

private fun spanText(us: Double): String = when {
    us >= 1e6 -> String.format(Locale.US, "%.3f s", us / 1e6)
    us >= 1e3 -> String.format(Locale.US, "%.1f ms", us / 1e3)
    else -> String.format(Locale.US, "%.0f µs", us)
}

/**
 * The lane timeline under the frame: on the left one header per band and lane, on the right the time area (an
 * overview of the whole recording, a ruler, the event-rate strip, and one lane per layer with its rules and, once the
 * census is in, where the layer takes its events). Wheel zooms about the cursor; see the shortcut line for the rest.
 */
@Composable
fun Timeline(session: RecordingSession, modifier: Modifier = Modifier) {
    val state = session.timeline
    val stats = session.stats
    val set = session.layerSet
    val duration = session.durationUs
    val lanes = remember(set, duration) { if (set == null) emptyList() else LaneModel.of(set, duration) }
    val rows = lanes.size.coerceIn(Tl.MIN_ROWS, Tl.MAX_ROWS)
    // Only a census of the rules on show is drawn (for 300 ms after an edit the old one is still there), and while a
    // rule is dragged the one from before the drag (clipped to the rule's new span, it shows what the drag cuts off).
    // A running census is redrawn as it fills (its arrays are live; a snapshot every 250 ms).
    val editBase = session.ruleEditBase
    val census = remember(stats.census, set, editBase) {
        stats.census?.takeIf { c -> set != null && (c.countsFor(set) || (editBase != null && c.countsFor(editBase))) }
    }
    val running = stats.censusRunning
    var censusTick by remember { mutableStateOf(0) }
    LaunchedEffect(census, running) {
        if (census != null && running) while (true) {
            delay(250)
            censusTick++
        }
    }
    val columns = remember(census, censusTick, running) { census?.let { CensusColumns.of(it) } }
    // The playhead: while playing the engine's position (every presented slice, never the pre-roll before a seek
    // target), else the reported position. While playing with follow on the view pages after it (not during a drag on
    // the timeline, which would move the time under the pointer); a seek or step while paused brings it into view.
    var playhead by remember { mutableStateOf(0.0) }
    val idx = session.index
    LaunchedEffect(idx) {
        val base = idx?.firstEventUs ?: return@LaunchedEffect
        var revealed = session.positionRelUs
        var wasPlaying = session.isPlaying
        while (true) {
            withFrameNanos { }
            val pos = session.positionRelUs
            val engineUs = session.enginePositionUs
            // Right after a seek the engine still holds the old position: the reported (target) one is used until
            // the engine is near it again (the report lags at most ~100 ms of recording per speed unit).
            val near = 250_000L + (250_000L * session.speed).toLong()
            val t = if (session.isPlaying && !state.dragging && engineUs >= 0 && abs(engineUs - base - pos) <= near) {
                (engineUs - base).toDouble().coerceIn(0.0, duration.toDouble())
            } else {
                pos.toDouble()
            }
            if (t != playhead) playhead = t
            val v = state.viewport
            val playing = session.isPlaying
            if (playing || wasPlaying) {
                // Positions while playing, and the one the pause settles on, are not moves to reveal (follow decides).
                revealed = pos
                wasPlaying = playing
                if (playing && state.follow && !state.dragging) v.following(t).let { if (it !== v) state.viewport = it }
            } else if (pos != revealed) {
                revealed = pos
                if (!state.dragging) v.following(pos.toDouble()).let { if (it !== v) state.viewport = it }
            }
        }
    }
    // A layer picked elsewhere (list, commit) scrolls into view.
    val rowPx = with(androidx.compose.ui.platform.LocalDensity.current) { Tl.row.toPx() }
    val selectedIndex = lanes.indexOfFirst { it.id == session.selectedLayerId }
    LaunchedEffect(session.selectedLayerId, selectedIndex) {
        val i = selectedIndex
        if (i > 0) {
            val top = i * rowPx
            val visible = rows * rowPx
            if (top < state.laneScrollPx) state.laneScrollPx = top
            else if (top + rowPx > state.laneScrollPx + visible) state.laneScrollPx = top + rowPx - visible
        }
    }
    val maxScroll = max(0f, (lanes.size - rows) * rowPx)
    LaunchedEffect(maxScroll) { if (state.laneScrollPx > maxScroll) state.laneScrollPx = maxScroll }
    val bodyHeight = Tl.lanesTop() + Tl.row * rows
    Row(modifier.fillMaxWidth().background(Hud.surface1).padding(start = 12.dp, end = 12.dp, bottom = 6.dp)) {
        TimelineHeaders(session, lanes, census, columns, rows, maxScroll, Modifier.width(Tl.header).height(bodyHeight))
        Spacer(Modifier.width(6.dp))
        TimelineBody(session, lanes, columns, rows, maxScroll, { playhead }, Modifier.weight(1f).height(bodyHeight))
    }
}

/** The header column: a caption per band (with the census state) and one header per lane (visibility, name, share). */
@Composable
private fun TimelineHeaders(
    session: RecordingSession,
    lanes: List<Lane>,
    census: com.example.handyevent.LayerCensus?,
    columns: CensusColumns?,
    rows: Int,
    maxScroll: Float,
    modifier: Modifier
) {
    val state = session.timeline
    val stats = session.stats
    val hist = stats.histogram
    val v = state.viewport
    val small = TextStyle(fontFamily = Hud.mono, fontSize = 10.sp, color = Hud.textTertiary)
    Column(modifier) {
        Box(Modifier.height(Tl.overview + Tl.gapAfterOverview).fillMaxWidth()) {
            Text(
                String.format(Locale.US, "全片 %.2f s", session.durationUs / 1e6) +
                    if (hist != null && hist.emptyTicks > 0) String.format(Locale.US, " · 空段 %d", hist.emptyTicks) else "",
                style = small.copy(fontSize = 9.sp, color = if (hist != null && hist.emptyTicks > 0) Hud.red else Hud.textDisabled),
                maxLines = 1
            )
        }
        Box(Modifier.height(Tl.ruler).fillMaxWidth(), contentAlignment = Alignment.CenterStart) {
            Text(
                if (session.index == null) "时间" else "视野 ${spanText(v.spanUs)}" + if (v.isWhole) " · 全片" else String.format(Locale.US, " · ×%.1f", v.durationUs / v.spanUs),
                style = small, maxLines = 1
            )
        }
        Column(Modifier.height(Tl.rate + Tl.gapAfterRate).fillMaxWidth(), verticalArrangement = Arrangement.Center) {
            val progress = stats.histogramProgress
            Text(
                when {
                    progress != null -> String.format(Locale.US, "事件率 统计中 %d%%", (progress * 100).toInt())
                    hist != null -> "事件率 峰 " + rateText(RateColumns.peakRate(hist))
                    else -> "事件率"
                },
                style = small.copy(color = Hud.textSecondary), maxLines = 1
            )
            CensusLine(session, lanes, census, columns, small)
        }
        LaneHeaders(session, lanes, census, columns, rows, maxScroll, Modifier.fillMaxWidth().height(Tl.row * rows))
    }
}

/** The census in one line: its progress, what the B view keeps of the recording, or why there is none yet. */
@Composable
private fun CensusLine(
    session: RecordingSession,
    lanes: List<Lane>,
    census: com.example.handyevent.LayerCensus?,
    columns: CensusColumns?,
    style: TextStyle
) {
    val stats = session.stats
    val waiting = stats.censusWaiting
    when {
        stats.censusError != null -> Text(stats.censusError!!, style = style.copy(color = Hud.red), maxLines = 1)
        waiting != null -> Row(verticalAlignment = Alignment.CenterVertically) {
            val building = session.mlpfCacheProgress
            Text(
                if (building != null) String.format(Locale.US, "按层统计等缓存 %d%%", (building * 100).toInt()) else "按层统计等缓存",
                style = style.copy(color = Hud.amber), maxLines = 1
            )
            if (building == null) {
                Spacer(Modifier.width(6.dp))
                Text(
                    "生成", style = style.copy(color = Hud.cyan, fontWeight = FontWeight.Bold), maxLines = 1,
                    modifier = Modifier.clickable { session.buildMlpfCache() }
                )
                Spacer(Modifier.width(6.dp))
                Text(
                    "现算", style = style.copy(color = Hud.textSecondary, fontWeight = FontWeight.Bold), maxLines = 1,
                    modifier = Modifier.clickable { stats.censusNow() }
                )
            }
        }
        census != null && stats.censusRunning -> Text(
            String.format(Locale.US, "按层统计 %d%%", (census.progress * 100).toInt()) + if (session.isPlaying) "（播放时暂停）" else "",
            style = style, maxLines = 1
        )
        census != null && columns != null && columns.complete -> {
            val all = census.counted.coerceAtLeast(1L)
            val kept = lanes.filter { it.visible }.sumOf { census.total(it.id) }
            Text(String.format(Locale.US, "B 保留 %.1f%% 事件", kept * 100.0 / all), style = style.copy(color = Hud.cyan), maxLines = 1)
        }
        else -> Text("", style = style)
    }
}

/** One header per lane, drawn on a canvas that scrolls with the lanes: visibility box, colour, name, share. */
@Composable
private fun LaneHeaders(
    session: RecordingSession,
    lanes: List<Lane>,
    census: com.example.handyevent.LayerCensus?,
    columns: CensusColumns?,
    rows: Int,
    maxScroll: Float,
    modifier: Modifier
) {
    val state = session.timeline
    val measurer = rememberTextMeasurer(cacheSize = 96)
    val current by rememberUpdatedState(lanes)
    val scrollLimit by rememberUpdatedState(maxScroll)
    val selected = session.selectedLayerId
    Canvas(
        modifier.graphicsLayer()
            .pointerInput(Unit) {
                awaitPointerEventScope {
                    while (true) {
                        val event = awaitPointerEvent()
                        val change = event.changes.firstOrNull() ?: continue
                        when (event.type) {
                            PointerEventType.Scroll -> {
                                state.laneScrollPx = (state.laneScrollPx + change.scrollDelta.y * Tl.row.toPx()).coerceIn(0f, scrollLimit)
                                change.consume()
                            }
                            PointerEventType.Press -> if (event.buttons.isPrimaryPressed) {
                                val i = ((change.position.y + state.laneScrollPx) / Tl.row.toPx()).toInt()
                                val lane = current.getOrNull(i) ?: continue
                                if (change.position.x < 20.dp.toPx()) {
                                    when {
                                        event.keyboardModifiers.isAltPressed && !lane.isBase -> session.solo(lane.id)
                                        lane.isBase -> session.setBaseVisible(!lane.visible)
                                        else -> session.setLayerVisible(lane.id, !lane.visible)
                                    }
                                } else if (!lane.isBase && session.selectedLayerId != lane.id) {
                                    session.selectLayer(lane.id)
                                }
                                change.consume()
                            }
                        }
                    }
                }
            }
    ) {
        val rowH = Tl.row.toPx()
        val scroll = state.laneScrollPx
        val first = (scroll / rowH).toInt()
        clipRect {
            for (i in first until min(current.size, first + rows + 1)) {
                val lane = current[i]
                val y = i * rowH - scroll
                if (lane.id == selected && !lane.isBase) {
                    drawRect(Hud.surface3, Offset(0f, y), Size(size.width, rowH - 1f))
                    drawRect(Hud.cyan, Offset(0f, y), Size(2.dp.toPx(), rowH - 1f))
                } else {
                    drawRect(if (i % 2 == 0) Hud.surface2 else Hud.surface1, Offset(0f, y), Size(size.width, rowH - 1f))
                }
                // Visibility box: filled when the layer is shown (in the B view).
                val box = 11.dp.toPx()
                val bx = 5.dp.toPx()
                val by = y + (rowH - box) / 2
                drawRect(if (lane.visible) Hud.cyan else Hud.textTertiary, Offset(bx, by), Size(box, box), style = Stroke(1.dp.toPx()))
                if (lane.visible) drawRect(Hud.cyan, Offset(bx + 2.5f, by + 2.5f), Size(box - 5f, box - 5f))
                val color = Color(lane.colorArgb)
                drawRect(color, Offset(22.dp.toPx(), y + rowH / 2 - 4.dp.toPx()), Size(8.dp.toPx(), 8.dp.toPx()))
                val shareText = when {
                    census == null -> ""
                    columns != null && columns.complete -> String.format(Locale.US, "%.1f%%", census.total(lane.id) * 100.0 / census.counted.coerceAtLeast(1L))
                    else -> "…"
                }
                val shareLayout = measurer.measure(shareText, TextStyle(fontFamily = Hud.mono, fontSize = 10.sp, color = Hud.textTertiary))
                val nameX = 35.dp.toPx()
                val nameMax = (size.width - nameX - shareLayout.size.width - 6.dp.toPx()).toInt().coerceAtLeast(1)
                val nameLayout = measurer.measure(
                    lane.name,
                    TextStyle(fontSize = 11.sp, color = if (lane.visible) Hud.textPrimary else Hud.textTertiary),
                    overflow = TextOverflow.Ellipsis, maxLines = 1, constraints = Constraints(maxWidth = nameMax)
                )
                drawText(nameLayout, topLeft = Offset(nameX, y + (rowH - nameLayout.size.height) / 2))
                drawText(shareLayout, topLeft = Offset(size.width - shareLayout.size.width - 3.dp.toPx(), y + (rowH - shareLayout.size.height) / 2))
            }
        }
    }
}

/** How a press in the time area goes on. */
private enum class Drag { NONE, SCRUB, PAN, LANE_PRESS, OVERVIEW, THUMB, EDGE0, EDGE1, NEW_WINDOW, ZOOM_RANGE, RULE_START, RULE_END, RULE_MOVE }

private val Drag.isRule: Boolean get() = this == Drag.RULE_START || this == Drag.RULE_END || this == Drag.RULE_MOVE

@Composable
private fun TimelineBody(
    session: RecordingSession,
    lanes: List<Lane>,
    columns: CensusColumns?,
    rows: Int,
    maxScroll: Float,
    playhead: () -> Double,
    modifier: Modifier
) {
    val state = session.timeline
    val measurer = rememberTextMeasurer(cacheSize = 128)
    var hover by remember { mutableStateOf<Offset?>(null) }
    var zoomBand by remember { mutableStateOf<Pair<Float, Float>?>(null) }
    // Where a dragged edge snapped (µs), drawn as a guide.
    var snapAt by remember { mutableStateOf<Double?>(null) }
    var icon by remember { mutableStateOf(PointerIcon.Default) }
    val currentLanes by rememberUpdatedState(lanes)
    val scrollLimit by rememberUpdatedState(maxScroll)
    val visibleRows by rememberUpdatedState(rows)
    Box(
        modifier.onGloballyPositioned { state.bodyBounds = it.boundsInWindow() }.pointerHoverIcon(icon).pointerInput(Unit) {
            val slop = Tl.slop.toPx()
            val reach = Tl.edgeReach.toPx()
            val rowH = Tl.row.toPx()
            val ovBottom = Tl.overview.toPx()
            val rulerTop = (Tl.overview + Tl.gapAfterOverview).toPx()
            val rateTop = rulerTop + Tl.ruler.toPx()
            val lanesTop = Tl.lanesTop().toPx()
            fun bandAt(y: Float): Band = when {
                y < ovBottom + Tl.gapAfterOverview.toPx() / 2 -> Band.OVERVIEW
                y < rateTop -> Band.RULER
                y < lanesTop -> Band.RATE
                y < size.height -> Band.LANES
                else -> Band.NONE
            }
            val edgeIcon = PointerIcon(java.awt.Cursor(java.awt.Cursor.E_RESIZE_CURSOR))
            val moveIcon = PointerIcon(java.awt.Cursor(java.awt.Cursor.MOVE_CURSOR))
            var drag = Drag.NONE
            // An edit-window edge, or a grip of the picked rule, under the press: it becomes that drag once the pointer
            // moves past the slop (a press that does not move stays a click).
            var edgeCandidate = Drag.NONE
            // The picked rule at the press, its edges as drawn (clamped to the recording) and the playhead then: a rule
            // drag starts from these, and snaps to that playhead (the frame a scrub shows is not a target).
            var pressRule: LayerRule? = null
            var pressEdge0 = 0.0
            var pressEdge1 = 0.0
            var pressPlayhead = 0.0
            // The edit window's edges at the press: their drags keep the grab offset too.
            var pressWin0 = 0.0
            var pressWin1 = 0.0
            var pressX = 0f
            var pressY = 0f
            var pressView = state.viewport
            var pressT = 0.0
            var pressScroll = 0f
            var grab = 0.0
            var lastClickMs = -1_000_000L
            var lastClickX = -1e9f
            var lastClickBand = Band.NONE
            awaitPointerEventScope {
                while (true) {
                    val event = awaitPointerEvent()
                    val change = event.changes.firstOrNull() ?: continue
                    val idx = session.index
                    val p = change.position
                    val w = (size.width - Tl.gutter.toPx()).coerceAtLeast(1f)
                    state.widthPx = w
                    val v = state.viewport
                    val x = p.x.coerceIn(0f, w)
                    val t = v.timeAt(x, w)
                    val mods = event.keyboardModifiers
                    val edit = session.editMode && session.pendingT0 >= 0
                    fun nearEdge(): Drag {
                        if (!edit || p.y < rulerTop) return Drag.NONE
                        val a = abs(p.x - v.xOf(session.pendingT0.toDouble(), w))
                        val b = abs(p.x - v.xOf(min(session.pendingT1, session.durationUs).toDouble(), w))
                        return when {
                            a <= reach && a <= b -> Drag.EDGE0
                            b <= reach -> Drag.EDGE1
                            else -> Drag.NONE
                        }
                    }
                    fun overviewTime(px: Float): Double = (px / w).toDouble().coerceIn(0.0, 1.0) * v.durationUs
                    fun laneAt(y: Float): Lane? = currentLanes.getOrNull(((y - lanesTop + state.laneScrollPx) / rowH).toInt().takeIf { y >= lanesTop } ?: -1)
                    // The picked rule's grip under the pointer, in its own lane: an edge (within reach, less on a
                    // narrow block, the nearer one where they meet), else its body when it can move.
                    fun ruleGrip(): Drag {
                        if (p.y < lanesTop || p.x > w) return Drag.NONE
                        val rule = session.selectedRule ?: return Drag.NONE
                        val lane = laneAt(p.y)?.takeIf { it.id == rule.layerId } ?: return Drag.NONE
                        val block = lane.blocks.firstOrNull { it.rule.id == rule.id } ?: return Drag.NONE
                        val x0 = v.xOf(block.t0Us, w)
                        val x1 = v.xOf(block.t1Us, w)
                        if (p.x < x0 - reach || p.x > x1 + reach) return Drag.NONE
                        val inner = min(reach, (x1 - x0) / 3f)
                        val nearStart = p.x <= x0 + inner
                        val nearEnd = p.x >= x1 - inner
                        return when {
                            nearStart && nearEnd -> if (abs(p.x - x0) <= abs(p.x - x1)) Drag.RULE_START else Drag.RULE_END
                            nearStart -> Drag.RULE_START
                            nearEnd -> Drag.RULE_END
                            LayerEdits.canMove(rule, session.durationUs) -> Drag.RULE_MOVE
                            else -> Drag.NONE
                        }
                    }
                    fun hoverIcon(): PointerIcon = when (ruleGrip().takeIf { it != Drag.NONE } ?: nearEdge()) {
                        Drag.EDGE1 -> edgeIcon
                        Drag.EDGE0, Drag.RULE_START, Drag.RULE_END -> edgeIcon
                        Drag.RULE_MOVE -> moveIcon
                        else -> PointerIcon.Default
                    }
                    // Snap targets for a drag (none with Alt held); the edit window's edges unless they are what moves.
                    fun snapTargets(exceptRuleId: Int, withWindow: Boolean): DoubleArray {
                        if (mods.isAltPressed) return DoubleArray(0)
                        val window = if (withWindow && session.editMode && session.pendingT0 >= 0) {
                            doubleArrayOf(session.pendingT0.toDouble(), min(session.pendingT1, session.durationUs).toDouble())
                        } else {
                            DoubleArray(0)
                        }
                        return TimelineSnap.targets(currentLanes, session.durationUs, doubleArrayOf(pressPlayhead) + window, exceptRuleId)
                    }
                    val snapReachUs = Tl.snapReach.toPx() * v.usPerPx(w)
                    fun snapped(tUs: Double, targets: DoubleArray): Double {
                        val s = TimelineSnap.nearest(tUs, targets, snapReachUs)
                        snapAt = s
                        return s ?: tUs
                    }
                    when (event.type) {
                        PointerEventType.Scroll -> {
                            if (idx == null) continue
                            val dy = change.scrollDelta.y.coerceIn(-5f, 5f)
                            val dx = change.scrollDelta.x.coerceIn(-5f, 5f)
                            val band = bandAt(p.y)
                            when {
                                // Alt+wheel over the lanes (or the wheel over their names) scrolls them.
                                band == Band.LANES && mods.isAltPressed ->
                                    state.laneScrollPx = (state.laneScrollPx + dy * rowH).coerceIn(0f, scrollLimit)
                                // Shift+wheel arrives as a horizontal delta, as does a touchpad's sideways swipe.
                                dx != 0f -> {
                                    state.viewport = v.pannedBy((dx * Tl.WHEEL_PAN * w).toFloat(), w)
                                    if (session.isPlaying) state.follow = false
                                }
                                // The wheel, and Ctrl+wheel (a touchpad pinch), zoom about the pointer.
                                dy != 0f -> {
                                    val factor = TimelineViewport.WHEEL_ZOOM.pow(-dy.toDouble())
                                    val anchorX = if (band == Band.OVERVIEW) v.xOf(overviewTime(p.x), w).coerceIn(0f, w) else x
                                    val zoomed = v.zoomedAt(anchorX, w, factor)
                                    state.viewport = zoomed
                                    // Zooming away from the playhead while it plays: following would pull the view back.
                                    val head = playhead()
                                    if (session.isPlaying && (head < zoomed.startUs || head > zoomed.endUs)) state.follow = false
                                }
                            }
                            change.consume()
                        }
                        PointerEventType.Press -> {
                            if (idx == null) continue
                            // A second button pressed during a drag does not start another (the drag ends on release).
                            if (drag != Drag.NONE) {
                                change.consume()
                                continue
                            }
                            pressX = p.x
                            pressY = p.y
                            pressView = v
                            pressT = t
                            pressScroll = state.laneScrollPx
                            pressPlayhead = playhead()
                            edgeCandidate = Drag.NONE
                            snapAt = null
                            pressRule = session.selectedRule
                            pressRule?.let {
                                pressEdge0 = LaneModel.clamp(it.t0Us, session.durationUs)
                                pressEdge1 = LaneModel.clamp(it.t1Us, session.durationUs)
                            }
                            pressWin0 = session.pendingT0.toDouble()
                            pressWin1 = min(session.pendingT1, session.durationUs).toDouble()
                            val band = bandAt(p.y)
                            drag = when {
                                event.buttons.isTertiaryPressed -> Drag.PAN
                                !event.buttons.isPrimaryPressed -> Drag.NONE
                                p.x > w -> if (band == Band.LANES && scrollLimit > 0f) Drag.THUMB else Drag.NONE
                                band == Band.OVERVIEW -> {
                                    val tOv = overviewTime(p.x)
                                    grab = if (tOv >= v.startUs && tOv <= v.endUs) tOv - v.startUs else v.spanUs / 2
                                    state.viewport = v.startingAt(tOv - grab)
                                    if (session.isPlaying) state.follow = false
                                    Drag.OVERVIEW
                                }
                                mods.isCtrlPressed -> Drag.ZOOM_RANGE
                                band == Band.RULER || band == Band.RATE -> {
                                    edgeCandidate = nearEdge()
                                    if (edgeCandidate == Drag.NONE) session.scrub(t.toLong(), released = false)
                                    Drag.SCRUB
                                }
                                band == Band.LANES -> {
                                    val newWindow = session.editMode && mods.isShiftPressed
                                    // The picked rule's grips first: a rule edge snapped onto a window edge stays grabbable.
                                    if (!newWindow) edgeCandidate = ruleGrip()
                                    if (edgeCandidate == Drag.NONE) edgeCandidate = nearEdge()
                                    if (newWindow && edgeCandidate == Drag.NONE) Drag.NEW_WINDOW else Drag.LANE_PRESS
                                }
                                else -> Drag.NONE
                            }
                            state.dragging = drag != Drag.NONE
                            if (drag != Drag.NONE) change.consume()
                        }
                        PointerEventType.Move -> {
                            hover = p
                            if (drag == Drag.NONE) {
                                icon = hoverIcon()
                                continue
                            }
                            val moved = abs(p.x - pressX) > slop || abs(p.y - pressY) > slop
                            if (edgeCandidate != Drag.NONE && moved) {
                                drag = edgeCandidate
                                edgeCandidate = Drag.NONE
                                if (drag.isRule) {
                                    if (pressRule == null) drag = Drag.PAN else session.beginRuleEdit()
                                    icon = if (drag == Drag.RULE_MOVE) moveIcon else if (drag.isRule) edgeIcon else moveIcon
                                }
                            }
                            when (drag) {
                                Drag.SCRUB -> if (edgeCandidate == Drag.NONE) session.scrub(t.toLong(), released = false)
                                Drag.OVERVIEW -> state.viewport = v.startingAt(overviewTime(p.x) - grab)
                                Drag.THUMB -> {
                                    val visible = visibleRows * rowH
                                    val total = currentLanes.size * rowH
                                    state.laneScrollPx = (pressScroll + (p.y - pressY) * total / visible).coerceIn(0f, scrollLimit)
                                }
                                Drag.LANE_PRESS -> if (moved && edgeCandidate == Drag.NONE) {
                                    drag = Drag.PAN
                                    icon = moveIcon
                                }
                                Drag.EDGE0 -> {
                                    val t1 = session.pendingT1
                                    val s = snapped(t + (pressWin0 - pressT), snapTargets(0, withWindow = false)).toLong()
                                    session.setPendingWindowRange(min(s, t1 - LayerEdits.MIN_WINDOW_US), t1)
                                    // The frame on screen is the window before its time: show the first one inside.
                                    session.scrub(min(session.pendingT0 + session.windowUs, session.pendingT1), released = false)
                                }
                                Drag.EDGE1 -> {
                                    val t0 = session.pendingT0
                                    val s = snapped(t + (pressWin1 - pressT), snapTargets(0, withWindow = false)).toLong()
                                    session.setPendingWindowRange(t0, max(s, t0 + LayerEdits.MIN_WINDOW_US))
                                    session.scrub(session.pendingT1.coerceAtMost(session.durationUs), released = false)
                                }
                                Drag.NEW_WINDOW -> if (abs(p.x - pressX) > slop) {
                                    val targets = snapTargets(0, withWindow = false)
                                    val from = TimelineSnap.nearest(pressT, targets, snapReachUs) ?: pressT
                                    val to = snapped(t, targets)
                                    val a = min(from, to).toLong()
                                    val b = max(from, to).toLong()
                                    session.setPendingWindowRange(a, max(b, a + LayerEdits.MIN_WINDOW_US))
                                }
                                Drag.RULE_START, Drag.RULE_END, Drag.RULE_MOVE -> {
                                    // An undo or a delete during the drag ended it: the rest of the pointer's way does nothing.
                                    val rule = pressRule?.takeIf { session.ruleEditBase != null }
                                    if (rule == null) snapAt = null
                                    if (rule != null) {
                                        val targets = snapTargets(rule.id, withWindow = true)
                                        val duration = session.durationUs
                                        // The edge keeps its distance from the pointer: a grab a few px off does not jump.
                                        val next = when (drag) {
                                            Drag.RULE_START -> LayerEdits.withStart(rule, Math.round(snapped(t + (pressEdge0 - pressT), targets)), duration)
                                            Drag.RULE_END -> LayerEdits.withEnd(rule, Math.round(snapped(t + (pressEdge1 - pressT), targets)), duration)
                                            else -> {
                                                val (delta, at) = TimelineSnap.move(pressEdge0, pressEdge1, t - pressT, targets, snapReachUs)
                                                snapAt = at
                                                LayerEdits.movedBy(rule, Math.round(delta), duration)
                                            }
                                        }
                                        // The guide only where the edge landed (a motion field rounds to windows, a track stops at keys).
                                        val d = session.durationUs
                                        snapAt = snapAt?.takeIf { s -> s == LaneModel.clamp(next.t0Us, d) || s == LaneModel.clamp(next.t1Us, d) }
                                        // An edge shows the frame at it while paused (as the edit window's edges do).
                                        val scrubs = drag != Drag.RULE_MOVE && !session.isPlaying
                                        session.previewRule(next, refreshFrame = !scrubs)
                                        if (scrubs) session.scrub(ruleEdgeFrame(next, drag == Drag.RULE_START, session), released = false)
                                    }
                                }
                                Drag.ZOOM_RANGE -> zoomBand = pressX to p.x
                                else -> {}
                            }
                            if (drag == Drag.PAN) {
                                state.viewport = pressView.pannedBy(pressX - p.x, w)
                                if (session.isPlaying) state.follow = false
                            }
                            change.consume()
                        }
                        PointerEventType.Release -> {
                            val band = bandAt(pressY)
                            val clicked = abs(p.x - pressX) <= slop && abs(p.y - pressY) <= slop
                            val nowMs = change.uptimeMillis
                            val double = clicked && nowMs - lastClickMs <= Tl.DOUBLE_CLICK_MS &&
                                abs(p.x - lastClickX) <= 6.dp.toPx() && band == lastClickBand
                            when (drag) {
                                Drag.SCRUB -> {
                                    // A press on an edge that never moved is a plain click: it seeks.
                                    session.scrub(t.toLong(), released = true)
                                    if (double && band == Band.RULER) state.fit()
                                }
                                Drag.EDGE0 -> session.scrub(min(session.pendingT0 + session.windowUs, session.pendingT1), released = true)
                                Drag.EDGE1 -> session.scrub(session.pendingT1.coerceAtMost(session.durationUs), released = true)
                                Drag.RULE_START, Drag.RULE_END, Drag.RULE_MOVE -> {
                                    val wasPaused = !session.isPlaying
                                    session.endRuleEdit()
                                    val rule = session.selectedRule
                                    if (drag != Drag.RULE_MOVE && wasPaused) {
                                        // The edge's steps scrubbed; the release ends that scrub even when the rule is
                                        // gone (an undo during the drag), else the playhead stops following the frames.
                                        if (rule != null) {
                                            session.scrub(ruleEdgeFrame(rule, drag == Drag.RULE_START, session), released = true)
                                        } else {
                                            session.scrub(session.positionRelUs, released = true)
                                        }
                                    }
                                }
                                Drag.OVERVIEW -> if (double) state.fit()
                                Drag.ZOOM_RANGE -> {
                                    if (abs(p.x - pressX) > slop) {
                                        val a = pressView.timeAt(min(pressX, p.x).coerceIn(0f, w), w)
                                        val b = pressView.timeAt(max(pressX, p.x).coerceIn(0f, w), w)
                                        state.viewport = pressView.showing(a, b, 0.0)
                                        if (session.isPlaying) state.follow = false
                                    }
                                    zoomBand = null
                                }
                                Drag.LANE_PRESS -> {
                                    val lane = laneAt(pressY)
                                    if (lane != null && !lane.isBase) {
                                        // A click picks the rule under it (again: the one below), or just the layer;
                                        // never unpicks the layer. A double-click keeps what its first click picked
                                        // and shows that rule.
                                        val slopUs = 3.dp.toPx() * v.usPerPx(w)
                                        if (!double) {
                                            val block = lane.blockToPick(t, slopUs, session.selectedRuleId)
                                            if (block != null) {
                                                session.selectRule(block.rule.id)
                                            } else {
                                                if (session.selectedLayerId != lane.id) session.selectLayer(lane.id)
                                                session.selectRule(0)
                                            }
                                        } else {
                                            val block = lane.blocks.firstOrNull { it.rule.id == session.selectedRuleId } ?: lane.blockAt(t, slopUs)
                                            if (block != null && !block.recordingLong) {
                                                state.viewport = v.showing(block.t0Us, block.t1Us, 0.1)
                                                session.seekRel(block.t0Us.toLong())
                                            }
                                        }
                                    } else if (lane != null && clicked) {
                                        session.selectRule(0)
                                    }
                                }
                                else -> {}
                            }
                            if (clicked) {
                                lastClickMs = if (double) -1_000_000L else nowMs
                                lastClickX = p.x
                                lastClickBand = band
                            }
                            if (drag != Drag.NONE) change.consume()
                            drag = Drag.NONE
                            edgeCandidate = Drag.NONE
                            pressRule = null
                            snapAt = null
                            state.dragging = false
                            icon = hoverIcon()
                        }
                        PointerEventType.Exit -> if (drag == Drag.NONE) hover = null
                    }
                }
            }
        }
    ) {
        TimelineStatic(session, lanes, columns, rows, measurer, Modifier.fillMaxSize())
        TimelineOverlay(session, lanes, columns, playhead, { hover }, { zoomBand }, { snapAt }, measurer, Modifier.fillMaxSize())
    }
}

/** The frame a dragged rule edge shows: the first one wholly inside the rule after its start, the last before its end. */
private fun ruleEdgeFrame(rule: LayerRule, start: Boolean, session: RecordingSession): Long {
    val d = session.durationUs
    val t0 = rule.t0Us.coerceIn(0L, d)
    val t1 = rule.t1Us.coerceIn(0L, d)
    return if (start) min(t0 + session.windowUs, t1) else t1
}

/** The bands and lanes: redrawn when the view, the data, the layers, the selection or the scroll change. */
@Composable
private fun TimelineStatic(
    session: RecordingSession,
    lanes: List<Lane>,
    columns: CensusColumns?,
    rows: Int,
    measurer: TextMeasurer,
    modifier: Modifier
) {
    val state = session.timeline
    val stats = session.stats
    Spacer(
        modifier.graphicsLayer().drawWithCache {
            val w = (size.width - Tl.gutter.toPx()).coerceAtLeast(1f)
            val v = state.viewport
            val hist = stats.histogram
            val base = session.index?.firstEventUs ?: 0L
            val cols = w.toInt().coerceAtLeast(1)
            val rate = hist?.let { RateColumns.of(it, base, v, cols) }
            val overview = hist?.let { RateColumns.of(it, base, v.whole(), cols) }
            val peak = hist?.let { RateColumns.peakRate(it) }?.takeIf { it > 0 } ?: 1.0
            val per = v.spanUs / cols
            val laneH = Tl.row.toPx() - 3f
            // Each lane's share of the events in every column, as √share of the lane's height (the same scale in every
            // lane; the root keeps a layer of a few per cent visible). Only where its enabled rules are: a census bin is
            // 4 ms or more, wider than a rule's edge at a deep zoom.
            val shares = if (columns == null) emptyMap() else lanes.associate { lane ->
                val cover = if (lane.isBase) null else BooleanArray(cols).also { m ->
                    for (b in lane.blocks) if (b.enabled) {
                        val c0 = floor(v.xOf(b.t0Us, w)).toInt().coerceIn(0, cols)
                        val c1 = ceil(v.xOf(b.t1Us, w)).toInt().coerceIn(0, cols)
                        for (c in c0 until c1) m[c] = true
                    }
                }
                lane.id to FloatArray(cols) { c ->
                    if (cover != null && !cover[c]) return@FloatArray 0f
                    val a = base + v.startUs + c * per
                    val s = columns.share(lane.id, a, a + per)
                    if (s < 0) -1f else sqrt(s).toFloat().coerceIn(0f, 1f)
                }
            }
            // What the B view keeps per column, on the rate strip's scale: the rate from the event counts (4 ms ticks)
            // times the visible layers' fraction from the census (its bins may be coarser on a long recording).
            val visibleIds = lanes.filter { it.visible }.map { it.id }
            val kept = if (columns == null || hist == null) null else FloatArray(cols) { c ->
                val a = base + v.startUs + c * per
                val frac = columns.fraction(visibleIds, a, a + per)
                if (frac < 0) -1f else (hist.eventsBetween(a, a + per) * frac / (per / 1e6)).toFloat()
            }
            val ticks = TimelineRuler.ticks(v, w, TimelineRuler.MIN_MAJOR_PX * density)
            val tickStyle = TextStyle(fontFamily = Hud.mono, fontSize = 10.sp, color = Hud.textTertiary)
            val labelStyle = TextStyle(fontFamily = Hud.mono, fontSize = 9.sp, color = Hud.textPrimary)
            val tickLabels = ticks.filter { it.major }.map { it to measurer.measure(it.label!!, tickStyle) }
            val rulerTop = (Tl.overview + Tl.gapAfterOverview).toPx()
            val rateTop = rulerTop + Tl.ruler.toPx()
            val rateH = Tl.rate.toPx()
            val lanesTop = Tl.lanesTop().toPx()
            val rowH = Tl.row.toPx()
            val coveredX = columns?.let { if (it.complete) w else v.xOf((it.coveredUs - base).toDouble(), w) }
            TimelineDrawStats.staticBuilds++
            onDrawBehind {
                TimelineDrawStats.staticDraws++
                // Overview: the whole recording's rate, its empty ticks and the part on show.
                val ovH = Tl.overview.toPx()
                drawRect(Hud.surface0, Offset.Zero, Size(w, ovH))
                overview?.let { o -> drawColumns(o.mean, peak, 0f, ovH, Hud.line) }
                overview?.let { o -> for (c in o.empty.indices) if (o.empty[c]) drawRect(Hud.red, Offset(c.toFloat(), ovH - 3f), Size(1f, 3f)) }
                val ovX0 = (v.startUs / v.durationUs.coerceAtLeast(1L) * w).toFloat()
                val ovX1 = (v.endUs / v.durationUs.coerceAtLeast(1L) * w).toFloat()
                drawRect(Hud.cyanFaint, Offset(ovX0, 0f), Size(max(ovX1 - ovX0, 2f), ovH))
                drawRect(Hud.cyan, Offset(ovX0, 0f), Size(max(ovX1 - ovX0, 2f), ovH), style = Stroke(1f))
                // Ruler.
                drawRect(Hud.surface2, Offset(0f, rulerTop), Size(w, Tl.ruler.toPx()))
                for (tick in ticks) {
                    val tx = v.xOf(tick.tUs, w)
                    val len = if (tick.major) 8.dp.toPx() else 4.dp.toPx()
                    drawLine(if (tick.major) Hud.textTertiary else Hud.outlineStrong, Offset(tx, rateTop - len), Offset(tx, rateTop), strokeWidth = 1f)
                }
                for ((tick, layout) in tickLabels) {
                    val tx = v.xOf(tick.tUs, w)
                    if (tx + 3f + layout.size.width <= w) drawText(layout, topLeft = Offset(tx + 3f, rulerTop + 1f))
                }
                // Rate strip: mean rate per column on the recording's scale, empty ticks in red, what B keeps in cyan.
                drawRect(Hud.surface0, Offset(0f, rateTop), Size(w, rateH))
                rate?.let { r -> drawColumns(r.mean, peak, rateTop, rateH, Hud.cyanDim.copy(alpha = 0.85f)) }
                rate?.let { r ->
                    for (c in r.empty.indices) if (r.empty[c]) {
                        if (r.mean[c] <= 0f) drawRect(Hud.red.copy(alpha = 0.3f), Offset(c.toFloat(), rateTop), Size(1f, rateH))
                        drawRect(Hud.red, Offset(c.toFloat(), rateTop + rateH - 3f), Size(1f, 3f))
                    }
                }
                kept?.let { k ->
                    val path = Path()
                    var open = false
                    for (c in k.indices) {
                        val value = k[c]
                        if (value < 0f) {
                            open = false
                            continue
                        }
                        val y = rateTop + rateH - (value / peak).toFloat().coerceIn(0f, 1f) * (rateH - 2f)
                        if (open) path.lineTo(c + 0.5f, y) else path.moveTo(c + 0.5f, y)
                        open = true
                    }
                    drawPath(path, Hud.cyan, style = Stroke(1.2f))
                }
                // Lanes.
                val scroll = state.laneScrollPx
                val first = (scroll / rowH).toInt()
                clipRect(0f, lanesTop, w, size.height) {
                    for (i in first until min(lanes.size, first + rows + 1)) {
                        val lane = lanes[i]
                        val y = lanesTop + i * rowH - scroll
                        val selected = lane.id == session.selectedLayerId && !lane.isBase
                        drawRect(if (selected) Hud.surface3 else if (i % 2 == 0) Hud.surface2 else Hud.surface1, Offset(0f, y), Size(w, rowH - 1f))
                        val color = Color(lane.colorArgb)
                        val alpha = if (lane.visible) 1f else 0.4f
                        // Where the layer takes events: its share of each column, bottom-aligned.
                        shares[lane.id]?.let { s ->
                            val path = Path()
                            val bottom = y + rowH - 1f
                            path.moveTo(0f, bottom)
                            for (c in s.indices) {
                                val value = s[c]
                                val h = if (value <= 0f) 0f else max(1.5f, value * laneH)
                                path.lineTo(c.toFloat(), bottom - h)
                                path.lineTo(c + 1f, bottom - h)
                            }
                            path.lineTo(s.size.toFloat(), bottom)
                            path.close()
                            drawPath(path, (if (lane.isBase) Hud.textSecondary else color).copy(alpha = 0.55f * alpha))
                        }
                        // The picked rule last, so its outline and grips lie on top.
                        val picked = session.selectedRuleId
                        for (block in lane.blocks) if (block.rule.id != picked) drawBlock(block, v, w, y, rowH, color, alpha, selected, false, measurer, labelStyle)
                        lane.blocks.firstOrNull { it.rule.id == picked }?.let { drawBlock(it, v, w, y, rowH, color, alpha, selected, true, measurer, labelStyle) }
                        if (selected) drawRect(Hud.cyan, Offset(0.5f, y + 0.5f), Size(w - 1f, rowH - 2f), style = Stroke(1f))
                    }
                    // Not counted yet: hatched.
                    if (coveredX != null && coveredX < w) {
                        val from = max(coveredX, 0f)
                        drawRect(Hud.textDisabled.copy(alpha = 0.12f), Offset(from, lanesTop), Size(w - from, size.height - lanesTop))
                    }
                }
                // Lane scroll thumb in the gutter.
                val total = lanes.size * rowH
                val visible = rows * rowH
                if (total > visible) {
                    val gx = w + Tl.gutter.toPx() / 2
                    drawLine(Hud.line, Offset(gx, lanesTop), Offset(gx, lanesTop + visible), strokeWidth = 2f)
                    val top = lanesTop + scroll / total * visible
                    drawLine(Hud.textTertiary, Offset(gx, top), Offset(gx, top + visible * visible / total), strokeWidth = 3f)
                }
            }
        }
    )
}

/** Bars of [values] (events per second) over [peak] in a band [top, top + height). */
private fun DrawScope.drawColumns(values: FloatArray, peak: Double, top: Float, height: Float, color: Color) {
    val path = Path()
    val bottom = top + height
    path.moveTo(0f, bottom)
    for (c in values.indices) {
        val h = (values[c] / peak).toFloat().coerceIn(0f, 1f) * (height - 2f)
        path.lineTo(c.toFloat(), bottom - h)
        path.lineTo(c + 1f, bottom - h)
    }
    path.lineTo(values.size.toFloat(), bottom)
    path.close()
    drawPath(path, color)
}

/**
 * One rule in its lane: a tinted block with edges (a recording-long rule only its top edge), keyframes, a label. The
 * picked rule ([picked]) is outlined whole, with a grip on each edge on show.
 */
private fun DrawScope.drawBlock(
    block: LaneBlock,
    v: TimelineViewport,
    w: Float,
    y: Float,
    rowH: Float,
    color: Color,
    alpha: Float,
    selected: Boolean,
    picked: Boolean,
    measurer: TextMeasurer,
    labelStyle: TextStyle
) {
    if (block.t1Us < v.startUs || block.t0Us > v.endUs) return
    val x0 = v.xOf(block.t0Us, w).coerceIn(-2f, w + 2f)
    val x1 = max(v.xOf(block.t1Us, w).coerceIn(-2f, w + 2f), x0 + 2f)
    val top = y + 2f
    val h = rowH - 5f
    if (!block.enabled) {
        drawRect(Hud.textDisabled, Offset(x0, top), Size(x1 - x0, h), style = Stroke(1f, pathEffect = PathEffect.dashPathEffect(floatArrayOf(4f, 3f))))
    } else if (block.recordingLong) {
        drawLine(color.copy(alpha = 0.9f * alpha), Offset(x0, top), Offset(x1, top), strokeWidth = 2f)
    } else {
        drawRect(color.copy(alpha = 0.16f * alpha), Offset(x0, top), Size(x1 - x0, h))
        drawLine(color.copy(alpha = 0.85f * alpha), Offset(x0, top), Offset(x1, top), strokeWidth = 1.5f)
        drawLine(color.copy(alpha = 0.85f * alpha), Offset(x0, top), Offset(x0, top + h), strokeWidth = 1f)
        drawLine(color.copy(alpha = 0.85f * alpha), Offset(x1, top), Offset(x1, top + h), strokeWidth = 1f)
        if (selected && !picked) drawRect(Color.White.copy(alpha = 0.8f), Offset(x0, top), Size(x1 - x0, h), style = Stroke(1f))
    }
    if (picked) {
        drawRect(Color.White, Offset(x0, top), Size(x1 - x0, h), style = Stroke(1.5f))
        val gripW = 3f
        val gripH = h - 4f
        for (gx in floatArrayOf(x0, x1)) if (gx >= 0f && gx <= w) {
            drawRect(Color.White, Offset(gx - gripW / 2, top + 2f), Size(gripW, gripH))
            drawRect(Hud.cyan, Offset(gx - 0.5f, top + 4f), Size(1f, gripH - 4f))
        }
    }
    // Keyframes: small marks on the top edge, at least 4 px apart.
    var lastKey = -1e9f
    for (k in block.keyTimesUs) {
        val kx = v.xOf(k, w)
        if (kx < 0f || kx > w || kx - lastKey < 4f) continue
        lastKey = kx
        drawRect(Color.White.copy(alpha = 0.75f * alpha), Offset(kx - 1f, top - 1f), Size(2f, 4f))
    }
    // The label stays at the left of what is on show.
    val visibleX0 = max(x0, 0f)
    val room = min(x1, w) - visibleX0 - 6f
    if (room >= 40f) {
        val text = ruleShortLabel(block.rule) + (if (block.recordingLong) " · 全片" else "") + if (!block.enabled) "（停用）" else ""
        val layout = measurer.measure(text, labelStyle.copy(color = if (block.enabled) Hud.textPrimary.copy(alpha = 0.85f * alpha + 0.1f) else Hud.textDisabled),
            overflow = TextOverflow.Clip, maxLines = 1, constraints = Constraints(maxWidth = room.toInt()))
        drawText(layout, topLeft = Offset(visibleX0 + 4f, top + (h - layout.size.height) / 2 + 1f))
    }
}

/** What moves on its own: the playhead, the edit window, the frame's window, the hover readout, a zoom band. */
@Composable
private fun TimelineOverlay(
    session: RecordingSession,
    lanes: List<Lane>,
    columns: CensusColumns?,
    playhead: () -> Double,
    hover: () -> Offset?,
    zoomBand: () -> Pair<Float, Float>?,
    snapAt: () -> Double?,
    measurer: TextMeasurer,
    modifier: Modifier
) {
    val state = session.timeline
    val stats = session.stats
    Canvas(modifier.graphicsLayer()) {
        TimelineDrawStats.overlayDraws++
        if (session.index == null) return@Canvas
        val w = (size.width - Tl.gutter.toPx()).coerceAtLeast(1f)
        val v = state.viewport
        val ovH = Tl.overview.toPx()
        val rulerTop = (Tl.overview + Tl.gapAfterOverview).toPx()
        val rateTop = rulerTop + Tl.ruler.toPx()
        val lanesTop = Tl.lanesTop().toPx()
        val bottom = size.height
        // The edit window: where the next commit acts.
        if (session.editMode && session.pendingT0 >= 0) {
            val a = v.xOf(session.pendingT0.toDouble(), w)
            val b = v.xOf(min(session.pendingT1, session.durationUs).toDouble(), w)
            val ca = a.coerceIn(0f, w)
            val cb = b.coerceIn(0f, w)
            if (cb > ca) drawRect(Hud.cyan.copy(alpha = 0.16f), Offset(ca, rulerTop), Size(cb - ca, bottom - rulerTop))
            if (a in 0f..w) drawLine(Hud.cyan, Offset(a, rulerTop), Offset(a, bottom), strokeWidth = 1.5.dp.toPx())
            if (b in 0f..w) drawLine(Hud.cyan, Offset(b, rulerTop), Offset(b, bottom), strokeWidth = 1.5.dp.toPx())
            val d = v.durationUs.coerceAtLeast(1L).toDouble()
            val oa = (session.pendingT0 / d * w).toFloat()
            val ob = (min(session.pendingT1, session.durationUs) / d * w).toFloat()
            drawRect(Hud.cyan.copy(alpha = 0.6f), Offset(oa, ovH - 4f), Size(max(ob - oa, 2f), 4f))
        }
        // The frame's window (the events on screen) and the playhead.
        val t = playhead()
        val px = v.xOf(t, w)
        val windowX = v.xOf(t - session.windowUs, w)
        val fx0 = windowX.coerceIn(0f, w)
        val fx1 = px.coerceIn(0f, w)
        if (px - windowX >= 2f && fx1 - fx0 >= 1f) {
            drawRect(Color.White.copy(alpha = 0.07f), Offset(fx0, rulerTop), Size(fx1 - fx0, bottom - rulerTop))
        }
        if (px in 0f..w) {
            drawLine(Color.White, Offset(px, rulerTop), Offset(px, bottom), strokeWidth = 1.5.dp.toPx())
            val tri = Path().apply {
                moveTo(px - 5f, rulerTop)
                lineTo(px + 5f, rulerTop)
                lineTo(px, rulerTop + 7f)
                close()
            }
            drawPath(tri, Hud.cyan)
        }
        val opx = (t / v.durationUs.coerceAtLeast(1L) * w).toFloat()
        drawLine(Color.White, Offset(opx, 0f), Offset(opx, ovH), strokeWidth = 1f)
        zoomBand()?.let { (a, b) ->
            drawRect(Color.White, Offset(min(a, b), rulerTop), Size(abs(a - b), bottom - rulerTop),
                style = Stroke(1f, pathEffect = PathEffect.dashPathEffect(floatArrayOf(5f, 4f))))
        }
        // Where a dragged edge snapped.
        snapAt()?.let { s ->
            val sx = v.xOf(s, w)
            if (sx in 0f..w) {
                drawLine(Hud.amber, Offset(sx, rulerTop), Offset(sx, bottom), strokeWidth = 1f,
                    pathEffect = PathEffect.dashPathEffect(floatArrayOf(3f, 3f)))
            }
        }
        // Hover: a hairline and a readout of what is under the pointer.
        val h = hover() ?: return@Canvas
        if (h.x < 0f || h.x > w || h.y < 0f || h.y > bottom) return@Canvas
        drawLine(Color.White.copy(alpha = 0.35f), Offset(h.x, rulerTop), Offset(h.x, bottom), strokeWidth = 1f)
        val tUs = v.timeAt(h.x, w)
        val base = session.index?.firstEventUs ?: 0L
        val colUs = v.usPerPx(w)
        val hist = stats.histogram
        val text = buildString {
            if (h.y < ovH + 1f) {
                append(String.format(Locale.US, "%.3f s", (h.x / w).toDouble().coerceIn(0.0, 1.0) * v.durationUs / 1e6))
                return@buildString
            }
            append(String.format(Locale.US, "%.4f s", tUs / 1e6))
            if (h.y < lanesTop) {
                if (hist != null) {
                    val a = base + tUs - colUs / 2
                    val b = base + tUs + colUs / 2
                    // At least one tick, so a deep zoom reads the tick's rate.
                    val (ra, rb) = if (b - a < Evt3EventHistogram.TICK_US) (a + b) / 2 - Evt3EventHistogram.TICK_US / 2.0 to (a + b) / 2 + Evt3EventHistogram.TICK_US / 2.0 else a to b
                    append(" · ").append(rateText(hist.eventsBetween(ra, rb) / ((rb - ra) / 1e6)))
                    if (hist.emptyTicksBetween(a, b) > 0) append(" · 空段（4 ms 内没有事件）")
                    val frac = columns?.fraction(lanes.filter { it.visible }.map { it.id }, ra, rb) ?: -1.0
                    if (frac >= 0) append(" · B ").append(rateText(hist.eventsBetween(ra, rb) * frac / ((rb - ra) / 1e6)))
                }
                return@buildString
            }
            val i = ((h.y - lanesTop + state.laneScrollPx) / Tl.row.toPx()).toInt()
            val lane = lanes.getOrNull(i) ?: return@buildString
            append(" · ").append(lane.name)
            if (columns != null) {
                val a = base + tUs - max(colUs, Evt3EventHistogram.TICK_US.toDouble()) / 2
                val b = base + tUs + max(colUs, Evt3EventHistogram.TICK_US.toDouble()) / 2
                val share = columns.share(lane.id, a, b)
                if (share >= 0) append(String.format(Locale.US, " · 占 %.1f%%", share * 100)) else append(" · 未统计")
            }
            lane.blockAt(tUs, 3.dp.toPx() * colUs)?.let { block ->
                append(" · ").append(ruleShortLabel(block.rule)).append(" #").append(block.rule.id)
                append(" ").append(if (block.recordingLong) "全片" else spanSeconds(block.t0Us, block.t1Us))
                if (!block.enabled) append("（停用）")
            }
        }
        val layout = measurer.measure(text, TextStyle(fontFamily = Hud.mono, fontSize = 11.sp, color = Hud.textPrimary), maxLines = 1)
        val pad = 4f
        val bx = if (h.x + 12f + layout.size.width + 2 * pad > w) h.x - 12f - layout.size.width - 2 * pad else h.x + 12f
        // Above the pointer, or below it near the top: never over the row being read.
        val plateH = layout.size.height + 2 * pad
        val by = if (h.y - plateH - 6f >= 0f) h.y - plateH - 6f else min(h.y + 14f, bottom - plateH)
        drawRect(Color(0xE6060914), Offset(bx, by), Size(layout.size.width + 2 * pad, layout.size.height + 2 * pad))
        drawText(layout, topLeft = Offset(bx + pad, by + pad))
    }
}
