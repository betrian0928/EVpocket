package com.example.handyevent.desktop

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CutCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.material.Checkbox
import androidx.compose.material.CheckboxDefaults
import androidx.compose.material.LinearProgressIndicator
import androidx.compose.material.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.input.key.Key
import androidx.compose.ui.input.key.KeyEventType
import androidx.compose.ui.input.key.key
import androidx.compose.ui.input.key.onPreviewKeyEvent
import androidx.compose.ui.input.key.type
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.handyevent.EventLayer
import com.example.handyevent.LayerEdits
import com.example.handyevent.LayerKind
import com.example.handyevent.LayerRule
import com.example.handyevent.LayerSet
import kotlinx.coroutines.delay
import java.util.Locale

/** What the window offers that needs the platform (file dialogs); [Main] implements them with AWT. */
class AppActions(
    val openRaw: () -> Unit,
    val openSidecar: () -> Unit,
    val saveAs: () -> Unit
)

/** The whole window: file bar, frame, side panel (view and layers), transport and timeline, status line. */
@Composable
fun App(session: RecordingSession, actions: AppActions) {
    HudTheme {
        Column(Modifier.fillMaxSize().background(Hud.surface0)) {
            FileBar(session, actions)
            Row(Modifier.weight(1f).fillMaxWidth()) {
                EventView(session, Modifier.weight(1f).fillMaxHeight())
                SidePanel(session, Modifier.width(340.dp).fillMaxHeight())
            }
            TransportBar(session)
            Timeline(session)
            StatusLine(session)
        }
    }
}

@Composable
private fun FileBar(session: RecordingSession, actions: AppActions) {
    Row(
        Modifier.fillMaxWidth().background(Hud.surface1).padding(horizontal = 12.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Text("HANDYEVENT", color = Hud.cyan, fontFamily = Hud.mono, fontWeight = FontWeight.Bold, fontSize = 14.sp)
        Spacer(Modifier.width(8.dp))
        HudChip("打开 RAW", onClick = actions.openRaw)
        val ready = session.index != null
        HudChip("打开图层文件", enabled = ready, onClick = actions.openSidecar)
        HudChip(if (session.dirty) "保存 ●" else "保存", enabled = ready && session.layerSet != null, selected = session.dirty) {
            session.save()
        }
        HudChip("另存为", enabled = ready && session.layerSet != null, onClick = actions.saveAs)
        Spacer(Modifier.width(8.dp))
        Column(Modifier.weight(1f)) {
            Text(session.describeRecording(), color = Hud.textPrimary, fontSize = 13.sp, maxLines = 1)
            val sidecar = session.sidecarFile
            Text(
                when {
                    session.raw == null -> ""
                    sidecar != null -> "图层文件 ${sidecar.path}" + if (session.dirty) "（有未保存的修改）" else ""
                    else -> "图层文件：无（保存到 ${session.saveTarget?.name ?: "—"}）"
                },
                color = Hud.textTertiary,
                fontSize = 12.sp,
                maxLines = 1
            )
        }
        session.indexProgress?.let { progress ->
            Column(Modifier.width(180.dp)) {
                Text("建立时间索引 ${(progress * 100).toInt()}%", color = Hud.textSecondary, fontSize = 12.sp)
                LinearProgressIndicator(progress = progress, color = Hud.cyan, backgroundColor = Hud.line, modifier = Modifier.fillMaxWidth())
            }
        }
    }
}

// ── Side panel ────────────────────────────────────────────────────────────

@Composable
private fun SidePanel(session: RecordingSession, modifier: Modifier) {
    var counts by remember { mutableStateOf(LongArray(0) to 0L) }
    LaunchedEffect(session.presenter) {
        while (true) {
            counts = session.layerCounts.snapshot()
            delay(200)
        }
    }
    val tab = session.sideTab
    Column(
        modifier.background(Hud.surface1).border(1.dp, Hud.line).padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        val ready = session.index != null
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            HudChip("图层", selected = tab == 0) { session.sideTab = 0 }
            val running = session.supplierRun?.status == SupplierRun.Status.RUNNING || session.autoRunning
            HudChip("供应商" + if (running) " ●" else "", selected = tab == 1) { session.sideTab = 1 }
        }
        if (tab == 1) {
            SupplierPanel(session, Modifier.weight(1f))
        } else {
        HudCaption("视图")
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            HudChip("A 原始", selected = !session.layersApplied, enabled = ready, color = if (!session.layersApplied) Hud.amber else Hud.textSecondary) {
                if (session.layersApplied) session.toggleAb()
            }
            HudChip("B 编辑后", selected = session.layersApplied, enabled = ready) { if (!session.layersApplied) session.toggleAb() }
            HudChip(if (session.colorByLayer) "◉ 分层色" else "◐ 分层色", selected = session.colorByLayer, enabled = ready) {
                session.toggleColorByLayer()
            }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            HudChip("累积窗", selected = session.mode == DesktopPresenter.Mode.ACCUMULATION, enabled = ready) {
                session.changeMode(DesktopPresenter.Mode.ACCUMULATION)
            }
            HudChip("时间面", selected = session.mode == DesktopPresenter.Mode.TIME_SURFACE, enabled = ready) {
                session.changeMode(DesktopPresenter.Mode.TIME_SURFACE)
            }
            HudChip("规则框", selected = session.showOutlines, enabled = ready) { session.toggleOutlines() }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(4.dp), verticalAlignment = Alignment.CenterVertically) {
            Text("窗口", color = Hud.textTertiary, fontSize = 12.sp)
            for (w in RecordingSession.WINDOWS_US) {
                HudChip("${w / 1000}", selected = session.windowUs == w, enabled = ready && session.mode == DesktopPresenter.Mode.ACCUMULATION, mono = true) {
                    session.changeWindow(w)
                }
            }
            Text("ms", color = Hud.textTertiary, fontSize = 12.sp)
        }
        EditSection(session, ready)
        Spacer(Modifier.height(2.dp))
        Row(verticalAlignment = Alignment.CenterVertically) {
            HudCaption("图层", Modifier.weight(1f))
            Text("本段事件", color = Hud.textDisabled, fontSize = 11.sp)
        }
        val set = session.layerSet
        if (set == null) {
            Text(if (session.raw == null) "未打开录像" else "等待索引…", color = Hud.textDisabled, fontSize = 12.sp)
        } else {
            LayerList(session, set, counts, Modifier.weight(1f))
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                HudChip("全部显示", enabled = !set.isAllVisible()) { session.showAll() }
                HudChip("撤销", enabled = session.canUndo) { session.undo() }
                HudChip("重做", enabled = session.canRedo) { session.redo() }
            }
            MlpfCacheRow(session)
        }
        if (set == null) Spacer(Modifier.weight(1f))
        }
        var help by remember { mutableStateOf(false) }
        Text(
            if (help) "快捷键 ▾" else "快捷键 ▸",
            color = Hud.textTertiary,
            fontSize = 11.sp,
            modifier = Modifier.clickable { help = !help }
        )
        if (help) {
            Text(
                "空格 播放/暂停 · ←/→ 10 ms · Shift+←/→ 100 ms · B A/B · L 分层色 · E 编辑 · [ ] 时间窗起止（不在编辑时：选中规则的起止） · Delete 剪掉（不在编辑时：删除选中规则） · Esc 取消选择 · K 加关键帧 · Shift+K 删掉画面上这一帧的关键帧 · , / . 上一个 / 下一个关键帧 · T 跟踪（编辑时；再按取消） · Ctrl+O 打开 · Ctrl+S 保存 · Ctrl+Z 撤销 · Ctrl+Y / Ctrl+Shift+Z 重做\n" +
                    "时间线：滚轮 缩放 · Shift+滚轮 平移 · 拖轨道 平移 · 拖刻度 / 事件率 定位 · Ctrl+拖 放大到区间 · 双击规则 看这一段 · 双击刻度 全片 · F 全片 · = / − 缩放 · " +
                    "左侧方框 显示 / 隐藏（Alt 仅此） · 滚轮在层名上 或 Alt+滚轮 滚动轨道 · Ctrl+滚轮（触摸板捏合）也是缩放 · 编辑时拖时间窗两端，Shift+拖 画时间窗\n" +
                    "改规则：点轨道上的规则选中它（再点 选下面一条） · 拖它的两端 改起止 · 拖中间 平移 · 吸附到播放头、别的规则和时间窗的边（按住 Alt 不吸附）",
                color = Hud.textDisabled,
                fontSize = 11.sp
            )
        }
    }
}

private fun LayerSet.isAllVisible(): Boolean = baseVisible && layers.all { it.visible }

/**
 * The MLPF verdict cache ([com.example.handyevent.MlpfLogitCache]): offered when a rule needs MLPF verdicts and there
 * is no cache yet (computing them is what keeps a dense recording below real time), its progress while it is built,
 * a short line once it is in use.
 */
@Composable
private fun MlpfCacheRow(session: RecordingSession) {
    val progress = session.mlpfCacheProgress
    val cache = session.mlpfCache
    when {
        progress != null -> Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Text("生成 MLPF 判定缓存 ${(progress * 100).toInt()}%", color = Hud.textSecondary, fontSize = 12.sp, modifier = Modifier.weight(1f))
                HudChip("取消") { session.cancelMlpfCache() }
            }
            LinearProgressIndicator(progress = progress, color = Hud.cyan, backgroundColor = Hud.line, modifier = Modifier.fillMaxWidth())
        }
        cache != null -> Text(
            String.format(Locale.US, "MLPF 判定缓存在用（%,.0f MB）：噪声判定直接读取", cache.sizeBytes / 1e6),
            color = Hud.green,
            fontSize = 12.sp
        )
        session.usesMlpf -> Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text("MLPF 噪声判定逐事件现算，密集录像播不到实时", color = Hud.amber, fontSize = 12.sp, maxLines = 1)
            HudChip(String.format(Locale.US, "生成判定缓存（约 %,.0f MB）", session.mlpfCacheBytes / 1e6)) { session.buildMlpfCache() }
        }
    }
}

/**
 * The phone's edit mode: select a region in the frame (a click takes the cluster with its shape, a drag a box), give
 * it a time window, then cut it (a hidden layer), isolate it (shown alone) or label it (a visible layer).
 */
@Composable
private fun EditSection(session: RecordingSession, ready: Boolean) {
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        HudCaption("编辑", Modifier.weight(1f))
        HudChip(if (session.editMode) "✎ 编辑中" else "✎ 编辑", selected = session.editMode, enabled = ready) { session.toggleEditMode() }
    }
    if (!session.editMode) return
    val box = session.pendingBox
    // With a track selected (right after a tap is committed, or picked on the timeline) the hint says what comes next.
    val target = session.keyTarget
    val hint = if (target != null) {
        String.format(
            Locale.US, "已选中层 %d 的轨迹（%d 帧，到 %.2f s）：往后走几帧点同一个物体，再按「＋关键帧」；或按「跟踪」把整个时间窗补全",
            target.layerId, target.keys.size, target.t1Us / 1e6
        )
    } else {
        "在画面上点选一个集团，或拖动框选一块区域"
    }
    Text(
        session.pendingInfo.ifEmpty { hint },
        color = if (box != null) Hud.textPrimary else Hud.textTertiary,
        fontSize = 12.sp
    )
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
        Text("时间窗", color = Hud.textTertiary, fontSize = 12.sp)
        Text(
            if (session.pendingT0 >= 0) {
                String.format(Locale.US, "%.3f → %.3f s", session.pendingT0 / 1e6, session.pendingT1 / 1e6)
            } else {
                "—"
            },
            style = Hud.monoSmall.copy(color = if (session.pendingT0 >= 0) Hud.cyan else Hud.textDisabled)
        )
    }
    // Lengths on one row, the ends on the next: in one row "到结尾" fell off the side panel.
    Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
        for (len in LayerEdits.WINDOW_LENGTHS_US) {
            val selected = session.pendingT0 >= 0 && session.pendingT1 - session.pendingT0 == len
            HudChip(String.format(Locale.US, "%.1f s", len / 1e6), selected = selected, mono = true) { session.setPendingWindowLength(len) }
        }
    }
    Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
        HudChip("[ 起点") { session.setPendingStartHere() }
        HudChip("终点 ]") { session.setPendingEndHere() }
        HudChip("到结尾") { session.setPendingToEnd() }
    }
    // Two rows: the side panel is about 316 dp wide, and seven chips in one row pushed 跟踪 and 取消 off it.
    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        val can = box != null && session.pendingT0 >= 0
        HudChip("✂ 剪掉", enabled = can, color = Hud.red) { session.commit(LayerEdits.Commit.CUT) }
        HudChip("隔离", enabled = can, color = Hud.amber) { session.commit(LayerEdits.Commit.ISOLATE) }
        HudChip("标注", enabled = can, color = Hud.green) { session.commit(LayerEdits.Commit.LABEL) }
        HudChip("取消", enabled = box != null || session.pendingT0 >= 0) { session.clearPending() }
    }
    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        HudChip("＋关键帧", enabled = box != null && session.keyTarget != null, color = Hud.cyan) { session.addKey() }
        HudChip("－关键帧", enabled = (session.keyTarget?.keys?.size ?: 0) > 1, color = Hud.cyan) { session.removeKey() }
        HudChip(
            if (session.followRunning) "跟踪中…" else "跟踪",
            enabled = session.followRunning || session.keyTarget != null,
            color = Hud.cyan
        ) { session.followSelectedTrack() }
    }
}

@Composable
private fun LayerList(session: RecordingSession, set: LayerSet, counts: Pair<LongArray, Long>, modifier: Modifier) {
    val selected = session.selectedLayerId
    var renaming by remember { mutableStateOf<Int?>(null) }
    val (perLayer, total) = counts
    fun countOf(id: Int): Long = if (id >= 0 && id < perLayer.size) perLayer[id] else 0L
    val listState = rememberLazyListState()
    // A layer picked elsewhere (on the timeline, by a commit) scrolls into view; item 0 is the base row.
    LaunchedEffect(selected) {
        val i = set.layers.indexOfFirst { it.id == selected }
        if (i >= 0) listState.scrollToItem(i + 1)
    }
    LazyColumn(modifier.fillMaxWidth(), state = listState, verticalArrangement = Arrangement.spacedBy(2.dp)) {
        item(key = "base") {
            LayerRow(
                name = "原始（未分层）",
                kind = null,
                color = Hud.textSecondary,
                visible = set.baseVisible,
                ruleCount = null,
                count = countOf(0),
                total = total,
                selected = false,
                onVisible = { session.setBaseVisible(it) },
                onClick = { session.selectLayer(0) }
            )
        }
        items(set.layers, key = { it.id }) { layer ->
            Column {
                if (renaming == layer.id) {
                    RenameField(layer.name, onDone = { name ->
                        renaming = null
                        if (name != null) session.renameLayer(layer.id, name)
                    })
                } else {
                    LayerRow(
                        name = layer.name,
                        kind = layer.kind,
                        color = Color(layer.colorArgb),
                        visible = layer.visible,
                        ruleCount = set.rules.count { it.layerId == layer.id },
                        count = countOf(layer.id),
                        total = total,
                        selected = selected == layer.id,
                        onVisible = { session.setLayerVisible(layer.id, it) },
                        onClick = { session.selectLayer(layer.id) }
                    )
                }
                if (selected == layer.id && renaming != layer.id) {
                    Row(Modifier.padding(start = 36.dp, top = 2.dp, bottom = 4.dp), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        HudChip("仅此") { session.solo(layer.id) }
                        HudChip("重命名") { renaming = layer.id }
                        HudChip("删除", color = Hud.red) { session.deleteLayer(layer.id) }
                    }
                    RuleSummary(set, layer)
                    RuleList(session, set, layer)
                }
            }
        }
    }
}

@Composable
private fun LayerRow(
    name: String,
    kind: LayerKind?,
    color: Color,
    visible: Boolean,
    ruleCount: Int?,
    count: Long,
    total: Long,
    selected: Boolean,
    onVisible: (Boolean) -> Unit,
    onClick: () -> Unit
) {
    val shape = CutCornerShape(topStart = 4.dp, bottomEnd = 4.dp)
    Row(
        Modifier.fillMaxWidth()
            .background(if (selected) Hud.surface3 else Hud.surface2, shape)
            .border(1.dp, if (selected) Hud.cyanDim else Color.Transparent, shape)
            .clickable(onClick = onClick)
            .padding(end = 8.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Checkbox(
            checked = visible,
            onCheckedChange = onVisible,
            colors = CheckboxDefaults.colors(checkedColor = Hud.cyan, uncheckedColor = Hud.textTertiary, checkmarkColor = Hud.surface0)
        )
        Box(Modifier.size(12.dp).background(color, CutCornerShape(topStart = 3.dp, bottomEnd = 3.dp)))
        Spacer(Modifier.width(8.dp))
        Column(Modifier.weight(1f)) {
            Text(name, color = if (visible) Hud.textPrimary else Hud.textTertiary, fontSize = 13.sp, maxLines = 1)
            val meta = listOfNotNull(kind?.let { kindName(it) }, ruleCount?.let { "$it 条规则" }).joinToString(" · ")
            if (meta.isNotEmpty()) Text(meta, color = Hud.textTertiary, fontSize = 11.sp, maxLines = 1)
        }
        Column(horizontalAlignment = Alignment.End) {
            Text(String.format(Locale.US, "%,d", count), style = Hud.monoSmall.copy(color = if (visible) Hud.textSecondary else Hud.textDisabled))
            if (total > 0) {
                Text(String.format(Locale.US, "%.1f%%", count * 100.0 / total), style = Hud.monoSmall.copy(fontSize = 10.sp, color = Hud.textDisabled))
            }
        }
    }
}

@Composable
private fun RenameField(initial: String, onDone: (String?) -> Unit) {
    var text by remember { mutableStateOf(initial) }
    val focus = remember { FocusRequester() }
    BasicTextField(
        value = text,
        onValueChange = { text = it },
        singleLine = true,
        textStyle = TextStyle(color = Hud.textPrimary, fontSize = 13.sp),
        cursorBrush = SolidColor(Hud.cyan),
        keyboardActions = KeyboardActions(onDone = { onDone(text) }),
        modifier = Modifier.fillMaxWidth().border(1.dp, Hud.cyan).padding(8.dp)
            .focusRequester(focus)
            .onFocusChanged { UiFlags.textInput = it.isFocused }
            .onPreviewKeyEvent { e ->
                when {
                    e.type == KeyEventType.KeyDown && e.key == Key.Enter -> { onDone(text); true }
                    e.type == KeyEventType.KeyDown && e.key == Key.Escape -> { onDone(null); true }
                    else -> false
                }
            }
    )
    LaunchedEffect(Unit) { focus.requestFocus() }
    DisposableEffect(Unit) { onDispose { UiFlags.textInput = false } }
    Row(Modifier.padding(top = 2.dp, bottom = 4.dp), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        HudChip("确定") { onDone(text) }
        HudChip("取消") { onDone(null) }
    }
}

/** The rules of a layer in one or two lines: kind and time span (relative seconds). */
@Composable
private fun RuleSummary(set: LayerSet, layer: EventLayer) {
    val rules = set.rulesForLayer(layer.id)
    if (rules.isEmpty()) return
    val byKind = rules.groupBy { ruleKindName(it) }.entries.joinToString(" · ") { (k, v) -> "$k ×${v.size}" }
    val t0 = rules.minOf { it.t0Us }
    val t1 = rules.maxOf { it.t1Us }
    Text(
        "$byKind · ${spanText(t0, t1)}",
        color = Hud.textTertiary,
        fontSize = 11.sp,
        modifier = Modifier.padding(start = 36.dp, bottom = 6.dp)
    )
}

/** At most this many rules of a layer are listed; the rest are picked on the timeline. */
private const val MAX_RULE_ROWS = 6

/**
 * The selected layer's rules, one row each (kind, id, span); a click picks one (and shows it on the timeline), and the
 * picked one gets its commands: start or end at the frame on screen, disable, delete. Dragging its block's edges or
 * body on the timeline changes the span too.
 */
@Composable
private fun RuleList(session: RecordingSession, set: LayerSet, layer: EventLayer) {
    val rules = set.rulesForLayer(layer.id)
    if (rules.isEmpty()) return
    val picked = session.selectedRuleId
    val first = rules.take(MAX_RULE_ROWS)
    val shown = if (rules.size <= MAX_RULE_ROWS || first.any { it.id == picked }) first else {
        first.take(MAX_RULE_ROWS - 1) + rules.filter { it.id == picked }
    }
    Column(Modifier.padding(start = 36.dp, bottom = 6.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
        for (rule in shown) {
            val isPicked = rule.id == picked
            Text(
                "#${rule.id} ${ruleShortLabel(rule)} · ${ruleSpanText(rule, session.durationUs)}" + if (!rule.enabled) "（停用）" else "",
                style = Hud.monoSmall.copy(color = when {
                    !rule.enabled -> Hud.textDisabled
                    isPicked -> Hud.textPrimary
                    else -> Hud.textSecondary
                }),
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.fillMaxWidth()
                    .background(if (isPicked) Hud.surface3 else Color.Transparent)
                    .border(1.dp, if (isPicked) Hud.cyanDim else Color.Transparent)
                    .clickable { session.selectRule(if (isPicked) 0 else rule.id, reveal = true) }
                    .padding(horizontal = 6.dp, vertical = 3.dp)
            )
            if (isPicked) {
                Row(Modifier.padding(top = 2.dp, bottom = 2.dp), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    HudChip("[ 起点") { session.setRuleStartHere() }
                    HudChip("终点 ]") { session.setRuleEndHere() }
                    HudChip(if (rule.enabled) "停用" else "启用") { session.setRuleEnabled(rule.id, !rule.enabled) }
                    HudChip("删除", color = Hud.red) { session.deleteRule(rule.id) }
                }
                Text(
                    if (LayerEdits.canMove(rule, session.durationUs)) "在时间线上拖两端改起止，拖中间平移；[ ] 设到当前画面" else "在时间线上拖两端改起止；[ ] 设到当前画面。" + retimeLimit(rule),
                    color = Hud.textDisabled,
                    fontSize = 11.sp
                )
            }
        }
        if (rules.size > shown.size) {
            Text("另有 ${rules.size - shown.size} 条，在时间线上点选", color = Hud.textDisabled, fontSize = 11.sp, modifier = Modifier.padding(start = 6.dp))
        }
    }
}

private fun spanText(t0: Long, t1: Long): String {
    fun s(t: Long) = when {
        t <= Long.MIN_VALUE / 4 -> "开始"
        t >= Long.MAX_VALUE / 4 -> "结束"
        else -> String.format(Locale.US, "%.2f s", t / 1e6)
    }
    return "${s(t0)} – ${s(t1)}"
}

fun kindName(kind: LayerKind): String = when (kind) {
    LayerKind.MANUAL -> "手动"
    LayerKind.NOISE -> "噪声"
    LayerKind.HOT_PIXEL -> "热像素"
    LayerKind.FLICKER -> "闪烁"
    LayerKind.MOTION -> "运动"
    LayerKind.BACKGROUND -> "背景"
}

fun ruleKindName(rule: LayerRule): String = when (rule) {
    is LayerRule.BoxTime -> "框×时间"
    is LayerRule.PixelSet -> "像素集"
    is LayerRule.Track -> "轨迹"
    is LayerRule.Noise -> "噪声（${rule.model}）"
    is LayerRule.MotionField -> "运动场"
}

// ── Transport and timeline ────────────────────────────────────────────────

@Composable
private fun TransportBar(session: RecordingSession) {
    val ready = session.index != null
    val timeline = session.timeline
    Row(
        Modifier.fillMaxWidth().background(Hud.surface1).padding(start = 12.dp, end = 12.dp, top = 6.dp, bottom = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        HudChip("−100", enabled = ready && !session.isPlaying, mono = true) { session.step(-RecordingSession.LONG_STEP_US) }
        HudChip("−10", enabled = ready && !session.isPlaying, mono = true) { session.step(-RecordingSession.STEP_US) }
        HudChip(if (session.isPlaying) "❚❚ 暂停" else "▶ 播放", selected = session.isPlaying, enabled = ready) { session.togglePlay() }
        HudChip("+10", enabled = ready && !session.isPlaying, mono = true) { session.step(RecordingSession.STEP_US) }
        HudChip("+100", enabled = ready && !session.isPlaying, mono = true) { session.step(RecordingSession.LONG_STEP_US) }
        Text("ms", color = Hud.textTertiary, fontSize = 12.sp)
        Spacer(Modifier.width(12.dp))
        TimeReadout(session)
        Spacer(Modifier.weight(1f))
        Text("缩放", color = Hud.textTertiary, fontSize = 12.sp)
        HudChip("−", enabled = ready && !timeline.viewport.isWhole, mono = true) { session.zoomTimeline(1 / ZOOM_STEP) }
        HudChip("+", enabled = ready, mono = true) { session.zoomTimeline(ZOOM_STEP) }
        HudChip("全片", enabled = ready && !timeline.viewport.isWhole) { timeline.fit() }
        HudChip("跟随", selected = timeline.follow, enabled = ready) { timeline.follow = !timeline.follow }
        Spacer(Modifier.width(12.dp))
        Text("速度", color = Hud.textTertiary, fontSize = 12.sp)
        for (s in RecordingSession.SPEEDS) {
            HudChip(speedText(s), selected = session.speed == s, enabled = ready, mono = true) { session.changeSpeed(s) }
        }
    }
}

/** The +/− chips and keys zoom by this factor, about the playhead. */
const val ZOOM_STEP = 1.5

/** Its own scope: the position changes ten times a second while playing, and only this text needs it. */
@Composable
private fun TimeReadout(session: RecordingSession) {
    Text(
        String.format(Locale.US, "%9.3f / %.3f s", session.positionRelUs / 1e6, session.durationUs / 1e6),
        style = Hud.monoSmall.copy(color = Hud.textPrimary, fontSize = 13.sp)
    )
}

private fun speedText(s: Float): String = if (s < 1f) "${s}×" else "${s.toInt()}×"

@Composable
private fun StatusLine(session: RecordingSession) {
    var stats by remember { mutableStateOf("") }
    LaunchedEffect(session.presenter) {
        while (true) {
            val s = session.layerStats
            stats = if (s == null || s.input == 0L) "" else String.format(
                Locale.US, "本段 输入 %,d · 保留 %,d · 去掉 %,d（%.1f%%）", s.input, s.kept, s.removed, s.removed * 100.0 / s.input
            )
            delay(250)
        }
    }
    Row(
        Modifier.fillMaxWidth().background(Hud.surface0).padding(horizontal = 12.dp, vertical = 5.dp),
        horizontalArrangement = Arrangement.spacedBy(16.dp)
    ) {
        Text(session.notice, color = Hud.textSecondary, fontSize = 12.sp, maxLines = 1, modifier = Modifier.weight(1f))
        if (stats.isNotEmpty()) Text(stats, style = Hud.monoSmall.copy(fontSize = 11.sp, color = Hud.textTertiary), maxLines = 1)
    }
}
