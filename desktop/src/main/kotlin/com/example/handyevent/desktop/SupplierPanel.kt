package com.example.handyevent.desktop

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CutCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.delay
import java.util.Locale

/**
 * The supplier tab: the run on show at the top (its output as it comes, then replace or merge its result), the
 * suppliers built into the core (noise rule, automatic layering, IMU motion field) and the Python suppliers that
 * `tools/suppliers.json` lists, each with its parameters.
 */
@Composable
fun SupplierPanel(session: RecordingSession, modifier: Modifier = Modifier) {
    LaunchedEffect(Unit) { session.probePython() }
    val ready = session.index != null && session.layerSet != null
    val raw = session.raw
    LazyColumn(modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        session.supplierRun?.let { run -> item(key = "run") { RunBox(session, run) } }
        item(key = "core-caption") { HudCaption("核心供应商（本进程，与手机同一份代码）") }
        item(key = "noise") { NoiseCard(session, ready) }
        item(key = "auto") {
            SupplierCard("自动分层", "热像素、闪烁区、带像素形状的轨迹、MLPF 噪声层：手机「自动分层」同一套分析，两遍扫全录像；结果替换之前的自动层。") {
                HudChip(if (session.autoRunning) "取消" else "运行", selected = session.autoRunning, enabled = ready) { session.runAutoLayering() }
            }
        }
        if (session.imuAvailable) {
            item(key = "imu") {
                SupplierCard("IMU 运动场", "录像目录里的 imu.bin：陀螺按窗均值 × 焦距 → 背景运动场规则，放在所有规则下面（焦距 950 px、轴 gy / −gx 未标定）。") {
                    HudChip("加入", enabled = ready) { session.addImuMotionField() }
                }
            }
        }
        item(key = "py-caption") { HudCaption("Python 供应商（tools/${SupplierManifest.FILE_NAME}）") }
        session.supplierManifestProblem?.let { problem -> item(key = "py-problem") { Text(problem, color = Hud.red, fontSize = 12.sp) } }
        val specs = session.supplierSpecs.filter { raw == null || it.appliesTo(raw) }
        if (specs.isEmpty() && session.supplierManifestProblem == null) {
            item(key = "py-none") { Text("清单里没有适用于这份录像的供应商", color = Hud.textDisabled, fontSize = 12.sp) }
        }
        items(specs, key = { "py-" + it.id }) { spec -> PythonSupplierCard(session, spec, ready) }
        item(key = "footer") {
            Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text("Python：" + (session.pythonInfo ?: SupplierManifest.python()), style = Hud.monoSmall.copy(fontSize = 11.sp, color = Hud.textTertiary))
                Text(
                    "每次运行一个目录：" + (raw?.let { SupplierJob.suppliersDir(it).name } ?: "<录像名>_suppliers") + "/<供应商>-<时间>/（in、out、run.log）",
                    color = Hud.textDisabled,
                    fontSize = 11.sp
                )
            }
        }
    }
}

/** A supplier's card: title, what it does, and its controls. */
@Composable
private fun SupplierCard(title: String, description: String, badge: String? = null, content: @Composable ColumnScope.() -> Unit) {
    val shape = CutCornerShape(topStart = 6.dp, bottomEnd = 6.dp)
    Column(
        Modifier.fillMaxWidth().background(Hud.surface2, shape).border(1.dp, Hud.line, shape).padding(10.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(title, color = Hud.textPrimary, fontSize = 13.sp, fontWeight = FontWeight.Bold, modifier = Modifier.weight(1f))
            badge?.let { Text(it, style = Hud.monoSmall.copy(fontSize = 10.sp, color = Hud.textTertiary)) }
        }
        if (description.isNotEmpty()) Text(description, color = Hud.textTertiary, fontSize = 11.sp)
        content()
    }
}

/** A label and a row of choice chips. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun <T> ChoiceRow(label: String, options: List<T>, selected: T, text: (T) -> String = { it.toString() }, enabled: Boolean = true, onPick: (T) -> Unit) {
    Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
        Text(label, color = Hud.textTertiary, fontSize = 11.sp)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(4.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            for (o in options) HudChip(text(o), selected = o == selected, enabled = enabled, mono = true) { onPick(o) }
        }
    }
}

/** A one-line text field that keeps the single-key shortcuts away while it has the focus. */
@Composable
private fun SmallField(value: String, onChange: (String) -> Unit, valid: Boolean, modifier: Modifier = Modifier) {
    BasicTextField(
        value = value,
        onValueChange = onChange,
        singleLine = true,
        textStyle = TextStyle(color = Hud.textPrimary, fontSize = 12.sp, fontFamily = Hud.mono),
        cursorBrush = SolidColor(Hud.cyan),
        modifier = modifier
            .border(1.dp, if (valid) Hud.line else Hud.red)
            .background(Hud.surface1)
            .padding(horizontal = 6.dp, vertical = 4.dp)
            .onFocusChanged { UiFlags.textInput = it.isFocused }
    )
    DisposableEffect(Unit) { onDispose { UiFlags.textInput = false } }
}

/** The noise rule: BAF or the MLPF verdict, at the strengths the preprocessing sweep uses. */
@Composable
private fun NoiseCard(session: RecordingSession, ready: Boolean) {
    var baf by remember { mutableStateOf(true) }
    var radius by remember { mutableStateOf(1) }
    var dt by remember { mutableStateOf(8) }
    var support by remember { mutableStateOf(1) }
    var logit by remember { mutableStateOf(0) }
    var hidden by remember { mutableStateOf(false) }
    SupplierCard(
        "噪声规则",
        "BAF：邻域里在最近 dt 个刻（1 刻 = 1,024 µs）内放过事件的邻居少于支持数，就判成噪声；MLPF：手机的 7×7 去噪网络，logit 阈值越高去得越多。"
    ) {
        ChoiceRow("模型", listOf(true, false), baf, { if (it) "BAF" else "MLPF" }) { baf = it }
        if (baf) {
            ChoiceRow("半径", listOf(1, 2, 3), radius) { radius = it }
            ChoiceRow("dt（刻）", listOf(1, 2, 4, 8, 16, 32, 64), dt) { dt = it }
            ChoiceRow("支持数", listOf(1, 2, 3, 4, 6, 8), support) { support = it }
        } else {
            ChoiceRow("logit 阈值（/128）", listOf(-128, -64, -32, 0, 32, 64, 128), logit) { logit = it }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            HudChip(if (hidden) "◼ 加入后隐藏（去噪）" else "◻ 加入后隐藏（去噪）", selected = hidden) { hidden = !hidden }
            HudChip("加入", enabled = ready) { session.addNoiseRule(baf, radius, dt, support, logit, hidden) }
        }
    }
}

/** A Python supplier: its parameters from the manifest, the segment, and the run button. */
@Composable
private fun PythonSupplierCard(session: RecordingSession, spec: SupplierManifest.Spec, ready: Boolean) {
    val values = remember(spec) { mutableStateMapOf<String, String>().apply { spec.params.forEach { put(it.name, it.default) } } }
    var segmentKind by remember(spec) { mutableStateOf("whole") }
    var fromHereS by remember(spec) { mutableStateOf("2") }
    val running = session.supplierRun?.status == SupplierRun.Status.RUNNING
    val badge = (if (spec.output == SupplierManifest.Output.FULL) "整套" else "增补") +
        (if (spec.replaces.isNotEmpty()) " · 替换 ${spec.replaces.joinToString("/")} 层" else "")
    SupplierCard(spec.name, spec.description, badge) {
        for (p in spec.params) {
            val value = values[p.name] ?: p.default
            when (p.type) {
                SupplierManifest.Param.Type.FLAG ->
                    HudChip((if (value == "true") "◼ " else "◻ ") + p.label, selected = value == "true") {
                        values[p.name] = if (value == "true") "false" else "true"
                    }
                SupplierManifest.Param.Type.CHOICE -> ChoiceRow(p.label, p.choices, value) { values[p.name] = it }
                else -> Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text(p.label, color = Hud.textTertiary, fontSize = 11.sp, modifier = Modifier.weight(1f))
                    SmallField(value, { values[p.name] = it.trim() }, p.problem(value) == null, Modifier.width(90.dp))
                }
            }
            if (p.help.isNotEmpty() && p.type != SupplierManifest.Param.Type.FLAG) Text(p.help, color = Hud.textDisabled, fontSize = 10.sp)
        }
        var segment: SupplierSegment? = null
        if (spec.input == SupplierManifest.Input.SEGMENT) {
            val seconds = fromHereS.toDoubleOrNull()
            segment = when (segmentKind) {
                "pending" -> session.segmentPending(spec.windowUs)
                "here" -> seconds?.let { session.segmentFromHere(it, spec.windowUs) }
                else -> session.segmentWhole(spec.windowUs)
            }
            ChoiceRow(
                "片段（每窗 ${spec.windowUs / 1000} ms）",
                listOf("whole", "pending", "here"),
                segmentKind,
                { mapOf("whole" to "整段", "pending" to "选区时间窗", "here" to "从当前帧起")[it]!! }
            ) { segmentKind = it }
            if (segmentKind == "here") {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("秒数", color = Hud.textTertiary, fontSize = 11.sp, modifier = Modifier.weight(1f))
                    SmallField(fromHereS, { fromHereS = it.trim() }, seconds != null && seconds > 0, Modifier.width(90.dp))
                }
            }
            Text(
                segment?.let {
                    val base = session.index?.firstEventUs ?: 0L
                    String.format(Locale.US, "%.3f – %.3f s，%d 窗", (it.startUs - base) / 1e6, (it.endUs - base) / 1e6, it.windows)
                } ?: if (segmentKind == "pending") "先在编辑模式里选一个区域，它的时间窗就是片段" else "片段不足一窗",
                style = Hud.monoSmall.copy(fontSize = 11.sp, color = if (segment != null) Hud.cyan else Hud.textDisabled)
            )
        }
        val problems = spec.params.mapNotNull { it.problem(values[it.name] ?: it.default) }
        if (problems.isNotEmpty()) Text(problems.joinToString("；"), color = Hud.red, fontSize = 11.sp)
        val canRun = ready && !running && problems.isEmpty() && (spec.input == SupplierManifest.Input.NONE || segment != null)
        val chosen = segment
        HudChip("运行", enabled = canRun) { session.startSupplier(spec, values.toMap(), chosen) }
    }
}

/** The run on show: status, the last lines of its output, and what to do with its result. */
@Composable
private fun RunBox(session: RecordingSession, run: SupplierRun) {
    var now by remember { mutableStateOf(System.currentTimeMillis()) }
    LaunchedEffect(run, run.status) {
        while (run.status == SupplierRun.Status.RUNNING) {
            now = System.currentTimeMillis()
            delay(500)
        }
    }
    val end = if (run.status == SupplierRun.Status.RUNNING) now else run.endedAtMs
    val statusText = when (run.status) {
        SupplierRun.Status.RUNNING -> "运行中"
        SupplierRun.Status.DONE -> "完成"
        SupplierRun.Status.FAILED -> "失败"
        SupplierRun.Status.CANCELLED -> "已取消"
    }
    val statusColor = when (run.status) {
        SupplierRun.Status.RUNNING -> Hud.cyan
        SupplierRun.Status.DONE -> Hud.green
        SupplierRun.Status.FAILED -> Hud.red
        SupplierRun.Status.CANCELLED -> Hud.amber
    }
    val shape = CutCornerShape(topStart = 6.dp, bottomEnd = 6.dp)
    Column(
        Modifier.fillMaxWidth().background(Hud.surface3, shape).border(1.dp, statusColor.copy(alpha = 0.6f), shape).padding(10.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(run.title, color = Hud.textPrimary, fontSize = 13.sp, fontWeight = FontWeight.Bold, modifier = Modifier.weight(1f))
            Text(
                String.format(Locale.US, "%s · %.0f s", statusText, (end - run.startedAtMs).coerceAtLeast(0L) / 1000.0),
                style = Hud.monoSmall.copy(color = statusColor)
            )
        }
        if (run.message.isNotEmpty()) Text(run.message, color = Hud.textSecondary, fontSize = 12.sp)
        val tail = run.log.takeLast(10)
        if (tail.isNotEmpty()) {
            Column(Modifier.fillMaxWidth().background(Color(0xFF05080F)).padding(6.dp)) {
                for (line in tail) {
                    Text(line, style = Hud.monoSmall.copy(fontSize = 10.sp, color = Hud.textTertiary), maxLines = 1)
                }
            }
        }
        when (run.status) {
            SupplierRun.Status.RUNNING -> HudChip("取消", color = Hud.amber) { session.cancelSupplier() }
            SupplierRun.Status.DONE -> {
                val full = run.job.spec.output == SupplierManifest.Output.FULL
                if (full && session.layerSet != run.startSet && run.applied == null) {
                    Text("运行期间图层改过：替换会丢掉这些修改，合并不会。", color = Hud.amber, fontSize = 11.sp)
                }
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    HudChip("替换为结果", selected = full && run.applied == null) { session.applySupplierResult(replace = true) }
                    HudChip("合并到当前", selected = !full && run.applied == null) { session.applySupplierResult(replace = false) }
                    HudChip("关闭") { session.dismissSupplierRun() }
                }
                run.applied?.let { Text("$it（可撤销）", color = Hud.green, fontSize = 11.sp) }
            }
            else -> HudChip("关闭") { session.dismissSupplierRun() }
        }
        run.report?.let { report ->
            Text("供应商的报告", color = Hud.textTertiary, fontSize = 11.sp)
            Column(Modifier.fillMaxWidth().background(Color(0xFF05080F)).padding(6.dp)) {
                for (line in report.lines().filter { it.isNotBlank() }.take(14)) {
                    Text(line, style = Hud.monoSmall.copy(fontSize = 10.sp, color = Hud.textSecondary), maxLines = 2)
                }
            }
        }
        Text(run.job.runDir.path, style = Hud.monoSmall.copy(fontSize = 10.sp, color = Hud.textDisabled), maxLines = 2)
    }
}
