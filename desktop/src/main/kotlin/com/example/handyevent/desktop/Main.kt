package com.example.handyevent.desktop

import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.input.key.Key
import androidx.compose.ui.input.key.KeyEvent
import androidx.compose.ui.input.key.KeyEventType
import androidx.compose.ui.input.key.isCtrlPressed
import androidx.compose.ui.input.key.isShiftPressed
import androidx.compose.ui.input.key.key
import androidx.compose.ui.input.key.type
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Window
import androidx.compose.ui.window.application
import androidx.compose.ui.window.rememberWindowState
import java.awt.FileDialog
import java.awt.Frame
import java.awt.datatransfer.DataFlavor
import java.awt.dnd.DnDConstants
import java.awt.dnd.DropTarget
import java.awt.dnd.DropTargetDropEvent
import java.io.File
import javax.swing.JOptionPane
import kotlin.system.exitProcess

/** Set while a text field has the focus, so typing there does not trigger the single-key shortcuts. */
object UiFlags {
    @Volatile var textInput: Boolean = false
}

/**
 * `desktop [<evt3.raw>]` opens the window (with that recording); `desktop snapshot ...` renders frames or the whole
 * window to PNG without showing anything ([Snapshot]).
 */
fun main(args: Array<String>) {
    if (args.firstOrNull() == "snapshot") {
        exitProcess(Snapshot.main(args.drop(1)))
    }
    if (args.firstOrNull() == "--smoke") {
        smoke(args.drop(1))
        return
    }
    val initial = args.firstOrNull()?.let { File(it) }?.takeIf { it.isFile }
    val session = RecordingSession()
    application {
        val state = rememberWindowState(width = 1560.dp, height = 980.dp)
        var lastDir by remember { mutableStateOf(initial?.absoluteFile?.parentFile) }
        Window(
            onCloseRequest = {
                if (confirmDiscard(null, session)) {
                    session.close()
                    exitApplication()
                }
            },
            title = "HandyEvent 数据处理" + (session.raw?.let { " — ${it.name}" } ?: "") + if (session.dirty) " ●" else "",
            state = state,
            onPreviewKeyEvent = { e -> handleKey(e, session) }
        ) {
            val actions = remember {
                AppActions(
                    openRaw = {
                        val file = chooseFile(window, "打开 EVT3 RAW", FileDialog.LOAD, lastDir, "*.raw")
                        if (file != null && confirmDiscard(window, session)) {
                            lastDir = file.absoluteFile.parentFile
                            session.open(file)
                        }
                    },
                    openSidecar = {
                        val dir = session.sidecarFile?.parentFile ?: session.raw?.absoluteFile?.parentFile ?: lastDir
                        chooseFile(window, "打开图层文件（layers.json）", FileDialog.LOAD, dir, "*.json")?.let { session.openSidecar(it) }
                    },
                    saveAs = {
                        val target = session.saveTarget
                        chooseFile(window, "图层另存为", FileDialog.SAVE, target?.parentFile, target?.name)?.let { session.saveAs(it) }
                    }
                )
            }
            currentActions = actions
            LaunchedEffect(Unit) {
                initial?.let { session.open(it) }
                window.dropTarget = object : DropTarget() {
                    @Synchronized
                    override fun drop(event: DropTargetDropEvent) {
                        event.acceptDrop(DnDConstants.ACTION_COPY)
                        val file = (event.transferable.getTransferData(DataFlavor.javaFileListFlavor) as? List<*>)
                            ?.filterIsInstance<File>()?.firstOrNull()
                        event.dropComplete(file != null)
                        if (file == null) return
                        when {
                            file.name.endsWith(".json", ignoreCase = true) -> session.openSidecar(file)
                            confirmDiscard(window, session) -> {
                                lastDir = file.absoluteFile.parentFile
                                session.open(file)
                            }
                        }
                    }
                }
            }
            App(session, actions)
        }
    }
}

/** The window's actions, for the keyboard shortcuts that open dialogs. */
private var currentActions: AppActions? = null

private fun handleKey(e: KeyEvent, session: RecordingSession): Boolean {
    if (e.type != KeyEventType.KeyDown) return false
    if (UiFlags.textInput && !e.isCtrlPressed) return false
    // In a text field, Ctrl+Z / Ctrl+Y are the field's own undo and redo, not the layer set's.
    if (UiFlags.textInput && (e.key == Key.Z || e.key == Key.Y)) return false
    val step = if (e.isShiftPressed) RecordingSession.LONG_STEP_US else RecordingSession.STEP_US
    when {
        e.isCtrlPressed && e.key == Key.O -> currentActions?.openRaw?.invoke()
        e.isCtrlPressed && e.key == Key.S -> if (e.isShiftPressed) currentActions?.saveAs?.invoke() else session.save()
        e.isCtrlPressed && e.key == Key.Z -> if (e.isShiftPressed) session.redo() else session.undo()
        e.isCtrlPressed && e.key == Key.Y -> session.redo()
        e.isCtrlPressed -> return false
        e.key == Key.Spacebar -> session.togglePlay()
        e.key == Key.DirectionLeft -> session.step(-step)
        e.key == Key.DirectionRight -> session.step(step)
        e.key == Key.MoveHome -> session.seekRel(0L)
        e.key == Key.MoveEnd -> session.seekRel(session.durationUs)
        e.key == Key.B -> session.toggleAb()
        e.key == Key.L -> session.toggleColorByLayer()
        e.key == Key.E -> session.toggleEditMode()
        e.key == Key.Escape -> when {
            session.pendingBox != null || session.pendingT0 >= 0 -> session.clearPending()
            session.editMode -> session.toggleEditMode()
            session.selectedRuleId != 0 -> session.selectRule(0)
            else -> return false
        }
        // Delete cuts the selection in edit mode, else deletes the rule picked on the timeline; [ ] set the edit
        // window's start and end in edit mode, else the picked rule's.
        e.key == Key.Delete -> when {
            session.editMode && (session.pendingBox != null || session.selectedRule == null) -> session.commit(com.example.handyevent.LayerEdits.Commit.CUT)
            session.selectedRule != null -> session.deleteRule(session.selectedRuleId)
            else -> return false
        }
        e.key == Key.LeftBracket -> when {
            session.editMode -> session.setPendingStartHere()
            session.selectedRule != null -> session.setRuleStartHere()
            else -> return false
        }
        e.key == Key.RightBracket -> when {
            session.editMode -> session.setPendingEndHere()
            session.selectedRule != null -> session.setRuleEndHere()
            else -> return false
        }
        // Keyframes: K adds the selection to the selected track, T follows the selected track (as the two chips do).
        e.key == Key.K -> when {
            e.isShiftPressed && session.editMode && (session.keyTarget?.keys?.size ?: 0) > 1 -> session.removeKey()
            !e.isShiftPressed && session.editMode && session.pendingBox != null && session.keyTarget != null -> session.addKey()
            else -> return false
        }
        // , and . step through the selected track's keyframes.
        e.key == Key.Comma -> if (session.keyTarget != null) session.seekToKey(-1) else return false
        e.key == Key.Period -> if (session.keyTarget != null) session.seekToKey(1) else return false
        e.key == Key.T -> if (session.followRunning || (session.editMode && session.keyTarget != null)) session.followSelectedTrack() else return false
        // The timeline: F shows the whole recording, = and − zoom about the playhead.
        e.key == Key.F -> session.timeline.fit()
        e.key == Key.Equals || e.key == Key.Plus || e.key == Key.NumPadAdd -> session.zoomTimeline(ZOOM_STEP)
        e.key == Key.Minus || e.key == Key.NumPadSubtract -> session.zoomTimeline(1 / ZOOM_STEP)
        else -> return false
    }
    return true
}

/** The platform's file dialog; [nameOrFilter] is a file name, or a pattern such as `*.raw` that Windows uses as filter. */
private fun chooseFile(parent: Frame, title: String, mode: Int, dir: File?, nameOrFilter: String?): File? {
    val dialog = FileDialog(parent, title, mode)
    dir?.takeIf { it.isDirectory }?.let { dialog.directory = it.absolutePath }
    nameOrFilter?.let { dialog.file = it }
    dialog.isVisible = true
    val name = dialog.file ?: return null
    return File(dialog.directory, name)
}

/** True when it is fine to drop the current layer set: nothing unsaved, saved now, or the user discards it. */
private fun confirmDiscard(parent: Frame?, session: RecordingSession): Boolean {
    if (!session.dirty) return true
    val options = arrayOf("保存", "不保存", "取消")
    val answer = JOptionPane.showOptionDialog(
        parent,
        "图层有未保存的修改。先保存到 ${session.saveTarget?.name ?: "图层文件"} 吗？",
        "HandyEvent",
        JOptionPane.YES_NO_CANCEL_OPTION,
        JOptionPane.WARNING_MESSAGE,
        null,
        options,
        options[0]
    )
    return when (answer) {
        0 -> session.save()
        1 -> true
        else -> false
    }
}

/**
 * `desktop --smoke <seconds> <evt3.raw> [<layers.json>] [<speed>] [<timeline span s>]`: the real window (without taking the focus), the
 * recording opened, played for that long, then the frame and real-time numbers printed and the window closed. Checks
 * the on-screen path that the off-screen snapshot cannot: the window, the display refresh, the paced playback.
 */
private fun smoke(args: List<String>) {
    val seconds = args.getOrNull(0)?.toLongOrNull() ?: error("--smoke <seconds> <raw> [<sidecar>] [<speed>]")
    val raw = File(args.getOrNull(1) ?: error("--smoke needs a RAW"))
    val sidecar = args.getOrNull(2)?.takeIf { it != "-" }?.let { File(it) }
    val speed = args.getOrNull(3)?.toFloatOrNull() ?: 1f
    val session = RecordingSession()
    application {
        Window(
            onCloseRequest = ::exitApplication,
            title = "HandyEvent smoke — ${raw.name}",
            state = rememberWindowState(width = 1560.dp, height = 980.dp),
            focusable = false
        ) {
            LaunchedEffect(Unit) {
                session.open(raw)
                while (session.index == null || session.layerSet == null) kotlinx.coroutines.delay(50)
                if (sidecar != null) {
                    session.openSidecar(sidecar)
                    while (session.sidecarFile?.absoluteFile != sidecar.absoluteFile) kotlinx.coroutines.delay(50)
                }
                session.changeSpeed(speed)
                // The timeline's data first (they wait while playing anyway): the steady state is what is measured.
                val dataBy = System.nanoTime() + 120_000_000_000L
                while (System.nanoTime() < dataBy) {
                    val stats = session.stats
                    val set = session.layerSet
                    val censusDone = stats.censusWaiting != null || stats.censusError != null ||
                        (set != null && stats.census?.let { it.complete && it.countsFor(set) } == true)
                    if (stats.histogram != null && censusDone) break
                    kotlinx.coroutines.delay(50)
                }
                val startRel = session.positionRelUs
                // Optionally a zoomed timeline (seconds on show), which pages after the playhead while it plays.
                args.getOrNull(4)?.toDoubleOrNull()?.let { span ->
                    session.timeline.viewport = TimelineViewport.of(session.durationUs, startRel.toDouble(), span * 1e6)
                }
                FrameStats.reset()
                TimelineDrawStats.reset()
                val t0 = System.nanoTime()
                session.togglePlay()
                kotlinx.coroutines.delay(seconds * 1000)
                val wallS = (System.nanoTime() - t0) / 1e9
                val advancedS = (session.positionRelUs - startRel) / 1e6
                val stats = session.layerStats
                if (session.isPlaying) session.togglePlay()
                println(
                    String.format(
                        java.util.Locale.US,
                        "smoke %s, sidecar %s, MLPF cache %s, speed %.2fx: %.1f s wall, recording advanced %.3f s (%.2fx real time, %.2fx the asked speed); " +
                            "%d display refreshes (%.1f/s), %d frames drawn (%.1f/s), draw mean %.2f ms max %.2f ms; segment input %,d kept %,d",
                        raw.name, sidecar?.name ?: "none", session.mlpfCache?.file?.name ?: "none", speed, wallS, advancedS,
                        advancedS / wallS, advancedS / wallS / speed,
                        FrameStats.refreshes, FrameStats.refreshes / wallS, FrameStats.drawn, FrameStats.drawn / wallS,
                        if (FrameStats.drawn > 0) FrameStats.drawNsTotal / 1e6 / FrameStats.drawn else 0.0, FrameStats.drawNsMax / 1e6,
                        stats?.input ?: 0L, stats?.kept ?: 0L
                    )
                )
                println(
                    String.format(
                        java.util.Locale.US,
                        "timeline: %d static draws (%d rebuilds), %d overlay draws; census %s",
                        TimelineDrawStats.staticDraws, TimelineDrawStats.staticBuilds, TimelineDrawStats.overlayDraws,
                        session.stats.census?.let { if (it.complete) "complete" else "partial" } ?: session.stats.censusWaiting ?: "none"
                    )
                )
                session.close()
                exitApplication()
            }
            App(session, AppActions(openRaw = {}, openSidecar = {}, saveAs = {}))
        }
    }
}
