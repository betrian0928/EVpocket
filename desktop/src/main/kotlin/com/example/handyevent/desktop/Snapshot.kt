package com.example.handyevent.desktop

import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.ImageComposeScene
import androidx.compose.ui.unit.Density
import com.example.handyevent.EvLayersCli
import com.example.handyevent.Evt3TimeIndex
import com.example.handyevent.LayerEdits
import com.example.handyevent.LayerPalette
import com.example.handyevent.LayerRule
import com.example.handyevent.LayerSet
import com.example.handyevent.MlpfLogitCache
import com.example.handyevent.PlaybackEngine
import org.jetbrains.skia.EncodedImageFormat
import java.awt.EventQueue
import java.awt.image.BufferedImage
import java.io.File
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import javax.imageio.ImageIO

/**
 * Headless rendering for scripts and checks. `snapshot` draws the frame the window shows at a time — same engine, same
 * assignment pass, same presenter — into a PNG, and with `--ui` also the whole window (Compose rendered off screen).
 */
object Snapshot {
    private val USAGE = """
        |usage: desktop snapshot --raw <evt3.raw> --out <frame.png> [--at <s>] [--sidecar <layers.json>|none]
        |                        [--window-ms <n>] [--mode accumulation|surface] [--by-layer] [--view a|b]
        |                        [--ui <window.png>] [--ui-size WxH] [--tab layers|suppliers] [--timeline <s0>:<s1>]
        |                        [--edit] [--select X,Y | --marquee X0,Y0,X1,Y1] [--window-len <s> | --window <s0>:<s1>] [--commit cut|isolate|label|key]
        |                        [--key-rule <id>] [--follow-rule <id>] [--save-sidecar <layers.json>]
        |                        [--supplier <id> [--param name=value]... [--supplier-segment whole|window|here:<s>|range:<s0>:<s1>] [--apply replace|merge]]
        |                        [--rule <id> [--rule-start <s>] [--rule-end <s>]]
        |
        |--at       time after the first event, seconds (default 1.0)
        |--sidecar  the layer set (default: the recording's own sidecar, as the window finds it; none = no layers)
        |--view     b (default) hides the hidden layers, a shows the original stream
        |--ui       also renders the whole window at that moment (default size 1560x980), once the event counts and the
        |           layer census are in (a census that waits for the MLPF cache is not waited for)
        |--timeline (with --ui) the timeline shows seconds s0 to s1 instead of the whole recording
        |--edit     (with --ui) edit mode; --select clicks the cluster at sensor pixel X,Y, --marquee drags a box,
        |           --window-len sets the selection's window (from one frame before the tap), --window sets it from s0 to
        |           s1 (as a range drawn on the timeline), --commit commits it (the window shows the result);
        |           --commit key adds it as a keyframe to the track --key-rule names (else the selected layer's track)
        |--follow-rule (with --ui) follows that track's object from its last keyframe to its end (40 ms windows every
        |           40 ms) in the view it was tapped in (else the view on screen) and adds the steps as keyframes, as
        |           the "跟踪" chip does
        |--save-sidecar (with --ui) writes the layer set after the edits, the follow, the supplier and the rule moves, so a
        |           multi-step edit (tap and cut here, a keyframe there) can run as one snapshot per step
        |--supplier (with --ui) runs a supplier of tools/suppliers.json through the panel's code, with its default
        |           parameters except the --param ones, over the whole recording unless --supplier-segment says
        |           otherwise (window = the edit selection's), then uses its result (--apply; default: replace for a
        |           full supplier, merge for one that adds) and renders the window with it
        |--rule     (with --ui) picks that rule (on the timeline and in the list); --rule-start / --rule-end move its start
        |           or end to that second, as the timeline's grips do (each one undoable edit), before the census is waited for
        """.trimMargin()

    class Frame(val width: Int, val height: Int, val pixels: IntArray, val targetUs: Long, val events: Long)

    /** What `--ui` runs before it renders: a supplier from the manifest, its parameters, its segment, how its result is used. */
    class SupplierScript(val id: String, val values: Map<String, String>, val segment: String, val apply: Boolean?)

    /** What `--ui` does to an existing rule before it renders: pick it, move its start or end (µs after the first event). */
    class RuleScript(val id: Int, val startUs: Long? = null, val endUs: Long? = null)

    /** What `--ui` does in edit mode before it renders: a click or a drag, a window length, a commit. */
    class EditScript(
        val select: List<Int>? = null,
        val marquee: List<Int>? = null,
        val windowLenUs: Long? = null,
        /** `--window s0:s1`: the selection's window from s0 to s1 (µs after the first event). */
        val window: Pair<Long, Long>? = null,
        val commit: LayerEdits.Commit? = null,
        /** `--commit key`: the selection becomes a keyframe of [keyRuleId]'s track, or the selected layer's. */
        val addKey: Boolean = false,
        val keyRuleId: Int? = null
    )

    /** Returns the process exit code. */
    fun main(args: List<String>): Int {
        val options = HashMap<String, String>()
        val supplierValues = LinkedHashMap<String, String>()
        var i = 0
        while (i < args.size) {
            val key = args[i].removePrefix("--")
            if (key in setOf("by-layer", "edit")) {
                options[key] = "true"
                i++
            } else {
                if (i + 1 >= args.size) return usage("--$key needs a value")
                if (key == "param") {
                    val kv = args[i + 1]
                    val eq = kv.indexOf('=')
                    if (eq <= 0) return usage("--param wants name=value, not '$kv'")
                    supplierValues[kv.substring(0, eq)] = kv.substring(eq + 1)
                } else {
                    options[key] = args[i + 1]
                }
                i += 2
            }
        }
        val raw = File(options["raw"] ?: return usage("--raw is required"))
        if (!raw.isFile) return usage("no such file: $raw")
        val out = File(options["out"] ?: return usage("--out is required"))
        val atUs = ((options["at"]?.toDoubleOrNull() ?: 1.0) * 1e6).toLong()
        val windowUs = (options["window-ms"]?.toLongOrNull() ?: 10L) * 1_000L
        val mode = when (options["mode"] ?: "accumulation") {
            "accumulation" -> DesktopPresenter.Mode.ACCUMULATION
            "surface" -> DesktopPresenter.Mode.TIME_SURFACE
            else -> return usage("--mode is accumulation or surface")
        }
        val byLayer = options["by-layer"] == "true"
        val applied = when (options["view"] ?: "b") {
            "a" -> false
            "b" -> true
            else -> return usage("--view is a or b")
        }
        val sidecarArg = options["sidecar"]
        val index = Evt3TimeIndex.loadOrBuild(raw) ?: return usage("index build cancelled")
        val sidecarFile = when (sidecarArg) {
            null -> Sidecars.find(raw)
            "none" -> null
            else -> File(sidecarArg).also { if (!it.isFile) return usage("no such sidecar: $it") }
        }
        val set = sidecarFile?.let { Sidecars.load(it, index.firstEventUs) } ?: LayerSet(baseEventTsUs = index.firstEventUs)
        val frame = frame(raw, index, set, atUs, windowUs, mode, byLayer, applied)
        writePng(frame, out)
        println(
            String.format(
                Locale.US, "snapshot %s at %.3f s (%,d us): %dx%d, %,d events presented, window %d ms, %s, view %s, sidecar %s -> %s",
                raw.name, (frame.targetUs - index.firstEventUs) / 1e6, frame.targetUs, frame.width, frame.height, frame.events,
                windowUs / 1000, if (byLayer) "by layer" else "by polarity", if (applied) "B" else "A",
                sidecarFile?.name ?: "none", out.path
            )
        )
        val ints = { key: String, n: Int ->
            options[key]?.split(',')?.map { it.trim().toInt() }?.also { require(it.size == n) { "--$key wants $n integers" } }
        }
        val edit = if (listOf("edit", "select", "marquee", "commit", "window-len", "window").any { it in options }) {
            EditScript(
                select = ints("select", 2),
                marquee = ints("marquee", 4),
                windowLenUs = options["window-len"]?.toDoubleOrNull()?.let { (it * 1e6).toLong() },
                window = options["window"]?.let { w ->
                    val parts = w.split(':').mapNotNull { it.trim().toDoubleOrNull() }
                    if (parts.size != 2 || parts[1] <= parts[0]) return usage("--window wants <s0>:<s1> with s1 > s0")
                    (parts[0] * 1e6).toLong() to (parts[1] * 1e6).toLong()
                },
                commit = when (options["commit"]) {
                    null, "key" -> null
                    "cut" -> LayerEdits.Commit.CUT
                    "isolate" -> LayerEdits.Commit.ISOLATE
                    "label" -> LayerEdits.Commit.LABEL
                    else -> return usage("--commit is cut, isolate, label or key")
                },
                addKey = options["commit"] == "key",
                keyRuleId = options["key-rule"]?.let { it.toIntOrNull() ?: return usage("--key-rule wants a rule id") }
            )
        } else {
            null
        }
        // The edit flags act on the window --ui renders; without it they would silently do nothing.
        if (options["ui"] == null) {
            listOf("edit", "select", "marquee", "commit", "window-len", "window", "key-rule", "follow-rule", "save-sidecar")
                .firstOrNull { it in options }?.let { return usage("--$it needs --ui") }
        }
        val supplier = options["supplier"]?.let { id ->
            SupplierScript(
                id = id,
                values = supplierValues,
                segment = options["supplier-segment"] ?: "whole",
                apply = when (options["apply"]) {
                    null -> null
                    "replace" -> true
                    "merge" -> false
                    else -> return usage("--apply is replace or merge")
                }
            )
        }
        if (supplier != null && options["ui"] == null) return usage("--supplier runs with --ui")
        val rule = options["rule"]?.let { id ->
            RuleScript(
                id = id.toIntOrNull() ?: return usage("--rule wants a rule id"),
                startUs = options["rule-start"]?.let { v -> Math.round((v.toDoubleOrNull() ?: return usage("--rule-start wants seconds")) * 1e6) },
                endUs = options["rule-end"]?.let { v -> Math.round((v.toDoubleOrNull() ?: return usage("--rule-end wants seconds")) * 1e6) }
            )
        }
        if (rule == null && ("rule-start" in options || "rule-end" in options)) return usage("--rule-start / --rule-end need --rule")
        options["ui"]?.let { uiPath ->
            val size = (options["ui-size"] ?: "1560x980").lowercase(Locale.US).split('x').map { it.trim().toInt() }
            val uiOut = File(uiPath)
            val tab = options["tab"] ?: "layers"
            if (tab != "layers" && tab != "suppliers") return usage("--tab is layers or suppliers")
            val range = options["timeline"]?.let { text ->
                val parts = text.split(':').mapNotNull { it.trim().toDoubleOrNull() }
                if (parts.size != 2 || parts[1] <= parts[0]) return usage("--timeline wants <s0>:<s1> with s1 > s0")
                parts[0] to parts[1]
            }
            val session = renderWindow(
                raw, sidecarFile, atUs, windowUs, mode, byLayer, applied, size[0], size[1], uiOut, edit, supplier, tab, range, rule,
                saveSidecar = options["save-sidecar"]?.let { File(it) },
                follow = options["follow-rule"]?.let { it.toIntOrNull() ?: return usage("--follow-rule wants a rule id") }
            )
            println("window ${size[0]}x${size[1]} -> ${uiOut.path}")
            if (supplier != null && session.supplierRun?.status != SupplierRun.Status.DONE) return 1
        }
        return 0
    }

    private fun usage(message: String): Int {
        System.err.println("snapshot: $message")
        System.err.println(USAGE)
        return 2
    }

    /**
     * The still frame at [atRelUs] after the first event, exactly as the window presents it: the engine's frame job
     * (seek, pre-roll over the window, assignment pass, A/B compaction) into a [DesktopPresenter].
     */
    fun frame(
        raw: File,
        index: Evt3TimeIndex,
        set: LayerSet,
        atRelUs: Long,
        windowUs: Long,
        mode: DesktopPresenter.Mode = DesktopPresenter.Mode.ACCUMULATION,
        byLayer: Boolean = false,
        applied: Boolean = true,
        mlpfCache: MlpfLogitCache? = null
    ): Frame {
        val geometry = EvLayersCli.geometryOf(raw, null)
        val presenter = DesktopPresenter(geometry.width, geometry.height).also {
            it.mode = mode
            it.colorByLayer = byLayer
            it.setLayerPalette(LayerPalette.of(set))
        }
        val target = (index.firstEventUs + atRelUs).coerceIn(index.firstEventUs, index.lastEventUs)
        val done = CountDownLatch(1)
        val engine = PlaybackEngine(raw, presenter, object : PlaybackEngine.Listener {
            override fun onPosition(timestampUs: Long) {
                if (timestampUs == target) done.countDown()
            }

            override fun onFinished() {}
        }, mlpfDenoiser = null, geometry = geometry)
        engine.index = index
        engine.layers = set
        engine.layersApplied = applied
        engine.mlpfCache = mlpfCache
        val reach = if (mode == DesktopPresenter.Mode.TIME_SURFACE) DesktopPresenter.MAX_AGE_MS * 1_000L else windowUs + RecordingSession.MAX_FADE_US
        engine.framePrerollUs = maxOf(PlaybackEngine.FRAME_PREROLL_US, reach)
        try {
            engine.seekTo(target)
            check(done.await(120, TimeUnit.SECONDS)) { "the frame at $target us did not finish within 120 s" }
            val pixels = IntArray(geometry.width * geometry.height)
            presenter.render(pixels, windowUs, 0L)
            return Frame(geometry.width, geometry.height, pixels, target, presenter.pushedEvents)
        } finally {
            engine.stop()
        }
    }

    fun writePng(frame: Frame, out: File) {
        val image = BufferedImage(frame.width, frame.height, BufferedImage.TYPE_INT_RGB)
        image.setRGB(0, 0, frame.width, frame.height, frame.pixels, 0, frame.width)
        out.absoluteFile.parentFile?.mkdirs()
        check(ImageIO.write(image, "png", out)) { "no PNG writer" }
    }

    /** Runs [block] on the UI thread (the AWT event thread) and returns what it returned. */
    private fun <T> onUi(block: () -> T): T {
        var result: Result<T>? = null
        EventQueue.invokeAndWait { result = runCatching(block) }
        return result!!.getOrThrow()
    }

    /** Polls [condition] on the UI thread until it holds. */
    private fun waitFor(what: String, timeoutMs: Long = 120_000L, condition: () -> Boolean) {
        val deadline = System.currentTimeMillis() + timeoutMs
        while (!onUi(condition)) {
            check(System.currentTimeMillis() < deadline) { "timed out waiting for $what" }
            Thread.sleep(20)
        }
    }

    /** Runs [script] on [session] as the panel does and uses its result; prints the supplier's output tail and report. */
    private fun runSupplier(session: RecordingSession, script: SupplierScript) {
        val spec = onUi { session.supplierSpecs.firstOrNull { it.id == script.id } }
            ?: error("no supplier '${script.id}' in ${session.toolsDir?.path ?: "tools"}/${SupplierManifest.FILE_NAME}: " +
                (onUi { session.supplierManifestProblem ?: session.supplierSpecs.joinToString { it.id } }))
        val segment = onUi {
            when {
                script.segment == "whole" -> session.segmentWhole(spec.windowUs)
                script.segment == "window" -> session.segmentPending(spec.windowUs)
                script.segment.startsWith("here:") -> session.segmentFromHere(script.segment.removePrefix("here:").toDouble(), spec.windowUs)
                script.segment.startsWith("range:") -> script.segment.removePrefix("range:").split(':').let { (a, b) ->
                    session.segmentRange(a.toDouble(), b.toDouble(), spec.windowUs)
                }
                else -> error("--supplier-segment is whole, window, here:<s> or range:<s0>:<s1>")
            }
        }
        onUi { session.startSupplier(spec, script.values, segment) }
        println("supplier ${spec.id}: " + onUi { session.supplierRun?.job?.command?.joinToString(" ") ?: session.notice })
        waitFor("the supplier", 6 * 3600_000L) { session.supplierRun?.status != SupplierRun.Status.RUNNING }
        val run = onUi { session.supplierRun } ?: error("the supplier did not start: " + onUi { session.notice })
        for (line in run.log.takeLast(12)) println("  | $line")
        println("supplier ${spec.id}: ${run.status}, ${run.message} (${(run.endedAtMs - run.startedAtMs) / 1000} s, ${run.job.runDir.path})")
        run.report?.lines()?.filter { it.isNotBlank() }?.take(20)?.forEach { println("  report | $it") }
        if (run.status == SupplierRun.Status.DONE) {
            val replace = script.apply ?: (spec.output == SupplierManifest.Output.FULL)
            val before = session.stillFrames
            onUi { session.applySupplierResult(replace) }
            println("supplier ${spec.id}: " + onUi { session.notice })
            if (onUi { run.applied } != null) waitFor("the refreshed frame", 120_000L) { session.stillFrames > before }
        }
    }

    /** The whole window at that moment, rendered off screen with the same session and composables as the real one. */
    @OptIn(ExperimentalComposeUiApi::class)
    fun renderWindow(
        raw: File,
        sidecar: File?,
        atRelUs: Long,
        windowUs: Long,
        mode: DesktopPresenter.Mode,
        byLayer: Boolean,
        applied: Boolean,
        width: Int,
        height: Int,
        out: File,
        edit: EditScript? = null,
        supplier: SupplierScript? = null,
        tab: String = "layers",
        timelineRange: Pair<Double, Double>? = null,
        rule: RuleScript? = null,
        saveSidecar: File? = null,
        follow: Int? = null
    ): RecordingSession {
        val session = RecordingSession()
        onUi { session.open(raw) }
        waitFor("the index") { session.index != null && session.layerSet != null }
        if (sidecar != null && onUi { session.sidecarFile?.absoluteFile != sidecar.absoluteFile }) {
            onUi { session.openSidecar(sidecar) }
            waitFor("the sidecar") { session.sidecarFile?.absoluteFile == sidecar.absoluteFile }
        }
        onUi {
            session.changeMode(mode)
            session.changeWindow(windowUs)
            if (session.colorByLayer != byLayer) session.toggleColorByLayer()
            if (session.layersApplied != applied) session.toggleAb()
            session.seekRel(atRelUs)
        }
        val target = onUi { session.index!!.firstEventUs + session.positionRelUs }
        waitFor("the frame") { session.lastStillFrameUs == target }
        if (edit != null) {
            onUi { session.toggleEditMode() }
            edit.select?.let { (x, y) -> onUi { session.selectAt(x, y) } }
            edit.marquee?.let { (x0, y0, x1, y1) -> onUi { session.selectBox(x0, y0, x1, y1) } }
            // A selection made while a refresh was still presenting the frame waits for it (as a click would).
            waitFor("the selection's frame") { !session.selectionDeferred }
            edit.windowLenUs?.let { len -> onUi { session.setPendingWindowLength(len) } }
            edit.window?.let { (a, b) -> onUi { session.setPendingWindowRange(a, b) } }
            println("edit: " + onUi { session.pendingInfo.ifEmpty { "no selection" } })
            // Each edit waits for its refreshed frame only when it changed the layer set (no selection: nothing to wait for).
            fun edited(what: () -> Unit, describe: () -> String) {
                val set = onUi { session.layerSet }
                val before = session.stillFrames
                onUi(what)
                if (onUi { session.layerSet } !== set) waitFor("the refreshed frame") { session.stillFrames > before }
                println("edit: " + onUi(describe))
            }
            edit.commit?.let { kind ->
                edited({ session.commit(kind) }) { if (session.pendingBox == null) session.notice else session.pendingInfo }
            }
            if (edit.addKey) {
                edit.keyRuleId?.let { id ->
                    onUi { session.selectRule(id) }
                    if (onUi { session.selectedRule } !is LayerRule.Track) error("--key-rule $id is not a track")
                }
                val target = onUi { session.keyTarget } ?: error("no track to add a keyframe to (select one with --key-rule)")
                edited({ session.addKey() }) {
                    (if (session.pendingBox == null) session.notice else session.pendingInfo) + " (track #${target.id})"
                }
            }
        }
        follow?.let { id ->
            onUi { session.selectRule(id) }
            if (onUi { session.selectedRuleId } != id) error("no rule #$id in the layer set")
            if (onUi { session.selectedRule } !is LayerRule.Track) error("--follow-rule $id is not a track")
            // Counted before the follow: its result may refresh the frame before the follow is seen to end.
            val before = onUi { session.stillFrames }
            onUi { session.followSelectedTrack() }
            waitFor("the follow", timeoutMs = 600_000L) { !session.followRunning }
            // apply() refreshed the frame when it added keyframes; give that frame a moment, then report.
            runCatching { waitFor("the refreshed frame", timeoutMs = 5_000L) { session.stillFrames > before } }
            println("follow: " + onUi { session.notice })
        }
        if (supplier != null) runSupplier(session, supplier)
        if (rule != null) {
            onUi {
                session.selectRule(rule.id)
                val before = session.selectedRule ?: error("no rule #${rule.id} in the layer set")
                val d = session.durationUs
                var r = before
                rule.startUs?.let { r = LayerEdits.withStart(r, it, d) }
                rule.endUs?.let { r = LayerEdits.withEnd(r, it, d) }
                if (r !== before) session.apply(session.layerSet!!.withRuleReplaced(r))
                println("rule: #${r.id} ${ruleShortLabel(r)} in layer ${r.layerId}, ${ruleSpanText(r, d)}" + if (r !== before) " (was ${ruleSpanText(before, d)})" else "")
            }
        }
        saveSidecar?.let { f ->
            val ok = onUi { session.saveAs(f) }
            println("saved: " + onUi { session.notice } + if (ok) "" else " (failed)")
        }
        if (tab == "suppliers") onUi { session.sideTab = 1 }
        // The timeline's data: the event counts, and the census of the rules on show (unless it waits for the cache).
        val started = System.nanoTime()
        // Done also when one failed: the window is rendered without it, and the error printed.
        waitFor("the event counts") { session.stats.histogramProgress == null }
        waitFor("the layer census", 600_000L) {
            val stats = session.stats
            val set = session.layerSet
            stats.censusWaiting != null || stats.censusError != null ||
                (set != null && stats.census?.let { it.complete && it.countsFor(set) } == true)
        }
        onUi {
            val stats = session.stats
            val h = stats.histogram
            println(
                String.format(
                    Locale.US, "timeline: %s; census %s (%.1f s after the frame)",
                    if (h == null) "event counts failed" else String.format(
                        Locale.US, "%,d events in %,d ticks (%d empty), peak %.1f M ev/s", h.total, h.tickCount, h.emptyTicks, RateColumns.peakRate(h) / 1e6
                    ),
                    stats.censusError ?: stats.censusWaiting ?: stats.census?.let { c -> String.format(Locale.US, "%d bins of %d us, %,d events", c.binCount, c.binUs, c.counted) },
                    (System.nanoTime() - started) / 1e9
                )
            )
            timelineRange?.let { (s0, s1) ->
                session.timeline.viewport = TimelineViewport.of(session.durationUs, s0 * 1e6, (s1 - s0) * 1e6)
            }
        }
        Thread.sleep(300) // the layer counts and status poll every 200-250 ms
        val bytes = onUi {
            val noop = AppActions(openRaw = {}, openSidecar = {}, saveAs = {})
            val scene = ImageComposeScene(width, height, Density(1f)) { App(session, noop) }
            try {
                var t = 0L
                repeat(4) {
                    scene.render(t)
                    t += 16_666_667L
                }
                scene.render(t).encodeToData(EncodedImageFormat.PNG)?.bytes ?: error("PNG encoding failed")
            } finally {
                scene.close()
            }
        }
        out.absoluteFile.parentFile?.mkdirs()
        out.writeBytes(bytes)
        return session
    }
}
