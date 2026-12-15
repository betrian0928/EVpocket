package com.example.handyevent

import java.io.File
import java.util.Locale
import kotlin.system.exitProcess

/**
 * PC command line over the app's own layer code (research doc §11, `docs/EVENT_LAYER_EDITOR_V0.md`
 * §6.3): decodes an EVT3 RAW, runs `layers.json` rule sets through the same assignment pass, paired
 * A/B accumulator and stand-in detector as the phone and the harness, and exports every window's A
 * and B events for a detector on the Python side (`tools/evlayers_export.py` reads them). Built by
 * `./gradlew.bat evlayersJar`; run as `java -jar app/build/libs/evlayers.jar <command> ...`.
 */
object EvLayersCli {
    private val USAGE = """
        |usage:
        |  evlayers info   --raw <evt3.raw> [--geometry WxH]
        |  evlayers sweep  --raw <evt3.raw> --out <dir> [--sidecar <layers.json>] [--families all|f1,f2,...] [--only <point ids>]
        |                  [--start-us <us>] [--windows <n>] [--window-us <us>] [--geometry WxH] [--no-npy] [--tag <name>]
        |  evlayers ablate --raw <evt3.raw> --out <dir> --sidecar <layers.json> [--hide <layerId,...>] [--views <file>] | --as-is
        |                  [--start-us <us>] [--windows <n>] [--window-us <us>] [--geometry WxH] [--no-npy] [--tag <name>]
        |  evlayers auto   --raw <evt3.raw> --out <layers.json> [--start-us <us>] [--windows <n>] [--window-us <us>]
        |                  [--min-track-windows <n>] [--max-tracks <n>] [--no-noise] [--geometry WxH]
        |  evlayers mlpf   --raw <evt3.raw> [--out <file.mlpf>] [--threads <n>] [--geometry WxH]
        |  evlayers play   --raw <evt3.raw> [--sidecar <layers.json>] [--cache <file.mlpf>] [--no-ahead] [--from-us <us>]
        |                  [--span-us <us>] [--repeat <n>] [--check] [--geometry WxH]
        |
        |auto:     the playback screen's automatic layering (hot pixels, flicker, tracked blobs with pixel shapes, a noise
        |          layer unless --no-noise) over the segment (default: the whole recording, 40 ms windows anchored at its first
        |          event); writes a sidecar with every layer visible
        |mlpf:     every event's MLPF logit in one pass from the top (MlpfLogitCache), written next to the RAW as
        |          <name>.mlpf unless --out says where (two bytes an event); playback then reads the noise verdicts off it
        |          instead of computing them. Nothing is done when an up-to-date cache is already there
        |play:     headless playback benchmark (PlaybackBench): the playback engine presents --span-us (default 4 s) from
        |          --from-us (default 0.5 s into the recording) as fast as it can, with the sidecar's layers (else none) and
        |          the MLPF cache when given (else computed logits). The spans are judged ahead of the playback thread
        |          (logits and layer ids, PlaybackEngine.judgeAhead) unless --no-ahead, which judges slice by slice on the
        |          playback thread as before 2026-12-11. Prints seconds of recording per wall second and the time the
        |          playback thread waited for spans. --repeat runs it again (the first run includes the JIT); --check
        |          hashes every event with its layer id, so runs can be compared event for event
        |
        |families: ${StrengthSweep.FAMILIES.joinToString(", ")} (the mf_* ones need a sidecar with a background motion-field rule);
        |          --only keeps just the named points (ids like baf_support_3, mlpf_m32; the identity point always runs)
        |views:    one named view of the sidecar per line, `<family> <param> hide|solo <layerId>[,<layerId>...]` (`#` comments):
        |          hide hides the listed layers, solo keeps only them (base and every other layer hidden); the point id is
        |          <family>_<param>. ablate hides every layer with a rule, one at a time, unless --hide or --views says what to run
        |segment:  the sidecar's motion-field grid from its first window, else a third into the recording; ${StrengthSweep.DEFAULT_WINDOWS} windows
        |          of the grid's window (else 40 ms) unless --start-us / --windows / --window-us say otherwise
        |geometry: from a `% geometry WxH` header line, else the phone's 1280x720, unless --geometry says otherwise
        |outputs:  <out>/<tag>_windows.csv      one row per point and window: events, stand-in boxes, offsets into the .npy files
        |          <out>/<tag>_<point>_A.npy    A (the original sample of the window) and _B.npy (the visible subset of it),
        |                                       dtype [('t','<i8'),('x','<u2'),('y','<u2'),('p','|u1')], windows back to back
        |          <out>/<tag>_<point>_boxes.csv  the stand-in detector's boxes on both sides (w,side,x1,y1,x2,y2,score,class)
        |          <out>/<tag>_<point>_layers.json  the exact rule set of the point; <out>/<tag>_summary.txt  the report lines
        """.trimMargin()

    private fun fail(message: String): Nothing {
        System.err.println("evlayers: $message")
        System.err.println(USAGE)
        exitProcess(2)
    }

    private class Options(args: List<String>) {
        val command: String = args.firstOrNull() ?: fail("missing command")
        private val values = HashMap<String, String>()

        init {
            var i = 1
            while (i < args.size) {
                val a = args[i]
                if (!a.startsWith("--")) fail("unexpected argument: $a")
                val key = a.removePrefix("--")
                if (key in FLAGS) {
                    values[key] = "true"
                    i++
                } else {
                    values[key] = args.getOrNull(i + 1) ?: fail("--$key needs a value")
                    i += 2
                }
            }
        }

        fun string(key: String): String? = values[key]
        fun long(key: String): Long? = values[key]?.let { it.toLongOrNull() ?: fail("--$key must be an integer, not '$it'") }
        fun flag(key: String): Boolean = values[key] == "true"
        fun require(key: String): String = values[key] ?: fail("--$key is required")

        companion object {
            val FLAGS = setOf("no-npy", "as-is", "no-noise", "check", "no-ahead")
        }
    }

    @JvmStatic
    fun main(args: Array<String>) {
        if (args.isEmpty() || args[0] == "--help" || args[0] == "-h" || args[0] == "help") {
            println(USAGE)
            return
        }
        val options = Options(args.toList())
        try {
            when (options.command) {
                "info" -> info(options)
                "sweep" -> probe(options, sweep = true)
                "ablate" -> probe(options, sweep = false)
                "auto" -> auto(options)
                "mlpf" -> mlpf(options)
                "play" -> play(options)
                else -> fail("unknown command: ${options.command}")
            }
        } catch (e: IllegalArgumentException) {
            fail(e.message ?: e.toString())
        } catch (e: IllegalStateException) {
            System.err.println("evlayers: ${e.message}")
            exitProcess(1)
        }
    }

    /** `play`: [PlaybackBench] on a stretch of the recording, [repeat] times; one line per run. */
    private fun play(options: Options) {
        val raw = File(options.require("raw"))
        require(raw.isFile) { "no such RAW: $raw" }
        val geometry = geometryOf(raw, options.string("geometry"))
        val index = Evt3TimeIndex.loadOrBuild(raw) ?: error("the index was cancelled")
        val sidecarFile = options.string("sidecar")?.let { File(it) }
        if (sidecarFile != null) require(sidecarFile.isFile) { "no such sidecar: $sidecarFile" }
        // Rebased like the PC app does (desktop Sidecars.load): the layers' visibility is the sidecar's own.
        val layers = sidecarFile?.let { LayerSet.fromJson(it.readText()).rebased(index.firstEventUs) }
            ?: LayerSet(baseEventTsUs = index.firstEventUs)
        val cache = options.string("cache")?.let { path ->
            MlpfLogitCache.open(File(path), raw, index, geometry) ?: error("$path is not an up-to-date MLPF cache of ${raw.name}")
        }
        val from = options.long("from-us") ?: 500_000L
        val span = options.long("span-us") ?: 4_000_000L
        val repeat = (options.long("repeat") ?: 1L).toInt().coerceAtLeast(1)
        val check = options.flag("check")
        val ahead = !options.flag("no-ahead")
        val source = (cache?.file?.name ?: "computed") + if (ahead) ", judged ahead" else ", judged slice by slice"
        println(
            String.format(
                Locale.US, "play %s, sidecar %s, MLPF %s, %.3f s from %.3f s, %d threads",
                raw.name, sidecarFile?.name ?: "none", source, span / 1e6, from / 1e6,
                Runtime.getRuntime().availableProcessors()
            )
        )
        try {
            for (run in 1..repeat) {
                val r = PlaybackBench.run(raw, index, geometry, layers, cache, from, span, check) { it.judgeAhead = ahead }
                val layersLine = r.perLayer.withIndex().filter { it.value > 0 }.joinToString(" ") { "${it.index}:${it.value}" }
                println(
                    String.format(
                        Locale.US, "run %d: %.2f s wall for %.3f s of recording (%.2fx real time), %,d events (%.1f M/s), " +
                            "%.1f %% judged ahead, %.2f s waiting for %d spans%s; layers %s",
                        run, r.wallS, r.spanUs / 1e6, r.realTimeFactor, r.events, r.events / r.wallS / 1e6,
                        100.0 * r.judgedAhead / maxOf(1L, r.events), r.spanWaitS, r.spans,
                        if (check) String.format(Locale.US, ", hash %016x", r.hash) else "", layersLine
                    )
                )
            }
        } finally {
            cache?.close()
        }
    }

    /** `mlpf`: builds the recording's [MlpfLogitCache] unless an up-to-date one is there, and reports its size and speed. */
    private fun mlpf(options: Options) {
        val raw = File(options.require("raw"))
        require(raw.isFile) { "no such RAW: $raw" }
        val geometry = geometryOf(raw, options.string("geometry"))
        val index = Evt3TimeIndex.loadOrBuild(raw) ?: error("the index was cancelled")
        val target = options.string("out")?.let { File(it) } ?: MlpfLogitCache.fileFor(raw)
        val threads = (options.long("threads") ?: Runtime.getRuntime().availableProcessors().toLong()).toInt()
        require(threads >= 1) { "--threads must be at least 1" }
        MlpfLogitCache.open(target, raw, index, geometry)?.use { existing ->
            println(String.format(Locale.US, "%s: up to date (%,d events, %.1f MB)", target.path, existing.eventCount, existing.sizeBytes / 1e6))
            return
        }
        val started = System.nanoTime()
        var lastTenth = -1
        val cache = MlpfLogitCache.build(raw, index, geometry, target, threads, onProgress = { f ->
            val tenth = (f * 10).toInt()
            if (tenth != lastTenth) {
                lastTenth = tenth
                System.err.print("\r${tenth * 10}%")
            }
        }) ?: error("cancelled")
        cache.use {
            val seconds = (System.nanoTime() - started) / 1e9
            System.err.println()
            println(
                String.format(
                    Locale.US, "%s: %,d events, %.1f MB, %.1f s on %d threads (%.1f M events/s; the recording lasts %.2f s)",
                    target.path, it.eventCount, it.sizeBytes / 1e6, seconds, threads, it.eventCount / seconds / 1e6,
                    index.durationUs / 1e6
                )
            )
        }
    }

    /** The first 4 KB of the RAW as ASCII: the `%` header lines live there. */
    private fun headerText(raw: File): String {
        val head = ByteArray(4096)
        val n = raw.inputStream().use { it.read(head) }
        return if (n > 0) String(head, 0, n, Charsets.US_ASCII) else ""
    }

    /**
     * [override] (`WxH`), else a `% geometry WxH` header line (what `tools/aedat4_to_evt3.py` and
     * `tools/pedro_to_evt3.py` write), else the phone's sensor.
     */
    fun geometryOf(raw: File, override: String?): SensorGeometry {
        if (override != null) {
            val parts = override.lowercase(Locale.US).split('x')
            require(parts.size == 2) { "--geometry wants WxH, not '$override'" }
            return SensorGeometry(parts[0].trim().toInt(), parts[1].trim().toInt())
        }
        val match = Regex("""%\s*geometry\s+(\d+)\s*[xX]\s*(\d+)""").find(headerText(raw))
        return if (match != null) SensorGeometry(match.groupValues[1].toInt(), match.groupValues[2].toInt()) else SensorGeometry(1280, 720)
    }

    /**
     * Named views of [set] for `ablate --views`, one per line: `<family> <param> hide|solo <id>[,<id>...]`;
     * `#` starts a comment. `hide` hides the listed layers and shows everything else; `solo` shows
     * only them (the base layer and every other layer hidden), which is how a layer is kept alone.
     * The point id is `<family>_<param>` as for the sweep (`keep_100`) and the CSV's strength column
     * says what the view does (`solo:1+2+3`). [set] must show every layer (the probe's identity set).
     */
    fun views(text: String, set: LayerSet, source: String = "views"): List<StrengthSweep.Point> {
        val familyPattern = Regex("[a-z][a-z0-9]*")
        val points = ArrayList<StrengthSweep.Point>()
        for ((n, rawLine) in text.lines().withIndex()) {
            val line = rawLine.substringBefore('#').trim()
            if (line.isEmpty()) continue
            val where = "$source:${n + 1}"
            val parts = line.split(Regex("\\s+"))
            require(parts.size == 4) { "$where: want `<family> <param> hide|solo <id>[,<id>...]`, got '$line'" }
            val (family, paramText, op, idText) = parts
            require(familyPattern.matches(family) && family !in RESERVED_FAMILIES) {
                "$where: a view family is lower-case letters and digits and not ${RESERVED_FAMILIES.joinToString(" / ")}, not '$family'"
            }
            val param = paramText.toIntOrNull() ?: throw IllegalArgumentException("$where: the param must be an integer, not '$paramText'")
            val ids = idText.split(',').map {
                it.trim().toIntOrNull() ?: throw IllegalArgumentException("$where: layer ids must be integers, not '$idText'")
            }
            require(ids.toSet().size == ids.size) { "$where: a layer is named twice in '$idText'" }
            for (id in ids) require(id != 0 && set.layer(id) != null) { "$where: no layer $id in the sidecar" }
            val viewSet = when (op) {
                "hide" -> ids.fold(set) { s, id -> s.withLayerVisible(id, false) }
                "solo" -> LayerSet(set.baseEventTsUs, set.layers.map { it.copy(visible = it.id in ids) }, set.rules, baseVisible = false)
                else -> throw IllegalArgumentException("$where: the operation is hide or solo, not '$op'")
            }
            points += StrengthSweep.Point(family, "$op:" + ids.joinToString("+"), param, viewSet)
        }
        return points
    }

    /** Families the probe's own points use; a view may not take them. */
    private val RESERVED_FAMILIES = listOf("none", "hide", "asis")

    /**
     * The sample grid a dataset adapter wrote into the header (`% pedro_timeline slot_us=N …`): one
     * labelled sample per slot from time 0. Null for a camera recording.
     */
    fun sampleSlotUs(raw: File): Long? =
        Regex("""slot_us=(\d+)""").find(headerText(raw))?.groupValues?.get(1)?.toLongOrNull()?.takeIf { it > 0 }

    private fun info(options: Options) {
        val raw = File(options.require("raw"))
        require(raw.isFile) { "no such file: $raw" }
        val t0 = System.nanoTime()
        val index = Evt3TimeIndex.loadOrBuild(raw) ?: fail("index build cancelled")
        val indexMs = (System.nanoTime() - t0) / 1_000_000
        val geometry = geometryOf(raw, options.string("geometry"))
        println("raw        %s (%,d bytes, events from byte %,d)".format(Locale.US, raw.path, raw.length(), index.dataOffset))
        headerText(raw).lineSequence().takeWhile { it.startsWith("%") }.forEach { println("header     $it") }
        println("geometry   %dx%d".format(Locale.US, geometry.width, geometry.height))
        println("events     %,d".format(Locale.US, index.eventCount))
        println("time       %,d .. %,d us (%.3f s, %.1f Mev/s)".format(
            Locale.US, index.firstEventUs, index.lastEventUs, index.durationUs / 1e6, index.eventCount / (index.durationUs / 1e6).coerceAtLeast(1e-6) / 1e6
        ))
        println("index      %,d spans of %,d us in %s, %d ms".format(Locale.US, index.entryCount, index.stepUs, Evt3TimeIndex.sidecarFor(raw).name, indexMs))
    }

    /**
     * `evlayers auto`: [AutoLayerAnalyzer] over `[start, end)` of the RAW, its two passes fed by the
     * span-parallel decoder in stream order, the result written as a sidecar ([LayerSet.withAutoLayers]
     * on an empty set, every layer visible). The motion pass's windows start at the segment's first
     * event, so a dataset laid out one sample per slot (`tools/pedro_to_evt3.py`) gets one window per
     * sample with `--start-us 0 --window-us <slot>`.
     */
    private fun auto(options: Options) {
        val raw = File(options.require("raw"))
        require(raw.isFile) { "no such file: $raw" }
        val outFile = File(options.require("out"))
        val index = Evt3TimeIndex.loadOrBuild(raw) ?: fail("index build cancelled")
        val base = index.firstEventUs
        val geometry = geometryOf(raw, options.string("geometry"))
        val defaults = AutoLayerAnalyzer.Config()
        val windowUs = options.long("window-us") ?: defaults.windowUs
        require(windowUs > 0) { "--window-us must be positive" }
        val start = options.long("start-us") ?: index.firstEventUs
        val end = minOf(options.long("windows")?.let { start + it * windowUs } ?: Long.MAX_VALUE, index.lastEventUs + 1)
        require(end > start) { "empty segment: start $start, end $end" }
        val config = defaults.copy(
            windowUs = windowUs,
            minTrackWindows = options.long("min-track-windows")?.toInt() ?: defaults.minTrackWindows,
            maxTracks = options.long("max-tracks")?.toInt() ?: defaults.maxTracks,
            noiseLayer = !options.flag("no-noise")
        )
        require(config.minTrackWindows >= 1 && config.maxTracks >= 1) { "--min-track-windows and --max-tracks must be at least 1" }
        val analyzer = AutoLayerAnalyzer(baseUs = base, width = geometry.width, height = geometry.height, config = config)
        fun pass(block: (IntArray, IntArray, Int, Int) -> Unit) {
            Evt3ParallelDecoder(raw, index).decode(start) { xyp, ts, count ->
                var from = 0
                while (from < count && ts[from].toLong() < start) from++
                var to = count
                while (to > from && ts[to - 1].toLong() >= end) to--
                if (to > from) block(xyp, ts, from, to - from)
                to == count
            }
        }
        val t0 = System.nanoTime()
        pass { xyp, ts, off, n -> analyzer.offerStatistics(xyp, ts, off, n) }
        analyzer.finishStatistics()
        pass { xyp, ts, off, n -> analyzer.offerMotion(xyp, ts, off, n) }
        val result = analyzer.finish()
        val wallMs = (System.nanoTime() - t0) / 1_000_000
        val set = LayerSet(baseEventTsUs = base).withAutoLayers(result)
        outFile.absoluteFile.parentFile?.mkdirs()
        outFile.writeText(set.toJson())
        println(
            "evlayers auto: %s, geometry %dx%d, %d..%d us, windows of %d us, min track %d windows, at most %d tracks, noise layer %s".format(
                Locale.US, raw.name, geometry.width, geometry.height, start, end, windowUs, config.minTrackWindows, config.maxTracks,
                if (config.noiseLayer) config.noiseModel else "off"
            )
        )
        println(result.report.describe())
        println("%d layers, %d rules -> %s (%,d bytes), %d ms with decoding".format(
            Locale.US, set.layers.size, set.rules.size, outFile.path, outFile.length(), wallMs
        ))
    }

    private fun probe(options: Options, sweep: Boolean) {
        val command = if (sweep) "sweep" else "ablate"
        val raw = File(options.require("raw"))
        require(raw.isFile) { "no such file: $raw" }
        val outDir = File(options.require("out"))
        outDir.mkdirs()
        val sidecarFile = options.string("sidecar")?.let { File(it) }
        if (sidecarFile != null) require(sidecarFile.isFile) { "no such sidecar: $sidecarFile" }
        val index = Evt3TimeIndex.loadOrBuild(raw) ?: fail("index build cancelled")
        val base = index.firstEventUs
        val geometry = geometryOf(raw, options.string("geometry"))
        val sidecar = sidecarFile?.let { LayerSet.fromJson(it.readText()).rebased(base).showAll() }
        val segment = StrengthSweep.segment(
            index, sidecar, options.long("windows") ?: StrengthSweep.DEFAULT_WINDOWS, options.long("start-us"), options.long("window-us")
        )
        val tag = options.string("tag") ?: (raw.nameWithoutExtension + "_" + (sidecarFile?.nameWithoutExtension?.removeSuffix("_layers") ?: "noise"))
        val allPoints: List<StrengthSweep.Point> = if (sweep) {
            StrengthSweep.points(StrengthSweep.families(options.string("families") ?: "all"), base, sidecar)
        } else {
            val set = sidecar ?: fail("ablate needs --sidecar")
            if (options.flag("as-is")) {
                // One point: the sidecar with its own layer visibility, which is what the phone's editor
                // applies when it loads the same file. This is the PC half of a phone-vs-PC comparison
                // (per-window raw / A / B counts against the phone's probe log), so no identity point.
                listOf(StrengthSweep.Point("asis", "as-is:sidecar visibility", 0, LayerSet.fromJson(sidecarFile!!.readText()).rebased(base)))
            } else {
                val source = sidecarFile?.name ?: "sidecar"
                val views = options.string("views")?.let { path ->
                    val file = File(path)
                    require(file.isFile) { "no such views file: $file" }
                    views(file.readText(), set, file.name)
                }.orEmpty()
                // Single-layer hide points: the listed ones, else every layer with a rule, unless named views say what to run.
                val ids = options.string("hide")?.split(',')?.map { it.trim().toIntOrNull() ?: fail("--hide wants layer ids") }
                    ?: if (views.isEmpty()) set.layers.filter { layer -> set.rules.any { it.layerId == layer.id } }.map { it.id } else emptyList()
                val hides = ids.map { id ->
                    val layer = set.layer(id) ?: fail("no layer $id in $source")
                    StrengthSweep.Point("hide", "hide:" + layer.name.replace(',', ' '), id, set.withLayerVisible(id, false))
                }
                (listOf(StrengthSweep.Point("none", "identity", 0, set)) + hides + views).also { list ->
                    val twice = list.groupBy { it.id }.filterValues { it.size > 1 }.keys
                    require(twice.isEmpty()) { "point ids used twice: ${twice.joinToString(",")}" }
                }
            }
        }
        val only = options.string("only")?.split(',')?.map { it.trim() }?.filter { it.isNotEmpty() }?.toSet()
        val points = if (only == null) allPoints else allPoints.filter { it.family == "none" || it.id in only }.also { kept ->
            val unknown = only - kept.map { it.id }.toSet()
            require(unknown.isEmpty()) { "--only names no point: ${unknown.joinToString(",")} (points: ${allPoints.joinToString(",") { it.id }})" }
        }
        val writeNpy = !options.flag("no-npy")
        val probe = PairedAbProbe(raw, index, geometry, segment.windowUs)
        val summary = ArrayList<String>()
        fun say(line: String) {
            println(line)
            summary += line
        }
        say(
            "evlayers %s: %s, geometry %dx%d, %d windows of %d us from %d (%.3f s into the recording), %d points, sidecar %s, out %s".format(
                Locale.US, command, raw.name, geometry.width, geometry.height, segment.windows, segment.windowUs, segment.start,
                (segment.start - base) / 1e6, points.size, sidecarFile?.name ?: "none", outDir.path
            )
        )
        File(outDir, "${tag}_windows.csv").bufferedWriter().use { csv ->
            csv.write("point,family,strength,param,w,start_us,end_us,raw_events,a_events,b_events,a_offset,b_offset,a_boxes,b_boxes,matched,lost,added,mean_iou\n")
            for (p in points) {
                val a = if (writeNpy) NpyEventWriter(File(outDir, "${tag}_${p.id}_A.npy")) else null
                val b = if (writeNpy) NpyEventWriter(File(outDir, "${tag}_${p.id}_B.npy")) else null
                val boxes = File(outDir, "${tag}_${p.id}_boxes.csv").bufferedWriter()
                boxes.write("w,side,x1,y1,x2,y2,score,class\n")
                File(outDir, "${tag}_${p.id}_layers.json").writeText(p.set.toJson())
                val dep = try {
                    probe.measure(p.set, segment.start, segment.end) { pw ->
                        val w = pw.window
                        csv.write(
                            "%s,%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.3f\n".format(
                                Locale.US, p.id, p.family, p.label, p.param, w.index, w.startUs, w.endUs, w.rawCount, w.aCount, w.bCount,
                                a?.count ?: -1L, b?.count ?: -1L, pw.a.size, pw.b.size, pw.diff.matched.size, pw.diff.onlyA.size, pw.diff.onlyB.size, pw.diff.meanIou
                            )
                        )
                        // The stand-in's boxes on both sides, so the Python differ can be checked against the JVM one.
                        for ((side, list) in listOf("A" to pw.a, "B" to pw.b)) for (det in list) {
                            boxes.write(
                                "%d,%s,%.3f,%.3f,%.3f,%.3f,%.4f,%d\n".format(
                                    Locale.US, w.index, side, det.box.x1, det.box.y1, det.box.x2, det.box.y2, det.score, det.classId
                                )
                            )
                        }
                        a?.append(w.ax, w.ay, w.at, w.ap, w.aCount)
                        b?.append(w.bx, w.by, w.bt, w.bp, w.bCount)
                    }
                } finally {
                    a?.close()
                    b?.close()
                    boxes.close()
                }
                say(dep.line("%-6s %-11s %-13s".format(Locale.US, command, p.family, p.label)))
                if (p.family == "none") {
                    check(dep.lost + dep.added == 0 && dep.aEvents == dep.bEvents) {
                        "A/A must give identical boxes and keep every event; got lost ${dep.lost}, added ${dep.added}, A ${dep.aEvents} events, B ${dep.bEvents}"
                    }
                }
            }
        }
        File(outDir, "${tag}_summary.txt").writeText(summary.joinToString("\n") + "\n")
    }
}
