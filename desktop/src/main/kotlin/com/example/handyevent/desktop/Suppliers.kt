package com.example.handyevent.desktop

import com.example.handyevent.LayerEdits
import com.example.handyevent.LayerSet
import com.example.handyevent.MiniJson
import java.io.File
import java.time.LocalDateTime
import java.time.format.DateTimeFormatter
import java.util.Locale

/**
 * Python suppliers run from the desktop (docs/PC_APP.md §4.2). `tools/suppliers.json` lists them: the command (with
 * `{placeholders}`), the parameters the panel offers, what the supplier reads and what it writes.
 *
 * Contract, for a supplier with `"input": "segment"`: the desktop writes the current layer set as
 * `{in}_layers.json` and the segment as `{in}_segment.json` (`raw`, `start_us`, `end_us`, `window_us`,
 * `base_event_ts_us`, the shape the real-recording harness writes) and the supplier writes `{out}_layers.json`.
 * `"output": "full"` means that file is the input set plus what the supplier adds (input ids kept, new ones higher):
 * it replaces the current set. `"output": "additions"` means a set of its own (any base, its own ids): it is merged
 * into the current set ([LayerEdits.merge]). `"replaces"` names rule types whose layers are dropped from the
 * current set first ([LayerEdits.withoutLayersOfTypes]), so a second run does not pile up. Every run gets its own
 * folder next to the recording (`<raw name>_suppliers/<id>-<time>/in`, `/out`, `run.log`); the RAW is only read.
 */
object SupplierManifest {

    const val FILE_NAME = "suppliers.json"

    enum class Input { NONE, SEGMENT }
    enum class Output { FULL, ADDITIONS }

    data class Param(
        val name: String,
        val label: String,
        val type: Type,
        val default: String,
        val choices: List<String> = emptyList(),
        val help: String = ""
    ) {
        enum class Type { FLAG, CHOICE, INT, NUMBER, TEXT }

        /** The command-line words for [value]: `--name value`, or `--name` alone for a set flag, nothing when empty. */
        fun args(value: String): List<String> = when (type) {
            Type.FLAG -> if (value == "true") listOf("--$name") else emptyList()
            else -> if (value.isEmpty()) emptyList() else listOf("--$name", value)
        }

        /** Why [value] is not acceptable, or null. */
        fun problem(value: String): String? = when (type) {
            Type.FLAG -> if (value == "true" || value == "false") null else "$label：开或关"
            Type.CHOICE -> if (value in choices) null else "$label：${choices.joinToString(" / ")} 之一"
            Type.INT -> if (value.toLongOrNull() != null) null else "$label：要整数"
            Type.NUMBER -> if (value.toDoubleOrNull() != null) null else "$label：要数字"
            Type.TEXT -> null
        }
    }

    data class Spec(
        val id: String,
        val name: String,
        val description: String,
        val command: List<String>,
        val input: Input,
        val output: Output,
        val replaces: Set<String>,
        /** The segment's window grid (µs) for an `"input": "segment"` supplier. */
        val windowUs: Long,
        /** Offered only for recordings whose file name (without extension) matches; null = every recording. */
        val match: Regex?,
        val params: List<Param>
    ) {
        fun appliesTo(raw: File): Boolean = match?.matches(raw.nameWithoutExtension) ?: true
    }

    fun parse(text: String): List<Spec> {
        val root = MiniJson.obj(MiniJson.parse(text))
        require(MiniJson.int(root["version"], 1) <= 1) { "suppliers.json version is newer than supported" }
        return MiniJson.list(root["suppliers"] ?: emptyList<Any?>()).map { raw ->
            val o = MiniJson.obj(raw)
            val id = MiniJson.string(o["id"], "")
            require(id.matches(Regex("[a-z0-9_]+"))) { "a supplier id is lower-case letters, digits and _, not '$id'" }
            val command = MiniJson.list(o["command"] ?: emptyList<Any?>()).map { MiniJson.string(it, "") }
            require(command.isNotEmpty()) { "supplier $id has no command" }
            Spec(
                id = id,
                name = MiniJson.string(o["name"], id),
                description = MiniJson.string(o["description"], ""),
                command = command,
                input = when (MiniJson.string(o["input"], "none")) {
                    "none" -> Input.NONE
                    "segment" -> Input.SEGMENT
                    else -> throw IllegalArgumentException("supplier $id: input is none or segment")
                },
                output = when (MiniJson.string(o["output"], "full")) {
                    "full" -> Output.FULL
                    "additions" -> Output.ADDITIONS
                    else -> throw IllegalArgumentException("supplier $id: output is full or additions")
                },
                replaces = MiniJson.list(o["replaces"] ?: emptyList<Any?>()).map { MiniJson.string(it, "") }.toSet(),
                windowUs = MiniJson.long(o["window_us"], 40_000L),
                match = MiniJson.string(o["match"], "").takeIf { it.isNotEmpty() }?.let { Regex(it) },
                params = MiniJson.list(o["params"] ?: emptyList<Any?>()).map { p ->
                    val po = MiniJson.obj(p)
                    val name = MiniJson.string(po["name"], "")
                    require(name.matches(Regex("[a-z0-9][a-z0-9-]*"))) { "supplier $id: parameter name '$name'" }
                    val type = when (MiniJson.string(po["type"], "text")) {
                        "flag" -> Param.Type.FLAG
                        "choice" -> Param.Type.CHOICE
                        "int" -> Param.Type.INT
                        "number" -> Param.Type.NUMBER
                        "text" -> Param.Type.TEXT
                        else -> throw IllegalArgumentException("supplier $id: parameter $name has an unknown type")
                    }
                    val default = when (val d = po["default"]) {
                        null -> if (type == Param.Type.FLAG) "false" else ""
                        is Boolean -> d.toString()
                        is Double -> if (d == Math.floor(d) && type == Param.Type.INT) d.toLong().toString() else d.toString()
                        else -> d.toString()
                    }
                    Param(
                        name = name,
                        label = MiniJson.string(po["label"], name),
                        type = type,
                        default = default,
                        choices = MiniJson.list(po["choices"] ?: emptyList<Any?>()).map { MiniJson.string(it, "") },
                        help = MiniJson.string(po["help"], "")
                    ).also { param -> param.problem(default)?.let { throw IllegalArgumentException("supplier $id: default of $name: $it") } }
                }
            )
        }
    }

    fun load(toolsDir: File): List<Spec> {
        val file = File(toolsDir, FILE_NAME)
        return if (file.isFile) parse(file.readText()) else emptyList()
    }

    /**
     * The `tools` folder with the manifest: `-Dhandyevent.tools`, else the nearest `tools/` with a `suppliers.json`
     * above the working directory (a run from Gradle starts in `desktop/`).
     */
    fun toolsDir(): File? {
        System.getProperty("handyevent.tools")?.takeIf { it.isNotBlank() }?.let { File(it) }
            ?.takeIf { File(it, FILE_NAME).isFile }?.let { return it.absoluteFile }
        var dir: File? = File(System.getProperty("user.dir") ?: ".").absoluteFile
        while (dir != null) {
            val tools = File(dir, "tools")
            if (File(tools, FILE_NAME).isFile) return tools
            dir = dir.parentFile
        }
        return null
    }

    /** The Python the suppliers run with: `-Dhandyevent.python`, else `HANDYEVENT_PYTHON`, else `python` on the path. */
    fun python(): String =
        System.getProperty("handyevent.python")?.takeIf { it.isNotBlank() }
            ?: System.getenv("HANDYEVENT_PYTHON")?.takeIf { it.isNotBlank() }
            ?: "python"
}

/** The half-open recording time a segment supplier works on (absolute decoder µs) and its window grid. */
data class SupplierSegment(val startUs: Long, val endUs: Long, val windowUs: Long) {
    init {
        require(windowUs > 0 && endUs - startUs >= windowUs) { "the segment must hold at least one window" }
    }

    val windows: Long get() = (endUs - startUs) / windowUs
}

/** One prepared run: its folder, the files it was given and the command line. */
class SupplierJob(
    val spec: SupplierManifest.Spec,
    val raw: File,
    val runDir: File,
    val inPrefix: File,
    val outPrefix: File,
    val command: List<String>,
    /** The set the supplier was given (the current set without the layers it replaces). */
    val input: LayerSet
) {
    val outDir: File get() = outPrefix.parentFile
    val logFile: File get() = File(runDir, "run.log")

    companion object {
        private val STAMP = DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss", Locale.US)

        /**
         * The folder every run of [raw] goes under: next to the recording, or under `-Dhandyevent.supplierWork` when
         * that is set (to keep a data folder read-only).
         */
        fun suppliersDir(raw: File): File {
            val work = System.getProperty("handyevent.supplierWork")?.takeIf { it.isNotBlank() }?.let { File(it) }
            return File(work ?: raw.absoluteFile.parentFile, raw.nameWithoutExtension + "_suppliers")
        }

        fun prepare(
            spec: SupplierManifest.Spec,
            raw: File,
            current: LayerSet,
            values: Map<String, String>,
            segment: SupplierSegment?,
            toolsDir: File,
            python: String,
            now: LocalDateTime = LocalDateTime.now()
        ): SupplierJob {
            for (p in spec.params) p.problem(values[p.name] ?: p.default)?.let { throw IllegalArgumentException(it) }
            require(spec.input == SupplierManifest.Input.NONE || segment != null) { "${spec.name} needs a segment" }
            val stem = raw.nameWithoutExtension
            var runDir = File(suppliersDir(raw), "${spec.id}-${now.format(STAMP)}")
            var k = 2
            while (runDir.exists()) runDir = File(suppliersDir(raw), "${spec.id}-${now.format(STAMP)}-${k++}")
            val inDir = File(runDir, "in").apply { mkdirs() }
            val outDir = File(runDir, "out").apply { mkdirs() }
            val inPrefix = File(inDir, stem)
            val outPrefix = File(outDir, stem)
            val input = LayerEdits.withoutLayersOfTypes(current, spec.replaces)
            if (spec.input == SupplierManifest.Input.SEGMENT && segment != null) {
                File(inPrefix.path + "_layers.json").writeText(input.toJson())
                File(inPrefix.path + "_segment.json").writeText(
                    "{\"raw\": ${MiniJson.quote(raw.name)}, \"start_us\": ${segment.startUs}, " +
                        "\"end_us\": ${segment.endUs}, \"window_us\": ${segment.windowUs}, \"base_event_ts_us\": ${input.baseEventTsUs}}\n"
                )
            }
            val vars = mapOf(
                "python" to python,
                "tools" to toolsDir.absolutePath,
                "in" to inPrefix.absolutePath,
                "out" to outPrefix.absolutePath,
                "outdir" to outDir.absolutePath,
                "raw" to raw.absolutePath,
                "raw_stem" to stem,
                "start_us" to (segment?.startUs?.toString() ?: ""),
                "end_us" to (segment?.endUs?.toString() ?: ""),
                "window_us" to (segment?.windowUs?.toString() ?: ""),
                // A supplier on the JVM (the tests use one) runs with this very JVM and classpath.
                "java" to File(System.getProperty("java.home"), "bin/java").absolutePath,
                "classpath" to (System.getProperty("java.class.path") ?: "")
            )
            val command = spec.command.map { expand(it, vars) } + spec.params.flatMap { it.args(values[it.name] ?: it.default) }
            return SupplierJob(spec, raw, runDir, inPrefix, outPrefix, command, input)
        }

        /** Replaces every `{name}` in [word] by its value; an unknown name is an error. */
        fun expand(word: String, vars: Map<String, String>): String =
            Regex("\\{([a-z_]+)\\}").replace(word) { m ->
                vars[m.groupValues[1]] ?: throw IllegalArgumentException("unknown placeholder {${m.groupValues[1]}} in '$word'")
            }
    }

    /** `{out}_layers.json`, else the newest `*_layers.json` the supplier wrote into its output folder. */
    fun resultFile(): File? =
        File(outPrefix.path + "_layers.json").takeIf { it.isFile }
            ?: outDir.listFiles { f -> f.isFile && f.name.endsWith("_layers.json") }?.maxByOrNull { it.lastModified() }

    /** The supplier's own summary (`_report.txt` or `_summary.txt`), when it wrote one. */
    fun reportFile(): File? =
        listOf("_report.txt", "_summary.txt").map { File(outPrefix.path + it) }.firstOrNull { it.isFile }
            ?: outDir.listFiles { f -> f.isFile && (f.name.endsWith("_report.txt") || f.name.endsWith("_summary.txt")) }
                ?.maxByOrNull { it.lastModified() }
}

/**
 * The supplier's process: output (stdout and stderr together, UTF-8 as `-X utf8` makes Python write it) line by line
 * to [onLine] and to the run's log file, the exit code to [onExit]; both on the reader thread. [cancel] ends it with
 * every process it started (a supplier may run a process pool).
 */
class SupplierProcess(private val job: SupplierJob, onLine: (String) -> Unit, onExit: (Int) -> Unit) {
    private val process: Process = ProcessBuilder(job.command)
        .directory(job.runDir)
        .redirectErrorStream(true)
        .start()

    @Volatile var cancelled = false
        private set

    init {
        Thread({
            job.logFile.bufferedWriter().use { log ->
                log.write("$ " + job.command.joinToString(" ") { if (it.contains(' ')) "\"$it\"" else it } + "\n")
                process.inputStream.bufferedReader(Charsets.UTF_8).useLines { lines ->
                    for (line in lines) {
                        log.write(line)
                        log.write("\n")
                        log.flush()
                        onLine(line)
                    }
                }
            }
            onExit(process.waitFor())
        }, "supplier-${job.spec.id}").apply { isDaemon = true; start() }
    }

    fun cancel() {
        cancelled = true
        process.descendants().forEach { it.destroyForcibly() }
        process.destroyForcibly()
    }
}
