package com.example.handyevent.desktop

import com.example.handyevent.LayerSet
import java.io.File
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/**
 * Where a recording's layer sidecar lives and how it is read and written. Two layouts exist:
 *
 * - the phone's session folder, one RAW per folder with `layers.json` next to it ([LayerSet.SIDECAR_NAME]);
 * - the PC's data folders, several RAWs side by side (`s4_events.raw`, `s1_events.raw` with their `.idx`), where a
 *   shared `layers.json` would be ambiguous, so the sidecar is `<raw name>_layers.json` (the naming the evlayers CLI
 *   and the Python suppliers already use).
 *
 * The per-RAW name wins when both exist; `layers.json` is only taken in a folder with a single RAW. The RAW itself is
 * never written; a sidecar is replaced atomically (temp file, then move), so the phone or a supplier never reads a
 * half-written one.
 */
object Sidecars {

    fun perRawFile(raw: File): File = File(raw.absoluteFile.parentFile, raw.nameWithoutExtension + "_layers.json")

    fun sessionFile(raw: File): File = File(raw.absoluteFile.parentFile, LayerSet.SIDECAR_NAME)

    /** True when [raw] is the only `.raw` file in its folder (the phone's session layout). */
    fun isSessionFolder(raw: File): Boolean {
        val dir = raw.absoluteFile.parentFile ?: return false
        val raws = dir.listFiles { f -> f.isFile && f.name.endsWith(".raw", ignoreCase = true) } ?: return false
        return raws.size == 1
    }

    /** The existing sidecar for [raw], or null when it has none. */
    fun find(raw: File): File? {
        val perRaw = perRawFile(raw)
        if (perRaw.isFile) return perRaw
        val session = sessionFile(raw)
        return if (session.isFile && isSessionFolder(raw)) session else null
    }

    /** Where a first save of [raw]'s layers goes: its existing sidecar, else the layout's name. */
    fun defaultTarget(raw: File): File = find(raw) ?: if (isSessionFolder(raw)) sessionFile(raw) else perRawFile(raw)

    /** Reads [file] and re-expresses it against [baseUs], the recording's first event (as the phone does). */
    fun load(file: File, baseUs: Long): LayerSet = LayerSet.fromJson(file.readText()).rebased(baseUs)

    /** Writes [set] to [file] through a temporary file in the same folder. */
    fun write(file: File, set: LayerSet) {
        val target = file.absoluteFile
        target.parentFile?.mkdirs()
        val tmp = File(target.parentFile, target.name + ".tmp")
        tmp.writeText(set.toJson())
        try {
            Files.move(tmp.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
        } catch (_: AtomicMoveNotSupportedException) {
            Files.move(tmp.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING)
        }
    }
}
