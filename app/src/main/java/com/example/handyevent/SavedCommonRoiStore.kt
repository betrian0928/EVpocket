package com.example.handyevent

import android.content.Context
import android.content.SharedPreferences

/** The raw-value boundary keeps serialization and storage failures JVM-testable. */
internal interface SavedCommonRoiStorage {
    fun read(): Any?
    fun write(value: Any?): Boolean
}

/** Single latest fixture setup. It never changes sensor registers or acquisition policy. */
internal class SavedCommonRoiStore internal constructor(private val storage: SavedCommonRoiStorage) {
    constructor(context: Context) : this(PreferenceStorage(context.applicationContext.getSharedPreferences(
        "handyevent_common_roi", Context.MODE_PRIVATE)))

    fun load(): SavedCommonRoiLoadResult = try {
        when (val raw = storage.read()) {
            null -> SavedCommonRoiLoadResult.Missing
            is String -> SavedCommonRoiCodec.decode(raw)
            else -> SavedCommonRoiLoadResult.Invalid(SavedCommonRoiInvalidReason.STORAGE_TYPE)
        }
    } catch (_: RuntimeException) {
        SavedCommonRoiLoadResult.Invalid(SavedCommonRoiInvalidReason.STORAGE_READ)
    }

    /** Returns only after commit; callers must not report a successful save on false. */
    fun save(profile: SavedCommonRoi): Boolean = replaceRaw(SavedCommonRoiCodec.encode(profile))
    fun clear(): Boolean = replaceRaw(null)

    /** Instrumentation backup: preserve even malformed strings or wrong preference types. */
    internal fun readRaw(): Any? = copyRaw(storage.read())
    internal fun restoreRaw(value: Any?): Boolean = replaceRaw(copyRaw(value))

    private fun replaceRaw(value: Any?): Boolean {
        val previous = try { copyRaw(storage.read()) } catch (_: RuntimeException) { return false }
        return try {
            if (storage.write(value)) true else {
                // SharedPreferences updates memory before commit can report a disk error.
                // Restore the previous value as best effort; still report the failure.
                runCatching { storage.write(previous) }
                false
            }
        } catch (_: RuntimeException) {
            runCatching { storage.write(previous) }
            false
        }
    }

    private class PreferenceStorage(private val preferences: SharedPreferences) : SavedCommonRoiStorage {
        override fun read(): Any? = copyRaw(preferences.all[KEY])
        override fun write(value: Any?): Boolean {
            val editor = preferences.edit()
            when (value) {
                null -> editor.remove(KEY)
                is String -> editor.putString(KEY, value)
                is Boolean -> editor.putBoolean(KEY, value)
                is Int -> editor.putInt(KEY, value)
                is Long -> editor.putLong(KEY, value)
                is Float -> editor.putFloat(KEY, value)
                is Set<*> -> {
                    if (value.any { it !is String }) return false
                    editor.putStringSet(KEY, value.map { it as String }.toSet())
                }
                else -> return false
            }
            return editor.commit()
        }
    }

    companion object {
        private const val KEY = "latest"
        private fun copyRaw(value: Any?): Any? = if (value is Set<*>) value.toSet() else value
    }
}
