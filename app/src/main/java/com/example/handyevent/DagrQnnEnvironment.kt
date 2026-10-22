package com.example.handyevent

import android.content.Context
import android.system.Os

/**
 * Process environment the Qualcomm HTP backend needs before the first QNN session.
 *
 * The HTP skeleton (libQnnHtpV*Skel.so) is loaded on the DSP through FastRPC from a file
 * path found via ADSP_LIBRARY_PATH; it is not resolved through the app's linker namespace
 * like a normal shared library. The app's extracted native-library directory is put first
 * (useLegacyPackaging keeps the .so files extracted), followed by the vendor locations.
 * Idempotent; safe to call from any thread before the session is created.
 */
internal object DagrQnnEnvironment {
    @Volatile var prepared = false; private set
    @Volatile var nativeLibraryDir: String = ""; private set

    @Synchronized
    fun prepare(context: Context) {
        if (prepared) return
        val dir = context.applicationInfo.nativeLibraryDir
        val path = listOf(dir, "/vendor/dsp/cdsp", "/vendor/lib/rfsa/adsp", "/system/lib/rfsa/adsp", "/dsp")
            .joinToString(";")
        Os.setenv("ADSP_LIBRARY_PATH", path, true)
        nativeLibraryDir = dir
        prepared = true
    }
}
