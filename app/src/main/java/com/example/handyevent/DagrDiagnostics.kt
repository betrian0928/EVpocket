package com.example.handyevent

import android.content.Context

/** Device acceptance opt-in. Never enabled by a release build or by normal UI use. */
internal object DagrDiagnostics {
    const val PREFERENCES = "dagr_diagnostics"
    const val KEY = "detailed_profile"
    fun enabled(context: Context): Boolean =
        (context.applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE) != 0 &&
        context.getSharedPreferences(PREFERENCES, Context.MODE_PRIVATE).getBoolean(KEY, false)
}
