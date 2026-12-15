package com.example.handyevent

/**
 * Error reporting for the pure-JVM core, which cannot call android.util.Log itself. The phone app points [sink] at
 * android.util.Log.e once, in MainActivity.onCreate, so logcat shows the same lines as before the core was split
 * out; on the PC (tests, evlayers CLI) the default prints to stderr.
 */
object CoreLog {
    @Volatile
    var sink: (tag: String, message: String, error: Throwable?) -> Unit = { tag, message, error ->
        System.err.println("E/$tag: $message")
        error?.printStackTrace()
    }

    fun e(tag: String, message: String, error: Throwable? = null) = sink(tag, message, error)
}
