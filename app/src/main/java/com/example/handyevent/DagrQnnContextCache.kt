package com.example.handyevent

import java.io.File
import java.security.MessageDigest

/** A context may load successfully while containing obsolete weights. Bind it to the
 * model contents, device/runtime contract and compile settings before attempting a load.
 * Callers serialize access to a given cache file. This is not a per-frame operation. */
internal class DagrQnnContextCache(
    val file: File, model: File, runtimeIdentity: String, compileSettings: String,
) {
    private val metadata = File(file.path + ".identity")
    private val identity: String
    init {
        require(file.canonicalFile != model.canonicalFile && metadata.canonicalFile != model.canonicalFile) {
            "QNN cache and identity must not overwrite the model"
        }
        val digest = MessageDigest.getInstance("SHA-256")
        model.inputStream().use { input ->
            val buffer = ByteArray(256 * 1024)
            while (true) { val n = input.read(buffer); if (n < 0) break; digest.update(buffer, 0, n) }
        }
        identity = "dagr-qnn-cache-v1\n" + digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) } +
            "\n" + runtimeIdentity + "\n" + compileSettings
    }
    fun matches(): Boolean = file.isFile && file.length() > 0 && metadata.isFile &&
        runCatching { metadata.readText() == identity }.getOrDefault(false)
    fun invalidate() {
        check(!metadata.exists() || metadata.delete()) { "Cannot invalidate QNN cache identity" }
        check(!file.exists() || file.delete()) { "Cannot remove stale QNN context" }
    }
    fun publishIdentity() {
        if (file.isFile && file.length() > 0) metadata.writeText(identity)
    }
}
