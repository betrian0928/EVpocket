package com.example.handyevent

import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest

/**
 * Loader for the desktop-exported DAGr golden bundles.
 *
 * The exporter writes one little-endian .bin per intermediate plus a manifest.json giving
 * every stream's shape, dtype and a sha256 prefix. Streams are separate on purpose: the
 * port is checked layer by layer (edges, edge attributes, basis, message, aggregate, root,
 * norm+activation) so a mismatch names the kernel that produced it instead of just saying
 * the block is wrong.
 *
 * Bundles live in the TEST apk under androidTest/assets/<bundle>/, while the SPIR-V the
 * Vulkan backend loads lives in the APP apk under assets/shaders/. Those are two different
 * AssetManagers and mixing them up is the usual first failure.
 */
class DagrGolden(private val bundle: String, private val directory: File? = null) {

    private val assets = InstrumentationRegistry.getInstrumentation().context.assets
    val manifest: JSONObject = JSONObject(readText("manifest.json"))
    private val streams: JSONObject = manifest.getJSONObject("streams")

    fun has(name: String): Boolean = streams.has(name)

    fun shape(name: String): IntArray {
        val a = streams.getJSONObject(name).getJSONArray("shape")
        return IntArray(a.length()) { a.getInt(it) }
    }

    fun floats(name: String): FloatArray {
        require(streams.getJSONObject(name).getString("dtype") == "float32") {
            "$name is not float32"
        }
        val bytes = validatedStreamBytes(name)
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        return FloatArray(bytes.size / 4) { buf.getFloat(it * 4) }
    }

    fun ints(name: String): IntArray {
        val dtype = streams.getJSONObject(name).getString("dtype")
        require(dtype == "int32") { "$name is $dtype, not int32" }
        val bytes = validatedStreamBytes(name)
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        return IntArray(bytes.size / 4) { buf.getInt(it * 4) }
    }

    private fun validatedStreamBytes(name: String): ByteArray {
        val meta = streams.getJSONObject(name)
        val bytes = readBytes("$name.bin")
        val declaredBytes = meta.getLong("bytes")
        require(bytes.size.toLong() == declaredBytes) {
            "$name byte count is ${bytes.size}, manifest declares $declaredBytes"
        }
        require(bytes.size % 4 == 0) { "$name byte count ${bytes.size} is not word-aligned" }

        val dims = shape(name)
        var elements = 1L
        for (dim in dims) {
            require(dim >= 0) { "$name has a negative shape dimension: $dim" }
            elements = Math.multiplyExact(elements, dim.toLong())
        }
        val shapeBytes = Math.multiplyExact(elements, 4L)
        require(shapeBytes == declaredBytes) {
            "$name shape implies $shapeBytes bytes, manifest declares $declaredBytes"
        }

        val expectedHash = meta.getString("sha256_16").lowercase()
        val actualHash = MessageDigest.getInstance("SHA-256")
            .digest(bytes)
            .joinToString(separator = "") {
                ((it.toInt() and 0xff) + 0x100).toString(16).substring(1)
            }
            .take(expectedHash.length)
        require(actualHash == expectedHash) {
            "$name SHA-256 prefix is $actualHash, expected $expectedHash"
        }
        return bytes
    }

    private fun readBytes(name: String): ByteArray {
        // Large optional RGB export fixtures are pushed into app-private files instead
        // of repackaging their ONNX model into every instrumentation APK.
        if (directory != null) return File(directory, name).readBytes()
        assets.open("$bundle/$name").use { input ->
            val out = ByteArrayOutputStream()
            val chunk = ByteArray(1 shl 16)
            while (true) {
                val n = input.read(chunk)
                if (n <= 0) break
                out.write(chunk, 0, n)
            }
            return out.toByteArray()
        }
    }

    private fun readText(name: String): String = String(readBytes(name), Charsets.UTF_8)

    companion object {
        /**
         * Largest elementwise absolute difference, and the index where it occurs.
         *
         * Reported together because a single scalar hides whether the error is one bad
         * lane or the whole tensor — the two have completely different causes.
         */
        fun maxAbsDiff(a: FloatArray, b: FloatArray): Pair<Float, Int> {
            require(a.size == b.size) { "size mismatch: ${a.size} vs ${b.size}" }
            var worst = 0f
            var at = -1
            for (i in a.indices) {
                if (!a[i].isFinite() || !b[i].isFinite()) {
                    return Float.POSITIVE_INFINITY to i
                }
                val d = kotlin.math.abs(a[i] - b[i])
                if (d > worst) {
                    worst = d
                    at = i
                }
            }
            return worst to at
        }

        fun maxAbs(a: FloatArray): Float {
            var m = 0f
            for (v in a) {
                if (!v.isFinite()) return Float.POSITIVE_INFINITY
                m = kotlin.math.max(m, kotlin.math.abs(v))
            }
            return m
        }
    }
}
