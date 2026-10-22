package com.example.handyevent

import android.content.res.AssetManager
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest

/** Production APK contains only frozen parameters/LUTs, never expected activations. */
internal class DagrCheckpointSource(private val assets: AssetManager) : DagrTensorSource {
    private val manifest = JSONObject(assets.open("dagr-weights/manifest.json").bufferedReader().use { it.readText() })
    private val entries = manifest.getJSONObject("streams")
    init {
        require(manifest.getString("checkpoint_sha256") ==
            "1f9d0b7e408e2abd70aa014ab38073caa7a9019abf27d68240e24a3440678b17")
        require(manifest.getString("kind") == "dagr_s_50_parameters_only")
    }
    private fun entry(bundle: String, name: String): JSONObject {
        require(bundle.matches(Regex("[a-z0-9_]+")) && name.matches(Regex("[A-Za-z0-9_]+")))
        val allowed = when (bundle) {
            "golden_block1" -> name == "W_spline" || name == "W_root"
            "lut_layer1" -> name == "LUT_layer1"
            "block1_params" -> name in setOf("LUT_conv2", "R_conv2", "W_skip_lin", "BN1", "BN2", "BN_skip")
            "golden_deep" -> name.matches(Regex("W_backbone_layer[2-5]_conv_block[12]_conv_(weight|lin_weight)")) ||
                name.matches(Regex("P_backbone_layer[2-5]_conv_block[12]_norm_(module|skip_module)_(running_mean|running_var|weight|bias)"))
            "golden_head" -> name.startsWith("W_") || name.startsWith("P_")
            else -> false
        }
        require(allowed) { "Non-parameter tensor requested: $bundle/$name" }
        return entries.getJSONObject("$bundle/$name")
    }
    override fun shape(bundle: String, name: String): IntArray {
        val a = entry(bundle, name).getJSONArray("shape")
        return IntArray(a.length()) { a.getInt(it) }
    }
    override fun floats(bundle: String, name: String): FloatArray {
        val info = entry(bundle, name)
        require(info.getString("dtype") == "float32")
        val bytes = assets.open("dagr-weights/$bundle/$name.bin").use { it.readBytes() }
        var count = 1L
        for (dim in shape(bundle, name)) { require(dim > 0); count = Math.multiplyExact(count, dim.toLong()) }
        require(bytes.size.toLong() == Math.multiplyExact(count, 4L) && bytes.size == info.getInt("bytes"))
        val hash = MessageDigest.getInstance("SHA-256").digest(bytes)
            .joinToString("") { "%02x".format(it.toInt() and 255) }
        require(hash == info.getString("sha256")) { "DAGr parameter hash mismatch: $bundle/$name" }
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        return FloatArray(bytes.size / 4).also { buffer.get(it); require(it.all(Float::isFinite)) }
    }
}
