package com.example.handyevent

import android.util.Half
import kotlin.math.abs
import kotlin.math.round

/** Storage experiment. Kernels still consume FP32; materialization cost must be timed.
 * INT8 scales are per-channel and fixed for the lifetime of this RGB frame's cache.
 * No original feature FloatArray is retained by this object. Heads remain FP32.
 */
// FP16 is the storage format under test; widening it back to FP32 is the point of unpack().
@android.annotation.SuppressLint("HalfFloat")
@androidx.annotation.RequiresApi(26)
internal class DagrPackedRgbCache(rgb: DagrRgbResult, val precision: String, private val nativeConversion: Boolean = false) {
    private class Map(val channels: Int, val height: Int, val width: Int,
        val half: ShortArray?, val bytes: ByteArray?, val scales: FloatArray?, val nativeConversion: Boolean) {
        fun unpack(): DagrFeatureMap {
            val plane=height*width
            val out=FloatArray(channels*plane)
            if(nativeConversion) {
                DagrCacheNative.convert(out,half,bytes,scales,plane,false)
                return DagrFeatureMap(channels,height,width,out)
            }
            if(half!=null) for(i in out.indices) out[i]=Half.toFloat(half[i])
            else for(i in out.indices) out[i]=bytes!![i].toFloat()*scales!![i/plane]
            return DagrFeatureMap(channels,height,width,out)
        }
        val payloadBytes: Long get() = (half?.size?.toLong() ?: 0)*2 +
            (bytes?.size?.toLong() ?: 0) + (scales?.size?.toLong() ?: 0)*4
    }
    // Empty features is essential: keeping rgb here would retain the entire FP32 cache.
    private val metadata=rgb.copy(features=emptyList())
    private val maps=rgb.features.map { f ->
        require(precision in listOf("fp16","int8"))
        if(nativeConversion) {
            val h=if(precision=="fp16")ShortArray(f.values.size) else null
            val q=if(precision=="int8")ByteArray(f.values.size) else null
            val scales=if(q!=null)FloatArray(f.channels) else null
            DagrCacheNative.convert(f.values,h,q,scales,f.height*f.width,true)
            Map(f.channels,f.height,f.width,h,q,scales,true)
        } else if(precision=="fp16") {
            require(f.values.all { it.isFinite() })
            val h=ShortArray(f.values.size) { Half.toHalf(f.values[it]) }
            require(h.all { Half.toFloat(it).isFinite() }) { "FP16 overflow" }
            Map(f.channels,f.height,f.width,h,null,null,false)
        } else {
            require(f.values.all { it.isFinite() })
            val plane=f.height*f.width
            val scales=FloatArray(f.channels) { c ->
                var maximum=0f
                for(i in c*plane until (c+1)*plane) maximum=maxOf(maximum,abs(f.values[i]))
                if(maximum==0f) 1f else maximum/127f
            }
            require(scales.all { it.isFinite() && it>0f })
            val q=ByteArray(f.values.size) { i ->
                round(f.values[i]/scales[i/plane]).toInt().coerceIn(-127,127).toByte()
            }
            Map(f.channels,f.height,f.width,null,q,scales,false)
        }
    }
    val featurePayloadBytes: Long get() = maps.sumOf { it.payloadBytes }
    fun materialize(): DagrRgbResult = metadata.copy(features=maps.map { it.unpack() })
}

@androidx.annotation.Keep
internal object DagrCacheNative {
    init { System.loadLibrary("ssla_lite") }
    external fun convert(floats: FloatArray, half: ShortArray?, bytes: ByteArray?, scales: FloatArray?, plane: Int, encode: Boolean)
}
