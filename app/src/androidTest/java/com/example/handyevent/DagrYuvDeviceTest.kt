package com.example.handyevent

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.ByteBuffer
import java.util.Random

@RunWith(AndroidJUnit4::class)
class DagrYuvDeviceTest {
    private fun plane(w:Int,h:Int,pixel:Int,seed:Long):Yuv420RgbConverter.Plane {
        val stride=w*pixel+7; val prefix=3
        val bytes=ByteArray(prefix+stride*h+9).also { Random(seed).nextBytes(it) }
        val buffer=ByteBuffer.allocateDirect(bytes.size).apply {
            put(bytes); position(prefix); limit(prefix+(h-1)*stride+(w-1)*pixel+1)
        }
        return Yuv420RgbConverter.Plane(buffer,stride,pixel)
    }
    @Test fun nativeMatchesReferenceForPaddedOddAndInterleavedPlaneLayouts() {
        val rows=JSONArray()
        for ((w,h) in listOf(1 to 1,5 to 3,17 to 13,640 to 480)) {
            for (pixel in listOf(1,2)) {
                val y=plane(w,h,1,17); val u=plane((w+1)/2,(h+1)/2,pixel,31)
                val v=plane((w+1)/2,(h+1)/2,pixel,47)
                for (inset in if(w>1)listOf(0,1) else listOf(0)) {
                    fun run(native:Boolean)=Yuv420RgbConverter.convert(w,h,y,u,v,inset,inset,w-inset,h-inset,native)
                    val expected=run(false)
                    assertArrayEquals("${w}x$h stride=$pixel crop=$inset",expected,run(true))
                    assertEquals(3,y.bytes.position()); assertEquals(3,u.bytes.position())
                    if (w==640 && pixel==2 && inset==0) {
                        repeat(2){run(false);run(true)}
                        val samples=JSONArray()
                        repeat(10) { i ->
                            val order=if(i%2==0)listOf(false,true) else listOf(true,false)
                            for (native in order) {
                                val begin=System.nanoTime(); val actual=run(native); val ns=System.nanoTime()-begin
                                assertArrayEquals(expected,actual)
                                samples.put(JSONObject().put("native",native).put("ns",ns))
                            }
                        }
                        rows.put(JSONObject().put("width",w).put("height",h).put("samples",samples))
                    }
                }
            }
        }
        val report=JSONObject().put("rawBytesMatch",true).put("benchmarks",rows)
        println("DAGR_YUV_JSON $report")
        File(InstrumentationRegistry.getInstrumentation().targetContext.filesDir,"dagr-yuv.json").writeText(report.toString(2))
    }
    @Test fun nativeRejectsMalformedLengthsStridesAndOutputOverflow() {
        val b=ByteBuffer.allocateDirect(32)
        assertThrows(IllegalArgumentException::class.java) { DagrImageNative.yuv420Rgb(b,b,b,IntArray(0)) }
        val m=intArrayOf(0,0,2,2,0,2,1,4,0,1,1,1,0,1,1,1)
        assertThrows(IllegalArgumentException::class.java) { DagrImageNative.yuv420Rgb(b,b,b,m.copyOf().also { it[7]=3 }) }
        assertThrows(IllegalArgumentException::class.java) { DagrImageNative.yuv420Rgb(b,b,b,m.copyOf().also { it[5]=1 }) }
        assertThrows(IllegalArgumentException::class.java) { DagrImageNative.yuv420Rgb(b,b,b,m.copyOf().also { it[2]=Int.MAX_VALUE;it[3]=Int.MAX_VALUE }) }
        assertThrows(IllegalArgumentException::class.java) { DagrImageNative.yuv420Rgb(ByteBuffer.allocate(32),b,b,m) }
    }
}
