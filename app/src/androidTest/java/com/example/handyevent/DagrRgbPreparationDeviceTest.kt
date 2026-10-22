package com.example.handyevent

import android.os.PowerManager
import android.os.Process
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.security.MessageDigest

/** Input validation changes only. One strict HTP session, input, copy path and model stay fixed. */
@RunWith(AndroidJUnit4::class)
class DagrRgbPreparationDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private val root get() = File(context.filesDir,"dagr-rgb")
    private fun thermal() = context.getSystemService(PowerManager::class.java).currentThermalStatus
    private fun golden() = DagrGolden("golden_rgb_dsec0",File(root,"golden_rgb_dsec0"))

    private fun runner(g: DagrGolden): DagrRgbRunner {
        val model=File(root,"dagr_rgb.onnx")
        val digest=MessageDigest.getInstance("SHA-256")
        model.inputStream().use { input ->
            val block=ByteArray(256*1024)
            while(true){val n=input.read(block);if(n<0)break;digest.update(block,0,n)}
        }
        assertEquals(g.manifest.getString("model_sha256"),digest.digest().joinToString(""){"%02x".format(it.toInt() and 255)})
        DagrQnnEnvironment.prepare(context)
        return DagrRgbRunner(model,threads=1,requestedBackend=DagrRgbBackend.QNN,
            qnn=DagrQnnOptions(strict=true,contextCache=File(root,"dagr_rgb_qnn_prepare_ctx.onnx")))
    }

    private fun bits(label: String, a: FloatArray, b: FloatArray) {
        assertEquals("$label length",a.size,b.size)
        for(i in a.indices) if(a[i].toRawBits()!=b[i].toRawBits()) fail("$label raw bits differ at $i")
    }
    private fun same(a: DagrRgbResult,b: DagrRgbResult) {
        a.features.zip(b.features).forEachIndexed { i,(x,y) -> bits("feature_$i",x.values,y.values) }
        a.heads.zip(b.heads).forEachIndexed { i,(x,y) -> bits("cls_$i",x.cls,y.cls);bits("reg_$i",x.reg,y.reg);bits("obj_$i",x.obj,y.obj) }
    }
    private fun rejected(block: () -> Unit) {
        try { block(); fail("Invalid input was accepted") } catch(expected: IllegalArgumentException) { }
    }

    @Test fun validationModesPreserveAllOutputsAndRejectMalformedImages() {
        val g=golden();val input=g.floats("image");val original=input.copyOf()
        runner(g).use { runner ->
            val reference=runner.run(input,DagrRgbInputValidation.REFERENCE)
            for(mode in DagrRgbInputValidation.entries) {
                same(reference,runner.run(input,mode))
                bits("input unchanged",original,input)
                rejected { runner.run(input.copyOf(input.size-1),mode) }
                for(value in floatArrayOf(Float.NaN,Float.POSITIVE_INFINITY,Float.NEGATIVE_INFINITY,
                    Float.fromBits(0x80000001.toInt()),Float.fromBits(0x3f800001))) {
                    val at=input.lastIndex;val saved=input[at]
                    try { input[at]=value;rejected { runner.run(input,mode) } } finally { input[at]=saved }
                }
                same(reference,runner.run(input,mode)) // A rejected call must not poison the next input.
            }
        }
        println("DAGR_RGB_PREPARE_CORRECTNESS_JSON " + JSONObject().put("rawBitsIdentical",true)
            .put("outputs",11).put("strictHtp",true).put("invalidInputsRejected",true))
    }

    @Test fun pairedInputPreparationTimingOnOneStrictHtpSession() {
        val g=golden();val input=g.floats("image");val legs=JSONArray()
        runner(g).use { runner ->
            val reference=runner.run(input,DagrRgbInputValidation.REFERENCE)
            for(candidate in listOf(DagrRgbInputValidation.KOTLIN_BOUNDS,DagrRgbInputValidation.NATIVE)) {
                val order=listOf(DagrRgbInputValidation.REFERENCE,candidate,candidate,DagrRgbInputValidation.REFERENCE)
                for((leg,mode) in order.withIndex()) {
                    assertTrue("Cool phone before RGB prepare ABBA",thermal()<PowerManager.THERMAL_STATUS_SEVERE)
                    same(reference,runner.run(input,mode))
                    repeat(4) { runner.run(input,mode) }
                    val before=thermal();val cpuBefore=Process.getElapsedCpuTime();val samples=JSONArray()
                    repeat(10) {
                        val r=runner.run(input,mode)
                        samples.put(JSONObject().put("validationNs",r.validationNs).put("inputCopyNs",r.inputCopyNs)
                            .put("tensorCreateNs",r.tensorCreateNs).put("prepareNs",r.prepareNs)
                            .put("inferenceNs",r.inferenceNs).put("outputCopyNs",r.outputCopyNs).put("totalNs",r.totalNs))
                    }
                    val cpuAfter=Process.getElapsedCpuTime();val after=thermal()
                    val row=JSONObject().put("comparison",candidate.name).put("leg",leg).put("mode",mode.name)
                        .put("thermalBefore",before).put("thermalAfter",after).put("perfThermalStable",before==after)
                        .put("processCpuMs",cpuAfter-cpuBefore).put("samples",samples)
                    legs.put(row)
                    println("DAGR_RGB_PREPARE_ROW_JSON $row")
                    assertTrue("RGB prepare ABBA reached severe thermal",after<PowerManager.THERMAL_STATUS_SEVERE)
                }
            }
        }
        val report=JSONObject().put("legs",legs).put("strictHtp",true)
            .put("scope","fixed DSEC image, one HTP session; validation only changes; 4 warmups and 10 samples per leg")
        File(context.filesDir,"dagr-rgb-prepare-abba.json").writeText(report.toString(2))
        println("DAGR_RGB_PREPARE_ABBA_FILE " + File(context.filesDir,"dagr-rgb-prepare-abba.json"))
    }
}
