package com.example.handyevent

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.os.PowerManager
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.math.abs

@RunWith(AndroidJUnit4::class)
class DagrPrecisionNpuTest {
    @Test fun realResidualBlockPrecision() {
        val context=InstrumentationRegistry.getInstrumentation().targetContext
        val args=InstrumentationRegistry.getArguments()
        val name=requireNotNull(args.getString("precisionCase"))
        require(name.matches(Regex("[A-Za-z0-9_-]+")))
        val root=File(context.filesDir,"precision-cases/$name")
        val report=JSONObject().put("runId",args.getString("interframeRunId"))
            .put("case",name).put("completed",false).put("strictHtp",true)
            .put("scope","One complete real layer2 residual block; fixed saved graph and same-frame calibration. Timed session.run includes EP transfers with FP32 host IO; excludes packing, compilation, output extraction, RGB and other GNN layers. Not full asynchronous inference or held-out accuracy.")
        fun save() { File(context.filesDir,"dagr-interframe-precision-npu.json").writeText(report.toString(2)) }
        fun thermal()=context.getSystemService(PowerManager::class.java).currentThermalStatus
        val inputs=linkedMapOf<String,OnnxTensor>()
        var session:OrtSession?=null
        try {
            val manifest=JSONObject(File(root,"manifest.json").readText())
            val model=File(root,"model.onnx")
            val hash=MessageDigest.getInstance("SHA-256").digest(model.readBytes()).joinToString("") { "%02x".format(it.toInt() and 255) }
            check(hash==manifest.getString("model_sha256"))
            report.put("modelSha256",hash).put("precision",manifest.getString("execution_precision"))
            report.put("modelBytes",model.length()).put("thermalBefore",thermal());save()
            DagrQnnEnvironment.prepare(context.applicationContext)
            val env=OrtEnvironment.getEnvironment()
            val specs=manifest.getJSONArray("inputs")
            for(i in 0 until specs.length()) {
                val spec=specs.getJSONObject(i);val shapeJson=spec.getJSONArray("shape")
                val shape=LongArray(shapeJson.length()) { shapeJson.getLong(it) }
                val path=File(root,spec.getString("file"));check(path.canonicalFile.parentFile==root.canonicalFile)
                val data=path.readBytes();check(data.size.toLong()==shape.fold(4L) { a,b->a*b })
                val buffer=ByteBuffer.allocateDirect(data.size).order(ByteOrder.LITTLE_ENDIAN).put(data);buffer.rewind()
                inputs[spec.getString("name")]=when(spec.getString("dtype")) {
                    "float32"->OnnxTensor.createTensor(env,buffer.asFloatBuffer(),shape)
                    "int32"->OnnxTensor.createTensor(env,buffer.asIntBuffer(),shape)
                    else->error("Unsupported input type")
                }
            }
            val start=System.nanoTime()
            OrtSession.SessionOptions().use { options ->
                options.setIntraOpNumThreads(1);options.setInterOpNumThreads(1)
                options.addConfigEntry("session.intra_op.allow_spinning","0")
                options.addConfigEntry("session.inter_op.allow_spinning","0")
                options.addConfigEntry("session.disable_cpu_ep_fallback","1")
                options.addQnn(mapOf("backend_path" to "libQnnHtp.so",
                    "enable_htp_fp16_precision" to if(name=="fp16")"1" else "0",
                    "htp_performance_mode" to "sustained_high_performance"))
                session=env.createSession(model.absolutePath,options)
            }
            report.put("compileNs",System.nanoTime()-start).put("strictSessionCreated",true);save()
            val active=checkNotNull(session)
            repeat(3) { active.run(inputs).close() }
            val samples=JSONArray()
            repeat(20) {
                check(thermal()<PowerManager.THERMAL_STATUS_SEVERE)
                val begin=System.nanoTime();val out=active.run(inputs);val end=System.nanoTime();out.close()
                samples.put(JSONObject().put("runNs",end-begin).put("thermal",thermal()))
            }
            report.put("samples",samples);save()
            val expectedBytes=File(root,manifest.getString("expected_file")).readBytes()
            val expected=ByteBuffer.wrap(expectedBytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            active.run(inputs).use { outputs ->
                val actual=(outputs[0] as OnnxTensor).floatBuffer
                check(actual.remaining()==expected.remaining())
                var diff=0f;var magnitude=0f
                while(actual.hasRemaining()) {
                    val a=actual.get();val b=expected.get();check(a.isFinite())
                    diff=maxOf(diff,abs(a-b));magnitude=maxOf(magnitude,abs(b))
                }
                report.put("maxAbsError",diff).put("normalizedMaxError",diff/maxOf(1f,magnitude))
                    .put("layerSmokeWithin002",diff/maxOf(1f,magnitude)<=.02f)
            }
            report.put("completed",true)
        } catch(t:Throwable) {
            report.put("failure",t.toString());throw t
        } finally { session?.close();inputs.values.forEach { it.close() };save() }
    }
}
