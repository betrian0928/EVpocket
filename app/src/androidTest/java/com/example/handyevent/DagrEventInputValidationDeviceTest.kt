package com.example.handyevent

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

@RunWith(AndroidJUnit4::class)
class DagrEventInputValidationDeviceTest {
    @Test fun nativeValidationPreservesDomainFailureOrderAndInputs() {
        var cases=0
        fun checkCase(pos:FloatArray, pol:FloatArray) {
            val oldPos=pos.map { it.toRawBits() };val oldPol=pol.map { it.toRawBits() }
            fun outcome(native:Boolean):String = try { "ok:${DagrEventInputValidation.validate(pos,pol,native)}" }
                catch(e:IllegalArgumentException) { "${e.javaClass.name}:${e.message}" }
            assertEquals("case $cases exact error/result",outcome(false),outcome(true))
            assertEquals(oldPos,pos.map { it.toRawBits() });assertEquals(oldPol,pol.map { it.toRawBits() })
            if(pos.size==3*pol.size) {
                val expected=when {
                    pol.any { it != -1f && it != 1f } -> -2
                    pos.any { !it.isFinite() } -> -3
                    else -> (pol.indices.firstOrNull { i ->
                        !(pos[3*i]>=0f && pos[3*i]<1f && pos[3*i+1]>=0f && pos[3*i+1]<1f && pos[3*i+2] in 0f..1f)
                    } ?: -1)
                }
                assertEquals("case $cases classification order",expected,DagrImageNative.validateEventInput(pos,pol))
            }
            cases++
        }
        checkCase(FloatArray(0),FloatArray(0))
        checkCase(FloatArray(1),FloatArray(0));checkCase(FloatArray(3),FloatArray(0))
        val values=floatArrayOf(-0f,0f,Float.MIN_VALUE,-Float.MIN_VALUE,.5f,1f,
            Float.fromBits(1f.toRawBits()-1),Float.fromBits(1f.toRawBits()+1),
            Float.NaN,Float.POSITIVE_INFINITY,Float.NEGATIVE_INFINITY,Float.fromBits(0x7f800001))
        for(n in listOf(1,2,3,63,64,65,129)) for(d in 0..2) for(value in values) {
            val pos=FloatArray(n*3){.5f};val pol=FloatArray(n){1f}
            pos[(n-1)*3+d]=value;checkCase(pos,pol)
            pol[0]=0f;checkCase(pos,pol)
        }
        for(n in listOf(1,65,2048,89858,125874,150000)) {
            val pos=FloatArray(n*3){ if(it%3==2) 1f else .5f };val pol=FloatArray(n){if(it%2==0)1f else -1f}
            checkCase(pos,pol)
            pos[0]=1f;pos[pos.lastIndex]=Float.NaN;checkCase(pos,pol)
            pol[pol.lastIndex]=Float.NaN;checkCase(pos,pol)
        }
        val random=java.util.Random(20260908)
        repeat(500) {
            val n=1+random.nextInt(65)
            checkCase(FloatArray(n*3){Float.fromBits(random.nextInt())},FloatArray(n){if(random.nextBoolean())1f else -1f})
        }
        val context=InstrumentationRegistry.getInstrumentation().targetContext
        File(context.filesDir,"dagr-event-input-validation-correctness.json").writeText(JSONObject()
            .put("completed",true).put("cases",cases).put("nativeCalls",DagrImageNative.eventInputValidationCount())
            .put("scope","Actual phone JNI differential against original Kotlin checks; no performance claim")
            .put("inputBitsUnchanged",true).put("errorClassAndMessageMatch",true).toString(2))
    }
}
