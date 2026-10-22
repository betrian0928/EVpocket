package com.example.handyevent

import android.os.Build
import android.os.PerformanceHintManager
import android.os.Process
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONObject
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/** Capability read only: does not report work, boost clocks or change production policy. */
@RunWith(AndroidJUnit4::class)
class DagrPerformanceHintCapabilityDeviceTest {
    @Test fun readHintCapability() {
        val context=InstrumentationRegistry.getInstrumentation().targetContext
        val report=JSONObject().put("schemaVersion",1).put("sdk",Build.VERSION.SDK_INT)
            .put("threadId",Process.myTid()).put("nice",Process.getThreadPriority(Process.myTid()))
            .put("targetNs",50_000_000L).put("workReported",false)
        if(Build.VERSION.SDK_INT>=31) {
            val manager=context.getSystemService(PerformanceHintManager::class.java)
            report.put("managerAvailable",manager!=null)
            manager?.let {
                report.put("preferredUpdateRateNs",it.preferredUpdateRateNanos)
                val session=it.createHintSession(intArrayOf(Process.myTid()),50_000_000L)
                report.put("sessionSupported",session!=null)
                session?.close()
            }
        } else report.put("sessionSupported",false)
        File(context.filesDir,"dagr-performance-hint-capability.json").writeText(report.toString(2))
    }
}
