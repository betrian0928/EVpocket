package com.example.handyevent

import android.app.Activity
import android.os.Bundle
import android.view.Gravity
import android.view.WindowManager
import android.widget.TextView

/** Debug-only foreground host: no camera, network, model or live-session ownership. */
class DagrBenchmarkActivity : Activity() {
    companion object {
        @Volatile var resumed = false
            private set
        @Volatile var lifecycleEpoch = 0L
            private set
    }
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContentView(TextView(this).apply {
            text = "正在回放性能测试\n完成后自动返回"
            gravity = Gravity.CENTER
            textSize = 18f
            setTextColor(android.graphics.Color.WHITE)
            setBackgroundColor(android.graphics.Color.BLACK)
        })
    }
    override fun onResume() { super.onResume(); lifecycleEpoch++; resumed = true }
    override fun onPause() { resumed = false; lifecycleEpoch++; super.onPause() }
}
