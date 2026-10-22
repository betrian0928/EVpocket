package com.example.handyevent

import android.widget.TextView
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class PreviewCallbackLifecycleDeviceTest {
    @Test fun savedSettingsCallbackCannotAccessDestroyedPreviewOnRecreation() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        assertFalse("Unlock the phone before UI lifecycle checks",
            context.getSystemService(android.app.KeyguardManager::class.java).isKeyguardLocked)
        var oldCallback: ((String) -> Unit)? = null
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity {
                it.window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                oldCallback = it.onConnStatus
                assertNotNull(oldCallback)
                it.showSettings()
                it.supportFragmentManager.executePendingTransactions()
                assertTrue(it.supportFragmentManager.fragments.any { fragment ->
                    fragment is SettingsFragment && fragment.view != null })
            }
            // Settings.onDestroyView restores and invokes its saved Preview callback.
            // Preview may already have been destroyed/detached by FragmentManager.
            scenario.recreate()
            scenario.onActivity {
                val label = it.findViewById<TextView>(R.id.tvConnStatus)
                val before = label.text.toString()
                oldCallback!!.invoke("late callback from destroyed preview")
                assertEquals(before, label.text.toString())
            }
        }
    }
}
