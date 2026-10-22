package com.example.handyevent

import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Test
import org.junit.runner.RunWith

/** Separate runner prevents the diagnostic observer from entering acceptance runs. */
@RunWith(AndroidJUnit4::class)
class DagrKernelReplayStageProbeDeviceTest {
    @Test fun fullRawLayer2StageProbe() = DagrKernelReplayAcceptanceDeviceTest().fullRawLayer2StageProbe()
}
