package com.example.handyevent

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/**
 * The selector's contract: exactly one algorithm consumes the event stream, and switching
 * away from one actually stops it.
 *
 * This is worth a test rather than an inspection because the failure is silent and expensive.
 * The repository dispatches to its listeners in a plain loop on the USB decode thread, so a
 * second engine left subscribed does not merely waste work -- it steals decode-thread time
 * from capture, which shows up as dropped events and heat rather than as anything that looks
 * like a bug in the algorithm.
 */
@RunWith(AndroidJUnit4::class)
class AlgorithmModeControllerTest {
    private val target = InstrumentationRegistry.getInstrumentation().targetContext

    private fun settle(timeoutMs: Long = 15_000) {
        val deadline = System.currentTimeMillis() + timeoutMs
        while (System.currentTimeMillis() < deadline) {
            val phase = AlgorithmModeController.state.value.phase
            if (phase != AlgorithmPhase.LOADING) return
            Thread.sleep(50)
        }
        throw AssertionError("mode change did not settle within ${timeoutMs}ms")
    }

    @After
    fun turnEverythingOff() {
        AlgorithmModeController.select(AlgorithmMode.OFF, target)
        runCatching { settle() }
    }

    @Test
    fun modesAreMutuallyExclusiveAndActuallyStop() {
        val context = InstrumentationRegistry.getInstrumentation().context
        assumeTrue(MosGolden.MISSING, MosGolden.isAvailable(context))
        val packFile = File(target.getExternalFilesDir(null), MosLiveEngine.WEIGHT_FILE)
        if (!packFile.isFile) packFile.writeBytes(MosGolden.load(context).pack)
        val repo = EventStreamRepository.get()

        AlgorithmModeController.select(AlgorithmMode.DETECTION, target)
        settle()
        assertEquals(AlgorithmMode.DETECTION, AlgorithmModeController.state.value.mode)
        assertNotNull("detection did not start", repo.mosLive)
        assertNull("the lite engine must not be running alongside", repo.sslaLive)

        AlgorithmModeController.select(AlgorithmMode.VIBRATION, target)
        settle()
        assertNull("switching to vibration must stop the detector", repo.mosLive)
        assertNull(repo.sslaLive)
        assertEquals(AlgorithmMode.VIBRATION, AlgorithmModeController.state.value.mode)

        AlgorithmModeController.select(AlgorithmMode.OFF, target)
        settle()
        assertNull(repo.mosLive)
        assertNull(repo.sslaLive)
        assertEquals(
            "vibration must actually be off, not merely deselected",
            AlgorithmPhase.OFF,
            MainActivity.ensureSharedAlgorithms(target).status.value.phase
        )
    }

    @Test
    fun switchingAwayDuringStartupLeavesNothingBehind() {
        val context = InstrumentationRegistry.getInstrumentation().context
        assumeTrue(MosGolden.MISSING, MosGolden.isAvailable(context))
        val packFile = File(target.getExternalFilesDir(null), MosLiveEngine.WEIGHT_FILE)
        if (!packFile.isFile) packFile.writeBytes(MosGolden.load(context).pack)
        val repo = EventStreamRepository.get()

        // Detection takes a few hundred milliseconds to build a Vulkan device and parse the
        // weight pack. Switching off inside that window is the case where an engine can be
        // published after the thing that would have closed it has already run.
        AlgorithmModeController.select(AlgorithmMode.DETECTION, target)
        Thread.sleep(20)
        AlgorithmModeController.select(AlgorithmMode.OFF, target)
        settle()
        Thread.sleep(500)   // give any orphaned start a chance to publish itself
        Log.i(
            "AlgoMode",
            "after start-then-cancel: mode=${AlgorithmModeController.state.value.mode} " +
                "mos=${repo.mosLive != null} ssla=${repo.sslaLive != null}"
        )
        assertNull("an engine outlived the selection that asked for it", repo.mosLive)
        assertNull(repo.sslaLive)
        assertEquals(AlgorithmMode.OFF, AlgorithmModeController.state.value.mode)
    }

    @Test
    fun resyncDerivesTheModeFromWhatIsActuallyRunning() {
        val repo = EventStreamRepository.get()
        AlgorithmModeController.select(AlgorithmMode.OFF, target)
        settle()

        // Something else turns vibration on behind the selector's back, the way the thermal
        // listener turns it off.
        MainActivity.ensureSharedAlgorithms(target).enable()
        Thread.sleep(300)
        AlgorithmModeController.resync(target)
        assertEquals(AlgorithmMode.VIBRATION, AlgorithmModeController.state.value.mode)
        assertNull(repo.mosLive)

        AlgorithmModeController.select(AlgorithmMode.OFF, target)
        settle()
        AlgorithmModeController.resync(target)
        assertEquals(AlgorithmMode.OFF, AlgorithmModeController.state.value.mode)
    }
}
