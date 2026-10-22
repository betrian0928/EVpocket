"""Candidate: use causal ready RGB features and bypass the busy CNN staging worker."""
import argparse
from pathlib import Path
import shutil


def once(s,a,b):
    assert s.count(a)==1,a[:100]
    return s.replace(a,b)


def main():
    p=argparse.ArgumentParser();p.add_argument('--build',type=Path,default=Path('E:/BuildTemp/handyevent-interframe-0909-01a07ea2'))
    root=p.parse_args().build
    assert (root/'interframe-source-manifest.json').is_file()
    flag=root/'interframe-ready-rgb-events-applied.txt';assert not flag.exists()
    path=root/'app/src/main/java/com/example/handyevent/DagrLiveSession.kt'
    s=path.read_text(encoding='utf-8')
    s=once(s,'    private val onRgbPublished: (RgbDetectionObservation,Long) -> Unit = { _,_ -> },',
        '''    private val onRgbPublished: (RgbDetectionObservation,Long) -> Unit = { _,_ -> },
    /** Experimental: ready features can serve events while a newer CNN is running. */
    private val readyRgbEvents: Boolean = false,''')
    s=once(s,'                                    val image = if(interframePeriodUs < DagrLiveWindowBuilder.WINDOW_US) {',
        '''                                    val image = if(prefetchRgb && readyRgbEvents) {
                                        // A newer captured image is not usable until its CNN finishes.
                                        // Re-evaluate each prefix; changing the frame invalidates the
                                        // processor's event prefix cache via its existing identity check.
                                        val causal=images.filter { it.pairingTime<=target }
                                        val ready=causal.filter { preparedRgbFrames[it.frame]?.roi==task.roi }
                                        pairedPrefixEpoch=epoch
                                        pairedPrefixImage=(ready.maxByOrNull { it.pairingTime }
                                            ?: causal.maxByOrNull { it.pairingTime })
                                        pairedPrefixImage
                                    } else if(interframePeriodUs < DagrLiveWindowBuilder.WINDOW_US) {''')
    s=once(s,'''    private fun scheduleInterframeRgbLocked() {
        if(closed || paused || error!=null || prefetchRunning)return''',
        '''    private fun scheduleInterframeRgbLocked() {
        if(closed || paused || error!=null)return
        // No model operation occurs here. Immutable, completed RGB arrays can be
        // handed to the independent event worker even while the CNN worker is busy.
        if(readyRgbEvents && nextInferenceNs<=nanoTime()) {
            val candidate=pending?.takeUnless { rgbStageSlotFullLocked() }
            val ready=candidate?.second?.let { w -> preparedRgbFrames[w.frame]?.takeIf { it.roi==w.roi } }
            if(candidate!=null && ready!=null && admissibleLocked(candidate.first,candidate.second)) {
                pending=null
                val now=nanoTime()
                val output=DagrLiveRgbStage(candidate.second,ready.input,ready.image,
                    now,now,now,ready.qnnPostRunMode,true,ready.readyNs)
                rgbStagesPrepared++
                if(staged!=null) { droppedWindows++;windowsReplaced++;stagedReplaced++ }
                staged=candidate.first to output
                scheduleEventLocked();trimPreparedRgbLocked()
            }
        }
        if(prefetchRunning)return''')
    runtime=root/'app/src/main/java/com/example/handyevent/DagrLiveRuntime.kt'
    runtime_text=once(runtime.read_text(encoding='utf-8'),'interframePeriodUs=10_000L,prefetchRgb=true)',
        'interframePeriodUs=10_000L,prefetchRgb=true,readyRgbEvents=true)')
    shutil.copy2(path,root/'interframe-original/before-ready-rgb-events-DagrLiveSession.kt')
    shutil.copy2(runtime,root/'interframe-original/before-ready-rgb-events-DagrLiveRuntime.kt')
    path.write_text(s,encoding='utf-8')
    runtime.write_text(runtime_text,encoding='utf-8')
    flag.write_text('readyRgbEvents: constructor default false, isolated experimental runtime true after mobile parity and timing checks. Original thermal and input contracts.\n')
    print('Applied opt-in ready RGB event scheduling candidate')


if __name__=='__main__':main()
