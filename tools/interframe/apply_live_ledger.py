"""Optional known-clock pairing and publication callbacks for paced replay evidence."""
from pathlib import Path
import argparse
import shutil


def main():
    p=argparse.ArgumentParser();p.add_argument('--destination',required=True)
    d=Path(p.parse_args().destination)
    assert (d/'interframe-rgb-prefetch-applied.txt').exists()
    flag=d/'interframe-live-ledger-applied.txt';assert not flag.exists()
    f=d/'app/src/main/java/com/example/handyevent/DagrLiveSession.kt'
    s=f.read_text(encoding='utf-8')
    changes=[('    private val prefetchRgb: Boolean = false,','''    private val prefetchRgb: Boolean = false,
    /** Optional established event-to-host clock; null retains declared approximate pairing. */
    private val eventStartHostNs: (DagrLiveWindow) -> Long? = { null },
    /** Lightweight publication observers; defaults perform no extra work. */
    private val onEventPublished: (DagrLiveResult,Long) -> Unit = { _,_ -> },
    private val onRgbPublished: (RgbDetectionObservation,Long) -> Unit = { _,_ -> },'''),
    ('val target = window.receivedNs - durationNs','val target = eventStartHostNs(window) ?: (window.receivedNs - durationNs)'),
    ('result = output; completedNs = nanoTime()','''result = output; completedNs = nanoTime()
                                runCatching { onEventPublished(output,completedNs) }'''),
    ('rgbOnlyResult=readyFrame.observation;rgbOnlyCompletedNs=nanoTime();rgbOnlyPublished++','''rgbOnlyResult=readyFrame.observation;rgbOnlyCompletedNs=nanoTime();rgbOnlyPublished++
                                        runCatching { onRgbPublished(readyFrame.observation,rgbOnlyCompletedNs) }''')]
    for a,b in changes:
        assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b,1)
    shutil.copy2(f,d/'interframe-original'/('before-live-ledger-'+f.name));f.write_text(s,encoding='utf-8')
    flag.write_text('Optional known replay clock plus actual publication timestamps.\n')
    print('Applied live publication ledger hooks')


if __name__=='__main__':main()
