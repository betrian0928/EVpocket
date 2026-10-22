"""Rebase the completed pool preparation candidate onto our private prefix implementation.

Reads the CPU task's published patch/header; never edits that task's files.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil


def once(s,a,b):
    assert s.count(a)==1,repr(a[:120])
    return s.replace(a,b)


def main():
    p=argparse.ArgumentParser();p.add_argument('--build',type=Path,default=Path('E:/BuildTemp/handyevent-interframe-0909-01a07ea2'))
    root=p.parse_args().build;assert (root/'interframe-source-manifest.json').exists()
    flag=root/'interframe-pool-ahead-applied.json';assert not flag.exists()
    source=Path(__file__).resolve().parents[1]/'cpu_prepare_overlap'
    patch=(source/'implementation.patch').read_text(encoding='utf-8')
    files={}; skipped=[]
    for section in patch.split('--- a/')[1:]:
        relative=section.splitlines()[0]
        s=(root/relative).read_text(encoding='utf-8')
        for hunk in re.split(r'^@@[^\n]*\n',section,flags=re.M)[1:]:
            lines=hunk.splitlines(keepends=True)
            old=''.join(x[1:] for x in lines if x.startswith((' ','-')))
            new=''.join(x[1:] for x in lines if x.startswith((' ','+')))
            if s.count(old)==1:s=s.replace(old,new);continue
            skipped.append(relative+': '+old[:65])
            if relative.endswith('dagr_engine.cpp') and 'const auto tapsStart' in old:
                addition=new[new.index('        const bool preparedAhead'):new.index('            const auto prepared =')]
                s=once(s,'        if (fusedPoolTapPrepare_) {\n',addition)
            elif relative.endswith('dagr_engine.cpp') and 'if (!fusedPoolTapPrepare_)' in old:
                s=once(s,'        if (!fusedPoolTapPrepare_ || saved > 0) {',
                    '        if ((!fusedPoolTapPrepare_ || saved > 0) && !preparedAhead) {')
            elif relative.endswith('dagr_engine.cpp') and 'Java_com_example_handyevent_DagrGraphNative_setPoolPrepareAheadMode' in new:
                assert 'Java_com_example_handyevent_DagrGraphNative_setPoolPrepareAheadMode' not in s
                s+='\n'+new[new.index('extern "C" JNIEXPORT jboolean'):]
            elif relative.endswith('DagrEventPipeline.kt') and 'poolPrepareAheadMode: Int' in new:
                s=once(s,'        block1GpuPrepareMode: Boolean = false,',
                    '        block1GpuPrepareMode: Boolean = false,\n        poolPrepareAheadMode: Int = 0,')
            elif relative.endswith('DagrEventPipeline.kt') and 'DagrGraphNative.setPoolPrepareAheadMode(0)' in new:
                s=once(s,'        } finally {\n            currentObserver = null',
                    '        } finally {\n            DagrGraphNative.setPoolPrepareAheadMode(0)\n            currentObserver = null')
                s=once(s,'directInput: Boolean, fusedPrepare: Boolean, specializedPrepare: Boolean, pixelCache: Boolean): Graph {',
                    'directInput: Boolean, fusedPrepare: Boolean, specializedPrepare: Boolean, pixelCache: Boolean, nextFeature: DagrFeatureMap?): Graph {')
            elif relative.endswith('DagrEventPipeline.kt') and 'armPoolPrepareAhead' in new:
                anchor='            val out = if (bridge && currentObserver == null) FloatArray(0) else FloatArray(Math.multiplyExact(n, 16))'
                s=once(s,anchor,'            if(nextFeature != null) native(DagrGraphNative.armPoolPrepareAhead(nextFeature.values,pos,n,\n'
                    '                nextFeature.channels,nextFeature.height,nextFeature.width), "snapshot pool preparation inputs")\n'+anchor)
            else:raise AssertionError('Unreviewed conflict: '+relative+'\n'+old)
        if relative.endswith('dagr_engine.cpp'):
            # Ahead consumes and copies ALL taps, even if the sampler later reuses an
            # event prefix. Account for actual host tap writes, not only suffix writes.
            s=once(s,'static_cast<uint64_t>(preparedNodes) * sizeof(dagr_image_gpu::TapRecord)',
                'static_cast<uint64_t>(preparedAhead ? nodeCount : preparedNodes) * sizeof(dagr_image_gpu::TapRecord)')
        files[root/relative]=s
    header=source/'source/dagr_pool_prepare_ahead.h'
    dest=root/'app/src/main/cpp/dagr_pool_prepare_ahead.h';assert not dest.exists()
    # All matching/shape checks finish before touching our private source.
    for path,s in files.items():
        shutil.copy2(path,root/'interframe-original'/('before-pool-ahead-'+path.name))
        path.write_text(s,encoding='utf-8')
    shutil.copy2(header,dest)
    flag.write_text(json.dumps(dict(sourcePatchSha256=hashlib.sha256((source/'implementation.patch').read_bytes()).hexdigest(),
        sourceHeaderSha256=hashlib.sha256(header.read_bytes()).hexdigest(),reviewedRebaseConflicts=skipped),indent=2))
    print(json.dumps(dict(appliedFiles=len(files)+1,reviewedConflicts=skipped)))


if __name__=='__main__':main()
