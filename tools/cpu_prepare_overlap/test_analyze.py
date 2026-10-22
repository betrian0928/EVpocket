"""Synthetic audit records test evidence guards, not performance."""
import unittest
from analyze import HEAD,summarize
from analyze_combo import summarize as combo_summary

def fixture(combo=False):
    order=[0,1,3,2] if combo else [0,1,2]
    r=dict(schemaVersion=2 if combo else 1,completed=True,debuggable=False,productionPerformanceAccepted=False,
        headSha256=HEAD,nodes=70773,minimumPeriodNs=50_000_000,order=order,blocks=[],tid=42,
        label='synthetic',warmupsPerBlock=1,samplesPerBlock=2)
    tick=1_000_000_000;usage=[0]*10
    for bi,mode in enumerate(order):
        state=dict(importance=100,resumed=True,interactive=True,thermal=0,tid=42,nice=-8,epoch=1)
        b=dict(index=bi,mode=mode,completed=True,headSha256=HEAD,allHeadsBitExact=True,
            foregroundBefore=state.copy(),foregroundAfter=state.copy(),usageBefore=usage.copy(),samples=[])
        if combo:
            b.update(reuseBefore=[0]*13,reuseAfter=[0]*13)
            if mode&1:b['reuseAfter'][3]=b['reuseAfter'][5]=3
        ahead=mode>=2 if combo else mode>0
        for i in range(3):
            if ahead:
                for k in range(3):usage[k]+=1
                usage[5:]=[3_000_000,200_000,70773,0,2 if combo else mode]
            b['samples'].append(dict(index=i,warmup=i==0,startNs=tick,endNs=tick+40_000_000,
                callerWallNs=40_000_000,pipelineWallNs=39_000_000,threadCpuNs=15_000_000,gpuNs=10_000_000,
                cycleNs=50_000_000,thermalBefore=0,thermalAfter=0,usage=usage.copy(),
                stages=[dict(name='block1',wallNs=20_000_000,gpuNs=10_000_000)]))
            tick+=60_000_000
        r['blocks'].append(b)
    return r

class Audits(unittest.TestCase):
    def test_known_summaries(self):
        for combo,fn in [(False,summarize),(True,combo_summary)]:
            self.assertEqual(40,fn(fixture(combo))['blocks'][0]['callerWallMs']['median'])
    def test_inactive_candidate_rejected(self):
        for combo,fn in [(False,summarize),(True,combo_summary)]:
            r=fixture(combo);r['blocks'][-1]['samples'][1]['usage'][2]-=1
            with self.assertRaises(AssertionError):fn(r)
    def test_reuse_missing_rejected(self):
        r=fixture(True);r['blocks'][1]['reuseAfter'][5]=0
        with self.assertRaises(AssertionError):combo_summary(r)
    def test_bad_identity_rejected(self):
        for key,value in [('completed',False),('debuggable',True),('headSha256','0'*64)]:
            r=fixture();r[key]=value
            with self.assertRaises(AssertionError):summarize(r)
    def test_thermal_lifecycle_and_loss_rejected(self):
        for issue in ('thermal','lifecycle','missing'):
            r=fixture();b=r['blocks'][0]
            if issue=='thermal':b['samples'][1]['thermalAfter']=3
            if issue=='lifecycle':b['foregroundAfter']['epoch']=2
            if issue=='missing':b['samples'].pop()
            with self.assertRaises(AssertionError):summarize(r)
    def test_gpu_double_count_rejected(self):
        r=fixture();r['blocks'][0]['samples'][1]['gpuNs']+=1
        with self.assertRaises(AssertionError):summarize(r)

if __name__=='__main__':unittest.main()
