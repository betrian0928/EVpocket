"""Boundary/tamper checks for scheduling diagnostic receipts. Synthetic clocks only."""
import copy
import json
from pathlib import Path
import unittest
from summarize_dagr_scheduling_hint import audit
from summarize_dagr_host_kernel_candidates import InvalidReceipt

class HintAuditTest(unittest.TestCase):
    def fixture(self):
        src=Path('docs/experiments/assets/2026-09-08-layer2-second-fused-first/dagr-gpu-candidates-20260907_175621.json')
        heads=json.loads(src.read_text(encoding='utf-8'))['untimedHeadComparisons'][0]['heads']
        d=dict(schemaVersion=1,benchmarkKind='scheduling_hint_diagnostic',completed=True,phase='complete',
            productionPerformanceAccepted=False,session='20260907_175621',nodes=125874,staticChannels=True,
            poolCandidates=False,layer2Mode=0,periodNs=200000000,targetNs=100000000,warmCountPerBlock=8,
            measuredCountPerBlock=24,orderName='abba',modeOrder=[False,True,True,False],threadId=10,
            fixture={'synthetic':True},savedRoi='synthetic-unit-fixture',blocks=[])
        for bi,enabled in enumerate(d['modeOrder']):
            b=dict(index=bi,enabled=enabled,completed=True,sessionCreated=enabled,sessionClosed=True,
                processImportanceBefore=100,processImportanceAfter=100,powerIsInteractiveBefore=True,powerIsInteractiveAfter=True,
                reportedWorkCount=32 if enabled else 0,samples=[],headComparisons=[copy.deepcopy(heads) for _ in range(32)])
            for i in range(32):
                wb=(bi*32+i+1)*200000000;cb=(bi*32+i+1)*50000000
                c=[1,wb,cb,cb+40000000,wb+100000000,1,wb+100000010,wb+100000020,wb+200000000,10]
                b['samples'].append(dict(index=i,warmup=i<8,clocks=c,callerWallNs=100000000,
                    callerThreadCpuNs=40000000,gpuNs=50000000,pipelineWallNs=99000000,observerNs=0,
                    hintOverheadNs=10,cycleNs=200000000,stages=[dict(stage='test',gpuNs=50000000)]))
            d['blocks'].append(b)
        return d
    def test_valid_diagnostic_is_not_production_acceptance(self):
        a=audit(self.fixture());self.assertTrue(a['diagnosticReceiptConsistent']);self.assertFalse(a['productionPerformanceAccepted'])
    def test_incomplete_or_changed_blocks_rejected(self):
        for action in [lambda d:d['blocks'].pop(),lambda d:d['blocks'][1].update(sessionClosed=False),
                       lambda d:d['blocks'][0].update(reportedWorkCount=32),lambda d:d.update(modeOrder=[True]*4),
                       lambda d:d.update(targetNs=50000000),lambda d:d.update(productionPerformanceAccepted=True)]:
            d=self.fixture();action(d)
            with self.assertRaises(InvalidReceipt):audit(d)
    def test_foreground_schema_requires_visible_activity_and_process_state(self):
        d=self.fixture();d.update(schemaVersion=2,foregroundHarness=True)
        for b in d['blocks']:b.update(activityResumedBefore=True,activityResumedAfter=True)
        self.assertTrue(audit(d)['foregroundHarness'])
        for field,value in [('activityResumedBefore',False),('activityResumedAfter',None),
                            ('processImportanceBefore',125),('processImportanceAfter',125),
                            ('powerIsInteractiveAfter',False)]:
            broken=copy.deepcopy(d);broken['blocks'][1][field]=value
            with self.assertRaises(InvalidReceipt):audit(broken)
        broken=copy.deepcopy(d);broken['schemaVersion']=1
        with self.assertRaises(InvalidReceipt):audit(broken)
    def test_clock_warmup_thermal_and_head_tamper_rejected(self):
        for field,value in [('warmup',False),('callerWallNs',1),('gpuNs',50000001),('observerNs',1),('cycleNs',100000000)]:
            d=self.fixture();d['blocks'][0]['samples'][0][field]=value
            with self.assertRaises(InvalidReceipt):audit(d)
        d=self.fixture();d['blocks'][1]['samples'][8]['clocks'][5]=3
        with self.assertRaises(InvalidReceipt):audit(d)
        d=self.fixture();d['blocks'][0]['headComparisons'][0][0]['cls']['changedBits']=1
        with self.assertRaises(InvalidReceipt):audit(d)
if __name__=='__main__':unittest.main()
