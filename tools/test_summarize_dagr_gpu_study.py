"""Receipt-integrity checks using a transformed local fixture, never new device evidence."""
import copy
import json
from pathlib import Path
import unittest
from summarize_dagr_gpu_study import analyze, InvalidReceipt, MODE_KEYS, MASKS


class ReceiptIntegrityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        path = root/'docs/experiments/assets/2026-09-08-host-kernel-buffered-v2/dagr-host-prepare-candidates.json'
        d = json.loads(path.read_text(encoding='utf-8'))
        d.update(schemaVersion=2, benchmarkKind='gpu_candidates', detailedKernelProfiling=False,
                 requestedCandidates=['conv1_64'],completedRunCount=50,
                 fusedBlock1Prepare=False,fusedPoolTapPrepare=False)
        d.update(headBitExactRequired=True,referenceMode=dict(zip(MODE_KEYS,(False,128,128,False))),
                 candidateModes={'conv1_64':dict(zip(MODE_KEYS,MASKS['conv1_64']))})
        d['stageComparisons'] = [r for r in d['stageComparisons'] if r['arm'] in ('baseline_repeat_0','baseline_repeat_1','block1_prepare')]
        d['untimedHeadComparisons'] = [r for r in d['untimedHeadComparisons'] if r['arm'] in ('baseline_repeat_0','baseline_repeat_1','block1_prepare')]
        for r in d['stageComparisons']+d['untimedHeadComparisons']:
            if r['arm'] == 'block1_prepare':
                r['arm'] = 'conv1_64'
        d['pairedSamples'] = [p for p in d['pairedSamples'] if p['candidate'] == 'block1_prepare']
        for p in d['pairedSamples']:
            p['candidate'] = 'conv1_64'
            for s in p['samples']:
                s.update(graphFixedSpiral=False,conv1Lanes=64 if s['enabled'] else 128,conv2Lanes=128,
                         vectorizedBlockValidation=False)
        d['bufferedBatches'] = [b for b in d['bufferedBatches'] if b['label'] == 'block1_prepare']
        d['bufferedBatches'][0]['label'] = 'conv1_64'
        cls.fixture = d

    @staticmethod
    def add_batch_modes(d):
        for batch in d['bufferedBatches']:
            mode = d['candidateModes'][batch['label']]
            batch['referenceMode'] = copy.deepcopy(d['referenceMode'])
            batch['candidateMode'] = copy.deepcopy(mode)
            batch['block1StaticChannels'] = mode['block1StaticChannels']
            if d['schemaVersion'] >= 4:
                batch['vectorizedPoolEventValidation'] = mode['vectorizedPoolEventValidation']
            if d['schemaVersion'] >= 5:
                batch['basePreset'] = d['basePreset']

    def test_valid_buffered_integrity(self):
        result = analyze(copy.deepcopy(self.fixture),iterations=20)
        self.assertTrue(result['validatedCompleteReceipt'])
        self.assertEqual(result['acceptanceDecision'],'not_evaluated')

    def test_rejects_changed_raw_clock(self):
        d = copy.deepcopy(self.fixture)
        d['bufferedBatches'][0]['wallBeginNs'][2] += 1
        with self.assertRaisesRegex(InvalidReceipt,'Raw clock'):
            analyze(d,iterations=20)

    def test_rejects_confounding_cpu_toggle(self):
        d = copy.deepcopy(self.fixture)
        d['pairedSamples'][0]['samples'][1]['vectorizedBlockValidation'] = True
        with self.assertRaisesRegex(InvalidReceipt,'mask'):
            analyze(d,iterations=20)

    def test_rejects_changed_head_bits(self):
        d = copy.deepcopy(self.fixture)
        d['pairedSamples'][0]['samples'][0]['heads'][0]['cls'].update(changedBits=1,bitExact=False)
        with self.assertRaises(InvalidReceipt):
            analyze(d,iterations=20)

    def test_rejects_incomplete_and_synthetic_receipts(self):
        for field,value in [('completed',False),('synthetic',True)]:
            d = copy.deepcopy(self.fixture); d[field] = value
            with self.assertRaises(InvalidReceipt):
                analyze(d,iterations=20)

    def test_v3_requires_explicit_static_mode(self):
        d = copy.deepcopy(self.fixture)
        d.update(schemaVersion=3,block1StaticChannels=False)
        d['referenceMode']['block1StaticChannels'] = False
        for p in d['pairedSamples']:
            for s in p['samples']:
                s['block1StaticChannels'] = False
        self.add_batch_modes(d)
        self.assertTrue(analyze(d,iterations=20)['validatedCompleteReceipt'])
        del d['pairedSamples'][0]['samples'][0]['block1StaticChannels']
        with self.assertRaisesRegex(InvalidReceipt,'mask'):
            analyze(d,iterations=20)

    def test_v4_requires_explicit_pool_mode(self):
        d = copy.deepcopy(self.fixture)
        d.update(schemaVersion=4,block1StaticChannels=False,vectorizedPoolEventValidation=False)
        for mode in [d['referenceMode'], *d['candidateModes'].values()]:
            mode.update(block1StaticChannels=False,vectorizedPoolEventValidation=False)
        for p in d['pairedSamples']:
            for s in p['samples']:
                s.update(block1StaticChannels=False,vectorizedPoolEventValidation=False)
        self.add_batch_modes(d)
        self.assertTrue(analyze(d,iterations=20)['validatedCompleteReceipt'])
        d['pairedSamples'][0]['samples'][0]['vectorizedPoolEventValidation'] = True
        with self.assertRaisesRegex(InvalidReceipt,'mask'):
            analyze(d,iterations=20)

    def static_fixture(self):
        d = copy.deepcopy(self.fixture)
        d.update(schemaVersion=5,basePreset='static',block1StaticChannels=True,
                 vectorizedPoolEventValidation=False,requestedCandidates=['block1_finite_neon'])
        reference = dict(zip(MODE_KEYS,(False,128,128,False,True,False)))
        candidate = dict(reference,vectorizedBlockValidation=True)
        d['referenceMode'] = reference
        d['candidateModes'] = {'block1_finite_neon':candidate}
        for r in d['stageComparisons']+d['untimedHeadComparisons']:
            if r['arm'] == 'conv1_64': r['arm'] = 'block1_finite_neon'
        d['bufferedBatches'][0]['label'] = 'block1_finite_neon'
        for p in d['pairedSamples']:
            p['candidate'] = 'block1_finite_neon'
            for s in p['samples']: s.update(candidate if s['enabled'] else reference)
        self.add_batch_modes(d)
        return d

    def test_v5_static_reference_and_incremental_candidate(self):
        d = self.static_fixture()
        result = analyze(d,iterations=20)
        self.assertTrue(result['validatedCompleteReceipt'])
        self.assertEqual(result['basePreset'],'static')
        self.assertTrue(result['referenceMode']['block1StaticChannels'])
        d['pairedSamples'][0]['samples'][0]['block1StaticChannels'] = False
        with self.assertRaisesRegex(InvalidReceipt,'mask'):
            analyze(d,iterations=20)

    def v6_fixture(self, candidate):
        d = self.static_fixture()
        d.update(schemaVersion=6,poolTapCache=False,layer2Mode=0,requestedCandidates=[candidate])
        reference = dict(d['referenceMode'],poolTapCache=False,layer2Mode=0)
        mode = dict(reference,vectorizedBlockValidation=False,poolTapCache=candidate == 'pool1_tap_cache',
                    layer2Mode={'pool1_tap_cache':0,'layer2_static':1,'layer2_packed':2}[candidate])
        d['referenceMode'] = reference; d['candidateModes'] = {candidate:mode}
        for row in d['stageComparisons']+d['untimedHeadComparisons']:
            if row['arm'] == 'block1_finite_neon': row['arm'] = candidate
        for pair in d['pairedSamples']:
            pair['candidate'] = candidate
            for row in pair['samples']: row.update(mode if row['enabled'] else reference)
        batch = d['bufferedBatches'][0]; batch['label'] = candidate
        self.add_batch_modes(d)
        batch.update(actualUsageBefore=[10,20,30],actualUsageAfter=[10,20,30])
        batch['actualUsageAfter'][mode['layer2Mode']] += 24
        return d

    def test_v6_actual_activation_and_full_modes_required(self):
        for candidate in ('pool1_tap_cache','layer2_static','layer2_packed'):
            d = self.v6_fixture(candidate)
            self.assertTrue(analyze(d,iterations=20)['validatedCompleteReceipt'])
            for i in range(3):
                broken = copy.deepcopy(d); broken['bufferedBatches'][0]['actualUsageAfter'][i] += 1
                with self.assertRaisesRegex(InvalidReceipt,'activation'): analyze(broken,iterations=20)
            del d['pairedSamples'][0]['samples'][0]['layer2Mode']
            with self.assertRaisesRegex(InvalidReceipt,'mask'): analyze(d,iterations=20)

    def test_v7_borrow_activation_and_explicit_mask(self):
        d = self.v6_fixture('pool1_tap_cache')
        d.update(schemaVersion=7,residentPoolEvents=False,requestedCandidates=['pool1_borrow_events'])
        reference = dict(d['referenceMode'],residentPoolEvents=False)
        mode = dict(reference,residentPoolEvents=True)
        d['referenceMode'] = reference
        d['candidateModes'] = {'pool1_borrow_events':mode}
        for row in d['stageComparisons'] + d['untimedHeadComparisons']:
            if row['arm'] == 'pool1_tap_cache': row['arm'] = 'pool1_borrow_events'
        for pair in d['pairedSamples']:
            pair['candidate'] = 'pool1_borrow_events'
            for row in pair['samples']: row.update(mode if row['enabled'] else reference)
        batch = d['bufferedBatches'][0]
        batch.update(label='pool1_borrow_events',actualUsageBefore=[10,20,30,40],
                     actualUsageAfter=[10,20,30,64])
        self.add_batch_modes(d)
        self.assertTrue(analyze(d,iterations=20)['validatedCompleteReceipt'])
        for i in range(4):
            broken = copy.deepcopy(d); broken['bufferedBatches'][0]['actualUsageAfter'][i] += 1
            with self.assertRaisesRegex(InvalidReceipt,'activation'): analyze(broken,iterations=20)
        del d['pairedSamples'][0]['samples'][0]['residentPoolEvents']
        with self.assertRaisesRegex(InvalidReceipt,'mask'): analyze(d,iterations=20)

    def test_v8_fused_layer2_requires_own_activation_counter(self):
        d = self.v6_fixture('layer2_static')
        d.update(schemaVersion=8,residentPoolEvents=False,requestedCandidates=['layer2_fused'])
        reference = dict(d['referenceMode'],residentPoolEvents=False)
        mode = dict(reference,layer2Mode=3)
        d['referenceMode'] = reference; d['candidateModes'] = {'layer2_fused':mode}
        for row in d['stageComparisons'] + d['untimedHeadComparisons']:
            if row['arm'] == 'layer2_static': row['arm'] = 'layer2_fused'
        for pair in d['pairedSamples']:
            pair['candidate'] = 'layer2_fused'
            for row in pair['samples']: row.update(mode if row['enabled'] else reference)
        batch = d['bufferedBatches'][0]
        batch.update(label='layer2_fused',actualUsageBefore=[10,20,30,40,50],
                     actualUsageAfter=[10,20,30,40,74])
        self.add_batch_modes(d)
        self.assertTrue(analyze(d,iterations=20)['validatedCompleteReceipt'])
        for i in range(5):
            broken = copy.deepcopy(d); broken['bufferedBatches'][0]['actualUsageAfter'][i] += 1
            with self.assertRaisesRegex(InvalidReceipt,'activation'): analyze(broken,iterations=20)

    def test_v9_validated_handoff_mask_and_activation(self):
        d = self.v6_fixture('pool1_tap_cache')
        d.update(schemaVersion=9,residentPoolEvents=False,validatedPoolHandoff=False,
                 requestedCandidates=['pool1_validated_handoff'])
        reference = dict(d['referenceMode'],residentPoolEvents=False,validatedPoolHandoff=False)
        mode = dict(reference,validatedPoolHandoff=True)
        d['referenceMode'] = reference; d['candidateModes'] = {'pool1_validated_handoff':mode}
        for row in d['stageComparisons'] + d['untimedHeadComparisons']:
            if row['arm'] == 'pool1_tap_cache': row['arm'] = 'pool1_validated_handoff'
        for pair in d['pairedSamples']:
            pair['candidate'] = 'pool1_validated_handoff'
            for row in pair['samples']: row.update(mode if row['enabled'] else reference)
        batch = d['bufferedBatches'][0]
        batch.update(label='pool1_validated_handoff',actualUsageBefore=[10,20,30,40,50,60],
                     actualUsageAfter=[10,20,30,40,50,84])
        self.add_batch_modes(d)
        self.assertTrue(analyze(d,iterations=20)['validatedCompleteReceipt'])
        for i in range(6):
            broken = copy.deepcopy(d); broken['bufferedBatches'][0]['actualUsageAfter'][i] += 1
            with self.assertRaisesRegex(InvalidReceipt,'activation'): analyze(broken,iterations=20)
        del d['pairedSamples'][0]['samples'][0]['validatedPoolHandoff']
        with self.assertRaisesRegex(InvalidReceipt,'mask'): analyze(d,iterations=20)

    def test_v10_input_validation_activation_and_mask(self):
        d = self.v6_fixture('pool1_tap_cache')
        d.update(schemaVersion=10,residentPoolEvents=False,validatedPoolHandoff=False,nativeInputValidation=False,
                 requestedCandidates=['native_input_validation'])
        reference = dict(d['referenceMode'],residentPoolEvents=False,validatedPoolHandoff=False,nativeInputValidation=False)
        mode = dict(reference,nativeInputValidation=True)
        d['referenceMode'] = reference; d['candidateModes'] = {'native_input_validation':mode}
        for row in d['stageComparisons'] + d['untimedHeadComparisons']:
            if row['arm'] == 'pool1_tap_cache': row['arm'] = 'native_input_validation'
        for pair in d['pairedSamples']:
            pair['candidate'] = 'native_input_validation'
            for row in pair['samples']: row.update(mode if row['enabled'] else reference)
        batch = d['bufferedBatches'][0]
        batch.update(label='native_input_validation',actualUsageBefore=[10,20,30,40,50,60],
                     actualUsageAfter=[10,20,30,40,50,60],inputValidationUsageBefore=100,inputValidationUsageAfter=124)
        self.add_batch_modes(d)
        self.assertTrue(analyze(d,iterations=20)['validatedCompleteReceipt'])
        broken = copy.deepcopy(d); broken['bufferedBatches'][0]['inputValidationUsageAfter'] += 1
        with self.assertRaisesRegex(InvalidReceipt,'activation'): analyze(broken,iterations=20)
        del d['pairedSamples'][0]['samples'][0]['nativeInputValidation']
        with self.assertRaisesRegex(InvalidReceipt,'mask'): analyze(d,iterations=20)

    def test_v11_vec4_requires_own_activation_and_explicit_mode(self):
        d = self.v6_fixture('pool1_tap_cache')
        d.update(schemaVersion=11,residentPoolEvents=False,validatedPoolHandoff=False,nativeInputValidation=False,
                 requestedCandidates=['layer2_vec4'])
        reference = dict(d['referenceMode'],residentPoolEvents=False,validatedPoolHandoff=False,nativeInputValidation=False)
        mode = dict(reference,layer2Mode=4)
        d['referenceMode'] = reference; d['candidateModes'] = {'layer2_vec4':mode}
        for row in d['stageComparisons'] + d['untimedHeadComparisons']:
            if row['arm'] == 'pool1_tap_cache': row['arm'] = 'layer2_vec4'
        for pair in d['pairedSamples']:
            pair['candidate'] = 'layer2_vec4'
            for row in pair['samples']: row.update(mode if row['enabled'] else reference)
        batch = d['bufferedBatches'][0]
        batch.update(label='layer2_vec4',actualUsageBefore=[10,20,30,40,50,60,70],
                     actualUsageAfter=[10,20,30,40,50,60,94],inputValidationUsageBefore=100,inputValidationUsageAfter=100)
        self.add_batch_modes(d)
        self.assertTrue(analyze(d,iterations=20)['validatedCompleteReceipt'])
        for i in range(7):
            broken = copy.deepcopy(d); broken['bufferedBatches'][0]['actualUsageAfter'][i] += 1
            with self.assertRaisesRegex(InvalidReceipt,'activation'): analyze(broken,iterations=20)
        broken = copy.deepcopy(d); broken['schemaVersion'] = 10
        with self.assertRaises(InvalidReceipt): analyze(broken,iterations=20)
        d['pairedSamples'][0]['samples'][1]['layer2Mode'] = 3
        with self.assertRaisesRegex(InvalidReceipt,'mask'): analyze(d,iterations=20)

    def test_v12_pool_combination_requires_both_actual_branches(self):
        d = self.v6_fixture('pool1_tap_cache')
        d.update(schemaVersion=12,residentPoolEvents=False,validatedPoolHandoff=False,nativeInputValidation=False,
                 requestedCandidates=['pool1_resident_validated'])
        reference = dict(d['referenceMode'],residentPoolEvents=False,validatedPoolHandoff=False,nativeInputValidation=False)
        mode = dict(reference,residentPoolEvents=True,validatedPoolHandoff=True)
        d['referenceMode'] = reference; d['candidateModes'] = {'pool1_resident_validated':mode}
        for row in d['stageComparisons'] + d['untimedHeadComparisons']:
            if row['arm'] == 'pool1_tap_cache': row['arm'] = 'pool1_resident_validated'
        for pair in d['pairedSamples']:
            pair['candidate'] = 'pool1_resident_validated'
            for row in pair['samples']: row.update(mode if row['enabled'] else reference)
        batch = d['bufferedBatches'][0]
        batch.update(label='pool1_resident_validated',actualUsageBefore=[10,20,30,40,50,60,70],
                     actualUsageAfter=[10,20,30,64,50,84,70],inputValidationUsageBefore=100,inputValidationUsageAfter=100)
        self.add_batch_modes(d)
        self.assertTrue(analyze(d,iterations=20)['validatedCompleteReceipt'])
        for i in (3,5):
            broken = copy.deepcopy(d); broken['bufferedBatches'][0]['actualUsageAfter'][i] -= 24
            with self.assertRaisesRegex(InvalidReceipt,'activation'): analyze(broken,iterations=20)
        broken = copy.deepcopy(d); broken['schemaVersion'] = 11
        with self.assertRaises(InvalidReceipt): analyze(broken,iterations=20)

    def test_v13_vector_taps_require_new_mask_and_actual_entry(self):
        d = self.v6_fixture('pool1_tap_cache')
        d.update(schemaVersion=13,residentPoolEvents=False,validatedPoolHandoff=False,nativeInputValidation=False,poolTapVectorized=False,
                 requestedCandidates=['pool1_taps_neon'])
        reference = dict(d['referenceMode'],residentPoolEvents=False,validatedPoolHandoff=False,nativeInputValidation=False,poolTapVectorized=False)
        mode = dict(reference,poolTapVectorized=True)
        d['referenceMode'] = reference; d['candidateModes'] = {'pool1_taps_neon':mode}
        for row in d['stageComparisons'] + d['untimedHeadComparisons']:
            if row['arm'] == 'pool1_tap_cache': row['arm'] = 'pool1_taps_neon'
        for pair in d['pairedSamples']:
            pair['candidate'] = 'pool1_taps_neon'
            for row in pair['samples']: row.update(mode if row['enabled'] else reference)
        batch = d['bufferedBatches'][0]
        batch.update(label='pool1_taps_neon',actualUsageBefore=[10,20,30,40,50,60,70,80],
                     actualUsageAfter=[10,20,30,40,50,60,70,104],inputValidationUsageBefore=100,inputValidationUsageAfter=100)
        self.add_batch_modes(d)
        self.assertTrue(analyze(d,iterations=20)['validatedCompleteReceipt'])
        broken = copy.deepcopy(d); broken['bufferedBatches'][0]['actualUsageAfter'][-1] -= 24
        with self.assertRaisesRegex(InvalidReceipt,'activation'): analyze(broken,iterations=20)
        broken = copy.deepcopy(d); del broken['pairedSamples'][0]['samples'][0]['poolTapVectorized']
        with self.assertRaisesRegex(InvalidReceipt,'mask'): analyze(broken,iterations=20)
        broken = copy.deepcopy(d); broken['poolTapVectorized'] = True
        with self.assertRaises(InvalidReceipt): analyze(broken,iterations=20)

    def test_v14_first_fusion_requires_distinct_mode_and_counter(self):
        d = self.v6_fixture('pool1_tap_cache')
        d.update(schemaVersion=14,residentPoolEvents=False,validatedPoolHandoff=False,nativeInputValidation=False,poolTapVectorized=False,
                 requestedCandidates=['layer2_first_fused'])
        reference = dict(d['referenceMode'],residentPoolEvents=False,validatedPoolHandoff=False,nativeInputValidation=False,poolTapVectorized=False)
        mode = dict(reference,layer2Mode=5)
        d['referenceMode'] = reference; d['candidateModes'] = {'layer2_first_fused':mode}
        for row in d['stageComparisons'] + d['untimedHeadComparisons']:
            if row['arm'] == 'pool1_tap_cache': row['arm'] = 'layer2_first_fused'
        for pair in d['pairedSamples']:
            pair['candidate'] = 'layer2_first_fused'
            for row in pair['samples']: row.update(mode if row['enabled'] else reference)
        batch = d['bufferedBatches'][0]
        batch.update(label='layer2_first_fused',actualUsageBefore=[10,20,30,40,50,60,70,80,90],
                     actualUsageAfter=[10,20,30,40,50,60,70,80,114],inputValidationUsageBefore=100,inputValidationUsageAfter=100)
        self.add_batch_modes(d)
        self.assertTrue(analyze(d,iterations=20)['validatedCompleteReceipt'])
        broken = copy.deepcopy(d); broken['bufferedBatches'][0]['actualUsageAfter'][-1] -= 24
        with self.assertRaisesRegex(InvalidReceipt,'activation'): analyze(broken,iterations=20)
        broken = copy.deepcopy(d); del broken['pairedSamples'][0]['samples'][0]['poolTapVectorized']
        with self.assertRaisesRegex(InvalidReceipt,'mask'): analyze(broken,iterations=20)
        broken = copy.deepcopy(d); broken['poolTapVectorized'] = True
        with self.assertRaises(InvalidReceipt): analyze(broken,iterations=20)

    def test_v16_second_fusion_requires_distinct_mode_and_counter(self):
        d = self.v6_fixture('pool1_tap_cache')
        d.update(schemaVersion=16,residentPoolEvents=False,validatedPoolHandoff=False,nativeInputValidation=False,poolTapVectorized=False,
                 requestedCandidates=['layer2_second_fused'])
        reference = dict(d['referenceMode'],residentPoolEvents=False,validatedPoolHandoff=False,nativeInputValidation=False,poolTapVectorized=False)
        mode = dict(reference,layer2Mode=6)
        d['referenceMode'] = reference; d['candidateModes'] = {'layer2_second_fused':mode}
        for row in d['stageComparisons'] + d['untimedHeadComparisons']:
            if row['arm'] == 'pool1_tap_cache': row['arm'] = 'layer2_second_fused'
        for pair in d['pairedSamples']:
            pair['candidate'] = 'layer2_second_fused'
            for row in pair['samples']: row.update(mode if row['enabled'] else reference)
        batch = d['bufferedBatches'][0]
        batch.update(label='layer2_second_fused',actualUsageBefore=[10,20,30,40,50,60,70,80,90,100],
                     actualUsageAfter=[10,20,30,40,50,60,70,80,90,124],inputValidationUsageBefore=100,inputValidationUsageAfter=100)
        self.add_batch_modes(d)
        self.assertTrue(analyze(d,iterations=20)['validatedCompleteReceipt'])
        broken = copy.deepcopy(d); broken['bufferedBatches'][0]['actualUsageAfter'][-1] -= 24
        with self.assertRaisesRegex(InvalidReceipt,'activation'): analyze(broken,iterations=20)
        broken = copy.deepcopy(d); del broken['pairedSamples'][0]['samples'][0]['poolTapVectorized']
        with self.assertRaisesRegex(InvalidReceipt,'mask'): analyze(broken,iterations=20)
        broken = copy.deepcopy(d); broken['poolTapVectorized'] = True
        with self.assertRaises(InvalidReceipt): analyze(broken,iterations=20)

    def test_v15_combined_pool_requires_three_activation_counters(self):
        d = self.v6_fixture('pool1_tap_cache')
        d.update(schemaVersion=15,residentPoolEvents=False,validatedPoolHandoff=False,nativeInputValidation=False,poolTapVectorized=False,
                 requestedCandidates=['pool1_resident_vector'])
        reference = dict(d['referenceMode'],residentPoolEvents=False,validatedPoolHandoff=False,nativeInputValidation=False,poolTapVectorized=False)
        mode = dict(reference,residentPoolEvents=True,validatedPoolHandoff=True,poolTapVectorized=True)
        d['referenceMode'] = reference; d['candidateModes'] = {'pool1_resident_vector':mode}
        for row in d['stageComparisons'] + d['untimedHeadComparisons']:
            if row['arm'] == 'pool1_tap_cache': row['arm'] = 'pool1_resident_vector'
        for pair in d['pairedSamples']:
            pair['candidate'] = 'pool1_resident_vector'
            for row in pair['samples']: row.update(mode if row['enabled'] else reference)
        batch = d['bufferedBatches'][0]
        batch.update(label='pool1_resident_vector',actualUsageBefore=[10,20,30,40,50,60,70,80,90],
                     actualUsageAfter=[10,20,30,64,50,84,70,104,90],inputValidationUsageBefore=100,inputValidationUsageAfter=100)
        self.add_batch_modes(d)
        self.assertTrue(analyze(d,iterations=20)['validatedCompleteReceipt'])
        broken = copy.deepcopy(d); broken['bufferedBatches'][0]['actualUsageAfter'][7] -= 24
        with self.assertRaisesRegex(InvalidReceipt,'activation'): analyze(broken,iterations=20)
        broken = copy.deepcopy(d); del broken['pairedSamples'][0]['samples'][0]['poolTapVectorized']
        with self.assertRaisesRegex(InvalidReceipt,'mask'): analyze(broken,iterations=20)
        broken = copy.deepcopy(d); broken['poolTapVectorized'] = True
        with self.assertRaises(InvalidReceipt): analyze(broken,iterations=20)

    def test_v17_specialized_preparation_requires_exact_mode_and_native_count(self):
        d=self.v6_fixture('pool1_tap_cache')
        name='block1_specialized_prepare'
        d.update(schemaVersion=17,residentPoolEvents=False,validatedPoolHandoff=False,
                 nativeInputValidation=False,poolTapVectorized=False,block1SpecializedPrepare=False,
                 requestedCandidates=[name])
        reference=dict(d['referenceMode'],residentPoolEvents=False,validatedPoolHandoff=False,
                       nativeInputValidation=False,poolTapVectorized=False,block1SpecializedPrepare=False)
        mode=dict(reference,block1SpecializedPrepare=True)
        d['referenceMode']=reference;d['candidateModes']={name:mode}
        for row in d['stageComparisons']+d['untimedHeadComparisons']:
            if row['arm']=='pool1_tap_cache':row['arm']=name
        for pair in d['pairedSamples']:
            pair['candidate']=name
            for row in pair['samples']:row.update(mode if row['enabled'] else reference)
        batch=d['bufferedBatches'][0]
        batch.update(label=name,actualUsageBefore=[0]*10,actualUsageAfter=[0]*10,
                     inputValidationUsageBefore=0,inputValidationUsageAfter=0,
                     specializedPrepareUsageBefore=7,specializedPrepareUsageAfter=31)
        self.add_batch_modes(d)
        self.assertTrue(analyze(d,iterations=20)['validatedCompleteReceipt'])
        broken=copy.deepcopy(d);broken['bufferedBatches'][0]['specializedPrepareUsageAfter']-=1
        with self.assertRaisesRegex(InvalidReceipt,'activation'):analyze(broken,iterations=20)
        broken=copy.deepcopy(d);del broken['pairedSamples'][0]['samples'][0]['block1SpecializedPrepare']
        with self.assertRaisesRegex(InvalidReceipt,'mask'):analyze(broken,iterations=20)
        broken=copy.deepcopy(d);broken['block1SpecializedPrepare']=True
        with self.assertRaises(InvalidReceipt):analyze(broken,iterations=20)

    def test_v18_vector_arithmetic_requires_full_mask_and_counter(self):
        d=self.v6_fixture('pool1_tap_cache');name='pool1_arithmetic_neon'
        d.update(schemaVersion=18,residentPoolEvents=False,validatedPoolHandoff=False,
                 nativeInputValidation=False,poolTapVectorized=False,block1SpecializedPrepare=False,
                 poolArithmeticVectorized=False,requestedCandidates=[name])
        reference=dict(d['referenceMode'],residentPoolEvents=False,validatedPoolHandoff=False,
                       nativeInputValidation=False,poolTapVectorized=False,block1SpecializedPrepare=False,
                       poolArithmeticVectorized=False)
        mode=dict(reference,poolArithmeticVectorized=True)
        d['referenceMode']=reference;d['candidateModes']={name:mode}
        for row in d['stageComparisons']+d['untimedHeadComparisons']:
            if row['arm']=='pool1_tap_cache':row['arm']=name
        for pair in d['pairedSamples']:
            pair['candidate']=name
            for row in pair['samples']:row.update(mode if row['enabled'] else reference)
        batch=d['bufferedBatches'][0]
        batch.update(label=name,actualUsageBefore=[0]*11,actualUsageAfter=[0]*10+[24],
                     inputValidationUsageBefore=0,inputValidationUsageAfter=0,
                     specializedPrepareUsageBefore=7,specializedPrepareUsageAfter=7)
        self.add_batch_modes(d)
        self.assertTrue(analyze(d,iterations=20)['validatedCompleteReceipt'])
        broken=copy.deepcopy(d);broken['bufferedBatches'][0]['actualUsageAfter'][10]=0
        with self.assertRaisesRegex(InvalidReceipt,'activation'):analyze(broken,iterations=20)
        broken=copy.deepcopy(d);del broken['pairedSamples'][0]['samples'][0]['poolArithmeticVectorized']
        with self.assertRaisesRegex(InvalidReceipt,'mask'):analyze(broken,iterations=20)
        broken=copy.deepcopy(d);broken['poolArithmeticVectorized']=True
        with self.assertRaises(InvalidReceipt):analyze(broken,iterations=20)

    def test_v19_root_layout_requires_independent_counter(self):
        d=self.v6_fixture('pool1_tap_cache');name='layer2_root_layout'
        d.update(schemaVersion=19,residentPoolEvents=False,validatedPoolHandoff=False,
                 nativeInputValidation=False,poolTapVectorized=False,block1SpecializedPrepare=False,
                 poolArithmeticVectorized=False,requestedCandidates=[name])
        reference=dict(d['referenceMode'],residentPoolEvents=False,validatedPoolHandoff=False,
                       nativeInputValidation=False,poolTapVectorized=False,block1SpecializedPrepare=False,
                       poolArithmeticVectorized=False)
        mode=dict(reference,layer2Mode=7)
        d['referenceMode']=reference;d['candidateModes']={name:mode}
        for row in d['stageComparisons']+d['untimedHeadComparisons']:
            if row['arm']=='pool1_tap_cache':row['arm']=name
        for pair in d['pairedSamples']:
            pair['candidate']=name
            for row in pair['samples']:row.update(mode if row['enabled'] else reference)
        batch=d['bufferedBatches'][0]
        batch.update(label=name,actualUsageBefore=[0]*12,actualUsageAfter=[0]*11+[24],
                     inputValidationUsageBefore=0,inputValidationUsageAfter=0,
                     specializedPrepareUsageBefore=7,specializedPrepareUsageAfter=7)
        self.add_batch_modes(d)
        self.assertTrue(analyze(d,iterations=20)['validatedCompleteReceipt'])
        broken=copy.deepcopy(d);broken['bufferedBatches'][0]['actualUsageAfter'][11]=0
        with self.assertRaisesRegex(InvalidReceipt,'activation'):analyze(broken,iterations=20)
        broken=copy.deepcopy(d);del broken['pairedSamples'][0]['samples'][0]['poolArithmeticVectorized']
        with self.assertRaisesRegex(InvalidReceipt,'mask'):analyze(broken,iterations=20)
        broken=copy.deepcopy(d);broken['poolArithmeticVectorized']=True
        with self.assertRaises(InvalidReceipt):analyze(broken,iterations=20)

    def test_v20_deep_sampling_requires_three_entries_and_removed_phases(self):
        d=self.v6_fixture('pool1_tap_cache');name='deep_pool_image_sampling'
        d.update(schemaVersion=20,residentPoolEvents=False,validatedPoolHandoff=False,
                 nativeInputValidation=False,poolTapVectorized=False,block1SpecializedPrepare=False,
                 poolArithmeticVectorized=False,deepPoolImage=False,requestedCandidates=[name])
        reference=dict(d['referenceMode'],residentPoolEvents=False,validatedPoolHandoff=False,
                       nativeInputValidation=False,poolTapVectorized=False,block1SpecializedPrepare=False,
                       poolArithmeticVectorized=False,deepPoolImage=False)
        mode=dict(reference,deepPoolImage=True)
        d['referenceMode']=reference;d['candidateModes']={name:mode}
        for row in d['stageComparisons']+d['untimedHeadComparisons']:
            if row['arm']=='pool1_tap_cache':row['arm']=name
        for pair in d['pairedSamples']:
            pair['candidate']=name
            for row in pair['samples']:
                row.update(mode if row['enabled'] else reference)
                if row['enabled']:
                    row['stages']=[t for t in row['stages'] if not any(t['stage'].startswith('image_sample'+str(k)) for k in (2,3,4))]
        batch=d['bufferedBatches'][0]
        batch.update(label=name,actualUsageBefore=[0]*13,actualUsageAfter=[0]*12+[72],
                     inputValidationUsageBefore=0,inputValidationUsageAfter=0,
                     specializedPrepareUsageBefore=7,specializedPrepareUsageAfter=7)
        self.add_batch_modes(d)
        self.assertTrue(analyze(d,iterations=20)['validatedCompleteReceipt'])
        broken=copy.deepcopy(d);broken['bufferedBatches'][0]['actualUsageAfter'][12]=24
        with self.assertRaisesRegex(InvalidReceipt,'activation'):analyze(broken,iterations=20)
        broken=copy.deepcopy(d);del broken['pairedSamples'][0]['samples'][0]['poolArithmeticVectorized']
        with self.assertRaisesRegex(InvalidReceipt,'mask'):analyze(broken,iterations=20)
        broken=copy.deepcopy(d);broken['poolArithmeticVectorized']=True
        with self.assertRaises(InvalidReceipt):analyze(broken,iterations=20)

        broken=copy.deepcopy(d)
        row=broken['pairedSamples'][0]['samples'][0]
        row['stages']=[t for t in row['stages'] if t['stage']!='image_sample2']
        with self.assertRaisesRegex(InvalidReceipt,'sampling phase missing'):analyze(broken,iterations=20)

        foreground=copy.deepcopy(d);foreground.update(schemaVersion=21,foregroundHarness=True)
        batch=foreground['bufferedBatches'][0]
        batch.update(foregroundHarness=True,powerIsInteractiveBefore=True,powerIsInteractiveAfter=True)
        batch['foregroundBefore']=dict(hostNs=batch['blockStartHostNs']-1,processImportance=100,
                                      activityResumed=True,lifecycleEpoch=1,interactive=True)
        batch['foregroundAfter']=dict(batch['foregroundBefore'],hostNs=batch['blockEndHostNs']+1)
        self.assertTrue(analyze(foreground,iterations=20)['validatedCompleteReceipt'])
        for field,value in [('processImportance',125),('activityResumed',False),('interactive',False),
                            ('lifecycleEpoch',3),('hostNs',batch['blockEndHostNs']-1)]:
            broken=copy.deepcopy(foreground);broken['bufferedBatches'][0]['foregroundAfter'][field]=value
            with self.subTest(foreground=field), self.assertRaisesRegex(InvalidReceipt,'Foreground'):
                analyze(broken,iterations=20)
        broken=copy.deepcopy(foreground);del broken['foregroundHarness']
        with self.assertRaisesRegex(InvalidReceipt,'Foreground'):analyze(broken,iterations=20)
        diagnostic=copy.deepcopy(foreground);diagnostic['foregroundHarness']=False
        batch=diagnostic['bufferedBatches'][0];batch['foregroundHarness']=False
        for side in ('foregroundBefore','foregroundAfter'):
            batch[side].update(processImportance=125,activityResumed=False,lifecycleEpoch=0)
        self.assertTrue(analyze(diagnostic,iterations=20)['validatedCompleteReceipt'])

    def test_v5_requires_explicit_known_base_and_matching_reference(self):
        for bad in (None,'unknown','original'):
            d = self.static_fixture(); d['basePreset'] = bad
            with self.assertRaises(InvalidReceipt): analyze(d,iterations=20)

    def test_v22_pixel_cache_requires_actual_reuse_and_all_event_coverage(self):
        d=self.v6_fixture('pool1_tap_cache');name='block1_pixel_cache'
        flags=dict(residentPoolEvents=False,validatedPoolHandoff=False,nativeInputValidation=False,
                   poolTapVectorized=False,block1SpecializedPrepare=False,poolArithmeticVectorized=False,
                   deepPoolImage=False,block1PixelCache=False)
        d.update(flags,schemaVersion=22,foregroundHarness=False,requestedCandidates=[name])
        reference=dict(d['referenceMode'],**flags);mode=dict(reference,block1PixelCache=True)
        d['referenceMode']=reference;d['candidateModes']={name:mode}
        for row in d['stageComparisons']+d['untimedHeadComparisons']:
            if row['arm']=='pool1_tap_cache':row['arm']=name
        for pair in d['pairedSamples']:
            pair['candidate']=name
            for row in pair['samples']:row.update(mode if row['enabled'] else reference)
        batch=d['bufferedBatches'][0]
        batch.update(label=name,actualUsageBefore=[0]*13,actualUsageAfter=[0]*13,
                     inputValidationUsageBefore=0,inputValidationUsageAfter=0,
                     specializedPrepareUsageBefore=0,specializedPrepareUsageAfter=0,
                     pixelCacheBefore=[7,91,83,41],pixelCacheAfter=[31,91+24*(d['nodes']-3),83+48,41+24],
                     foregroundHarness=False)
        batch['foregroundBefore']=dict(hostNs=batch['blockStartHostNs']-1,processImportance=125,
                                      activityResumed=False,lifecycleEpoch=0,interactive=True)
        batch['foregroundAfter']=dict(batch['foregroundBefore'],hostNs=batch['blockEndHostNs']+1)
        self.add_batch_modes(d)
        self.assertTrue(analyze(d,iterations=20)['validatedCompleteReceipt'])
        for index in range(4):
            broken=copy.deepcopy(d);broken['bufferedBatches'][0]['pixelCacheAfter'][index]+=1
            with self.subTest(counter=index),self.assertRaisesRegex(InvalidReceipt,'Pixel cache'):
                analyze(broken,iterations=20)
        broken=copy.deepcopy(d);broken['bufferedBatches'][0]['pixelCacheAfter'][1]=91
        with self.assertRaisesRegex(InvalidReceipt,'Pixel cache'):analyze(broken,iterations=20)
        broken=copy.deepcopy(d);del broken['pairedSamples'][0]['samples'][0]['block1PixelCache']
        with self.assertRaisesRegex(InvalidReceipt,'mask'):analyze(broken,iterations=20)

    def test_v5_original_baseline_remains_valid(self):
        d = self.static_fixture()
        d.update(basePreset='original',block1StaticChannels=False)
        for mode in [d['referenceMode'], *d['candidateModes'].values()]:
            mode['block1StaticChannels'] = False
        for pair in d['pairedSamples']:
            for sample in pair['samples']:
                sample['block1StaticChannels'] = False
        self.add_batch_modes(d)
        result = analyze(d,iterations=20)
        self.assertEqual(result['basePreset'],'original')
        self.assertFalse(result['referenceMode']['block1StaticChannels'])

    def test_v5_rejects_batch_base_mismatch_or_absence(self):
        for bad in (None,'original',False):
            d = self.static_fixture()
            batch = d['bufferedBatches'][0]
            if bad is None: del batch['basePreset']
            else: batch['basePreset'] = bad
            with self.assertRaisesRegex(InvalidReceipt,'Batch base'):
                analyze(d,iterations=20)

    def test_rejects_batch_reference_and_candidate_mode_mismatch(self):
        for mode_key, flag in (('referenceMode','block1StaticChannels'),
                               ('candidateMode','vectorizedBlockValidation')):
            d = self.static_fixture()
            d['bufferedBatches'][0][mode_key][flag] = False
            with self.assertRaisesRegex(InvalidReceipt,'Batch .* mask'):
                analyze(d,iterations=20)

    def test_modern_schemas_require_batch_modes_and_versioned_flags(self):
        for version in (3,4,5):
            for missing in ('referenceMode','candidateMode','block1StaticChannels') + (
                    ('vectorizedPoolEventValidation',) if version >= 4 else ()):
                d = self.static_fixture()
                d.update(schemaVersion=version,basePreset='original',block1StaticChannels=False)
                for mode in [d['referenceMode'], *d['candidateModes'].values()]:
                    mode['block1StaticChannels'] = False
                for pair in d['pairedSamples']:
                    for sample in pair['samples']:
                        sample['block1StaticChannels'] = False
                self.add_batch_modes(d)
                # A downgraded test fixture must identify the original baseline.
                d['bufferedBatches'][0]['basePreset'] = 'original'
                del d['bufferedBatches'][0][missing]
                with self.subTest(version=version,missing=missing):
                    with self.assertRaisesRegex(InvalidReceipt,'Batch'):
                        analyze(d,iterations=20)

    def test_rejects_contradictory_batch_candidate_flag(self):
        for key in ('block1StaticChannels','vectorizedPoolEventValidation'):
            d = self.static_fixture()
            d['bufferedBatches'][0][key] = not d['bufferedBatches'][0][key]
            with self.assertRaisesRegex(InvalidReceipt,'Batch candidate flag'):
                analyze(d,iterations=20)

    def test_mode_metadata_requires_boolean_and_integer_types(self):
        for location in ('referenceMode','candidateModes','batchReference','batchCandidate'):
            for key, bad in (('graphFixedSpiral',0),('conv1Lanes',128.0)):
                d = self.static_fixture()
                modes = {'referenceMode':d['referenceMode'],
                         'candidateModes':d['candidateModes']['block1_finite_neon'],
                         'batchReference':d['bufferedBatches'][0]['referenceMode'],
                         'batchCandidate':d['bufferedBatches'][0]['candidateMode']}
                modes[location][key] = bad
                with self.subTest(location=location,key=key):
                    with self.assertRaisesRegex(InvalidReceipt,'mask'):
                        analyze(d,iterations=20)

    def test_v2_legacy_batch_absence_is_explicit_and_optional_modes_are_checked(self):
        d = copy.deepcopy(self.fixture)
        result = analyze(d,iterations=20)
        self.assertEqual(result['candidates']['conv1_64']['batch']['modeMetadataScope'],
                         'legacy_top_level_and_rows')
        d['bufferedBatches'][0]['referenceMode'] = dict(d['referenceMode'],vectorizedBlockValidation=True)
        with self.assertRaisesRegex(InvalidReceipt,'Batch referenceMode mask'):
            analyze(d,iterations=20)


if __name__ == '__main__':
    unittest.main()
