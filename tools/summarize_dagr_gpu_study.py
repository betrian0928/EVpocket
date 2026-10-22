"""Validate buffered GPU candidate receipts and summarize within-input paired effects.

No automatic acceptance, cross-recording pooling, sample deletion or timing correction.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from summarize_dagr_host_kernel_candidates import (
    BOOTSTRAPS, STAGES, TIME_FIELDS, COMMON_METRICS, InvalidReceipt, require,
    integer, boolean, validate_difference, validate_heads, comparison, control_noise,
    distribution, reject_constant, unique_object,
)

LEGACY_MASKS = {
    'graph_fixed_spiral': (True, 128, 128, False),
    'conv1_64': (False, 64, 128, False),
    'conv2_64': (False, 128, 64, False),
    'block1_finite_neon': (False, 128, 128, True),
}
MASKS = {k:v+(False,) for k,v in LEGACY_MASKS.items()}
MASKS['block1_static_channels'] = (False,128,128,False,True)
V4_MASKS = {k:v+(False,) for k,v in MASKS.items()}
V4_MASKS['pool1_event_finite_neon'] = (False,128,128,False,False,True)
V4_MASKS['both_finite_neon'] = (False,128,128,True,False,True)
V4_MASKS['gpu_static_both_finite'] = (False,128,128,True,True,True)
V6_MASKS = {k:v+(False,0) for k,v in V4_MASKS.items()}
V6_MASKS['pool1_tap_cache'] = (False,128,128,False,False,False,True,0)
V6_MASKS['layer2_static'] = (False,128,128,False,False,False,False,1)
V6_MASKS['layer2_packed'] = (False,128,128,False,False,False,False,2)
V7_MASKS = {k:v+(False,) for k,v in V6_MASKS.items()}
V7_MASKS['pool1_borrow_events'] = (False,128,128,False,False,False,False,0,True)
V8_MASKS = dict(V7_MASKS,layer2_fused=(False,128,128,False,False,False,False,3,False))
V9_MASKS = {k:v+(False,) for k,v in V8_MASKS.items()}
V9_MASKS['pool1_validated_handoff'] = (False,128,128,False,False,False,False,0,False,True)
V10_MASKS = {k:v+(False,) for k,v in V9_MASKS.items()}
V10_MASKS['native_input_validation'] = (False,128,128,False,False,False,False,0,False,False,True)
V11_MASKS = dict(V10_MASKS, layer2_vec4=(False,128,128,False,False,False,False,4,False,False,False))
V12_MASKS = dict(V11_MASKS, pool1_resident_validated=(False,128,128,False,False,False,False,0,True,True,False))
V13_MASKS = {k:v+(False,) for k,v in V12_MASKS.items()}
V13_MASKS['pool1_taps_neon'] = (False,128,128,False,False,False,False,0,False,False,False,True)
V14_MASKS = dict(V13_MASKS, layer2_first_fused=(False,128,128,False,False,False,False,5,False,False,False,False))
V15_MASKS = dict(V14_MASKS, pool1_resident_vector=(False,128,128,False,False,False,False,0,True,True,False,True))
V16_MASKS = dict(V15_MASKS, layer2_second_fused=(False,128,128,False,False,False,False,6,False,False,False,False))
V17_MASKS = {k:v+(False,) for k,v in V16_MASKS.items()}
V17_MASKS['block1_specialized_prepare'] = (False,128,128,False,False,False,False,0,False,False,False,False,True)
V18_MASKS = {k:v+(False,) for k,v in V17_MASKS.items()}
V18_MASKS['pool1_arithmetic_neon'] = (False,128,128,False,False,False,False,0,False,False,False,False,False,True)
V19_MASKS = dict(V18_MASKS,layer2_root_layout=(False,128,128,False,False,False,False,7,False,False,False,False,False,False))
V20_MASKS = {k:v+(False,) for k,v in V19_MASKS.items()}
V20_MASKS['deep_pool_image_sampling']=(False,128,128,False,False,False,False,0,False,False,False,False,False,False,True)

V22_MASKS = {k:v+(False,) for k,v in V20_MASKS.items()}
V22_MASKS['block1_pixel_cache'] = (False,128,128,False,False,False,False,0,False,False,False,False,False,False,False,True)

MODE_KEYS = ('graphFixedSpiral', 'conv1Lanes', 'conv2Lanes', 'vectorizedBlockValidation', 'block1StaticChannels', 'vectorizedPoolEventValidation', 'poolTapCache', 'layer2Mode', 'residentPoolEvents', 'validatedPoolHandoff', 'nativeInputValidation', 'poolTapVectorized', 'block1SpecializedPrepare', 'poolArithmeticVectorized', 'deepPoolImage', 'block1PixelCache')


def exact_heads(rows):
    validate_heads(rows, 'heads')
    for row in rows:
        for name in ('cls', 'reg', 'obj'):
            validate_difference(row[name], 'heads.'+name, exact=True)


def validate_mode(mode, keys, expected, label):
    require(len(keys) == len(expected) and isinstance(mode, dict) and all(
        k in mode and type(mode[k]) is type(value) and mode[k] == value
        for k, value in zip(keys, expected)), label+' mask mismatch')


def validate_foreground(batch, requested):
    require(type(requested) is bool and batch.get('foregroundHarness') is requested,
            'Foreground harness metadata mismatch')
    states = [batch.get('foregroundBefore'), batch.get('foregroundAfter')]
    for state in states:
        require(isinstance(state, dict), 'Missing foreground boundary state')
        integer(state.get('hostNs'), 'foreground host time')
        integer(state.get('processImportance'), 'foreground importance')
        integer(state.get('lifecycleEpoch'), 'foreground lifecycle epoch')
        boolean(state.get('activityResumed'), 'foreground resumed')
        boolean(state.get('interactive'), 'foreground interactive')
        if requested:
            require(state['processImportance'] == 100 and state['activityResumed'] and state['interactive'],
                    'Foreground boundary is not active')
    before, after = states
    require(before['hostNs'] <= batch['blockStartHostNs'] <= batch['blockEndHostNs'] <= after['hostNs'],
            'Foreground state does not enclose measured block')
    require(before['lifecycleEpoch'] <= after['lifecycleEpoch'], 'Foreground lifecycle epoch reversed')
    if requested:
        require(before['lifecycleEpoch'] > 0 and before['lifecycleEpoch'] == after['lifecycleEpoch'],
                'Foreground lifecycle changed during measured block')
        require(batch['powerIsInteractiveBefore'] and batch['powerIsInteractiveAfter'],
                'Foreground buffered screen state mismatch')
    return dict(requested=requested, before=before, after=after,
                scope='Importance and screen checked at boundaries; lifecycle epoch covers activity transitions. No continuous importance/frequency trace.')


def validate_batch(batch, indexed, *, version, base, mode_keys, reference_mode, candidate_mode, foreground=None, nodes=None):
    # Version 2 predates batch-level modes. Versions 3/4 include the actual A/B
    # modes; version 5 also identifies the session baseline. Never infer a missing
    # new-schema field from otherwise-correct top-level metadata or row masks.
    for name, expected in (('referenceMode', reference_mode), ('candidateMode', candidate_mode)):
        if version >= 3 or name in batch:
            validate_mode(batch.get(name), mode_keys, expected, 'Batch '+name)
    if version >= 5 or 'basePreset' in batch:
        require(batch.get('basePreset') == base, 'Batch base preset mismatch')
    for since, key, expected in (
        (3, 'block1StaticChannels', candidate_mode[4] if version >= 3 else False),
        (4, 'vectorizedPoolEventValidation', candidate_mode[5] if version >= 4 else False)):
        if version >= since or key in batch:
            require(batch.get(key) is expected, 'Batch candidate flag mismatch: '+key)
    require(batch['measurementProtocol'] == 'buffered_batch_v2', 'Wrong buffered protocol')
    for field in ('plannedRunCount', 'attemptedRunCount', 'completedRunCount'):
        require(batch[field] == 50, 'Incomplete '+field)
    require(batch['warmCompletedRunCount'] == 8 and batch['activeRunIndex'] == 49, 'Warm/active index mismatch')
    require(batch.get('failure') is None and set(indexed) == set(range(50)), 'Failed or incomplete batch')
    if version >= 6:
        before, after = batch.get('actualUsageBefore'), batch.get('actualUsageAfter')
        count = 13 if version >= 20 else 12 if version >= 19 else 11 if version >= 18 else 10 if version >= 16 else 9 if version >= 14 else 8 if version >= 13 else 7 if version >= 11 else 6 if version >= 9 else 5 if version >= 8 else 4 if version >= 7 else 3
        require(isinstance(before,list) and isinstance(after,list) and len(before) == len(after) == count,
                'Missing actual candidate activation counts')
        expected_counts = (24 if candidate_mode[6] else 0,
                                      24 if candidate_mode[7] == 1 else 0,
                                      24 if candidate_mode[7] == 2 else 0)
        if version >= 7: expected_counts += (24 if candidate_mode[8] else 0,)
        if version >= 8: expected_counts += (24 if candidate_mode[7] == 3 else 0,)
        if version >= 9: expected_counts += (24 if candidate_mode[9] else 0,)
        if version >= 11: expected_counts += (24 if candidate_mode[7] == 4 else 0,)
        if version >= 13: expected_counts += (24 if candidate_mode[11] else 0,)
        if version >= 14: expected_counts += (24 if candidate_mode[7] == 5 else 0,)
        if version >= 16: expected_counts += (24 if candidate_mode[7] == 6 else 0,)
        if version >= 18: expected_counts += (24 if candidate_mode[13] else 0,)
        if version >= 19: expected_counts += (24 if candidate_mode[7]==7 else 0,)
        if version >= 20: expected_counts += (72 if candidate_mode[14] else 0,)
        for i, expected in enumerate(expected_counts):
            require(integer(after[i], 'activation after')-integer(before[i], 'activation before') == expected,
                    'Candidate activation mismatch')
    for name in ('powerIsInteractiveBefore', 'powerIsInteractiveAfter'):
        boolean(batch[name], name)  # Boundary observation, not a full screen-state trace.
    foreground_evidence = validate_foreground(batch, foreground) if version >= 21 else None
    if version >= 10:
        require(integer(batch.get('inputValidationUsageAfter'),'input validation after')-
                integer(batch.get('inputValidationUsageBefore'),'input validation before') ==
                (24 if candidate_mode[10] else 0), 'Input validation activation mismatch')
    if version >= 17:
        require(integer(batch.get('specializedPrepareUsageAfter'),'specialized preparation after')-
                integer(batch.get('specializedPrepareUsageBefore'),'specialized preparation before') ==
                (24 if candidate_mode[12] else 0), 'Specialized preparation activation mismatch')
    if version >= 22:
        before,after=batch.get('pixelCacheBefore'),batch.get('pixelCacheAfter')
        require(isinstance(before,list) and isinstance(after,list) and len(before)==len(after)==4,'Missing pixel cache counters')
        delta=[integer(b,'pixel cache after')-integer(a,'pixel cache before') for a,b in zip(before,after)]
        require(all(x>=0 for x in delta),'Pixel cache counter reversed')
        if candidate_mode[15]:
            require(nodes>=8192 and delta[0]==24 and delta[1]>0 and 0<delta[2]<=24*68800 and sum(delta[1:])==24*nodes,
                    'Pixel cache activation or per-event coverage mismatch')
        else: require(delta==[0]*4,'Inactive pixel cache executed')
    arrays = ('enabled', 'wallBeginNs', 'wallEndNs', 'cpuBeginNs', 'cpuEndNs', 'thermalBefore', 'thermalAfter')
    require(all(len(batch[k]) == 50 for k in arrays), 'Incomplete raw clock arrays')
    gaps = []
    for i in range(50):
        s = indexed[i]
        for row_key, array in (
            ('callerWallBeginNs', 'wallBeginNs'), ('callerWallEndNs', 'wallEndNs'),
            ('callerCpuBeginNs', 'cpuBeginNs'), ('callerCpuEndNs', 'cpuEndNs'),
            ('enabled', 'enabled'), ('thermalBefore', 'thermalBefore'), ('thermalAfter', 'thermalAfter')):
            require(s[row_key] == batch[array][i], 'Raw clock/state mismatch: '+row_key)
        wb, we, cb, ce = (integer(batch[k][i], k) for k in ('wallBeginNs','wallEndNs','cpuBeginNs','cpuEndNs'))
        require(batch['blockStartHostNs'] <= wb <= we <= batch['blockEndHostNs'] and cb <= ce, 'Clock bounds invalid')
        require(we-wb == s['callerWallNs'] and ce-cb == s['callerThreadCpuNs'], 'Clock duration mismatch')
        if i:
            gap = wb-batch['wallEndNs'][i-1]
            require(gap >= 0, 'Overlapping run clocks')
            gaps.append(gap)
        require(s.get('retainedHeadsOwnership') == 'passed', 'Head ownership not checked')
    return dict(validatedRawClockAndIndexCount=50, interRunGap=distribution(gaps),
        basePreset=base, referenceMode=dict(zip(mode_keys, reference_mode)),
        candidateMode=dict(zip(mode_keys, candidate_mode)),
        modeMetadataScope=('batch_and_rows' if 'referenceMode' in batch and 'candidateMode' in batch
                           else 'legacy_top_level_and_rows'),
        interactiveAtBoundaries=[batch['powerIsInteractiveBefore'],batch['powerIsInteractiveAfter']],
        maxThermal=max(batch['thermalBefore']+batch['thermalAfter']), foreground=foreground_evidence)


def analyze(data, iterations=BOOTSTRAPS):
    require(data.get('completed') is True and data.get('phase') == 'complete' and not data.get('failure'), 'Incomplete/failed receipt')
    require(not data.get('synthetic'), 'Synthetic data is not device evidence')
    version = data.get('schemaVersion')
    require(version in (2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22) and data.get('benchmarkKind') == 'gpu_candidates', 'Wrong receipt kind')
    mode_count = {2:4,3:5,4:6,5:6,6:8,7:9,8:9,9:10,10:11,11:11,12:11,13:12,14:12,15:12,16:12,17:13,18:14,19:14,20:15,21:15,22:16}[version]
    mode_keys = MODE_KEYS[:mode_count]
    masks = dict({2:LEGACY_MASKS,3:MASKS,4:V4_MASKS,5:V4_MASKS,6:V6_MASKS,7:V7_MASKS,8:V8_MASKS,9:V9_MASKS,10:V10_MASKS,11:V11_MASKS,12:V12_MASKS,13:V13_MASKS,14:V14_MASKS,15:V15_MASKS,16:V16_MASKS,17:V17_MASKS,18:V18_MASKS,19:V19_MASKS,20:V20_MASKS,21:V20_MASKS,22:V22_MASKS}[version])
    base = data.get('basePreset') if version >= 5 else 'original'
    require(base in ('original','static'), 'Unknown or missing base preset')
    if 'basePreset' in data:
        require(data['basePreset'] == base, 'Legacy schema cannot select a different base preset')
    if base == 'static':
        masks = {k:v[:4]+(True,)+v[5:] for k,v in masks.items()
                 if k in ('block1_finite_neon','pool1_event_finite_neon','both_finite_neon',
                          'pool1_tap_cache','layer2_static','layer2_packed','pool1_borrow_events','layer2_fused','pool1_validated_handoff','native_input_validation','layer2_vec4','pool1_resident_validated','pool1_taps_neon','layer2_first_fused','pool1_resident_vector','layer2_second_fused','block1_specialized_prepare','pool1_arithmetic_neon','layer2_root_layout','deep_pool_image_sampling','block1_pixel_cache')}
    require(data.get('measurementProtocol') == 'buffered_batch_v2', 'Wrong protocol')
    require(isinstance(data.get('runId'), str) and data['runId'], 'Missing run ID')
    require(data['session'] in ('20260907_175621','20260907_175739'), 'Unexpected recording')
    require(integer(data['windowEndUs'], 'window end')-integer(data['windowStartUs'], 'window start') == 50000
        and data['windowUs'] == 50000 and integer(data['nodes'], 'nodes', 1) <= 150000, 'Invalid 50 ms input')
    for name in ('nativeBlockInput','nativeBlockBridge'):
        require(data.get(name) is True, 'Required production path off: '+name)
    require(data.get('deepPackedEpilogueLanes') == 128, 'Deep epilogue baseline changed')
    for name in ('detailedProfiling','detailedKernelProfiling','poolOutputRegions',
                 'fusedBlock1Prepare','fusedPoolTapPrepare'):
        require(data.get(name) is False, 'Unexpected profile/CPU candidate: '+name)
    require(data.get('normalizedErrorBound') == 1e-4 and data.get('cpuBoundaryToleranceNs') == 100000, 'Numerical/timing contract changed')
    require(data.get('expectedAbPairsPerCandidate') == 20 and data.get('expectedAaPairsPerCandidate') == 5
        and data.get('warmRunsPerCandidate') == 8, 'Protocol counts changed')
    candidates = data['requestedCandidates']
    require(candidates and len(set(candidates)) == len(candidates) and set(candidates).issubset(masks), 'Invalid candidates')
    require(data.get('headBitExactRequired') is True, 'Exact head contract missing')
    reference_mode = (False,128,128,False,base == 'static',False,False,0,False,False,False,False,False,False,False,False)[:mode_count]
    if version >= 22:
        require(data.get('block1PixelCache') is False, 'Reference block1 pixel cache must be OFF')
    if version >= 20:
        require(data.get('deepPoolImage') is False, 'Reference deep pool image must be OFF')
    if version >= 18:
        require(data.get('poolArithmeticVectorized') is False, 'Reference vector arithmetic must be OFF')
    if version >= 17:
        require(data.get('block1SpecializedPrepare') is False, 'Reference specialized preparation must be OFF')
    if version >= 13:
        require(data.get("poolTapVectorized") is False, "Reference vector taps must be OFF")
    if version >= 10:
        require(data.get('nativeInputValidation') is False, 'Native input validation reference mode missing/changed')
    if version >= 9:
        require(data.get('validatedPoolHandoff') is False, 'Validated handoff reference mode missing/changed')
    if version >= 7:
        require(data.get('residentPoolEvents') is False, 'Borrowed pool reference mode missing/changed')
    if version >= 6:
        require(data.get('poolTapCache') is False and type(data.get('layer2Mode')) is int
                and data['layer2Mode'] == 0, 'Pool/layer2 reference mode missing/changed')
    if version >= 3:
        require(data.get('block1StaticChannels') is (base == 'static'), 'Static reference mode missing/changed')
    if version >= 4:
        require(data.get('vectorizedPoolEventValidation') is False, 'Pool validation reference mode missing/changed')
    validate_mode(data.get('referenceMode'), mode_keys, reference_mode, 'Reference mode')
    require(set(data.get('candidateModes',{})) == set(candidates), 'Candidate metadata coverage mismatch')
    for c in candidates:
        validate_mode(data['candidateModes'][c], mode_keys, masks[c], 'Candidate metadata')
    labels = {'baseline_repeat_0','baseline_repeat_1',*candidates}
    checks = defaultdict(set)
    for row in data['stageComparisons']:
        label, stage = row['arm'], row['stage']
        require(label in labels and stage not in checks[label], 'Unexpected/duplicate stage check')
        checks[label].add(stage)
        for name in ('values','positions'):
            validate_difference(row[name], label+'.'+stage+'.'+name, exact=stage == 'block1')
    require(set(checks) == labels and all(checks[k] == checks['baseline_repeat_0'] for k in checks)
        and set(STAGES).issubset(checks['baseline_repeat_0']), 'Stage check coverage mismatch')
    heads = data['untimedHeadComparisons']
    require(len(heads) == len(labels) and {r['arm'] for r in heads} == labels, 'Missing untimed heads')
    for row in heads:
        exact_heads(row['heads'])
    groups = defaultdict(lambda: defaultdict(list))
    indexed = defaultdict(dict)
    identities = set()
    for pair in data['pairedSamples']:
        c = pair['candidate']
        require(c in candidates and pair.get('status') == 'passed', 'Unknown/failed pair')
        kind = 'AA' if boolean(pair['controlAA'],'controlAA') else 'AB'
        pi = integer(pair['pair'],'pair')
        require(pi < (5 if kind == 'AA' else 20), 'Invalid pair index')
        ident = (c,kind,pi)
        require(ident not in identities, 'Duplicate pair'); identities.add(ident)
        order = 'AA' if kind == 'AA' else ('AB' if pi%2 == 0 else 'BA')
        require(pair['order'] == order and len(pair['samples']) == 2, 'Invalid pair order')
        samples = []
        for side, (s, letter) in enumerate(zip(pair['samples'],order)):
            enabled = letter == 'B'
            require(s.get('status') == 'passed' and boolean(s['enabled'],'enabled') == enabled, 'Failed/wrong arm')
            expected = masks[c] if enabled else reference_mode
            validate_mode(s, mode_keys, expected, 'Candidate')
            idx = integer(s['bufferedRunIndex'],'buffer index')
            require(idx == (40 if kind == 'AA' else 0)+pi*2+side and idx not in indexed[c], 'Wrong/duplicate buffered index')
            indexed[c][idx] = s
            metrics = {k:integer(s[k],k) for k in COMMON_METRICS}
            require(metrics['callerThreadCpuNs'] <= metrics['callerWallNs']+100000
                and metrics['pipelineWallNs'] <= metrics['callerWallNs'], 'CPU/pipeline clock envelope invalid')
            for key in ('thermalBefore','thermalAfter'):
                require(integer(s[key],key) < 3, 'Severe thermal sample')
            exact_heads(s['heads'])
            by_stage = defaultdict(list)
            for stage in s['stages']:
                name = stage['stage']
                require(integer(stage['occurrence'],'stage occurrence') == len(by_stage[name]), 'Stage occurrence mismatch')
                for k in TIME_FIELDS:
                    integer(stage[k],name+'.'+k)
                require(stage.get('kernelProfile') is None and stage.get('kernelProfileRaw') is None, 'Diagnostic timestamps enabled')
                by_stage[name].append(stage)
            require(set(STAGES).issubset(by_stage), 'Missing GPU parents')
            if version >= 20:
                for layer in (2,3,4):
                    require('pool'+str(layer) in by_stage,'Missing deep pool parent')
                    for suffix in ('_alloc','_sample',''):
                        name='image_sample'+str(layer)+suffix
                        if expected[14]:
                            require(name not in by_stage,'Deep GPU path retained CPU sampling phase')
                            by_stage[name]=[]  # Explicitly removed CPU work; GPU work belongs to poolN.
                        else:
                            require(name in by_stage,'Reference CPU sampling phase missing')
            for name, rows in by_stage.items():
                for key in TIME_FIELDS:
                    metrics[name+'.'+key] = sum(r[key] for r in rows)
            if version >= 20: metrics=dict(sorted(metrics.items()))
            samples.append(dict(enabled=enabled,metrics=metrics))
        groups[c][kind].append(dict(pair=pi,order=order,samples=samples))
    batches = data['bufferedBatches']
    require(len(batches) == len(candidates) and {b['label'] for b in batches} == set(candidates), 'Batch coverage mismatch')
    require(data['completedRunCount'] == 50*len(candidates), 'Total run count mismatch')
    out = dict(schemaVersion=1, runId=data['runId'], session=data['session'], nodes=data['nodes'],
        windowStartUs=data['windowStartUs'],windowEndUs=data['windowEndUs'], validatedCompleteReceipt=True,
        basePreset=base, referenceMode=dict(zip(mode_keys,reference_mode)),
        acceptanceDecision='not_evaluated', units='nanoseconds', candidates={},
        scope='Fixed event input only; same-name stage occurrences sum within each sample. Different parent/child phases never summed. Schema20 represents removed deep CPU sampling phases as zero only for explicit deepPoolImage mode; its GPU work remains in pool2-4. No live/thermal/accuracy acceptance. Caller CPU is one thread. AA five pairs descriptive. No sample deletions or corrections.',
        statistics=dict(bootstrapIterations=iterations, bootstrapSeed=20260907, unit='paired differences', interval='percentile 95%'))
    for c in candidates:
        g = groups[c]
        require(set(g) == {'AB','AA'} and len(g['AB']) == 20 and len(g['AA']) == 5, 'Incomplete pair groups')
        for rows in g.values():
            rows.sort(key=lambda p:p['pair'])
        metrics = tuple(g['AB'][0]['samples'][0]['metrics'])
        require(all(tuple(s['metrics']) == metrics for rows in g.values() for p in rows for s in p['samples']), 'Stage coverage differs across arms')
        batch = next(b for b in batches if b['label'] == c)
        # Summarize nonzero phase fields only, after validating every timing field.
        active = tuple(k for k in metrics if k in COMMON_METRICS or any(s['metrics'][k] for rows in g.values() for p in rows for s in p['samples']))
        out['candidates'][c] = dict(candidateMask=dict(zip(mode_keys,masks[c])),
            batch=validate_batch(batch,indexed[c],version=version,base=base,mode_keys=mode_keys,
                reference_mode=reference_mode,candidate_mode=masks[c],foreground=data.get('foregroundHarness'),nodes=data['nodes']), AB=comparison(g['AB'],active,iterations),
            AA=control_noise(g['AA'],active,iterations))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        require(args.input.resolve() != args.output.resolve(), 'Do not overwrite raw evidence')
        raw = args.input.read_bytes()
        data = json.loads(raw.decode('utf-8-sig'),parse_constant=reject_constant,object_pairs_hook=unique_object)
        result = analyze(data)
        result['source'] = dict(path=str(args.input.resolve()),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
        result['analyzerFilesSha256'] = {name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ('summarize_dagr_gpu_study.py','summarize_dagr_host_kernel_candidates.py')}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        print(json.dumps({k:result[k] for k in ('session','nodes','runId','validatedCompleteReceipt','source')}))
    except (InvalidReceipt, KeyError, TypeError, ValueError, OSError) as error:
        print('REJECTED:', error)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
