#!/usr/bin/env python3
"""Diagnose saved tail HTP numerical failure without overwriting its artifacts.

Clone the exact tested ONNX bytes. Export intermediate stage observations and a
candidate replacing only max-pool event sentinels by fp16-finite -65504. This is
neutral solely because the exact producer is ReLU, every cluster is nonempty,
and no real member is replaced. Mean-pool and dense sentinels remain unchanged.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

import export_dagr_npu_gate0 as base
from prepare_dagr_npu_hybrid_fixture import Source

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage_expected(name,reference):
    if name=='out':
        return np.concatenate([reference.load(f'event_{kind}_{scale}').reshape(-1)
                               for scale in range(2) for kind in ('cls','reg','obj')])
    if name.endswith('_dense'):
        stem=name[:-6]
        return reference.load(f'event_{stem.split("_")[0]}_{int(stem[-1])-1}')
    if name.startswith('pool'):
        value=reference.load(name.split('_')[0]+'_x')
        return value[:,:64] if name.endswith('_event') else value
    assert name.endswith('_out'),name
    return reference.load(name[:-4]+'_x')


def prune(model):
    required={item.name for item in model.graph.output}
    retained=[]
    for node in reversed(model.graph.node):
        if any(name in required for name in node.output):
            retained.append(node)
            required.update(node.input)
    retained.reverse()
    del model.graph.node[:]
    model.graph.node.extend(retained)
    inputs=[item for item in model.graph.input if item.name in required]
    constants=[item for item in model.graph.initializer if item.name in required]
    del model.graph.input[:]
    del model.graph.initializer[:]
    model.graph.input.extend(inputs)
    model.graph.initializer.extend(constants)
    return required


def finite_sentinels(model,source_inputs,reference):
    onnx,helper,nh=base.onnx_modules()
    producers={output:node for node in model.graph.node for output in node.output}
    proof=[]
    changed=[]
    for pool in ('pool2','pool3'):
        expected_name=pool+'_sentinel'
        concat=producers[pool+'_padded']
        assert concat.op_type=='Concat' and list(concat.input)==[f'layer{pool[-1]}_out',expected_name]
        source=producers[concat.input[0]]
        assert source.op_type=='Relu',source.op_type
        members=source_inputs[pool+'_members']
        n=len(reference.load(f'layer{pool[-1]}_x'))
        assert np.all((members>=0)&(members<=n))
        valid=(members<n).sum(axis=1)
        assert np.all(valid>0)
        np.testing.assert_array_equal(np.sort(members[members<n]),np.arange(n))
        assert np.min(reference.load(f'layer{pool[-1]}_x'))>=0
        for i,tensor in enumerate(model.graph.initializer):
            if tensor.name==expected_name:
                array=nh.to_array(tensor)
                assert array.shape==(1,64) and np.isneginf(array).all()
                model.graph.initializer[i].CopyFrom(nh.from_array(np.full((1,64),-65504,np.float32),name=expected_name))
                changed.append(expected_name)
                break
        else:
            raise AssertionError('Missing expected sentinel '+expected_name)
        proof.append(dict(pool=pool,producer=source.name,op='Relu',lower_bound=0,
                          original_sentinel='-inf',candidate_sentinel=-65504,
                          every_cluster_nonempty=True,minimum_members=int(valid.min()),
                          all_real_members_preserved=True,proof='max(nonempty values >=0, negative padding) is unchanged'))
    assert changed==['pool2_sentinel','pool3_sentinel']
    return proof


def observe(model,names,reference):
    onnx,h,nh=base.onnx_modules()
    node_outputs={name for node in model.graph.node for name in node.output}
    assert set(names)<=node_outputs
    for node in model.graph.node:
        for i,name in enumerate(node.output):
            if name=='out':
                node.output[i]='tail_final_out'
    segments=[]
    flattened=[]
    expected=[]
    offset=0
    for i,name in enumerate(names):
        value=stage_expected(name,reference)
        feed='tail_final_out' if name=='out' else name
        shape=f'probe_{i}_shape'
        target=f'probe_{i}_flat'
        model.graph.initializer.append(nh.from_array(np.array([-1],np.int64),name=shape))
        model.graph.node.append(h.make_node('Reshape',[feed,shape],[target],name=target))
        flattened.append(target)
        segments.append(dict(stage=name,shape=list(value.shape),offset_elements=offset,elements=value.size,
                             expected_min=float(value.min()),expected_max=float(value.max())))
        offset+=value.size
        expected.append(value.reshape(-1))
    model.graph.node.append(h.make_node('Concat',flattened,['out'],axis=0,name='probe_observed_out'))
    del model.graph.output[:]
    model.graph.output.append(h.make_tensor_value_info('out',onnx.TensorProto.FLOAT,[offset]))
    prune(model)
    return np.concatenate(expected),segments


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'.dagr-runs/npu-event-followup/hybrid-tail/hybrid_tail_b_dsec0_heads/manifest.json')
    parser.add_argument('--output',type=Path,default=ROOT/'.dagr-runs/npu-event-followup/hybrid-tail-probes')
    parser.add_argument('--full-only',action='store_true',help='Only export the finite full-tail candidate')
    args=parser.parse_args()
    onnx,h,nh=base.onnx_modules()
    source=json.loads(args.source.read_text(encoding='utf-8'))
    source_model=args.source.parent/source['model']
    assert digest(source_model)==source['model_sha256']
    model=onnx.load(source_model)
    reference=Source(ROOT/'.dagr-runs/integration-assets/golden_event_dsec0')
    assert digest(reference.manifest_path)==source['source_manifest_sha256']
    inputs={}
    for spec in source['inputs']:
        path=args.source.parent/spec['file']
        assert digest(path)==spec['sha256'] and path.stat().st_size==spec['bytes']
        inputs[spec['name']]=np.fromfile(path,dtype=spec['dtype']).reshape(spec['shape'])
    names=list(source['cpu_check']['checks'])
    assert len(names)==29
    original_cpu=base.run_cpu(model,inputs)
    variant=source['variant']
    assert variant in ('a','b')
    prefix='hybrid_tail_'+variant
    builds=[(prefix+'_prefix_inf_probe',False,['layer2_out','pool2_event','pool2_out','layer3_out']),
            (prefix+'_all_inf_probe',False,names),
            (prefix+'_all_finite_probe',True,names),
            (prefix+'_finite_v2',True,None)]
    if args.full_only:
        builds=builds[-1:]
    summary=[]
    for case,finite,observations in builds:
        dest=args.output/case
        dest.mkdir(parents=True,exist_ok=True)
        cloned=copy.deepcopy(model)
        proof=finite_sentinels(cloned,inputs,reference) if finite else []
        if observations is None:
            expected=stage_expected('out',reference)
            segments=[]
        else:
            expected,segments=observe(cloned,observations,reference)
        onnx.checker.check_model(cloned,full_check=True)
        specs=[copy.deepcopy(spec) for spec in source['inputs'] if spec['name'] in {item.name for item in cloned.graph.input}]
        actual=base.run_cpu(cloned,{spec['name']:inputs[spec['name']] for spec in specs})
        error=float(np.max(np.abs(actual-expected)))
        normalized=error/max(1.,float(np.max(np.abs(expected))))
        assert np.isfinite(actual).all() and normalized<1e-4
        checks=[]
        for segment in segments:
            start=segment['offset_elements']
            length=segment['elements']
            err=float(np.max(np.abs(actual[start:start+length]-expected[start:start+length])))
            scale=max(1.,abs(segment['expected_min']),abs(segment['expected_max']))
            assert err/scale<1e-4
            checks.append(dict(stage=segment['stage'],max_abs=err,normalized_max_abs=err/scale))
        exact=None
        if observations is None and finite:
            # This is an exact expression-only change on CPU, not a tolerance-
            # based relaxation: the whole final result must remain bit identical.
            np.testing.assert_array_equal(actual,original_cpu)
            exact=True
        onnx.save_model(cloned,dest/'model.onnx')
        for spec in specs:
            shutil.copyfile(args.source.parent/spec['file'],dest/spec['file'])
            assert digest(dest/spec['file'])==spec['sha256']
        expected.tofile(dest/'expected.bin')
        manifest=copy.deepcopy(source)
        manifest.update(case_id=case,model='model.onnx',model_sha256=digest(dest/'model.onnx'),
                        inputs=specs,input_bytes=sum(spec['bytes'] for spec in specs),
                        outputs=[dict(name='out',shape=list(expected.shape),dtype='float32')],
                        expected_sha256=digest(dest/'expected.bin'),output_bytes=expected.nbytes,
                        source_tested_model_sha256=source['model_sha256'],
                        source_tested_manifest_sha256=digest(args.source),
                        sentinel_candidate=finite,finite_sentinel_proof=proof,
                        original_mean_and_dense_sentinels_unchanged=True,
                        diagnostic_only=observations is not None,observed_stages=segments,
                        timing_scope='Diagnostic stage observation; not production timing' if observations else source['timing_scope'],
                        cpu_check=dict(passed=True,max_abs=error,normalized_max_abs=normalized,segments=checks,
                                       finite_sentinel_output_bit_exact_with_v1=exact),
                        script_sha256=digest(Path(__file__)))
        if observations:
            manifest['output_order']='stage order in observed_stages; each tensor C-order flattened'
        base.write_json(dest/'manifest.json',manifest)
        summary.append(dict(case=case,manifest=str(dest/'manifest.json'),output_elements=expected.size,
                            nodes=len(cloned.graph.node),inputs=len(specs),finite=finite,
                            cpu_error=error,finite_output_exact=exact))
        print(json.dumps(summary[-1]),flush=True)
    base.write_json(args.output/('inventory_'+variant+'.json'),summary)


if __name__=='__main__':
    main()
