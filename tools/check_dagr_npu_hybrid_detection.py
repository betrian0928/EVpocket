#!/usr/bin/env python3
"""Evaluate saved real DAGr tail output with its matching fp32 RGB fixture.

Directly executes the saved upstream grid and postprocess functions, including
Torchvision coordinate-offset NMS and the original squared-class confidence mask.
The acceptance rule mirrors DagrRgbQnnDeviceTest, with no adjustable thresholds.
This validates one conditional event-tail fixture, not both branches on fp16.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

from prepare_dagr_npu_hybrid_fixture import Source

ROOT=Path(__file__).resolve().parents[1]
ASSETS=ROOT/'.dagr-runs/integration-assets'
ACTIVE=ROOT/'.dagr-runs/cpu-gpu-0906'
DISPLAY=0.3
MIN_IOU=0.9
MAX_SCORE_DELTA=0.02
TENSOR_BOUND=2e-2
NMS=0.65
EVAL_CONF=0.001


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_original_decoder():
    # These are the same pinned local libraries used to generate the fixtures.
    # NMS is not reimplemented here. No torch_geometric import is necessary.
    sys.path.insert(0,str(ROOT/'.dagr-runs/python-deps'))
    import torch
    import torchvision
    source=ASSETS/'model_utils.py'
    names={'init_grid_and_stride','batched_nms_coordinate_trick','postprocess_network_output'}
    selected=[node for node in ast.parse(source.read_text(encoding='utf-8')).body
              if isinstance(node,ast.FunctionDef) and node.name in names]
    assert {node.name for node in selected}==names
    namespace=dict(torch=torch,torchvision=torchvision,np=np)
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(source),'exec'),namespace)
    test=ACTIVE/'app/src/androidTest/java/com/example/handyevent/DagrRgbQnnDeviceTest.kt'
    text=test.read_text(encoding='utf-8')
    expected={'displayThreshold':'0.3','minIou':'0.9','maxScoreDelta':'0.02','tensorBound':'2e-2'}
    for key,value in expected.items():
        assert re.search(r'val\s+'+key+r'\s*=\s*'+re.escape(value)+r'f',text), 'Existing RGB gate changed: '+key
    assert 'confidenceThreshold = displayThreshold' in text
    return torch,namespace,dict(decoder_path=str(source),decoder_sha256=digest(source),
        functions=sorted(names),torch=torch.__version__,torchvision=torchvision.__version__,
        acceptance_source=str(test),acceptance_source_sha256=digest(test),
        acceptance_lines='36-41, 95-125, 199-214')


def split_heads(flat):
    result={}
    cursor=0
    for k,(h,w) in enumerate(((10,14),(5,7))):
        for kind,channels in (('cls',2),('reg',4),('obj',1)):
            count=h*w*channels
            result[f'{kind}_{k}']=flat[cursor:cursor+count].reshape(1,channels,h,w)
            cursor+=count
    assert cursor==flat.size==1225
    return result


def tensor_error(actual,reference):
    assert actual.shape==reference.shape
    finite=bool(np.isfinite(actual).all())
    diff=np.abs(actual-reference)
    absolute=float(diff.max()) if diff.size else 0.0
    scale=max(1.,float(np.abs(reference).max())) if reference.size else 1.
    return dict(elements=actual.size,max_abs=absolute,normalized_max_abs=absolute/scale,
                finite=finite,passed=finite and absolute/scale<TENSOR_BOUND)


def decode(heads,rgb,torch,ns,conf):
    scales=[]
    fused={}
    for k in range(2):
        row={}
        for kind in ('cls','reg','obj'):
            name=f'{kind}_{k}'
            # Addition occurs in fp32 before either sigmoid or box decoding.
            row[kind]=torch.from_numpy(heads[name].copy())+torch.from_numpy(rgb[name].copy())
            fused[name]=row[kind].numpy().copy()
        scales.append(torch.cat((row['reg'],row['obj'].sigmoid(),row['cls'].sigmoid()),dim=1))
    decoded=torch.cat([value.flatten(start_dim=2) for value in scales],dim=2).permute(0,2,1).clone()
    grid,stride=ns['init_grid_and_stride']([(10,14),(5,7)],[22,43],'torch.FloatTensor')
    decoded[...,:2]=(decoded[...,:2]+grid)*stride
    decoded[...,2:4]=torch.exp(decoded[...,2:4])*stride
    result=ns['postprocess_network_output'](decoded.clone(),num_classes=2,conf_thre=conf,
                   nms_thre=NMS,height=215,width=320,filtering=True)[0]
    return {key:value.numpy().copy() for key,value in result.items()},decoded.numpy().copy(),fused


def iou(a,b):
    # Preserve the same fp32 arithmetic and greedy matching as the existing
    # Kotlin acceptance checker. This function does not perform or alter NMS.
    wh=np.maximum(np.float32(0),np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))
    inter=wh[0]*wh[1]
    area_a=(a[2]-a[0])*(a[3]-a[1])
    area_b=(b[2]-b[0])*(b[3]-b[1])
    union=area_a+area_b-inter
    return float(inter/union) if union>0 else 0.


def match(reference,actual):
    used=set()
    matches=[]
    missed=[]
    for r,label in enumerate(reference['labels']):
        best,best_iou=-1,0.
        for g,got_label in enumerate(actual['labels']):
            if g in used or got_label!=label:
                continue
            overlap=iou(reference['boxes'][r],actual['boxes'][g])
            if overlap>best_iou:
                best,best_iou=g,overlap
        if best>=0 and best_iou>=0.5:
            used.add(best)
            delta=abs(float(actual['scores'][best])-float(reference['scores'][r]))
            matches.append(dict(reference_index=r,actual_index=best,label=int(label),iou=best_iou,
                score_reference=float(reference['scores'][r]),score_actual=float(actual['scores'][best]),
                score_abs_delta=delta,passed=best_iou>=MIN_IOU and delta<=MAX_SCORE_DELTA))
        else:
            missed.append(r)
    extra=[j for j in range(len(actual['labels'])) if j not in used]
    return dict(reference_count=len(reference['labels']),actual_count=len(actual['labels']),matched=len(matches),
        missed=missed,extra=extra,matches=matches,passed=not missed and not extra and all(row['passed'] for row in matches),
        nonvacuous=bool(len(reference['labels'])))


def detection_arrays(value):
    return {key:array.tolist() for key,array in value.items()}


def cpu_actual(manifest,path):
    import export_dagr_npu_gate0 as base
    onnx=base.onnx_modules()[0]
    model_path=path.parent/manifest['model']
    assert digest(model_path)==manifest['model_sha256']
    inputs={}
    for spec in manifest['inputs']:
        file=path.parent/spec['file']
        assert file.stat().st_size==spec['bytes'] and digest(file)==spec['sha256']
        inputs[spec['name']]=np.fromfile(file,dtype=spec['dtype']).reshape(spec['shape'])
    result=base.run_cpu(onnx.load(model_path),inputs)
    return np.asarray(result,dtype=np.float32).reshape(-1)


def evaluate(actual_path,manifest_path):
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    assert manifest.get('includes_heads') and manifest.get('includes_dense')
    assert manifest['outputs']==[dict(name='out',shape=[1225],dtype='float32')]
    assert manifest['output_order']=='scale1 cls/reg/obj flattened NCHW; then scale2'
    event=Source(ASSETS/'golden_event_dsec0')
    rgb=Source(ASSETS/'golden_rgb_dsec0')
    assert digest(event.manifest_path)==manifest['source_manifest_sha256']
    assert event.manifest['image_fixture']=='golden_rgb_dsec0'
    for key in ('checkpoint_sha256','model_sha256','height','width','num_classes','strides','output_sizes'):
        assert event.manifest[key]==rgb.manifest[key], 'Mismatched event/RGB fixture: '+key
    np.testing.assert_array_equal(event.load('image'),rgb.load('image'))
    flat=np.fromfile(actual_path,dtype=np.float32)
    assert actual_path.stat().st_size==4900 and flat.shape==(1225,) and np.isfinite(flat).all(), 'Invalid/nonfinite tail raw output'
    heads=split_heads(flat)
    ref_heads={name:event.load('event_'+name) for name in heads}
    rgb_heads={name:rgb.load(name) for name in heads}
    torch,ns,decoder_evidence=load_original_decoder()
    original,decoded,fused=decode(ref_heads,rgb_heads,torch,ns,EVAL_CONF)
    self_checks={}
    for name,value in fused.items():
        reference=event.load('fused_'+name)
        np.testing.assert_array_equal(value,reference)
        self_checks['fused_'+name]=dict(bit_exact=True,elements=value.size)
    saved_decoded=event.load('decoded')
    decoded_error=tensor_error(decoded,saved_decoded)
    assert decoded_error['finite'] and decoded_error['normalized_max_abs']<1e-6, decoded_error
    self_checks['decoded']=decoded_error
    saved={name:event.load('filtered_'+name) for name in ('boxes','scores','labels')}
    for name,value in original.items():
        assert value.shape==saved[name].shape, ('Original decoder count mismatch',name)
        if name=='labels':
            np.testing.assert_array_equal(value,saved[name])
            self_checks['filtered_'+name]=dict(exact=True,elements=value.size)
        else:
            error=tensor_error(value,saved[name])
            assert error['finite'] and error['normalized_max_abs']<1e-6,(name,error)
            self_checks['filtered_'+name]=error
    # Mirror the pre-existing RGB gate, including its asymmetric threshold usage:
    # reference = saved eval-threshold NMS output filtered on reported score;
    # actual = original decoder using confidence-mask threshold .3, NMS .65.
    selected=saved['scores']>=np.float32(DISPLAY)
    reference={name:value[selected] for name,value in saved.items()}
    actual,_,actual_fused=decode(heads,rgb_heads,torch,ns,DISPLAY)
    actual_eval,_,_=decode(heads,rgb_heads,torch,ns,EVAL_CONF)
    reference_symmetric,_,_=decode(ref_heads,rgb_heads,torch,ns,DISPLAY)
    baseline_gate=match(reference,reference_symmetric)
    # If the existing asymmetric gate fails even on its own clean baseline, do
    # not rescue the candidate by substituting a new matching rule.
    agreement=match(reference,actual)
    head_errors={name:tensor_error(heads[name],ref_heads[name]) for name in heads}
    fused_errors={name:tensor_error(actual_fused[name],fused[name]) for name in heads}
    passed=baseline_gate['passed'] and agreement['passed'] and all(row['passed'] for row in head_errors.values())
    return dict(schema_version=1,status='passed' if passed else 'failed',passed=passed,
        case_id=manifest['case_id'],actual_path=str(actual_path),actual_sha256=digest(actual_path),
        manifest_path=str(manifest_path),manifest_sha256=digest(manifest_path),
        model_sha256=manifest['model_sha256'],source_manifest_sha256=digest(event.manifest_path),
        paired_rgb_manifest_sha256=digest(rgb.manifest_path),paired_image_sha256=digest(rgb.directory/'image.bin'),
        scope='Single DSEC index0 conditional event tail + matching golden fp32 RGB logits, original fusion/decode/NMS',
        limitations=['Does not validate fp16 RGB plus fp16 event jointly','One fixture, no dataset-wide accuracy claim',
                     'Does not validate graph/image packing or the complete live mixed-device pipeline',
                     'Raw output hash must be joined to the Android receipt; this script alone does not prove device/model execution identity'],
        rule=dict(display_threshold=DISPLAY,minimum_iou=MIN_IOU,maximum_score_delta=MAX_SCORE_DELTA,
                  normalized_head_bound=TENSOR_BOUND,head_denominator='max(1,max_abs(reference_head))',
                  nms=NMS,reference_eval_confidence=EVAL_CONF,
                  actual_confidence_mask='objectness * classProbability^2 >= .3',
                  reference_filter='saved .001-confidence NMS output with reported objectness*classProbability >= .3',
                  matching='existing greedy same-label maximum-IoU matching, no missed or extra'),
        decoder=decoder_evidence,reference_self_checks=self_checks,clean_baseline_gate=baseline_gate,
        heads=head_errors,fused_heads_informative=fused_errors,detections=agreement,
        diagnostic_symmetric_original_decode=match(reference_symmetric,actual),
        eval_threshold_counts=dict(reference=len(saved['labels']),actual=len(actual_eval['labels'])),
        reference_detections=detection_arrays(reference),actual_detections=detection_arrays(actual),
        event_source=event.evidence(),rgb_source=rgb.evidence())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actual',type=Path)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--outputjson',type=Path,required=True)
    parser.add_argument('--self-test',action='store_true',help='Run this manifest on CPU and evaluate its real output')
    args=parser.parse_args()
    if bool(args.actual)==bool(args.self_test):
        parser.error('Provide exactly one of --actual or --self-test')
    args.outputjson.parent.mkdir(parents=True,exist_ok=True)
    try:
        actual=args.actual
        if args.self_test:
            manifest=json.loads(args.manifest.read_text(encoding='utf-8'))
            value=cpu_actual(manifest,args.manifest)
            actual=args.outputjson.with_suffix('.cpu.bin')
            value.tofile(actual)
        report=evaluate(actual,args.manifest)
        report['self_test_cpu']=args.self_test
        report['script_sha256']=digest(Path(__file__))
        report['device_execution']=False
    except (FileNotFoundError,ModuleNotFoundError) as error:
        report=dict(schema_version=1,status='blocked',passed=False,reason=str(error),
                    scope='Missing required paired fixture or original decoder runtime; no event-only substitute')
    except Exception as error:
        report=dict(schema_version=1,status='failed',passed=False,error_type=type(error).__name__,reason=str(error))
    args.outputjson.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({key:report[key] for key in ('status','passed','case_id','detections','heads','reason') if key in report},ensure_ascii=False),flush=True)
    return 0 if report['passed'] else 2


if __name__=='__main__':
    raise SystemExit(main())
