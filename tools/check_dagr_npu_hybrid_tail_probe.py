#!/usr/bin/env python3
"""Summarize raw single-output stage observations from the tail diagnostic model."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--actual',type=Path,required=True)
    parser.add_argument('--outputjson',type=Path,required=True)
    args=parser.parse_args()
    manifest=json.loads(args.manifest.read_text(encoding='utf-8'))
    assert manifest['diagnostic_only'] and manifest['observed_stages']
    expected_path=args.manifest.parent/manifest['expected_file']
    assert digest(expected_path)==manifest['expected_sha256']
    expected=np.fromfile(expected_path,dtype=np.float32)
    actual=np.fromfile(args.actual,dtype=np.float32)
    assert expected.size==actual.size==np.prod(manifest['outputs'][0]['shape'])
    assert args.actual.stat().st_size==actual.size*4
    rows=[]
    for spec in manifest['observed_stages']:
        start,count=spec['offset_elements'],spec['elements']
        got=actual[start:start+count].reshape(spec['shape'])
        ref=expected[start:start+count].reshape(spec['shape'])
        finite=np.isfinite(got)
        max_abs=float(np.max(np.abs(got-ref))) if finite.all() else None
        norm=max_abs/max(1.,float(np.abs(ref).max())) if max_abs is not None else None
        row=dict(stage=spec['stage'],shape=spec['shape'],finite=int(finite.sum()),nonfinite=int((~finite).sum()),
                 reference_min=float(ref.min()),reference_max=float(ref.max()),
                 actual_min=float(got[finite].min()) if finite.any() else None,
                 actual_max=float(got[finite].max()) if finite.any() else None,
                 negative=int((got<0).sum()),abs_above_100=int((np.abs(got)>100).sum()),
                 max_abs=max_abs,normalized_max_abs=norm,within_head_bound=norm is not None and norm<.02)
        if spec['stage'] in ('pool2_event','pool3_event','pool4_event'):
            pool=spec['stage'].split('_')[0]
            member_spec=next(item for item in manifest['inputs'] if item['name']==pool+'_members')
            members=np.fromfile(args.manifest.parent/member_spec['file'],dtype=np.int32).reshape(member_spec['shape'])
            n=manifest['layers']['layer'+pool[-1]]['n']
            padded=(members==n).any(axis=1)
            row['member_padding_groups']={}
            for label,mask in (('has_padding',padded),('no_padding',~padded)):
                diff=np.abs(got[mask]-ref[mask])
                row['member_padding_groups'][label]=dict(rows=int(mask.sum()),
                    max_abs=float(diff.max()) if diff.size and np.isfinite(diff).all() else None)
        rows.append(row)
    report=dict(schema_version=1,case_id=manifest['case_id'],actual_sha256=digest(args.actual),
                model_sha256=manifest['model_sha256'],manifest_sha256=digest(args.manifest),
                scope='Diagnostic observed-stage errors; not production timing or final detector acceptance',
                stages=rows,first_outside_head_bound=next((row['stage'] for row in rows if not row['within_head_bound']),None))
    args.outputjson.parent.mkdir(parents=True,exist_ok=True)
    args.outputjson.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
