"""Export a real, complete DAGr residual layer for strict HTP hybrid probes.

Consumes saved graph edges without changing their order or applying a degree cap.
The model includes both spline convolutions, roots, independent BN, skip and ReLU.
Pool/image/graph construction remain outside this first mixed-device feasibility gate.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import export_dagr_npu_gate0 as base

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / '.dagr-runs/cpu-gpu-0906/app/src/androidTest/assets'


class Bundle:
    def __init__(self, path):
        self.path = Path(path)
        self.meta = json.loads((self.path / 'manifest.json').read_text(encoding='utf-8-sig'))
    def get(self, key):
        spec = self.meta['streams'][key]
        raw = (self.path / (key + '.bin')).read_bytes()
        assert len(raw) == spec['bytes'], key
        assert hashlib.sha256(raw).hexdigest().startswith(spec['sha256_16']), key
        return np.frombuffer(raw, dtype=spec['dtype']).reshape(spec['shape']).copy()


def adjacency(pos, edges, max_value):
    n = len(pos)
    src, dst = edges
    assert np.all((edges >= 0) & (edges < n))
    degrees = np.bincount(dst, minlength=n)
    k = int(degrees.max())
    neighbors = np.full((n, k), n, dtype=np.int32)
    ids = np.zeros((n, k, 4), dtype=np.int32)
    coefficients = np.zeros((n, k, 4), dtype=np.float32)
    attr = np.clip((pos[src, :2] - pos[dst, :2]) / np.float32(2 * max_value) + np.float32(.5), 0, 1)
    value = attr * np.float32(4)
    lo = np.floor(value).astype(np.int32)
    hi = np.minimum(lo + 1, 4)
    f = value - lo.astype(np.float32)
    taps = np.stack((lo[:, 0] + 5 * lo[:, 1], hi[:, 0] + 5 * lo[:, 1],
                     lo[:, 0] + 5 * hi[:, 1], hi[:, 0] + 5 * hi[:, 1]), axis=-1)
    coeff = np.stack(((1-f[:, 0])*(1-f[:, 1]), f[:, 0]*(1-f[:, 1]),
                      (1-f[:, 0])*f[:, 1], f[:, 0]*f[:, 1]), axis=-1)
    cursor = np.zeros(n, np.int32)
    for e, (s, d) in enumerate(zip(src, dst)):
        slot = cursor[d]
        neighbors[d, slot] = s
        ids[d, slot] = taps[e]
        coefficients[d, slot] = coeff[e]
        cursor[d] += 1
    assert np.array_equal(cursor, degrees)
    return dict(neighbors=neighbors, basis_indices=ids, coefficients=coefficients), degrees


def build(variant, n, k, cin, name, deep, head):
    onnx, helper, nh = base.onnx_modules()
    nodes, init = [], []
    def const(key, array):
        init.append(nh.from_array(np.ascontiguousarray(array), name=key))
        return key
    def op(kind, args, out, **attrs):
        nodes.append(helper.make_node(kind, args, [out], name=out, **attrs))
        return out
    def bn(source, prefix, out):
        key = 'P_backbone_' + name + '_' + prefix
        mean = const(out+'_mean', deep.get(key+'_running_mean'))
        inv = const(out+'_invstd', (np.float32(1) / np.sqrt(deep.get(key+'_running_var') + np.float32(1e-5))).astype(np.float32))
        gamma = const(out+'_gamma', deep.get(key+'_weight'))
        beta = const(out+'_beta', deep.get(key+'_bias'))
        centered = op('Sub', [source, mean], out+'_centered')
        normalized = op('Mul', [centered, inv], out+'_normalized')
        scaled = op('Mul', [normalized, gamma], out+'_scaled')
        return op('Add', [scaled, beta], out)
    def dense(source, weight, out):
        # Explicit constant zero bias prevents ORT MatMulAddFusion from absorbing
        # the dynamic spline message as a 2-D Gemm bias (rejected by QNN 2.27).
        # This does not fold BN or change learned parameters.
        return op('Gemm', [source, const(out+'_weight', weight.T),
                          const(out+'_zero_bias', np.zeros(weight.shape[0], np.float32))], out)
    def message(source, idx, channels, out):
        weights = deep.get(f'W_backbone_{name}_conv_block{idx}_conv_weight')
        model, _, _ = base.build_model(variant, n, k, channels, 64, weights)
        # Both convolutions share dynamic neighbors/coefficients; only x changes.
        shared = {s['name'] for s in base.input_specs(variant, n, k, channels, 'float32', 'int32')} - {'x'}
        rename = lambda key: source if key == 'x' else (key if key in shared else out+'_'+key)
        for tensor in model.graph.initializer:
            copy = onnx.TensorProto(); copy.CopyFrom(tensor); copy.name = rename(tensor.name); init.append(copy)
        for node in model.graph.node:
            copy = onnx.NodeProto(); copy.CopyFrom(node)
            for i, key in enumerate(copy.input): copy.input[i] = rename(key)
            for i, key in enumerate(copy.output): copy.output[i] = rename(key)
            copy.name = out+'_'+copy.name
            if node.op_type == 'MatMul' and list(node.output) == ['out']:
                copy.op_type = 'Gemm'
                copy.input.append(const(out+'_projection_zero_bias', np.zeros(64,np.float32)))
            nodes.append(copy)
        return rename('out')
    slice_params = [const('slice_start', np.array([0], np.int64)), const('slice_end', np.array([n], np.int64)), const('slice_axis', np.array([0], np.int64))]
    raw = op('Slice', ['x'] + slice_params, 'real_x')
    m1 = message('x', 1, cin, 'message1')
    root1 = dense(raw, deep.get(f'W_backbone_{name}_conv_block1_conv_lin_weight'), 'root1')
    raw1 = op('Add', [m1, root1], 'raw1')
    h = op('Relu', [bn(raw1, 'conv_block1_norm_module', 'bn1')], 'h')
    zero = const('zero_sentinel', np.zeros((1,64), np.float32))
    hz = op('Concat', [h, zero], 'h_zero', axis=0)
    m2 = message(hz, 2, 64, 'message2')
    root2 = dense(h, deep.get(f'W_backbone_{name}_conv_block2_conv_lin_weight'), 'root2')
    raw2 = op('Add', [m2, root2], 'raw2')
    b2 = bn(raw2, 'conv_block2_norm_module', 'bn2')
    skip = dense(raw, head.get(f'W_backbone_{name}_conv_block2_lin_mlp_weight'), 'skip')
    bs = bn(skip, 'conv_block2_norm_skip_module', 'bnskip')
    op('Relu', [op('Add', [b2, bs], 'residual')], 'out')
    specs = base.input_specs(variant, n, k, cin, 'float32', 'int32')
    types = {'float32': onnx.TensorProto.FLOAT, 'int32': onnx.TensorProto.INT32}
    inputs = [helper.make_tensor_value_info(s['name'], types[s['dtype']], s['shape']) for s in specs]
    output = helper.make_tensor_value_info('out', onnx.TensorProto.FLOAT, [n,64])
    model = helper.make_model(helper.make_graph(nodes, 'dagr_real_'+name+'_'+variant, inputs, [output], initializer=init),
                              producer_name='HandyEvent hybrid feasibility', opset_imports=[helper.make_opsetid('',17)])
    model.ir_version = 10
    onnx.checker.check_model(model, full_check=True)
    return model, specs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'.dagr-runs/npu-event-followup/hybrid-models')
    parser.add_argument('--layer', default='layer2', choices=['layer2','layer3','layer4','layer5'])
    parser.add_argument('--variants', nargs='+', default=['a','b'], choices=['a','b'])
    parser.add_argument('--dataset', choices=['official','dsec'], default='official')
    parser.add_argument('--shape-only', nargs=2, type=int, metavar=('N','K'))
    args = parser.parse_args()
    deep, head = Bundle(ASSETS/'golden_deep'), Bundle(ASSETS/'golden_head')
    name = args.layer
    if args.dataset == 'official':
        x, pos, edges = (deep.get(name+'_in_'+s) for s in ['x','pos','edge'])
        expected = deep.get(name+'_out_x')
    else:
        fixture = Bundle(ROOT/'.dagr-runs/integration-assets/golden_event_dsec0')
        pool = 'pool'+str(int(name[-1])-1)
        pos, edges = fixture.get(pool+'_pos'), fixture.get(pool+'_edges')
        x = np.concatenate((fixture.get(pool+'_x'),pos[:,:2]),axis=1)
        expected = fixture.get(name+'_x')
    data, degrees = adjacency(pos, edges, {'layer2':.0625,'layer3':.1,'layer4':.2,'layer5':.4}[name])
    n, cin = x.shape
    data['x'] = np.concatenate((x, np.zeros((1,cin),np.float32)))
    k = data['neighbors'].shape[1]
    if args.shape_only: n,k = args.shape_only
    for variant in args.variants:
        case = f'hybrid_{name}_{variant}_n{n}_k{k}'
        dest = args.output/case; dest.mkdir(parents=True,exist_ok=True)
        model, specs = build(variant,n,k,cin,name,deep,head)
        base.onnx_modules()[0].save_model(model,dest/'model.onnx')
        check = None
        if not args.shape_only:
            inputs = base.case_inputs(variant,data,'float32','int32')
            actual = base.run_cpu(model,inputs)
            diff = np.abs(actual-expected)
            check = dict(max_abs=float(diff.max()),normalized_max_abs=float(diff.max()/np.abs(expected).max()),finite=bool(np.isfinite(actual).all()))
            assert check['finite'] and check['normalized_max_abs']<1e-4, check
            for s in specs:
                s['file'] = s['name']+'.bin'
                inputs[s['name']].tofile(dest/s['file'])
            expected.tofile(dest/'expected.bin')
        for s in specs: s['bytes']=int(np.prod(s['shape']))*4
        manifest = dict(schema_version=1,case_id=case,model='model.onnx',variant=variant,layer=name,
            shape=dict(n=n,k=k,cin=cin,cout=64,bases=25),inputs=specs,
            outputs=[dict(name='out',shape=[n,64],dtype='float32')],
            includes_epilogue=True,bn_folded=False,sentinel_reset_after_conv1=True,
            input_bytes=sum(s['bytes'] for s in specs),output_bytes=n*64*4,
            inputs_materialized=not bool(args.shape_only),float_io_dtype='float32',
            timing_scope='full residual block session.run; excludes graph/pool/image/packing',
            expected_file=None if args.shape_only else 'expected.bin',cpu_check=check,
            graph_edges=None if args.shape_only else int(edges.shape[1]),
            graph_order='saved edge order within destination; no degree truncation',
            source=f'{args.dataset} graph/features; golden_deep/golden_head actual trained weights',
            model_sha256=hashlib.sha256((dest/'model.onnx').read_bytes()).hexdigest())
        base.write_json(dest/'manifest.json',manifest)
        print(json.dumps(dict(case=case,check=check,shape=manifest['shape']),ensure_ascii=False),flush=True)


if __name__ == '__main__': main()
