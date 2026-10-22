#!/usr/bin/env python3
"""Conditional real DAGr tail: layers2-5, event pools2-4, heads and dense output.

All adjacency, basis, pool membership, pooled coordinates, pooled image features,
and dense winner indices remain runtime inputs. The saved DSEC fixture supplies
them without rebuilding or truncating a graph. This is not a deployable one-copy
hybrid: graph/coordinate generation and image sampling/pooling are excluded.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

import export_dagr_npu_gate0 as base
import export_dagr_npu_hybrid_layer as layer_export
from prepare_dagr_npu_hybrid_fixture import Source, pack_graph

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Tail:
    def __init__(self, variant, reference, deep, head):
        self.onnx, self.h, self.nh = base.onnx_modules()
        self.variant, self.reference, self.deep, self.head = variant, reference, deep, head
        self.nodes, self.constants, self.inputs, self.specs = [], [], {}, []
        self.expected, self.debug_shapes, self.graphs, self.pool_info = {}, {}, {}, []

    def const(self, name, value):
        self.constants.append(self.nh.from_array(np.ascontiguousarray(value), name=name))
        return name

    def op(self, kind, args, out, **attrs):
        self.nodes.append(self.h.make_node(kind, args, [out], name=out, **attrs))
        return out

    def inp(self, name, value):
        value = np.ascontiguousarray(value)
        assert name not in self.inputs
        self.inputs[name] = value
        self.specs.append(dict(name=name, shape=list(value.shape), dtype=str(value.dtype),
                               file=name+'.bin', bytes=value.nbytes))
        return name

    def track(self, name, expected):
        self.expected[name] = expected
        self.debug_shapes[name] = list(expected.shape)
        return name

    def append_model(self, model, prefix, bindings, output_name):
        rename = lambda key: bindings[key] if key in bindings else (output_name if key == 'out' else prefix+key)
        for tensor in model.graph.initializer:
            tensor = copy.deepcopy(tensor)
            tensor.name = rename(tensor.name)
            self.constants.append(tensor)
        for node in model.graph.node:
            node = copy.deepcopy(node)
            for i, key in enumerate(node.input):
                node.input[i] = rename(key)
            for i, key in enumerate(node.output):
                node.output[i] = rename(key)
            node.name = prefix + node.name
            self.nodes.append(node)
        return output_name

    def zero_sentinel(self, x, channels, name):
        return self.op('Concat', [x, self.const(name+'_zero', np.zeros((1, channels), np.float32))], name, axis=0)

    def reshape(self, x, shape, name):
        return self.op('Reshape', [x, self.const(name+'_shape', np.array(shape, np.int64))], name)

    def graph_inputs(self, layer):
        ref = self.reference
        pos, edges = ref.load(layer+'_pos'), ref.load(layer+'_edges')
        lv = int(layer[-1])
        graph, stats = pack_graph(pos, edges, [0.0625, 0.1, 0.2, 0.4][lv-2])
        n, k = stats['n'], stats['max_incoming_degree']
        if self.variant == 'b':
            bindings = dict(projected_indices=self.inp(layer+'_projected_indices', graph['projected_indices']),
                            coefficients=self.inp(layer+'_coefficients', graph['projected_coefficients']))
        else:
            bindings = dict(neighbors=self.inp(layer+'_neighbors', graph['neighbors']),
                            basis=self.inp(layer+'_basis', graph['basis']))
        self.graphs[layer] = dict(n=n, k=k, bindings=bindings, stats=stats)
        return n, k, bindings

    def residual(self, number, source):
        name = f'layer{number}'
        n, k, bindings = self.graph_inputs(name)
        cin = 82 if number == 2 else 130
        model, _ = layer_export.build(self.variant, n, k, cin, name, self.deep, self.head)
        value = self.append_model(model, name+'_', dict(bindings, x=source), name+'_out')
        return self.track(value, self.reference.load(name+'_x'))

    def pool(self, number, source):
        name = f'pool{number}'
        inv, counts = self.reference.load(name+'_inv'), self.reference.load(name+'_counts')
        n, clusters, capacity = len(inv), len(counts), int(counts.max())
        assert inv.shape == (n,) and np.all((inv >= 0) & (inv < clusters))
        np.testing.assert_array_equal(np.bincount(inv, minlength=clusters), counts)
        assert np.all(counts > 0)
        members = np.full((clusters, capacity), n, np.int32)
        cursor = np.zeros(clusters, np.int32)
        for node, cluster in enumerate(inv):
            members[cluster, cursor[cluster]] = node
            cursor[cluster] += 1
        # Original member order is source-node order. No cluster cap or deletion.
        np.testing.assert_array_equal(np.sort(members[members < n]), np.arange(n))
        pad_value = 0 if number == 4 else -np.inf
        padded = self.op('Concat', [source, self.const(name+'_sentinel', np.full((1,64), pad_value, np.float32))],
                         name+'_padded', axis=0)
        gather = self.op('Gather', [padded, self.inp(name+'_members', members)], name+'_members_x', axis=0)
        if number == 4:
            summed = self.op('ReduceSum', [gather, self.const(name+'_axis', np.array([1], np.int64))],
                             name+'_sum', keepdims=0)
            event = self.op('Div', [summed, self.inp(name+'_counts', counts[:,None].astype(np.float32))], name+'_event')
        else:
            event = self.op('ReduceMax', [gather], name+'_event', axes=[1], keepdims=0)
        saved = self.reference.load(name+'_x')
        self.track(event, saved[:,:64])
        # max/mean aggregation is channel-separable. Saved pooled image columns
        # supply exactly the omitted sampling + image pooling result, dynamically.
        pooled = self.op('Concat', [event, self.inp(name+'_pooled_image', saved[:,64:])], name+'_out', axis=1)
        self.track(pooled, saved)
        pos = self.reference.load(name+'_pos')
        next_input = self.op('Concat', [pooled, self.inp(name+'_xy', pos[:,:2])], name+'_with_xy', axis=1)
        self.pool_info.append(dict(pool=name, input_nodes=n, clusters=clusters, member_capacity=capacity,
                                  members=n, padding_slots=clusters*capacity-n,
                                  aggregation='mean' if number == 4 else 'max',
                                  runtime_membership=True, all_nodes_preserved=True,
                                  image_channels='external already-pooled 64ch dynamic input',
                                  coordinates='external original builder output'))
        return self.zero_sentinel(next_input, 130, name+'_next_zero')

    def bn(self, source, prefix, out):
        mean = self.const(out+'_mean', self.head.get(prefix+'_running_mean'))
        variance = self.head.get(prefix+'_running_var')
        inv = self.const(out+'_inv', (np.float32(1)/np.sqrt(variance+np.float32(1e-5))).astype(np.float32))
        gamma, beta = (self.const(out+'_'+suffix, self.head.get(prefix+'_'+suffix)) for suffix in ('weight','bias'))
        centered = self.op('Sub', [source,mean], out+'_centered')
        norm = self.op('Mul', [centered,inv], out+'_normalized')
        scaled = self.op('Mul', [norm,gamma], out+'_scaled')
        return self.op('Add', [scaled,beta], out)

    def head_conv(self, source, number, graph_layer, kind, pred=False):
        name = f'{kind}{number}'
        cout = {'cls_pred':2, 'reg_pred':4, 'obj_pred':1}.get(kind,64)
        graph = self.graphs[graph_layer]
        weight_prefix = 'W_head_'+name+('' if pred else '_conv')
        weight, root = self.head.get(weight_prefix+'_weight'), self.head.get(weight_prefix+'_lin_weight')
        model, _, _ = base.build_model(self.variant, graph['n'], graph['k'], 64, cout, weight)
        # Same anti-MatMulAddFusion safeguard as the complete-layer exporter.
        for node in model.graph.node:
            if node.op_type == 'MatMul' and list(node.output) == ['out']:
                node.op_type = 'Gemm'
                node.input.append('projection_zero_bias')
                model.graph.initializer.append(self.nh.from_array(np.zeros(cout,np.float32), name='projection_zero_bias'))
        padded = self.zero_sentinel(source,64,name+'_zero')
        msg = self.append_model(model, name+'_message_', dict(graph['bindings'],x=padded), name+'_message')
        dense = self.op('Gemm', [source, self.const(name+'_root_weight',root.T),
                                 self.const(name+'_root_zero_bias',np.zeros(cout,np.float32))], name+'_root')
        raw = self.op('Add',[msg,dense],name+'_raw')
        if pred:
            out = self.op('Add',[raw,self.const(name+'_bias',self.head.get('P_head_'+name+'_bias'))],name+'_out')
        else:
            out = self.op('Relu',[self.bn(raw,'P_head_'+name+'_norm_module',name+'_bn')],name+'_out')
        return self.track(out,self.reference.load(name+'_x'))

    def heads(self, layer4, layer5):
        dense_outputs = []
        for number, source, graph_layer in ((1,layer4,'layer4'),(2,layer5,'layer5')):
            stem = self.head_conv(source,number,graph_layer,'stem')
            cls = self.head_conv(stem,number,graph_layer,'cls_conv')
            reg = self.head_conv(stem,number,graph_layer,'reg_conv')
            n = self.graphs[graph_layer]['n']
            saved_winners = self.reference.load(f'head{number}_dense_winners')
            assert np.all((saved_winners >= -1) & (saved_winners < n))
            # Original shared collision winner, runtime and unchanged. Empty cells
            # gather the zero sentinel. This preserves saved deterministic winners.
            winners = np.where(saved_winners >= 0,saved_winners,n).astype(np.int32)
            winner_input = self.inp(f'head{number}_dense_winners',winners)
            height,width = (10,14) if number == 1 else (5,7)
            for kind, feat, channels in (('cls_pred',cls,2),('reg_pred',reg,4),('obj_pred',reg,1)):
                nodes = self.head_conv(feat,number,graph_layer,kind,pred=True)
                pad = self.zero_sentinel(nodes,channels,f'{kind}{number}_dense_zero')
                dense = self.op('Gather',[pad,winner_input],f'{kind}{number}_dense_cells',axis=0)
                nchw = self.op('Transpose',[dense],f'{kind}{number}_dense_transpose',perm=[1,0])
                final = self.reshape(nchw,[1,channels,height,width],f'{kind}{number}_dense')
                self.track(final,self.reference.load(f'event_{kind.split("_")[0]}_{number-1}'))
                dense_outputs.append(self.reshape(final,[-1],f'{kind}{number}_flat'))
        return dense_outputs

    def build(self, include_heads=True):
        x = self.reference.load('pool1_x')
        xy = self.reference.load('pool1_pos')[:,:2]
        x = np.concatenate((x,xy),axis=1)
        x = np.concatenate((x,np.zeros((1,82),np.float32)),axis=0)
        current = self.inp('x',x)
        layers = {}
        for number in range(2,6):
            current = self.residual(number,current)
            layers[number] = current
            if number < 5:
                current = self.pool(number,current)
        if include_heads:
            pieces = self.heads(layers[4],layers[5])
            output = self.op('Concat',pieces,'out',axis=0)
            expected = np.concatenate([self.reference.load(f'event_{kind}_{number}').reshape(-1)
                                       for number in range(2) for kind in ('cls','reg','obj')])
        else:
            output = self.op('Concat',[self.reshape(layers[4],[-1],'layer4_flat'),
                                       self.reshape(layers[5],[-1],'layer5_flat')],'out',axis=0)
            expected = np.concatenate((self.reference.load('layer4_x').reshape(-1),self.reference.load('layer5_x').reshape(-1)))
        self.track(output,expected)
        types = {'float32':self.onnx.TensorProto.FLOAT,'int32':self.onnx.TensorProto.INT32}
        ins = [self.h.make_tensor_value_info(s['name'],types[s['dtype']],s['shape']) for s in self.specs]
        outs = [self.h.make_tensor_value_info('out',self.onnx.TensorProto.FLOAT,list(expected.shape))]
        model = self.h.make_model(self.h.make_graph(self.nodes,'dagr_conditional_tail_'+self.variant,ins,outs,initializer=self.constants),
                                 producer_name='HandyEvent real conditional hybrid tail',opset_imports=[self.h.make_opsetid('',17)])
        model.ir_version=10
        model.doc_string=__doc__
        assert not set(self.inputs).intersection(t.name for t in self.constants)
        self.onnx.checker.check_model(model,full_check=True)
        return model

    def verify(self, model):
        import onnxruntime as ort
        debug=copy.deepcopy(model)
        del debug.graph.output[:]
        for name, shape in self.debug_shapes.items():
            debug.graph.output.append(self.h.make_tensor_value_info(name,self.onnx.TensorProto.FLOAT,shape))
        options=ort.SessionOptions()
        options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.intra_op_num_threads=1
        session=ort.InferenceSession(debug.SerializeToString(),options,providers=['CPUExecutionProvider'])
        names=list(self.expected)
        outputs=session.run(names,self.inputs)
        checks={}
        for name,got in zip(names,outputs):
            reference=self.expected[name]
            diff=np.abs(got-reference)
            scale=max(float(np.abs(reference).max()),1e-12)
            check=dict(max_abs=float(diff.max()),normalized_max_abs=float(diff.max())/scale,finite=bool(np.isfinite(got).all()))
            assert check['finite'] and check['normalized_max_abs']<1e-4,(name,check)
            checks[name]=check
        # Structural graph IO is additionally exercised: both adjacency and pool
        # membership are changed through inputs after the session was created.
        dynamics=[]
        changed={k:v.copy() for k,v in self.inputs.items()}
        graph_key='layer2_projected_indices' if self.variant=='b' else 'layer2_neighbors'
        changed[graph_key][:]=self.graphs['layer2']['n']*(25 if self.variant=='b' else 1)
        graph_out=session.run(['layer2_out'],changed)[0]
        delta=float(np.max(np.abs(graph_out-outputs[names.index('layer2_out')])))
        assert delta>1e-6
        dynamics.append(dict(input=graph_key,mutation='all sources select zero sentinel',observed='layer2_out',max_change=delta))
        changed={k:v.copy() for k,v in self.inputs.items()}
        members=changed['pool2_members']
        members[0,0],members[-1,0]=members[-1,0],members[0,0]
        pool_out=session.run(['pool2_event'],changed)[0]
        delta=float(np.max(np.abs(pool_out-outputs[names.index('pool2_event')])))
        assert delta>1e-6
        dynamics.append(dict(input='pool2_members',mutation='swap one member between clusters, retain all nodes and counts',observed='pool2_event',max_change=delta))
        return dict(passed=True,checks=checks,dynamic_inputs=dynamics,
                    reference='saved independent DSEC reference previously validated against 31 desktop goldens',
                    precision='fp32 CPU mathematical equivalence within existing 1e-4 normalized gate; not bit-exact or HTP acceptance')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant',choices=['a','b'],default='b')
    parser.add_argument('--no-heads',action='store_true')
    parser.add_argument('--output',type=Path,default=ROOT/'.dagr-runs/npu-event-followup/hybrid-tail')
    args=parser.parse_args()
    assets=layer_export.ASSETS
    reference=Source(ROOT/'.dagr-runs/integration-assets/golden_event_dsec0')
    deep,head=layer_export.Bundle(assets/'golden_deep'),layer_export.Bundle(assets/'golden_head')
    tail=Tail(args.variant,reference,deep,head)
    model=tail.build(not args.no_heads)
    case='hybrid_tail_'+args.variant+'_dsec0'+('_noheads' if args.no_heads else '_heads')
    dest=args.output/case
    dest.mkdir(parents=True,exist_ok=True)
    check=tail.verify(model)
    tail.onnx.save_model(model,dest/'model.onnx')
    for spec in tail.specs:
        tail.inputs[spec['name']].tofile(dest/spec['file'])
        spec['sha256']=sha(dest/spec['file'])
    tail.expected['out'].tofile(dest/'expected.bin')
    base.write_json(dest/'cpu_verification.json',check)
    base.write_json(dest/'source_evidence.json',reference.evidence())
    manifest=dict(schema_version=1,case_id=case,model='model.onnx',variant=args.variant,
        shape=dict(n=1482,k=8,cin=82,cout=64,bases=25),inputs=tail.specs,
        outputs=[dict(name='out',shape=list(tail.expected['out'].shape),dtype='float32')],
        model_sha256=sha(dest/'model.onnx'),expected_file='expected.bin',expected_sha256=sha(dest/'expected.bin'),
        input_bytes=sum(x['bytes'] for x in tail.specs),output_bytes=tail.expected['out'].nbytes,
        float_io_dtype='float32',includes_epilogue=True,bn_folded=False,inputs_materialized=True,
        layers={k:v['stats'] for k,v in tail.graphs.items()},pools=tail.pool_info,
        includes_heads=not args.no_heads,includes_dense=not args.no_heads,
        output_order='scale1 cls/reg/obj flattened NCHW; then scale2' if not args.no_heads else 'layer4 then layer5 flattened NC',
        timing_scope='one session.run conditional tail: full layers2-5, event pools2-4'+(', 12 head convolutions and dense' if not args.no_heads else ''),
        excluded=['graph construction/dedup','pool membership and coordinates generation','image sampling and image-channel pooling',
                  'input packing','Vulkan pool1 prefix','RGB backbone/heads','RGB-event fusion','decode/NMS'],
        one_crossing_deployment=False,live_capacity_validated=False,graph_rebuilt=False,production_modified=False,
        dynamic_topology=True,cpu_check=check,
        imported_layer_exporter_sha256=sha(Path(layer_export.__file__)),
        imported_base_exporter_sha256=sha(Path(base.__file__)),script_sha256=sha(Path(__file__)),
        source_manifest_sha256=sha(reference.manifest_path),
        weight_sources=[dict(path=str(assets/name/'manifest.json'),sha256=sha(assets/name/'manifest.json'))
                        for name in ('golden_deep','golden_head')])
    base.write_json(dest/'manifest.json',manifest)
    print(json.dumps(dict(case=case,manifest=str(dest/'manifest.json'),nodes=len(model.graph.node),
                         inputs=len(tail.specs),checks=len(check['checks']),out_check=check['checks']['out']),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
