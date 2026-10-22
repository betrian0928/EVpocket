"""Independent Torch/NumPy DAGr reference, validated against desktop tensors.

No Android/native calls are made. Online degree-one open-spline basis and
destination aggregation follow the upstream mathematical model; fixture-based
checks must pass before new predictions are exported.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import math

from export_dagr_rgb import load_official_state, load_definitions, sha256


class Bundle:
    def __init__(self, root, np):
        self.root, self.np = Path(root), np
        self.meta = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))

    def array(self, key):
        m = self.meta["streams"][key]
        data = (self.root / f"{key}.bin").read_bytes()
        assert len(data) == m["bytes"]
        assert hashlib.sha256(data).hexdigest().startswith(m["sha256_16"])
        return self.np.frombuffer(data, dtype=m["dtype"]).reshape(m["shape"]).copy()


class Reference:
    def __init__(self, state, torch, np):
        self.state, self.torch, self.np = state, torch, np
        self.checks = []

    def tensor(self, value):
        return self.torch.as_tensor(value)

    def compare(self, name, got, expected, tolerance=1e-4):
        if isinstance(got, self.torch.Tensor):
            got = got.detach().cpu().numpy()
        assert got.shape == expected.shape, (name, got.shape, expected.shape)
        worst = float(self.np.max(self.np.abs(got - expected))) if got.size else 0.
        scale = float(self.np.max(self.np.abs(expected))) if got.size else 0.
        error = worst / max(scale, 1e-10)
        assert self.np.isfinite(got).all() and error < tolerance, (name, worst, error)
        self.checks.append(dict(stage=name, max_abs=worst, normalized_max_abs=error))

    def conv(self, x, pos, edges, prefix, max_value):
        torch = self.torch
        w = self.state[prefix + ".weight"]
        root = self.state[prefix + ".lin.weight"]
        n, cout = len(x), w.shape[-1]
        out = torch.zeros((n, cout), dtype=torch.float32)
        # Upstream reproducible=True converts to sparse adjacency sorted dst/src.
        if edges.shape[1]:
            order = torch.argsort(edges[1].long()*max(n, 1) + edges[0].long())
            edges = edges[:, order]
        for start in range(0, edges.shape[1], 1024):
            src, dst = edges[:, start:start+1024].long()
            attr = torch.clamp((pos[src, :2] - pos[dst, :2]) / (2 * max_value) + .5, 0., 1.)
            v = attr * 4
            lo = v.floor().long()
            frac = v - lo
            hi = torch.minimum(lo + 1, torch.full_like(lo, 4))
            basis = [(1-frac[:, 0])*(1-frac[:, 1]), frac[:, 0]*(1-frac[:, 1]),
                     (1-frac[:, 0])*frac[:, 1], frac[:, 0]*frac[:, 1]]
            slots = [lo[:, 0]+5*lo[:, 1], hi[:, 0]+5*lo[:, 1],
                     lo[:, 0]+5*hi[:, 1], hi[:, 0]+5*hi[:, 1]]
            effective = w[slots[0]] * basis[0][:, None, None]
            for slot, weight in zip(slots[1:], basis[1:]):
                effective += w[slot] * weight[:, None, None]
            messages = torch.bmm(x[src, None, :], effective).squeeze(1)
            out.index_add_(0, dst, messages)
        out += torch.nn.functional.linear(x, root)
        bias = self.state.get(prefix + ".bias")
        if bias is not None:
            out += bias
        return out

    def bn(self, x, prefix):
        s = self.state
        return self.torch.nn.functional.batch_norm(
            x, s[prefix + ".running_mean"], s[prefix + ".running_var"],
            s[prefix + ".weight"], s[prefix + ".bias"], training=False, eps=1e-5)

    def conv_block(self, x, pos, edges, prefix, max_value):
        y = self.conv(x, pos, edges, prefix + ".conv", max_value)
        return self.bn(y, prefix + ".norm.module").relu()

    def layer(self, x, pos, edges, prefix, max_value):
        mid = self.conv_block(x, pos, edges, prefix + ".conv_block1", max_value)
        raw2 = self.conv(mid, pos, edges, prefix + ".conv_block2.conv", max_value)
        skip = self.torch.nn.functional.linear(x, self.state[prefix + ".conv_block2.lin.mlp.weight"])
        return (self.bn(raw2, prefix + ".conv_block2.norm.module") +
                self.bn(skip, prefix + ".conv_block2.norm_skip.module")).relu()

    def graph(self, pos_int, radius=4, queue_depth=128, max_neighbors=16, delta_t=10000):
        """Final per-pixel queues + source-index causal square spiral, vectorized over destinations."""
        np = self.np
        p = np.asarray(pos_int, dtype=np.int64)
        n = len(p)
        if not n:
            return np.zeros((2, 0), dtype=np.int32)
        ids = np.arange(n)
        cell = p[:, 1] * 320 + p[:, 0]
        assert (cell >= 0).all() and (cell < 320*215).all()
        order = np.argsort(cell, kind="stable")
        count = np.bincount(cell, minlength=320*215)
        begin = np.cumsum(count) - count
        filled = np.minimum(count, queue_depth)
        depth = int(filled.max())
        queue = np.full((320*215, depth), -1, dtype=np.int32)
        for q in range(depth):
            cells = np.flatnonzero(filled > q)
            queue[cells, q] = order[begin[cells] + count[cells] - 1 - q]
        incoming = np.full((n, max_neighbors), -1, dtype=np.int32)
        incoming[:, 0] = ids
        counts = np.ones(n, dtype=np.int32)
        sx, sy, dx, dy = 0, 0, 0, -1
        for _ in range((2*radius+1)**2):
            xx, yy = p[:, 0]+sx, p[:, 1]+sy
            dst = ids[(counts < max_neighbors) & (xx >= 0) & (xx < 320) & (yy >= 0) & (yy < 215)]
            cells = yy[dst]*320+xx[dst]
            q = 0
            while len(dst):
                alive = (filled[cells] > q) & (counts[dst] < max_neighbors)
                dst, cells = dst[alive], cells[alive]
                if not len(dst):
                    break
                src = queue[cells, q]
                admissible = (src < dst) & (p[dst, 2] - p[src, 2] <= delta_t)
                chosen = dst[admissible]
                incoming[chosen, counts[chosen]] = src[admissible]
                counts[chosen] += 1
                q += 1
            if sx == sy or (sx < 0 and sx == -sy) or (sx > 0 and sx == 1-sy):
                dx, dy = -dy, dx
            sx, sy = sx+dx, sy+dy
        src = incoming[incoming >= 0]
        dst = np.repeat(ids, counts).astype(np.int32)
        return np.stack((src, dst))

    def denormalize(self, pos):
        np = self.np
        if isinstance(pos, self.torch.Tensor):
            pos = pos.numpy()
        return (pos*np.array([320, 215, 1_000_000], dtype=np.float32)+np.float32(1e-3)).astype(np.int32)

    def pool(self, x, pos, edges, size, aggr="max"):
        np = self.np
        x, pos, edges = [v.numpy() if isinstance(v, self.torch.Tensor) else v for v in (x, pos, edges)]
        size = np.array(size, dtype=np.float32)
        assert len(size) == 4
        coords = np.zeros((len(pos), 4), dtype=np.float32)
        coords[:, :3] = pos
        digits = (coords / size).astype(np.int64)
        nvox = (np.array([.9999999, .9999999, .9999999, 0], dtype=np.float32) / size).astype(np.int64)+1
        strides = np.array([1, nvox[0], nvox[0]*nvox[1], nvox[0]*nvox[1]*nvox[2]])
        voxel_ids = (digits * strides).sum(axis=1)
        raw_ids, inv, counts = np.unique(voxel_ids, return_inverse=True, return_counts=True)
        c = len(raw_ids)
        # Float64 only for permutation-insensitive means, rounded back to fp32
        # before the official pixel snapping. Validation covers final geometry.
        sum_pos = np.zeros((c, 3), dtype=np.float64)
        np.add.at(sum_pos, inv, pos)
        pos_out = (sum_pos / counts[:, None]).astype(np.float32)
        wh_inv = np.array([1/320, 1/215], dtype=np.float32)
        pos_out[:, :2] = np.floor((pos_out[:, :2]+np.float32(1e-5))/wh_inv)*wh_inv
        if aggr == "max":
            out_x = np.full((c, x.shape[1]), -np.inf, dtype=np.float32)
            np.maximum.at(out_x, inv, x)
        else:
            sums = np.zeros((c, x.shape[1]), dtype=np.float64)
            np.add.at(sums, inv, x)
            out_x = (sums / counts[:, None]).astype(np.float32)
        mapped = inv[edges.astype(np.int64)]
        mapped = mapped[:, mapped[0] != mapped[1]]
        dedup = np.unique(mapped.T, axis=0).T.astype(np.int32)
        return self.tensor(out_x), self.tensor(pos_out), self.tensor(dedup), inv.astype(np.int32)

    def validate(self, root):
        t = self.tensor
        small = Bundle(root / "golden_block1_small", self.np)
        x, pos, edges = [t(small.array(k)) for k in ("00_x_in", "00_pos", "01_edge_index")]
        pos_i = self.denormalize(pos)
        assert self.np.array_equal(self.graph(pos_i), edges.numpy()), "small graph edge sequence"
        self.checks.append(dict(stage="small_graph_edge_sequence", exact=True, edges=edges.shape[1]))
        self.compare("block1_small_conv1", self.conv(x, pos, edges,
                     "backbone.conv_block1.conv_block1.conv", .03125), small.array("06_conv_official"))
        full_small = Bundle(root / "golden_block1_full", self.np)
        x, pos, edges = [t(full_small.array(k)) for k in ("00_x_in", "00_pos", "00_edge_index")]
        self.compare("block1_small_layer", self.layer(x, pos, edges,
                     "backbone.conv_block1", .03125), full_small.array("17_block_out"))
        deep = Bundle(root / "golden_deep", self.np)
        pool_sizes = deep.meta["pool_voxel_size"]
        for k in range(2, 5):
            x, pos, edges = [t(deep.array(f"pool{k}_in_{s}")) for s in ("x", "pos", "edge")]
            px, pp, pe, _ = self.pool(x, pos, edges, pool_sizes[f"pool{k}"], "mean" if k == 4 else "max")
            assert self.np.array_equal(pe.numpy(), deep.array(f"pool{k}_out_edge")), f"pool{k} edges"
            self.compare(f"pool{k}_x", px, deep.array(f"pool{k}_out_x"))
            self.compare(f"pool{k}_pos", pp, deep.array(f"pool{k}_out_pos"), 2e-6)
        pg = Bundle(root / "golden_pool1_small", self.np)
        x, pos, edges = [t(pg.array(f"00_in_{s}")) for s in ("x", "pos", "edge")]
        px, pp, pe, inv = self.pool(x, pos, edges, pg.meta["voxel_size"])
        assert self.np.array_equal(inv, pg.array("02_inv")), "pool1 cluster ids"
        assert self.np.array_equal(pe.numpy(), pg.array("04_edge_dedup")), "pool1 edges"
        self.compare("pool1_x", px, pg.array("07_x_max"))
        self.compare("pool1_pos", pp, pg.array("06_pos_round"), 2e-6)
        full = Bundle(root / "golden_block1", self.np)
        pos = t(full.array("00_pos"))
        pos_i = self.denormalize(pos)
        rebuilt = self.graph(pos_i)
        assert rebuilt.shape[1] == full.meta["n_edges"]
        if (full.root / "01_edge_index.bin").exists():
            assert self.np.array_equal(rebuilt, full.array("01_edge_index")), "full graph edge sequence"
            self.checks.append(dict(stage="full_graph_edge_sequence", exact=True, edges=rebuilt.shape[1]))
        else:
            self.checks.append(dict(stage="full_graph_count", exact_count=True, edges=rebuilt.shape[1],
                                   limitation="raw full edge sequence was trimmed from checked-in assets; numerical conv and pooled edges checked instead"))
        x = t(full.array("00_x_in"))
        self.compare("full_graph_conv1", self.conv(x, pos, t(rebuilt),
                     "backbone.conv_block1.conv_block1.conv", .03125), full.array("06_conv_official"))
        pgfull = Bundle(root / "golden_pool1_scale", self.np)
        px, pp, pe, inv = self.pool(x, pos, t(rebuilt), pgfull.meta["voxel_size"])
        assert self.np.array_equal(pe.numpy(), pgfull.array("04_edge_dedup")), "full pool1 edge sequence"
        assert self.np.array_equal(self.np.bincount(inv), pgfull.array("02_counts")), "full pool1 counts"
        self.compare("full_pool1_x", px, pgfull.array("07_x_max"))
        self.compare("full_pool1_pos", pp, pgfull.array("06_pos_round"), 2e-6)
        for k, m in zip(range(2, 6), [.0625, .1, .2, .4]):
            x, pos, edges = [t(deep.array(f"layer{k}_in_{s}")) for s in ("x", "pos", "edge")]
            self.compare(f"layer{k}", self.layer(x, pos, edges,
                         f"backbone.layer{k}", m), deep.array(f"layer{k}_out_x"))
        head = Bundle(root / "golden_head", self.np)
        for k, m in ((1, .2), (2, .4)):
            x, pos, edges = [t(head.array(f"head{k}_in_{s}")) for s in ("x", "pos", "edge")]
            stem = self.conv_block(x, pos, edges, f"head.stem{k}", m)
            self.compare(f"head{k}_stem", stem, head.array(f"head{k}_stem_out"))
            cls = self.conv_block(stem, pos, edges, f"head.cls_conv{k}", m)
            reg = self.conv_block(stem, pos, edges, f"head.reg_conv{k}", m)
            self.compare(f"head{k}_cls", cls, head.array(f"head{k}_cls_conv_out"))
            self.compare(f"head{k}_reg", reg, head.array(f"head{k}_reg_conv_out"))
            for pred, feat in (("cls", cls), ("reg", reg), ("obj", reg)):
                value = self.conv(feat, pos, edges, f"head.{pred}_pred{k}", m)
                self.compare(f"head{k}_{pred}_pred", value, head.array(f"head{k}_{pred}_pred_nodes"))
        return self.checks


def generate_fixture(ref, assets, golden_root, name, pos_np, polarity_np, event_source):
    """Export independently evaluated complete event path using CPU RGB feature maps."""
    torch, np = ref.torch, ref.np
    import torchvision
    ns = dict(torch=torch, torchvision=torchvision, np=np)
    load_definitions(assets / "net.py", {"_sample_features"}, ns)
    load_definitions(assets / "model_utils.py",
                     {"init_grid_and_stride", "batched_nms_coordinate_trick", "postprocess_network_output"}, ns)
    rgb = Bundle(assets / "golden_rgb_dsec0", np)
    deep = Bundle(golden_root / "golden_deep", np)
    feature = [ref.tensor(rgb.array(f"feature_{k}")) for k in range(5)]
    fixture = assets / name
    fixture.mkdir(parents=True, exist_ok=True)
    metadata = dict(schema=1, source="independent Torch/NumPy graph reference validated against existing desktop goldens; official Torch RGB maps",
        event_source=event_source, num_nodes=len(pos_np), height=215, width=320, num_classes=2,
        strides=[22,43], output_sizes=[[10,14],[5,7]],
        checkpoint_sha256=sha256(assets / "dagr_s_50.pth"), model_sha256=sha256(assets / "dagr_rgb.onnx"),
        upstream_commit=(assets / "upstream_commit.txt").read_text().strip(),
        independent_validation_passed=len(ref.checks), torch_version=torch.__version__,
        graph_contract="int(float32(pos*[320,215,1000000])+1e-3); final newest-first pixel queues Q128; causal index; spiral radius4; dt10000; self first; max16",
        numerical_contract="online open degree1 K5 spline; destination/source sorted aggregation; official checkpoint BN/residual; float64 means rounded fp32 before upstream pixel snapping",
        dense_collision_policy="deterministic last node in ascending canonical pool order wins; shared winner across cls/reg/obj; an export contract, not a claim of uniquely fixed upstream CUDA collision winners",
        image_fixture="golden_rgb_dsec0", spatial_provenance_caveat="No calibration/rectification is executed here. DSEC-DET preprocessing remaps benchmark images into the event view; these assets do not establish calibration-free physical camera pairing.",
        pool_node_counts=[], pool_edge_counts=[], stages=[], dense_collisions=[], streams={})
    def save(key, value):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        value = np.ascontiguousarray(value)
        if value.dtype == np.int64:
            value = value.astype(np.int32)
        assert value.dtype in (np.dtype("float32"), np.dtype("int32")), (key, value.dtype)
        assert np.isfinite(value).all(), key
        blob = value.tobytes()
        (fixture / f"{key}.bin").write_bytes(blob)
        digest = hashlib.sha256(blob).hexdigest()
        metadata["streams"][key] = dict(shape=list(value.shape), dtype=str(value.dtype), bytes=len(blob),
                                         sha256_16=digest[:16], sha256=digest)
    def stage(key, x, pos, edges, counts=None):
        metadata["stages"].append(key)
        for suffix, value in (("x",x),("pos",pos),("edges",edges)):
            save(f"{key}_{suffix}", value)
        if counts is not None:
            save(f"{key}_counts", counts)
    def sample(k, pos):
        return ns["_sample_features"](pos[:,0]*320, pos[:,1]*215, torch.zeros(len(pos)),
                                        feature[k],320,215,1,"bilinear")
    save("image", rgb.array("image"))
    save("event_pos", pos_np)
    save("event_polarity", polarity_np)
    save("event_pos_int", ref.denormalize(pos_np))
    heads = []
    if len(pos_np):
        pos = ref.tensor(pos_np)
        edges = ref.tensor(ref.graph(ref.denormalize(pos_np)))
        x = torch.cat((ref.tensor(polarity_np).reshape(-1,1), sample(0,pos), pos[:,:2]), dim=1)
        save("block1_input_x", x)
        x = ref.layer(x,pos,edges,"backbone.conv_block1",.03125)
        stage("block1",x,pos,edges)
        head_inputs = {}
        for pool_k, max_value in zip(range(1,5), [.0625,.1,.2,.4]):
            x = torch.cat((x,sample(pool_k,pos)),dim=1)
            x,pos,edges,inv = ref.pool(x,pos,edges,deep.meta["pool_voxel_size"][f"pool{pool_k}"],
                                     "mean" if pool_k == 4 else "max")
            counts = np.bincount(inv, minlength=len(pos)).astype(np.int32)
            save(f"pool{pool_k}_inv",inv)
            stage(f"pool{pool_k}",x,pos,edges,counts)
            metadata["pool_node_counts"].append(len(pos))
            metadata["pool_edge_counts"].append(edges.shape[1])
            x = ref.layer(torch.cat((x,pos[:,:2]),dim=1),pos,edges,f"backbone.layer{pool_k+1}",max_value)
            stage(f"layer{pool_k+1}",x,pos,edges)
            if pool_k >= 3:
                head_inputs[pool_k-2] = (x,pos,edges)
        for k,max_value,h,w in ((1,.2,10,14),(2,.4,5,7)):
            x,pos,edges = head_inputs[k]
            stem = ref.conv_block(x,pos,edges,f"head.stem{k}",max_value)
            stage(f"stem{k}",stem,pos,edges)
            cls = ref.conv_block(stem,pos,edges,f"head.cls_conv{k}",max_value)
            reg = ref.conv_block(stem,pos,edges,f"head.reg_conv{k}",max_value)
            stage(f"cls_conv{k}",cls,pos,edges)
            stage(f"reg_conv{k}",reg,pos,edges)
            cells_xy = (pos[:,:2] / torch.tensor([1/w,1/h],dtype=torch.float32)).to(torch.int32).numpy()
            assert (cells_xy >= 0).all() and (cells_xy < np.array([w,h])).all()
            cells = cells_xy[:,1]*w+cells_xy[:,0]
            counts = np.bincount(cells,minlength=h*w)
            winners = np.full(h*w,-1,dtype=np.int32)
            for i,cell in enumerate(cells):
                winners[cell] = i
            save(f"head{k}_dense_winners",winners)
            metadata["dense_collisions"].append(dict(scale=k-1, nodes=len(pos),
                occupied_cells=int((counts > 0).sum()), collision_cells=int((counts > 1).sum()),
                extra_nodes=int(np.maximum(counts-1,0).sum())))
            predictions = {}
            for pred,feat,channels in (("cls",cls,2),("reg",reg,4),("obj",reg,1)):
                nodes = ref.conv(feat,pos,edges,f"head.{pred}_pred{k}",max_value)
                stage(f"{pred}_pred{k}",nodes,pos,edges)
                dense = torch.zeros((1,channels,h*w))
                occupied = np.flatnonzero(winners >= 0)
                dense[0,:,occupied] = nodes[winners[occupied]].T
                predictions[pred] = dense.reshape(1,channels,h,w)
            heads.append(predictions)
    else:
        for h,w in ((10,14),(5,7)):
            heads.append({pred:torch.zeros((1,c,h,w)) for pred,c in (("cls",2),("reg",4),("obj",1))})
    pred_scales = []
    for k,head in enumerate(heads):
        fused = {}
        for pred in ("cls","reg","obj"):
            save(f"event_{pred}_{k}",head[pred])
            fused[pred] = head[pred] + ref.tensor(rgb.array(f"{pred}_{k}"))
            save(f"fused_{pred}_{k}",fused[pred])
        pred_scales.append(torch.cat((fused["reg"],fused["obj"].sigmoid(),fused["cls"].sigmoid()),dim=1))
    decoded = torch.cat([v.flatten(start_dim=2) for v in pred_scales],dim=2).permute(0,2,1).clone()
    grid,stride = ns["init_grid_and_stride"]([(10,14),(5,7)],[22,43],"torch.FloatTensor")
    decoded[...,:2] = (decoded[...,:2]+grid)*stride
    decoded[...,2:4] = torch.exp(decoded[...,2:4])*stride
    save("decoded",decoded)
    for filtering in (False,True):
        pred = ns["postprocess_network_output"](decoded.clone(),num_classes=2,conf_thre=.001,
                  nms_thre=.65,height=215,width=320,filtering=filtering)[0]
        prefix = "filtered" if filtering else "unfiltered"
        for key,value in pred.items():
            save(f"{prefix}_{key}",value)
    # Manifest is the completion marker; write it only after every payload exists.
    (fixture / "manifest.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(fixture=name,nodes=len(pos_np),pool_nodes=metadata["pool_node_counts"],
          pool_edges=metadata["pool_edge_counts"],streams=len(metadata["streams"]),
          dense_collisions=metadata["dense_collisions"],filtered_boxes=metadata["streams"]["filtered_boxes"]["shape"][0])),flush=True)
    return metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--golden-root", type=Path, required=True)
    p.add_argument("--deps", type=Path, action="append", default=[])
    p.add_argument("--generate-fixtures", action="store_true")
    args = p.parse_args()
    for dep in reversed(args.deps):
        sys.path.insert(0, str(dep.resolve()))
    import torch
    import numpy as np
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    state = load_official_state(args.assets / "dagr_s_50.pth", torch, np)
    ref = Reference(state, torch, np)
    with torch.inference_mode():
        checks = ref.validate(args.golden_root)
    result = dict(reference="independent Torch online spline/BN/residual math against existing desktop goldens",
                  checks=checks, passed=len(checks))
    (args.assets / "cpu_reference_validation.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))
    if args.generate_fixtures:
        with torch.inference_mode():
            singleton_pos = np.array([[160/320,100/215,1]],dtype=np.float32)
            generate_fixture(ref,args.assets,args.golden_root,"golden_event_singleton",singleton_pos,
                             np.array([[1]],dtype=np.float32),"synthetic singleton at pixel160,100; centered timestamp1000000us; polarity+1; real benchmark RGB image0")
            generate_fixture(ref,args.assets,args.golden_root,"golden_event_empty",np.empty((0,3),dtype=np.float32),
                             np.empty((0,1),dtype=np.float32),"empty window defined as zero event maps; real benchmark RGB image0")
            replay = Bundle(args.assets / "dsec_replay_0",np)
            generate_fixture(ref,args.assets,args.golden_root,"golden_event_dsec0",replay.array("event_pos"),
                             replay.array("event_polarity"),replay.meta)


if __name__ == "__main__":
    main()
