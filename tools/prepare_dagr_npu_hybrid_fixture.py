#!/usr/bin/env python3
"""Export audited deep-graph tensors for the Vulkan pool1 -> NPU boundary.

Reads saved official and independent-reference goldens. No graph construction,
neighbor truncation, production mutation, ONNX export, or device execution.
All original edges survive; row capacity is the actual maximum incoming degree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


class Source:
    def __init__(self, directory):
        self.directory = directory
        self.manifest_path = directory / "manifest.json"
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.streams = {}

    def load(self, name):
        spec = self.manifest["streams"][name]
        path = self.directory / (name + ".bin")
        sha = digest(path)
        expected_sha = spec.get("sha256") or spec["sha256_16"]
        if path.stat().st_size != spec["bytes"] or not sha.startswith(expected_sha):
            raise ValueError(f"Source identity mismatch: {path}")
        value = np.fromfile(path, dtype=np.dtype(spec["dtype"])).reshape(spec["shape"])
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite source: {path}")
        self.streams[name] = {"path": str(path), "sha256": sha, "shape": spec["shape"], "dtype": spec["dtype"]}
        return value

    def evidence(self):
        return {"manifest_path": str(self.manifest_path), "manifest_sha256": digest(self.manifest_path),
                "source": self.manifest.get("source"), "streams": self.streams}


def save_tensor(directory, name, value):
    value = np.ascontiguousarray(value)
    path = directory / (name + ".bin")
    value.tofile(path)
    return {"name": name, "file": path.name, "shape": list(value.shape), "dtype": str(value.dtype),
            "bytes": path.stat().st_size, "sha256": digest(path)}


def pack_graph(pos, edges, max_value):
    n = len(pos)
    if edges.ndim != 2 or edges.shape[0] != 2 or np.any(edges < 0) or np.any(edges >= n):
        raise ValueError("Invalid original compact graph")
    counts = np.bincount(edges[1], minlength=n).astype(np.int32)
    capacity = max(1, int(counts.max()))
    neighbors = np.full((n, capacity), n, dtype=np.int32)
    cursor = np.zeros(n, dtype=np.int32)
    edge_slot = np.empty(edges.shape[1], dtype=np.int32)
    for e, (src, dst) in enumerate(edges.T):
        slot = cursor[dst]
        neighbors[dst, slot] = src
        edge_slot[e] = slot
        cursor[dst] += 1
    if not np.array_equal(neighbors[edges[1], edge_slot], edges[0]) or not np.array_equal(cursor, counts):
        raise AssertionError("Destination packing failed original-edge roundtrip")
    attr = np.clip((pos[edges[0], :2] - pos[edges[1], :2]) /
                   np.float32(2 * max_value) + np.float32(0.5), 0, 1)
    v = attr * np.float32(4)
    lo = np.floor(v).astype(np.int32)
    hi = np.minimum(lo + 1, 4)
    frac = v - lo.astype(np.float32)
    ax, ay = frac[:, 0], frac[:, 1]
    taps = np.stack((lo[:, 0] + 5 * lo[:, 1], hi[:, 0] + 5 * lo[:, 1],
                     lo[:, 0] + 5 * hi[:, 1], hi[:, 0] + 5 * hi[:, 1]), axis=-1)
    coef = np.stack(((1-ax)*(1-ay), ax*(1-ay), (1-ax)*ay, ax*ay), axis=-1)
    padded_taps = np.zeros((n, capacity, 4), dtype=np.int32)
    padded_coef = np.zeros((n, capacity, 4), dtype=np.float32)
    padded_taps[edges[1], edge_slot] = taps
    padded_coef[edges[1], edge_slot] = coef
    basis = np.zeros((n, 25, capacity), dtype=np.float32)
    # add.at is required if a clamped upper-knot tap duplicates the lower tap.
    for tap in range(4):
        np.add.at(basis, (edges[1], taps[:, tap], edge_slot), coef[:, tap])
    np.testing.assert_allclose(basis.sum(axis=1), np.arange(capacity)[None, :] < counts[:, None], rtol=0, atol=2e-7)
    projected = (neighbors[..., None] * 25 + padded_taps).reshape(n, capacity * 4).astype(np.int32)
    stats = {"n": n, "edges": edges.shape[1], "max_incoming_degree": capacity,
             "degree_min": int(counts.min()), "degree_mean": float(counts.mean()),
             "degree_p50_p90_p99": np.percentile(counts, [50, 90, 99]).tolist(),
             "degree_histogram": np.bincount(counts).tolist(),
             "nodes_above_16": int(np.count_nonzero(counts > 16)), "padded_slots": n * capacity - edges.shape[1],
             "self_edges": int(np.count_nonzero(edges[0] == edges[1])),
             "all_original_edges_preserved": True, "per_destination_original_order_preserved": True,
             "edge_attr_max_value": max_value, "basis_kernel_flattening": "x+5*y",
             "basis_tap_order": ["00", "10", "01", "11"], "upper_knots_clamped_to_4": True}
    return {"edges_original": edges.astype(np.int32), "positions": pos.astype(np.float32),
            "neighbors": neighbors, "neighbor_counts": counts, "original_edge_slot": edge_slot,
            "edge_attr": attr, "basis_indices": padded_taps, "coefficients": padded_coef,
            "basis": basis, "projected_indices": projected,
            "projected_coefficients": padded_coef.reshape(n, capacity * 4, 1)}, stats


def export_weights(directory, deep, head, layer):
    out = directory / "weights"
    out.mkdir(parents=True, exist_ok=True)
    mapping = {
        "conv1_spline": (deep, f"W_backbone_{layer}_conv_block1_conv_weight"),
        "conv1_root": (deep, f"W_backbone_{layer}_conv_block1_conv_lin_weight"),
        "conv2_spline": (deep, f"W_backbone_{layer}_conv_block2_conv_weight"),
        "conv2_root": (deep, f"W_backbone_{layer}_conv_block2_conv_lin_weight"),
        "skip": (head, f"W_backbone_{layer}_conv_block2_lin_mlp_weight"),
    }
    result = {}
    for target, (source, key) in mapping.items():
        result[target] = save_tensor(out, target, source.load(key))
        result[target]["source_stream"] = key
    for name, prefix in (("bn1", f"P_backbone_{layer}_conv_block1_norm_module"),
                         ("bn2", f"P_backbone_{layer}_conv_block2_norm_module"),
                         ("bn_skip", f"P_backbone_{layer}_conv_block2_norm_skip_module")):
        keys = [prefix + "_" + suffix for suffix in ("running_mean", "running_var", "weight", "bias")]
        result[name] = save_tensor(out, name, np.stack([deep.load(key) for key in keys]))
        result[name]["rows"] = ["running_mean", "running_var", "gamma", "beta"]
        result[name]["source_streams"] = keys
    return result


def export_layer(output, dataset, layer_no, source, official, deep, head):
    layer, pool = f"layer{layer_no}", f"pool{layer_no-1}"
    directory = output / dataset / layer
    directory.mkdir(parents=True, exist_ok=True)
    if official:
        pool_x = source.load(pool + "_out_x")
        pos = source.load(layer + "_in_pos")
        edges = source.load(layer + "_in_edge")
        x = source.load(layer + "_in_x")
        expected = source.load(layer + "_out_x")
        original_attr = source.load(layer + "_in_attr")[:, :2]
        np.testing.assert_array_equal(np.concatenate((pool_x, pos[:, :2]), axis=1), x)
    else:
        pool_x = source.load(pool + "_x")
        pos = source.load(pool + "_pos")
        edges = source.load(pool + "_edges")
        x = np.concatenate((pool_x, pos[:, :2]), axis=1)
        expected = source.load(layer + "_x")
        original_attr = None
    max_value = [0.0625, 0.1, 0.2, 0.4][layer_no-2]
    packed, stats = pack_graph(pos, edges, max_value)
    if original_attr is not None:
        attr_error = float(np.max(np.abs(packed["edge_attr"] - original_attr)))
        np.testing.assert_allclose(packed["edge_attr"], original_attr, rtol=2e-5, atol=3e-6)
        stats["original_attr_max_abs_error"] = attr_error
    packed["x"] = np.concatenate((x, np.zeros((1, x.shape[1]), dtype=np.float32)))
    packed["pool_features_before_xy"] = pool_x
    packed["expected_out"] = expected
    tensors = {name: save_tensor(directory, name, value) for name, value in packed.items()}
    weights = export_weights(directory, deep, head, layer)
    if weights["conv1_spline"]["shape"] != [25, x.shape[1], 64] or expected.shape != (len(pos), 64):
        raise ValueError("Real model channel or output contract mismatch")
    manifest = {"schema_version": 1, "kind": "dagr_hybrid_layer_fixture", "dataset": dataset,
        "layer": layer, "shape": {"n": len(pos), "k": stats["max_incoming_degree"], "cin": x.shape[1], "cout": 64},
        "graph": stats, "tensors": tensors, "weights": weights, "bn_eps": 1e-5,
        "input_layout": "pool_features | normalized x | normalized y; one all-zero sentinel appended",
        "formula": "h=ReLU(BN1(Spline1(x)+Root1(x))); out=ReLU(BN2(Spline2(h)+Root2(h))+BNskip(Skip(x)))",
        "sentinel_rule": "Re-append a zero sentinel after BN1/ReLU; root and skip operate only on real nodes",
        "source_manifest": str(source.manifest_path), "source_manifest_sha256": digest(source.manifest_path),
        "reference_kind": "official desktop forward" if official else "saved independent reference validated against desktop goldens",
        "production_modified": False, "device_execution": False, "graph_rebuilt": False,
        "warning": "Exact fixture capacity is not a live capacity guarantee; never cap deep degree at 16",
        "pool1_boundary_bytes": {"feature80_fp32": pool_x.nbytes, "positions_fp32": pos.nbytes,
                                 "compact_edges_int32": edges.nbytes} if layer_no == 2 else None}
    write_json(directory / "manifest.json", manifest)
    return {"dataset": dataset, "layer": layer, "manifest": str((directory / "manifest.json").relative_to(output)),
            "shape": manifest["shape"], "graph": stats, "pool1_boundary_bytes": manifest["pool1_boundary_bytes"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, default=ROOT / ".dagr-runs/cpu-gpu-0906/app/src/androidTest/assets")
    parser.add_argument("--reference-dir", type=Path, default=ROOT / ".dagr-runs/integration-assets/golden_event_dsec0")
    parser.add_argument("--output-dir", type=Path, default=ROOT / ".dagr-runs/npu-event-gate0/hybrid-fixture")
    args = parser.parse_args()
    deep, head = Source(args.assets_dir / "golden_deep"), Source(args.assets_dir / "golden_head")
    reference = Source(args.reference_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"schema_version": 1, "kind": "dagr_npu_hybrid_shape_inventory", "layers": [],
              "scope": "saved graph tensors and exact trained parameters; no graph/model/production changes"}
    for dataset, source, official in (("official_index40", deep, True), ("dsec_index0", reference, False)):
        for layer_no in range(2, 6):
            item = export_layer(args.output_dir, dataset, layer_no, source, official, deep, head)
            report["layers"].append(item)
            print(json.dumps({"dataset": dataset, "layer": item["layer"], "shape": item["shape"],
                              "edges": item["graph"]["edges"], "nodes_above_16": item["graph"]["nodes_above_16"]}), flush=True)
    report["weight_and_official_source"] = deep.evidence()
    report["skip_weight_source"] = head.evidence()
    report["independent_reference_source"] = reference.evidence()
    report["passed"] = True
    write_json(args.output_dir / "inventory.json", report)


if __name__ == "__main__":
    main()
