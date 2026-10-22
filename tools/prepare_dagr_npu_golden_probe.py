#!/usr/bin/env python3
"""Prepare a real-golden-topology input control for the unchanged B16k model.

The original incoming edge sequence is filtered by destination prefix, never
searched, sorted, retruncated, or tiled. Features remain the original synthetic
B case's bytes. Basis coefficients use integer offsets and must reconstruct
the shipped first-layer LUT before this fixture is accepted. No device access.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
from pathlib import Path

import export_dagr_npu_gate0 as gate

np = gate.np
ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_stream(directory: Path, manifest: dict, name: str, evidence: dict):
    spec = manifest["streams"][name]
    path = directory / (name + ".bin")
    digest = sha256(path)
    if path.stat().st_size != spec["bytes"] or not digest.startswith(spec["sha256_16"]):
        raise ValueError(f"Golden stream identity mismatch: {path}")
    result = np.fromfile(path, dtype=np.dtype(spec["dtype"])).reshape(spec["shape"])
    evidence[name] = {"path": str(path), "sha256": digest, "bytes": path.stat().st_size,
                      "shape": spec["shape"], "source_manifest_sha256_16": spec["sha256_16"]}
    return result


def prefix_edges(edges, n: int):
    src, dst = edges
    if np.any(dst[1:] < dst[:-1]):
        raise ValueError("Golden destination order is not monotonic; refusing to reorder")
    if np.any(src > dst) or np.any(src < 0):
        raise ValueError("Golden graph does not satisfy insertion-index causality")
    selected = edges[:, dst < n]
    if np.any(selected[0] >= n):
        raise ValueError("Destination prefix is not closed under original incoming edges")
    counts = np.bincount(selected[1], minlength=n)
    if len(counts) != n or np.any(counts < 1) or np.any(counts > 16):
        raise ValueError("Golden prefix violates original 1..16 incoming-edge contract")
    starts = np.cumsum(counts) - counts
    if not np.array_equal(selected[0, starts], np.arange(n)):
        raise ValueError("Original first incoming edge is not self for every destination")
    slots = np.arange(selected.shape[1]) - np.repeat(starts, counts)
    neighbors = np.full((n, 16), n, dtype=np.int32)
    neighbors[selected[1], slots] = selected[0]
    return selected, counts, slots, neighbors


def prepare_basis(positions, selected, lut_manifest: dict, spline_weights, lut_weights):
    width, height = lut_manifest["width"], lut_manifest["height"]
    radius = lut_manifest["radius"]
    if radius != 4 or lut_manifest["kernel_size"] != 5:
        raise ValueError("This probe only supports the audited block1 radius=4, kernel=5")
    scale = np.asarray([width, height], dtype=np.float32)
    offsets_float = (positions[selected[0], :2] - positions[selected[1], :2]) * scale
    offsets = np.rint(offsets_float).astype(np.int32)
    offset_rounding_error = float(np.max(np.abs(offsets_float - offsets)))
    if offset_rounding_error > 1e-3 or np.max(np.abs(offsets)) > radius:
        raise ValueError("Positions do not reconstruct unambiguous in-radius integer LUT offsets")
    grid = np.asarray([(dx, dy) for dx in range(-radius, radius + 1)
                       for dy in range(-radius, radius + 1)], dtype=np.int32)
    # Matches Cartesian max_value=M and the LUT's integer displacement lattice.
    attr = np.clip((grid.astype(np.float32) / scale) /
                   np.float32(2 * lut_manifest["max_value"]) + np.float32(0.5), 0, 1)
    v = attr * np.float32(4)
    cell = np.floor(v).astype(np.int32)
    if np.any(cell < 0) or np.any(cell > 3):
        raise ValueError("Unexpected upper-knot case; do not silently alter the tap convention")
    taps, coefficients = gate.spline_taps(cell, v - cell.astype(np.float32))
    reconstructed = np.sum(spline_weights[taps] * coefficients[..., None, None], axis=1)
    lut_max_abs = float(np.max(np.abs(reconstructed - lut_weights)))
    np.testing.assert_allclose(reconstructed, lut_weights, rtol=2e-5, atol=2e-6)
    side = 2 * radius + 1
    lut_slots = (offsets[:, 0] + radius) * side + offsets[:, 1] + radius
    return taps[lut_slots], coefficients[lut_slots], {
        "integer_offset_min": offsets.min(axis=0).tolist(),
        "integer_offset_max": offsets.max(axis=0).tolist(),
        "max_distance_from_integer_pixels": offset_rounding_error,
        "quantization": "round((p_src-p_dst)*[width,height]); all samples within 1e-3 of integer",
        "lut_slot": "(dx+r)*(2*r+1)+(dy+r)", "basis_kernel_flattening": "x+5*y",
        "max_value": lut_manifest["max_value"], "reconstructed_81_slot_lut_max_abs_error": lut_max_abs,
        "lut_check_tolerance": {"rtol": 2e-5, "atol": 2e-6}, "passed": True,
    }


def fixture_data(n, edges, positions, x, lut_manifest, spline_weights, lut_weights):
    selected, counts, slots, neighbors = prefix_edges(edges, n)
    taps, coefficients, offset_check = prepare_basis(positions, selected, lut_manifest, spline_weights, lut_weights)
    padded_taps = np.broadcast_to(np.asarray([12, 13, 17, 18], dtype=np.int32), (n, 16, 4)).copy()
    padded_coefficients = np.zeros((n, 16, 4), dtype=np.float32)
    padded_coefficients[..., 0] = 1
    padded_taps[selected[1], slots] = taps
    padded_coefficients[selected[1], slots] = coefficients
    features = x[:n + 1].copy()
    features[n] = 0
    return {"x": features, "neighbors": neighbors, "basis_indices": padded_taps,
            "coefficients": padded_coefficients}, selected, counts, offset_check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=ROOT / ".dagr-runs/npu-event-gate0/models")
    parser.add_argument("--assets-dir", type=Path, default=gate.DEFAULT_ASSETS)
    args = parser.parse_args()
    n, cin, cout, k = 16000, 19, 16, 16
    base_id = "b_n16000_c19x16_f32_i32"
    case_id = "b_golden_n16000_c19x16_f32_i32"
    base = args.models_dir / base_id
    output = args.models_dir / case_id
    base_manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    if base_manifest["shape"] != {"n": n, "k": k, "cin": cin, "cout": cout, "bases": 25}:
        raise ValueError("Original B model shape differs from requested control")
    weight_golden = args.assets_dir / "golden_block1"
    weight_manifest = json.loads((weight_golden / "manifest.json").read_text(encoding="utf-8"))
    golden = weight_golden
    original_official_edges_present = (golden / "01_edge_index.bin").exists()
    if not original_official_edges_present:
        # Existing saved reference fixture, never rebuild the missing official edges.
        golden = ROOT / ".dagr-runs/integration-assets/golden_event_dsec0"
    golden_path = golden / "manifest.json"
    gm = json.loads(golden_path.read_text(encoding="utf-8"))
    if gm.get("n_nodes", gm.get("num_nodes", 0)) < n or gm.get("max_neighbors", 16) != k:
        raise ValueError("Original golden cannot provide the requested unmodified prefix")
    evidence = {}
    positions = load_stream(golden, gm, "00_pos" if original_official_edges_present else "block1_pos", evidence)
    edges = load_stream(golden, gm, "01_edge_index" if original_official_edges_present else "block1_edges", evidence)
    spline_weights = load_stream(weight_golden, weight_manifest, "W_spline", evidence)
    original_basis = load_stream(golden, gm, "03_basis_index", evidence) if original_official_edges_present else None
    original_coefficients = load_stream(golden, gm, "03_basis_weight", evidence) if original_official_edges_present else None
    lut_directory = args.assets_dir / "lut_layer1"
    lm = json.loads((lut_directory / "manifest.json").read_text(encoding="utf-8"))
    lut_weights = load_stream(lut_directory, lm, "LUT_layer1", evidence)
    x = np.fromfile(base / "x.bin", dtype="<f4").reshape(n + 1, cin)
    if np.any(x[n] != 0):
        raise ValueError("Original B sentinel is not zero")
    data, selected, counts, offset_check = fixture_data(n, edges, positions, x, lm, spline_weights, lut_weights)
    valid_count = selected.shape[1]
    imported_taps = data["basis_indices"][selected[1], np.arange(valid_count) - np.repeat(np.cumsum(counts)-counts, counts)]
    imported_coefficients = data["coefficients"][selected[1], np.arange(valid_count) - np.repeat(np.cumsum(counts)-counts, counts)]
    if original_basis is not None:
        online_basis, online_coefficients = original_basis[:valid_count], original_coefficients[:valid_count]
    else:
        online_attr = np.clip((positions[selected[0], :2] - positions[selected[1], :2]) /
                              np.float32(2 * lm["max_value"]) + np.float32(0.5), 0, 1)
        online_v = online_attr * np.float32(4)
        online_cell = np.floor(online_v).astype(np.int32)
        online_basis, online_coefficients = gate.spline_taps(online_cell, online_v - online_cell.astype(np.float32))
    if not np.array_equal(imported_taps, online_basis):
        raise ValueError("Integer-offset taps disagree with original positions' online basis sequence")
    online_coefficient_error = float(np.max(np.abs(imported_coefficients - online_coefficients)))
    np.testing.assert_allclose(imported_coefficients, online_coefficients, rtol=2e-5, atol=5e-6)
    onnx, _, numpy_helper = gate.onnx_modules()
    unchanged_model = onnx.load_model(base / "model.onnx")
    projected_weights = numpy_helper.to_array(next(t for t in unchanged_model.graph.initializer if t.name == "w_project"))
    benchmark_weights = projected_weights.reshape(cin, 25, cout).transpose(1, 0, 2).copy()
    if hashlib.sha256(benchmark_weights.tobytes()).hexdigest() != base_manifest["weight_sha256"]:
        raise ValueError("Unchanged model weights do not match original case manifest")
    tiny, tiny_edges, tiny_counts, _ = fixture_data(13, edges, positions, x, lm, spline_weights, lut_weights)
    tiny_model, _, _ = gate.build_model("b", 13, k, cin, cout, benchmark_weights)
    tiny_out = gate.run_cpu(tiny_model, gate.case_inputs("b", tiny, "float32", "int32"))
    tiny_ref = gate.lut_reference(tiny, benchmark_weights)
    np.testing.assert_allclose(tiny_out, tiny_ref, rtol=2e-5, atol=3e-6)
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(base / "model.onnx", output / "model.onnx")
    inputs = gate.case_inputs("b", data, "float32", "int32")
    manifest = copy.deepcopy(base_manifest)
    manifest.update({"case_id": case_id, "variant": "b_golden", "fixture": "original golden destination prefix with original order",
                     "source_case_id": base_id, "sentinel": {"node_index": n, "features_zero": True,
                     "destination_zero_has_only_sentinel_neighbors": False}})
    for spec in manifest["inputs"]:
        array = inputs[spec["name"]]
        if list(array.shape) != spec["shape"] or array.dtype.name != spec["dtype"]:
            raise ValueError("Original B input protocol mismatch")
        np.ascontiguousarray(array).tofile(output / spec["file"])
    if sha256(base / "model.onnx") != sha256(output / "model.onnx") or sha256(base / "x.bin") != sha256(output / "x.bin"):
        raise ValueError("Model or x changed; this is not an input-only control")
    report = {"passed": True, "case_id": case_id, "source_case_id": base_id,
        "source_golden_manifest": {"path": str(golden_path), "sha256": sha256(golden_path),
            "source": gm.get("source"), "sequence": gm.get("seq", gm.get("event_source", {}).get("sequence")),
            "index": gm.get("index", gm.get("event_source", {}).get("image_index")),
            "num_us": gm.get("num_us", gm.get("event_source", {}).get("window_us")),
            "n_nodes": len(positions), "n_edges": edges.shape[1],
            "graph_contract": gm.get("graph_contract"), "independent_validation_passed": gm.get("independent_validation_passed")},
        "official_index40_edges_available_locally": original_official_edges_present,
        "source_lut_manifest": {"path": str(lut_directory / "manifest.json"), "sha256": sha256(lut_directory / "manifest.json")},
        "source_streams": evidence, "prefix_nodes": n, "valid_edges": valid_count,
        "padded_neighbor_slots": n * k - valid_count, "incoming_count_min": int(counts.min()),
        "incoming_count_max": int(counts.max()), "incoming_count_mean": float(counts.mean()),
        "incoming_count_histogram": np.bincount(counts, minlength=17).tolist(),
        "selection": "Original ordered edge columns with dst<16000; src<=dst<16000 asserted; no neighbor reconstruction or truncation",
        "self_edge_first_for_every_node": True, "offset_validation": offset_check,
        "integer_offset_vs_original_position_basis_indices_identical": True,
        "basis_comparison_source": "saved golden basis" if original_official_edges_present else "online Cartesian basis from saved positions; 81 LUT slots independently validated",
        "integer_lut_vs_online_golden_coefficient_max_abs_error": online_coefficient_error,
        "unchanged_model_sha256": sha256(output / "model.onnx"), "unchanged_weight_sha256": base_manifest["weight_sha256"],
        "unchanged_x_sha256": sha256(output / "x.bin"),
        "tiny_cpu_validation": {"n": 13, "valid_edges": tiny_edges.shape[1],
            "max_abs_error": float(np.max(np.abs(tiny_out - tiny_ref))), "rtol": 2e-5, "atol": 3e-6,
            "reference": "float64 tiny per-edge LUT", "passed": True},
        "limitations": ["Not a new full-model accuracy check", "Random x and weights retained; only topology and basis input changed",
            "Prefix of an existing full-window graph, not proof that rebuilding an isolated prefix yields identical queues",
            "No device execution or persistent incremental state is part of fixture preparation"]}
    gate.write_json(output / "fixture_report.json", report)
    manifest["fixture_report"] = "fixture_report.json"
    gate.write_json(output / "manifest.json", manifest)
    print(json.dumps({"case_id": case_id, "valid_edges": valid_count,
                      "model_sha256": report["unchanged_model_sha256"], "tiny_cpu_max_abs_error": report["tiny_cpu_validation"]["max_abs_error"],
                      "lut_reconstruction_max_abs_error": offset_check["reconstructed_81_slot_lut_max_abs_error"], "passed": True}), flush=True)


if __name__ == "__main__":
    main()
