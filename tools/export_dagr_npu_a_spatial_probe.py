#!/usr/bin/env python3
"""A aggregation with N on spatial axes and batch fixed to one.

Gather x once, retain the existing [N,25,16] basis input and neighbor slot
order, and lay [N,16,Cin] out as [1,Cin,H,W*16], where N=H*W. For each
basis, multiply its scalar edge coefficient, then sum exactly the 16 slots
using a depthwise Conv with an all-ones 1x16 kernel and stride 16. Concat the
25 [1,Cin,H,W] outputs and apply the unchanged W_all with one 1x1 Conv.

There is no MatMul or ReduceSum operator with batch=N, no explicit
[N,25,16,Cin] tensor, and exactly one model invocation for the full capacity.
This is algebraically equivalent; fp32/fp16 reduction order is not bitwise
equivalence. The 25 branches may still overlap in HTP compiler liveness.
Compilation, memory traffic, packing and numerical behavior must be measured.

The synthetic case shares x/neighbors/basis/weights with the original A.
The optional golden case uses actual saved features, original causal incoming
edges and real checkpoint spline weights; it never rebuilds or truncates
neighbors. It remains message-only, excluding root/skip/BN/ReLU/pooling.

Examples:
  python tools/export_dagr_npu_a_spatial_probe.py --self-test --nodes 16000
  python tools/export_dagr_npu_a_spatial_probe.py --nodes 70000 --models-only
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import time

import export_dagr_npu_gate0 as gate
import prepare_dagr_npu_golden_probe as golden

np = gate.np
ROOT = gate.ROOT


def spatial_width(n: int, preferred: int = 16) -> int:
    """Choose a divisor, so layout changes add no padded or truncated nodes."""
    for width in range(min(preferred, n), 0, -1):
        if n % width == 0:
            return width
    raise AssertionError("positive N has divisor 1")


def build_model(n: int, k: int, cin: int, cout: int, weights, width: int = 16):
    onnx, helper, numpy_helper = gate.onnx_modules()
    if k != 16 or n < 1 or n % width:
        raise ValueError("N must be positive, K=16 and spatial width must divide N")
    height = n // width
    specs = gate.input_specs("a", n, k, cin, "float32", "int32")
    inputs = [helper.make_tensor_value_info(s["name"],
              onnx.TensorProto.INT32 if s["dtype"] == "int32" else onnx.TensorProto.FLOAT,
              s["shape"]) for s in specs]
    nodes, initializers = [], []

    def const(name, value):
        initializers.append(numpy_helper.from_array(np.ascontiguousarray(value), name=name))
        return name

    def node(op, inputs, outputs, name, **attrs):
        nodes.append(helper.make_node(op, inputs, outputs, name=name, **attrs))

    def reshape(source, output, shape):
        const(output + "_shape", np.asarray(shape, dtype=np.int64))
        node("Reshape", [source, output + "_shape"], [output], output + "_reshape")

    node("Gather", ["x", "neighbors"], ["gathered"], "dynamic_neighbor_gather_once", axis=0)
    node("Transpose", ["gathered"], ["gathered_cnk"], "gathered_channels_first", perm=[2, 0, 1])
    reshape("gathered_cnk", "gathered_spatial", [1, cin, height, width * k])
    const("split_sizes", np.ones(25, dtype=np.int64))
    parts = [f"basis_{b:02d}" for b in range(25)]
    node("Split", ["basis", "split_sizes"], parts, "split_dynamic_basis", axis=1)
    const("sum_kernel", np.ones((cin, 1, 1, k), dtype=np.float32))
    # Concat is basis-major then input-channel; transpose W_all from that exact
    # flattening into ONNX Conv's Cout,Cin,1,1 order without changing its values.
    const("w_projection", weights.reshape(25 * cin, cout).T.reshape(cout, 25 * cin, 1, 1))
    sums = []
    for b, source in enumerate(parts):
        scalar, weighted, summed = f"scalar_{b:02d}", f"weighted_{b:02d}", f"summed_{b:02d}"
        reshape(source, scalar, [1, 1, height, width * k])
        node("Mul", ["gathered_spatial", scalar], [weighted], f"spatial_basis_mul_{b:02d}")
        node("Conv", [weighted, "sum_kernel"], [summed], f"neighbor_sum_depthwise_{b:02d}",
             group=cin, kernel_shape=[1, k], strides=[1, k], pads=[0, 0, 0, 0])
        sums.append(summed)
    node("Concat", sums, ["z_spatial"], "concat_basis_major_channels", axis=1)
    node("Conv", ["z_spatial", "w_projection"], ["out_spatial"], "unchanged_spline_projection_1x1",
         kernel_shape=[1, 1], strides=[1, 1], pads=[0, 0, 0, 0])
    node("Transpose", ["out_spatial"], ["out_nhwc"], "restore_destination_order", perm=[0, 2, 3, 1])
    reshape("out_nhwc", "out", [n, cout])
    output = helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT, [n, cout])
    model = helper.make_model(helper.make_graph(nodes, "dagr_a_spatial", inputs, [output], initializer=initializers),
                              producer_name="HandyEvent A spatial probe", opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    model.doc_string = "Batch-one spatial A; original neighbors/weights; message only; reduction order is not bitwise identical."
    onnx.checker.check_model(model, full_check=True)
    return model, specs, {"batch": 1, "height": height, "destinations_per_row": width,
                          "input_spatial_width": width * k, "output_spatial_width": width}


def cpu_lut_reference(data, weights, chunk: int = 128):
    """Independent float64 edge-matrix oracle, only 128 destinations live.

    Matrix materialization here is a bounded CPU check, never an ONNX op.
    Each edge gets the four original spline taps before ordered neighbor sum.
    """
    n, k = data["neighbors"].shape
    result = np.empty((n, weights.shape[-1]), dtype=np.float32)
    w64 = weights.astype(np.float64)
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        taps = data["basis_indices"][start:stop]
        coefficients = data["coefficients"][start:stop].astype(np.float64)
        edge_weights = np.sum(w64[taps] * coefficients[..., None, None], axis=2)
        features = data["x"][data["neighbors"][start:stop]].astype(np.float64)
        result[start:stop] = np.einsum("nkc,nkco->no", features, edge_weights)
    return result


def error_stats(actual, expected):
    difference = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    return {"max_abs": float(difference.max()), "mean_abs": float(difference.mean()),
            "p99_abs": float(np.quantile(difference, .99)),
            "max_error_destination_channel": [int(v) for v in np.unravel_index(int(difference.argmax()), difference.shape)]}


def load_golden_source(assets_dir: Path, golden_dir: Path):
    gm_path = golden_dir / "manifest.json"
    gm = json.loads(gm_path.read_text(encoding="utf-8"))
    wm_path = assets_dir / "golden_block1/manifest.json"
    wm = json.loads(wm_path.read_text(encoding="utf-8"))
    lm_path = assets_dir / "lut_layer1/manifest.json"
    lm = json.loads(lm_path.read_text(encoding="utf-8"))
    evidence = {}
    x = golden.load_stream(golden_dir, gm, "block1_input_x", evidence)
    positions = golden.load_stream(golden_dir, gm, "block1_pos", evidence)
    edges = golden.load_stream(golden_dir, gm, "block1_edges", evidence)
    weights = golden.load_stream(assets_dir / "golden_block1", wm, "W_spline", evidence)
    lut = golden.load_stream(assets_dir / "lut_layer1", lm, "LUT_layer1", evidence)
    if x.shape[1] != weights.shape[1] or len(x) != len(positions):
        raise ValueError("Golden feature/position/weight dimensions disagree")
    return {"x": x, "positions": positions, "edges": edges, "weights": weights, "lut": lut, "lut_manifest": lm,
            "evidence": {"golden_manifest": {"path": str(gm_path), "sha256": golden.sha256(gm_path)},
                         "weight_manifest": {"path": str(wm_path), "sha256": golden.sha256(wm_path)},
                         "lut_manifest": {"path": str(lm_path), "sha256": golden.sha256(lm_path)},
                         "streams": evidence, "graph_contract": gm.get("graph_contract"),
                         "saved_reference_validation_count": gm.get("independent_validation_passed"),
                         "features": "actual saved block1_input_x", "weights": "actual checkpoint W_spline"}}


def golden_data(n: int, source: dict):
    if n >= len(source["x"]):
        raise ValueError("Requested prefix must fit original feature array including the sentinel slot")
    data, selected, counts, offset_check = golden.fixture_data(n, source["edges"], source["positions"],
        source["x"], source["lut_manifest"], source["weights"], source["lut"])
    source_nodes = selected[0]
    if np.any(source_nodes >= n):
        raise ValueError("A source node lies beyond prefix; refusing to silently discard its edge")
    report = dict(source["evidence"], prefix_nodes=n, original_valid_edges=selected.shape[1],
                  padded_slots=n * 16 - selected.shape[1], neighbor_min=int(counts.min()),
                  neighbor_max=int(counts.max()), source_max=int(source_nodes.max()),
                  prefix_closed_under_original_edges=True, neighbor_order_unchanged=True,
                  original_edge_columns_sha256=hashlib.sha256(selected.tobytes()).hexdigest(),
                  offset_validation=offset_check, graph_rebuilt=False, edges_truncated=False)
    return data, source["weights"], report


def verify_tiny(seed: int, shapes: dict, golden_source: dict | None):
    report = {"passed": False, "provider": "CPUExecutionProvider", "dtype": "float32", "checks": [],
              "claim": "Algebraic/numerical comparison only; not bitwise equivalence or HTP accuracy acceptance."}
    for n in (1, 13, 32):
        for layer, shape in shapes.items():
            cin, cout = shape["cin"], shape["cout"]
            data = gate.synthetic_inputs(n, 16, cin, seed)
            weights = gate.synthetic_weights(cin, cout, seed, "float32")
            model, _, layout = build_model(n, 16, cin, cout, weights, spatial_width(n))
            inputs = gate.case_inputs("a", data, "float32", "int32")
            actual = gate.run_cpu(model, inputs)
            expected = gate.lut_reference(data, weights)
            np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=2e-5)
            # Preserve output-node ordering through a spatial row boundary.
            reference_a, _, _ = gate.build_model("a", n, 16, cin, cout, weights)
            np.testing.assert_allclose(actual, gate.run_cpu(reference_a, inputs), rtol=3e-5, atol=2e-5)
            mutated = dict(inputs, neighbors=np.full_like(inputs["neighbors"], n))
            np.testing.assert_array_equal(gate.run_cpu(model, mutated), np.zeros_like(actual))
            report["checks"].append({"fixture": "synthetic", "layer": layer, "n": n, "layout": layout,
                                     "error": error_stats(actual, expected), "dynamic_sentinel_zero": True, "passed": True})
    if golden_source:
        for n in (13, 32):
            data, weights, provenance = golden_data(n, golden_source)
            model, _, layout = build_model(n, 16, weights.shape[1], weights.shape[2], weights, spatial_width(n))
            expected = cpu_lut_reference(data, weights)
            actual = gate.run_cpu(model, gate.case_inputs("a", data, "float32", "int32"))
            np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=2e-5)
            report["checks"].append({"fixture": "real golden features and weights", "n": n, "layout": layout,
                                     "provenance": provenance, "error": error_stats(actual, expected), "passed": True})
    report["passed"] = True
    return report


def pack_inputs(data: dict, repetitions: int = 5):
    # Source graph/feature loading is excluded, but the complete conversion of
    # the original four-tap representation to dense basis is included. This
    # desktop observation must not be passed off as a phone packing number.
    samples = []
    packed = None
    for _ in range(repetitions):
        before = time.perf_counter_ns()
        packed = gate.case_inputs("a", data, "float32", "int32")
        samples.append(time.perf_counter_ns() - before)
    return packed, {"host_platform": platform.platform(), "processor": platform.processor(),
                    "scope": "Desktop NumPy packing only: existing ordered neighbors/taps/coefficients/features to model inputs; no source file I/O or graph building.",
                    "phone_measurement": False, "raw_ns": samples,
                    "median_ms": float(np.median(samples)) / 1e6, "p90_ms": float(np.quantile(samples, .9)) / 1e6,
                    "method": "linear quantiles; includes basis allocation; buffers from the preceding repetition may be resident"}


def export_case(output_dir: Path, n: int, layer: str, shape: dict, seed: int,
                fixture: str, source: dict | None, args):
    onnx, _, _ = gate.onnx_modules()
    cin, cout = shape["cin"], shape["cout"]
    variant = "a_spatial" if fixture == "synthetic" else "a_spatial_golden"
    case_id = f"{variant}_n{n}_c{cin}x{cout}_f32_i32"
    directory = output_dir / case_id
    directory.mkdir(parents=True, exist_ok=True)
    fixture_report = None
    data = None
    if fixture == "golden":
        if layer != "conv1" or source is None:
            raise ValueError("Real golden probe is implemented only for the saved first-layer input")
        weights = source["weights"]
        if not args.models_only:
            data, weights, fixture_report = golden_data(n, source)
    else:
        weights = gate.synthetic_weights(cin, cout, seed, "float32")
        if not args.models_only:
            data = gate.synthetic_inputs(n, 16, cin, seed)
    width = spatial_width(n, args.spatial_width)
    model, specs, layout = build_model(n, 16, cin, cout, weights, width)
    onnx.save_model(model, directory / "model.onnx")
    for spec in specs:
        spec["bytes"] = math.prod(spec["shape"]) * np.dtype(spec["dtype"]).itemsize
    manifest = {"schema_version": 1, "case_id": case_id, "model": "model.onnx", "variant": variant, "layer": layer,
                "shape": {"n": n, "k": 16, "cin": cin, "cout": cout, "bases": 25},
                "inputs": specs, "outputs": [{"name": "out", "shape": [n, cout], "dtype": "float32"}],
                "float_io_dtype": "float32", "execution_precision": "Strict HTP fp16 must be measured; graph IO/weights fp32",
                "required_provider_options": {"backend_path": "libQnnHtp.so", "enable_htp_fp16_precision": "1"},
                "required_session_options": {"session.disable_cpu_ep_fallback": "1"}, "warmup_runs": 5, "measured_runs": 10,
                "timing_scope": "One synchronous HTP call over the entire N; all input/output transfers included by runner, phone packing must be measured separately",
                "includes_epilogue": False, "excluded": ["root", "skip", "BN", "ReLU", "pooling", "graph construction", "image sampling", "persistent incremental state"],
                "fixture": fixture, "channel_source": shape["source"], "weight_sha256": hashlib.sha256(weights.tobytes()).hexdigest(),
                "seed": seed if fixture == "synthetic" else None, "input_bytes": sum(s["bytes"] for s in specs), "output_bytes": n * cout * 4,
                "inputs_materialized": not args.models_only, "spatial_layout": layout,
                "onnx_ops": [node.op_type for node in model.graph.node], "onnx_op_counts": dict(Counter(node.op_type for node in model.graph.node)),
                "model_invocations_per_window": 1, "neighbor_order_unchanged": True, "graph_rebuilt": False, "edges_truncated": False,
                "major_intermediate_elements": {"gathered": n * 16 * cin, "one_weighted_branch": n * 16 * cin,
                    "all_weighted_branches_if_live_together": n * 25 * 16 * cin, "z_spatial": n * 25 * cin},
                "compilation_hypothesis": "Batch fixed to 1; destination N is spatial H*W. 83 ONNX operators independent of N; no large-N MatMul/ReduceSum batching.",
                "memory_caution": "Compiler may overlap 25 Mul/Conv branches; no promise of serial scratch. Gather and activation traffic can still dominate.",
                "required_full_cost": "On the phone measure pack wall time + one synchronous OrtSession.run + required output extraction. Desktop packing timings cannot fill the phone timing field.",
                "phone_packing_ms": None, "complete_phone_message_path_ms": None,
                "caution": "Mathematical rewrite only; fp32/fp16 reduction order is not bitwise equal. Real-case output is first-layer message sum, not whole block or detection acceptance."}
    if data is not None:
        inputs, pack_report = pack_inputs(data, args.pack_repetitions)
        manifest["desktop_pack_observation"] = pack_report
        for spec in specs:
            array = inputs[spec["name"]]
            if list(array.shape) != spec["shape"] or array.dtype.name != spec["dtype"]:
                raise ValueError("Input contract mismatch: " + spec["name"])
            np.ascontiguousarray(array).tofile(directory / spec["file"])
            spec["sha256"] = golden.sha256(directory / spec["file"])
        if fixture_report:
            gate.write_json(directory / "fixture_report.json", fixture_report)
            manifest["fixture_report"] = "fixture_report.json"
        if n <= args.cpu_verify_limit:
            expected = cpu_lut_reference(data, weights)
            actual = gate.run_cpu(model, inputs)
            np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=2e-5)
            expected.astype("<f4").tofile(directory / "expected.bin")
            manifest["expected"] = {"name": "out", "shape": [n, cout], "dtype": "float32", "file": "expected.bin",
                                    "source": "Independent float64 four-tap per-edge LUT; 128 destinations per CPU chunk"}
            manifest["cpu_validation"] = {"passed": True, "provider": "CPUExecutionProvider", "dtype": "float32",
                                           "rtol": 3e-5, "atol": 2e-5, "error": error_stats(actual, expected),
                                           "bitwise_equivalence_claimed": False}
    gate.write_json(directory / "manifest.json", manifest)
    return {"case_id": case_id, "manifest": case_id + "/manifest.json", "variant": variant, "n": n,
            "layer": layer, "input_bytes": manifest["input_bytes"], "spatial_layout": layout,
            "cpu_validation": manifest.get("cpu_validation")}


def export_original_golden(output_dir: Path, spatial_case: dict, source: dict, models_only: bool):
    """Retain the original A expression and use exactly the spatial golden IO."""
    onnx, _, _ = gate.onnx_modules()
    spatial_dir = output_dir / spatial_case["case_id"]
    manifest = json.loads((spatial_dir / "manifest.json").read_text(encoding="utf-8"))
    shape = manifest["shape"]
    n, cin, cout = shape["n"], shape["cin"], shape["cout"]
    case_id = f"a_golden_n{n}_c{cin}x{cout}_f32_i32"
    directory = output_dir / case_id
    directory.mkdir(parents=True, exist_ok=True)
    model, _, _ = gate.build_model("a", n, 16, cin, cout, source["weights"])
    onnx.save_model(model, directory / "model.onnx")
    manifest.update(case_id=case_id, variant="a_golden", source_case_id=spatial_case["case_id"],
                    onnx_ops=[node.op_type for node in model.graph.node],
                    onnx_op_counts=dict(Counter(node.op_type for node in model.graph.node)),
                    compilation_hypothesis="Original A expression with batch=N MatMul; use a measured compile budget.",
                    major_intermediate_elements={"gathered": n * 16 * cin, "z": n * 25 * cin},
                    memory_caution="Original batch-N A expression; intermediate placement and compile-time expansion are compiler dependent.")
    manifest.pop("spatial_layout", None)
    manifest.pop("cpu_validation", None)
    if not models_only:
        inputs = {}
        for spec in manifest["inputs"]:
            shutil.copyfile(spatial_dir / spec["file"], directory / spec["file"])
            inputs[spec["name"]] = np.fromfile(directory / spec["file"], dtype=spec["dtype"]).reshape(spec["shape"])
        shutil.copyfile(spatial_dir / "fixture_report.json", directory / "fixture_report.json")
        if manifest.get("expected"):
            shutil.copyfile(spatial_dir / manifest["expected"]["file"], directory / manifest["expected"]["file"])
            expected = np.fromfile(directory / manifest["expected"]["file"], dtype="<f4").reshape(n, cout)
            actual = gate.run_cpu(model, inputs)
            np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=2e-5)
            manifest["cpu_validation"] = {"passed": True, "provider": "CPUExecutionProvider", "dtype": "float32",
                                           "error": error_stats(actual, expected), "bitwise_equivalence_claimed": False}
    gate.write_json(directory / "manifest.json", manifest)
    return {"case_id": case_id, "manifest": case_id + "/manifest.json", "variant": "a_golden", "n": n,
            "layer": "conv1", "input_bytes": manifest["input_bytes"], "cpu_validation": manifest.get("cpu_validation")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=ROOT / ".dagr-runs/npu-event-gate0/a-spatial-probe")
    parser.add_argument("--assets-dir", type=Path, default=gate.DEFAULT_ASSETS)
    parser.add_argument("--golden-dir", type=Path, default=ROOT / ".dagr-runs/integration-assets/golden_event_dsec0")
    parser.add_argument("--nodes", type=int, nargs="+", default=[16000])
    parser.add_argument("--layers", choices=["conv1", "conv2"], nargs="+", default=["conv1"])
    parser.add_argument("--fixtures", choices=["synthetic", "golden"], nargs="+", default=["synthetic", "golden"])
    parser.add_argument("--spatial-width", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260908)
    parser.add_argument("--pack-repetitions", type=int, default=5)
    parser.add_argument("--cpu-verify-limit", type=int, default=16000)
    parser.add_argument("--models-only", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--original-golden", action="store_true", help="Also export original A on byte-identical real golden inputs/weights")
    args = parser.parse_args()
    if any(n < 1 for n in args.nodes) or args.spatial_width < 1 or args.pack_repetitions < 1:
        parser.error("N, width and packing repetitions must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    shapes = gate.layer_shapes(args.assets_dir)
    source = load_golden_source(args.assets_dir, args.golden_dir) if "golden" in args.fixtures else None
    if args.self_test:
        report = verify_tiny(args.seed, shapes, source)
        gate.write_json(args.output_dir / "cpu_verification.json", report)
        print(json.dumps({"self_test_passed": report["passed"], "checks": len(report["checks"])}), flush=True)
    index_path = args.output_dir / "manifest.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else {"schema_version": 1, "kind": "dagr_a_spatial_probe", "cases": []}
    for n in args.nodes:
        for layer in args.layers:
            for fixture in args.fixtures:
                if fixture == "golden" and layer != "conv1":
                    continue
                item = export_case(args.output_dir, n, layer, shapes[layer], args.seed, fixture, source, args)
                index["cases"] = [old for old in index["cases"] if old["case_id"] != item["case_id"]] + [item]
                gate.write_json(index_path, index)
                print(json.dumps(item), flush=True)
                if fixture == "golden" and args.original_golden:
                    original = export_original_golden(args.output_dir, item, source, args.models_only)
                    index["cases"] = [old for old in index["cases"] if old["case_id"] != original["case_id"]] + [original]
                    gate.write_json(index_path, index)
                    print(json.dumps(original), flush=True)


if __name__ == "__main__":
    main()
