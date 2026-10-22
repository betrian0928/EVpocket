#!/usr/bin/env python3
"""Export one alternative to Gate 0 A's large-batch MatMul aggregation.

Gather x once, Split the dynamic [N,25,K] basis by basis, multiply each
[N,K,1] slice with [N,K,Cin], ReduceSum K, and Concat basis-major blocks into
[N,25*Cin]. Only the final projection is MatMul. No [N,K,25,Cin] tensor and
no per-edge Cin*Cout matrix is exported. The compiler may overlap the 25
branches: this graph does NOT guarantee serial liveness or bounded scratch.

This synthetic message-only probe excludes persistent incremental state,
root/skip/BN, graph construction, pooling, image sampling, and host packing.
The original exporter remains unchanged. Default export includes both real
block1 channel pairs at N=16,000; --self-test checks N=1 and N=13 on CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import export_dagr_npu_gate0 as gate

np = gate.np


def build_model(n: int, k: int, cin: int, cout: int, weights,
                dtype: str = "float32", index_dtype: str = "int32"):
    onnx, helper, numpy_helper = gate.onnx_modules()
    type_ids = {"float32": onnx.TensorProto.FLOAT, "float16": onnx.TensorProto.FLOAT16,
                "int32": onnx.TensorProto.INT32, "int64": onnx.TensorProto.INT64}
    specs = gate.input_specs("a", n, k, cin, dtype, index_dtype)
    inputs = [helper.make_tensor_value_info(s["name"], type_ids[s["dtype"]], s["shape"])
              for s in specs]
    nodes = [helper.make_node("Gather", ["x", "neighbors"], ["gathered"],
                              axis=0, name="dynamic_neighbor_gather_once")]
    initializers = [
        numpy_helper.from_array(np.ones(25, dtype=np.int64), name="basis_split_sizes"),
        numpy_helper.from_array(np.asarray([1], dtype=np.int64), name="neighbor_axis"),
        numpy_helper.from_array(np.ascontiguousarray(weights.reshape(25 * cin, cout)), name="w_all"),
    ]
    slices = [f"basis_{b:02d}" for b in range(25)]
    nodes.append(helper.make_node("Split", ["basis", "basis_split_sizes"], slices,
                                  axis=1, name="split_dynamic_basis"))
    reduced = []
    for b, source in enumerate(slices):
        column, weighted, z = f"basis_column_{b:02d}", f"weighted_{b:02d}", f"z_{b:02d}"
        nodes.append(helper.make_node("Transpose", [source], [column], perm=[0, 2, 1],
                                      name=f"transpose_basis_{b:02d}"))
        nodes.append(helper.make_node("Mul", ["gathered", column], [weighted],
                                      name=f"weight_neighbors_{b:02d}"))
        nodes.append(helper.make_node("ReduceSum", [weighted, "neighbor_axis"], [z],
                                      keepdims=0, name=f"sum_neighbors_{b:02d}"))
        reduced.append(z)
    # Each branch is [N,Cin]; increasing basis order yields basis-major, Cin-fast Z.
    nodes.append(helper.make_node("Concat", reduced, ["z_flat"], axis=1,
                                  name="concat_basis_major_channels"))
    nodes.append(helper.make_node("MatMul", ["z_flat", "w_all"], ["out"],
                                  name="dense_spline_projection"))
    output = helper.make_tensor_value_info("out", type_ids[dtype], [n, cout])
    model = helper.make_model(helper.make_graph(nodes, "dagr_gate0_a_reduce", inputs, [output],
                                                initializer=initializers),
                              producer_name="HandyEvent Gate0 A_reduce probe",
                              opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    model.doc_string = "Synthetic A_reduce message kernel. No persistent state. Compiler liveness must be measured."
    onnx.checker.check_model(model, full_check=True)
    return model, specs


def verify_cpu(shapes: dict, seed: int) -> dict:
    onnx, helper, _ = gate.onnx_modules()
    import onnxruntime as ort

    report = {"passed": False, "nodes": [1, 13], "k": 16, "checks": [],
              "oracle": "tiny float64 per-edge LUT; original A; independent Z layout",
              "floating_dtype": "float32", "provider": "CPUExecutionProvider"}
    for n in report["nodes"]:
        for layer, shape in shapes.items():
            cin, cout = shape["cin"], shape["cout"]
            data = gate.synthetic_inputs(n, 16, cin, seed)
            weights = gate.synthetic_weights(cin, cout, seed, "float32")
            inputs = gate.case_inputs("a", data, "float32", "int32")
            model, _ = build_model(n, 16, cin, cout, weights)
            inspected = onnx.ModelProto()
            inspected.CopyFrom(model)
            inspected.graph.output.append(helper.make_tensor_value_info(
                "z_flat", onnx.TensorProto.FLOAT, [n, 25 * cin]))
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            options.intra_op_num_threads = 1
            session = ort.InferenceSession(inspected.SerializeToString(), options,
                                           providers=["CPUExecutionProvider"])
            actual, z_flat = session.run(["out", "z_flat"], inputs)
            oracle = gate.lut_reference(data, weights)
            original, _, _ = gate.build_model("a", n, 16, cin, cout, weights)
            a_result = gate.run_cpu(original, inputs)
            z_expected = (inputs["basis"] @ inputs["x"][inputs["neighbors"]]).reshape(n, 25 * cin)
            np.testing.assert_allclose(actual, oracle, rtol=2e-5, atol=3e-6)
            np.testing.assert_allclose(actual, a_result, rtol=2e-5, atol=3e-6)
            np.testing.assert_allclose(z_flat, z_expected, rtol=2e-5, atol=3e-6)
            changed = dict(inputs)
            changed["neighbors"] = np.full_like(inputs["neighbors"], n)
            np.testing.assert_array_equal(gate.run_cpu(model, changed), np.zeros_like(actual))
            if n > 1:
                np.testing.assert_array_equal(actual[0], np.zeros_like(actual[0]))
            report["checks"].append({"n": n, "layer": layer, "cin": cin, "cout": cout,
                "lut_max_abs_error": float(np.max(np.abs(actual - oracle))),
                "original_a_max_abs_error": float(np.max(np.abs(actual - a_result))),
                "z_layout_max_abs_error": float(np.max(np.abs(z_flat - z_expected))),
                "z_layout": "basis-major, Cin-fast; basis kernel x + 5*y",
                "dynamic_sentinel_check": True, "passed": True})
    report["passed"] = True
    return report


def export_case(outdir: Path, n: int, layer: str, shape: dict, seed: int,
                dtype: str, index_dtype: str, models_only: bool) -> dict:
    onnx, _, _ = gate.onnx_modules()
    cin, cout, k = shape["cin"], shape["cout"], 16
    suffix = "f32" if dtype == "float32" else "f16"
    case_id = f"a_reduce_n{n}_c{cin}x{cout}_{suffix}_i{gate.INDEX_TYPES[index_dtype].itemsize * 8}"
    directory = outdir / case_id
    directory.mkdir(parents=True, exist_ok=True)
    weights = gate.synthetic_weights(cin, cout, seed, dtype)
    model, specs = build_model(n, k, cin, cout, weights, dtype, index_dtype)
    onnx.save_model(model, directory / "model.onnx")
    for spec in specs:
        spec["bytes"] = math.prod(spec["shape"]) * np.dtype(spec["dtype"]).itemsize
    manifest = {
        "schema_version": 1, "case_id": case_id, "model": "model.onnx", "variant": "a_reduce",
        "layer": layer, "shape": {"n": n, "k": k, "cin": cin, "cout": cout, "bases": 25},
        "inputs": specs, "outputs": [{"name": "out", "shape": [n, cout], "dtype": dtype}],
        "float_io_dtype": dtype, "execution_precision": "HTP fp16 (runtime setting; must be checked on device)",
        "required_provider_options": {"backend_path": "libQnnHtp.so", "enable_htp_fp16_precision": "1"},
        "required_session_options": {"session.disable_cpu_ep_fallback": "1"},
        "warmup_runs": 5, "measured_runs": 20, "timing_scope": "session.run only; input load excluded",
        "includes_epilogue": False,
        "excluded": ["root", "skip", "BN", "ReLU", "graph construction", "pooling", "input packing", "image sampling", "persistent incremental state"],
        "channel_source": shape["source"], "seed": seed,
        "weight_sha256": hashlib.sha256(weights.tobytes()).hexdigest(),
        "input_bytes": sum(s["bytes"] for s in specs), "output_bytes": n * cout * gate.FLOAT_TYPES[dtype].itemsize,
        "onnx_ops": [node.op_type for node in model.graph.node],
        "onnx_op_counts": dict(Counter(node.op_type for node in model.graph.node)),
        "inputs_materialized": not models_only,
        "sentinel": {"node_index": n, "features_zero": True, "destination_zero_has_only_sentinel_neighbors": n > 1},
        "spline_kernel_flattening": "x + 5*y", "z_layout": "basis-major, Cin-fast",
        "incremental_scope": "Synthetic static tensor consumer only; no persistent graph or feature-state update",
        "probe_purpose": "Single alternative to large-N batched MatMul compilation; not a production path",
        "major_intermediate_elements": {"gathered": n * k * cin, "one_weighted_branch": n * k * cin,
            "all_25_weighted_branches_if_live_together": n * 25 * k * cin,
            "all_reduced_branches": n * 25 * cin, "z_flat": n * 25 * cin},
        "memory_caution": "No explicit [N,K,25,Cin] tensor, but 25 Mul branches may overlap in compiler liveness; peak memory must be measured",
        "caution": "Message-only timing is a lower bound; successful compilation does not establish block, branch, or event-update latency",
    }
    if not models_only:
        data = gate.synthetic_inputs(n, k, cin, seed)
        inputs = gate.case_inputs("a", data, dtype, index_dtype)
        for spec in specs:
            array = inputs[spec["name"]]
            if list(array.shape) != spec["shape"] or array.dtype.name != spec["dtype"]:
                raise ValueError(f"Input contract mismatch: {spec['name']}")
            np.ascontiguousarray(array).tofile(directory / spec["file"])
        if n <= 128:
            gate.run_cpu(model, inputs).astype("<f4").tofile(directory / "expected.bin")
            manifest["expected"] = {"name": "out", "shape": [n, cout], "dtype": "float32",
                                    "file": "expected.bin", "source": "ORT CPU unoptimized"}
    gate.write_json(directory / "manifest.json", manifest)
    return {"case_id": case_id, "manifest": f"{case_id}/manifest.json", "variant": "a_reduce",
            "layer": layer, "n": n, "input_bytes": manifest["input_bytes"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=ROOT / ".dagr-runs/npu-event-gate0/a-reduce-probe")
    parser.add_argument("--assets-dir", type=Path, default=gate.DEFAULT_ASSETS)
    parser.add_argument("--nodes", nargs="+", type=int, default=[16000])
    parser.add_argument("--layers", nargs="+", choices=["conv1", "conv2"], default=["conv1", "conv2"])
    parser.add_argument("--float-dtype", choices=gate.FLOAT_TYPES, default="float32")
    parser.add_argument("--index-dtype", choices=gate.INDEX_TYPES, default="int32")
    parser.add_argument("--seed", type=int, default=20260908)
    parser.add_argument("--models-only", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--self-test-only", action="store_true")
    args = parser.parse_args()
    if any(n < 1 for n in args.nodes):
        parser.error("N must be positive")
    shapes = gate.layer_shapes(args.assets_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.self_test or args.self_test_only:
        verification = verify_cpu(shapes, args.seed)
        gate.write_json(args.output_dir / "cpu_verification.json", verification)
        print(json.dumps({"cpu_verification": verification["passed"], "checks": len(verification["checks"])}), flush=True)
    if args.self_test_only:
        return
    manifest = {"schema_version": 1, "kind": "dagr_npu_gate0_a_reduce_probe", "channel_shapes": shapes, "cases": []}
    for n in args.nodes:
        for layer in args.layers:
            case = export_case(args.output_dir, n, layer, shapes[layer], args.seed,
                               args.float_dtype, args.index_dtype, args.models_only)
            manifest["cases"].append(case)
            gate.write_json(args.output_dir / "manifest.json", manifest)
            print(json.dumps(case), flush=True)


if __name__ == "__main__":
    main()
