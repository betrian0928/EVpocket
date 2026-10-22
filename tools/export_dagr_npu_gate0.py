#!/usr/bin/env python3
"""Export synthetic, static DAGr block1 message-aggregation microbenchmarks.

This is Gate 0 only: no graph construction, real model conversion, root/skip
linear layers, BN, ReLU, pooling, image sampling or host packing is benchmarked.
Weights are synthetic and identical between A/B for each channel pair. Inputs
remain graph inputs (including indices and spline coefficients), so an ONNX
optimizer cannot constant-fold away the random-access workload.

A: Z = basis[N,25,K] @ Gather(x, neighbors)[N,K,Cin], then one dense MatMul.
B: project x to 25*Cout channels, gather four bases per edge, then sum.
Neither graph materializes an E*Cin*Cout edge-weight tensor. The tiny CPU
verification deliberately uses such a tensor as an independent LUT reference.

Default floating IO/weights are fp32, matching the deployed RGB ONNX contract;
the Android runner MUST select strict QNN HTP with fp16 precision enabled.
Passing --float-dtype float16 exports an explicitly labelled optional IO probe.

Example (start with 16k before allocating the largest cases):
  python tools/export_dagr_npu_gate0.py --nodes 16000 --self-test
  python tools/export_dagr_npu_gate0.py --nodes 16000 --layers conv1 \
      --variants gather_nd gather_elements --output-dir PATH/probes

Each case is self-contained: manifest.json, model.onnx, little-endian raw input
files, and (for N <= 128) a tiny expected-output file. Large cases are generated
sequentially; --models-only avoids input allocation for shape/compiler inspection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSETS = ROOT / ".dagr-runs/cpu-gpu-0906/app/src/androidTest/assets"
VARIANTS = ("a", "b", "gather_only", "matmul_only", "gather_nd", "gather_elements",
            "a_nd", "a_elements")
FLOAT_TYPES = {"float32": np.dtype("<f4"), "float16": np.dtype("<f2")}
INDEX_TYPES = {"int32": np.dtype("<i4"), "int64": np.dtype("<i8")}


def onnx_modules():
    """Use the task-local dependencies when ONNX is not installed globally."""
    try:
        import onnx
    except ModuleNotFoundError:
        deps = ROOT / ".dagr-runs/onnx-deps"
        if deps.is_dir():
            sys.path.insert(0, str(deps))
        import onnx
    return onnx, onnx.helper, onnx.numpy_helper


def layer_shapes(assets: Path = DEFAULT_ASSETS) -> dict[str, dict]:
    first_path = assets / "lut_layer1/manifest.json"
    block_path = assets / "block1_params/manifest.json"
    first = json.loads(first_path.read_text(encoding="utf-8"))
    block = json.loads(block_path.read_text(encoding="utf-8"))
    if first["kernel_size"] != 5 or block["kernel_size"] != 5:
        raise ValueError("Gate 0 assumes the audited 5x5 spline kernel")
    cin, mid, cout = block["in_channels"], block["mid_channels"], block["out_channels"]
    if (first["in_channels"], first["out_channels"]) != (cin, mid):
        raise ValueError("First-layer and block manifests disagree")
    if block["streams"]["LUT_conv2"]["shape"][1:] != [mid, cout]:
        raise ValueError("Second-layer LUT shape disagrees with block channels")
    return {
        "conv1": {"cin": cin, "cout": mid, "source": str(first_path)},
        "conv2": {"cin": mid, "cout": cout, "source": str(block_path)},
    }


def synthetic_weights(cin: int, cout: int, seed: int, dtype: str) -> np.ndarray:
    rng = np.random.default_rng(seed + 1009 * cin + 9176 * cout)
    return (rng.standard_normal((25, cin, cout)) * 0.05).astype(FLOAT_TYPES[dtype])


def spline_taps(cell: np.ndarray, fraction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Degree-1 5x5 taps with upstream's x-fast kernel flattening x + 5*y."""
    ix, iy = cell[..., 0], cell[..., 1]
    ax, ay = fraction[..., 0], fraction[..., 1]
    base = ix + iy * 5
    indices = np.stack((base, base + 1, base + 5, base + 6), axis=-1)
    coefficients = np.stack(((1 - ax) * (1 - ay), ax * (1 - ay),
                             (1 - ax) * ay, ax * ay), axis=-1)
    return indices, coefficients


def synthetic_inputs(n: int, k: int, cin: int, seed: int) -> dict[str, np.ndarray]:
    """Generate four adjacent, normalized degree-1 tensor-product bases per edge.

    This is a synthetic tensor consumer, not a replacement for DAGr's existing
    neighbor builder or integer-offset quantization. Slot order is retained.
    Node n is a zero sentinel. For N > 1, node zero has only sentinel neighbors,
    exercising a completely padded destination without changing any capacity.
    The N = 1 submission probe has one live self edge and 15 padded slots.
    """
    rng = np.random.default_rng(seed + n * 7 + cin * 101)
    x = rng.uniform(-0.25, 0.25, (n + 1, cin)).astype(np.float32)
    x[n] = 0
    neighbors = rng.integers(0, n, (n, k), dtype=np.int32)
    neighbors[0] = n
    if n == 1:
        neighbors[0, 0] = 0
    if n > 1:
        neighbors[1::97, -2:] = n
    cell = rng.integers(0, 4, (n, k, 2), dtype=np.int32)
    fraction = rng.random((n, k, 2), dtype=np.float32)
    basis_indices, coefficients = spline_taps(cell, fraction)
    return {"x": x, "neighbors": neighbors, "basis_indices": basis_indices,
            "coefficients": coefficients}


def dense_basis(data: dict[str, np.ndarray]) -> np.ndarray:
    n, k = data["neighbors"].shape
    result = np.zeros((n, 25, k), dtype=np.float32)
    rows = np.arange(n)[:, None]
    slots = np.arange(k)[None, :]
    for m in range(4):
        result[rows, data["basis_indices"][..., m], slots] = data["coefficients"][..., m]
    return result


def lut_reference(data: dict[str, np.ndarray], weights: np.ndarray) -> np.ndarray:
    """Independent dense/LUT oracle, restricted to tiny CPU verification."""
    if data["neighbors"].shape[0] > 128:
        raise ValueError("Per-edge matrix reference is restricted to N <= 128")
    edge_weights = np.einsum("nqk,qco->nkco", dense_basis(data).astype(np.float64),
                             weights.astype(np.float64))
    return np.einsum("nkc,nkco->no", data["x"][data["neighbors"]].astype(np.float64),
                     edge_weights).astype(np.float32)


def input_specs(variant: str, n: int, k: int, cin: int, dtype: str,
                index_dtype: str) -> list[dict]:
    def spec(name, shape, data_type):
        return {"name": name, "shape": shape, "dtype": data_type, "file": name + ".bin"}

    x = spec("x", [n + 1, cin], dtype)
    if variant == "matmul_only":
        return [spec("z", [n, 25 * cin], dtype)]
    if variant in ("gather_nd", "a_nd"):
        # ONNX GatherND accepts int64 only, unlike Gather/GatherElements.
        indices = spec("neighbors_nd", [n, k, 1], "int64")
    elif variant in ("gather_elements", "a_elements"):
        indices = spec("element_indices", [n * k * cin], index_dtype)
    else:
        indices = spec("neighbors", [n, k], index_dtype)
    if variant in ("a", "a_nd", "a_elements"):
        return [x, indices, spec("basis", [n, 25, k], dtype)]
    if variant == "b":
        return [x, spec("projected_indices", [n, k * 4], index_dtype),
                spec("coefficients", [n, k * 4, 1], dtype)]
    return [x, indices]


def case_inputs(variant: str, data: dict[str, np.ndarray], dtype: str,
                index_dtype: str) -> dict[str, np.ndarray]:
    n, k = data["neighbors"].shape
    cin = data["x"].shape[1]
    ftype, itype = FLOAT_TYPES[dtype], INDEX_TYPES[index_dtype]
    if variant == "matmul_only":
        # Use the actual Z distribution and equivalent A matrix shape; this
        # CPU preparation happens before any device measurements.
        z = dense_basis(data) @ data["x"][data["neighbors"]]
        return {"z": z.reshape(n, 25 * cin).astype(ftype, copy=False)}
    result = {"x": data["x"].astype(ftype, copy=False)}
    if variant == "b":
        projected = data["neighbors"][..., None] * 25 + data["basis_indices"]
        result["projected_indices"] = projected.reshape(n, 4 * k).astype(itype, copy=False)
        result["coefficients"] = data["coefficients"].reshape(n, 4 * k, 1).astype(ftype, copy=False)
    elif variant in ("gather_nd", "a_nd"):
        result["neighbors_nd"] = data["neighbors"][..., None].astype(np.dtype("<i8"))
    elif variant in ("gather_elements", "a_elements"):
        element_indices = data["neighbors"][..., None].astype(itype) * cin + np.arange(cin, dtype=itype)
        result["element_indices"] = element_indices.reshape(-1)
    else:
        result["neighbors"] = data["neighbors"].astype(itype, copy=False)
    if variant in ("a", "a_nd", "a_elements"):
        result["basis"] = dense_basis(data).astype(ftype, copy=False)
    return result


def build_model(variant: str, n: int, k: int, cin: int, cout: int,
                weights: np.ndarray, dtype: str = "float32", index_dtype: str = "int32"):
    onnx, helper, numpy_helper = onnx_modules()
    type_ids = {"float32": onnx.TensorProto.FLOAT, "float16": onnx.TensorProto.FLOAT16,
                "int32": onnx.TensorProto.INT32, "int64": onnx.TensorProto.INT64}
    specs = input_specs(variant, n, k, cin, dtype, index_dtype)
    graph_inputs = [helper.make_tensor_value_info(s["name"], type_ids[s["dtype"]], s["shape"]) for s in specs]
    nodes, initializers = [], []

    def constant(name, value):
        initializers.append(numpy_helper.from_array(np.ascontiguousarray(value), name=name))
        return name

    def reshape(source, target, shape):
        shape_name = constant(target + "_shape", np.asarray(shape, dtype=np.int64))
        nodes.append(helper.make_node("Reshape", [source, shape_name], [target], name=target + "_reshape"))

    def gather_x():
        if variant in ("gather_nd", "a_nd"):
            nodes.append(helper.make_node("GatherND", ["x", "neighbors_nd"], ["gathered"], name="dynamic_neighbor_gather_nd"))
        elif variant in ("gather_elements", "a_elements"):
            reshape("x", "x_flat", [(n + 1) * cin])
            nodes.append(helper.make_node("GatherElements", ["x_flat", "element_indices"], ["gathered_flat"], axis=0, name="dynamic_neighbor_gather_elements"))
            reshape("gathered_flat", "gathered", [n, k, cin])
        else:
            nodes.append(helper.make_node("Gather", ["x", "neighbors"], ["gathered"], axis=0, name="dynamic_neighbor_gather"))

    if variant in ("a", "a_nd", "a_elements"):
        gather_x()
        nodes.append(helper.make_node("MatMul", ["basis", "gathered"], ["z"], name="basis_aggregation_batched_matmul"))
        reshape("z", "z_flat", [n, 25 * cin])
        constant("w_all", weights.reshape(25 * cin, cout))
        nodes.append(helper.make_node("MatMul", ["z_flat", "w_all"], ["out"], name="dense_spline_projection"))
        output_shape = [n, cout]
    elif variant == "b":
        constant("w_project", weights.transpose(1, 0, 2).reshape(cin, 25 * cout))
        nodes.append(helper.make_node("MatMul", ["x", "w_project"], ["projected"], name="all_basis_projection"))
        reshape("projected", "projected_flat", [(n + 1) * 25, cout])
        nodes.append(helper.make_node("Gather", ["projected_flat", "projected_indices"], ["gathered"], axis=0, name="dynamic_four_basis_gather"))
        nodes.append(helper.make_node("Mul", ["gathered", "coefficients"], ["weighted"], name="four_basis_weighting"))
        constant("neighbor_and_basis_axis", np.asarray([1], dtype=np.int64))
        nodes.append(helper.make_node("ReduceSum", ["weighted", "neighbor_and_basis_axis"], ["out"], keepdims=0, name="neighbor_and_basis_sum"))
        output_shape = [n, cout]
    elif variant == "matmul_only":
        constant("w_all", weights.reshape(25 * cin, cout))
        nodes.append(helper.make_node("MatMul", ["z", "w_all"], ["out"], name="dense_spline_projection"))
        output_shape = [n, cout]
    else:
        gather_x()
        nodes[-1].output[0] = "out"
        output_shape = [n, k, cin]
    output = helper.make_tensor_value_info("out", type_ids[dtype], output_shape)
    model = helper.make_model(helper.make_graph(nodes, "dagr_gate0_" + variant, graph_inputs, [output], initializer=initializers),
                              producer_name="HandyEvent Gate0", opset_imports=[helper.make_opsetid("", 17)])
    # ORT Android 1.20 supports IR 10; never inherit a newer package's IR default.
    model.ir_version = 10
    model.doc_string = "Synthetic message aggregation only. No graph building or epilogue. Strict HTP fp16 required on Android."
    onnx.checker.check_model(model, full_check=True)
    return model, specs, output_shape


def run_cpu(model, inputs: dict[str, np.ndarray]) -> np.ndarray:
    onnx_modules()
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 1
    with_session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    return with_session.run(["out"], inputs)[0]


def verify_tiny(shapes: dict[str, dict], seed: int) -> dict:
    """Verify A/B, sentinel neutrality, index layouts, and live dynamic inputs."""
    report = {"n": 13, "k": 16, "oracle": "float64 dense per-edge LUT on tiny CPU case only", "checks": []}
    # Asymmetric hand-derived case independently catches an x/y transpose that
    # would otherwise pass the mutually-consistent A/B algebra check.
    taps, coefficients = spline_taps(np.array([2, 1]), np.array([0.25, 0.75]))
    np.testing.assert_array_equal(taps, [7, 8, 12, 13])
    np.testing.assert_array_equal(coefficients, [0.1875, 0.0625, 0.5625, 0.1875])
    report["kernel_indexing_check"] = {"flattening": "x + 5*y", "cell": [2, 1], "fraction": [0.25, 0.75], "indices": taps.tolist(), "coefficients": coefficients.tolist(), "passed": True}
    for layer, shape in shapes.items():
        cin, cout = shape["cin"], shape["cout"]
        data = synthetic_inputs(13, 16, cin, seed)
        weights = synthetic_weights(cin, cout, seed, "float32")
        expected = lut_reference(data, weights)
        for variant in VARIANTS:
            model, _, _ = build_model(variant, 13, 16, cin, cout, weights)
            inputs = case_inputs(variant, data, "float32", "int32")
            actual = run_cpu(model, inputs)
            ref = data["x"][data["neighbors"]] if variant.startswith("gather_") else expected
            max_abs = float(np.max(np.abs(actual - ref)))
            np.testing.assert_allclose(actual, ref, rtol=2e-5, atol=3e-6)
            np.testing.assert_array_equal(actual[0], np.zeros_like(actual[0]))
            if variant in ("a", "a_nd", "a_elements", "b"):
                # All indices changed to the zero sentinel must zero the result;
                # this fails if the exporter froze away an index input.
                changed = dict(inputs)
                if variant == "b":
                    changed["projected_indices"] = (np.full_like(data["basis_indices"], 13 * 25) + data["basis_indices"]).reshape(13, 64)
                elif variant == "a_nd":
                    changed["neighbors_nd"] = np.full_like(inputs["neighbors_nd"], 13)
                elif variant == "a_elements":
                    changed["element_indices"] = np.tile(13 * cin + np.arange(cin, dtype=np.int32), 13 * 16)
                else:
                    changed["neighbors"] = np.full_like(inputs["neighbors"], 13)
                np.testing.assert_array_equal(run_cpu(model, changed), np.zeros_like(expected))
            report["checks"].append({"layer": layer, "variant": variant, "max_abs_error": max_abs, "passed": True})
    report["passed"] = True
    return report


def write_json(path: Path, value: dict):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def export_case(outdir: Path, variant: str, n: int, k: int, layer: str, shape: dict,
                seed: int, dtype: str, index_dtype: str, models_only: bool) -> dict:
    onnx, _, _ = onnx_modules()
    cin, cout = shape["cin"], shape["cout"]
    suffix = "f32" if dtype == "float32" else "f16"
    case_id = f"{variant}_n{n}_c{cin}x{cout}_{suffix}_i{INDEX_TYPES[index_dtype].itemsize * 8}"
    directory = outdir / case_id
    directory.mkdir(parents=True, exist_ok=True)
    weights = synthetic_weights(cin, cout, seed, dtype)
    model, specs, output_shape = build_model(variant, n, k, cin, cout, weights, dtype, index_dtype)
    onnx.save_model(model, directory / "model.onnx")
    for spec in specs:
        spec["bytes"] = math.prod(spec["shape"]) * np.dtype(spec["dtype"]).itemsize
    manifest = {
        "schema_version": 1, "case_id": case_id, "model": "model.onnx", "variant": variant,
        "layer": layer, "shape": {"n": n, "k": k, "cin": cin, "cout": cout, "bases": 25},
        "inputs": specs, "outputs": [{"name": "out", "shape": output_shape, "dtype": dtype}],
        "float_io_dtype": dtype, "execution_precision": "HTP fp16 (runtime setting, not proven by ONNX dtype)",
        "required_provider_options": {"backend_path": "libQnnHtp.so", "enable_htp_fp16_precision": "1"},
        "required_session_options": {"session.disable_cpu_ep_fallback": "1"},
        "warmup_runs": 5, "measured_runs": 20, "timing_scope": "session.run only; input load excluded",
        "includes_epilogue": False, "excluded": ["root", "skip", "BN", "ReLU", "graph construction", "pooling", "input packing", "image sampling"],
        "channel_source": shape["source"], "seed": seed, "weight_sha256": hashlib.sha256(weights.tobytes()).hexdigest(),
        "input_bytes": sum(s["bytes"] for s in specs), "output_bytes": math.prod(output_shape) * FLOAT_TYPES[dtype].itemsize,
        "onnx_ops": [node.op_type for node in model.graph.node], "inputs_materialized": not models_only,
        "sentinel": {"node_index": n, "features_zero": True, "destination_zero_has_only_sentinel_neighbors": n > 1},
        "spline_kernel_flattening": "x + 5*y",
        "incremental_scope": "N <= 256 is a synthetic submission lower bound only, with no persistent graph or feature-state update" if n <= 256 else None,
        "caution": "Synthetic message-only timing is a lower bound; passing it does not establish whole block or branch latency.",
    }
    if variant in ("a", "a_nd", "a_elements"):
        manifest["major_intermediate_elements"] = {"gathered": n * k * cin, "z": n * 25 * cin}
        manifest["macs"] = n * 25 * k * cin + n * 25 * cin * cout
    elif variant == "b":
        manifest["major_intermediate_elements"] = {"projected": (n + 1) * 25 * cout, "gathered": n * k * 4 * cout, "weighted": n * k * 4 * cout}
        manifest["macs"] = (n + 1) * cin * 25 * cout
    if not models_only:
        data = synthetic_inputs(n, k, cin, seed)
        inputs = case_inputs(variant, data, dtype, index_dtype)
        for spec in specs:
            array = inputs[spec["name"]]
            if list(array.shape) != spec["shape"] or array.dtype.name != spec["dtype"]:
                raise ValueError(f"Input contract mismatch: {spec['name']}")
            np.ascontiguousarray(array).tofile(directory / spec["file"])
        if n <= 128:
            actual = run_cpu(model, inputs)
            # Small expected outputs are fp32 even for optional fp16 IO probes.
            actual.astype("<f4").tofile(directory / "expected.bin")
            manifest["expected"] = {"name": "out", "shape": output_shape, "dtype": "float32", "file": "expected.bin", "source": "ORT CPU unoptimized"}
    write_json(directory / "manifest.json", manifest)
    return {"case_id": case_id, "manifest": case_id + "/manifest.json", "variant": variant,
            "layer": layer, "n": n, "input_bytes": manifest["input_bytes"]}


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=ROOT / ".dagr-runs/npu-event-gate0/models")
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--nodes", type=int, nargs="+", default=[16000, 32000, 70000, 150000])
    parser.add_argument("--neighbors", type=int, default=16)
    parser.add_argument("--layers", nargs="+", choices=["conv1", "conv2"], default=["conv1", "conv2"])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=["gather_only", "matmul_only", "a", "b"])
    parser.add_argument("--float-dtype", choices=FLOAT_TYPES, default="float32")
    parser.add_argument("--index-dtype", choices=INDEX_TYPES, default="int32")
    parser.add_argument("--seed", type=int, default=20260908)
    parser.add_argument("--models-only", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--self-test-only", action="store_true")
    args = parser.parse_args(argv)
    if any(n < 1 for n in args.nodes) or args.neighbors != 16:
        parser.error("N must be positive and K must remain 16 for this Gate")
    shapes = layer_shapes(args.assets_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.self_test or args.self_test_only:
        report = verify_tiny(shapes, args.seed)
        write_json(args.output_dir / "cpu_verification.json", report)
        print(json.dumps({"cpu_verification": report["passed"], "checks": len(report["checks"])}), flush=True)
    if args.self_test_only:
        return
    report = {"schema_version": 1, "kind": "dagr_npu_gate0", "channel_shapes": shapes, "cases": []}
    existing = args.output_dir / "manifest.json"
    if existing.is_file():
        previous = json.loads(existing.read_text(encoding="utf-8"))
        report["cases"] = previous.get("cases", [])
    for n in args.nodes:
        for layer in args.layers:
            for variant in args.variants:
                item = export_case(args.output_dir, variant, n, args.neighbors, layer, shapes[layer],
                                   args.seed, args.float_dtype, args.index_dtype, args.models_only)
                report["cases"] = [old for old in report["cases"] if old["case_id"] != item["case_id"]]
                report["cases"].append(item)
                write_json(args.output_dir / "manifest.json", report)
                print(json.dumps(item), flush=True)


if __name__ == "__main__":
    main()
