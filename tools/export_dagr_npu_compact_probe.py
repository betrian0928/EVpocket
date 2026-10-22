#!/usr/bin/env python3
"""Gate 0 B with compact graph-consumer inputs and spline work inside ONNX.

Inputs are x[N+1,Cin], neighbors[N,16] int32 and pseudo_xy[N,16,2]
float32 in [0,1]. No adjacency search, slot reorder, capacity truncation or
pooling is introduced. The graph computes the four degree-1 5x5 spline taps,
their coefficients and neighbor*25+tap using dynamic input tensors, then
performs the original B projection/Gather/Mul/ReduceSum.

This excludes host expansion/upload of four indices/coefficients per edge.
The HTP still must implement Floor, Cast and integer index arithmetic strictly;
unsupported operations must fail in the Android runner, never use CPU fallback.
FP16 spline-coordinate rounding is a Gate 1 accuracy question, not an implicit
acceptance. Synthetic pseudo coordinates are a representation probe, not a
replacement for DAGr's audited coordinate quantization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import export_dagr_npu_gate0 as gate0


VARIANT = "b_compact"


def compact_inputs(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Recover normalized coordinates from exactly the existing B fixture.

    The roundtrip through float32 pseudo coordinates can change coefficients
    by a few ulps. Tiny tests compare against BOTH the original B oracle and
    the taps derived directly from the compact input representation.
    """
    base = data["basis_indices"][..., 0]
    cell = np.stack((base % 5, base // 5), axis=-1).astype(np.float32)
    coef = data["coefficients"]
    fraction = np.stack((coef[..., 1] + coef[..., 3], coef[..., 2] + coef[..., 3]), axis=-1)
    pseudo = ((cell + fraction) * np.float32(0.25)).astype("<f4")
    return {"x": data["x"].astype("<f4", copy=False),
            "neighbors": data["neighbors"].astype("<i4", copy=False), "pseudo_xy": pseudo}


def expanded_reference(inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    pseudo = inputs["pseudo_xy"]
    if not np.isfinite(pseudo).all() or np.any(pseudo < 0) or np.any(pseudo > 1):
        raise ValueError("pseudo_xy must be finite normalized spline coordinates in [0,1]")
    scaled = pseudo * np.float32(4.0)
    # The inclusive endpoint has cell 3 and fraction 1, rather than invalid
    # cell 4. This changes no interpolated weight at the valid endpoint.
    cell = np.minimum(np.floor(scaled), np.float32(3.0))
    taps, coefficients = gate0.spline_taps(cell.astype(np.int32), scaled - cell)
    return {"x": inputs["x"], "neighbors": inputs["neighbors"],
            "basis_indices": taps, "coefficients": coefficients}


def build_model(n: int, k: int, cin: int, cout: int, weights: np.ndarray):
    onnx, helper, numpy_helper = gate0.onnx_modules()
    model, _, output_shape = gate0.build_model("b", n, k, cin, cout, weights)
    nodes, constants = [], []

    def const(name, value, dtype):
        constants.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name=name))
        return name

    def node(op, inputs, output, **attrs):
        nodes.append(helper.make_node(op, inputs, [output], name="compact_" + output, **attrs))
        return output

    f4 = const("compact_four_f32", 4.0, np.float32)
    f3 = const("compact_three_f32", 3.0, np.float32)
    f1 = const("compact_one_f32", 1.0, np.float32)
    i5 = const("compact_five_i32", 5, np.int32)
    i25 = const("compact_twentyfive_i32", 25, np.int32)
    xaxis = const("compact_x_component", [0], np.int64)
    yaxis = const("compact_y_component", [1], np.int64)
    expand_axis = const("compact_expand_axis", [2], np.int64)
    offsets = const("compact_tap_offsets", [0, 1, 5, 6], np.int32)
    indices_shape = const("compact_indices_shape", [n, k * 4], np.int64)
    coefficients_shape = const("compact_coefficients_shape", [n, k * 4, 1], np.int64)

    scaled = node("Mul", ["pseudo_xy", f4], "scaled_xy")
    floor = node("Floor", [scaled], "floored_xy")
    cell_float = node("Min", [floor, f3], "cell_xy_float")
    fraction = node("Sub", [scaled, cell_float], "fraction_xy")
    cell = node("Cast", [cell_float], "cell_xy_int32", to=onnx.TensorProto.INT32)
    ix = node("Gather", [cell, xaxis], "ix", axis=2)
    iy = node("Gather", [cell, yaxis], "iy", axis=2)
    ax = node("Gather", [fraction, xaxis], "ax", axis=2)
    ay = node("Gather", [fraction, yaxis], "ay", axis=2)
    iy5 = node("Mul", [iy, i5], "iy_times_five")
    base = node("Add", [ix, iy5], "base_xy")
    taps = node("Add", [base, offsets], "four_tap_indices")
    neighbors = node("Unsqueeze", ["neighbors", expand_axis], "neighbors_expanded")
    neighbor_base = node("Mul", [neighbors, i25], "neighbor_times_twentyfive")
    indices = node("Add", [neighbor_base, taps], "dynamic_indices_3d")
    node("Reshape", [indices, indices_shape], "projected_indices")
    # All potentially large global indexing arithmetic remains INT32. There
    # is no float cast of neighbor*25 that could overflow fp16 index precision.
    bx = node("Sub", [f1, ax], "one_minus_ax")
    by = node("Sub", [f1, ay], "one_minus_ay")
    c00 = node("Mul", [bx, by], "coefficient_00")
    c10 = node("Mul", [ax, by], "coefficient_10")
    c01 = node("Mul", [bx, ay], "coefficient_01")
    c11 = node("Mul", [ax, ay], "coefficient_11")
    coef = node("Concat", [c00, c10, c01, c11], "dynamic_coefficients_3d", axis=2)
    node("Reshape", [coef, coefficients_shape], "coefficients")

    original_nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(nodes + original_nodes)
    model.graph.initializer.extend(constants)
    specs = [
        {"name": "x", "shape": [n + 1, cin], "dtype": "float32", "file": "x.bin"},
        {"name": "neighbors", "shape": [n, k], "dtype": "int32", "file": "neighbors.bin"},
        {"name": "pseudo_xy", "shape": [n, k, 2], "dtype": "float32", "file": "pseudo_xy.bin"},
    ]
    del model.graph.input[:]
    for spec in specs:
        type_id = onnx.TensorProto.INT32 if spec["dtype"] == "int32" else onnx.TensorProto.FLOAT
        model.graph.input.append(helper.make_tensor_value_info(spec["name"], type_id, spec["shape"]))
    model.graph.name = "dagr_gate0_b_compact"
    model.doc_string = __doc__
    onnx.checker.check_model(model, full_check=True)
    return model, specs, output_shape


def verify_tiny(shapes: dict[str, dict], seed: int) -> dict:
    report = {"variant": VARIANT, "n": 13, "k": 16, "checks": [],
              "scope": "CPU mathematical/representation check only; no claim about HTP fp16 accuracy or support"}
    for layer, shape in shapes.items():
        cin, cout = shape["cin"], shape["cout"]
        data = gate0.synthetic_inputs(13, 16, cin, seed)
        inputs = compact_inputs(data)
        weights = gate0.synthetic_weights(cin, cout, seed, "float32")
        model, _, _ = build_model(13, 16, cin, cout, weights)
        expanded = expanded_reference(inputs)
        actual = gate0.run_cpu(model, inputs)
        original_b, _, _ = gate0.build_model("b", 13, 16, cin, cout, weights)
        original = gate0.run_cpu(original_b, gate0.case_inputs("b", data, "float32", "int32"))
        lut = gate0.lut_reference(expanded, weights)
        np.testing.assert_allclose(actual, original, rtol=3e-5, atol=3e-6)
        np.testing.assert_allclose(actual, lut, rtol=3e-5, atol=3e-6)
        np.testing.assert_array_equal(actual[0], np.zeros_like(actual[0]))
        sentinel = dict(inputs, neighbors=np.full_like(inputs["neighbors"], 13))
        np.testing.assert_array_equal(gate0.run_cpu(model, sentinel), np.zeros_like(actual))

        boundary = {key: value.copy() for key, value in inputs.items()}
        boundary["pseudo_xy"][1, :5] = [[0, 0], [1, 1], [1, 0], [0, 1], [0.5625, 0.4375]]
        boundary_ref = expanded_reference(boundary)
        np.testing.assert_array_equal(boundary_ref["basis_indices"][1, 4], [7, 8, 12, 13])
        np.testing.assert_array_equal(boundary_ref["coefficients"][1, 4], [0.1875, 0.0625, 0.5625, 0.1875])
        boundary_actual = gate0.run_cpu(model, boundary)
        np.testing.assert_allclose(boundary_actual, gate0.lut_reference(boundary_ref, weights), rtol=3e-5, atol=3e-6)

        shifted = dict(inputs, pseudo_xy=np.mod(inputs["pseudo_xy"] + np.float32(0.137), np.float32(1.0)))
        shifted_actual = gate0.run_cpu(model, shifted)
        np.testing.assert_allclose(shifted_actual, gate0.lut_reference(expanded_reference(shifted), weights), rtol=3e-5, atol=3e-6)
        delta = float(np.max(np.abs(shifted_actual - actual)))
        assert delta > 1e-4, "Coordinate input was folded away or failed to influence the output"
        report["checks"].append({"layer": layer, "original_b_max_abs": float(np.max(np.abs(actual - original))),
            "expanded_lut_max_abs": float(np.max(np.abs(actual - lut))), "pseudo_mutation_max_delta": delta,
            "sentinel_zero": True, "endpoint_and_xy_orientation": True, "dynamic_neighbor_and_pseudo_inputs": True,
            "passed": True})
    report["passed"] = True
    return report


def export_case(outdir: Path, n: int, layer: str, shape: dict, seed: int) -> dict:
    onnx, _, _ = gate0.onnx_modules()
    cin, cout, k = shape["cin"], shape["cout"], 16
    case_id = f"b_compact_n{n}_c{cin}x{cout}_f32_i32"
    directory = outdir / case_id
    directory.mkdir(parents=True, exist_ok=True)
    weights = gate0.synthetic_weights(cin, cout, seed, "float32")
    model, specs, output_shape = build_model(n, k, cin, cout, weights)
    onnx.save_model(model, directory / "model.onnx")
    inputs = compact_inputs(gate0.synthetic_inputs(n, k, cin, seed))
    for spec in specs:
        array = inputs[spec["name"]]
        assert list(array.shape) == spec["shape"] and array.dtype.name == spec["dtype"]
        spec["bytes"] = array.nbytes
        np.ascontiguousarray(array).tofile(directory / spec["file"])
    manifest = {
        "schema_version": 1, "case_id": case_id, "model": "model.onnx", "variant": VARIANT,
        "layer": layer, "shape": {"n": n, "k": k, "cin": cin, "cout": cout, "bases": 25},
        "inputs": specs, "outputs": [{"name": "out", "shape": output_shape, "dtype": "float32"}],
        "float_io_dtype": "float32", "execution_precision": "HTP fp16 requested at runtime; not proven by ONNX dtype",
        "required_provider_options": {"backend_path": "libQnnHtp.so", "enable_htp_fp16_precision": "1"},
        "required_session_options": {"session.disable_cpu_ep_fallback": "1"},
        "warmup_runs": 5, "measured_runs": 10, "timing_scope": "session.run only; input load excluded",
        "includes_epilogue": False, "excluded": ["root", "skip", "BN", "ReLU", "graph construction", "pooling", "input packing", "image sampling"],
        "channel_source": shape["source"], "seed": seed,
        "weight_sha256": hashlib.sha256(weights.tobytes()).hexdigest(),
        "input_bytes": sum(s["bytes"] for s in specs), "output_bytes": math.prod(output_shape) * 4,
        "expanded_b_input_bytes": (n + 1) * cin * 4 + n * k * 4 * 8,
        "onnx_ops": [node.op_type for node in model.graph.node], "inputs_materialized": True,
        "sentinel": {"node_index": n, "features_zero": True, "destination_zero_has_only_sentinel_neighbors": n > 1},
        "spline_kernel_flattening": "x + 5*y",
        "pseudo_contract": {"range": [0.0, 1.0], "order": ["x", "y"], "scaled_coordinates": "4 * pseudo_xy",
            "inclusive_endpoint": "cell=min(floor(scaled),3); fraction=scaled-cell", "neighbor_order": "unchanged"},
        "dynamic_inputs": "Neither projected_indices nor coefficients is an initializer or host input; both depend on live pseudo_xy and neighbors graph inputs",
        "major_intermediate_elements": {"projected": (n + 1) * 25 * cout, "gathered": n * k * 4 * cout, "weighted": n * k * 4 * cout},
        "caution": "Synthetic message-only lower bound. HTP fp16 coordinate rounding and full detector acceptance remain unverified. No graph-builder or coordinate-quantization replacement is authorized by this fixture.",
    }
    if n <= 128:
        expected = gate0.run_cpu(model, inputs)
        np.testing.assert_allclose(expected, gate0.lut_reference(expanded_reference(inputs), weights), rtol=3e-5, atol=3e-6)
        expected.astype("<f4").tofile(directory / "expected.bin")
        manifest["expected"] = {"name": "out", "shape": output_shape, "dtype": "float32", "file": "expected.bin", "source": "ORT CPU verified against float64 LUT oracle"}
    gate0.write_json(directory / "manifest.json", manifest)
    return {"case_id": case_id, "manifest": case_id + "/manifest.json", "variant": VARIANT,
            "layer": layer, "n": n, "input_bytes": manifest["input_bytes"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=gate0.ROOT / ".dagr-runs/npu-event-gate0/models")
    parser.add_argument("--assets-dir", type=Path, default=gate0.DEFAULT_ASSETS)
    parser.add_argument("--nodes", nargs="+", type=int, default=[13, 16000, 70000])
    parser.add_argument("--layers", nargs="+", choices=["conv1", "conv2"], default=["conv1", "conv2"])
    parser.add_argument("--seed", type=int, default=20260908)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--self-test-only", action="store_true")
    args = parser.parse_args()
    if any(n < 1 for n in args.nodes):
        parser.error("N must be positive")
    shapes = gate0.layer_shapes(args.assets_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.self_test or args.self_test_only:
        verification = verify_tiny(shapes, args.seed)
        gate0.write_json(args.output_dir / "compact_cpu_verification.json", verification)
        print(json.dumps(verification), flush=True)
    if args.self_test_only:
        return
    index_path = args.output_dir / "compact_manifest.json"
    report = json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else {
        "schema_version": 1, "kind": "dagr_npu_gate0_compact", "cases": []}
    # A separate index avoids racing the original exporter while it adds probes.
    for n in args.nodes:
        for layer in args.layers:
            item = export_case(args.output_dir, n, layer, shapes[layer], args.seed)
            report["cases"] = [old for old in report["cases"] if old["case_id"] != item["case_id"]] + [item]
            gate0.write_json(index_path, report)
            print(json.dumps(item), flush=True)


if __name__ == "__main__":
    main()
