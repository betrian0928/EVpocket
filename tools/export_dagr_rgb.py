"""Export official DAGr RGB features and raw CNN logits without CUDA/PyG.

Requires torch, torchvision, onnx and onnxruntime. The learned architecture uses
the downloaded upstream HookModule, YOLOXHead and CNNHead definitions, extracted
from their AST to avoid importing graph/training dependencies. No layer math is
rewritten. Only the public tensor-only wrapper and serialization are new.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
import sys
import time


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--golden-root", type=Path, required=True)
    p.add_argument("--deps", type=Path, action="append", default=[])
    p.add_argument("--image-npy", type=Path)
    p.add_argument("--fixture-name", default="golden_rgb_synthetic")
    p.add_argument("--skip-onnx", action="store_true")
    p.add_argument("--reuse-onnx", action="store_true", help="Verify the existing model without rewriting it")
    return p.parse_args()


def sha256(path: Path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_definitions(path: Path, names: set[str], namespace: dict):
    parsed = ast.parse(path.read_text(encoding="utf-8"))
    selected = [n for n in parsed.body
                if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert {n.name for n in selected} == names, (path, names)
    module = ast.Module(body=selected, type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)


def load_official_state(checkpoint_path, torch, np):
    # Official archive also contains inert NumPy/config metadata. Stay in the
    # restricted tensor loader; allow only bounded metadata constructors. The old
    # NumPy module name differs in NumPy 2, and PosixPath cannot instantiate on Windows.
    assert sha256(checkpoint_path) == "1f9d0b7e408e2abd70aa014ab38073caa7a9019abf27d68240e24a3440678b17"
    def safe_numpy_scalar(dtype, value):
        assert dtype == np.dtype("float64"), dtype
        assert isinstance(value, bytes) and len(value) == 8
        return np.frombuffer(value, dtype=dtype, count=1)[0]
    safe_numpy_scalar.__module__ = "numpy.core.multiarray"
    safe_numpy_scalar.__name__ = "scalar"
    def safe_posix_path(*parts):
        assert all(isinstance(p, str) for p in parts)
        return PurePosixPath(*parts)
    safe_posix_path.__module__ = "pathlib"
    safe_posix_path.__name__ = "PosixPath"
    with torch.serialization.safe_globals([
        safe_numpy_scalar, np.dtype, np.dtypes.Float64DType,
        argparse.Namespace, safe_posix_path,
    ]):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint["ema"]
    assert isinstance(state, dict)
    return state


def main():
    args = arguments()
    for dep in reversed(args.deps):
        sys.path.insert(0, str(dep.resolve()))
    import numpy as np
    import torch
    import torchvision
    from torch import nn
    from torchvision.models import resnet50

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    assets = args.assets.resolve()
    checkpoint_path = assets / "dagr_s_50.pth"
    state = load_official_state(checkpoint_path, torch, np)

    ns = dict(torch=torch, nn=nn, F=torch.nn.functional, math=math,
              torchvision=torchvision, np=np, __name__="dagr_official_rgb")
    load_definitions(assets / "net_img.py", {"HookModule"}, ns)
    load_definitions(assets / "yolox_network_blocks.py", {"get_activation", "BaseConv", "DWConv"}, ns)
    load_definitions(assets / "yolox_losses.py", {"IOUloss"}, ns)
    load_definitions(assets / "yolox_yolo_head.py", {"YOLOXHead"}, ns)
    load_definitions(assets / "dagr.py", {"CNNHead"}, ns)
    load_definitions(assets / "net.py", {"_sample_features"}, ns)
    load_definitions(assets / "model_utils.py",
                     {"init_grid_and_stride", "batched_nms_coordinate_trick", "postprocess_network_output"}, ns)

    names = [f"feature_{k}" for k in range(5)] + [
        f"{pred}_{k}" for k in range(2) for pred in ("cls", "reg", "obj")]

    class DagrRgb(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = ns["HookModule"](
                resnet50(weights=None), height=215, width=320,
                feature_layers=["conv1", "layer1", "layer2", "layer3", "layer4"],
                output_layers=["layer3", "layer4"],
                feature_channels=[16, 64, 64, 64, 64], output_channels=[256, 256])
            self.cnn_head = ns["CNNHead"](
                num_classes=2, strides=[22, 43], in_channels=[256, 256])

        def forward(self, image):
            features, outputs = self.backbone(image)
            # This is F.interpolate(f, o) in upstream GNNHead.forward: default nearest.
            outputs = [torch.nn.functional.interpolate(f, size=size)
                       for f, size in zip(outputs, [(10, 14), (5, 7)])]
            cnn = self.cnn_head(outputs)
            return tuple(features + [cnn[f"{pred}_output"][k]
                                     for k in range(2) for pred in ("cls", "reg", "obj")])

    model = DagrRgb()
    backbone_state = {k.removeprefix("backbone.net."): v for k, v in state.items()
                      if k.startswith("backbone.net.")}
    cnn_state = {k.removeprefix("head.cnn_head."): v for k, v in state.items()
                 if k.startswith("head.cnn_head.")}
    assert backbone_state and cnn_state
    model.backbone.load_state_dict(backbone_state, strict=True)
    model.cnn_head.load_state_dict(cnn_state, strict=True)
    model.eval()

    # Prove checkpoint identity against already device-verified graph weight blobs.
    identity = []
    special = {
        "W_spline": "backbone.conv_block1.conv_block1.conv.weight",
        "W_root": "backbone.conv_block1.conv_block1.conv.lin.weight",
    }
    active_graph_prefixes = tuple(
        ["backbone.conv_block1."] + [f"backbone.layer{k}." for k in range(2, 6)] +
        [f"head.{part}{k}." for k in (1, 2)
         for part in ("stem", "cls_conv", "reg_conv", "cls_pred", "reg_pred", "obj_pred")])
    for bundle in ("golden_block1_small", "golden_deep", "golden_head"):
        root = args.golden_root / bundle
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        streams = manifest["streams"]
        mappings = dict(special) if bundle == "golden_block1_small" else {}
        for key in state:
            # GNNHead inherits unused YOLOX parameter lists (cls_preds/stems/etc.).
            # Compare the actual graph inference path, not those dead parent modules.
            if not key.startswith(active_graph_prefixes):
                continue
            for prefix in ("W_", "P_"):
                stream = prefix + key.replace(".", "_")
                if stream in streams:
                    mappings[stream] = key
        for stream, key in mappings.items():
            if stream not in streams:
                continue
            value = state[key].detach().cpu().numpy()
            blob = (root / f"{stream}.bin").read_bytes()
            if value.shape == () and streams[stream]["shape"] == [1]:
                value = value.reshape(1)
            assert list(value.shape) == streams[stream]["shape"], (bundle, stream, value.shape)
            assert value.tobytes() == blob, f"Checkpoint mismatch: {bundle}/{stream} <- {key}"
            identity.append(dict(bundle=bundle, stream=stream, checkpoint_key=key,
                                 sha256=hashlib.sha256(blob).hexdigest()))
    assert len(identity) > 20, len(identity)

    if args.image_npy:
        image_np = np.load(args.image_npy).astype(np.float32)
        image_source = str(args.image_npy.resolve())
    else:
        yy, xx = np.mgrid[:215, :320]
        rgb = np.stack((xx % 256, yy % 256, (xx * 17 + yy * 29) % 256), axis=0)
        image_np = (rgb.astype(np.float32) / np.float32(255.0))[None]
        image_source = "synthetic deterministic channels: c0=x%256,c1=y%256,c2=(17*x+29*y)%256; normalized /255"
    assert image_np.shape == (1, 3, 215, 320)
    assert np.isfinite(image_np).all() and image_np.min() >= 0 and image_np.max() <= 1
    image = torch.from_numpy(np.ascontiguousarray(image_np))
    with torch.inference_mode():
        reference = model(image)
    assert len(reference) == 11
    fixture = assets / args.fixture_name
    fixture.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        schema=1, source="official DAGr RGB subnetwork CPU fp32; no event inference",
        input_source=image_source, synthetic=args.image_npy is None,
        height=215, width=320, input_name="image", output_names=names,
        num_classes=2, strides=[22, 43], output_sizes=[[10, 14], [5, 7]],
        normalization="OpenCV BGR uint8 -> float32 / 255 only; no channel swap or ImageNet mean/std",
        channel_order="BGR (official DSEC-DET cv2.imread loader)",
        checkpoint_sha256=sha256(checkpoint_path),
        checkpoint_graph_identity_count=len(identity),
        torch_version=torch.__version__, torchvision_version=torchvision.__version__,
        feature_sampling="upstream 5D grid_sample, bilinear, align_corners=True, zero padding; batch=1",
        streams={})
    if args.image_npy:
        metadata["spatial_provenance_caveat"] = (
            "This exporter performs no calibration/rectification; it accepts a prepared tensor. "
            "For DSEC-DET images/left/distorted, pinned upstream readme documents remapping into the event view. "
            "The benchmark does not establish calibration-free physical camera pairing.")

    def save(name, value):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        value = np.ascontiguousarray(value)
        if value.dtype == np.int64:
            value = value.astype(np.int32)
        assert value.dtype in (np.float32, np.int32), (name, value.dtype)
        blob = value.tobytes()
        (fixture / f"{name}.bin").write_bytes(blob)
        digest = hashlib.sha256(blob).hexdigest()
        metadata["streams"][name] = dict(shape=list(value.shape), dtype=str(value.dtype),
                                        bytes=len(blob), sha256_16=digest[:16], sha256=digest)

    save("image", image)
    for name, value in zip(names, reference):
        assert torch.isfinite(value).all(), name
        save(name, value)

    # Non-integral positions, valid image edges and out-of-image zero padding.
    xy_pixels = np.array([
        [0, 0], [319, 214], [320, 215], [-1, 0], [0, -1], [320, 0],
        [0, 215], [160, 107.5], [7.25, 11.75], [-.25, 20.5], [319.25, 80],
        [140, 214.25], [-10, -10], [330, 225], [1, 1], [318, 213]], dtype=np.float32)
    pos = np.zeros((len(xy_pixels), 3), dtype=np.float32)
    pos[:, :2] = xy_pixels / np.array([320, 215], dtype=np.float32)
    save("sample_pos", pos)
    pos_t = torch.from_numpy(pos)
    for k in range(5):
        with torch.inference_mode():
            sampled = ns["_sample_features"](
                pos_t[:, 0] * 320, pos_t[:, 1] * 215,
                torch.zeros(len(pos)), reference[k], 320, 215, 1, "bilinear")
        save(f"sampled_feature_{k}", sampled)

    # Real Torch decoding and upstream postprocessing of these image-only logits.
    pred_scales = []
    for k in range(2):
        cls, reg, obj = reference[5 + 3*k:8 + 3*k]
        pred_scales.append(torch.cat((reg, obj.sigmoid(), cls.sigmoid()), dim=1))
    decoded = torch.cat([v.flatten(start_dim=2) for v in pred_scales], dim=2).permute(0, 2, 1).clone()
    grid, stride = ns["init_grid_and_stride"]([(10, 14), (5, 7)], [22, 43], "torch.FloatTensor")
    decoded[..., :2] = (decoded[..., :2] + grid) * stride
    decoded[..., 2:4] = torch.exp(decoded[..., 2:4]) * stride
    save("decoded", decoded)
    for filtering in (False, True):
        pred = ns["postprocess_network_output"](
            decoded.clone(), num_classes=2, conf_thre=0.001, nms_thre=0.65,
            height=215, width=320, filtering=filtering)[0]
        prefix = "filtered" if filtering else "unfiltered"
        for key, value in pred.items():
            save(f"{prefix}_{key}", value)

    model_path = assets / "dagr_rgb.onnx"
    ort_checks = []
    if not args.skip_onnx:
        import onnx
        import onnxruntime as ort
        if not args.reuse_onnx:
            with torch.inference_mode():
                torch.onnx.export(model, image, str(model_path), input_names=["image"],
                                  output_names=names, opset_version=17, do_constant_folding=True,
                                  dynamic_axes=None, dynamo=False)
        onnx.checker.check_model(str(model_path), full_check=True)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        session = ort.InferenceSession(str(model_path), sess_options=opts,
                                       providers=["CPUExecutionProvider"])
        assert [out.name for out in session.get_outputs()] == names
        for case, candidate in [("fixture", image_np),
                                ("zero", np.zeros_like(image_np)),
                                ("constant", np.full_like(image_np, 0.5))]:
            with torch.inference_mode():
                expected = model(torch.from_numpy(candidate))
            actual = session.run(names, {"image": candidate})
            for name, got, ref in zip(names, actual, expected):
                ref = ref.numpy()
                assert got.shape == ref.shape
                abs_diff = float(np.max(np.abs(got - ref)))
                scale = float(np.max(np.abs(ref)))
                rel_diff = abs_diff / max(scale, 1e-10)
                assert np.isfinite(got).all() and rel_diff < 1e-4, (case, name, abs_diff, rel_diff)
                ort_checks.append(dict(case=case, output=name, max_abs=abs_diff,
                                       normalized_max_abs=rel_diff))
        metadata["onnxruntime_version"] = ort.__version__
        metadata["onnx_version"] = onnx.__version__
        metadata["model_sha256"] = sha256(model_path)
        metadata["model_bytes"] = model_path.stat().st_size
        metadata["ort_checks"] = ort_checks

    (fixture / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    report = dict(checkpoint_sha256=metadata["checkpoint_sha256"],
                  official_checkpoint_url="https://download.ifi.uzh.ch/rpg/dagr/data/dagr_s_50.pth",
                  upstream_dagr_commit=(assets / "upstream_commit.txt").read_text().strip(),
                  upstream_yolox_commit="618fd8c08b2bc5fac9ffbb19a3b7e039ea0d5b9a",
                  graph_weight_identity=identity,
                  source_sha256={p.name: sha256(p) for p in assets.glob("*.py")},
                  fixture=str(fixture), model=str(model_path), ort_checks=ort_checks)
    (assets / f"{args.fixture_name}_export_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: metadata[k] for k in ["checkpoint_sha256", "checkpoint_graph_identity_count",
                                               "output_names", "synthetic"]}, indent=2))
    print(f"fixture={fixture}")
    print(f"model={model_path}")
    print(f"ORT comparisons={len(ort_checks)}")


if __name__ == "__main__":
    main()
