"""Independent NumPy/desktop-ORT references for the existing event-only YOLO pipeline.

Synthetic event batches test execution and preprocessing, not detector accuracy.
The bundled model has no available training dataset/protocol in this checkout.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deps", type=Path, action="append", default=[])
    args = parser.parse_args()
    for path in reversed(args.deps):
        sys.path.insert(0, str(path.resolve()))
    import numpy as np
    import onnxruntime as ort

    model_hash = hashlib.sha256(args.model.read_bytes()).hexdigest()
    assert model_hash == "18edcb603fc5df8bc34029f2ec84b0518146c335f3cb67b5522cf302f6238f7a"
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(args.model), options, providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].shape == [1, 3, 640, 384]
    assert session.get_outputs()[0].shape == [1, 5, 5040]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest.json").unlink(missing_ok=True)
    streams = {}

    def save(name, array):
        array = np.ascontiguousarray(array)
        blob = array.tobytes()
        (args.output / f"{name}.bin").write_bytes(blob)
        streams[name] = dict(shape=list(array.shape), dtype=str(array.dtype), bytes=len(blob),
                             sha256=hashlib.sha256(blob).hexdigest(),
                             sha256_16=hashlib.sha256(blob).hexdigest()[:16])

    cases = []
    for case in ("mixed", "empty"):
        i = np.arange(2048, dtype=np.int32)
        # Place nonzero-case events on the existing nearest-neighbor sampling lattice.
        # Arbitrary sparse event pixels can otherwise all be missed by the 0.3x sampler.
        inverse_scale = np.float32(1) / np.float32(.3)
        x = (((i * 37) % 384).astype(np.float32) * inverse_scale).astype(np.int32) \
            if case == "mixed" else np.full_like(i, 2000)
        y = (((i * 13) % 216).astype(np.float32) * inverse_scale).astype(np.int32)
        polarity = (i // 3) & 1
        packed = ((x << 11) | (y << 1) | polarity).astype(np.int32)
        timestamps = np.where(i < 1024, 1_000_000, 1_080_000).astype(np.int32)
        hist = np.zeros((2, 720, 1280), dtype=np.float32)
        valid = x < 1280
        np.add.at(hist, (1 - polarity[valid], y[valid], x[valid]), np.float32(1))
        # Channel 0 = ON; channel 2 = OFF, matching the pre-existing input contract.
        max_values = hist.max(axis=(1, 2))
        inv = np.zeros_like(max_values)
        np.divide(np.float32(1), max_values, out=inv, where=max_values > 0)
        source_x = (np.arange(384, dtype=np.float32) * (np.float32(1) / np.float32(.3))).astype(np.int32)
        source_y = ((np.arange(640, dtype=np.float32) - np.float32(212)) *
                    (np.float32(1) / np.float32(.3))).astype(np.int32)
        keep_y = np.flatnonzero((source_y >= 0) & (source_y < 720))
        image = np.zeros((1, 3, 640, 384), dtype=np.float32)
        for c, destination in ((0, 0), (1, 2)):
            image[0, destination, keep_y, :] = hist[c, source_y[keep_y, None], source_x] * inv[c]
        output = session.run(None, {"images": image})[0]
        assert np.isfinite(output).all()
        assert (np.count_nonzero(image) > 0) == (case == "mixed")
        save(f"{case}_xyp", packed)
        save(f"{case}_ts", timestamps)
        save(f"{case}_image", image)
        save(f"{case}_raw", output)
        cases.append(dict(name=case, events=int(len(i)), nonzero_input_values=int(np.count_nonzero(image)),
                          max_score=float(output[0, 4].max())))
    manifest = dict(schema=1, synthetic=True, model_sha256=model_hash,
                    source="independent NumPy preprocessing and desktop ONNX Runtime CPU",
                    ort_version=ort.__version__, accuracy_evaluated=False,
                    class_names=["person"], cases=cases, streams=streams)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "streams"}, indent=2))


if __name__ == "__main__":
    main()
