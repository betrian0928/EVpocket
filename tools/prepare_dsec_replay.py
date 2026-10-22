"""Prepare one official DAGr example image/event window, without any calibration.

Uses the pinned DSEC-DET millisecond-index extraction, then DAGr's exact crop,
OpenCV cubic image resize, polarity conversion, and time normalization. This
fixture is a fresh real sequence window, NOT the existing index-40 golden.
"""
from pathlib import Path
import argparse
import ast
import hashlib
import io
import json
import math
import sys
import zipfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--deps", type=Path, action="append", default=[])
    p.add_argument("--index", type=int, default=0)
    args = p.parse_args()
    for dep in reversed(args.deps):
        sys.path.insert(0, str(dep.resolve()))
    import cv2
    import numpy as np
    import h5py
    import hdf5plugin

    assets = args.assets.resolve()
    fixture = assets / f"dsec_replay_{args.index}"
    fixture.mkdir(parents=True, exist_ok=True)
    archive = assets / "DSEC_fragment.zip"
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    assert digest == "ced69ff076f0af493290339179b900f90f1100f7839437237215351cc9db28bf"
    prefix = "DSEC_fragment/test/zurich_city_13_b/"
    with zipfile.ZipFile(archive) as z:
        stamps = np.loadtxt(io.BytesIO(z.read(prefix + "images/timestamps.txt")), dtype=np.int64)
        assert 0 <= args.index < len(stamps) - 1
        image_name = prefix + f"images/left/distorted/{args.index:06}.png"
        image_bytes = z.read(image_name)
        (fixture / "image_source.png").write_bytes(image_bytes)
        event_file = assets / "events_2x.h5"
        if not event_file.exists():
            # Explicit member name; no archive-provided path is used as an output path.
            event_file.write_bytes(z.read(prefix + "events/left/events_2x.h5"))

    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (480, 640, 3), image.shape
    resized = cv2.resize(image[:430], (320, 215), interpolation=cv2.INTER_CUBIC)
    # cv2.imread in official DSEC-DET returns BGR. No channel conversion upstream.
    image_nchw = np.ascontiguousarray(resized.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255)
    np.save(fixture / "image.npy", image_nchw)

    source = assets / "dsec_det_io.py"
    names = {"extract_from_h5_by_timewindow", "_extract_from_h5_by_index"}
    tree = ast.parse(source.read_text(encoding="utf-8"))
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in body} == names
    ns = dict(np=np, h5py=h5py, math=math, Path=Path)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(source), "exec"), ns)
    t0, t1 = int(stamps[args.index]), int(stamps[args.index + 1])
    events = ns["extract_from_h5_by_timewindow"](event_file, t0, t1)
    # DAGr's num_us=50,000 truncation is applied after its loader's bracket.
    keep = (events["t"] < t0 + 50000) & (events["y"] < 215)
    events = {k: v[keep] for k, v in events.items()}
    assert len(events["t"]) > 0
    centered_t = (1_000_000 + events["t"] - events["t"][-1]).astype(np.int32)
    pos_int = np.stack((events["x"], events["y"], centered_t), axis=1).astype(np.int32)
    assert (pos_int[:, 0] >= 0).all() and (pos_int[:, 0] < 320).all()
    assert (pos_int[:, 1] >= 0).all() and (pos_int[:, 1] < 215).all()
    pos = pos_int.astype(np.float32) / np.array([320, 215, 1_000_000], dtype=np.float32)
    polarity = (2 * events["p"].astype(np.int8) - 1).astype(np.float32).reshape(-1, 1)
    metadata = dict(
        schema=1, source="official DAGR example sequence, fresh input fixture; not an existing desktop graph golden",
        synthetic=False, sequence="zurich_city_13_b", image_index=args.index,
        image_timestamp_us=t0, next_image_timestamp_us=t1,
        first_event_timestamp_us=int(events["t"][0]), last_event_timestamp_us=int(events["t"][-1]),
        window_us=50000, event_count=len(pos), width=320, height=215, time_window_us=1_000_000,
        channel_order="BGR", image_preprocess="top430 rows, OpenCV INTER_CUBIC resize to320x215,CHW,float32/255",
        spatial_transform="This preparation performs no rectification or calibration; source images/left/distorted PNG read directly",
        spatial_provenance_caveat="Pinned DSEC-DET readme documents images/left/distorted as remapped into event view. Treat as prealigned benchmark input; original-camera PNG byte provenance was not independently reconstructed; this does not establish calibration-free physical pairing.",
        spatial_provenance_source="https://github.com/uzh-rpg/dsec-det/blob/81e381dc0fc1b1a540a604a970a37de038abb83b/readme.md",
        archive_sha256=digest, image_source_sha256=hashlib.sha256(image_bytes).hexdigest(),
        event_selection="pinned DSEC-DET ms_to_idx bounds, then t<t_image+50000,y<215",
        streams={})
    for name, value in dict(image=image_nchw, event_pos=pos,
                            event_pos_int=pos_int, event_polarity=polarity).items():
        blob = np.ascontiguousarray(value).tobytes()
        checksum = hashlib.sha256(blob).hexdigest()
        (fixture / f"{name}.bin").write_bytes(blob)
        metadata["streams"][name] = dict(shape=list(value.shape), dtype=str(value.dtype),
                                        bytes=len(blob), sha256_16=checksum[:16], sha256=checksum)
    (fixture / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: metadata[k] for k in ("sequence", "image_index", "event_count",
                                               "image_timestamp_us", "first_event_timestamp_us", "last_event_timestamp_us")}, indent=2))
    print(f"fixture={fixture}")


if __name__ == "__main__":
    main()
