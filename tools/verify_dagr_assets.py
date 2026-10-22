"""Verify fixture stream shapes/lengths/hashes and record a portable asset index."""
from pathlib import Path
import argparse
import hashlib
import json
import math


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--tools",type=Path,required=True)
    args = p.parse_args()
    result = dict(schema=1,fixture_payload_digest="SHA256 of sorted stream name + NUL + full blob SHA256 + newline",files={},fixtures={},tools={})
    for name in ("dagr_rgb.onnx","dagr_s_50.pth","DSEC_fragment.zip","dsec_det_readme.md"):
        path = args.assets / name
        result["files"][name] = dict(bytes=path.stat().st_size,sha256=digest(path))
    for name in ("dsec_replay_0","golden_rgb_synthetic","golden_rgb_dsec0","golden_event_singleton","golden_event_empty","golden_event_dsec0"):
        folder = args.assets / name
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        aggregate = hashlib.sha256()
        total = 0
        for stream,m in sorted(manifest["streams"].items()):
            path = folder / f"{stream}.bin"
            assert m["dtype"] in ("float32","int32"), (name,stream,m["dtype"])
            expected = math.prod(m["shape"]) * 4
            assert expected == m["bytes"] == path.stat().st_size, (name,stream,"size")
            actual = digest(path)
            assert actual.startswith(m["sha256_16"]), (name,stream,"hash")
            if "sha256" in m:
                assert actual == m["sha256"], (name,stream,"full hash")
            aggregate.update(f"{stream}\0{actual}\n".encode("utf-8"))
            total += expected
        result["fixtures"][name] = dict(streams=len(manifest["streams"]),payload_bytes=total,
            payload_sha256=aggregate.hexdigest(),manifest_sha256=digest(folder / "manifest.json"))
    for path in sorted(args.tools.glob("*.py")):
        result["tools"][path.name] = dict(bytes=path.stat().st_size,sha256=digest(path))
    (args.assets / "asset_index.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
