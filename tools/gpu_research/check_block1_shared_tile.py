"""Offline index/coverage and compiled-SPIR-V checks; never executes a GPU.

Pass a directory containing reference.spvasm and candidate.spvasm from the
documented NDK glslc -O commands. This validates schedule/address correspondence,
not GLSL rounding, device numerical equivalence, occupancy, or performance.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import random
import re


def digest(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_mapping() -> dict:
    rng = random.Random(20260908)
    checked_nodes = checked_groups = checked_words = 0
    sizes = [0, 1, 7, 8, 9, 15, 16, 17, 31, 129]
    bit_patterns = [0, 0x80000000, 1, 0x80000001, 0x7F800000, 0xFF800000,
                    0x7FC12345, 0xFFC54321]
    for n in sizes:
        values = [rng.getrandbits(32) for _ in range(n * 19)]
        values[:min(len(values), len(bit_patterns))] = bit_patterns[:len(values)]
        counts = [rng.randrange(0, 21) for _ in range(n)]
        edges = [[rng.choice([-1, n, n + 4] + list(range(n))) for _ in range(16)]
                 for _ in range(n)]
        for group in range((n + 7) // 8):
            sources = [-999] * 128
            feature = [None] * 2432
            root = [None] * 152
            writes_f = collections.Counter()
            writes_r = collections.Counter()
            # Phase 1: every invocation reaches barrier 1, including tail nodes.
            for lane in range(128):
                local, c = divmod(lane, 16)
                dst = group * 8 + local
                e = local * 16 + c
                sources[e] = -1
                if dst < n and c < min(counts[dst], 16):
                    src = edges[dst][c]
                    if 0 <= src < n:
                        sources[e] = src
            assert -999 not in sources
            # Phase 2: all tiles initialized once, then all reach barrier 2.
            for lane in range(128):
                local, c = divmod(lane, 16)
                dst = group * 8 + local
                for linear in range(c, 16 * 19, 16):
                    e, i = divmod(linear, 19)
                    src = sources[local * 16 + e]
                    index = local * 16 * 19 + linear
                    feature[index] = values[src * 19 + i] if src >= 0 else 0
                    writes_f[index] += 1
                for i in range(c, 19, 16):
                    index = local * 19 + i
                    root[index] = values[dst * 19 + i] if dst < n else 0
                    writes_r[index] += 1
            assert len(writes_f) == 2432 and set(writes_f.values()) == {1}
            assert len(writes_r) == 152 and set(writes_r.values()) == {1}
            # Independently collect baseline edge/channel source words in order.
            for local in range(8):
                dst = group * 8 + local
                if dst >= n:
                    continue
                expected, actual = [], []
                for e, src in enumerate(edges[dst][:min(counts[dst], 16)]):
                    if 0 <= src < n:
                        for i in range(19):
                            expected.append((e, src, i, values[src * 19 + i]))
                for e in range(min(counts[dst], 16)):
                    src = sources[local * 16 + e]
                    if src < 0:
                        continue
                    for i in range(19):
                        actual.append((e, src, i, feature[local * 304 + e * 19 + i]))
                assert actual == expected
                assert root[local * 19:(local + 1) * 19] == values[dst * 19:(dst + 1) * 19]
                checked_words += len(expected) + 19
                checked_nodes += 1
            checked_groups += 1
    return {"sizes": sizes, "checked_nodes": checked_nodes, "checked_groups": checked_groups,
            "checked_source_words": checked_words, "each_tile_word_written_once": True,
            "ordered_edge_channel_words_match": True,
            "special_float_encodings_copied_as_uint": True,
            "scope": "Address/coverage simulation only; no convolution, GPU, or GLSL-round oracle"}


def fp_operations(assembly: str) -> dict:
    ops = collections.Counter(re.findall(r"\b(OpFAdd|OpFMul|OpFSub|OpFDiv)\b", assembly))
    for name in ["Fma", "Round", "InverseSqrt", "FMax"]:
        ops[name] = len(re.findall(r"\bOpExtInst\b[^\n]*\b" + name + r"\b", assembly))
    return dict(sorted(ops.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiled-dir", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    baseline_path = args.compiled_dir / "reference.spvasm"
    candidate_path = args.compiled_dir / "candidate.spvasm"
    baseline, candidate = [p.read_text(encoding="utf-8") for p in [baseline_path, candidate_path]]
    assert fp_operations(baseline) == fp_operations(candidate), "FP instruction pattern changed"
    assert "NoContraction" not in baseline + candidate
    assert "RelaxedPrecision" not in baseline + candidate
    assert candidate.count("OpControlBarrier") == 2
    assert "OpGroupNonUniform" not in candidate
    assert "LocalSize 128 1 1" in candidate
    assert candidate.count("OpTypeFloat 32") == 1 and "OpTypeFloat 16" not in candidate
    assert re.findall(r"OpControlBarrier[^\n]+", candidate) == [
        "OpControlBarrier %uint_2 %uint_2 %uint_264"] * 2
    shader_path = pathlib.Path(__file__).with_name("dagr_block1_conv1_shared_tile.comp")
    report = {"shader": str(shader_path.resolve()), "shader_sha256": digest(shader_path),
              "reference_spirv_sha256": digest(args.compiled_dir / "reference.spv"),
              "candidate_spirv_sha256": digest(args.compiled_dir / "candidate.spv"),
              "float_instruction_sites": fp_operations(candidate),
              "workgroup_barriers": 2, "shared_bytes": 11360,
              "mapping": check_mapping(), "device_numerical_tested": False,
              "device_performance_tested": False, "app_integrated": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
