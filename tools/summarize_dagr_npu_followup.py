#!/usr/bin/env python3
"""Summarize NPU follow-ups per receipt, retaining distinct scopes and failures.

All distributions use the raw measured sample array and linear quantiles.
Hybrid totals and paired differences are computed within each sample before
summarizing. Vulkan tail ledgers exclude the explicitly nested image_sample
children; GPU/prepare/readback counters remain subcomponents of wall time.
No cross-round averaging, median-component summation, deployment speedup, or
automatic detector acceptance is produced.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

from summarize_dagr_npu_gate0 import load_json, quantile, resources


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "docs/experiments/assets/2026-09-08-npu-event-followup"
CHILD_STAGE = re.compile(r"image_sample[2-4]_(alloc|sample)")
FULL_HYBRID_COMPONENTS = ("modeSetupNs", "inputValidationNs", "prefixNs", "geometryAndHeapPackNs",
                          "bulkInputUploadNs", "qnnRunNs", "outputExtractNs", "outputValidationNs",
                          "outputReleaseNs", "unattributedNs")
GEOMETRY_CHILDREN = ("graphBasisPackNs", "imageSampleNs", "geometryImagePoolNs", "memberAndActiveCopyNs")


class InvalidEvidence(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise InvalidEvidence(message)


def number(value, signed=False):
    return type(value) in (int, float) and math.isfinite(value) and (signed or value >= 0)


def ns(row: dict, key: str) -> int | float:
    value = row.get(key)
    require(number(value), "Missing/nonfinite/negative sample field: " + key)
    return value


def stats(values: list, unit="ms") -> dict:
    require(bool(values) and all(number(value, signed=True) for value in values), "Invalid distribution")
    scale = 1e6 if unit == "ms" else 1
    return {"count": len(values), "unit": unit, "median": quantile(values, .5) / scale,
            "p90": quantile(values, .9) / scale, "min": min(values) / scale, "max": max(values) / scale,
            "mean": sum(values) / len(values) / scale, "raw_values": values,
            "raw_unit": "ns" if unit == "ms" else unit}


def hybrid_sample(row: dict) -> dict:
    fields = ("prefixNs", "appendCoordinatesNs", "hostPackNs", "qnnRunNs", "outputExtractNs",
              "outputReleaseNs", "vulkanLayer2Ns")
    out = {key: ns(row, key) for key in fields}
    shared = out["prefixNs"] + out["appendCoordinatesNs"]
    tail = sum(out[key] for key in ("hostPackNs", "qnnRunNs", "outputExtractNs", "outputReleaseNs"))
    hybrid, vulkan = shared + tail, shared + out["vulkanLayer2Ns"]
    if "hybridTotalNs" in row:
        require(ns(row, "hybridTotalNs") == hybrid, "hybridTotalNs does not equal same-sample components")
    if "vulkanPrefixAndLayer2Ns" in row:
        require(ns(row, "vulkanPrefixAndLayer2Ns") == vulkan, "Vulkan total does not equal same-sample components")
    lower = shared + out["hostPackNs"] + out["qnnRunNs"]
    if "hybridResidentConsumerLowerBoundNs" in row:
        require(ns(row, "hybridResidentConsumerLowerBoundNs") == lower, "Hybrid lower-bound components disagree")
    out.update(index=row.get("index"), order=row.get("order"), sharedPrefixNs=shared,
               hybridTailWithPackingNs=tail, hybridTotalNs=hybrid, vulkanPrefixAndLayer2Ns=vulkan,
               pairedDeltaNs=hybrid-vulkan, qnnRunMinusVulkanLayer2Ns=out["qnnRunNs"]-out["vulkanLayer2Ns"],
               hybridResidentConsumerLowerBoundNs=lower,
               thermalBefore=row.get("thermalBefore"), thermalAfter=row.get("thermalAfter"))
    if vulkan > 0:
        out["pairedDeltaPercentOfVulkanTotal"] = (hybrid-vulkan) * 100 / vulkan
    return out


def vulkan_ledger_sample(row: dict) -> dict:
    stages = row.get("allOriginalTimings")
    require(isinstance(stages, list) and bool(stages), "Missing original Vulkan stage ledger")
    cuts = [i for i, stage in enumerate(stages) if stage.get("stage") == "pool1_image"]
    require(len(cuts) == 1, "Need exactly one pool1_image cut")
    cut = cuts[0]
    prefix, tail, excluded = [], [], []
    for index, stage in enumerate(stages):
        require(isinstance(stage, dict) and isinstance(stage.get("stage"), str), "Invalid stage")
        ns(stage, "wallNs")
        if CHILD_STAGE.fullmatch(stage["stage"]):
            excluded.append(stage)
        else:
            (prefix if index <= cut else tail).append(stage)
    prefix_ns = sum(ns(stage, "wallNs") for stage in prefix)
    tail_ns = sum(ns(stage, "wallNs") for stage in tail)
    whole = ns(row, "pipelineWallNs")
    unattributed = whole-prefix_ns-tail_ns
    require(unattributed >= 0, "Top-level ledger exceeds pipeline wall (overlap)")
    layer2 = [stage for stage in tail if stage["stage"] == "layer2"]
    require(len(layer2) == 1, "Need one layer2 stage in tail")
    out = {"index": row.get("index"), "pipelineWallNs": whole,
           "prefixExclusiveWallNs": prefix_ns, "tailExclusiveWallNs": tail_ns,
           "wholeMinusPrefixNs": whole-prefix_ns, "unattributedWallNs": unattributed,
           "tailImageSamplingWallNs": sum(ns(s, "wallNs") for s in tail if re.fullmatch(r"image_sample[2-4]", s["stage"])),
           "tailPoolWallNs": sum(ns(s, "wallNs") for s in tail if re.fullmatch(r"pool[2-4]", s["stage"])),
           "tailLayer2WallNs": ns(layer2[0], "wallNs"),
           "thermalBefore": row.get("thermalBefore"), "thermalAfter": row.get("thermalAfter"),
           "excludedNestedChildren": [s["stage"] for s in excluded],
           "prefixStages": [{"stage": s["stage"], "wallNs": s["wallNs"]} for s in prefix],
           "tailStages": [{"stage": s["stage"], "wallNs": s["wallNs"]} for s in tail]}
    if all(number(stage.get("gpuNs")) for stage in tail):
        out["tailGpuNs"] = sum(stage["gpuNs"] for stage in tail)
    for key in ("wrapperWallNs", "observerNs"):
        if key in row:
            out[key] = ns(row, key)
    for key, value in out.items():
        if key.endswith("Ns") and key in row:
            require(ns(row, key) == value, "Reported ledger differs from recomputation: " + key)
    if "observerNs" in out:
        require(out["observerNs"] == 0, "Observer overhead entered the Vulkan baseline")
    if "excludedNestedChildren" in row:
        require(Counter(row["excludedNestedChildren"]) == Counter(out["excludedNestedChildren"]), "Excluded child ledger differs")
    return out


def kind_of(device: dict, manifest: dict) -> str:
    rows = device.get("samples") or []
    first = rows[0] if rows and isinstance(rows[0], dict) else {}
    if isinstance(first.get("hybrid"), dict) and "hybridWallNs" in first["hybrid"]:
        return "actual_fixture_full_hybrid"
    if "pipelineWallNs" in first or "ledgerRule" in device:
        return "vulkan_tail_reference"
    if "hybridTotalNs" in first or "boundaryAccounting" in device:
        return "hybrid_prefix_and_layer2"
    if "outputFile" in device or ("errors" in device and "runNs" in device):
        return "single_numerical_validation"
    if manifest.get("one_crossing_deployment") is False and manifest.get("includes_heads"):
        return "conditional_tail_lower_bound"
    return "resident_input_kernel"


def full_hybrid_sample(row: dict) -> dict:
    hybrid, vulkan = row.get("hybrid"), row.get("vulkan")
    require(isinstance(hybrid, dict) and isinstance(vulkan, dict), "Missing paired full-tail arm")
    out = {key: ns(hybrid, key) for key in FULL_HYBRID_COMPONENTS}
    wall = ns(hybrid, "hybridWallNs")
    require(sum(out.values()) == wall, "Disjoint full-hybrid components do not equal measured wall")
    host_ready = sum(out[key] for key in FULL_HYBRID_COMPONENTS[:5])
    host_pack = out["geometryAndHeapPackNs"] + out["bulkInputUploadNs"]
    require(ns(hybrid, "hostReadyNs") == host_ready, "Host-ready alias disagrees with its five components")
    require(ns(hybrid, "hostPackNs") == host_pack, "Host-pack alias disagrees with geometry+upload")
    children = {key: ns(hybrid, key) for key in GEOMETRY_CHILDREN}
    require(sum(children.values()) <= out["geometryAndHeapPackNs"], "Geometry children overlap or exceed their parent")
    baseline = ns(vulkan, "vulkanWallNs")
    pipeline = ns(vulkan, "pipelineWallNs")
    require(pipeline <= baseline, "Vulkan internal wall exceeds its wrapper")
    baseline_ledger = vulkan_ledger_sample(dict(vulkan, index=row["index"], allOriginalTimings=vulkan.get("stages")))
    out.update(children)
    out.update(index=row["index"], order=row.get("order"), hybridWallNs=wall, vulkanWallNs=baseline,
               vulkanPipelineWallNs=pipeline, hostReadyNs=host_ready, hostPackNs=host_pack,
               geometryUnassignedNs=out["geometryAndHeapPackNs"]-sum(children.values()),
               pairedDeltaNs=wall-baseline, baseline_ledger=baseline_ledger,
               prefix_stages=hybrid.get("prefixStages"),
               thermal={arm: {key: row[arm].get(key) for key in ("thermalBefore", "thermalAfter")} for arm in ("hybrid", "vulkan")},
               follow_through_usage={arm: row[arm].get("followThroughUsageDelta") for arm in ("hybrid", "vulkan")})
    if baseline:
        out["pairedDeltaPercentOfVulkanTotal"] = (wall-baseline) * 100 / baseline
    return out


def validate_full_hybrid_audit(data: dict, manifest: dict, hashes: dict):
    ledger = data.get("timingLedger") or {}
    require(ledger.get("disjointHybridComponents") == list(FULL_HYBRID_COMPONENTS), "Full-hybrid component contract changed")
    require(ledger.get("geometryAndHeapPackChildren") == list(GEOMETRY_CHILDREN), "Geometry child timing contract changed")
    require(data.get("noDeepConvolutionBeforeNpu") is True and data.get("neighborhoodSearchChanged") is False,
            "Missing original-graph/no-duplicate-convolution scope evidence")
    audits = data.get("poolAudits") or []
    require([a.get("pool") for a in audits] == [1, 2, 3, 4], "Missing four original-pool topology audits")
    for audit in audits:
        require(audit.get("topologyMatchesFullVulkan") is True, "Pool topology audit did not pass")
        positions, features = audit.get("positions") or {}, audit.get("imageOrPool1Features") or {}
        require(number(positions.get("maxAbs")) and positions["maxAbs"] <= 1e-6, "Pool position audit did not pass")
        require(number(features.get("normalizedMaxAbs")) and features["normalizedMaxAbs"] < 1e-4, "Pool feature audit did not pass")
        if audit["pool"] > 1:
            membership = audit.get("membership") or {}
            require(membership.get("inverseAndCountsMatch") is True, "Original pool membership/count audit missing")
            require(membership.get("membersWritten") == membership.get("inputNodes"), "Pool member count differs")
            require(number(membership.get("maxActualMembers")) and number(membership.get("memberCapacity"))
                    and membership["maxActualMembers"] <= membership["memberCapacity"], "Pool member capacity was exceeded")
    inputs = data.get("generatedInputAudit") or []
    specs = {x["name"]: x for x in manifest.get("inputs", [])}
    require(len(inputs) == len(specs) and {a.get("input") for a in inputs} == set(specs), "Generated input audit missing inputs or duplicates")
    for audit in inputs:
        spec = specs[audit["input"]]
        require(audit.get("referenceSha256") and audit["referenceSha256"] == hashes.get(spec.get("file")), "Generated input audit reference SHA mismatch")
        if spec.get("dtype") == "int32":
            require(audit.get("integerWordsMatch") is True, "Generated graph/membership indices differ")
        else:
            require(number(audit.get("normalizedMaxAbs")) and audit["normalizedMaxAbs"] < 1e-4, "Generated floating input differs beyond audit bound")


def sample_summary(device: dict, kind: str) -> dict:
    rows = device.get("samples")
    require(isinstance(rows, list) and bool(rows), "No raw measured samples")
    require(all(isinstance(row, dict) for row in rows), "Sample rows must be objects")
    require([row.get("index") for row in rows] == list(range(len(rows))), "Measured sample indices are duplicated, reordered or incomplete")
    if device.get("sampleCount") is not None:
        require(device["sampleCount"] == len(rows), "Declared sample count differs from raw samples")
    if kind == "actual_fixture_full_hybrid":
        require(device.get("firstArm") in ("baseline", "candidate"), "Full-hybrid first-arm order was not recorded")
        for row in rows:
            baseline_first = (row["index"] % 2 == 0) == (device["firstArm"] == "baseline")
            require(row.get("order") == ("Vulkan,hybrid" if baseline_first else "hybrid,Vulkan"), "Alternating arm order differs from firstArm")
        computed = [full_hybrid_sample(row) for row in rows]
    elif kind == "hybrid_prefix_and_layer2":
        computed = [hybrid_sample(row) for row in rows]
    elif kind == "vulkan_tail_reference":
        computed = [vulkan_ledger_sample(row) for row in rows]
    else:
        computed = []
        for row in rows:
            out = {"index": row["index"], "runNs": ns(row, "runNs"),
                   "thermalBefore": row.get("thermalBefore"), "thermalAfter": row.get("thermalAfter")}
            if "outputReleaseNs" in row:
                out["outputReleaseNs"] = ns(row, "outputReleaseNs")
                out["roundTripAndReleaseNs"] = out["runNs"] + out["outputReleaseNs"]
                if "roundTripAndReleaseNs" in row:
                    require(ns(row, "roundTripAndReleaseNs") == out["roundTripAndReleaseNs"], "Run/release accounting differs")
            computed.append(out)
    keys = [key for key in computed[0] if key.endswith("Ns") and all(key in row for row in computed)]
    distributions = {key: stats([row[key] for row in computed]) for key in keys}
    if all("pairedDeltaPercentOfVulkanTotal" in row for row in computed):
        distributions["pairedDeltaPercentOfVulkanTotal"] = stats([row["pairedDeltaPercentOfVulkanTotal"] for row in computed], "%")
    return {"count": len(computed), "distributions": distributions, "per_sample": computed,
            "order_counts": dict(Counter(row["order"] for row in computed if row.get("order"))),
            "quantile_method": "linear interpolation, h=(n-1)*q; no trimming; warmups excluded",
            "paired_delta_convention": ("Actual complete hybrid wall minus paired complete Vulkan wall; positive is more time" if kind == "actual_fixture_full_hybrid" else
                                         "Hybrid total minus same-sample Vulkan prefix+layer2; positive is more time" if kind == "hybrid_prefix_and_layer2" else None),
            "subcomponent_rule": "hostReady/hostPack are aliases; geometry children, prefix stages and Vulkan ledger are diagnostic subcomponents and are never added to total." if kind == "actual_fixture_full_hybrid" else None,
            "total_rule": "Compute components/differences within each sample, then summarize; never sum marginal medians."}


def numeric_checks(device: dict) -> dict:
    keys = ("errors", "qnnAgainstSameInputVulkan", "qnnAgainstDsecLayer2Reference", "qnnAgainstOfficialGolden",
            "pool1AgainstDsecReference", "pool1PositionsAgainstDsecReference", "vulkanAgainstOfficialGolden", "headChecks",
            "againstSameWindowVulkan", "againstFixedReference")
    return {key: device[key] for key in keys if key in device}


def requested_counts(device: dict, host: dict, identity: dict) -> dict:
    arguments = dict(identity.get("instrumentationArgs") or {})
    arguments.update(host.get("requestedArgs") or {})
    result = {}
    for field, argument, old in (("warmupCount", "dagrNpuWarmups", "warmups"), ("sampleCount", "dagrNpuSamples", "samples")):
        if device.get(field) is not None:
            result[field] = {"value": device[field], "source": "device receipt"}
        elif argument in arguments:
            value = arguments[argument]
            result[field] = {"value": int(value) if str(value).isdigit() else None,
                             "raw_argument": value, "source": "requested instrumentation argument; omitted from device receipt"}
        elif identity.get(old) is not None:
            result[field] = {"value": identity[old], "source": "host run identity"}
        else:
            result[field] = {"value": None, "source": "not recorded; no default invented"}
    return result


def classify_status(device: dict | None, host: dict, identity: dict, note: dict, case_id: str) -> tuple[str, list]:
    if note.get("interruptedCase") == case_id:
        return "interrupted", [note.get("reason", "Host stopped this case")]
    if case_id in note.get("queuedCasesNotMeasured", []):
        return "not_attempted", ["Queue stopped before this case"]
    if not device:
        return "missing", [host.get("missingDeviceResult") or "No device-result.json"]
    if "_read_error" in device or "_read_error" in host:
        return "invalid_evidence", [device.get("_read_error") or host.get("_read_error")]
    if host.get("status") in ("compile_timeout", "instrumentation_timeout", "interrupted"):
        return host["status"], [host.get("timeoutScope") or "Host did not observe a completed invocation"]
    if host.get("timeoutSeconds"):
        phase = str(device.get("phase", ""))
        return ("compile_timeout" if "session_create" in phase else "instrumentation_timeout"), [f"Host deadline {host['timeoutSeconds']} s"]
    if device.get("status") not in ("completed", "completed_with_profile_error"):
        return device.get("status", "incomplete"), [device.get("failure") or "Device execution incomplete"]
    if host.get("completed") is not True or host.get("instrumentationPassed") is not True:
        return "host_receipt_incomplete", ["Passing completed host receipt not available"]
    for key in ("installedAppUnchanged", "installedTestApkUnchanged"):
        if identity.get(key) is False:
            return "invalid_package_identity", [key + " is false"]
    if host.get("deviceManifestSha256Matches") is False:
        return "invalid_manifest_identity", ["Collector reports manifest SHA mismatch"]
    return "completed", []


def read_case(directory: Path, identity: dict, note: dict) -> dict:
    case_id = directory.name
    device = load_json(directory / "device-result.json")
    host = load_json(directory / "status.json") or {}
    local_manifest = load_json(directory / "manifest.json") or {}
    data = device or {}
    manifest = data.get("manifest") or local_manifest
    kind = kind_of(data, manifest)
    test_class = host.get("testClass") or identity.get("testClass") or ""
    if "#validateRawCase" in test_class:
        kind = "single_numerical_validation"
    elif "#pairedFullTail" in test_class:
        kind = "actual_fixture_full_hybrid"
    hashes = load_json(directory / "input-sha256.json") or {}
    staged_model_sha = hashes.get(manifest.get("model", "model.onnx"))
    status, reasons = classify_status(device, host, identity, note, case_id)
    record = {"case_id": case_id, "source": str(directory), "device_result": str(directory / "device-result.json") if device else None,
              "collector_status": str(directory / "status.json") if host else None,
              "status": status, "device_status": data.get("status"), "collector_reported_status": host.get("status"),
              "receipt_status": status, "candidate_status": "not_evaluated",
              "model_sha256": staged_model_sha or data.get("modelSha256") or manifest.get("model_sha256"),
              "manifest_sha256": data.get("manifestSha256"),
              "output_sha256": data.get("outputSha256"),
              "phase": data.get("phase"), "failure": data.get("failure"), "reasons": reasons,
              "kind": kind, "variant": manifest.get("variant"),
              "shape": {"n": data.get("events"), "note": "Complete Vulkan event input; grouped ONNX shape is not executed"} if kind == "vulkan_tail_reference" else manifest.get("shape"),
              "staged_model_shape": manifest.get("shape"),
              "device_scope": data.get("scope") or data.get("timingScope"), "manifest_scope": manifest.get("timing_scope"),
              "boundary_accounting": data.get("boundaryAccounting"), "ledger_rule": data.get("ledgerRule"),
              "timing_ledger": data.get("timingLedger"), "first_arm": data.get("firstArm"),
              "pool_audits": data.get("poolAudits"), "generated_input_audit": data.get("generatedInputAudit"),
              "actual_fixture_input_generation": kind == "actual_fixture_full_hybrid",
              "whole_minus_prefix_scope": data.get("wholeMinusPrefixScope"),
              "excluded": manifest.get("excluded", []), "one_crossing_deployment": manifest.get("one_crossing_deployment"),
              "live_capacity_validated": manifest.get("live_capacity_validated"), "packing": data.get("packing"),
              "pack_mode": data.get("packMode") or (data.get("packing") or {}).get("packMode"),
              "execution_precision_reported": data.get("executionPrecision"), "float_io_dtype": manifest.get("float_io_dtype"),
              "input_dtypes": sorted({x["dtype"] for x in manifest.get("inputs", []) if x.get("dtype")}),
              "output_dtypes": sorted({x["dtype"] for x in manifest.get("outputs", []) if x.get("dtype")}),
              "strict": data.get("strict"), "strict_session_created": data.get("strictSessionCreated"),
              "actual_provider": data.get("actualProvider"), "qnn_options": data.get("qnnOptions"),
              "numeric_checks": numeric_checks(data), "numerical_acceptance": data.get("numericalAcceptance"),
              "requested_counts": requested_counts(data, host, identity),
              "session_create_s": data["sessionCreateNs"] / 1e9 if number(data.get("sessionCreateNs")) else None,
              "cache": {key: data.get(key) for key in ("contextCacheEnabled", "contextCacheMatched", "contextCacheHit", "contextCacheAvailable", "contextCacheBytes", "contextCacheFile")},
              "test_class": test_class,
              "app_sha256": identity.get("appSha256"), "test_apk_sha256": identity.get("testApkSha256"),
              "timing": None, "single_validation_observation": None,
              "raw_output": str(directory / "actual-output.bin") if (directory / "actual-output.bin").is_file() else None,
              "artifact_index": str(directory / "artifact-index.json") if (directory / "artifact-index.json").is_file() else None}
    record.update(resources(data, directory))
    record["thermal"]["device_gate_passed"] = data.get("thermalGatePassed")
    if status != "completed":
        return record
    try:
        for label, value in (("device", data), ("host", host), ("manifest", manifest)):
            require("_read_error" not in value, f"{label}: {value.get('_read_error')}")
        require(data.get("case_id") == case_id, "Device case_id differs from directory")
        if data.get("manifestSha256"):
            path = directory / "manifest.json"
            require(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == data["manifestSha256"], "Manifest receipt SHA256 mismatch")
        if staged_model_sha and manifest.get("model_sha256"):
            require(staged_model_sha == manifest["model_sha256"], "Manifest and staged model SHA256 disagree")
        if data.get("modelSha256"):
            require(data["modelSha256"] == record["model_sha256"], "Device and staged model SHA256 disagree")
        if kind != "vulkan_tail_reference":
            require(data.get("strict") is True and data.get("strictSessionCreated") is True
                    and data.get("actualProvider") == "QNNExecutionProvider", "Missing strict QNN session evidence")
            require(data.get("cpuFallbackEnabled") is not True, "CPU fallback was enabled")
        if kind == "actual_fixture_full_hybrid":
            validate_full_hybrid_audit(data, manifest, hashes)
        if kind == "single_numerical_validation":
            record["single_validation_observation"] = {
                "run_ms": ns(data, "runNs") / 1e6,
                "output_copy_ms": data["outputArrayCopyNs"] / 1e6 if number(data.get("outputArrayCopyNs")) else None,
                "scope": "One numerical-validation invocation; no warmup or steady-state distribution implied."}
        else:
            record["timing"] = sample_summary(data, kind)
            requested = record["requested_counts"]["sampleCount"]["value"]
            if requested is not None:
                require(record["timing"]["count"] == requested, "Requested and observed sample counts differ")
        bounds = record["thermal"]["sample_status_range"]
        record["thermal"]["timing_below_severe_confirmed"] = bounds is not None and bounds[1] < 3 and data.get("thermalGatePassed") is not False
        record["status"] = "completed_verified_receipt"
    except InvalidEvidence as error:
        record.update(status="invalid_evidence", reasons=[str(error)], timing=None, single_validation_observation=None)
    record["receipt_status"] = record["status"]
    return record


def detection_report(path: Path, records: list[dict]) -> dict:
    data = load_json(path) or {}
    matches = [r for r in records if r["receipt_status"] == "completed_verified_receipt"
               and r["kind"] in ("single_numerical_validation", "actual_fixture_full_hybrid")
               and data.get("model_sha256") and r["model_sha256"] == data["model_sha256"]
               and data.get("manifest_sha256") and r["manifest_sha256"] == data["manifest_sha256"]
               and data.get("actual_sha256") and r["output_sha256"] == data["actual_sha256"]]
    raw_matches = [r for r in matches if r["raw_output"]
                   and hashlib.sha256(Path(r["raw_output"]).read_bytes()).hexdigest() == data["actual_sha256"]]
    detections = data.get("detections") or {}
    return {"path": str(path), "case_id": data.get("case_id"), "model_sha256": data.get("model_sha256"),
            "reported_passed": data.get("passed"), "receipt_and_raw_identity_verified": bool(raw_matches),
            "status": ("passed" if data.get("passed") is True else "failed") if raw_matches else "unverified_report_identity",
            "device_receipts": [r["device_result"] for r in raw_matches], "scope": data.get("scope"),
            "limitations": data.get("limitations"), "rule": data.get("rule"), "heads": data.get("heads"),
            "detections": {key: detections.get(key) for key in ("reference_count", "actual_count", "matched", "missed", "extra", "passed")}}


def attach_candidate_quality(records: list[dict], detections: list[dict]):
    by_model = {}
    for record in records:
        if record["receipt_status"] != "completed_verified_receipt" or record["kind"] not in ("single_numerical_validation", "actual_fixture_full_hybrid"):
            continue
        errors = record["numeric_checks"].get("errors") or record["numeric_checks"].get("againstFixedReference") or {}
        # This only rejects catastrophic/nonfinite tensors. It deliberately
        # does not turn a small tensor error into detector acceptance.
        reason = None
        if errors.get("finite") is False:
            reason = "Supplied-reference tensor comparison contains nonfinite values"
        elif number(errors.get("normalizedMaxAbs")) and errors["normalizedMaxAbs"] > 1:
            reason = "Supplied-reference normalized max error exceeds 1 (reference scale); categorical rejection only, not an acceptance threshold"
        if reason and record["model_sha256"]:
            by_model.setdefault(record["model_sha256"], []).append({"source": record["device_result"], "reason": reason,
                                                                    "errors": errors})
    for detection in detections:
        if detection["status"] == "failed":
            by_model.setdefault(detection["model_sha256"], []).append({"source": detection["path"], "reason": "Identity-joined detector gate failed"})
    for record in records:
        related = [d for d in detections if d["model_sha256"] and d["model_sha256"] == record["model_sha256"]]
        record["detection_reports"] = related
        own_reports = [d for d in related if record["device_result"] in d["device_receipts"]]
        record["current_output_detection_reports"] = own_reports
        record["numerical_failure_evidence"] = []
        if record["kind"] == "vulkan_tail_reference":
            record["candidate_status"] = "not_applicable_vulkan_control"
            record["detection_reports"] = []  # Its case id is only a grouping label; it never executes that ONNX model.
        elif record["receipt_status"] != "completed_verified_receipt":
            record["candidate_status"] = "execution_not_validated"
        elif by_model.get(record["model_sha256"]):
            record["candidate_status"] = "invalid_candidate_numerics"
            record["status"] = "invalid_candidate_numerics"
            record["numerical_failure_evidence"] = by_model[record["model_sha256"]]
            # Keep the observed run distribution intact as failed-candidate cost evidence.
        elif any(d["status"] == "passed" for d in own_reports):
            record["candidate_status"] = "fixture_detection_passed_only"
        elif any(d["status"] == "passed" for d in related):
            record["candidate_status"] = "same_model_fixture_detection_passed_only"
        else:
            record["candidate_status"] = "detector_acceptance_not_established"


def summarize(root: Path) -> dict:
    round_dirs = {path.parent for path in root.rglob("run-identity.json")}
    round_dirs.update(path.parent.parent for path in root.rglob("device-result.json"))
    rounds = []
    for directory in sorted(round_dirs):
        identity = load_json(directory / "run-identity.json") or {}
        note = load_json(directory / "run-note.json") or {}
        cases = list(dict.fromkeys(identity.get("commandCases") or []))
        cases += [name for name in [note.get("interruptedCase")] + note.get("queuedCasesNotMeasured", []) if name and name not in cases]
        # Read each dedicated result exactly once; never recursively ingest the
        # collector's duplicate deviceResult object or a generated summary.
        for path in sorted(directory.glob("*/device-result.json")):
            if path.parent.name not in cases:
                cases.append(path.parent.name)
        records = [read_case(directory / case, identity, note) for case in cases]
        rounds.append({"round": directory.relative_to(root).as_posix(), "identity": identity, "run_note": note,
                       "records": records, "status_counts": dict(Counter(r["status"] for r in records))})
    rounds.sort(key=lambda value: (str(value["identity"].get("startedAt", "")), value["round"]))
    all_records = [r for info in rounds for r in info["records"]]
    detections = [detection_report(path, all_records) for path in sorted(root.rglob("detection.json"))]
    attach_candidate_quality(all_records, detections)
    for info in rounds:
        info["status_counts"] = dict(Counter(r["status"] for r in info["records"]))
    numerical_by_model = {}
    for round_info in rounds:
        for record in round_info["records"]:
            if record["kind"] in ("single_numerical_validation", "actual_fixture_full_hybrid"):
                numerical_by_model.setdefault(record["model_sha256"], []).append(record["device_result"])
    for round_info in rounds:
        for record in round_info["records"]:
            record["related_numerical_results"] = numerical_by_model.get(record["model_sha256"], []) if record["model_sha256"] and record["kind"] != "vulkan_tail_reference" else []
    reports = [str(path) for path in sorted(root.rglob("*.json"))
               if re.search(r"detect|fusion|accuracy|numerical|comparison", path.name, re.I)
               and path.name not in ("followup-summary.json",)]
    return {"schema_version": 1, "generated_utc": datetime.now(timezone.utc).isoformat(), "source_root": str(root),
            "rounds_pooled": False, "deployment_speedup_computed": False,
            "scope_rule": "Conditional tail inputs omit work in the Vulkan pipeline; their latency is not a deployment-speedup comparison.",
            "statistic_rule": "Linear quantiles of raw post-warmup samples. Form totals and paired deltas per sample before summarizing.",
            "candidate_rule": "Execution completion is not numerical acceptance. Same-model SHA numerical failures retain measured costs but invalidate the candidate. Small tensor errors alone never establish acceptance.",
            "detection_reports": detections, "numerical_and_detection_reports": reports, "rounds": rounds}


def fmt(value, precision=3):
    return "—" if value is None else f"{value:.{precision}f}"


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def pair(record: dict, key: str):
    dist = (record.get("timing") or {}).get("distributions", {}).get(key)
    return "—" if not dist else fmt(dist["median"]) + " / " + fmt(dist["p90"])


def file_link(path: str | None, label: str):
    return f"[{label}](<{Path(path).as_posix()}>)" if path else "—"


def markdown(report: dict) -> str:
    lines = ["# DAGr NPU follow-up receipts", "", report["statistic_rule"], "", report["scope_rule"],
             "", report["candidate_rule"], "",
             "No rounds, expression versions or APKs are pooled. Entries without completed, identity-checked receipts have no run distribution. Missing warmup metadata remains missing. Thermal status is an Android enum; temperatures are boundary snapshots.", ""]
    for round_info in report["rounds"]:
        records = round_info["records"]
        lines += ["## " + round_info["round"], "", "Started: " + str(round_info["identity"].get("startedAt", "not recorded")) + ".", "",
                  "| Case | Scope kind | N / K; Cin→Cout | Status | Warmup / samples | Compile or cache-load s / hit | Primary median / P90 ms | Thermal sample range |",
                  "|---|---|---|---|---|---|---|---|"]
        for record in records:
            shape = record.get("shape") or {}
            dims = f"{shape.get('n', '?')} / {shape.get('k', '?')}; {shape.get('cin', '?')}→{shape.get('cout', '?')}"
            counts = record["requested_counts"]
            warm = counts["warmupCount"]["value"]
            observed = (record.get("timing") or {}).get("count")
            key = {"hybrid_prefix_and_layer2": "hybridTotalNs", "actual_fixture_full_hybrid": "hybridWallNs",
                   "vulkan_tail_reference": "pipelineWallNs"}.get(record["kind"], "runNs")
            bounds = record["thermal"]["sample_status_range"]
            values = [file_link(record["device_result"], record["case_id"]), record["kind"], dims, record["status"],
                      f"{warm if warm is not None else '?'} / {observed if observed is not None else '—'}",
                      fmt(record["session_create_s"]) + " / " + str(record["cache"]["contextCacheHit"]), pair(record, key),
                      "–".join(map(str, bounds)) if bounds else "—"]
            lines.append("| " + " | ".join(map(cell, values)) + " |")
        for record in records:
            lines += ["", "**" + record["case_id"] + "**: " + cell(record.get("device_scope") or "Device scope not recorded.")]
            if record["manifest_scope"]:
                lines.append("Model-origin scope: " + cell(record["manifest_scope"]))
            precision = record["execution_precision_reported"] or "Execution precision omitted from receipt; retain strict/provider evidence and harness identity."
            lines.append("Precision: " + cell(precision) + " Input dtypes: " + ", ".join(record["input_dtypes"]) +
                         "; output dtypes: " + ", ".join(record["output_dtypes"]) + ".")
            if record["excluded"]:
                label = "Model-origin exclusions (actual harness scope is stated above): " if record["actual_fixture_input_generation"] else "Excluded: "
                lines.append(label + cell(", ".join(record["excluded"])) + ".")
            if record["one_crossing_deployment"] is False:
                if record["actual_fixture_input_generation"]:
                    lines.append("The model manifest describes its conditional-input origin. This fixture harness regenerates graph, image and membership inputs and audits them before timing the complete hybrid arm. Live capacity bins and joint RGB deployment remain unvalidated.")
                else:
                    lines.append("Model explicitly declares one_crossing_deployment=false; these inputs do not establish a one-crossing implementation.")
            if record["reasons"]:
                lines.append("Receipt notes: " + cell(json.dumps(record["reasons"], ensure_ascii=False)))
            lines.append("Receipt status: " + record["receipt_status"] + "; candidate status: " + record["candidate_status"] + ".")
            if record["numerical_failure_evidence"]:
                lines.append("Invalid numerical candidate; measured costs retained: " + "; ".join(file_link(e["source"], e["reason"]) for e in record["numerical_failure_evidence"]) + ".")
            if record["raw_output"] or record["numeric_checks"] or record["related_numerical_results"]:
                links = [file_link(record["device_result"], "numerical fields in receipt")]
                if record["raw_output"]:
                    links.append(file_link(record["raw_output"], "raw output"))
                links += [file_link(path, "separate numerical receipt") for path in record["related_numerical_results"] if path != record["device_result"]]
                lines.append("Numerical evidence: " + "; ".join(links) + ". Tensor checks are not detector acceptance.")
            if record["single_validation_observation"]:
                observation = record["single_validation_observation"]
                lines.append("Single validation invocation: run " + fmt(observation["run_ms"]) + " ms; output copy " + fmt(observation["output_copy_ms"]) + " ms. This is not a steady-state distribution.")
        hybrid = [r for r in records if r["kind"] == "hybrid_prefix_and_layer2"]
        if hybrid:
            lines += ["", "Hybrid columns are median / linear P90 in ms. The paired delta is formed inside each sample; positive means more time than that sample's Vulkan control. Prefix already includes its GPU/readback costs.", "",
                      "| Case | Prefix | Append coords | Pack | QNN run | Extract | Release | Vulkan layer2 | Hybrid total | Vulkan shared-prefix total | Paired delta |",
                      "|---|---|---|---|---|---|---|---|---|---|---|"]
            fields = ("prefixNs", "appendCoordinatesNs", "hostPackNs", "qnnRunNs", "outputExtractNs", "outputReleaseNs", "vulkanLayer2Ns", "hybridTotalNs", "vulkanPrefixAndLayer2Ns", "pairedDeltaNs")
            for record in hybrid:
                lines.append("| " + cell(record["case_id"]) + " | " + " | ".join(pair(record, field) for field in fields) + " |")
            for record in hybrid:
                lines.append("")
                lines.append("Pack mode for " + cell(record["case_id"]) + ": " + str(record["pack_mode"] or "not recorded") + "; input packing receipt: " + cell(json.dumps(record["packing"], ensure_ascii=False)))
        ledgers = [r for r in records if r["kind"] == "vulkan_tail_reference"]
        full_hybrids = [r for r in records if r["kind"] == "actual_fixture_full_hybrid"]
        if full_hybrids:
            lines += ["", "Actual full-fixture paired costs, median / linear P90. Both arms consume the same frozen event window and RGB features. Delta is hybrid wall minus Vulkan wall within each pair; positive means more time. No live deployment benefit is inferred.", "",
                      "| Case | First arm | Vulkan wall ms | Hybrid wall ms | Paired delta ms | Paired delta % of Vulkan |",
                      "|---|---|---|---|---|---|"]
            for record in full_hybrids:
                values = [record["case_id"], record["first_arm"], pair(record, "vulkanWallNs"), pair(record, "hybridWallNs"),
                          pair(record, "pairedDeltaNs"), pair(record, "pairedDeltaPercentOfVulkanTotal")]
                lines.append("| " + " | ".join(map(cell, values)) + " |")
            for record in full_hybrids:
                lines += ["", "Disjoint hybrid wall components for " + record["case_id"] + " (ms). Their raw same-sample sum is checked against the wall; marginal medians are not summed.", "",
                          "| Component | Median / P90 ms |", "|---|---|"]
                for key in FULL_HYBRID_COMPONENTS:
                    lines.append("| " + key + " | " + pair(record, key) + " |")
                lines += ["", "Children of geometryAndHeapPackNs; diagnostic only, already included above.", "",
                          "| Child | Median / P90 ms |", "|---|---|"]
                for key in GEOMETRY_CHILDREN + ("geometryUnassignedNs",):
                    lines.append("| " + key + " | " + pair(record, key) + " |")
                lines += ["", "Prefix stages and the control's Vulkan ledger remain in the machine-readable per-sample record. hostPackNs and hostReadyNs are aliases, not additional wall components. Geometry/input audits are linked through the device receipt."]
        if ledgers:
            lines += ["", "Vulkan ledger median / linear P90, ms. Nested image_sample children are excluded from their parent sum. GPU time is a subcomponent. Whole−prefix includes unassigned overhead and is not an exact boundary timestamp.", "",
                      "| Case | Pipeline | Prefix exclusive | Tail exclusive | Whole−prefix | Unassigned | Tail sampling | Tail pool | Layer2 | Tail GPU subcomponent |",
                      "|---|---|---|---|---|---|---|---|---|---|"]
            fields = ("pipelineWallNs", "prefixExclusiveWallNs", "tailExclusiveWallNs", "wholeMinusPrefixNs", "unattributedWallNs", "tailImageSamplingWallNs", "tailPoolWallNs", "tailLayer2WallNs", "tailGpuNs")
            for record in ledgers:
                lines.append("| " + cell(record["case_id"]) + " | " + " | ".join(pair(record, field) for field in fields) + " |")
        lines.append("")
    if report["detection_reports"]:
        lines += ["## Identity-joined detector checks", "", "These checks retain each fixture and report scope; a passing fixture does not establish live or dataset-wide acceptance.", "",
                  "| Report | Model SHA256 | Identity join | Gate | Reference / actual / matched | Max normalized head error |",
                  "|---|---|---|---|---|---|"]
        for detection in report["detection_reports"]:
            counts = detection["detections"]
            heads = detection["heads"] or {}
            errors = [h["normalized_max_abs"] for h in heads.values() if number(h.get("normalized_max_abs"))]
            values = [file_link(detection["path"], Path(detection["path"]).parent.name), detection["model_sha256"],
                      str(detection["receipt_and_raw_identity_verified"]), detection["status"],
                      " / ".join(str(counts.get(k)) for k in ("reference_count", "actual_count", "matched")),
                      fmt(max(errors)) if errors else "—"]
            lines.append("| " + " | ".join(map(cell, values)) + " |")
    if report["numerical_and_detection_reports"]:
        lines += ["## Separate numerical/detection reports", ""]
        lines += ["- " + file_link(path, Path(path).name) for path in report["numerical_and_detection_reports"]]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-md", type=Path)
    args = parser.parse_args()
    report = summarize(args.source_root)
    out_json = args.output_json or args.source_root / "followup-summary.json"
    out_md = args.output_md or args.source_root / "followup-summary.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out_md.write_text(markdown(report), encoding="utf-8")
    print(json.dumps({"json": str(out_json), "markdown": str(out_md),
                      "rounds": {r["round"]: r["status_counts"] for r in report["rounds"]}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
