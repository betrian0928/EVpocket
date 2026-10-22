"""Audit paired GPU block1-preparation receipts without accessing the device."""
from __future__ import annotations

import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "docs/experiments/assets/2026-09-08-gpu-prepare-study"
ROUNDS = ("foreground-retry-v1", "foreground-candidate-first")
CHILDREN = {f"image_sample{k}_{part}" for k in (2, 3, 4) for part in ("alloc", "sample")}
METRICS = ("callerWallNs", "callerCpuNs", "pipelineWallNs", "gpuNs")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(values):
    values = list(values)
    return {"count": len(values), "meanMs": statistics.mean(values) / 1e6,
            "medianMs": statistics.median(values) / 1e6,
            "minMs": min(values) / 1e6, "maxMs": max(values) / 1e6}


def compact_comparison(rows, metric):
    comparison = compared(rows, metric)
    return {"baselineMeanMs": comparison["baseline"]["meanMs"],
            "candidateMeanMs": comparison["candidate"]["meanMs"],
            "pairedMeanSavingMs": comparison["pairedSaving"]["meanMs"],
            "pairedMedianSavingMs": comparison["pairedSaving"]["medianMs"]}


def compared(rows, metric):
    baseline = [r["baseline"][metric] for r in rows]
    candidate = [r["candidate"][metric] for r in rows]
    delta = [b - c for b, c in zip(baseline, candidate)]
    return {"baseline": stats(baseline), "candidate": stats(candidate),
            "pairedSaving": stats(delta), "candidateFasterPairs": sum(x > 0 for x in delta),
            "equalPairs": sum(x == 0 for x in delta),
            "meanSavingPercentOfBaselineMean": 100 * statistics.mean(delta) / statistics.mean(baseline)}


def stage_map(arm):
    result = defaultdict(lambda: defaultdict(int))
    for stage in arm["stages"]:
        if stage["stage"] not in CHILDREN:
            for metric in ("wallNs", "gpuNs", "prepareNs", "dispatchWallNs", "readbackNs"):
                result[stage["stage"]][metric] += stage[metric]
    return dict(result)


def summarize(rows):
    result = {metric: compared(rows, metric) for metric in METRICS}
    result["byPairOrder"] = {order: {metric: compared([r for r in rows if r["order"] == order], metric)
                                      for metric in METRICS}
                               for order in ("baseline,candidate", "candidate,baseline")}
    stages = sorted(stage_map(rows[0]["baseline"]))
    result["exclusiveStages"] = {}
    for name in stages:
        stage_rows = [{arm: stage_map(row[arm])[name] for arm in ("baseline", "candidate")} for row in rows]
        result["exclusiveStages"][name] = {metric: compact_comparison(stage_rows, metric)
                                           for metric in ("wallNs", "gpuNs", "prepareNs", "dispatchWallNs", "readbackNs")
                                           if metric == "wallNs" or any(r["baseline"][metric] or r["candidate"][metric] for r in stage_rows)}
    result["closure"] = {name: {arm: stats(row[arm][name] for row in rows)
                                for arm in ("baseline", "candidate")}
                          for name in ("exclusiveStageSumNs", "pipelineUnattributedNs", "callerOutsidePipelineNs")}
    return result


def write_report(output):
    first, second = (output["rounds"][name]["stats"] for name in ROUNDS)
    text = ["# GPU block1 图像准备：前台成对真机结果（2026-09-08）", "",
            "候选保持默认关闭。这一版正确性审计通过，但在同一 70,773 事件窗口的两轮前台回放中，没有兑现稳定的大幅总延迟收益。CPU 准备仅平均减少约 0.74 ms，block1 GPU 命令增加约 0.50 ms；两轮总 caller wall 的配对平均收益分别为 0.873 ms 和 0.072 ms，配对中位数一正一负。", "",
            "证据：[baseline-first 成功轮](assets/2026-09-08-gpu-prepare-study/foreground-retry-v1/device-result.json)、[candidate-first 成功轮](assets/2026-09-08-gpu-prepare-study/foreground-candidate-first/device-result.json)、[精简逐对分析 JSON](assets/2026-09-08-gpu-prepare-study/paired-analysis.json)。[本地分析脚本](../../tools/analyze_dagr_gpu_prepare_results.py)只读取封存结果，不访问手机。", "",
            "每轮 8 个 warmup pairs 后测 20 pairs，pair 内执行同一输入，pair 顺序交替 AB/BA；第二轮反转首臂。A=原 CPU prepare，B=CPU 原 taps/guard + GPU 采样/19 通道 pack，新增 GPU dispatch 放入原 block1 command buffer。接受的 static channels、layer2 mode6、deep128 相同；`poolOutputRegions=false`、`reuseHostScratch=false`。调用线程是 instrumentation 线程，专用 debug Activity 保持前台；不含 RGB 推理、相机或事件队列耗时。", "",
            "两轮各 82 个记录的前台状态（初末及每个 measured arm 前后）均为 importance=100、resumed=true、interactive=true、epoch=1、thermal=2；audit/warmup 的前后状态亦由测试强制检查。仅靠 thermal=2 不能保证 CPU 频率、调度或 JIT 状态相同，两轮原方案均值从 75.561 ms 变化到 61.926 ms，不能跨轮拿绝对值相减。", "",
            "所有下表收益为 **原方案 − 候选**，正数代表更快，单位 ms。配对中位数先逐对相减再取中位数。", "",
            "| 轮次 / 指标 | 原方案均值 / 中位 | 候选均值 / 中位 | 配对收益均值 / 中位 | 候选较快 |", "|---|---:|---:|---:|---:|"]
    for label, summary in (("baseline-first", first), ("candidate-first", second)):
        for metric, label_metric in (("callerWallNs", "caller wall"), ("callerCpuNs", "caller CPU"), ("gpuNs", "GPU")):
            s = summary[metric]
            text.append(f"| {label} / {label_metric} | {s['baseline']['meanMs']:.3f} / {s['baseline']['medianMs']:.3f} | {s['candidate']['meanMs']:.3f} / {s['candidate']['medianMs']:.3f} | {s['pairedSaving']['meanMs']:+.3f} / {s['pairedSaving']['medianMs']:+.3f} | {s['candidateFasterPairs']}/20 |")
    pooled = output["pooledDescriptive"]["callerWallNs"]
    text += ["", f"合并仅作描述：40 对平均收益 {pooled['pairedSaving']['meanMs']:.3f} ms（{pooled['meanSavingPercentOfBaselineMean']:.2f}%），配对中位 {pooled['pairedSaving']['medianMs']:.3f} ms，21/40 对更快，范围 −11.348 到 +18.847 ms。不是多序列或真实传感器流的总体估计。第二轮单臂中位数 63.644→59.160 ms 看似省 4.485 ms，但其配对中位收益实际为 −0.822 ms；不能把两个中位数相减作为本实验结论。", "",
             "| 轮次 | Pair 内顺序 | caller wall 配对均值 / 中位 | caller CPU 配对均值 / 中位 | GPU 配对均值 / 中位 | wall 较快 |", "|---|---|---:|---:|---:|---:|"]
    for label, summary in (("baseline-first", first), ("candidate-first", second)):
        for order, order_label in (("baseline,candidate", "AB"), ("candidate,baseline", "BA")):
            s = summary["byPairOrder"][order]
            values = [f"{s[m]['pairedSaving']['meanMs']:+.3f} / {s[m]['pairedSaving']['medianMs']:+.3f}" for m in ("callerWallNs", "callerCpuNs", "gpuNs")]
            text.append(f"| {label} | {order_label} | " + " | ".join(values) + f" | {s['callerWallNs']['candidateFasterPairs']}/10 |")
    text += ["", "AB/BA 分层中 wall 的收益方向不稳定；GPU 在全部 40 对中变慢。现有数据支持很小的 CPU 准备收益和确定存在的 GPU 增量，不能支持稳定的数毫秒总加速。", "",
             "下面只使用本次 70,773 节点窗口的分项，不把其它节点数回放的 7–9 ms 毛成本外推到本次。`block1_native_prepare` 是 host phase wall，并非分项线程 CPU 时间；它包含输入校验、整数坐标准备以及原 CPU sample/transpose/pack 或候选 taps/guard，没有更细的函数计时。候选侧仍执行 finite/domain 检查、整数坐标转换、原 taps 生成、feature/4-tap 指数边界检查及 JNI 数组访问，因而移走采样并不等于移走整个原阶段。无法从回执分别认定 taps、guard、JNI 各占多少。", "",
             "| 分项（均值） | baseline-first 原→候选 | 收益 | candidate-first 原→候选 | 收益 |", "|---|---:|---:|---:|---:|"]
    parts = (("CPU block1_native_prepare", "block1_native_prepare", "wallNs"),
             ("整个 block1 wall", "block1", "wallNs"),
             ("block1 native prepare（子项）", "block1", "prepareNs"),
             ("block1 dispatch wall（子项）", "block1", "dispatchWallNs"),
             ("block1 readback/finite（子项）", "block1", "readbackNs"),
             ("block1 GPU 命令（子项）", "block1", "gpuNs"))
    for label, name, metric in parts:
        a, b = (s["exclusiveStages"][name][metric] for s in (first, second))
        text.append(f"| {label} | {a['baselineMeanMs']:.3f}→{a['candidateMeanMs']:.3f} | {a['pairedMeanSavingMs']:+.3f} | {b['baselineMeanMs']:.3f}→{b['candidateMeanMs']:.3f} | {b['pairedMeanSavingMs']:+.3f} |")
    text += ["", "CPU 准备保留了原阶段约 89–91% 的均值耗时。原 `[N,19]` 上传被 feature/taps/position/polarity 上传替代，native prepare 平均仅省 0.057/0.071 ms；当前回执报告候选逻辑输入 4,503,024 bytes，不代表物理总带宽。新增 sampler 与 barrier 在整个 block1 GPU 时间差中体现为 +0.488/+0.503 ms，没有独立 sampler timestamp，不能把差值当成其纯核耗时。其 dispatch wall 同时增加 0.379/0.396 ms。", "",
             "第一轮 block1 readback 子项平均恰好少 0.475 ms，第二轮仅少 0.005 ms。该子项在 resident 路径含 invalidate 和原 finite 检查，并不代表把 block1 全张量拷回 Java；不能把第一轮的变化归为稳定的复制优化。CPU prepare 与整个 block1 wall 两个互斥阶段合计平均省 0.973/0.463 ms，其余阶段和外围开销把总收益降至 0.873/0.072 ms。后段原算法相同，其变化在当前测量下不能单独作因果归因。", "",
             "逐样本账本全部闭合：80 个 arms 的 GPU 总值等于独立 native stage GPU 之和；每个 image parent ≥ `_alloc` + `_sample`；所有 40 个 pair 的 caller wall 差值等于各互斥 phase 差值、pipeline 未分项残差及 caller 外围残差的精确整数纳秒和。JSON 保存每 arm 残差与每 pair 差值。", "",
             "计时求和规则：`image_sample2/3/4` 包含 `_alloc`/`_sample`，保留父项，子项不再加；`head*_batch` 后的 stem/cls/reg/pred 行是 fence 后 CPU 偏置/校验，应另计。`phase.wall` 在 readTimings 和记账之前结束；pipeline 残差不是人为置零。mode setters 在 pipeline clock 之前，但包含在 caller wall 内。native prepare/dispatch/readback/GPU 都是 phase 子项，不能再加到阶段 wall；caller CPU 仅此线程实际 CPU 时间，不能与 GPU 相加还原 wall。", "",
             "| 轮次 / arm | pipeline 未分项均值 / 范围 | caller 外围均值 / 范围 |", "|---|---:|---:|"]
    for label, summary in (("baseline-first", first), ("candidate-first", second)):
        for arm in ("baseline", "candidate"):
            a, b = (summary["closure"][key][arm] for key in ("pipelineUnattributedNs", "callerOutsidePipelineNs"))
            text.append(f"| {label} / {arm} | {a['meanMs']:.3f} / {a['minMs']:.3f}–{a['maxMs']:.3f} | {b['meanMs']:.3f} / {b['minMs']:.3f}–{b['maxMs']:.3f} |")
    text += ["", "全部互斥阶段的平均 wall 收益如下。重复四次的 `relative_coordinates` 在每 arm 内求和后再做配对；均值可相加，配对中位数不能相加。", "",
             "| 阶段 | baseline-first | candidate-first |", "|---|---:|---:|"]
    for name in first["exclusiveStages"]:
        text.append(f"| {name} | {first['exclusiveStages'][name]['wallNs']['pairedMeanSavingMs']:+.3f} | {second['exclusiveStages'][name]['wallNs']['pairedMeanSavingMs']:+.3f} |")
    text += ["", "正确性覆盖：", "",
             "- 每轮 untimed 审计依次 N=1、31、70773、257、1，覆盖输入规模增减及缓冲扩容后的复用。GPU 生成 `[N,19]` 与原 CPU 打包逐 float word 一致，所有观察到的阶段特征与最终 heads 逐位一致。原 block1 邻居槽及 counts 全量逐项比较，70,773 节点时比较 2,264,736 个 raw edge words 和 70,773 个 counts；后续边与簇 counts 也一致。pooled positions 使用既有归一化最大误差 ≤1e−4 门，未声称逐位相同。", 
             "- 每轮 20 个 timed pairs 最终 heads 全部逐位一致。40 次运行的 240 个头输出数组与 timing lists 做 identity 去别名检查；每轮 GPU sampler 真实调用 20 次，共处理 1,415,460 个节点，未靠 fallback 冒充 GPU 成功。", 
             "- signed-zero 坐标保持原 bits；subnormal feature 触发原 CPU fallback 并保持 heads 一致。[独立 helper 测试](assets/2026-09-08-gpu-prepare-study/tap-guards/instrumentation.txt)覆盖 N=0/1/31/257/8193 坐标、subnormal/大值 guard、空输入 buffer alias 拒绝，测试通过。", 
             "- 这证明本窗口与小尺寸探针上的候选等价；不是全开发序列、真实事件流、RGB 推理或检测后处理的全量验收。没有修改图的规则、邻居截断顺序、池化归属、权重或 BN；也没有把现有更新方式改为批量重定义。", "",
             "首次 [foreground-first](assets/2026-09-08-gpu-prepare-study/foreground-first/device-result.json) 在任何 audit/warmup 推理前发生 resumed=true→false、epoch=1→2，前台断言正确停止，未产生性能样本。相同 APK 原样重试的以上两轮通过。代码中 epoch2 对应 Activity.onPause；ActivityScenario 关闭发生在 study 退出后，collector 结束清理也发生在 instrumentation 返回后，因此不是这些关闭动作提前暂停。现存失败回执没有生命周期 logcat，无法确定触发源；该失败保留，不归为候选算子/正确性失败，不混入计时。", "",
             f"两轮 app SHA256 `{output['identities']['appSha256']}`，test SHA256 `{output['identities']['testSha256']}`，对应封存 v3 构建。分析仅生成本报告与 JSON，没有改 APK、生产默认开关、原始回执或操作手机。"]
    (ROOT / "docs/experiments/2026-09-08-gpu-block1-prepare-results.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def main():
    all_rows, rounds, checks = [], {}, []
    signatures = set()
    for name in ROUNDS:
        path = BASE / name / "device-result.json"
        doc = read(path)
        receipt = read(path.with_name("receipt.json"))
        assert receipt["passed"] and doc["status"] == "completed"
        assert doc["foregroundHarness"] and not doc["diagnosticOnly"]
        assert doc["sampleCount"] == len(doc["samples"]) == 20 and doc["warmupCount"] == 8
        assert doc["allPairedHeadsBitExact"] and doc["thermalGatePassed"]
        assert doc["bufferedOutputArraysIndependent"] and doc["bufferedTimingListsIndependent"]
        assert doc["outputArrayIdentitiesChecked"] == 240
        assert doc["gpuSamplerCalls"] == 20 and doc["gpuSamplerNodes"] == 20 * 70773
        assert [a["nodes"] for a in doc["audits"]] == [1, 31, 70773, 257, 1]
        assert all(a[key] for a in doc["audits"] for key in (
            "packedInputBitsMatch", "allStagesAndHeadsMatch", "block1RawSlotsAndCountsMatch"))
        signature = tuple(receipt["build"]["artifacts"][arm]["sha256"] for arm in ("app", "test"))
        for arm, sha in zip(("app", "test"), signature):
            assert (path.parent / f"sha-{arm}.txt").read_text(encoding="utf-8").split()[0] == sha
        assert "OK (1 test)" in path.with_name("instrumentation.txt").read_text(encoding="utf-8")
        signatures.add(signature)
        epoch = doc["foregroundBefore"]["lifecycleEpoch"]
        states = [doc["foregroundBefore"], doc["foregroundAfter"]]
        rows = doc["samples"]
        for i, row in enumerate(rows):
            assert row["index"] == i
            expected_first = doc["firstArm"] if i % 2 == 0 else ("candidate" if doc["firstArm"] == "baseline" else "baseline")
            assert row["order"].split(",")[0] == expected_first
            maps = {}
            for arm_name in ("baseline", "candidate"):
                arm = row[arm_name]
                states.extend((arm["foregroundBefore"], arm["foregroundAfter"]))
                assert 0 <= arm["thermalBefore"] < 3 and 0 <= arm["thermalAfter"] < 3
                mapped = maps[arm_name] = stage_map(arm)
                total = sum(s["wallNs"] for s in mapped.values())
                arm["exclusiveStageSumNs"] = total
                arm["pipelineUnattributedNs"] = arm["pipelineWallNs"] - total
                arm["callerOutsidePipelineNs"] = arm["callerWallNs"] - arm["pipelineWallNs"]
                assert arm["pipelineUnattributedNs"] >= 0 and arm["callerOutsidePipelineNs"] >= 0
                assert arm["gpuNs"] == sum(s["gpuNs"] for s in arm["stages"])
                assert all(0 <= stage["gpuNs"] <= stage["wallNs"] for stage in arm["stages"])
                image_residuals = {}
                for k in (2, 3, 4):
                    get = lambda suffix: next(s["wallNs"] for s in arm["stages"] if s["stage"] == f"image_sample{k}{suffix}")
                    image_residuals[str(k)] = get("") - get("_alloc") - get("_sample")
                    assert image_residuals[str(k)] >= 0
                checks.append({"round": name, "pairIndex": i, "arm": arm_name,
                               "exclusiveStageSumNs": total, "pipelineUnattributedNs": arm["pipelineUnattributedNs"],
                               "callerOutsidePipelineNs": arm["callerOutsidePipelineNs"],
                               "imageParentMinusChildrenNs": image_residuals,
                               "gpuSumResidualNs": arm["gpuNs"] - sum(s["gpuNs"] for s in arm["stages"])})
            assert maps["baseline"].keys() == maps["candidate"].keys()
            stage_delta = sum(maps["baseline"][s]["wallNs"] - maps["candidate"][s]["wallNs"] for s in maps["baseline"])
            reconstructed = stage_delta + sum(row["baseline"][key] - row["candidate"][key]
                                                for key in ("pipelineUnattributedNs", "callerOutsidePipelineNs"))
            assert reconstructed == row["baseline"]["callerWallNs"] - row["candidate"]["callerWallNs"]
        assert all(s["processImportance"] == 100 and s["activityResumed"] and s["interactive"]
                   and s["lifecycleEpoch"] == epoch and 0 <= s["thermalStatus"] < 3 for s in states)
        rounds[name] = {"source": str(path.relative_to(ROOT)).replace("\\", "/"),
                        "sha256": digest(path), "firstArm": doc["firstArm"],
                        "recordedForegroundStates": len(states),
                        "thermalValues": sorted({s["thermalStatus"] for s in states}),
                        "stats": summarize(rows)}
        all_rows.extend(rows)
    assert len(signatures) == 1
    assert read(BASE / "tap-guards/receipt.json")["passed"]
    assert "OK (1 test)" in (BASE / "tap-guards/instrumentation.txt").read_text(encoding="utf-8")
    excluded_path = BASE / "foreground-first/device-result.json"
    excluded = read(excluded_path)
    assert excluded["status"] == "failed" and "samples" not in excluded
    output = {"schema_version": 1, "createdDate": "2026-09-08",
              "method": "Exact integer-nanosecond receipt ledger; savings are baseline minus candidate; medians are medians of paired differences.",
              "scope": "Two same-device foreground instrumentation rounds, 8 warmup pairs then 20 measured pairs each, one repeated DSEC window N=70773. No population inference or sensor/RGB total-latency claim.",
              "identities": dict(zip(("appSha256", "testSha256"), next(iter(signatures)))),
              "nestedRowsExcludedFromWallSum": sorted(CHILDREN),
              "ledgerDefinitions": {
                  "pipelineUnattributedNs": "pipelineWallNs minus exclusive phase walls: includes phase timing-read/logging, surrounding Kotlin control, result creation; is measured positive residual, not zero-forced.",
                  "callerOutsidePipelineNs": "callerWallNs minus pipelineWallNs: includes per-call checks/mode setters before the pipeline clock, rgb wrapper and return path.",
                  "gpuNs": "Sum of existing Vulkan command timestamp intervals; nested in caller wall; CPU is caller-thread CPU only and cannot be added to GPU as a wall decomposition.",
                  "image_sampleN": "Parent includes _alloc and _sample child rows. Parent is retained, children excluded once.",
                  "head_batch": "Subsequent stem/cls/reg/pred wall rows are CPU postprocessing after the batch fence, not duplicate GPU dispatches; all retained."},
              "rounds": rounds, "pooledDescriptive": summarize(all_rows),
              "checks": {"arms": len(checks), "pairs": len(all_rows), "allIntegerNsLedgersClosed": True,
                         "allGpuSumsExact": True, "allImageParentChildResidualsNonnegative": True,
                         "allForegroundStatesPassed": True,
                         "pairRows": [{"round": name, "index": r["index"], "order": r["order"],
                                       **{m.replace("Ns", "SavingNs"): r["baseline"][m] - r["candidate"][m] for m in METRICS}}
                                      for name in ROUNDS for r in read(BASE / name / "device-result.json")["samples"]],
                         "perArmClosure": checks},
              "excludedAttempt": {"source": str(excluded_path.relative_to(ROOT)).replace("\\", "/"),
                                  "sha256": digest(excluded_path), "reason": excluded["failure"],
                                  "timedSamples": 0, "sourceUnchanged": True}}
    destination = BASE / "paired-analysis.json"
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(output)
    print(json.dumps({"output": str(destination.relative_to(ROOT)),
                      "rounds": {name: {metric: {"baselineMedianMs": s[metric]["baseline"]["medianMs"],
                                                "candidateMedianMs": s[metric]["candidate"]["medianMs"],
                                                "saving": s[metric]["pairedSaving"],
                                                "wins": s[metric]["candidateFasterPairs"]}
                                        for metric in METRICS}
                                 for name, s in [(n, rounds[n]["stats"]) for n in ROUNDS]}}, indent=2))


if __name__ == "__main__":
    main()
