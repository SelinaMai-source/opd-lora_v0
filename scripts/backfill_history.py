"""Migrate the private history document using same-run evaluation evidence."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import string
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from core.continual_metrics import continual_metrics

EXPECTED_HASH = "c3daa9866d42c6454a50de663b03aa8582e6cffc4de3bbb07a9bcdbf53a43779"
EXPECTED_COUNTS = [8, 38, 48, 45, 44, 64, 94, 22]
OLD_KEYS = (
    "seen_avg_score", "seen_avg_task_aware_score", "forgetting", "task_aware_forgetting",
    "token_f1_mean", "rouge_l_mean", "bleu_mean", "lcs_overlap_mean", "current_score",
    "current_task_aware_score", "task_aware_score_mean",
)
NEW_NAMES = ("Historical Accuracy↑", "Learning Accuracy↑", "BWT↑")
NEW_KEYS = ("historical_accuracy", "learning_accuracy", "bwt")
ROOT = Path(__file__).resolve().parents[1]
ALIASES = {
    "v0_lora_sft": ("v0_sft", "v0_sequential"),
    "lcia": ("v2pre_lcia",),
    "v3_opsd_ablation": ("v3_rand_ce", "v3_proto_ce", "v3_rand_opsd", "v3_proto_opsd", "v3_ablation"),
    "v3_transfer_control": ("v3_rand_opsd", "v3_proto_opsd", "v3_transfer"),
    "citb_replay": ("v2pre_citb_replay", "v2pre_citb_replay10"),
    "citb_agem": ("v2pre_citb_agem", "v2pre_citb_agem10"),
    "citb_adaptercl": ("v2pre_citb_adaptercl", "v2pre_citb_adaptercl200"),
    "v3_proto_replay_coverage_opsd": ("v3_proto_coverage",),
}
TABLE_INTRO = """## 14 指标更新状态（incomplete）

原历史数据的 11 项数值逐字保留。新增指标使用同一运行、同一评测视图的未舍入 strict accuracy。每个结果行的来源与缺失原因记录于同目录的 `history_row_map.csv` 和 `history_row_map.json`。`NA（证据待补）` 表示同轨迹、同评分协议的记录不足，`N/A（非顺序训练）` 表示指标不适用。旧文的相对排序保留在所属分节，带核验标注的机制或显著性解释仍待验证。

"""
FORMULAS = r"""
## Historical Accuracy↑、Learning Accuracy↑ 与 BWT↑

沿用段下标 $0,ldots,T$，任务数 $M=T+1$，原文的 $N$ 仍表示评估样本总数。令 $a_i^{(t)}$ 为第 $t$ 阶段结束时任务 $i$ 的 strict accuracy。所有项来自同一训练轨迹及同一评测视图。

$$
\mathrm{Historical\ Accuracy}_T=\frac{1}{T}\sum_{i=0}^{T-1}a_i^{(T)}
=\frac{(T+1)\,\mathrm{SeenAvgAcc}_T-\mathrm{CurrentAcc}_T}{T},\quad T>0.
$$

$$
\mathrm{Learning\ Accuracy}_T=\frac{1}{T+1}\sum_{i=0}^{T}a_i^{(i)}.
$$

$$
\mathrm{BWT}_T=\frac{1}{T}\sum_{i=0}^{T-1}\left(a_i^{(T)}-a_i^{(i)}\right),\quad T>0.
$$

上述指标按任务等权宏平均。前两项取值 $[0,1]$，BWT 取值 $[-1,1]$，可为负且越高越好。历史准确率需要最后阶段任务分数，学习准确率需要每个阶段的当前任务分数，BWT 同时需要历史任务的末点和学习时分数。BWT 采用 GEM 的定义（Lopez-Paz and Ranzato, 2017, Eq. 3）。有峰值截断的 Forgetting 使用不同参照时点。$T=0$ 时 Historical Accuracy 和 BWT 为 N/A，Learning Accuracy 为当前任务分数，原有 Forgetting 的 0 约定保留。eval-only 和 joint training 的 Learning Accuracy 与 BWT 为 N/A，基于最终任务子集的 Historical Accuracy 只作静态得分。

每个 seed 独立计算，再对固定且完整的 seed 集合求均值及样本标准差（$n-1$）。公式共享输入，因此 14 项指标并非独立证据。历史 BLEU/ROUGE-L 可能使用不同后端，逐运行后端以可核实记录为准。

参考来源 [Gradient Episodic Memory for Continual Learning](https://arxiv.org/abs/1706.08840)。

"""


def cells(line):
    # Split only unescaped structural pipes. Preserve the original backslashes,
    # br tags, whitespace and numeric formatting in every legacy cell.
    indices = [0]
    escaped = False
    for index, char in enumerate(line):
        if char == "|" and not escaped:
            indices.append(index + 1)
        escaped = char == "\\" and not escaped
    return [line[start:end - 1] for start, end in zip(indices[1:], indices[2:])]


def unescape(value):
    return re.sub(r"<br\s*/?>", " ", re.sub(r"\\([" + re.escape(string.punctuation) + r"])", r"\1", value), flags=re.I).strip()


def number(cell):
    value = unescape(cell).replace("*", "").replace("−", "-")
    return float(value) if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", value) else None


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@dataclass
class Evaluation:
    run: str
    rows: dict
    tasks: dict
    sources: list
    start: str = ""
    config: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    @property
    def final(self):
        return self.rows[max(self.rows)]

    @property
    def stream(self):
        return "instrdialogpp" if "instrdialogpp" in self.run else "instrdialog"

    @property
    def seed(self):
        cfg_seed = self.config.get("seed")
        match = re.search(r"seed(\d+)", self.run)
        return cfg_seed if isinstance(cfg_seed, int) else int(match[1]) if match else None

    @property
    def view(self):
        fingerprint = digest([self.run, [[sid, self.rows[sid]] for sid in sorted(self.rows)]])
        return f"{self.run}:{fingerprint[:16]}"


def log_evaluations(root):
    for path in sorted(root.glob("**/*.log")):
        relative = str(path.relative_to(root))
        if not relative.startswith(("logs/", "results/logs/")):
            continue
        active = None
        pending_stage = None
        for line in path.read_text(errors="replace").splitlines():
            header = re.match(r"\[([^\]]+)\] Run ID: (\S+)", line)
            if header:
                if active and active.rows:
                    yield active
                active = Evaluation(header[2], {}, {}, [relative], start=header[1])
                pending_stage = None
                continue
            if not active:
                continue
            stage = re.search(r"=== Segment (\d+): (.+?) ===", line)
            if stage:
                pending_stage = int(stage[1])
                active.tasks[pending_stage] = stage[2]
            if "Eval metrics: {" in line and pending_stage is not None:
                try:
                    values, _ = json.JSONDecoder().raw_decode(line.split("Eval metrics: ", 1)[1])
                except ValueError:
                    continue
                # A restarted or duplicate stage in one apparent attempt is
                # ambiguous. A separate Run ID line establishes a new attempt.
                if pending_stage in active.rows:
                    active = None
                    continue
                active.rows[pending_stage] = values
                pending_stage = None
        if active and active.rows:
            yield active


def snapshot_evaluations(root):
    for config in sorted((root / "results/runs").rglob("config_snapshot.yaml")):
        folder = config.parent
        staged = sorted(folder.glob("segment_*/eval_metrics.json"))
        if not staged:
            continue
        meta = folder / "run_manifest.json"
        metrics_log = folder / "metrics.jsonl"
        rows = {int(path.parent.name.rsplit("_", 1)[1]): json.loads(path.read_text()) for path in staged}
        tasks = {}
        if metrics_log.is_file():
            for line in metrics_log.read_text().splitlines():
                row = json.loads(line)
                tasks[row["segment_id"]] = row.get("segment_name")
        yield Evaluation(
            folder.name, rows, tasks, [str(path.relative_to(root)) for path in [config, *staged]],
            config=yaml.safe_load(config.read_text()),
            metadata=json.loads(meta.read_text()) if meta.is_file() else {},
        )


def index(root):
    indexed = {}
    for candidate in list(snapshot_evaluations(root)) + list(log_evaluations(root)):
        existing = indexed.get(candidate.view)
        if existing:
            existing.sources.extend(s for s in candidate.sources if s not in existing.sources)
            existing.tasks.update(candidate.tasks)
            existing.start = existing.start or candidate.start
        else:
            indexed[candidate.view] = candidate
    return list(indexed.values())


def eligible(candidate, name, content, stream, table, observed):
    stem = re.sub(r"^\d{8}_\d{6}_", "", candidate.run)
    options = ALIASES.get(name, (f"v2pre_{name}",) if name.startswith("citb_") else (name,))
    if not any(stem.startswith(option + "_") for option in options):
        return False
    if name == "v1_seg_opsd" and "seg_opsd_replay" in stem:
        return False
    if name == "v3_proto_opsd" and not stem.startswith("v3_proto_opsd_instrdialog"):
        return False
    if candidate.stream != stream or "smoke" in stem:
        return False
    # Formatted re-evaluation is a different evaluation view, even when a
    # scalar happens to coincide with the earlier strict scorer.
    if table == 4 and name.startswith("v1_"):
        norm = candidate.config.get("eval_normalization", {}).get("format_normalize")
        if "fmtnorm" not in stem and norm is not True:
            return False
    if table <= 3 and "fmtnorm" in stem:
        return False
    seeds = set(int(s) for s in re.findall(r"\bseed\s*(\d+)", content, flags=re.I))
    if len(seeds) == 1 and candidate.seed is not None and candidate.seed not in seeds:
        return False
    if "rerun2" in content.lower() and "rerun2" not in stem:
        return False
    rerun = "rerun" in content.lower() or "重跑" in content
    if name.startswith("v1_") and rerun and "rerun" not in stem and seeds != {789}:
        return False
    k = re.search(r"\bK\s*=\s*(25|50|75)\b", content)
    rk = re.search(r"(?:^|_)k(25|50|75)(?:_|$)", stem)
    if k and rk and k[1] != rk[1]:
        return False
    expected = 38 if stream == "instrdialogpp" else 19
    if candidate.final.get("num_seen_segments") != expected:
        return False
    final = {**candidate.final.get("extra", {}), **candidate.final}
    evidence_count = sum(value is not None for value in observed)
    return evidence_count >= 10 and all(
        value is None or isinstance(final.get(key), (float, int)) and
        (f"{final[key]:.3f}" == f"{value:.3f}" or abs(final[key] - value) <= 0.00050000001)
        for key, value in zip(OLD_KEYS, observed)
    )


def measure(candidate, sequential):
    strict = candidate.final["extra"]["per_segment_accuracy"]
    scores = {int(row["segment_id"]): float(row["accuracy"]) for row in strict}
    order = list(scores)
    metrics = {**candidate.final.get("extra", {}), **candidate.final}
    if len(order) != metrics["num_seen_segments"] or not math.isclose(
        sum(scores.values()) / len(order), metrics["seen_avg_score"], abs_tol=1e-12,
    ):
        raise ValueError("Final scores do not reconstruct the recorded macro accuracy")
    diagonal = {}
    for sid, stage in candidate.rows.items():
        extra = stage.get("extra", {}).get("per_segment_accuracy", [])
        known = [r["accuracy"] for r in extra if r["segment_id"] == sid]
        present = [r["segment_id"] for r in extra]
        if len(known) == 1 and present == order[:len(present)] and present[-1] == sid and math.isclose(
            known[0], stage["current_score"], abs_tol=1e-12,
        ):
            diagonal[sid] = float(known[0])
    return continual_metrics(scores, diagonal, order, sequential=sequential), order, scores, diagonal


def render_row(candidate, source_id, *, nonseq, mixed, computed):
    values = dict.fromkeys(NEW_KEYS)
    statuses = dict.fromkeys(NEW_KEYS, "unresolved")
    reasons = dict.fromkeys(NEW_KEYS, "Same-run and same-evaluation original evidence has not been identified.")
    evidence = {}
    if candidate and not mixed:
        if candidate.view not in computed:
            computed[candidate.view] = measure(candidate, not nonseq)
        values, order, final_scores, diagonal = computed[candidate.view]
        evidence = {
            "training_run_id": candidate.run, "attempt_id": candidate.start or candidate.metadata.get("start_time"),
            "evaluation_view_id": candidate.view, "verified_seed": candidate.seed,
            "source_git_sha": candidate.metadata.get("git_commit_sha") or None,
            "dataset_sha256": candidate.metadata.get("dataset_sha256") or None,
            "task_ids": order, "task_order": [candidate.tasks.get(sid) for sid in order],
            "source_files": candidate.sources, "endpoint_fields": "extra.per_segment_accuracy",
            "diagonal_fields": "current_score cross-checked with extra.per_segment_accuracy",
            "initialization": candidate.config.get("model", {}).get("init_adapter_path") and
                              Path(candidate.config["model"]["init_adapter_path"]).name,
            "config_snapshot_sha256": candidate.config and digest(candidate.config) or None,
            "format_normalize": candidate.config.get("eval_normalization", {}).get("format_normalize"),
            "generation_settings": candidate.config.get("model", {}).get("gen_max_new_tokens"),
            "replay": {key: candidate.config.get("replay", {}).get(key) for key in
                       ("strategy", "monitor", "buffer_k", "replay_ratio", "neighbor_ratio", "forgotten_ratio")},
            "backend": "unverified", "final_task_scores": final_scores, "learning_diagonal": diagonal,
        }
        for key, val in values.items():
            if val is not None:
                statuses[key] = "original_log"
                reasons[key] = "Computed within a single evaluation view."
            else:
                reasons[key] = "The original evaluation view has an incomplete learning diagonal."
    if mixed:
        reasons = dict.fromkeys(NEW_KEYS, "Legacy endpoint rescoring and original forgetting use different scoring protocols.")
    if nonseq:
        for key in ("learning_accuracy", "bwt"):
            statuses[key] = "not_applicable"
            reasons[key] = "Eval-only or joint training has no sequential acquisition diagonal."
    display = [
        f"{values[key]:.3f}" if values[key] is not None else
        "N/A（非顺序训练）" if statuses[key] == "not_applicable" else
        "NA（混合协议）" if mixed else "NA（证据待补）" for key in NEW_KEYS
    ]
    return display, {
        "source_row_id": source_id, "mixed_metric_protocol": mixed, **evidence,
        **{f"{key}_{suffix}": result for key in NEW_KEYS for suffix, result in (
            ("value", values[key]), ("status", statuses[key]), ("reason", reasons[key]),
        )},
    }


def formatted_v0(root, evaluations):
    relative = Path("experiments_v1/eval_protocol/rescore_before_after.json")
    path = root / relative
    if not path.is_file():
        return {}
    found = {}
    for report in json.loads(path.read_text())["reports"]:
        prediction_name = Path(report["csv"]).name
        if prediction_name not in {"instrdialog_pred_gold.csv", "instrdialogpp_pred_gold.csv"}:
            continue
        stream = prediction_name.removesuffix("_pred_gold.csv")
        prediction = Path("experiments_v1/v0_LoRA_SFT/predictions") / prediction_name
        if not (root / prediction).is_file():
            continue
        before, after = report["before_recomputed"], report["after_format_normalize"]
        originals = [
            candidate for candidate in evaluations if candidate.run == "v0_sft_" + stream
            and candidate.final.get("num_seen_segments") == before["num_segments"]
            and all(math.isclose(candidate.final.get(key, -1), before[key], abs_tol=1e-12)
                    for key in ("seen_avg_score", "current_score", "token_f1_mean", "rouge_l_mean",
                                "bleu_mean", "lcs_overlap_mean"))
        ]
        if len(originals) != 1:
            continue
        original = originals[0]
        with (root / prediction).open(newline="") as file:
            sample_task_ids = {int(row["segment_id"]) for row in csv.DictReader(file)}
        count = int(after["num_segments"])
        original_ids = [r["segment_id"] for r in original.final["extra"]["per_segment_accuracy"]]
        if len(sample_task_ids) != count or set(original_ids) != sample_task_ids:
            continue
        score = (count * after["seen_avg_score"] - after["current_score"]) / (count - 1)
        found[stream] = (after, {
            "training_run_id": original.run,
            "attempt_id": original.start,
            "evaluation_view_id": f"{original.run}:format_normalized_endpoint_rescore",
            "verified_seed": original.seed,
            "source_git_sha": original.metadata.get("git_commit_sha") or None,
            "task_ids": original_ids,
            "task_order": [original.tasks.get(task) for task in original_ids],
            "source_files": [str(relative), str(prediction), *original.sources],
            "endpoint_fields": "after_format_normalize.seen_avg_score, current_score, num_segments",
            "format_normalize": True,
            "historical_accuracy_value": score,
            "historical_accuracy_status": "rescored_prediction",
            "historical_accuracy_reason": "Same-run full-precision formatted endpoint; diagonal unavailable in this view.",
            "verification": "Original run and unrounded pre-rescore metrics match the endpoint report.",
        })
    return found


def migrate(source, legacy, output, publish):
    original = source.read_bytes()
    source_hash = hashlib.sha256(original).hexdigest()
    if source_hash != EXPECTED_HASH:
        raise ValueError(f"Unexpected history SHA256 {source_hash}")
    evaluations = index(legacy)
    rescored = formatted_v0(legacy, evaluations)
    computed = {}
    table_sizes, maps, corrections, changed, diagnostics, original_rows = [], [], [], [], [], []
    table, row_id = 0, 0
    in_results = False
    for line_number, line in enumerate(original.decode("utf-8").splitlines(), 1):
        parts = cells(line) if line.startswith("|") else []
        if len(parts) == 15 and parts[0] == "版本":
            table += 1
            row_id = 0
            in_results = True
            changed.append("|" + "|".join(parts[:-1] + list(NEW_NAMES) + parts[-1:]) + "|")
        elif in_results and len(parts) == 15:
            if all(p.strip("-: ") == "" for p in parts):
                changed.append("|" + "|".join(parts[:-1] + ["---"] * 3 + parts[-1:]) + "|")
                continue
            row_id += 1
            original_rows.append(tuple(parts[:-1]))
            source_id = f"T{table:02d}-R{row_id:03d}"
            version = unescape(parts[0]).lower()
            content = unescape(parts[1])
            stream = "instrdialogpp" if "++" in unescape(parts[2]) else "instrdialog"
            observed = [number(cell) for cell in parts[3:14]]
            nonseq = version in {"citb_init", "citb_multi"}
            mixed = version == "v0_lora_sft" and (
                table == 3 and "末点重算" in content or table == 4 and "seed 123" in content
            )
            matches = [e for e in evaluations if eligible(e, version, content, stream, table, observed)]
            candidate = matches[0] if len(matches) == 1 else None
            display, record = render_row(candidate, source_id, nonseq=nonseq, mixed=mixed, computed=computed)
            if mixed and stream in rescored:
                endpoint, recovery = rescored[stream]
                if all(abs(endpoint[key] - observed[index]) <= 0.00050000001 for index, key in enumerate(OLD_KEYS)
                       if key in endpoint and observed[index] is not None):
                    record.update(recovery)
                    display[0] = f"{recovery['historical_accuracy_value']:.3f}"
            explanation = parts[-1]
            reason = []
            if re.search(r"GPU 非确定性|显著", explanation, flags=re.I):
                explanation += "（核验：单次或少数重跑仅支持描述性比较，机制归因与统计显著性待验证。）"
                reason.append("No controlled mechanism test or statistical significance test in the source row.")
            if version == "v1_sft_opsd":
                explanation += "（Learning Accuracy 表示 adapter 继续训练阶段的分数。）"
                reason.append("Clarify acquisition is measured during continuation from a warm-start adapter.")
            if reason:
                corrections.append({
                    "source_row_id": source_id, "field": "interpretation",
                    "before": parts[-1], "after": explanation, "reason": " ".join(reason),
                })
            changed.append("|" + "|".join(parts[:-1] + display + [explanation]) + "|")
            maps.append({
                **record, "source_sha256": source_hash, "source_table_id": f"T{table:02d}",
                "source_row_number": row_id, "source_markdown_line": line_number,
                "version": unescape(parts[0]), "original_content": content, "stream": stream,
                "old_metrics_preserved": True, "candidate_evaluation_views": [e.view for e in matches],
                "verification": record.get("verification") or (
                    "unique method/stream/attempt and full displayed endpoint match" if candidate
                    else "ambiguous original evidence" if matches else "missing verified original evidence"
                ),
                "historical_protocol_note": "earlier evaluation-informed selector, exclude from new comparisons"
                    if version.startswith("v3_") else None,
            })
            if not candidate:
                diagnostics.append((source_id, version, content, stream, len(matches), observed[0]))
        else:
            if in_results:
                table_sizes.append(row_id)
                in_results = False
            if line == "## 聚合方式对照":
                changed.extend(FORMULAS.strip("\n").splitlines())
                changed.extend(("", line))
            else:
                changed.append(line)
            if in_results is False and line.startswith("|Current\\-Seg Acc /"):
                changed.extend([
                    "|Historical Accuracy|最终阶段的历史任务宏平均，排除最后任务|",
                    "|Learning Accuracy|各任务完成对应学习阶段时的 strict accuracy 宏平均|",
                    "|BWT|历史任务最终分数减学习时分数的宏平均，保留负值|",
                ])
    if table_sizes != EXPECTED_COUNTS or len(maps) != 363:
        raise ValueError(f"Unexpected historical layout: {table_sizes}, {len(maps)}")
    output_rows = []
    for line in changed:
        if line.startswith("|"):
            parts = cells(line)
            if len(parts) == 18 and parts[0] != "版本" and any(p.strip("-: ") for p in parts):
                output_rows.append(tuple(parts[:14]))
    if original_rows != output_rows or len({r["source_row_id"] for r in maps}) != 363:
        raise RuntimeError("Historical row identity or an original cell changed during the migration")
    evaluation_counts = Counter(r.get("evaluation_view_id") for r in maps if r.get("evaluation_view_id"))
    for r in maps:
        r["shared_evaluation"] = evaluation_counts.get(r.get("evaluation_view_id"), 0) > 1
    output.mkdir(parents=True, exist_ok=True)
    publish.mkdir(parents=True, exist_ok=True)
    summary = {
        "source_sha256": source_hash, "table_rows": table_sizes, "rows": len(maps),
        "identified_training_runs": len({r["training_run_id"] for r in maps if r.get("training_run_id")}),
        "identified_evaluations": len(evaluation_counts),
        "statuses": {key: dict(Counter(r[f"{key}_status"] for r in maps)) for key in NEW_KEYS},
        "original_metrics_changed": 0, "interpretation_rows_annotated": len(corrections),
    }
    missing = [
        f"- `{row['source_row_id']}`（{row['stream']}）"
        "保留同一轨迹的格式归一化末点。阶段记录使用较早评分协议，Learning Accuracy 和 BWT 待恢复。"
        for row in maps if row["learning_accuracy_status"] == "unresolved" and row["mixed_metric_protocol"]
    ]
    stat_lines = ["## 历史恢复状态", "", "|指标|已恢复|不适用|待恢复|", "|---|---:|---:|---:|"]
    for key, label in zip(NEW_KEYS, NEW_NAMES):
        counts = summary["statuses"][key]
        stat_lines.append(f"|{label}|{counts.get('original_log', 0) + counts.get('rescored_prediction', 0)}|"
                          f"{counts.get('not_applicable', 0)}|{counts.get('unresolved', 0)}|")
    stat_lines.extend([
        "", *missing, "",
        "两个 v0_SFT 训练身份的历史复现列在独立清单。原运行含未保存的代码改动，"
        "且日志未记录数据哈希，因此相同协议的复现目前受阻。",
    ])
    markdown = ("\n".join(changed[:2]) + "\n\n" + TABLE_INTRO + "\n".join(changed[2:]) +
                "\n\n" + "\n".join(stat_lines) + "\n")
    for name in ("Lora实验版本+结果_14指标_更新版.md", "Lora_experiment_versions_results_14metrics.md"):
        (output / name).write_text(markdown)
    (output / "history_row_map.json").write_text(json.dumps(maps, ensure_ascii=False, indent=2))
    write_csv(output / "history_row_map.csv", maps)
    write_csv(output / "corrections.csv", corrections)
    public = [{key: value for key, value in row.items() if key not in {"original_content", "version"}} for row in maps]
    (publish / "history_row_map.json").write_text(json.dumps(public, ensure_ascii=False, indent=2))
    write_csv(publish / "history_row_map.csv", public)
    write_csv(publish / "corrections.csv", [{k: v for k, v in row.items() if k not in {"before", "after"}} for row in corrections])
    (publish / "summary.json").write_text(json.dumps(summary, indent=2))
    write_csv(output / "missing_history_rows.csv", [
        dict(zip(("source_row_id", "version", "content", "stream", "candidates", "displayed_accuracy"), row))
        for row in diagnostics
    ])
    if source.read_bytes() != original:
        raise RuntimeError("The historical input changed while it was being read")
    print(json.dumps(summary, indent=2))


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({key for row in rows for key in row}), lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                          for key, value in row.items()} for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--publish", type=Path, default=ROOT / "results/history_backfill")
    args = parser.parse_args()
    migrate(args.source, args.legacy, args.output, args.publish)


if __name__ == "__main__":
    main()
