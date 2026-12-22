"""Read-only validation and paired user-cluster analysis of native TIGER E03 cells.

Completed files are read; active .partial outputs are never treated as evidence.
This validates only the TIGER component, never the entire extra-backend E03.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
import numpy as np

POLICIES = ["static", "transition", "in_context_random", "support_matched_random"]
METRICS = ["ndcg@10", "recall@10"]
CONTRASTS = [(policy, "static") for policy in POLICIES[1:]] + [
    ("transition", "in_context_random"), ("transition", "support_matched_random")]
FAMILY_SIZE = len(CONTRASTS) * len(METRICS)
MAX_LOOKS = 3


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path.with_name(path.name + ".partial")
    candidate.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(candidate, path)


class Checks:
    def __init__(self):
        self.total = 0
        self.failures = []
        self.failure_count = 0
        self.hashes = []

    def check(self, condition, message):
        self.total += 1
        if not condition:
            self.failure_count += 1
            if len(self.failures) < 50:
                self.failures.append(message)
        return bool(condition)

    def file(self, path, expected, label):
        path = Path(path)
        if not self.check(path.is_file(), f"{label}: file missing: {path}"):
            return
        observed = sha256(path)
        self.hashes.append({"label": label, "path": str(path.resolve()), "sha256": observed, "expected": expected})
        self.check(observed == expected, f"{label}: SHA-256 mismatch")

    def as_dict(self):
        return {"checks": self.total, "failure_count": self.failure_count, "failures": self.failures,
                "checked_file_hashes": self.hashes, "passed": self.failure_count == 0}


def validate_inputs(protocol, clouds, receipt, source_root, adapter, check):
    dataset = protocol["config"]["dataset"]
    check.file(protocol["checkpoint"], protocol["checkpoint_sha256"], "frozen checkpoint")
    check.file(Path(__file__).resolve().with_name("tiger_cloud_audit.py"), protocol["native_audit_sha256"], "native audit source")
    check.file(adapter, protocol["adapter_sha256"], "adapter source")
    check.file(dataset["index_json_path"], protocol["mapping_sha256"], "base quantized IDs")
    check.file(dataset["inter_json_path"], protocol["interactions_sha256"], "native interactions")
    check.check(protocol["beam"] == 20 and protocol["returned_coordinate_top_k"] == 10, "Native beam/top-k budget changed")
    check.check(protocol["config"]["model"]["num_beams"] == 20 and protocol["config"]["model"]["top_k"] == 10, "Model generation budget differs from protocol")
    check.check(protocol["no_training"] is True and protocol["frozen_checkpoint_base_seed"] == 123, "Frozen-checkpoint protocol changed")
    mapping = {int(item): list(map(int, code)) for item, code in read_json(dataset["index_json_path"]).items()}
    interactions = {int(user): list(map(int, sequence)) for user, sequence in read_json(dataset["inter_json_path"]).items()}
    frequency = Counter()
    predecessor = defaultdict(Counter)
    for sequence in interactions.values():
        train = sequence[:-2]
        frequency.update(train)
        for donor, recipient in zip(train[:-1], train[1:]):
            predecessor[recipient][donor] += 1
    codebook_size = protocol["config"]["model"]["codebook_size"]
    length = dataset["num_codebooks"]
    base_owners = {tuple(code): item for item, code in mapping.items()}
    check.check(len(base_owners) == len(mapping), "Base codes do not uniquely identify owners")
    capacity = {}
    owners = {}
    for policy in POLICIES:
        cloud = clouds[policy]
        check.check(set(cloud) == set(mapping), f"{policy}: catalog differs from base mapping")
        capacity[policy] = {item: len(codes) for item, codes in cloud.items()}
        owners[policy] = {}
        for item, codes in cloud.items():
            check.check(codes and codes[0] == mapping[item], f"{policy}/{item}: base code was changed")
            check.check(len(codes) <= 2, f"{policy}/{item}: capacity exceeds protocol")
            for index, code in enumerate(codes):
                check.check(len(code) == length and all(isinstance(token, int) and 0 <= token < codebook_size for token in code), f"{policy}/{item}: token range or complete-code length invalid")
                key = tuple(token + position * codebook_size for position, token in enumerate(code))
                check.check(key not in owners[policy], f"{policy}: ambiguous coordinate owner")
                owners[policy][key] = (item, index)
                if index:
                    check.check(tuple(code) not in base_owners, f"{policy}/{item}: alternate rebinds an existing full base ID")
        if policy == "static":
            check.check(all(value == 1 for value in capacity[policy].values()), "Static has extra coordinates")
        elif policy != "transition":
            check.check(capacity[policy] == capacity["transition"], f"{policy}: recipient/capacity mask mismatch")
    recipients = sorted(item for item, count in capacity["transition"].items() if count == 2)
    check.check(len(recipients) == receipt["shared_recipients"], "Receipt shared recipient count mismatch")
    check.check(identity(recipients) == receipt["shared_recipient_hash"], "Receipt shared recipient hash mismatch")
    check.check(identity(capacity["transition"]) == receipt["equal_capacity_mask_hash"], "Receipt capacity hash mismatch")
    entries = receipt["receipts"]
    check.check(sorted(entry["recipient"] for entry in entries) == recipients, "Receipt entries do not equal shared recipients")
    for entry in entries:
        recipient = entry["recipient"]
        check.check(entry["recipient_train_frequency"] == frequency[recipient], f"{recipient}: recipient support was not computed from train")
        check.check(entry["incoming_train_support"] == sum(predecessor[recipient].values()), f"{recipient}: incoming support was not computed from train")
        for policy in POLICIES[1:]:
            donor = entry["donors"][policy]
            source = donor["item"]
            observed_bin = (int(frequency[source]) + 1).bit_length() - 1
            check.check(donor["train_frequency"] == frequency[source] and frequency[source] > 0, f"{policy}/{recipient}: donor support invalid")
            check.check(observed_bin == entry["donor_support_bin"], f"{policy}/{recipient}: donor support-bin mismatch")
            check.check(donor["recipient_predecessor_votes"] == predecessor[recipient][source], f"{policy}/{recipient}: predecessor vote count differs from train")
            if policy in {"transition", "in_context_random"}:
                check.check(predecessor[recipient][source] > 0, f"{policy}/{recipient}: donor not in train predecessor context")
            check.check(donor["alternate"] == clouds[policy][recipient][1], f"{policy}/{recipient}: receipt alternate differs from cloud")
            check.check(donor["alternate"] == mapping[recipient][:-1] + mapping[source][-1:], f"{policy}/{recipient}: alternate is not the declared last-position partial-code edit")
    return interactions, owners


def recompute_row(row, policy, owner, interaction, top_k, check):
    user = row["user_id"]
    check.check(row["target"] == interaction[-1], f"{policy}/{user}: target differs from original user's final item")
    check.check(row["policy"] == policy, f"{policy}/{user}: exported policy label mismatch")
    coordinates = row["predicted_coordinates"]
    check.check(len(coordinates) == top_k, f"{policy}/{user}: returned coordinate count differs from fixed top-k")
    visited = set(interaction[:-1])
    items, first_types, known_coordinates = [], {}, []
    for index, coordinate in enumerate(coordinates):
        key = tuple(coordinate["tokens"])
        known = check.check(key in owner, f"{policy}/{user}: generated complete SID is not owned")
        if not known:
            continue
        item, alias_index = owner[key]
        check.check(coordinate["item"] == item and coordinate["coordinate_index"] == alias_index, f"{policy}/{user}: exported coordinate ownership/index incorrect")
        check.check(coordinate["coordinate_rank"] == index + 1, f"{policy}/{user}: coordinate rank incorrect")
        check.check(item not in visited, f"{policy}/{user}: actually visited item/alias escaped mask")
        known_coordinates.append((item, alias_index))
        if item not in first_types:
            items.append(item)
            first_types[item] = alias_index
    check.check(len({tuple(c["tokens"]) for c in coordinates}) == len(coordinates), f"{policy}/{user}: duplicate complete generated SIDs")
    target = row["target"]
    item_rank = items.index(target) + 1 if target in items else None
    coordinate_rank = next((rank for rank, (item, _) in enumerate(known_coordinates, 1) if item == target), None)
    values = {"predictions": items, "target_rank": item_rank, "target_coordinate_rank": coordinate_rank,
        "returned_distinct_items": len(items), "ndcg@10": 1 / math.log2(item_rank + 1) if item_rank else 0.0,
        "recall@10": float(item_rank is not None),
        "native_coordinate_ndcg@10": 1 / math.log2(coordinate_rank + 1) if coordinate_rank else 0.0,
        "alternate_entering_returned_top10": sum(index > 0 for item, index in known_coordinates),
        "alternate_first_coordinate_for_item": sum(index > 0 for index in first_types.values()),
        "alternate_target_winning_in_returned_list": bool(target in first_types and first_types[target] > 0)}
    for key, value in values.items():
        if isinstance(value, float):
            check.check(abs(row.get(key, float("inf")) - value) <= 1e-12, f"{policy}/{user}: metric {key} mismatch")
        else:
            check.check(row.get(key) == value, f"{policy}/{user}: field {key} mismatch")
    return {"user_id": user, "target": target, **values}


def validate_cell(path, policy, fingerprint, owner, interactions, limit, check, baseline=None):
    metadata_path = path / "cell.json"
    if not metadata_path.exists():
        return {"status": "PENDING", "path": str(path.resolve())}, None
    before = check.failure_count
    metadata = read_json(metadata_path)
    check.check(metadata["status"] == "COMPLETE", f"{policy}: cell status is not COMPLETE")
    check.check(metadata["fingerprint"] == fingerprint, f"{policy}: cell fingerprint differs from declared protocol/cloud")
    predictions_path = path / "predictions.jsonl"
    check.file(predictions_path, metadata["predictions_sha256"], f"{policy} predictions")
    expected_users = list(interactions)[:limit] if limit > 0 else list(interactions)
    rows = {}
    sums = Counter()
    exported_differences = []
    with predictions_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            user = row["user_id"]
            check.check(user not in rows, f"{policy}: duplicate user_id {user}")
            if not check.check(user in interactions, f"{policy}: unknown user_id {user}"):
                continue
            values = recompute_row(row, policy, owner, interactions[user], 10, check)
            if baseline is not None:
                if not check.check(user in baseline and row["target"] == baseline[user]["target"], f"{policy}/{user}: static pairing ID/target mismatch"):
                    continue
                base = baseline[user]
                derived = {"static_target_rank": base["target_rank"],
                    "item_ranking_changed": values["predictions"] != base["predictions"],
                    "target_rank_changed": values["target_rank"] != base["target_rank"],
                    "delta_ndcg@10": values["ndcg@10"] - base["ndcg@10"],
                    "delta_recall@10": values["recall@10"] - base["recall@10"]}
                for key, value in derived.items():
                    check.check(abs(row.get(key, float("inf")) - value) <= 1e-12 if isinstance(value, float) else row.get(key) == value,
                                f"{policy}/{user}: static comparison {key} mismatch")
                values.update(derived)
            rows[user] = values
            for key, value in values.items():
                if isinstance(value, (float, bool, int)) and key not in {"user_id", "target", "target_rank", "target_coordinate_rank", "static_target_rank"}:
                    sums[key] += value
    check.check(set(rows) == set(expected_users), f"{policy}: exported user set differs from expected eval users")
    check.check(metadata["users"] == len(rows), f"{policy}: exported user count mismatch")
    metrics = {key: value / len(rows) for key, value in sums.items()} if rows else {}
    if rows:
        metrics.update({
            "queries_with_any_returned_alias_rate": sum(row["alternate_entering_returned_top10"] > 0 for row in rows.values()) / len(rows),
            "alternate_returned_coordinate_rate": sums["alternate_entering_returned_top10"] / (10 * len(rows)),
            "alternate_first_coordinate_item_rate": sums["alternate_first_coordinate_for_item"] / sums["returned_distinct_items"]})
        for key, value in metadata["metrics"].items():
            check.check(key in metrics and abs(metrics.get(key, float("inf")) - value) <= 1e-12, f"{policy}: aggregate metric {key} mismatch")
    return {"status": "VALIDATED" if check.failure_count == before else "INVALID", "path": str(path.resolve()),
            "users": len(rows), "metrics": metrics, "predictions_sha256": metadata["predictions_sha256"],
            "wall_seconds": metadata["wall_seconds"], "full_test_population": limit == 0}, rows


def classify(mean, ci):
    if abs(mean) <= 1e-12:
        return "zero_not_separated"
    if ci[0] > 0:
        return "separated_positive"
    if ci[1] < 0:
        return "separated_negative"
    return "directional_positive_not_separated" if mean > 0 else "directional_negative_not_separated"


def paired_ci(values, samples, seed):
    vector = np.asarray(values, dtype=np.float64)
    if not len(vector) or not np.isfinite(vector).all():
        raise ValueError("Paired user differences must be finite and non-empty")
    distinct, counts = np.unique(vector, return_counts=True)
    generator = np.random.default_rng(seed)
    draws = np.empty(samples, dtype=np.float64)
    for start in range(0, samples, 512):
        size = min(512, samples - start)
        draws[start:start + size] = generator.multinomial(len(vector), counts / len(vector), size=size) @ distinct / len(vector)
    alpha = 0.05
    quantiles = np.quantile(draws, [alpha / 2, 1 - alpha / 2,
        alpha / (2 * FAMILY_SIZE), 1 - alpha / (2 * FAMILY_SIZE),
        alpha / (2 * FAMILY_SIZE * MAX_LOOKS), 1 - alpha / (2 * FAMILY_SIZE * MAX_LOOKS)])
    mean = float(vector.mean())
    intervals = {"ci95": list(map(float, quantiles[:2])), "family_ci95": list(map(float, quantiles[2:4])),
                 "family_bounded3look_ci95": list(map(float, quantiles[4:6]))}
    return {"mean": mean, **intervals, "classification_ci95": classify(mean, intervals["ci95"]),
        "classification_family_bounded3look": classify(mean, intervals["family_bounded3look_ci95"]),
        "independent_user_clusters": len(vector), "bootstrap_resamples": samples, "technical_bootstrap_rng_seed": seed,
        "family_size": FAMILY_SIZE, "maximum_planned_looks": MAX_LOOKS,
        "bootstrap_method": "exact multinomial resampling of grouped paired user differences; every observed alias seed remains within the same user cluster",
        "rare_tail_expected_resamples": samples * alpha / (2 * FAMILY_SIZE * MAX_LOOKS),
        "approximation_note": "percentile-bootstrap inference; Bonferroni across fixed contrast family and at most three looks is conservative but is not an anytime-valid confidence sequence"}


def source_review(adapter, source_root):
    text = adapter.read_text(encoding="utf-8")
    observations = [
        {"severity": "verified", "finding": "Alias frequency and predecessor counts use each source sequence[:-2]; receipt counts are independently recomputed from those prefixes."},
        {"severity": "verified", "finding": "Partial last-token edits preserve the recipient prefix and reject any owned base/alternate full code; per-policy ownership is independently checked."},
        {"severity": "verified", "finding": "Joint commit keeps exact recipient/capacity masks and recipient support across all three augmented policies; donor support is log2-bin matched, not exact frequency matched."},
        {"severity": "verified", "finding": "Captured visited IDs are split by actual lengths before tensor padding; processor excludes all coordinates of truly visited owners and preserves valid item0 otherwise."},
        {"severity": "verified", "finding": "Strict prefix filtering uses native decoder length and batch-major beam order; generated exports independently verify complete SID ownership and visited exclusion."},
        {"severity": "definition", "finding": "Global support null shuffles one representative per feasible suffix within a frequency bin. Its sampling unit is suffix/token, not a uniform draw over all donor items."},
        {"severity": "definition", "finding": "In-context random control preferentially uses a donor different from transition, with singleton fallback; it is not an unconditioned uniform draw over all contexts."},
        {"severity": "limit", "finding": "Existing RQ ID outputs are inherited. This run does not establish how the original quantizer was trained; train-only provenance is verified for added aliases, not newly asserted for unavailable quantizer weights."},
        {"severity": "limit", "finding": "One frozen training checkpoint measures alias-construction variability; it cannot establish independent training-seed robustness."},
    ]
    return {"adapter_sha256": sha256(adapter), "native_audit_sha256": sha256(Path(__file__).resolve().with_name("tiger_cloud_audit.py")),
            "observations": observations, "active_source_not_modified": True,
            "runtime_error_found_by_source_review": False,
            "scope": "source review plus independent receipt/SID/mask/metric validation; no source edits or GPU work"}


def render(report, path):
    lines = ["# E03 Audit Summary", "", f" {report['status']} ", "",
        " TIGER / E03 ", "",
        "| seed policy | | NDCG@10 | Recall@10 | alias | item |", "|---|---:|---:|---:|---:|---:|"]
    for seed, data in report["seeds"].items():
        for policy, cell in data["cells"].items():
            if cell["status"] == "PENDING":
                lines.append(f"| {seed}/{policy} | PENDING | — | — | — | — |")
                continue
            m = cell.get("metrics", {})
            lines.append(f"| {seed}/{policy} | {cell.get('users', 0)} | {m.get('ndcg@10', float('nan')):.8f} | {m.get('recall@10', float('nan')):.8f} | {m.get('queries_with_any_returned_alias_rate', 0):.6%} | {m.get('item_ranking_changed', 0):.6%} |")
    lines.extend(["", "## ", "",
        " user_id/target alias seeds 95% 10 3 bootstrap ", "",
        "| | seeds | | paired 95% CI | 10 ×3 CI | |", "|---|---|---:|---|---|---|"])
    for contrast in report["contrasts"]:
        ci = contrast["statistics"]
        lines.append(f"| {contrast['left']} − {contrast['right']} / {contrast['metric']} | {contrast['alias_seeds']} | {ci['mean']:.8f} | {ci['ci95']} | {ci['family_bounded3look_ci95']} | {ci['classification_family_bounded3look']} |")
    lines.extend(["", "## ", ""])
    lines.extend("- " + entry["finding"] for entry in report["source_review"]["observations"])
    lines.extend(["", "alias winning top10 item alias beam base 10 ",
                  " alias item ", "",
                  f" {report['validation']['checks']} {report['validation']['failure_count']} "])
    if report["validation"]["failures"]:
        lines.extend(["", " ", ""] + ["- " + error for error in report["validation"]["failures"]])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, default=Path(__file__).with_name("e03_tiger.py"))
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    check = Checks()
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "status": "INCOMPLETE",
        "tiger_component_complete": False, "e03_complete": False, "e03_accepted": False,
        "additional_generative_backend_status": "NOT_TRAINED_OR_EVALUATED",
        "source_review": source_review(args.adapter, args.source_root), "seeds": {}, "contrasts": [],
        "inference_scope": "paired held-out users conditional on the one frozen seed123 checkpoint and observed construction seeds"}
    all_rows = {}
    seed_dirs = sorted(path for path in args.input_root.iterdir() if path.is_dir() and re.fullmatch(r"seed202[456]", path.name))
    for seed_dir in seed_dirs:
        seed = int(seed_dir.name[4:])
        if not (seed_dir / "protocol.json").exists():
            continue
        before = check.failure_count
        protocol = read_json(seed_dir / "protocol.json")
        raw_clouds = read_json(seed_dir / "clouds.json")
        clouds = {policy: {int(item): codes for item, codes in cloud.items()} for policy, cloud in raw_clouds.items()}
        receipt = read_json(seed_dir / "receipt.json")
        interactions, owners = validate_inputs(protocol, clouds, receipt, args.source_root, args.adapter, check)
        invariant = {key: value for key, value in protocol.items() if key != "created_utc"}
        data = {"input_validation_passed": check.failure_count == before, "eval_limit": protocol["eval_limit"],
                "shared_recipients": receipt["shared_recipients"], "cells": {}}
        report["seeds"][str(seed)] = data
        all_rows[seed] = {}
        baseline_fingerprint = identity({"protocol": invariant, "cloud": clouds["static"]})
        data["cells"]["static"], static_rows = validate_cell(args.input_root / "static", "static", baseline_fingerprint,
                    owners["static"], interactions, protocol["eval_limit"], check)
        if data["cells"]["static"]["status"] == "VALIDATED":
            all_rows[seed]["static"] = static_rows
        for policy in POLICIES[1:]:
            fingerprint = identity({"protocol": invariant, "alias_seed": seed, "cloud": clouds[policy]})
            data["cells"][policy], rows = validate_cell(seed_dir / policy, policy, fingerprint, owners[policy],
                    interactions, protocol["eval_limit"], check, static_rows)
            if data["cells"][policy]["status"] == "VALIDATED":
                all_rows[seed][policy] = rows
    for contrast_index, (left, right) in enumerate(CONTRASTS):
        available = sorted(seed for seed, policies in all_rows.items() if left in policies and right in policies and report["seeds"][str(seed)]["input_validation_passed"])
        if not available:
            continue
        ids = sorted(all_rows[available[0]][left])
        for seed in available:
            check.check(set(ids) == set(all_rows[seed][left]) == set(all_rows[seed][right]), f"{left}-{right}/seed{seed}: paired user sets differ")
            for user in ids:
                check.check(all_rows[seed][left][user]["target"] == all_rows[seed][right][user]["target"] == all_rows[available[0]][left][user]["target"], f"{left}-{right}/seed{seed}/{user}: target mismatch")
        for metric_index, metric in enumerate(METRICS):
            per_seed = np.asarray([[all_rows[seed][left][user][metric] - all_rows[seed][right][user][metric] for user in ids] for seed in available], dtype=np.float64)
            stats = paired_ci(per_seed.mean(axis=0), args.bootstrap_samples, 20241104 + contrast_index * 10 + metric_index)
            report["contrasts"].append({"left": left, "right": right, "metric": metric, "alias_seeds": available,
                "per_alias_seed_means": {str(seed): float(per_seed[index].mean()) for index, seed in enumerate(available)},
                "statistics": stats, "paired_user_id_hash": identity(ids)})
    report["validation"] = check.as_dict()
    complete_seeds = [seed for seed, data in report["seeds"].items() if data["input_validation_passed"] and data["eval_limit"] == 0 and all(cell["status"] == "VALIDATED" for cell in data["cells"].values())]
    report["complete_full_population_alias_seeds"] = complete_seeds
    report["tiger_component_complete"] = bool(complete_seeds) and check.failure_count == 0
    report["status"] = "INVALID" if check.failure_count else ("TIGER_COMPONENT_COMPLETE_E03_PENDING_EXTRA_BACKEND" if report["tiger_component_complete"] else "INCOMPLETE")
    report["actual_tiger_alias_use_observed"] = any(cell.get("metrics", {}).get("queries_with_any_returned_alias_rate", 0) > 0 for data in report["seeds"].values() for policy, cell in data["cells"].items() if policy != "static" and cell["status"] == "VALIDATED")
    report["actual_tiger_item_ranking_changes_observed"] = any(cell.get("metrics", {}).get("item_ranking_changed", 0) > 0 for data in report["seeds"].values() for policy, cell in data["cells"].items() if policy != "static" and cell["status"] == "VALIDATED")
    save_json(args.output / "tiger_validation_summary.json", report)
    render(report, args.output / "TIGER_ANALYSIS.md")
    print(json.dumps({"status": report["status"], "complete_alias_seeds": complete_seeds,
        "validation_failures": check.failure_count, "actual_alias_use": report["actual_tiger_alias_use_observed"],
        "item_ranking_changes": report["actual_tiger_item_ranking_changes_observed"], "e03_accepted": False}), flush=True)
    if check.failure_count:
        raise SystemExit(2)
    if args.require_complete and not report["tiger_component_complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
