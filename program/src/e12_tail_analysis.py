"""E12: train-defined popularity/incoming-support strata and true coverage.

Historical metric vectors lack predictions and identity bindings. This script
never substitutes hit rate for catalog coverage. It also accepts identified
E02 prediction exports, checks their hashes and row IDs, and computes coverage
against an immutable train-eligible catalog shared across all policies/seeds.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import numpy as np

SEEDS = [2024, 2025, 2026]
CATEGORIES = {
    "beauty": "Beauty", "toys_and_games": "Toys_and_Games",
    "sports_and_outdoors": "Sports_and_Outdoors", "cds_and_vinyl": "CDs_and_Vinyl",
}
POLICIES = ["transition_1d", "in_context_random", "global_random", "support_matched_random"]
METRICS = ["ndcg@10", "recall@10"]
CONTRASTS = [(p, "static") for p in POLICIES] + [("transition_1d", p) for p in POLICIES[1:]]
EPS = 1e-12
BIN_NAMES = ["tail", "mid", "head"]


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def record(path, kind):
    path = Path(path)
    return {"path": str(path.resolve()), "kind": kind, "sha256": sha256(path), "bytes": path.stat().st_size}


def three_bins(values, thresholds):
    # Ordered if/elif guarantees disjoint bins even when p50 equals p90.
    return np.where(values <= thresholds[0], 0, np.where(values < thresholds[1], 1, 2))


def build_catalog(root, slug, output):
    category = CATEGORIES[slug]
    cache = root / "RPG/cache/AmazonReviews2014" / category / "processed"
    sequences_path, mapping_path = cache / "all_item_seqs.json", cache / "id_mapping.json"
    sequences = json.loads(sequences_path.read_text(encoding="utf-8"))
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    users = list(sequences)
    if users != mapping["id2user"][1:] or users != list(mapping["user2id"])[1:]:
        raise ValueError(f"User-order reconstruction mismatch: {slug}")
    n_items = len(mapping["id2item"])
    popularity = np.zeros(n_items, np.int64)
    incoming = np.zeros(n_items, np.int64)
    targets = []
    for sequence in sequences.values():
        if not sequence:
            raise ValueError("Empty user sequence")
        train = [mapping["item2id"][item] for item in sequence[:-2]]
        for item in train:
            popularity[item] += 1
        for _, nxt in zip(train[:-1], train[1:]):
            incoming[nxt] += 1
        targets.append(mapping["item2id"][sequence[-1]])
    targets = np.asarray(targets, np.int64)
    eligible = np.flatnonzero(popularity > 0)
    assert len(eligible) > 0 and 0 not in eligible
    p_thresholds = np.quantile(popularity[eligible], [0.5, 0.9])
    i_thresholds = np.quantile(incoming[eligible], [0.5, 0.9])
    p_bins = three_bins(popularity, p_thresholds)
    i_bins = three_bins(incoming, i_thresholds)
    eligible_mask = np.zeros(n_items, bool)
    eligible_mask[eligible] = True
    target_eligible = eligible_mask[targets]
    masks = {"overall": np.ones(len(users), bool), "outside_train_eligible_target": ~target_eligible}
    catalog_groups = {}
    for p in range(3):
        key = f"pop_{BIN_NAMES[p]}"
        masks[key] = target_eligible & (p_bins[targets] == p)
        catalog_groups[key] = eligible[p_bins[eligible] == p]
    for i in range(3):
        key = f"incoming_{BIN_NAMES[i]}"
        masks[key] = target_eligible & (i_bins[targets] == i)
        catalog_groups[key] = eligible[i_bins[eligible] == i]
    for p in range(3):
        for i in range(3):
            key = f"pop_{BIN_NAMES[p]}__incoming_{BIN_NAMES[i]}"
            masks[key] = target_eligible & (p_bins[targets] == p) & (i_bins[targets] == i)
            catalog_groups[key] = eligible[(p_bins[eligible] == p) & (i_bins[eligible] == i)]
    cross_masks = [m for k, m in masks.items() if "__" in k]
    assert np.array_equal(np.sum(cross_masks, axis=0), target_eligible.astype(int))
    eligible_path = output / f"frozen_catalog_{slug}.json"
    manifest = {
        "category": category, "category_slug": slug,
        "definition": "non-padding items with positive count in leave-one-out training histories sequence[:-2]",
        "split": "leave_one_out", "selection_information": "training histories only; no metric/outcome selection",
        "popularity_definition": "number of occurrences in training histories",
        "incoming_support_definition": "number of adjacent predecessor-to-item transitions in training histories, excluding the first item of each history",
        "bin_threshold_population": "frozen train-eligible catalog, each item weighted equally",
        "bin_rule": "tail <= p50; mid > p50 and < p90; head > p50 and >= p90 (ordered if/elif)",
        "popularity_thresholds": p_thresholds.tolist(), "incoming_thresholds": i_thresholds.tolist(),
        "eligible_item_ids": eligible.tolist(),
        "catalog_denominator": len(eligible), "original_nonpadding_catalog_count": n_items - 1,
        "catalog_group_item_ids": {k: v.tolist() for k, v in catalog_groups.items()},
        "item_training_popularity": popularity.tolist(), "item_training_incoming_support": incoming.tolist(),
        "test_user_count": len(users), "test_target_outside_train_eligible_count": int((~target_eligible).sum()),
        "source_sequence_sha256": sha256(sequences_path), "source_mapping_sha256": sha256(mapping_path),
        "group_sample_sizes": {k: int(m.sum()) for k, m in masks.items()},
        "historical_identity_alignment": "PROVISIONAL_SOURCE_RECONSTRUCTED",
    }
    write_json(eligible_path, manifest)
    return {
        "manifest": manifest, "manifest_path": eligible_path,
        "users": np.asarray(users), "targets": targets, "eligible": eligible,
        "eligible_mask": eligible_mask, "catalog_groups": catalog_groups, "masks": masks,
        "item2id": mapping["item2id"], "id2item": mapping["id2item"],
        "source_sequence_path": sequences_path, "source_mapping_path": mapping_path,
    }


def cluster_ci(differences, draws, seed, batch=1024):
    n = len(differences)
    if n == 0:
        return {"mean": None, "ci95": None, "n_users": 0, "status": "EMPTY_STRATUM"}
    v = np.asarray(differences, np.float64)
    values, counts = np.unique(v, return_counts=True)
    if len(values) == 1:
        distribution = np.full(draws, values[0], np.float64)
    else:
        rng = np.random.default_rng(seed)
        distribution = np.empty(draws, np.float64)
        for a in range(0, draws, batch):
            b = min(draws, a + batch)
            distribution[a:b] = rng.multinomial(n, counts / n, size=b-a) @ values / n
    ci = np.quantile(distribution, [0.025, 0.975]).tolist()
    mean = float(v.mean())
    claim = "zero_mean_not_separated" if abs(mean) <= EPS else (
        "separated_positive" if ci[0] > 0 else "separated_negative" if ci[1] < 0 else
        "directional_positive_not_separated" if mean > 0 else "directional_negative_not_separated")
    return {"mean": mean, "ci95": ci, "n_users": n, "bootstrap_draws": draws,
            "bootstrap_rng_seed": seed, "claim95": claim,
            "status": "SINGLE_USER_DESCRIPTIVE" if n == 1 else "CONDITIONAL_EXPLORATORY_CI",
            "bootstrap_unit": "user retaining all available checkpoint-seed outcomes",
            "multiple_comparisons": "nominal exploratory subgroup CI; no family-level significance claim"}


def seed_summary(matrix, mask):
    if not mask.any():
        return {"seed_means": [], "mean": None, "seed_sample_sd": None}
    values = matrix[:, mask].mean(axis=1)
    return {"seed_means": values.tolist(), "mean": float(values.mean()),
            "seed_sample_sd": None if len(values) < 2 else float(values.std(ddof=1))}


def stratum_contrast(category, metric, group, left, right, a, b, mask, seeds, draws, technical_seed):
    diff = a - b
    user_diff = diff.mean(axis=0)[mask]
    n = int(mask.sum())
    means = diff[:, mask].mean(axis=1) if n else np.asarray([])
    return {
        "category": category, "metric": metric, "group": group, "left": left, "right": right,
        "training_seeds": seeds, "n_users": n, "n_seed_user_rows": n * len(seeds),
        "left": left, "right": right,
        "left_stats": seed_summary(a, mask), "right_stats": seed_summary(b, mask),
        "seed_differences": means.tolist(),
        "seed_difference_sample_sd": None if len(means) < 2 else float(means.std(ddof=1)),
        "paired_user_cluster": cluster_ci(user_diff, draws, technical_seed),
        "users_win_mean_across_retained_seeds": int(np.sum(user_diff > EPS)),
        "users_loss_mean_across_retained_seeds": int(np.sum(user_diff < -EPS)),
        "users_tie_mean_across_retained_seeds": int(np.sum(np.abs(user_diff) <= EPS)),
        "wins_each_seed": [int(np.sum(d[mask] > EPS)) for d in diff],
        "losses_each_seed": [int(np.sum(d[mask] < -EPS)) for d in diff],
        "ties_each_seed": [int(np.sum(np.abs(d[mask]) <= EPS)) for d in diff],
    }


def load_identified_vectors(path, catalog):
    """Strict reusable reader for E02 *_test.npz; returns cache-order vectors."""
    path = Path(path)
    companion = path.with_suffix(".json")
    if not companion.exists():
        raise ValueError(f"Missing companion provenance: {path}")
    metadata = json.loads(companion.read_text(encoding="utf-8"))
    identity = metadata["identity"]
    if metadata["npz_sha256"] != sha256(path):
        raise ValueError(f"NPZ hash mismatch: {path}")
    if identity["split_sha256"] != catalog["manifest"]["source_sequence_sha256"]:
        raise ValueError(f"Sequence cache hash differs from frozen catalog: {path}")
    if identity["mapping_sha256"] != catalog["manifest"]["source_mapping_sha256"]:
        raise ValueError(f"ID mapping hash differs from frozen catalog: {path}")
    if identity["category"] != catalog["manifest"]["category"]:
        raise ValueError(f"Category differs: {path}")
    with np.load(path, allow_pickle=False) as z:
        required = ["user_id", "target_id", "predictions", *METRICS]
        if not all(k in z for k in required):
            raise ValueError(f"Missing explicit row IDs/predictions/metrics: {path}")
        ids = np.asarray(z["user_id"]).astype(str)
        if len(set(ids.tolist())) != len(ids):
            raise ValueError("Duplicate user IDs in test export")
        where = {user: i for i, user in enumerate(ids)}
        if set(where) != set(catalog["users"].tolist()):
            raise ValueError("Export user set differs from frozen test user set")
        order = np.asarray([where[user] for user in catalog["users"]], np.int64)
        target = np.asarray(z["target_id"], np.int64)[order]
        if not np.array_equal(target, catalog["targets"]):
            raise ValueError("Explicit target ID differs from reconstructed test target")
        pred = np.asarray(z["predictions"], np.int64)[order]
        if pred.ndim != 2 or pred.shape[1] < 10:
            raise ValueError("Expected at least top-10 item predictions")
        pred = pred[:, :10]
        if not np.all((pred > 0) & (pred < len(catalog["id2item"]))):
            raise ValueError("Prediction contains invalid/padding item IDs")
        if any(len(set(row.tolist())) != 10 for row in pred):
            raise ValueError("Top-10 prediction list contains duplicate item IDs")
        hit = pred == target[:, None]
        true_metrics = {"recall@10": hit.any(axis=1).astype(np.float64),
                        "ndcg@10": (hit / np.log2(np.arange(1, 11) + 1)).sum(axis=1)}
        vectors = {}
        for metric in METRICS:
            values = np.asarray(z[metric], np.float64)[order]
            if not np.allclose(values, true_metrics[metric], atol=1e-8, rtol=1e-7):
                raise ValueError(f"Stored {metric} does not match explicit predictions")
            vectors[metric] = values
    return {"metrics": vectors, "predictions": pred, "identity": identity,
            "provenance": metadata, "path": str(path), "identity_status": "EXPLICIT_USER_TARGET_VERIFIED"}


def true_catalog_coverage(predictions, catalog):
    """Fixed catalog denominators; unique real predicted item IDs, never hits."""
    unique = np.unique(predictions)
    eligible = catalog["eligible"]
    in_eligible = np.intersect1d(unique, eligible)
    outside = np.setdiff1d(unique, eligible)
    denominator = len(eligible)
    groups = {}
    for key, group_items in catalog["catalog_groups"].items():
        numerator = len(np.intersect1d(unique, group_items))
        group_denom = len(group_items)
        mask = catalog["masks"][key]
        group_predictions = np.unique(predictions[mask]) if mask.any() else np.asarray([], np.int64)
        conditioned = len(np.intersect1d(group_predictions, eligible))
        groups[key] = {
            "group_predicted_unique_items_from_all_users": numerator,
            "fixed_group_catalog_denominator": group_denom,
            "group_item_coverage10": None if group_denom == 0 else numerator / group_denom,
            "target_stratum_user_count": int(mask.sum()),
            "target_stratum_conditioned_unique_eligible_predictions": conditioned,
            "fixed_whole_catalog_denominator": denominator,
            "target_stratum_conditioned_whole_catalog_coverage10": None if not mask.any() else conditioned / denominator,
        }
    return {"catalog_coverage10": len(in_eligible) / denominator,
            "unique_predicted_eligible_items": len(in_eligible),
            "fixed_eligible_catalog_denominator": denominator,
            "predicted_unique_items_outside_train_eligible": len(outside),
            "outside_train_eligible_prediction_occurrences": int(np.isin(predictions, outside).sum()),
            "definition": "distinct actual top-10 predicted item IDs intersect frozen training-eligible catalog / fixed eligible catalog size",
            "groups": groups, "status": "MEASURED_FROM_EXPLICIT_PREDICTIONS"}


def render_identified_replay(result, path):
    lines = ["# E12 Audit Summary", "",
             "** ID cells E12 seed **", "",
             f" cells {result['available_cells']} {result['categories_with_identified_cells']} {result['lanes_with_identified_cells']} seeds {result['training_seeds_used']} ",
             "", f" {result['all_four_categories_covered']} seed seed CI checkpoint ",
             "", "Coverage top-10 item list distinct eligible items catalog NPZ/sequence/mapping user/target ",
             "", "| | seed | | M | policy | | unique eligible items | catalog | Coverage@10 | Tail catalog coverage@10 |",
             "|---|---:|---|---:|---|---|---:|---:|---:|---:|"]
    for cell in result["coverage_cells"]:
        c = cell["coverage"]
        tail = c["groups"]["pop_tail"]["group_item_coverage10"]
        tail_text = "N/A" if tail is None else f"{tail:.6f}"
        lines.append(f"| {cell['category']} | {cell['seed']} | {cell['lane']} | {cell['maximum']} | {cell['policy']} | {cell['mode']} | {c['unique_predicted_eligible_items']} | {c['fixed_eligible_catalog_denominator']} | {c['catalog_coverage10']:.6f} | {tail_text} |")
    lines += ["", " N10/R10 CI wins/losses coverage identified_replay.json score-only checkpoint full-path M1 native static M ",
              "", " / /seed ", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def future_replay(future_root, catalogs, draws, technical_seed, output):
    pattern = re.compile(r"m(?P<maximum>\d+)_(?P<policy>static|transition|context|global|support)_(?P<mode>max|penalized_max|logsumexp|mean)_test\.npz$")
    slug_by_category = {v: k for k, v in CATEGORIES.items()}
    cells, records = [], []
    for path in sorted(future_root.glob("seed*/**/*_test.npz")):
        match = pattern.fullmatch(path.name)
        category = path.parent.name
        if not match or category not in slug_by_category:
            continue
        seed_match = next((seed_candidate for parent in path.parents
                           if (seed_candidate := re.fullmatch(r"seed(\d+)", parent.name))), None)
        if seed_match is None:
            continue
        lane = path.parent.parent.name if path.parent.parent.name in {"full-path", "score-only"} else "full-path"
        seed = int(seed_match[1])
        if seed not in SEEDS:
            raise ValueError("More/different model seeds than fixed three requested")
        if not path.with_suffix(".json").exists():
            continue  # The GPU writer commits NPZ before its receipt.
        catalog = catalogs[slug_by_category[category]]
        loaded = load_identified_vectors(path, catalog)
        if loaded["identity"]["seed"] != seed:
            raise ValueError("Seed folder/identity mismatch")
        expected_cell = {"maximum": int(match["maximum"]), "policy": match["policy"], "mode": match["mode"],
                         "path": "full-path" if lane == "full-path" else "score-only-static-graph"}
        if any(loaded["identity"].get(key) != value for key, value in expected_cell.items()):
            raise ValueError("Cell filename/lane identity mismatch")
        cell = {"category": category, "seed": seed, "lane": lane, "maximum": int(match["maximum"]),
                "policy": match["policy"], "mode": match["mode"], "loaded": loaded}
        cells.append(cell)
        records += [record(path, "identified_prediction_vectors"), record(path.with_suffix(".json"), "identified_export_receipt")]
    coverage = [{k: cell[k] for k in ("category", "seed", "lane", "maximum", "policy", "mode")} |
                {"coverage": true_catalog_coverage(cell["loaded"]["predictions"], catalogs[slug_by_category[cell["category"]]]),
                 "explicit_identity": cell["loaded"]["identity"], "path": cell["loaded"]["path"]} for cell in cells]
    replay_rows = []
    index = {(c["category"], c["seed"], c["lane"], c["maximum"], c["policy"], c["mode"]): c for c in cells}
    combinations = sorted(set((c["category"], c["lane"], c["maximum"], c["policy"], c["mode"]) for c in cells if c["policy"] != "static"))
    for category, lane, maximum, policy, mode in combinations:
        lefts = [(seed, index[category, seed, lane, maximum, policy, mode]) for seed in SEEDS
                 if (category, seed, lane, maximum, policy, mode) in index and (category, seed, "full-path", 1, "static", "max") in index]
        if not lefts:
            continue
        catalog = catalogs[slug_by_category[category]]
        seeds = [s for s, _ in lefts]
        for metric in METRICS:
            a = np.stack([c["loaded"]["metrics"][metric] for _, c in lefts])
            b = np.stack([index[category, s, "full-path", 1, "static", "max"]["loaded"]["metrics"][metric] for s in seeds])
            for group, mask in catalog["masks"].items():
                row = stratum_contrast(category, metric, group, f"m{maximum}_{policy}_{mode}", "m1_static_max", a, b, mask, seeds, draws, technical_seed + len(replay_rows))
                row["lane"] = lane
                row["identity_status"] = "EXPLICIT_USER_TARGET_VERIFIED"
                replay_rows.append(row)
    result = {"created_utc": utc(), "available_cells": len(cells), "paired_rows": replay_rows,
              "coverage_cells": coverage,
              "coverage_status": "MEASURED_AVAILABLE_IDENTIFIED_CELLS" if cells else "MISSING_NO_IDENTIFIED_TEST_EXPORTS_YET",
              "completeness": "available cells only; no claim that the E02 matrix is complete",
              "categories_with_identified_cells": sorted({c["category"] for c in cells}),
              "lanes_with_identified_cells": sorted({c["lane"] for c in cells}),
              "all_four_categories_covered": set(c["category"] for c in cells) == set(CATEGORIES.values()),
              "maximum_training_seeds": 3, "training_seeds_used": sorted({c["seed"] for c in cells}),
              "catalog_policy": "same frozen training-eligible catalog reused for all policies, seeds, cloud sizes and modes"}
    write_json(output / "identified_replay.json", result)
    render_identified_replay(result, output / "IDENTIFIED_REPLAY.md")
    return result, records


def render(payload, verification, path):
    lines = [
        "# E12 Audit Summary",
        "",
        "** catalog coverage NPZ **",
        "",
        " checkpoint seeds 2024/2025/2026 train history sequence[:-2] Popularity incoming support → eligible catalog padding p50/p90 catalog ",
        "",
        "tail ≤ p50 mid > p50 < p90 head > p50 ≥ p90 9 test target ",
        "",
        f" {payload['bootstrap_samples']:,} seed CI nominal 95% exploratory CI ",
        "",
        "## Catalog ",
        "",
        "| | eligible catalog | padding catalog | test targets | popularity p50/p90 | incoming p50/p90 |",
        "|---|---:|---:|---:|---|---|",
    ]
    for catalog in payload["catalogs"].values():
        lines.append(f"| {catalog['category']} | {catalog['catalog_denominator']} | {catalog['original_nonpadding_catalog_count']} | {catalog['test_target_outside_train_eligible_count']} | {catalog['popularity_thresholds']} | {catalog['incoming_thresholds']} |")
    lines += ["", "## Transition−static 9 ", "", "| | | | N10 [95% CI] | R10 [95% CI] | N10 wins/losses/ties | R10 wins/losses/ties |", "|---|---|---:|---|---|---|---|"]
    index = {(r["category"], r["group"], r["metric"]): r for r in payload["rows"] if r["left"] == "transition_1d" and r["right"] == "static"}
    for category in CATEGORIES.values():
        for pop in BIN_NAMES:
            for incoming in BIN_NAMES:
                group = f"pop_{pop}__incoming_{incoming}"
                nr, rr = index[category, group, METRICS[0]], index[category, group, METRICS[1]]
                def fmt(row):
                    result = row["paired_user_cluster"]
                    if result["mean"] is None:
                        return "empty"
                    lo, hi = result["ci95"]
                    return f"{result['mean']:+.6f} [{lo:+.6f}, {hi:+.6f}]"
                def counts(row):
                    return "/".join(str(row[k]) for k in ["users_win_mean_across_retained_seeds", "users_loss_mean_across_retained_seeds", "users_tie_mean_across_retained_seeds"])
                lines.append(f"| {category} | {pop} × {incoming} | {nr['n_users']} | {fmt(nr)} | {fmt(rr)} | {counts(nr)} | {counts(rr)} |")
    lines += ["", "## popularity incoming ", "", "| | | | | static ±seed SD | Transition ±seed SD | [ 95% CI] |", "|---|---|---|---:|---|---|---|"]
    for row in payload["rows"]:
        if row["left"] != "transition_1d" or row["right"] != "static" or "__" in row["group"]:
            continue
        stat = row["paired_user_cluster"]
        def avg(s):
            return "N/A" if s["mean"] is None else f"{s['mean']:.6f} ± {s['seed_sample_sd']:.6f}"
        interval = "N/A" if stat["mean"] is None else f"{stat['mean']:+.6f} [{stat['ci95'][0]:+.6f}, {stat['ci95'][1]:+.6f}]"
        lines.append(f"| {row['category']} | {row['group']} | {row['metric']} | {row['n_users']} | {avg(row['right_stats'])} | {avg(row['left_stats'])} | {interval} |")
    lines += [
        "",
        " JSON cloud policy−static Transition− null N10/R10 seed /SD /CI wins/losses/ties seed wins/losses/ties ",
        "",
        "## Coverage ",
        "",
        " 60 NPZ NDCG Recall visited item list catalog coverage tail item coverage null Recall coverage ",
        "",
        f" ID prediction E02 test cells {payload['identified_replay']['available_cells']} identified_replay.json NPZ/sequence/mapping target ID catalog policy/seed/M/aggregation ",
        "",
        " ",
        "",
        "```powershell",
        "python program/src/e12_tail_analysis.py --replay-only",
        "```",
        "",
        "Coverage@10 = distinct actual predicted item IDs ∩ eligible catalog / eligible catalog predicted-tail coverage tail catalog coverage ",
        "",
        "## ",
        "",
    ]
    for limit in verification["limits"]:
        lines.append("- " + limit)
    lines += ["", " tail seed ", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[2] / "third_party")
    parser.add_argument("--output", type=Path, default=root / "results/E12")
    parser.add_argument("--future-root", type=Path, default=root / "results/E02")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--technical-rng-seed", type=int, default=20261012)
    parser.add_argument("--replay-only", action="store_true")
    args = parser.parse_args()
    if args.bootstrap_samples < 10000:
        parser.error("At least 10,000 statistical bootstrap draws required")
    start = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    catalogs = {slug: build_catalog(args.source_root, slug, args.output) for slug in CATEGORIES}
    if args.replay_only:
        # Preserve the initial replay snapshot bound by the historical hash ledger.
        historical_manifest_path = args.output / "hash_manifest.json"
        latest_replay_path = args.output / "identified_replay.json"
        if historical_manifest_path.exists() and latest_replay_path.exists():
            historical_manifest = json.loads(historical_manifest_path.read_text(encoding="utf-8"))
            for entry in historical_manifest["files"]:
                if Path(entry["path"]) == latest_replay_path:
                    if sha256(latest_replay_path) != entry["sha256"]:
                        raise ValueError("Historical replay snapshot hash changed before preservation")
                    snapshot = args.output / "snapshots" / f"identified_replay_historical_{entry['sha256'][:12]}.json"
                    snapshot.parent.mkdir(parents=True, exist_ok=True)
                    snapshot.write_bytes(latest_replay_path.read_bytes())
                    entry["path"] = str(snapshot.resolve())
                    entry["kind"] = "immutable_initial_replay_snapshot"
            write_json(historical_manifest_path, historical_manifest)
        replay, inputs = future_replay(args.future_root, catalogs, args.bootstrap_samples, args.technical_rng_seed + 100000, args.output)
        outputs = [record(args.output / "identified_replay.json", "identified_replay_output"),
                   record(args.output / "IDENTIFIED_REPLAY.md", "identified_replay_summary"),
                   record(Path(__file__), "updated_replay_reader_source")]
        outputs += [record(catalog["manifest_path"], "frozen_catalog") for catalog in catalogs.values()]
        write_json(args.output / "identified_replay_hash_manifest.json", {"created_utc": utc(), "files": inputs + outputs})
        write_json(args.output / "identified_replay_verification.json", {
            "coverage_status": replay["coverage_status"], "available_cells": replay["available_cells"],
            "categories": replay["categories_with_identified_cells"], "lanes": replay["lanes_with_identified_cells"],
            "all_four_categories_covered": replay["all_four_categories_covered"],
            "training_seeds_used": replay["training_seeds_used"],
            "explicit_prediction_metric_identity_hash_checks_passed": True,
            "historical_three_seed_analysis_unchanged": True,
            "acceptance_status": "AVAILABLE_IDENTIFIED_CELLS_ONLY_NOT_COMPLETE_E12",
        })
        print(json.dumps({"replay_complete": True, "available_cells": replay["available_cells"], "coverage_status": replay["coverage_status"]}), flush=True)
        return
    tables = args.source_root / "legacy_vectors"
    inputs = [record(Path(__file__), "analysis_code")]
    for catalog in catalogs.values():
        inputs += [record(catalog["source_sequence_path"], "dataset_cache"), record(catalog["source_mapping_path"], "id_mapping"), record(catalog["manifest_path"], "frozen_train_catalog")]
    e01_verification = root / "results/E01/verification.json"
    prior = json.loads(e01_verification.read_text(encoding="utf-8"))
    if not prior["numerical_input_checks_passed"]:
        raise ValueError("E01 input checks have not passed")
    inputs.append(record(e01_verification, "historical_vector_alignment_checks"))
    total = sum(len(c["masks"]) * len(METRICS) * len(CONTRASTS) for c in catalogs.values())
    rows = []
    for slug, category in CATEGORIES.items():
        catalog = catalogs[slug]
        loaded = {p: {m: [] for m in METRICS} for p in ["static", *POLICIES]}
        for policy in loaded:
            for seed in SEEDS:
                path = tables / f"official_vectors_{slug}_seed{seed}_{policy}.npz"
                inputs.append(record(path, "historical_metric_vectors"))
                with np.load(path, allow_pickle=False) as z:
                    for metric in METRICS:
                        data = np.asarray(z[metric], np.float64)
                        if data.shape != (len(catalog["users"]),) or not np.all(np.isfinite(data)):
                            raise ValueError(f"Invalid vector: {path}")
                        loaded[policy][metric].append(data)
        matrices = {p: {m: np.stack(v) for m, v in md.items()} for p, md in loaded.items()}
        for group, mask in catalog["masks"].items():
            for metric in METRICS:
                for left, right in CONTRASTS:
                    row = stratum_contrast(category, metric, group, left, right, matrices[left][metric], matrices[right][metric], mask, SEEDS, args.bootstrap_samples, args.technical_rng_seed + len(rows))
                    row["alignment_status"] = "PROVISIONAL_SOURCE_RECONSTRUCTED"
                    row["catalog_coverage10"] = None
                    row["coverage_status"] = "MISSING_PREDICTION_ITEM_LISTS"
                    rows.append(row)
            pct = round(100 * len(rows) / total, 3)
            write_json(args.output / "progress.json", {"experiment": "E12", "phase": "historical_strata", "completed_units": len(rows), "total_units": total, "percent": pct, "category": category, "group": group, "updated_utc": utc()})
            print(json.dumps({"completed": len(rows), "total": total, "percent": pct, "category": category, "group": group}), flush=True)
    replay, future_inputs = future_replay(args.future_root, catalogs, args.bootstrap_samples, args.technical_rng_seed + 100000, args.output)
    inputs += future_inputs
    verification = {
        "experiment": "E12", "historical_metric_reanalysis_complete": len(rows) == total,
        "training_seeds": SEEDS, "new_model_seed_runs": 0,
        "all_catalog_boundaries_train_only": True, "cross_bins_partition_eligible_test_targets": True,
        "bins_selected_before_metric_inspection": True,
        "historical_user_alignment": "PROVISIONAL_SOURCE_RECONSTRUCTED",
        "historical_coverage_verified": False,
        "identified_future_prediction_cells": replay["available_cells"],
        "acceptance_status": "METRIC_REANALYSIS_COMPLETE_IDENTITY_AND_HISTORICAL_COVERAGE_INCOMPLETE",
        "limits": [
            " NPZ user_id/target_id E01 current-source ",
            " NPZ item list coverage hit/Recall coverage ",
            " E02 cells coverage / ",
            " checkpoints seed SD ",
            " CI nominal exploratory 95% ",
            " target eligible coverage ",
            "popularity incoming 3×3 ",
        ],
    }
    payload = {
        "experiment": "E12", "created_utc": utc(), "training_seeds": SEEDS,
        "bootstrap_samples": args.bootstrap_samples, "technical_rng_seed": args.technical_rng_seed,
        "catalogs": {slug: c["manifest"] for slug, c in catalogs.items()},
        "rows": rows, "identified_replay": {k: v for k, v in replay.items() if k not in {"paired_rows", "coverage_cells"}},
        "historical_coverage": {"value": None, "status": "MISSING_PREDICTION_ITEM_LISTS", "not_replaced_with_hit_rate": True},
        "acceptance_status": verification["acceptance_status"],
        "duration_seconds": time.perf_counter() - start,
        "runtime": {"python": sys.version, "numpy": np.__version__, "command": sys.argv},
    }
    assert all(r["users_win_mean_across_retained_seeds"] + r["users_loss_mean_across_retained_seeds"] + r["users_tie_mean_across_retained_seeds"] == r["n_users"] for r in rows)
    verification["wins_losses_ties_partition_each_group"] = True
    write_json(args.output / "tail_support_analysis.json", payload)
    write_json(args.output / "verification.json", verification)
    render(payload, verification, args.output / "RESULTS.md")
    inputs += [record(args.output / name, "analysis_output") for name in ["tail_support_analysis.json", "verification.json", "RESULTS.md", "identified_replay.json"]]
    write_json(args.output / "hash_manifest.json", {"created_utc": utc(), "files": inputs})
    print(json.dumps({"complete": True, "historical_rows": len(rows), "total_rows": total, "acceptance_status": verification["acceptance_status"], "available_identified_cells": replay["available_cells"], "elapsed_seconds": payload["duration_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
