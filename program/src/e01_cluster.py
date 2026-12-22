"""E01: paired user-cluster reanalysis of immutable historical RPG vectors.

The three training checkpoints are retained together within each user cluster.
Bootstrap RNG draws are statistical resamples, not additional training seeds.
No positive-result selection is performed. Historical files lack user IDs, so
source-reconstructed alignment is explicitly provisional.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

# Avoid an analysis job consuming every BLAS core during concurrent GPU jobs.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import numpy as np

SEEDS = [2024, 2025, 2026]
CATEGORIES = {
    "beauty": "Beauty",
    "toys_and_games": "Toys_and_Games",
    "sports_and_outdoors": "Sports_and_Outdoors",
    "cds_and_vinyl": "CDs_and_Vinyl",
}
POLICIES = ["transition_1d", "in_context_random", "global_random", "support_matched_random"]
METRICS = ["ndcg@10", "recall@10"]
CONTRASTS = [(p, "static") for p in POLICIES] + [("transition_1d", p) for p in POLICIES[1:]]
FAMILY_SIZE = len(CATEGORIES) * len(METRICS) * len(CONTRASTS)
ALPHA = 0.05
DIRECTIONAL_EPSILON = 1e-12  # Numerical cancellation is not a scientific direction.


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def file_record(path, kind):
    path = Path(path)
    return {"path": str(path.resolve()), "kind": kind, "bytes": path.stat().st_size, "sha256": sha256(path)}


def bootstrap(diff, samples, technical_seed, batch_size):
    """Multinomial grouping is exactly equivalent to iid resampling of users."""
    values = np.asarray(diff, dtype=np.float64)
    assert values.ndim == 1 and len(values) and np.all(np.isfinite(values))
    n = len(values)
    distinct, counts = np.unique(values, return_counts=True)
    probabilities = counts.astype(np.float64) / n
    rng = np.random.default_rng(technical_seed)
    distribution = np.empty(samples, dtype=np.float64)
    for start in range(0, samples, batch_size):
        size = min(batch_size, samples - start)
        grouped = rng.multinomial(n, probabilities, size=size)
        distribution[start:start + size] = (grouped @ distinct) / n
    percentiles = np.quantile(distribution, [ALPHA / 2, 1 - ALPHA / 2, ALPHA / (2 * FAMILY_SIZE), 1 - ALPHA / (2 * FAMILY_SIZE)])
    analytical_se = float(values.std(ddof=0) / np.sqrt(n))
    empirical_se = float(distribution.std(ddof=1))
    return {
        "mean": float(values.mean()),
        "ci95": [float(percentiles[0]), float(percentiles[1])],
        "bonferroni_ci": [float(percentiles[2]), float(percentiles[3])],
        "bonferroni_individual_confidence": 1 - ALPHA / FAMILY_SIZE,
        "family_size": FAMILY_SIZE,
        "bootstrap_samples": samples,
        "technical_rng_seed": technical_seed,
        "n_independent_units": n,
        "unique_difference_values": len(distinct),
        "bootstrap_sd": empirical_se,
        "analytical_empirical_distribution_se": analytical_se,
        "bootstrap_sd_over_analytical_se": None if analytical_se == 0 else empirical_se / analytical_se,
        "bootstrap_fraction_gt_zero": float(np.mean(distribution > 0)),
        "bootstrap_fraction_lt_zero": float(np.mean(distribution < 0)),
        "bootstrap_fraction_eq_zero": float(np.mean(distribution == 0)),
        "quantile_method": "numpy linear percentile",
        "expected_resamples_in_each_bonferroni_tail": samples * ALPHA / (2 * FAMILY_SIZE),
    }


def classify(ci, mean):
    if abs(mean) <= DIRECTIONAL_EPSILON:
        return "zero_mean_not_separated"
    if ci[0] > 0:
        return "separated_positive"
    if ci[1] < 0:
        return "separated_negative"
    if mean > 0:
        return "directional_positive_not_separated"
    if mean < 0:
        return "directional_negative_not_separated"
    return "zero_mean_not_separated"


def alignment_check(root, tables, out):
    repo = root / "RPG"
    source_paths = {
        "dataset_split": repo / "genrec/dataset.py",
        "dataset_cache": repo / "genrec/datasets/AmazonReviews2014/dataset.py",
        "tokenizer": repo / "genrec/models/RPG/tokenizer.py",
        "evaluator_export": repo / "bootstrap_eval.py",
        "dataset_config": repo / "genrec/datasets/AmazonReviews2014/config.yaml",
        "launch_script": root / "legacy_scripts/run_official_mechanism_vectors.ps1",
        "original_bootstrap": root / "legacy_scripts/collect_official_bootstrap_tests.py",
    }
    text = {k: (v.read_text(encoding="utf-8") if v.exists() else "") for k, v in source_paths.items()}
    source_contracts = {
        "test_one_row_each_user_in_sequence_dict_order": "for user in self.all_item_seqs:" in text["dataset_split"] and "datasets['test']['user'].append(user)" in text["dataset_split"],
        "cache_json_loaded_without_sort_or_shuffle": "all_item_seqs = json.load(f)" in text["dataset_cache"],
        "tokenizer_batched_map_one_input": "'batch_size': 1" in text["tokenizer"],
        "tokenizer_test_one_output": "'labels': [labels[-1:]]" in text["tokenizer"],
        "test_dataloader_shuffle_false": "shuffle=False" in text["evaluator_export"],
        "split_leave_one_out_default": "split: leave_one_out" in text["dataset_config"],
        "launcher_no_split_override": "--split=" not in text["launch_script"],
        "launcher_no_distributed_accelerate": "accelerate launch" not in text["launch_script"],
        "legacy_bootstrap_seed_user_concat": "all_diff = np.concatenate(concatenated)" in text["original_bootstrap"],
    }
    manifest = [file_record(p, "source") for p in source_paths.values()]
    categories = {}
    all_checks = []
    for slug, category in CATEGORIES.items():
        cache = repo / "cache/AmazonReviews2014" / category / "processed"
        sequence_file = cache / "all_item_seqs.json"
        mapping_file = cache / "id_mapping.json"
        sequences = json.loads(sequence_file.read_text(encoding="utf-8"))
        mapping = json.loads(mapping_file.read_text(encoding="utf-8"))
        users = list(sequences.keys())
        n = len(users)
        reconstructed = [{"vector_row": i, "user_id": user, "target_item_id": sequences[user][-1]} for i, user in enumerate(users)]
        reconstructed_path = out / f"reconstructed_user_order_{slug}.json"
        json_write(reconstructed_path, {
            "status": "source_reconstructed_not_observed_in_npz",
            "assumption": "Current cache and source match the historical exporter inputs and code.",
            "source_sequence_sha256": sha256(sequence_file),
            "users": reconstructed,
        })
        mapping_ok = users == list(mapping["user2id"].keys())[1:] and users == mapping["id2user"][1:]
        shapes = []
        no_ids = True
        json_means_ok = True
        metric_domain_ok = True
        ndcg_recall_consistency = True
        logs_exist = True
        for seed in SEEDS:
            for policy in ["static", *POLICIES]:
                path = tables / f"official_vectors_{slug}_seed{seed}_{policy}.npz"
                companion = path.with_suffix(".json")
                record = file_record(path, "historical_vectors")
                record.update({"category": slug, "training_seed": seed, "policy": policy})
                manifest.append(record)
                manifest.append(file_record(companion, "historical_summary"))
                summary = json.loads(companion.read_text(encoding="utf-8"))
                with np.load(path, allow_pickle=False) as z:
                    no_ids &= not any(key.lower() in {"user", "user_id", "user_ids", "target", "target_id", "target_ids"} for key in z.files)
                    shapes.append({"file": path.name, "metric_shapes": {metric: list(z[metric].shape) for metric in METRICS}, "n_examples_json": summary["n_examples"]})
                    for metric in METRICS:
                        values = np.asarray(z[metric], dtype=np.float64)
                        json_means_ok &= abs(float(values.mean()) - summary["summary"][metric]["mean"]) < 1e-12
                        metric_domain_ok &= bool(np.all(np.isfinite(values)) and np.all((values >= 0) & (values <= 1)))
                    ndcg_recall_consistency &= bool(np.array_equal(z["ndcg@10"] > 0, z["recall@10"] > 0))
                log_paths = sorted((repo / "logs/AmazonReviews2014/RPG").glob(f"rpg_official_vectors_{slug}_seed{seed}_{policy}-*.log"))
                logs_exist &= bool(log_paths)
                for log in log_paths:
                    manifest.append(file_record(log, "historical_execution_log"))
        shapes_ok = all(shape["n_examples_json"] == n and all(s == [n] for s in shape["metric_shapes"].values()) for shape in shapes)
        checks = {
            "unique_user_rows": len(set(users)) == n,
            "all_nonempty_sequences": all(len(seq) > 0 for seq in sequences.values()),
            "id_mapping_order_matches_sequence_order": mapping_ok,
            "all_policy_seed_metric_shapes_match_user_count": shapes_ok,
            "original_json_means_match_loaded_vectors": bool(json_means_ok),
            "finite_bounded_metrics": bool(metric_domain_ok),
            "ndcg_recall_nonzero_positions_agree": bool(ndcg_recall_consistency),
            "historical_logs_exist_for_all_exports": bool(logs_exist),
        }
        all_checks.extend(checks.values())
        categories[slug] = {
            "n_users": n,
            "checks": checks,
            "shapes": shapes,
            "historical_vectors_lack_user_ids": no_ids,
            "reconstructed_order_path": str(reconstructed_path),
            "reconstructed_order_sha256": sha256(reconstructed_path),
            "alignment_status": "PROVISIONAL_SOURCE_RECONSTRUCTED",
        }
        manifest.extend([file_record(sequence_file, "dataset_sequence_cache"), file_record(mapping_file, "dataset_id_mapping")])
    if not all(source_contracts.values()) or not all(all_checks):
        raise RuntimeError("Input/source consistency check failed; stop rather than compute misaligned comparisons.")
    verification = {
        "experiment": "E01",
        "source_contract_checks": source_contracts,
        "categories": categories,
        "numerical_input_checks_passed": True,
        "user_alignment_status": "PROVISIONAL_SOURCE_RECONSTRUCTED",
        "historical_identity_binding_verified": False,
        "acceptance_status": "REANALYSIS_COMPLETED_ALIGNMENT_PROVISIONAL",
        "limits": [
            "Historical NPZ files do not save user IDs or target IDs, nor the actual exporter source/cache hashes.",
            "Shape, current split/tokenizer/loader contracts, cache/user-order checks and historical logs support alignment but cannot prove the historical row identities.",
            "A fresh export with explicit user/target IDs and split/source/checkpoint hashes is required to close identity provenance.",
            "User-cluster intervals condition on the retained three checkpoints; they do not quantify population uncertainty over training seeds.",
            "Percentile bootstrap intervals and Bonferroni coverage are approximate; finite Monte Carlo tail error remains.",
        ],
    }
    return verification, manifest


def render(payload, verification, path):
    rows = payload["rows"]
    lines = [
        "# E01 Audit Summary",
        "",
        "** provisional **",
        "",
        " 3 seed concatenate 3 seed seed bootstrap ",
        "",
        f" seed {SEEDS} {payload['bootstrap_samples']:,} RNG 4 × 2 × 7 = {FAMILY_SIZE} seed null ",
        "",
        "95% CI checkpoint 56 Bonferroni percentile CI Bootstrap p ",
        "",
        "## ",
        "",
        "| | | − | | 95% CI | concat 95% CI | Bonferroni CI | seed SD | seeds | claim 95% / |",
        "|---|---|---|---:|---|---|---|---:|---:|---|",
    ]
    for row in rows:
        fmt = lambda ci: f"[{ci[0]:+.7f}, {ci[1]:+.7f}]"
        lines.append(f"| {row['category']} | {row['metric']} | {row['left']} − {row['right']} | {row['cluster']['mean']:+.7f} | {fmt(row['cluster']['ci95'])} | {fmt(row['concat']['ci95'])} | {fmt(row['cluster']['bonferroni_ci'])} | {row['seed_delta_sample_sd']:.7f} | {row['positive_seed_count']}/3 | {row['claim95']} / {row['claim_family']} |")
    lines += ["", "## Transition null ", "", "| | | Transition−static | 3 null 95% | null | |", "|---|---|---|---|---|---|"]
    for c in payload["claim_ladder"]:
        lines.append(f"| {c['category']} | {c['metric']} | {c['transition_vs_static_claim95']} | {c['separated_above_all_nulls95']} | {c['separated_above_all_nulls_family']} | {c['ladder95']} / {c['ladder_family']} |")
    lines += [
        "",
        " null null ",
        "",
        "## seed ",
        "",
        "| | | | seed 2024 | seed 2025 | seed 2026 | ±seed SD | ±seed SD |",
        "|---|---|---|---:|---:|---:|---|---|",
    ]
    for row in rows:
        d = row["seed_deltas"]
        lines.append(f"| {row['category']} | {row['metric']} | {row['left']} − {row['right']} | {d[0]:+.7f} | {d[1]:+.7f} | {d[2]:+.7f} | {row['left_seed_mean']:.7f} ± {row['left_seed_sample_sd']:.7f} | {row['right_seed_mean']:.7f} ± {row['right_seed_sample_sd']:.7f} |")
    lines += ["", "## ", ""]
    for slug, category in verification["categories"].items():
        lines.append(f"- {slug} {category['n_users']:,} 15 policy/seed ")
    lines += ["", " leave-one-out test tokenizer test DataLoader shuffle=False id_mapping summary SHA256 ", ""]
    for limit in verification["limits"]:
        lines.append("- " + limit)
    lines += ["", " seed ", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[2] / "third_party")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "results" / "E01")
    parser.add_argument("--bootstrap-samples", type=int, default=100000)
    parser.add_argument("--bootstrap-rng-seed", type=int, default=20261001)
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()
    if args.bootstrap_samples < 10000:
        parser.error("At least 10,000 bootstrap draws are required.")
    start = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    tables = args.source_root / "legacy_vectors"
    verification, manifest = alignment_check(args.source_root, tables, args.output)
    historical_path = tables / "official_paired_bootstrap.json"
    historical = json.loads(historical_path.read_text(encoding="utf-8"))
    manifest.append(file_record(historical_path, "original_concat_results"))
    historical_index = {(r["category_slug"], r["method_key"], m): s for r in historical["rows"] for m, s in r["metrics"].items()}
    rows = []
    manifest.append(file_record(Path(__file__), "reanalysis_code"))
    total = FAMILY_SIZE
    for slug, category in CATEGORIES.items():
        loaded = {}
        for policy in ["static", *POLICIES]:
            for seed in SEEDS:
                with np.load(tables / f"official_vectors_{slug}_seed{seed}_{policy}.npz", allow_pickle=False) as data:
                    loaded[policy, seed] = {m: np.asarray(data[m], dtype=np.float64) for m in METRICS}
        for metric in METRICS:
            for left, right in CONTRASTS:
                a = np.stack([loaded[left, seed][metric] for seed in SEEDS])
                b = np.stack([loaded[right, seed][metric] for seed in SEEDS])
                paired = a - b
                user_average = paired.mean(axis=0)
                index = len(rows)
                cluster = bootstrap(user_average, args.bootstrap_samples, args.bootstrap_rng_seed + index * 2, args.batch_size)
                concat = bootstrap(paired.reshape(-1), args.bootstrap_samples, args.bootstrap_rng_seed + index * 2 + 1, args.batch_size)
                assert abs(cluster["mean"] - concat["mean"]) < 1e-12
                seed_deltas = paired.mean(axis=1)
                row = {
                    "category": category, "category_slug": slug, "metric": metric,
                    "left": left, "right": right, "training_seeds": SEEDS,
                    "n_users": a.shape[1], "n_seed_user_rows": int(paired.size),
                    "left_seed_means": a.mean(axis=1).tolist(),
                    "right_seed_means": b.mean(axis=1).tolist(),
                    "left_seed_mean": float(a.mean(axis=1).mean()),
                    "right_seed_mean": float(b.mean(axis=1).mean()),
                    "left_seed_sample_sd": float(a.mean(axis=1).std(ddof=1)),
                    "right_seed_sample_sd": float(b.mean(axis=1).std(ddof=1)),
                    "seed_deltas": seed_deltas.tolist(),
                    "seed_delta_sample_sd": float(seed_deltas.std(ddof=1)),
                    "positive_seed_count": int(np.sum(seed_deltas > DIRECTIONAL_EPSILON)),
                    "negative_seed_count": int(np.sum(seed_deltas < -DIRECTIONAL_EPSILON)),
                    "cluster": cluster, "concat": concat,
                    "claim95": classify(cluster["ci95"], cluster["mean"]),
                    "claim_family": classify(cluster["bonferroni_ci"], cluster["mean"]),
                    "concat_claim95": classify(concat["ci95"], concat["mean"]),
                    "alignment_status": "PROVISIONAL_SOURCE_RECONSTRUCTED",
                }
                if right == "static":
                    old = historical_index[slug, left, metric]
                    assert abs(old["mean"] - cluster["mean"]) < 1e-12
                    row["historical_concat5000"] = old
                rows.append(row)
                print(json.dumps({"event": "contrast_complete", "complete": len(rows), "total": total, "percent": round(100 * len(rows) / total, 2), "category": slug, "metric": metric, "contrast": [left, right], "delta": cluster["mean"], "claim95": row["claim95"], "claim_family": row["claim_family"]}), flush=True)
    ladder = []
    for slug, category in CATEGORIES.items():
        for metric in METRICS:
            group = [r for r in rows if r["category_slug"] == slug and r["metric"] == metric]
            static = next(r for r in group if r["left"] == "transition_1d" and r["right"] == "static")
            nulls = [r for r in group if r["left"] == "transition_1d" and r["right"] != "static"]
            all95 = all(r["cluster"]["ci95"][0] > 0 for r in nulls)
            allfamily = all(r["cluster"]["bonferroni_ci"][0] > 0 for r in nulls)
            directional = static["cluster"]["mean"] > DIRECTIONAL_EPSILON
            def level(separated_static, separated_nulls):
                if separated_static and separated_nulls:
                    return "L2_policy_residual_separated"
                if separated_static:
                    return "L1_above_static_not_all_nulls"
                if directional:
                    return "L0_directional_only"
                return "L0_no_positive_static_evidence"
            strongest = max((next(r for r in group if r["left"] == p and r["right"] == "static") for p in POLICIES[1:]), key=lambda r: r["left_seed_mean"])
            ladder.append({
                "category": category, "category_slug": slug, "metric": metric,
                "transition_vs_static_claim95": static["claim95"],
                "transition_vs_static_claim_family": static["claim_family"],
                "separated_above_all_nulls95": all95,
                "separated_above_all_nulls_family": allfamily,
                "strongest_observed_null_descriptive_only": strongest["left"],
                "ladder95": level(static["cluster"]["ci95"][0] > 0, all95),
                "ladder_family": level(static["cluster"]["bonferroni_ci"][0] > 0, allfamily),
            })
    payload = {
        "experiment": "E01", "created_at_utc": utc_now(),
        "completed_numerical_analysis": True,
        "acceptance_status": "REANALYSIS_COMPLETED_ALIGNMENT_PROVISIONAL",
        "bootstrap_unit": "user, retaining all three checkpoint outcomes as one cluster",
        "estimand": "mean paired metric difference, averaged equally over retained three training checkpoints",
        "training_seeds": SEEDS, "training_seed_selection": "all historical available checkpoints; no positive-seed selection",
        "new_training_seeds_run": 0,
        "bootstrap_samples": args.bootstrap_samples, "technical_rng_base_seed": args.bootstrap_rng_seed,
        "directional_numerical_epsilon": DIRECTIONAL_EPSILON,
        "multiple_comparison_family": {"size": FAMILY_SIZE, "alpha": ALPHA, "categories": list(CATEGORIES), "metrics": METRICS, "contrasts": CONTRASTS, "method": "Bonferroni adjusted marginal percentile bootstrap intervals; approximate family coverage"},
        "bootstrap_pairing": "pairing within users/policies/checkpoints preserved; marginal contrast bootstrap draws need not share indices for Bonferroni validity",
        "rows": rows, "claim_ladder": ladder,
        "claim_counts95": dict(Counter(r["claim95"] for r in rows)),
        "claim_counts_family": dict(Counter(r["claim_family"] for r in rows)),
        "claim_change_concat_to_cluster": [
            {"category": r["category_slug"], "metric": r["metric"], "contrast": [r["left"], r["right"]], "old_concat_claim95": r["concat_claim95"], "new_cluster_claim95": r["claim95"]}
            for r in rows if r["claim95"] != r["concat_claim95"]
        ],
        "duration_seconds": time.perf_counter() - start,
        "runtime": {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(), "command": sys.argv},
        "limits": verification["limits"],
    }
    verification["numerical_analysis"] = {
        "all_56_comparisons_computed": len(rows) == FAMILY_SIZE,
        "means_match_legacy_and_concat": True,
        "all_bootstrap_variance_checks_within_3percent": all(r["cluster"]["bootstrap_sd_over_analytical_se"] is None or abs(r["cluster"]["bootstrap_sd_over_analytical_se"] - 1) < 0.03 for r in rows),
        "all_measured_seeds_retained": True,
        "no_training_or_performance_selection": True,
    }
    json_write(args.output / "cluster_bootstrap.json", payload)
    json_write(args.output / "verification.json", verification)
    render(payload, verification, args.output / "RESULTS.md")
    manifest.extend(file_record(args.output / p, "analysis_output") for p in ["cluster_bootstrap.json", "verification.json", "RESULTS.md"])
    json_write(args.output / "hash_manifest.json", {"created_at_utc": utc_now(), "files": manifest})
    print(json.dumps({"complete": True, "acceptance_status": payload["acceptance_status"], "comparisons": len(rows), "claim_counts95": payload["claim_counts95"], "claim_counts_family": payload["claim_counts_family"], "elapsed_seconds": payload["duration_seconds"], "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
