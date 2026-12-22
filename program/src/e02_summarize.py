"""One-pass resumable CPU validation/paired analysis for the E02 GPU matrix.

Writes only E02/analysis. There is no wait loop and no selection on positive
performance. Repeated invocations analyze new completed, identity-bound cells.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).resolve().parents[2] / "third_party"
SEEDS = [2024, 2025, 2026]
CATEGORIES = ["Beauty", "Toys_and_Games", "Sports_and_Outdoors", "CDs_and_Vinyl"]
POLICIES = ["transition", "context", "global", "support"]
METRICS = ["ndcg@10", "recall@10"]
MODES = ["max", "penalized_max", "logsumexp", "mean"]
LANES = ["full-path", "score-only"]
FAMILY = 4 * 3 * 4 * 2 * 4 * 2  # Fixed upper family, including planned unused cells.
MAX_LOOKS = 3
ALPHA = 0.05
EPS = 1e-12
LAMBDA_GRID = [0.0, 0.01, 0.05, 0.1, 0.2]


def utc():
    return datetime.now(timezone.utc).isoformat()


def dump(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def expected_cells(seed):
    cells = []
    for category in CATEGORIES:
        cells.append((seed, "full-path", category, 1, "static", "max"))
        for maximum in [2, 4, 8]:
            for policy in POLICIES:
                for mode in MODES:
                    cells.append((seed, "full-path", category, maximum, policy, mode))
        for maximum in [2, 8]:
            for policy in POLICIES:
                for mode in ["max", "penalized_max"]:
                    cells.append((seed, "score-only", category, maximum, policy, mode))
    assert len(cells) == 260
    return cells


def cell_name(key):
    seed, lane, category, maximum, policy, mode = key
    return f"seed{seed}/{lane}/{category}/m{maximum}_{policy}_{mode}_test"


def cached_dataset(category):
    repo = SOURCE / "RPG"
    folder = repo / "cache/AmazonReviews2014" / category / "processed"
    sequence_path, mapping_path = folder / "all_item_seqs.json", folder / "id_mapping.json"
    sequences = json.loads(sequence_path.read_text(encoding="utf-8"))
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    users = np.asarray(list(sequences))
    targets = np.asarray([mapping["item2id"][seq[-1]] for seq in sequences.values()], np.int64)
    n_items = len(mapping["id2item"])
    pop, incoming = np.zeros(n_items, np.int64), np.zeros(n_items, np.int64)
    for seq in sequences.values():
        ids = [mapping["item2id"][item] for item in seq[:-2]]
        np.add.at(pop, ids, 1)
        np.add.at(incoming, ids[1:], 1)
    return {"users": users, "targets": targets, "mapping": mapping, "n_items": n_items,
            "popularity": pop, "incoming": incoming,
            "sequence_sha256": digest(sequence_path), "mapping_sha256": digest(mapping_path)}


def validate_cloud(folder, dataset):
    path = folder / "clouds.npz"
    if not path.exists():
        raise ValueError("Completed cell has no cloud snapshot")
    with np.load(path, allow_pickle=False) as z:
        base, mask = np.asarray(z["base"], np.int64), np.asarray(z["mask"], bool)
        clouds = {p: np.asarray(z[p], np.int64) for p in POLICIES}
    n = dataset["n_items"]
    if base.ndim != 2 or base.shape[0] != n or mask.ndim != 2 or mask.shape[0] != n:
        raise ValueError("Cloud/base/mask shape mismatch")
    if mask[0].any() or not mask[1:, 0].all():
        raise ValueError("Padding item must be invalid; real base coordinates must be valid")
    if not np.all((base[1:] >= 0) & (base[1:] < 256)):
        raise ValueError("Illegal base codebook coordinate")
    quantizer_path = SOURCE / "RPG/cache/AmazonReviews2014" / folder.name / "processed" / f"text-embedding-3-large_OPQ{base.shape[1]},IVF1,PQ{base.shape[1]}x8.sem_ids"
    quantized = json.loads(quantizer_path.read_text(encoding="utf-8"))
    canonical_base = np.zeros_like(base)
    for item, code in quantized.items():
        canonical_base[dataset["mapping"]["item2id"][item]] = code
    if not np.array_equal(canonical_base, base):
        raise ValueError("Saved base cloud differs from actual frozen quantizer cache")
    base_owners = defaultdict(set)
    for item in range(1, n):
        base_owners[tuple(base[item])].add(item)
    audit = {"clouds_file_sha256": digest(path), "n_items_nonpadding": n - 1,
             "max_saved_slots": mask.shape[1], "base_collision_items": sum(len(ids) for ids in base_owners.values() if len(ids) > 1),
             "base_collision_policy": "native base ambiguities reported; no new alternate may bind another item",
             "per_maximum": {}, "policies": {}}
    for policy, cloud in clouds.items():
        if cloud.shape != (*mask.shape, base.shape[1]) or not np.array_equal(cloud[:, 0], base):
            raise ValueError(f"Base cloud identity/shape mismatch: {policy}")
        if not np.all((cloud[mask] >= 0) & (cloud[mask] < 256)):
            raise ValueError(f"Illegal codebook coordinate: {policy}")
        alt_owners = {}
        actual = np.zeros(n, np.int64)
        for item in range(1, n):
            valid = cloud[item, mask[item]]
            tuples = [tuple(code) for code in valid]
            actual[item] = len(set(tuples))
            if actual[item] != len(tuples):
                raise ValueError(f"Duplicate effective coordinate: {policy} item={item}")
            for code in tuples[1:]:
                if base_owners.get(code, set()) - {item}:
                    raise ValueError(f"Alternate binds another item's complete base code: {policy} item={item}")
                if code in alt_owners and alt_owners[code] != item:
                    raise ValueError(f"Alternate code shared by different owners: {policy}")
                alt_owners[code] = item
        if not np.array_equal(actual, mask.sum(axis=1)):
            raise ValueError("Effective coordinate count differs from shared per-item mask")
        audit["policies"][policy] = {
            "distinct_effective_coordinates": True, "complete_code_owner_legality": True,
            "effective_count_matches_shared_mask": True, "recipient_count": int((actual[1:] > 1).sum()),
            "valid_masked_coordinate_count": int(actual.sum()), "other_owner_alternate_collisions": 0,
        }
    for maximum in [1, 2, 4, 8]:
        if maximum > mask.shape[1]:
            continue
        valid = mask[:, :maximum]
        counts = valid.sum(axis=1)
        recipients = np.flatnonzero(counts > 1)
        same_support = np.stack([dataset["popularity"][recipients], dataset["incoming"][recipients]], axis=1)
        audit["per_maximum"][str(maximum)] = {
            "effective_m_i_histogram": dict(Counter(counts[1:].tolist())),
            "recipients": len(recipients), "recipient_item_ids_sha256": hashlib.sha256(recipients.tobytes()).hexdigest(),
            "recipient_pop_incoming_support_sha256": hashlib.sha256(same_support.tobytes()).hexdigest(),
            "exact_target_mask_recipient_support_matching_between_policies": True,
            "matching_scope": "shared recipient item identity and effective m_i; train popularity/incoming supports of recipients identical; not a claim of donor-geometry matching",
            "masked_padding_slots": int(valid[1:].size - valid[1:].sum()),
            "padding_counted_as_effective": False,
            "heterogeneous_effective_sizes": len(set(counts[1:].tolist())) > 1,
        }
    return audit, base, mask, clouds


def identify_test(path, key, dataset, cloud_bundle, file_hash_cache):
    metadata_path = path.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    identity = metadata["identity"]
    seed, lane, category, maximum, policy, mode = key
    expected = {"category": category, "seed": seed, "experiment": "E02", "maximum": maximum,
                "policy": policy, "mode": mode, "path": "full-path" if lane == "full-path" else "score-only-static-graph"}
    if any(identity.get(k) != v for k, v in expected.items()):
        raise ValueError("Filename/lane/model identity disagreement")
    if identity["split_sha256"] != dataset["sequence_sha256"] or identity["mapping_sha256"] != dataset["mapping_sha256"]:
        raise ValueError("Dataset cache hash disagrees")
    for field, file_field in [("checkpoint_sha256", "checkpoint")]:
        actual_path = Path(identity[file_field])
        if actual_path not in file_hash_cache:
            file_hash_cache[actual_path] = digest(actual_path)
        if file_hash_cache[actual_path] != identity[field]:
            raise ValueError(f"{field} no longer binds actual checkpoint")
    quantizer = SOURCE / "RPG/cache/AmazonReviews2014" / category / "processed" / f"text-embedding-3-large_OPQ{cloud_bundle[1].shape[1]},IVF1,PQ{cloud_bundle[1].shape[1]}x8.sem_ids"
    if quantizer not in file_hash_cache:
        file_hash_cache[quantizer] = digest(quantizer)
    if file_hash_cache[quantizer] != identity["quantizer_sha256"]:
        raise ValueError("Quantizer hash no longer binds actual cache")
    sources = {"scorer_source_sha256": SOURCE / "RPG/genrec/models/RPG/model.py",
               "audit_source_sha256": ROOT / "program/src/rpg_audit.py"}
    for field, source_path in sources.items():
        if source_path not in file_hash_cache:
            file_hash_cache[source_path] = digest(source_path)
        if file_hash_cache[source_path] != identity[field]:
            raise ValueError(f"{field} no longer binds executed source")
    actual_hash = digest(path)
    if actual_hash != metadata["npz_sha256"]:
        raise ValueError("Prediction NPZ hash mismatch")
    audit, base, mask, clouds = cloud_bundle
    cloud = clouds["transition" if policy == "static" else policy][:, :maximum]
    valid = mask[:, :maximum]
    cloud_hash = hashlib.sha256(cloud.tobytes() + valid.tobytes()).hexdigest()
    if cloud_hash != identity["mask_cloud_hash"]:
        raise ValueError("Test cell effective cloud/mask differs from saved snapshot")
    chosen = float(metadata["summary"]["selected_lambda"])
    if identity["lambda_grid"] != LAMBDA_GRID or chosen not in LAMBDA_GRID or (mode != "penalized_max" and chosen != 0):
        raise ValueError("Invalid validation-only lambda selection metadata")
    # Check actual validation summaries before permitting the selection claim.
    lambdas = LAMBDA_GRID if mode == "penalized_max" else [0.0]
    val_scores = []
    for lam in lambdas:
        val_path = path.parent / f"m{maximum}_{policy}_{mode}_lambda{lam:g}_val.json"
        val_meta = json.loads(val_path.read_text(encoding="utf-8"))
        vi = val_meta["identity"]
        if vi != {**identity, "split": "val", "lambda": lam}:
            raise ValueError("Validation/test model-cloud identity mismatch")
        val_npz = val_path.with_suffix(".npz")
        if digest(val_npz) != val_meta["npz_sha256"]:
            raise ValueError("Validation NPZ hash mismatch")
        val_scores.append((float(val_meta["summary"]["ndcg@10"]), -lam, lam))
    if max(val_scores)[2] != chosen:
        raise ValueError("Lambda not selected by validation N10 with smallest-lambda tie break")
    with np.load(path, allow_pickle=False) as z:
        if not all(k in z for k in ["user_id", "target_id", "predictions", *METRICS]):
            raise ValueError("Explicit IDs/predictions missing")
        user = z["user_id"].astype(str)
        if len(set(user.tolist())) != len(user) or set(user.tolist()) != set(dataset["users"].tolist()):
            raise ValueError("Test user identity set disagreement")
        where = {u: i for i, u in enumerate(user)}
        order = np.asarray([where[u] for u in dataset["users"]], np.int64)
        target = np.asarray(z["target_id"], np.int64)[order]
        pred = np.asarray(z["predictions"], np.int64)[order]
        if not np.array_equal(target, dataset["targets"]) or pred.shape != (len(user), 10):
            raise ValueError("Target identity or ranking shape mismatch")
        if not np.all((pred >= 1) & (pred < dataset["n_items"])) or np.any(np.diff(np.sort(pred, axis=1), axis=1) == 0):
            raise ValueError("Invalid/duplicate predicted item ID")
        hit = pred == target[:, None]
        derived = {"ndcg@10": (hit / np.log2(np.arange(1, 11) + 1)).sum(axis=1), "recall@10": hit.any(axis=1).astype(np.float64)}
        for metric in METRICS:
            values = np.asarray(z[metric], np.float64)[order]
            if not np.allclose(values, derived[metric], atol=1e-8, rtol=1e-7) or abs(float(values.mean()) - float(metadata["summary"][metric])) > 1e-8:
                raise ValueError(f"Stored {metric}/summary differs from true prediction ranking")
    return {"key": list(key), "npz_path": str(path), "json_path": str(metadata_path),
            "npz_sha256": actual_hash, "json_sha256": digest(metadata_path),
            "identity": identity, "summary": metadata["summary"],
            "explicit_user_target_ranking_verified": True,
            "validation_only_selection_verified": True,
            "selected_lambda": chosen, "effective_size_audit": audit["per_maximum"][str(maximum)]}


def load_metrics(cell, dataset):
    with np.load(cell["npz_path"], allow_pickle=False) as z:
        ids = z["user_id"].astype(str)
        where = {u: i for i, u in enumerate(ids)}
        order = np.asarray([where[u] for u in dataset["users"]], np.int64)
        return {metric: np.asarray(z[metric], np.float64)[order] for metric in METRICS}


def ci_class(mean, bounds):
    if abs(mean) <= EPS:
        return "zero_mean_not_separated"
    if bounds[0] > 0:
        return "separated_positive"
    if bounds[1] < 0:
        return "separated_negative"
    return "directional_positive_not_separated" if mean > 0 else "directional_negative_not_separated"


def bootstrap_user_diff(user_diff, samples, technical_seed):
    n = len(user_diff)
    values, counts = np.unique(user_diff, return_counts=True)
    if len(values) == 1:
        distribution = np.full(samples, values[0])
    else:
        rng = np.random.default_rng(technical_seed)
        distribution = np.empty(samples)
        for a in range(0, samples, 1024):
            b = min(samples, a + 1024)
            distribution[a:b] = rng.multinomial(n, counts / n, size=b-a) @ values / n
    tail = ALPHA / (2 * FAMILY * MAX_LOOKS)
    ci = np.quantile(distribution, [0.025, 0.975]).tolist()
    family_ci = np.quantile(distribution, [tail, 1 - tail]).tolist()
    mean = float(np.mean(user_diff))
    # A conservative simultaneous check that does not rely on resolving sparse MC tails.
    radius = math.sqrt(2 * math.log(2 * FAMILY * MAX_LOOKS / ALPHA) / n)
    bounded_ci = [max(-1.0, mean - radius), min(1.0, mean + radius)]
    expected_tail = samples * tail
    mc_resolved = expected_tail >= 20
    return {"mean": mean, "ci95": ci, "claim95": ci_class(mean, ci),
            "family_look_adjusted_percentile_ci": family_ci,
            "family_percentile_claim_descriptive": ci_class(mean, family_ci),
            "family_percentile_claim_formal": "UNRESOLVED_MONTE_CARLO_TAIL" if not mc_resolved else ci_class(mean, family_ci),
            "mc_tail_resolved": mc_resolved, "expected_draws_each_adjusted_tail": expected_tail,
            "minimum_expected_draws_tail_resolution_rule": 20,
            "family_size": FAMILY, "maximum_formal_looks": MAX_LOOKS,
            "bounded_hoeffding_simultaneous_ci": bounded_ci,
            "bounded_hoeffding_claim": ci_class(mean, bounded_ci),
            "bounded_ci_assumption": "iid sampled users; paired per-user metrics lie in [-1,1]; fixed retained checkpoints",
            "bootstrap_samples": samples, "technical_rng_seed": technical_seed,
            "bootstrap_unit": "user, retaining all selected checkpoint outcomes in each resampled cluster",
            "checkpoint_uncertainty": "conditional on retained training checkpoints; not a training-seed CI"}


def analyze_contrast(key, selected_seeds, validated, dataset, samples, formal_look, source_hash):
    lane, category, maximum, mode, right, metric = key
    left_cells = [validated[(s, lane, category, maximum, "transition", mode)] for s in selected_seeds]
    if right == "static":
        right_cells = [validated[(s, "full-path", category, 1, "static", "max")] for s in selected_seeds]
    else:
        right_cells = [validated[(s, lane, category, maximum, right, mode)] for s in selected_seeds]
    a = np.stack([load_metrics(c, dataset)[metric] for c in left_cells])
    b = np.stack([load_metrics(c, dataset)[metric] for c in right_cells])
    for left, control in zip(left_cells, right_cells):
        for field in ["checkpoint_sha256", "split_sha256", "mapping_sha256", "quantizer_sha256", "native_budget", "temperature", "scorer_source_sha256", "audit_source_sha256"]:
            if left["identity"][field] != control["identity"][field]:
                raise ValueError(f"Comparison differs in frozen model/data/budget: {field}")
        if right != "static" and left["effective_size_audit"] != control["effective_size_audit"]:
            raise ValueError("Same-M policy/null recipient/effective-size/support discrepancy")
    differences = a - b
    user_diff = differences.mean(axis=0)
    seed_deltas = differences.mean(axis=1)
    seed_rng = int(hashlib.sha256(json.dumps(key).encode()).hexdigest()[:8], 16)
    stat = bootstrap_user_diff(user_diff, samples, seed_rng)
    return {
        "lane": lane, "category": category, "maximum": maximum, "mode": mode,
        "left": "transition", "right": right, "metric": metric,
        "training_seeds": selected_seeds, "n_users": len(user_diff),
        "left_seed_means": a.mean(axis=1).tolist(), "right_seed_means": b.mean(axis=1).tolist(),
        "left_mean": float(a.mean()), "right_mean": float(b.mean()),
        "left_seed_sample_sd": None if len(selected_seeds) < 2 else float(a.mean(axis=1).std(ddof=1)),
        "right_seed_sample_sd": None if len(selected_seeds) < 2 else float(b.mean(axis=1).std(ddof=1)),
        "seed_differences": seed_deltas.tolist(), "seed_delta_sample_sd": None if len(selected_seeds) < 2 else float(seed_deltas.std(ddof=1)),
        "wins_users": int((user_diff > EPS).sum()), "losses_users": int((user_diff < -EPS).sum()),
        "ties_users": int((np.abs(user_diff) <= EPS).sum()),
        "statistics": stat, "formal_look": formal_look,
        "inference_status": "COMPLETED_MATRIX_SEED_LOOK" if formal_look else "EXPLORATORY_PARTIAL_MATRIX_NO_STOP_DECISION",
        "same_M_matching_scope": "exact effective m_i/recipient/train support for three nulls; M1 static is the declared baseline rather than matched capacity",
        "static_baseline_origin": "full-path m1 static equals native frozen static graph; reused for both lanes",
        "provenance": {"summarizer_source_sha256": source_hash, "left_inputs": left_cells, "right_inputs": right_cells},
    }


def render(payload, path):
    lines = ["# E02 Audit Summary", "", f" **{payload['acceptance_status']}** ",
             "", f" test cells {payload['validated_test_cells']} seed {payload['complete_matrix_seeds']} seed full-path 196 + score-only 64 = 260 cells ",
             "", f" {payload['available_analyzed_contrasts']} bootstrap {payload['pending_available_contrasts']} ",
             "", " NPZ JSON user/target /mask owner / validation-only lambda ",
             "", " 768 3 seed exploratory checkpoint ",
             "", f" {payload['bootstrap_samples']:,} bootstrap / {payload['bootstrap_samples']*ALPHA/(2*FAMILY*MAX_LOOKS):.2f} 20 family percentile Monte Carlo [-1,1] Hoeffding simultaneous CI ",
             "", "## ", "", "| | | M | | | | | 95% CI | nominal claim | MC |", "|---|---|---:|---|---|---|---:|---|---|---|"]
    for row in payload["rows"]:
        st = row["statistics"]
        lines.append(f"| {row['lane']} | {row['category']} | {row['maximum']} | {row['mode']} | {row['right']} | {row['metric']} | {st['mean']:+.7f} | [{st['ci95'][0]:+.7f}, {st['ci95'][1]:+.7f}] | {st['claim95']} | {st['family_percentile_claim_formal']} |")
    if not payload["rows"]:
        lines += ["", " transition "]
    lines += ["", "## ", "", " matrix / Transition ",
              "", f" test receipts {len(payload['missing_test_receipts'])} {len(payload['validation_errors'])} {payload['pending_available_contrasts']} ",
              "", " source/hash summary.json GPU STATE ", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=ROOT / "results/E02")
    parser.add_argument("--output", type=Path, default=ROOT / "results/E02/analysis")
    parser.add_argument("--bootstrap-samples", type=int, choices=[100000, 200000, 2000000], default=200000)
    parser.add_argument("--max-new-contrasts", type=int, default=64)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    seed_folders = sorted(p for p in args.input_root.glob("seed*") if p.is_dir() and re.fullmatch(r"seed\d+", p.name))
    active_seeds = [int(p.name[4:]) for p in seed_folders] or [2024]
    if any(s not in SEEDS for s in active_seeds) or len(active_seeds) > 3:
        raise ValueError("At most fixed three model seeds allowed")
    datasets = {category: cached_dataset(category) for category in CATEGORIES}
    source_hash = digest(Path(__file__))
    validated, errors, missing, cloud_cache, file_hash_cache = {}, [], [], {}, {}
    cloud_audits = {}
    for seed in active_seeds:
        for key in expected_cells(seed):
            path = args.input_root / (cell_name(key) + ".npz")
            companion = path.with_suffix(".json")
            if not path.exists() or not companion.exists():
                missing.append(cell_name(key))
                continue
            _, lane, category, maximum, policy, mode = key
            folder_key = (seed, lane, category)
            try:
                if folder_key not in cloud_cache:
                    cloud_cache[folder_key] = validate_cloud(path.parent, datasets[category])
                    cloud_audits["/".join(map(str, folder_key))] = cloud_cache[folder_key][0]
                verified = identify_test(path, key, datasets[category], cloud_cache[folder_key], file_hash_cache)
                validated[key] = verified
            except Exception as exc:
                errors.append({"cell": cell_name(key), "error": str(exc), "error_type": type(exc).__name__})
    complete_seeds = [s for s in active_seeds if all(k in validated for k in expected_cells(s))]
    formal_look = len(complete_seeds)
    cache_dir = args.output / "contrast_cache"
    rows, pending, new = [], [], 0
    for lane in LANES:
        maxima = [2, 4, 8] if lane == "full-path" else [2, 8]
        modes = MODES if lane == "full-path" else ["max", "penalized_max"]
        for category in CATEGORIES:
            for maximum in maxima:
                for mode in modes:
                    for right in ["static", "context", "global", "support"]:
                        pair_seeds = [s for s in (complete_seeds or active_seeds)
                                      if (s, lane, category, maximum, "transition", mode) in validated and
                                      ((s, "full-path", category, 1, "static", "max") if right == "static" else (s, lane, category, maximum, right, mode)) in validated]
                        if not pair_seeds:
                            continue
                        for metric in METRICS:
                            key = (lane, category, maximum, mode, right, metric)
                            inputs = [[validated[(s, lane, category, maximum, "transition", mode)]["npz_sha256"],
                                       validated[((s, "full-path", category, 1, "static", "max") if right == "static" else (s, lane, category, maximum, right, mode))]["npz_sha256"]] for s in pair_seeds]
                            analysis_identity = {"key": key, "seeds": pair_seeds, "inputs": inputs,
                                                 "samples": args.bootstrap_samples, "source_sha256": source_hash, "formal_look": formal_look}
                            cache_path = cache_dir / (fingerprint(analysis_identity) + ".json")
                            if cache_path.exists():
                                row = json.loads(cache_path.read_text(encoding="utf-8"))["row"]
                            elif new < args.max_new_contrasts:
                                try:
                                    row = analyze_contrast(key, pair_seeds, validated, datasets[category], args.bootstrap_samples, formal_look, source_hash)
                                except Exception as exc:
                                    errors.append({"contrast": list(key), "error": str(exc), "error_type": type(exc).__name__})
                                    continue
                                dump(cache_path, {"analysis_identity": analysis_identity, "row": row})
                                new += 1
                                print(json.dumps({"event": "contrast_analyzed", "new_this_pass": new, "key": key, "training_seeds": pair_seeds, "claim95": row["statistics"]["claim95"]}), flush=True)
                            else:
                                pending.append(list(key))
                                continue
                            rows.append(row)
    expected_primary_contrasts = 512  # Actual full-path/score-only matrix; 768 family stays fixed.
    complete = bool(complete_seeds) and len(rows) == expected_primary_contrasts and not errors and not pending
    status = "FULL_MATRIX_EXECUTION_AND_PAIRED_ANALYSIS_VALIDATED" if complete else (
        "VALIDATION_FAILED_OR_REPAIR_REQUIRED" if errors else
        "MISSING_COMPLETE_MATRIX_OR_STATISTICAL_CELLS")
    payload = {
        "experiment": "E02", "created_utc": utc(), "active_training_seeds": active_seeds,
        "complete_matrix_seeds": complete_seeds, "formal_completed_matrix_look": formal_look,
        "maximum_training_seeds": 3, "new_training_seeds_run": 0,
        "predeclared_test_cells_per_seed": {"full_path": 196, "score_only": 64, "total": 260},
        "fixed_comparison_family": FAMILY, "maximum_formal_looks": MAX_LOOKS,
        "actual_expected_primary_contrasts": expected_primary_contrasts,
        "validated_test_cells": len(validated), "missing_test_receipts": missing,
        "cloud_audits": cloud_audits, "validation_errors": errors,
        "available_analyzed_contrasts": len(rows), "new_contrasts_this_pass": new,
        "pending_available_contrasts": len(pending), "pending_contrast_keys": pending,
        "bootstrap_samples": args.bootstrap_samples,
        "accepted_complete_execution": complete, "acceptance_status": status,
        "may_stop_additional_training_seeds_on_execution_coverage": complete,
        "stop_basis": "complete predeclared matrix and verified evidence coverage; independent of performance signs",
        "performance_support": {"nominal_claim_counts": dict(Counter(r["statistics"]["claim95"] for r in rows)),
                                "formal_family_percentile_resolved": all(r["statistics"]["mc_tail_resolved"] for r in rows) if rows else False,
                                "formal_family_claims_require_MC_resolution": True},
        "rows": rows,
        "limitations": ["User CIs condition on selected frozen checkpoints and do not establish training-seed population uncertainty.",
                        "100k/200k percentile bootstrap cannot reliably resolve 768 x 3-look Bonferroni extreme tails; tail values are descriptive when unresolved.",
                        "Hoeffding family/looks bounds are conservative and assume iid evaluation users.",
                        "Base-code collisions are native ambiguities and reported separately; alternate codes may not create another-owner binding.",
                        "Same-M recipient/effective-size/train-support matching does not establish donor geometry equality.",
                        "Different M entails different coordinate compute; this tool makes no equal-compute claim."]}
    dump(args.output / "summary.json", payload)
    dump(args.output / "verification.json", {k: payload[k] for k in ["created_utc", "acceptance_status", "accepted_complete_execution", "complete_matrix_seeds", "validated_test_cells", "validation_errors", "may_stop_additional_training_seeds_on_execution_coverage", "performance_support"]})
    dump(args.output / "progress.json", {"experiment": "E02", "phase": "analysis", "validated_test_cells": len(validated),
                                          "expected_test_cells_active_seeds": 260 * len(active_seeds),
                                          "test_cell_percent": round(100 * len(validated) / (260 * len(active_seeds)), 3),
                                          "paired_contrasts": len(rows), "expected_primary_contrasts": expected_primary_contrasts,
                                          "analysis_percent": round(100 * len(rows) / expected_primary_contrasts, 3), "updated_utc": utc()})
    render(payload, args.output / "RESULTS.md")
    files = [{"path": str(Path(__file__)), "sha256": source_hash, "kind": "summarizer_source"}]
    for key, c in validated.items():
        files += [{"path": c["npz_path"], "sha256": c["npz_sha256"], "kind": "identified_test_vectors"},
                  {"path": c["json_path"], "sha256": c["json_sha256"], "kind": "identified_test_receipt"}]
    for name in ["summary.json", "verification.json", "progress.json", "RESULTS.md"]:
        files.append({"path": str(args.output / name), "sha256": digest(args.output / name), "kind": "analysis_output"})
    dump(args.output / "hash_manifest.json", {"created_utc": utc(), "files": files})
    print(json.dumps({"one_pass_complete": True, "acceptance_status": status, "validated_test_cells": len(validated), "missing_test_cells": len(missing), "contrasts": len(rows), "pending_available_contrasts": len(pending), "errors": len(errors)}), flush=True)


if __name__ == "__main__":
    main()
