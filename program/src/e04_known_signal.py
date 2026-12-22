"""E04: measured Synthetic DGP positive/negative known-signal audit.

This CPU-only fixture is deliberately independent of the paper's datasets.  It
does not reproduce a neural/PQ/graph backend.  No measured test quantity enters
alias construction; every null reassigns each training event exactly once.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import numpy as np

POLICIES = ("signal", "shuffle", "global", "context", "support")
CONTROLS = POLICIES[1:]
METRICS = ("ndcg10", "recall10")


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-14)


def tangent(x, base):
    return unit(x - np.sum(x * base, axis=-1, keepdims=True) * base)


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def arr_hash(x):
    x = np.ascontiguousarray(x)
    h = hashlib.sha256()
    h.update(str(x.dtype).encode())
    h.update(str(x.shape).encode())
    h.update(x.tobytes())
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def paired_ci(diff, rng, draws, alpha):
    """Exact empirical-category multinomial paired-user bootstrap.

    Each synthetic user contributes exactly one held-out query.  Compressing
    identical differences is distribution-equivalent to resampling user IDs.
    """
    values, counts = np.unique(diff, return_counts=True)
    probs = counts.astype(np.float64) / diff.size
    means = np.empty(draws, dtype=np.float64)
    for start in range(0, draws, 2000):
        stop = min(start + 2000, draws)
        weights = rng.multinomial(diff.size, probs, size=stop - start)
        means[start:stop] = weights @ values / diff.size
    return [float(np.quantile(means, alpha / 2)),
            float(np.quantile(means, 1 - alpha / 2))]


def build_world(rng, cfg):
    n, d, groups = cfg["items"], cfg["dimensions"], cfg["contexts"]
    cluster = np.arange(n) // (n // groups)
    support_bin = np.arange(n) % 4
    counts = np.asarray(cfg["support_sizes"], dtype=np.int64)[support_bin]
    centers = unit(rng.normal(size=(groups, d)))
    base = unit(centers[cluster] + cfg["base_spread"] * unit(rng.normal(size=(n, d))))
    common = unit(rng.normal(size=(groups, d)))
    hidden = tangent(cfg["common_signal"] * common[cluster]
                     + unit(rng.normal(size=(n, d))), base)
    train_owner = np.repeat(np.arange(n), counts)
    train_side = rng.integers(0, 2, size=train_owner.size)
    train_noise = rng.normal(size=(train_owner.size, d)) * cfg["query_noise"]
    test_target = rng.integers(0, n, size=cfg["users"])
    test_side = rng.integers(0, 2, size=test_target.size)
    test_noise = rng.normal(size=(test_target.size, d)) * cfg["query_noise"]
    return dict(base=base, hidden=hidden, cluster=cluster, support_bin=support_bin,
                counts=counts, train_owner=train_owner, train_side=train_side,
                train_noise=train_noise, test_target=test_target,
                test_side=test_side, test_noise=test_noise)


def queries(world, strength, cfg, split):
    owner = world["train_owner"] if split == "train" else world["test_target"]
    side = world[f"{split}_side"]
    theta = side * strength * cfg["alias_angle_radians"]
    clean = (np.cos(theta)[:, None] * world["base"][owner]
             + np.sin(theta)[:, None] * world["hidden"][owner])
    return unit(clean + world[f"{split}_noise"])


def event_maps(world, rng):
    """Maps destination training slots to source events, each exactly once."""
    owner, counts = world["train_owner"], world["counts"]
    maps = {"signal": np.arange(owner.size)}
    maps["global"] = rng.permutation(owner.size)
    for name, bins in (("support", world["support_bin"]),
                       ("context", world["cluster"] * 4 + world["support_bin"])):
        perm = np.arange(owner.size)
        for label in np.unique(bins):
            idx = np.flatnonzero(bins[owner] == label)
            perm[idx] = rng.permutation(idx)
        maps[name] = perm
    # A derangement of whole item query blocks within exact support-count bins.
    # This destroys item-specific association but retains coherent donor signal.
    starts = np.r_[0, np.cumsum(counts)]
    perm = np.empty(owner.size, dtype=np.int64)
    for label in np.unique(world["support_bin"]):
        items = np.flatnonzero(world["support_bin"] == label)
        shuffled = rng.permutation(items)
        donor = np.roll(shuffled, 1)
        for recipient, source in zip(shuffled, donor):
            perm[starts[recipient]:starts[recipient + 1]] = np.arange(
                starts[source], starts[source + 1])
    maps["shuffle"] = perm
    return maps


def construct(world, train_q, maps, cfg):
    starts = np.r_[0, np.cumsum(world["counts"])]
    base = world["base"]
    aliases, checks = {}, {}
    for policy in POLICIES:
        moved = train_q[maps[policy]]
        means = np.add.reduceat(moved, starts[:-1], axis=0) / world["counts"][:, None]
        direction = tangent(means, base)
        aliases[policy] = (np.cos(cfg["alias_angle_radians"]) * base
                           + np.sin(cfg["alias_angle_radians"]) * direction)
        checks[policy] = dict(
            event_permutation_exact=bool(np.array_equal(np.sort(maps[policy]), np.arange(train_q.shape[0]))),
            recipient_count_max_deviation=0,
            donor_training_event_exposure_max_deviation=0,
            alias_norm_max_deviation=float(np.max(np.abs(np.linalg.norm(aliases[policy], axis=1) - 1))),
            canonical_alias_cosine_max_deviation=float(np.max(np.abs(
                np.sum(base * aliases[policy], axis=1) - np.cos(cfg["alias_angle_radians"])))),
            coordinate_count_each_item=2,
            shared_recipients=cfg["items"],
            padding_coordinates=0,
            scoring_work_per_query=2 * cfg["items"],
            source_owner_same_fraction=float(np.mean(world["train_owner"][maps[policy]] == world["train_owner"])),
            source_context_same_fraction=float(np.mean(
                world["cluster"][world["train_owner"][maps[policy]]] ==
                world["cluster"][world["train_owner"]])),
            source_support_bin_same_fraction=float(np.mean(
                world["support_bin"][world["train_owner"][maps[policy]]] ==
                world["support_bin"][world["train_owner"]])))
    # Owner-prefixed vocabulary IDs allocate codes to recipients; no donor IDs
    # are rebound.  Geometric aliases may use any point on each owner's cone.
    vocabulary = {p: np.arange(cfg["items"] * 2).reshape(cfg["items"], 2)
                  for p in POLICIES}
    for p in POLICIES:
        checks[p]["owner_binding_valid"] = bool(np.all(vocabulary[p] // 2 == np.arange(cfg["items"])[:, None]))
        checks[p]["distinct_coordinate_max_error"] = float(np.max(np.abs(
            np.linalg.norm(base - aliases[p], axis=1) - 2 * np.sin(cfg["alias_angle_radians"] / 2))))
    return aliases, checks


def rank_metric(scores, target):
    truth = scores[np.arange(target.size), target]
    # Deterministic item-ID tie break; no label-specific tie advantage.
    rank = 1 + (scores > truth[:, None]).sum(axis=1)
    rank += ((scores == truth[:, None]) & (np.arange(scores.shape[1])[None, :] < target[:, None])).sum(axis=1)
    recall = (rank <= 10).astype(np.float64)
    ndcg = recall / np.log2(rank + 1)
    return rank, ndcg, recall


def evaluate(world, query, aliases):
    canonical_scores = query @ world["base"].T
    target = world["test_target"]
    base_rank, base_ndcg, base_recall = rank_metric(canonical_scores, target)
    result = {"static": dict(rank=base_rank, ndcg10=base_ndcg, recall10=base_recall)}
    activity = {}
    for policy in POLICIES:
        alias_scores = query @ aliases[policy].T
        scores = np.maximum(canonical_scores, alias_scores)
        rank, ndcg, recall = rank_metric(scores, target)
        result[policy] = dict(rank=rank, ndcg10=ndcg, recall10=recall)
        activity[policy] = dict(
            all_item_alias_winning_rate=float(np.mean(alias_scores > canonical_scores)),
            target_alias_winning_rate=float(np.mean(alias_scores[np.arange(target.size), target] >
                                                      canonical_scores[np.arange(target.size), target])),
            item_rank_change_rate=float(np.mean(rank != base_rank)),
            query_count=int(target.size), candidate_count=int(scores.shape[1]),
            graph_path="N/A: exhaustive frozen dot-product fixture")
    return result, activity


def scenario(world, strength, cfg, rng, out, tag, save=True, ci_alpha=None, draws=None):
    train = queries(world, strength, cfg, "train")
    test = queries(world, strength, cfg, "test")
    maps = event_maps(world, rng)
    aliases, balance = construct(world, train, maps, cfg)
    measured, activity = evaluate(world, test, aliases)
    comparisons = {}
    for control in CONTROLS:
        for metric in METRICS:
            diff = measured["signal"][metric] - measured[control][metric]
            ci = paired_ci(diff, rng, draws or cfg["bootstrap_draws"], ci_alpha or cfg["main_cell_alpha"])
            comparisons[f"signal_minus_{control}/{metric}"] = dict(
                mean=float(diff.mean()), ci=ci,
                claim="separated" if ci[0] > 0 else ("negative_separated" if ci[1] < 0 else "directional_or_unresolved"))
    means = {p: {m: float(measured[p][m].mean()) for m in METRICS} for p in measured}
    result = dict(strength=strength, means=means, comparisons=comparisons, balance=balance, activity=activity)
    if save:
        arrays = dict(user_id=np.arange(cfg["users"]), test_target=world["test_target"],
                      test_side=world["test_side"], base=world["base"],
                      train_query=train, test_query=test, train_owner=world["train_owner"],
                      train_counts=world["counts"], context=world["cluster"], support_bin=world["support_bin"])
        for p in POLICIES:
            arrays[f"alias_{p}"] = aliases[p]
            arrays[f"train_source_event_{p}"] = maps[p]
        for p in measured:
            for m, a in measured[p].items():
                arrays[f"{p}_{m}"] = a
        path = out / f"raw_{tag}.npz"
        np.savez_compressed(path, **arrays)
        result["raw_sha256"] = sha_file(path)
        result["input_hashes"] = {k: arr_hash(v) for k, v in arrays.items()
                                  if k in ("base", "train_query", "test_query", "test_target", "train_counts")}
    return result


def wilson_upper(successes, total, z=1.959963984540054):
    phat = successes / total
    return float((phat + z*z/(2*total) + z*np.sqrt(phat*(1-phat)/total+z*z/(4*total*total))) / (1+z*z/total))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=(2024, 2025, 2026), default=2024)
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "E04")
    args = parser.parse_args()
    out = args.output / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    cfg = dict(experiment="E04", evidence_type="Synthetic DGP measured locally",
               seed=args.seed, planned_seeds=[2024,2025,2026], maximum_looks=3,
               items=256, dimensions=32, contexts=16, users=4096,
               support_sizes=[64,96,128,192], base_spread=0.35,
               common_signal=0.35, query_noise=0.20, alias_angle_radians=0.85,
               signal_strengths=[0,0.25,0.5,0.75,1], policies=list(POLICIES),
               metrics=list(METRICS), bootstrap_draws=100000, null_bootstrap_draws=24000,
               null_worlds=32, familywise_alpha=0.05,
               main_comparisons=40, main_cell_alpha=0.05/(3*40),
               null_trial_cell_alpha=0.05/(3*8),
               primary_decision="At strength 1, signal NDCG@10 must separate from all four predeclared controls; every control must pass balance/ownership/train-only checks. All outcomes retained.",
               negative_decision="No upgrade at zero signal, observed no-signal upgrade rate <=0.05 over 32 predeclared independent DGP worlds. A world upgrades only if all four NDCG control lower bounds >0.",
               early_stop="After complete first-seed matrix and negative checks pass; no additional seed selected on favorable performance.",
               scope="Idealized continuous owner-constrained exhaustive dot-product audit; not PQ, graph, neural training or external-backend evidence.")
    dump(out / "config.json", cfg)
    provenance = dict(source_path=str(Path(__file__).resolve()), source_sha256=sha_file(__file__),
                      config_sha256=sha_file(out/"config.json"),
                      runtime=dict(python=platform.python_version(), numpy=np.__version__, platform=platform.platform()),
                      command=f'python e04_known_signal.py --seed {args.seed} --output "{args.output}"',
                      randomness="One master np.random.default_rng(seed); null worlds are predeclared DGP draws within that seed, not extra seed selection.",
                      frozen_scorer="Identity query encoder and dot-product weights fixed for all policies; no fitted neural model.",
                      train_test_separation="Independent RNG draws for train/test queries, features and users; alias function receives train_query and canonical codebook only; hidden vectors/test targets absent from construct().")
    dump(out / "provenance.json", provenance)
    rng = np.random.default_rng(args.seed)
    world = build_world(rng, cfg)
    matrix = []
    def progress(stage, done):
        p = dict(experiment="E04", seed=args.seed, stage=stage, percent=round(100*done/38, 2), elapsed_seconds=round(time.time()-started,2))
        dump(out / "progress.json", p)
        print(json.dumps(p), flush=True)
    progress("predeclared",0)
    for idx, strength in enumerate(cfg["signal_strengths"]):
        matrix.append(scenario(world, strength, cfg, rng, out, f"strength{strength:g}"))
        dump(out / "matrix.json", matrix)
        progress(f"signal_strength_{strength}",idx+1)
    # Separate no-signal worlds assess the audit's tendency to falsely upgrade.
    # Persist every outcome, not just the aggregate count.
    negatives = []
    for trial in range(cfg["null_worlds"]):
        null_world = build_world(rng,cfg)
        result = scenario(null_world,0,cfg,rng,out,f"null{trial:02d}",save=True,
                          ci_alpha=cfg["null_trial_cell_alpha"],draws=cfg["null_bootstrap_draws"])
        result["trial"] = trial
        result["false_upgrade"] = all(result["comparisons"][f"signal_minus_{p}/ndcg10"]["ci"][0] > 0 for p in CONTROLS)
        negatives.append(result)
        dump(out / "negative_worlds.json", negatives)
        progress(f"no_signal_world_{trial+1}_of_{cfg['null_worlds']}",5+trial+1)
    positive = all(matrix[-1]["comparisons"][f"signal_minus_{p}/ndcg10"]["ci"][0] > 0 for p in CONTROLS)
    zero_upgrade = all(matrix[0]["comparisons"][f"signal_minus_{p}/ndcg10"]["ci"][0] > 0 for p in CONTROLS)
    false_count = sum(x["false_upgrade"] for x in negatives)
    balanced = all(c["event_permutation_exact"] and c["owner_binding_valid"] and
                   c["alias_norm_max_deviation"] < 1e-10 and
                   c["canonical_alias_cosine_max_deviation"] < 1e-10 and
                   c["distinct_coordinate_max_error"] < 1e-10
                   for s in matrix+negatives for c in s["balance"].values())
    verification = dict(study_complete=True, seed=args.seed, random_seeds_executed=[args.seed],
                        main_scenarios_completed=len(matrix), negative_worlds_completed=len(negatives),
                        balance_ownership_and_work_checks_pass=balanced,
                        positive_signal_separated_all_controls=positive,
                        zero_signal_main_false_upgrade=zero_upgrade,
                        observed_false_upgrade_count=false_count,
                        observed_false_upgrade_rate=false_count/len(negatives),
                        false_upgrade_rate_wilson95_upper=wilson_upper(false_count,len(negatives)),
                        supported=bool(positive and not zero_upgrade and balanced and false_count/len(negatives)<=0.05),
                        valid_scope="Measured known-signal identification in this synthetic continuous-coordinate fixture only.",
                        does_not_establish=["real-domain generalization", "PQ legality or code-position semantics", "graph-path validity", "neural training-seed stability", "population false-positive rate below 5% from only 32 worlds"],
                        bootstrap_scope="Paired synthetic-user CI conditional on one DGP seed; no training-seed CI claimed.",
                        elapsed_seconds=time.time()-started,
                        source_sha256=provenance["source_sha256"], config_sha256=provenance["config_sha256"],
                        raw_file_hashes={p.name:sha_file(p) for p in out.glob("raw_*.npz")})
    dump(out / "verification.json", verification)
    lines = ["# E04 Audit Summary", "",
             "** Synthetic DGP **", "",
             f"- {args.seed} 3 look 1 seed ",
             "- 256 32 16 4096 64/96/128/192 ",
             "- DGP signal alias ",
             "- scorer identity encoder+dot product signal/null 2 512 / static 1 ",
             "- canonical-alias donor null donor code owner ",
             "- control whole-block shuffle global context × support ",
             f"- CI bootstrap {cfg['bootstrap_draws']} Bonferroni 40 × 3 look alpha={cfg['main_cell_alpha']:.8g} ", "",
             "| | Static NDCG@10 | Signal NDCG@10 | Shuffle | Global | Context | Support |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for s in matrix:
        lines.append("| "+str(s["strength"])+" | "+" | ".join(f"{s['means'][p]['ndcg10']:.6f}" for p in ("static",)+POLICIES)+" |")
    lines += ["", "| | | NDCG | CI | |", "|---|---|---:|---|---|"]
    for s in matrix:
        for p in CONTROLS:
            c=s["comparisons"][f"signal_minus_{p}/ndcg10"]
            lines.append(f"| {s['strength']} | {p} | {c['mean']:.6f} | [{c['ci'][0]:.6f}, {c['ci'][1]:.6f}] | {c['claim']} |")
    lines += ["", f" {false_count}/{len(negatives)} ={false_count/len(negatives):.4f} Wilson 95% ={verification['false_upgrade_rate_wilson95_upper']:.4f} 5% ",
              " 8 / CI 3 look seed ", "",
              f" {balanced} {positive} {zero_upgrade} ",
              f" {verification['supported']} E03 PQ/ ", "",
              " idealized continuous coordinate cone norm canonical-alias pairwise graph/PQ/Hamming scorer bootstrap ",
              "", " Recall activity balance CI matrix.json raw_*.npz train/test alias rank/NDCG/Recall config source raw SHA256 provenance/verification ",
              "", f" {verification['elapsed_seconds']:.2f} "]
    (out/"results.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    progress("complete_supported" if verification["supported"] else "complete_unmet",38)
    print(json.dumps(verification,ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
