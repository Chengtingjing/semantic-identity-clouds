"""E10 real learned-pooling runner. Importing/design creation runs no GPU work.

Frozen RPG scorer; a 97-parameter gate pools effective coordinates. All policies
share fixed per-query train-eligible negative candidates and selection rules.
Shared and separately trained gates are explicitly different estimands.
"""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import json
import os
import time
import threading
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from common import ROOT, CATEGORIES, SEEDS, sha256, write_json, progress, utc
from training_audit import TrainingAudit
import rpg_audit

POLICIES = ["transition", "context", "global", "support"]
MODES = ["max", "mean", "logsumexp", "penalized_max"]
REGIMES = ["shared_balanced", "separate_policy"]
PATCH_LOCK = threading.RLock()


def object_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class CoordinateGate(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, scores, mask):
        mask = mask.bool()
        counts = mask.sum(-1)
        empty = counts == 0
        safe_mask = mask.clone()
        safe_mask[..., 0] |= empty
        finite_scores = scores.masked_fill(~mask, 0.0)
        base = finite_scores[..., :1]
        log_size = counts.clamp(min=1).float().log().unsqueeze(-1).expand_as(finite_scores)
        alt = (torch.arange(scores.shape[-1], device=scores.device) > 0).float().expand_as(finite_scores)
        features = torch.stack([finite_scores, finite_scores - base, log_size, alt], dim=-1)
        gate_logits = self.net(features).squeeze(-1).masked_fill(~safe_mask, -float("inf"))
        weights = torch.softmax(gate_logits, dim=-1)
        pooled = (weights * finite_scores).sum(-1)
        return pooled.masked_fill(empty, -float("inf"))


@contextlib.contextmanager
def learned_aggregate(gate):
    """Scoped replacement in this process only; restores parent module on error."""
    with PATCH_LOCK:
        original = rpg_audit.aggregate
        def dispatch(scores, mask, mode, penalty=0.0):
            if mode == "learned":
                return gate(scores, mask)
            return original(scores, mask, mode, penalty)
        rpg_audit.aggregate = dispatch
        try:
            yield
        finally:
            rpg_audit.aggregate = original


def save_torch(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    torch.save(obj, temporary)
    os.replace(temporary, path)


def fixed_candidates(audit, split, users, targets, negatives, folder):
    """Same true labels and train-only negative item sets for every policy/regime."""
    eligible = np.flatnonzero(audit.pop > 0)
    if 0 in eligible or len(eligible) < 2:
        raise ValueError("Training-eligible candidate catalog invalid")
    count = min(negatives, len(eligible) - 1)
    path = folder / f"{split}_fixed_candidates.npz"
    identity = {
        **audit.training_identity, "split": split, "negative_count": count,
        "query_users_sha256": hashlib.sha256(users.tobytes()).hexdigest(),
        "query_targets_sha256": hashlib.sha256(targets.tobytes()).hexdigest(),
        "eligible_catalog_sha256": hashlib.sha256(eligible.tobytes()).hexdigest(),
        "candidate_rule": "true target at column 0; distinct train-eligible negatives excluding the target",
    }
    metadata = path.with_suffix(".json")
    if path.exists() and metadata.exists():
        receipt = json.loads(metadata.read_text(encoding="utf-8"))
        if receipt["identity"] != identity or receipt["npz_sha256"] != sha256(path):
            raise ValueError("Fixed candidate identity changed")
        with np.load(path, allow_pickle=False) as z:
            return np.asarray(z["candidates"], np.int64), receipt
    rng = np.random.default_rng(audit.seed + (0 if split == "train" else 100000))
    candidates = np.empty((len(users), count + 1), np.int64)
    candidates[:, 0] = targets
    eligible_position = {int(item): index for index, item in enumerate(eligible)}
    for row, target in enumerate(targets):
        excluded = eligible_position.get(int(target))
        size = len(eligible) - (1 if excluded is not None else 0)
        indices = rng.choice(size, count, replace=False)
        if excluded is not None:
            indices = indices + (indices >= excluded)
        candidates[row, 1:] = eligible[indices]
    folder.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(temp, user_id=users, target_id=targets, candidates=candidates, eligible_catalog=eligible)
    os.replace(temp, path)
    receipt = {"identity": identity, "npz_sha256": sha256(path), "path": str(path), "created_utc": utc()}
    write_json(metadata, receipt)
    return candidates, receipt


def score_coordinates(logits, candidates, cloud, mask, digits):
    batch = len(candidates)
    ids = torch.as_tensor(candidates, device="cuda")
    token_logits = torch.as_tensor(np.array(logits, copy=True), device="cuda")
    codes = cloud[ids]
    scores = token_logits.gather(1, codes.reshape(batch, -1)).reshape(batch, ids.shape[1], cloud.shape[1], digits).mean(-1)
    return scores, mask[ids]


def train_gate(audit, maximum, regime, policy, clouds, mask, caches, candidate_sets, candidate_receipts, folder, config):
    gate_name = "shared" if regime == "shared_balanced" else policy
    gate_folder = folder / f"m{maximum}" / regime / gate_name
    gate_folder.mkdir(parents=True, exist_ok=True)
    included = POLICIES if regime == "shared_balanced" else [policy]
    identity = {
        **audit.training_identity, "gate_source_sha256": sha256(__file__),
        "gate_capacity": "4 -> 16 GELU -> 1, 97 trainable parameters",
        "maximum": maximum, "regime": regime, "training_policies": included,
        "shared_gate_estimand": "one frozen gate trained with equally weighted policy losses" if regime == "shared_balanced" else None,
        "separate_gate_estimand": "policy-specific retrained gate; includes gate adaptation" if regime == "separate_policy" else None,
        "config": config,
        "cloud_hashes": {p: hashlib.sha256(clouds[p][:, :maximum].tobytes() + mask[:, :maximum].tobytes()).hexdigest() for p in POLICIES},
        "train_candidates_sha256": candidate_receipts["train"]["npz_sha256"],
        "validation_candidates_sha256": candidate_receipts["val"]["npz_sha256"],
        "logit_cache_receipts": audit.e10_logit_receipts,
        "selection": "minimum validation candidate CE; fixed improvement threshold controls patience only; ties earlier; test never selects gate",
    }
    # TorchVersion is a str subclass in some PyTorch releases; retain only JSON
    # primitives so weights_only=True checkpoint loads need no unsafe globals.
    identity = json.loads(json.dumps(identity))
    identity_path = gate_folder / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text(encoding="utf-8")) != identity:
        raise ValueError("Gate training identity changed; refuse stale resume")
    write_json(identity_path, identity)
    torch.manual_seed(audit.seed)
    torch.cuda.manual_seed_all(audit.seed)
    gate = CoordinateGate().cuda()
    assert sum(p.numel() for p in gate.parameters()) == 97
    optimizer = torch.optim.Adam(gate.parameters(), lr=config["learning_rate"])
    last_path, best_path = gate_folder / "last.pth", gate_folder / "best.pth"
    history_path = gate_folder / "history.json"
    history, epoch0, best_val, patience_used, best_epoch = [], 0, None, 0, None
    patience_reference = None
    completed_path = gate_folder / "training_complete.json"
    if last_path.exists():
        state = torch.load(last_path, map_location="cuda", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Gate checkpoint identity changed")
        gate.load_state_dict(state["gate"])
        optimizer.load_state_dict(state["optimizer"])
        epoch0, best_val, patience_used, best_epoch = state["epoch"], state["best_val"], state["patience_used"], state["best_epoch"]
        patience_reference = state["patience_reference"]
        history = json.loads(history_path.read_text(encoding="utf-8"))["history"][:epoch0]
    offsets = np.arange(audit.d, dtype=np.int64) * 256
    gpu_clouds = {p: torch.as_tensor(clouds[p][:, :maximum] + offsets, device="cuda") for p in included}
    gpu_mask = torch.as_tensor(mask[:, :maximum], device="cuda")
    if not completed_path.exists():
        for epoch in range(epoch0, config["max_epochs"]):
            if patience_used >= config["patience"]:
                break
            rng = np.random.default_rng(audit.seed + epoch)
            train_order = rng.permutation(len(caches["train"][1]))
            gate.train()
            totals, total_rows, policy_examples, optimizer_steps = 0.0, 0, 0, 0
            torch.cuda.synchronize()
            started = time.perf_counter()
            for start in range(0, len(train_order), config["batch_size"]):
                rows = train_order[start:start + config["batch_size"]]
                optimizer.zero_grad(set_to_none=True)
                losses = []
                for p in included:
                    scores, valid = score_coordinates(caches["train"][0][rows], candidate_sets["train"][rows], gpu_clouds[p], gpu_mask, audit.d)
                    logits = gate(scores, valid)
                    losses.append(F.cross_entropy(logits, torch.zeros(len(rows), dtype=torch.long, device="cuda")))
                loss = torch.stack(losses).mean()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite gate training loss")
                loss.backward()
                gradient_norm = float(nn.utils.clip_grad_norm_(gate.parameters(), config["gradient_clip"]).item())
                if not np.isfinite(gradient_norm):
                    raise ValueError("Nonfinite gate gradient")
                optimizer.step()
                totals += float(loss.detach()) * len(rows)
                total_rows += len(rows)
                policy_examples += len(rows) * len(included)
                optimizer_steps += 1
            torch.cuda.synchronize()
            train_seconds = time.perf_counter() - started
            gate.eval()
            val_total, val_rows = 0.0, 0
            started = time.perf_counter()
            with torch.no_grad():
                for start in range(0, len(caches["val"][1]), config["batch_size"]):
                    stop = min(start + config["batch_size"], len(caches["val"][1]))
                    losses = []
                    for p in included:
                        scores, valid = score_coordinates(caches["val"][0][start:stop], candidate_sets["val"][start:stop], gpu_clouds[p], gpu_mask, audit.d)
                        losses.append(F.cross_entropy(gate(scores, valid), torch.zeros(stop-start, dtype=torch.long, device="cuda")))
                    val_total += float(torch.stack(losses).mean()) * (stop-start)
                    val_rows += stop-start
            torch.cuda.synchronize()
            val_seconds = time.perf_counter() - started
            validation_loss = val_total / val_rows
            if not np.isfinite(validation_loss):
                raise ValueError("Nonfinite validation loss")
            selected = best_val is None or validation_loss < best_val
            improved = patience_reference is None or validation_loss < patience_reference - config["min_improvement"]
            if selected:
                best_val, best_epoch = validation_loss, epoch + 1
                save_torch(best_path, {"identity": identity, "gate": gate.state_dict(), "epoch": best_epoch, "validation_ce": best_val})
            if improved:
                patience_reference, patience_used = validation_loss, 0
            else:
                patience_used += 1
            history.append({"epoch": epoch + 1, "training_ce": totals / total_rows, "validation_ce": validation_loss,
                            "best_validation_ce": best_val, "best_epoch": best_epoch, "patience_used": patience_used,
                            "selected_new_minimum": selected, "significant_patience_improvement": improved,
                            "query_examples": total_rows, "policy_query_examples": policy_examples,
                            "optimizer_steps": optimizer_steps, "train_seconds": train_seconds, "validation_seconds": val_seconds,
                            "candidate_count_per_query": int(candidate_sets["train"].shape[1]),
                            "valid_train_coordinate_budget": int(mask[candidate_sets["train"], :maximum].sum()) * len(included),
                            "computed_train_coordinate_slot_scores_including_masked_padding": total_rows * candidate_sets["train"].shape[1] * maximum * len(included),
                            "computed_train_token_score_gathers": total_rows * candidate_sets["train"].shape[1] * maximum * len(included) * audit.d,
                            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated())})
            write_json(history_path, {"identity": identity, "history": history})
            save_torch(last_path, {"identity": identity, "gate": gate.state_dict(), "optimizer": optimizer.state_dict(),
                                   "epoch": epoch + 1, "best_val": best_val, "best_epoch": best_epoch, "patience_used": patience_used,
                                   "patience_reference": patience_reference})
            progress("E10", "gate_training", epoch + 1, config["max_epochs"], category=audit.category, maximum=maximum,
                     regime=regime, policy=gate_name, validation_ce=validation_loss,
                     progress_scope="configured epoch ceiling; early stopping can finish before 100 percent")
            print(f"E10 GATE {audit.category} M{maximum} {regime}/{gate_name} epoch={epoch+1} trainCE={totals/total_rows:.6f} valCE={validation_loss:.6f}", flush=True)
        if not best_path.exists():
            raise ValueError("Gate training produced no valid checkpoint")
        write_json(completed_path, {"identity": identity, "complete": True, "epochs_run": len(history),
                                    "best_epoch": best_epoch, "best_validation_ce": best_val,
                                    "best_checkpoint_sha256": sha256(best_path),
                                    "early_stopped": len(history) < config["max_epochs"],
                                    "test_used_for_training_or_selection": False,
                                    "total_policy_query_examples": sum(h["policy_query_examples"] for h in history),
                                    "total_optimizer_steps": sum(h["optimizer_steps"] for h in history)})
    receipt = json.loads(completed_path.read_text(encoding="utf-8"))
    if receipt["identity"] != identity or receipt["best_checkpoint_sha256"] != sha256(best_path):
        raise ValueError("Completed gate checkpoint provenance mismatch")
    best = torch.load(best_path, map_location="cuda", weights_only=True)
    gate.load_state_dict(best["gate"])
    gate.eval()
    for parameter in gate.parameters():
        parameter.requires_grad_(False)
    return gate, {"identity": identity, "training": receipt, "checkpoint": str(best_path), "checkpoint_sha256": sha256(best_path),
                  "history_path": str(history_path), "history_sha256": sha256(history_path)}


def read_clouds(audit):
    folder = ROOT / "results/E02" / f"seed{audit.seed}" / "full-path" / audit.category
    path = folder / "clouds.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as z:
        if not np.array_equal(z["base"], audit.base):
            raise ValueError("E02 base cloud disagrees with frozen scorer quantizer")
        mask = np.asarray(z["mask"], bool)
        clouds = {p: np.asarray(z[p], np.int64) for p in POLICIES}
    if mask.shape[1] < 8 or mask[0].any() or not mask[1:, 0].all():
        raise ValueError("E02 effective-mask snapshot invalid")
    return clouds, mask, {"path": str(path), "sha256": sha256(path)}


def ready_graph(audit, cloud, mask, key):
    folder = ROOT / "program/cache/graphs" / audit.category / f"seed{audit.seed}"
    path, metadata = folder / f"{key}.npy", folder / f"{key}.json"
    if not path.exists() or not metadata.exists():
        return None
    expected = {"cloud_sha256": hashlib.sha256(cloud.tobytes() + mask.tobytes()).hexdigest(),
                "checkpoint_sha256": audit.identity["checkpoint_sha256"], "edges": audit.cfg["edges"],
                "reduction": "max over valid coordinate pairs", "algorithm": "one-position exact factorization"}
    if json.loads(metadata.read_text(encoding="utf-8")) != expected:
        raise ValueError("Ready E02 graph identity mismatch")
    adjacency = np.load(path, mmap_mode="r")
    if adjacency.shape != (audit.n, audit.cfg["edges"]):
        raise ValueError("Ready graph shape mismatch")
    return torch.as_tensor(np.array(adjacency, copy=True), device="cuda"), {"path": str(path), "sha256": sha256(path), "metadata": expected}


def baseline_receipts(audit, maximum, clouds, mask):
    folder = ROOT / "results/E02" / f"seed{audit.seed}" / "full-path" / audit.category
    references, missing = [], []
    specifications = [(1, "static", "max")] + [(maximum, p, m) for p in POLICIES for m in MODES]
    for baseline_maximum, policy, mode in specifications:
        path = folder / f"m{baseline_maximum}_{policy}_{mode}_test.json"
        if not path.exists() or not path.with_suffix(".npz").exists():
            missing.append(str(path))
            continue
        value = json.loads(path.read_text(encoding="utf-8"))
        expected_cell = {"experiment": "E02", "maximum": baseline_maximum, "policy": policy, "mode": mode, "path": "full-path", "seed": audit.seed, "category": audit.category}
        if any(value["identity"].get(key) != expected for key, expected in expected_cell.items()):
            raise ValueError("Nonlearned baseline cell filename/identity mismatch")
        if value["npz_sha256"] != sha256(path.with_suffix(".npz")):
            raise ValueError("E02 nonlearned baseline NPZ hash mismatch")
        expected_cloud = hashlib.sha256(clouds["transition" if policy == "static" else policy][:, :baseline_maximum].tobytes() + mask[:, :baseline_maximum].tobytes()).hexdigest()
        if value["identity"]["mask_cloud_hash"] != expected_cloud:
            raise ValueError("Nonlearned baseline uses different effective cloud/mask")
        for field in ["checkpoint_sha256", "split_sha256", "mapping_sha256", "quantizer_sha256", "native_budget", "temperature"]:
            if value["identity"][field] != audit.identity[field]:
                raise ValueError("Nonlearned baseline changes scorer/data/native budget")
        references.append({"maximum": baseline_maximum, "policy": policy, "mode": mode, "path": str(path),
                           "json_sha256": sha256(path), "npz_sha256": value["npz_sha256"], "summary": value["summary"]})
    return references, missing


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("E10 runner requires the authorized local CUDA GPU; no GPU work was started")
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    categories = args.category or list(CATEGORIES)
    config = {"learning_rate": args.learning_rate, "max_epochs": args.epochs,
              "patience": args.patience, "min_improvement": 1e-4, "gradient_clip": 1.0,
              "batch_size": args.batch_size, "negative_count": args.negatives,
              "gate_width": 16, "initialization_seed": args.seed,
              "validation_rule": "candidate CE, same fixed negatives; no test selection"}
    seed_folder = ROOT / "results/E10" / f"seed{args.seed}"
    complete_cells, missing = [], []
    for category in categories:
        audit = TrainingAudit(category, args.seed)
        for parameter in audit.model.parameters():
            parameter.requires_grad_(False)
        snapshot = read_clouds(audit)
        if snapshot is None:
            missing.append({"category": category, "dependency": "E02 cloud snapshot"})
            del audit
            torch.cuda.empty_cache()
            continue
        clouds, mask, cloud_receipt = snapshot
        category_folder = seed_folder / category
        caches, candidates, candidate_metadata = {}, {}, {}
        for maximum in [2, 8]:
            baselines, baseline_missing = baseline_receipts(audit, maximum, clouds, mask)
            if baseline_missing:
                missing.append({"category": category, "maximum": maximum, "dependency": "complete E02 nonlearned references", "paths": baseline_missing})
                continue
            graphs = {}
            for policy in POLICIES:
                graph = ready_graph(audit, clouds[policy][:, :maximum], mask[:, :maximum], f"m{maximum}_{policy}")
                if graph is None:
                    missing.append({"category": category, "maximum": maximum, "policy": policy, "dependency": "E02 ready graph"})
                else:
                    graphs[policy] = graph
            if len(graphs) != len(POLICIES):
                continue
            if not caches:
                caches = {split: audit.cache_logits(split) for split in ["train", "val", "test"]}
                audit.e10_logit_receipts = {
                    split: {"path": str(Path(cache[0].filename).resolve()), "sha256": sha256(cache[0].filename),
                            "shape": list(cache[0].shape), "queries": len(cache[1])}
                    for split, cache in caches.items()
                }
                for split in ["train", "val"]:
                    candidates[split], candidate_metadata[split] = fixed_candidates(audit, split, caches[split][1], caches[split][2], args.negatives, category_folder / "training_data")
            for regime in REGIMES:
                shared = None
                if regime == "shared_balanced":
                    shared = train_gate(audit, maximum, regime, None, clouds, mask, caches, candidates, candidate_metadata, category_folder, config)
                for policy in POLICIES:
                    gate, gate_receipt = shared if shared is not None else train_gate(audit, maximum, regime, policy, clouds, mask, caches, candidates, candidate_metadata, category_folder, config)
                    cell_folder = category_folder / f"m{maximum}" / regime
                    output = cell_folder / f"{policy}_learned_test.npz"
                    metadata_path = output.with_suffix(".json")
                    identity = {**audit.training_identity, "experiment": "E10", "maximum": maximum,
                                "regime": regime, "policy": policy, "gate_checkpoint_sha256": gate_receipt["checkpoint_sha256"],
                                "learned_source_sha256": sha256(__file__), "cloud_snapshot_sha256": cloud_receipt["sha256"],
                                "test_logits_sha256": audit.e10_logit_receipts["test"]["sha256"],
                                "graph_sha256": graphs[policy][1]["sha256"], "native_candidate_budget": audit.cfg,
                                "path": "full-path; E02 frozen policy graph; learned coordinate score pooling"}
                    if output.exists() and metadata_path.exists():
                        receipt = json.loads(metadata_path.read_text(encoding="utf-8"))
                        if receipt["identity"] != identity or receipt["npz_sha256"] != sha256(output):
                            raise ValueError("Existing learned test output changed")
                    else:
                        with learned_aggregate(gate):
                            vectors, summary = rpg_audit.evaluate_graph(audit, *caches["test"], clouds[policy][:, :maximum], mask[:, :maximum], graphs[policy][0],
                                                                     mode="learned", penalty=0.0, experiment="E10", label=f"{category}_m{maximum}_{regime}_{policy}")
                        cell_folder.mkdir(parents=True, exist_ok=True)
                        temporary = output.with_name(output.stem + ".partial.npz")
                        np.savez_compressed(temporary, **vectors)
                        os.replace(temporary, output)
                        receipt = {"identity": identity, "summary": summary, "npz_sha256": sha256(output),
                                   "gate": gate_receipt, "cloud": cloud_receipt, "graph": graphs[policy][1],
                                   "reused_nonlearned_baselines": baselines,
                                   "alternate_winning_metric_scope": "native max-coordinate diagnostic in evaluator; not learned gate's highest-weight coordinate",
                                   "training_seed_uncertainty": "conditional checkpoint/gate seed only; stability over other seeds unverified",
                                   "test_used_for_parameter_selection": False, "created_utc": utc()}
                        write_json(metadata_path, receipt)
                    complete_cells.append({"category": category, "maximum": maximum, "regime": regime, "policy": policy,
                                           "npz": str(output), "receipt": str(metadata_path), "summary": receipt["summary"]})
                    progress("E10", "learned_test_cells", len(complete_cells), 64, seed=args.seed,
                             category=category, maximum=maximum, regime=regime, policy=policy)
                    if shared is None:
                        del gate
                del shared
            del graphs
            torch.cuda.empty_cache()
        del audit
        torch.cuda.empty_cache()
    complete = len(complete_cells) == 64 and not missing and set(categories) == set(CATEGORIES)
    report = {"experiment": "E10", "seed": args.seed, "training_seeds_used": [args.seed], "maximum_model_seeds": 3,
              "completed_learned_test_cells": len(complete_cells), "expected_full_seed_cells": 64,
              "complete": complete, "may_stop_additional_seeds_on_execution_coverage": complete,
              "acceptance_status": "RAW_LEARNED_MATRIX_COMPLETE_REQUIRES_PAIRED_ANALYSIS" if complete else "MISSING_DEPENDENCIES_OR_CELLS",
              "status": "executed_pending_statistical_summary" if complete else "waiting_dependencies_or_cells",
              "accepted": False,
              "performance_support": "unassessed until explicit-ID paired user analysis; signs are retained",
              "training_stability_over_seeds": "unverified for a single completed seed",
              "shared_vs_separate": "different estimands; capacity per gate and protocol equal; total system optimization compute recorded separately",
              "missing": missing, "cells": complete_cells, "created_utc": utc()}
    write_json(seed_folder / "execution.json", report)
    if complete:
        # jobs.json uses this completion receipt. Do not create it for a missing
        # dependency pass or confuse raw execution with scientific acceptance.
        write_json(ROOT / "results/E10/verification.json", report)
    print(json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS, default=2024)
    parser.add_argument("--category", action="append", choices=list(CATEGORIES))
    parser.add_argument("--cpu-threads", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--negatives", type=int, default=63)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args()
    if min(args.cpu_threads, args.epochs, args.patience, args.batch_size, args.negatives) < 1 or args.learning_rate <= 0:
        parser.error("Training budgets and learning rate must be positive")
    run(args)
