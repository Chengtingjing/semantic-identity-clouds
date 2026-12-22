"""Frozen-checkpoint TIGER alias audit using the user's third-party native model.

No training occurs. --prepare-only runs with the standard library and writes
train-only alias configurations. Native generation remains beam=20/top_k=10.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


POLICIES = ("static", "transition", "in_context_random", "support_matched_random")


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(part)
    return result.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path.with_name(path.name + ".partial")
    candidate.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(candidate, path)


def support_bin(frequency):
    return (int(frequency) + 1).bit_length() - 1


def construct_matched_clouds(mapping, interactions, seed, codebook_size):
    bases = {int(item): tuple(map(int, code)) for item, code in mapping.items()}
    assert len(set(bases.values())) == len(bases), "Base IDs must uniquely identify owners"
    length = len(next(iter(bases.values())))
    assert all(len(code) == length and all(0 <= token < codebook_size for token in code) for code in bases.values())
    # Only training prefixes contribute to aliases, support or predecessor statistics.
    training = {user: list(map(int, sequence[:-2])) for user, sequence in interactions.items()}
    frequency = Counter(item for sequence in training.values() for item in sequence)
    votes = defaultdict(Counter)
    for sequence in training.values():
        for source, recipient in zip(sequence[:-1], sequence[1:]):
            votes[recipient][source] += 1
    by_bin_suffix = defaultdict(dict)
    for source in sorted(bases):
        if frequency[source]:
            by_bin_suffix[support_bin(frequency[source])].setdefault(bases[source][-1], source)
    base_owners = {code: item for item, code in bases.items()}
    clouds = {policy: {item: [list(code)] for item, code in bases.items()} for policy in POLICIES}
    occupied = {policy: set(base_owners) for policy in POLICIES if policy != "static"}
    receipts = []
    skipped = Counter()
    rng = random.Random(seed)

    def candidate(recipient, source, policy):
        # Partial-code edit, never rebinding a donor's full item identifier.
        alternate = bases[recipient][:-1] + bases[source][-1:]
        if alternate == bases[recipient] or alternate in base_owners or alternate in occupied[policy]:
            return None
        return alternate

    for recipient in sorted(bases):
        ordered_sources = sorted(votes[recipient], key=lambda item: (-votes[recipient][item], item))
        if not ordered_sources:
            skipped["no_train_predecessor"] += 1
            continue
        receipt_source = receipt_code = None
        for source in ordered_sources:
            if source in bases:
                code = candidate(recipient, source, "transition")
                if code is not None:
                    receipt_source, receipt_code = source, code
                    break
        if receipt_source is None:
            skipped["no_legal_transition_candidate"] += 1
            continue
        source_bin = support_bin(frequency[receipt_source])
        local_pool = [source for source in ordered_sources if source in bases and support_bin(frequency[source]) == source_bin]
        global_pool = list(by_bin_suffix[source_bin].values())
        rng.shuffle(local_pool)
        rng.shuffle(global_pool)
        selections = {"transition": (receipt_source, receipt_code)}
        for policy, pool in [("in_context_random", local_pool), ("support_matched_random", global_pool)]:
            # Prefer a different donor when feasible; a singleton stratum remains a valid equal control.
            pool = [source for source in pool if source != receipt_source] + [source for source in pool if source == receipt_source]
            chosen = next(((source, code) for source in pool if (code := candidate(recipient, source, policy)) is not None), None)
            if chosen is None:
                break
            selections[policy] = chosen
        if len(selections) != len(POLICIES) - 1:
            skipped["not_in_joint_feasible_set"] += 1
            continue
        # Commit atomically across policies, preserving exactly the same recipient/capacity masks.
        for policy, (source, code) in selections.items():
            clouds[policy][recipient].append(list(code))
            occupied[policy].add(code)
        receipts.append({"recipient": recipient, "effective_capacity": 2,
            "incoming_train_support": sum(votes[recipient].values()), "recipient_train_frequency": frequency[recipient],
            "donor_support_bin": source_bin,
            "donors": {policy: {"item": source, "train_frequency": frequency[source],
                         "recipient_predecessor_votes": votes[recipient][source], "alternate": list(code)}
                       for policy, (source, code) in selections.items()}})
    capacities = {policy: {item: len(codes) for item, codes in cloud.items()} for policy, cloud in clouds.items() if policy != "static"}
    assert all(mask == capacities["transition"] for mask in capacities.values())
    for policy, cloud in clouds.items():
        all_codes = [tuple(code) for codes in cloud.values() for code in codes]
        assert len(all_codes) == len(set(all_codes)), policy
        assert all(code not in base_owners for codes in cloud.values() for code in map(tuple, codes[1:]))
    config = {"seed": seed, "seed_role": "alias construction; frozen training checkpoint base seed remains 123",
        "catalog_items": len(bases), "shared_recipients": len(receipts), "shared_recipient_hash": identity([r["recipient"] for r in receipts]),
        "equal_capacity_mask_hash": identity(capacities["transition"]), "support_definition": "exact recipient train frequency and incoming predecessor count; donor log2-frequency bin matched",
        "bin_definition": "floor(log2(train_frequency+1))", "edited_position": length - 1,
        "source_split": "each original interaction sequence except its final validation/test items",
        "ownership_checks": "base and alternate globally unique within each policy; no donor full-ID rebinding",
        "joint_feasibility": "sorted recipients; deterministic legal fallback; no policy commits unless all controls have a legal unused candidate",
        "skipped": dict(skipped), "equal_receipt_control_coordinates": {
            policy: sum(clouds[policy][r["recipient"]][1] == clouds["transition"][r["recipient"]][1] for r in receipts)
            for policy in POLICIES[2:]}, "receipts": receipts}
    return clouds, config


def load_native_audit(source_root):
    script = Path(__file__).resolve().with_name("tiger_cloud_audit.py")
    spec = importlib.util.spec_from_file_location("source_native_tiger_cloud_audit", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def strict_processor_type(torch, LogitsProcessor):
    class StrictCloudProcessor(LogitsProcessor):
        def __init__(self, cloud, codebook_size, beams, visited_lists, device):
            entries = [(item, code) for item in sorted(cloud) for code in cloud[item]]
            self.codes = torch.tensor([code for item, code in entries], dtype=torch.long, device=device)
            self.length = self.codes.shape[1]
            self.codes = self.codes + torch.arange(self.length, device=device)[None] * codebook_size
            owners = [item for item, code in entries]
            self.valid = torch.tensor([[owner not in visited for owner in owners] for visited in visited_lists], dtype=torch.bool, device=device)
            self.beams = beams

        def __call__(self, input_ids, scores):
            depth = input_ids.shape[1] - 1
            if depth >= self.length:
                raise RuntimeError("Native generation exceeded complete code length")
            batch = self.valid.shape[0]
            assert input_ids.shape[0] == batch * self.beams
            possible = self.valid[:, None, :].expand(batch, self.beams, -1).reshape(batch * self.beams, -1)
            if depth:
                possible = possible & (input_ids[:, None, 1:] == self.codes[None, :, :depth]).all(dim=-1)
            tokens = self.codes[:, depth].expand(input_ids.shape[0], -1)
            counts = torch.zeros_like(scores, dtype=torch.int32)
            counts.scatter_add_(1, tokens, possible.to(torch.int32))
            allowed = counts > 0
            if not allowed.any(dim=1).all():
                raise RuntimeError("No legal unvisited continuation for a native beam")
            return scores.masked_fill(~allowed, -torch.inf)
    return StrictCloudProcessor


def coordinate_owners(cloud, codebook_size):
    owner = {}
    for item, alternatives in cloud.items():
        for index, code in enumerate(alternatives):
            owner[tuple(token + position * codebook_size for position, token in enumerate(code))] = (item, index)
    return owner


def decode_prediction(codes, owner, target):
    coordinates = []
    items = []
    first_types = {}
    for rank, code in enumerate(codes, 1):
        key = tuple(code)
        if key not in owner:
            raise RuntimeError(f"Unknown generated full coordinate: {key}")
        item, coordinate_index = owner[key]
        coordinates.append({"item": item, "coordinate_index": coordinate_index, "coordinate_rank": rank, "tokens": code})
        if item not in first_types:
            items.append(item)
            first_types[item] = coordinate_index
    item_rank = items.index(target) + 1 if target in items else None
    coordinate_rank = next((entry["coordinate_rank"] for entry in coordinates if entry["item"] == target), None)
    return {"predictions": items, "predicted_coordinates": coordinates,
        "returned_distinct_items": len(items), "target_rank": item_rank, "target_coordinate_rank": coordinate_rank,
        "ndcg@10": 1 / math.log2(item_rank + 1) if item_rank else 0.0, "recall@10": float(item_rank is not None),
        "native_coordinate_ndcg@10": 1 / math.log2(coordinate_rank + 1) if coordinate_rank else 0.0,
        "alternate_entering_returned_top10": sum(entry["coordinate_index"] > 0 for entry in coordinates),
        "alternate_first_coordinate_for_item": sum(index > 0 for index in first_types.values()),
        "alternate_target_winning_in_returned_list": bool(target in first_types and first_types[target] > 0)}


def native_eval_loader(audit, config, eval_limit):
    # EvalSampler is identical for extended/non-extended training datasets; avoid constructing unused expanded training prefixes.
    dataset = audit.Dataset.create(inter_json_path=config["dataset"]["inter_json_path"],
        max_sequence_length=config["dataset"]["max_sequence_length"],
        sampler_type=config["dataset"]["sampler_type"], is_extended=False)
    _, _, sampler = dataset.get_samplers()
    if eval_limit > 0:
        sampler = audit.Subset(sampler, list(range(min(eval_limit, len(sampler)))))
    processor = audit.BatchProcessor.create(config["dataset"]["index_json_path"],
        config["dataset"]["num_codebooks"], config["model"]["user_ids_count"])
    return audit.DataLoader(sampler, batch_size=config["dataloader"]["validation_batch_size"],
                            drop_last=False, shuffle=False, collate_fn=processor)


def run_cell(policy, cloud, cell, fingerprint, audit, config, checkpoint, args, baseline):
    done = cell / "cell.json"
    predictions_path = cell / "predictions.jsonl"
    if done.exists():
        metadata = read_json(done)
        if metadata["fingerprint"] != fingerprint or digest(predictions_path) != metadata["predictions_sha256"]:
            raise RuntimeError(f"Cached cell protocol/integrity mismatch: {cell}")
        print(json.dumps({"policy": policy, "status": "RESUMED_COMPLETE", "progress_percent": 100}), flush=True)
        return metadata, [json.loads(line) for line in predictions_path.read_text(encoding="utf-8").splitlines()]
    torch = audit.torch
    from transformers import LogitsProcessor
    device = torch.device(args.device)
    audit.utils.DEVICE = device
    model = audit.make_tiger_model(config, cloud, config["dataset"]["num_codebooks"])
    model.load_state_dict(checkpoint, strict=True)
    model.requires_grad_(False)
    model.eval()
    processor = strict_processor_type(torch, LogitsProcessor)
    captured = {}
    model.logits_processor = lambda visited_items: processor(cloud, config["model"]["codebook_size"], 20, captured["visited"], device)
    loader = native_eval_loader(audit, config, args.eval_limit)
    count = len(loader.dataset)
    records = []
    started = time.perf_counter()
    cell.mkdir(parents=True, exist_ok=True)
    partial = predictions_path.with_name("predictions.jsonl.partial")
    base_rows = {row["user_id"]: row for row in baseline} if baseline else {}
    owners = coordinate_owners(cloud, config["model"]["codebook_size"])
    with partial.open("w", encoding="utf-8") as output, torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            users = batch["user.ids"].tolist()
            targets = batch["labels.ids"].tolist()
            flat = batch["visited.ids"].tolist()
            captured["visited"] = []
            offset = 0
            for length in batch["visited.length"].tolist():
                captured["visited"].append(set(flat[offset:offset + length]))
                offset += length
            batch = {key: value.to(device) for key, value in batch.items()}
            codes = model(batch)["predictions"].detach().cpu().tolist()
            for user, target, prediction in zip(users, targets, codes):
                row = {"user_id": user, "target": target, "policy": policy,
                       **decode_prediction(prediction, owners, target)}
                if baseline:
                    base = base_rows[user]
                    assert target == base["target"]
                    row.update({"static_target_rank": base["target_rank"],
                        "item_ranking_changed": row["predictions"] != base["predictions"],
                        "target_rank_changed": row["target_rank"] != base["target_rank"],
                        "delta_ndcg@10": row["ndcg@10"] - base["ndcg@10"],
                        "delta_recall@10": row["recall@10"] - base["recall@10"]})
                output.write(json.dumps(row, separators=(",", ":")) + "\n")
                records.append(row)
            if batch_index % 25 == 0 or len(records) == count:
                print(json.dumps({"policy": policy, "users_done": len(records), "users_total": count,
                                  "progress_percent": round(100 * len(records) / count, 2), "utc": utc()}), flush=True)
    os.replace(partial, predictions_path)
    metric_keys = ["ndcg@10", "recall@10", "native_coordinate_ndcg@10", "returned_distinct_items",
                   "alternate_entering_returned_top10", "alternate_first_coordinate_for_item",
                   "alternate_target_winning_in_returned_list"]
    if baseline:
        metric_keys += ["item_ranking_changed", "target_rank_changed", "delta_ndcg@10", "delta_recall@10"]
    metadata = {"policy": policy, "status": "COMPLETE", "fingerprint": fingerprint,
        "users": len(records), "wall_seconds": time.perf_counter() - started, "completed_utc": utc(),
        "metrics": {key: sum(float(row[key]) for row in records) / len(records) for key in metric_keys},
        "predictions_path": str(predictions_path.resolve()), "predictions_sha256": digest(predictions_path),
        "actual_alias_use_observed": any(row["alternate_entering_returned_top10"] > 0 for row in records),
        "item_ranking_changes_observed": any(row.get("item_ranking_changed", False) for row in records)}
    metadata["metrics"].update({
        "queries_with_any_returned_alias_rate": sum(row["alternate_entering_returned_top10"] > 0 for row in records) / len(records),
        "alternate_returned_coordinate_rate": sum(row["alternate_entering_returned_top10"] for row in records) / sum(len(row["predicted_coordinates"]) for row in records),
        "alternate_first_coordinate_item_rate": sum(row["alternate_first_coordinate_for_item"] for row in records) / sum(row["returned_distinct_items"] for row in records)})
    save_json(done, metadata)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metadata, records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=[2024, 2025, 2026], default=2024)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-limit", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cpu-threads", type=int, default=3)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    code_root = args.source_root / "TIGER" / "tiger"
    config_path = args.config or code_root / "configs" / "tiger_train_config.json"
    native_seed123_checkpoint = Path(__file__).resolve().parents[2] / "checkpoints" / "tiger" / "tiger_ckpt_bestval_13312.pt"
    checkpoint_path = args.checkpoint or native_seed123_checkpoint
    if digest(checkpoint_path) != digest(native_seed123_checkpoint):
        raise ValueError("This E03 adapter freezes the original seed123 bestval checkpoint; override must be an identical copy")
    config = read_json(config_path)
    for key in ["inter_json_path", "index_json_path"]:
        config["dataset"][key] = str((code_root / config["dataset"][key]).resolve())
    config["model"].update({"num_beams": 20, "top_k": 10})
    config["dataloader"].update({"train_batch_size": args.batch_size, "validation_batch_size": args.batch_size})
    mapping = read_json(config["dataset"]["index_json_path"])
    interactions = read_json(config["dataset"]["inter_json_path"])
    clouds, receipt = construct_matched_clouds(mapping, interactions, args.seed, config["model"]["codebook_size"])
    protocol = {"implementation": "user-supplied third-party PyTorch TIGER; original native Transformer forward/generate",
        "frozen_checkpoint_base_seed": 123, "checkpoint": str(checkpoint_path.resolve()), "checkpoint_sha256": digest(checkpoint_path),
        "native_audit_sha256": digest(args.Path(__file__).resolve().with_name("tiger_cloud_audit.py")),
        "adapter_sha256": digest(__file__), "mapping_sha256": digest(config["dataset"]["index_json_path"]),
        "interactions_sha256": digest(config["dataset"]["inter_json_path"]), "config": config,
        "beam": 20, "returned_coordinate_top_k": 10, "eval_limit": args.eval_limit,
        "no_training": True, "no_test_target_alias_construction": True,
        "aggregation": "first coordinate per item in native returned top10; no extra candidates generated to fill duplicate slots",
        "winning_definition": "alternate is first returned coordinate for an item; does not claim an unseen base coordinate has lower exhaustive score",
        "processor_correction": "explicit full-code ownership and prefix legality; visited length mask preserves real item ID 0 and excludes all its aliases only when actually visited",
        "graph_path": "N/A; native TIGER has no graph retrieval path", "created_utc": utc()}
    seed_root = args.output / ("seed" + str(args.seed))
    save_json(seed_root / "protocol.json", protocol)
    save_json(seed_root / "receipt.json", receipt)
    save_json(seed_root / "clouds.json", clouds)
    if args.prepare_only:
        print(json.dumps({"status": "PREPARED_ONLY", "seed": args.seed, "recipients": receipt["shared_recipients"],
                          "protocol": str((seed_root / "protocol.json").resolve())}), flush=True)
        return
    audit = load_native_audit(args.source_root)
    audit.torch.set_num_threads(args.cpu_threads)
    audit.torch.manual_seed(args.seed)
    audit.utils.DEVICE = audit.torch.device(args.device)
    checkpoint = audit.torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    invariant = {key: value for key, value in protocol.items() if key not in {"created_utc"}}
    baseline_fingerprint = identity({"protocol": invariant, "cloud": clouds["static"]})
    baseline_metadata, baseline = run_cell("static", clouds["static"], args.output / "static", baseline_fingerprint,
                                           audit, config, checkpoint, args, None)
    results = {"static": baseline_metadata}
    for policy in POLICIES[1:]:
        fingerprint = identity({"protocol": invariant, "alias_seed": args.seed, "cloud": clouds[policy]})
        results[policy], _ = run_cell(policy, clouds[policy], seed_root / policy, fingerprint,
                                     audit, config, checkpoint, args, baseline)
    save_json(seed_root / "result.json", {"status": "EVALUATION_COMPLETE", "seed": args.seed,
        "frozen_training_seed": 123, "policies": results, "shared_recipients": receipt["shared_recipients"],
        "interpretation": "preserve positive, negative and zero changes; shared checkpoint only tests construction randomness"})


if __name__ == "__main__":
    main()
