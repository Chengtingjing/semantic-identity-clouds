import argparse
import copy
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset


ROOT = Path(__file__).resolve().parents[2]
TIGER_ROOT = ROOT / "third_party" / "TIGER"
TIGER_CODE = TIGER_ROOT / "tiger"
if str(TIGER_CODE) not in sys.path:
    sys.path.insert(0, str(TIGER_CODE))

from modeling import utils  # noqa: E402
from modeling.dataloader import BatchProcessor  # noqa: E402
from modeling.dataset import Dataset  # noqa: E402
from modeling.loss import IdentityLoss  # noqa: E402
from modeling.models import TigerModel  # noqa: E402
from transformers import LogitsProcessor  # noqa: E402


SEEDS = {
    "static": 0,
    "transition": 17,
    "in_context_random": 23,
    "global_random": 29,
}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def build_predecessor_votes(user_interactions):
    votes = defaultdict(Counter)
    for seq in user_interactions.values():
        for prev_item, target_item in zip(seq[:-1], seq[1:]):
            votes[int(target_item)][int(prev_item)] += 1
    return votes


def codebook_histories(user_interactions):
    contexts = defaultdict(list)
    for seq in user_interactions.values():
        for prev_item, target_item in zip(seq[:-1], seq[1:]):
            contexts[int(target_item)].append(int(prev_item))
    return contexts


def make_cloud_codes(mapping, user_interactions, policy, seed=0, replace_depth=1):
    """Return item -> [base_code, optional_alt_code].

    The audit intentionally changes only suffix codebooks and only keeps
    non-colliding alternates, so generated semantic IDs can be mapped back to a
    single catalog item during item-level evaluation.
    """
    rng = random.Random(seed)
    item_ids = sorted(int(k) for k in mapping)
    base_codes = {int(k): tuple(int(x) for x in v) for k, v in mapping.items()}
    occupied = set(base_codes.values())
    votes = build_predecessor_votes(user_interactions)
    contexts = codebook_histories(user_interactions)
    all_sources = item_ids[:]
    cloud = {item: [list(code)] for item, code in base_codes.items()}
    skipped_collision = 0
    skipped_no_context = 0
    changed = 0
    depth = max(1, int(replace_depth))

    for item in item_ids:
        base = base_codes[item]
        source = None
        if policy == "static":
            continue
        if policy == "transition":
            if not votes[item]:
                skipped_no_context += 1
                continue
            source = votes[item].most_common(1)[0][0]
        elif policy == "in_context_random":
            local = contexts[item]
            if not local:
                skipped_no_context += 1
                continue
            source = rng.choice(local)
        elif policy == "global_random":
            source = rng.choice(all_sources)
        else:
            raise ValueError(f"Unknown policy: {policy}")

        alt = list(base)
        source_code = base_codes[source]
        alt[-depth:] = source_code[-depth:]
        alt = tuple(alt)
        if alt == base:
            continue
        if alt in occupied:
            skipped_collision += 1
            continue
        cloud[item].append(list(alt))
        occupied.add(alt)
        changed += 1

    return cloud, {
        "policy": policy,
        "replace_depth": depth,
        "items": len(item_ids),
        "versioned_items": changed,
        "versioned_fraction": changed / max(1, len(item_ids)),
        "skipped_collision": skipped_collision,
        "skipped_no_context": skipped_no_context,
        "coordinates": sum(len(v) for v in cloud.values()),
    }


class CloudItemsLogitsProcessor(LogitsProcessor):
    def __init__(self, cloud_codes, num_codebooks, codebook_size, num_beams, visited_items):
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.num_beams = num_beams

        coord_codes = []
        coord_items = []
        for item_id in sorted(cloud_codes):
            for code in cloud_codes[item_id]:
                if len(code) != num_codebooks:
                    raise ValueError("All semantic IDs must have the same length")
                coord_codes.append(code)
                coord_items.append(item_id)

        codes = torch.tensor(coord_codes, dtype=torch.long, device=utils.DEVICE)
        codes = codes + torch.arange(num_codebooks, device=utils.DEVICE)[None] * codebook_size
        item_ids = torch.tensor(coord_items, dtype=torch.long, device=utils.DEVICE)

        visited_items = visited_items.to(utils.DEVICE)
        keep = item_ids[None, :] != visited_items[:, :, None]
        keep = keep.all(dim=1)
        self.codes = codes[None, :, :].tile([visited_items.shape[0], 1, 1])
        self.codes[~keep] = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        next_sid = (
            torch.minimum(
                input_ids[:, -1].max() // self.codebook_size,
                torch.as_tensor(self.num_codebooks - 1, device=input_ids.device),
            ).item()
            + 1
        ) % self.num_codebooks

        next_tokens = self.codes[:, None, :, next_sid].tile([1, self.num_beams, 1])
        next_tokens = next_tokens.reshape(next_tokens.shape[0] * next_tokens.shape[1], next_tokens.shape[2])

        if next_sid != 0:
            prefixes = self.codes[:, None, :, :next_sid].tile([1, self.num_beams, 1, 1])
            prefixes = prefixes.reshape(prefixes.shape[0] * prefixes.shape[1], prefixes.shape[2], prefixes.shape[3])
            current = input_ids[:, -next_sid:]
            possible = (torch.eq(current[:, None, :], prefixes).long().sum(dim=-1) == next_sid)
            next_tokens[~possible] = (next_sid + 1) * self.codebook_size

        scores_mask = torch.zeros_like(scores).bool()
        scores_mask = torch.scatter_add(
            input=scores_mask,
            dim=-1,
            index=next_tokens,
            src=torch.ones_like(next_tokens).bool(),
        )
        scores[:, : next_sid * self.codebook_size] = -torch.inf
        scores[:, (next_sid + 1) * self.codebook_size :] = -torch.inf
        scores[~scores_mask.bool()] = -torch.inf
        return scores


class CloudMetric:
    def __init__(self, cloud_codes, k, num_codebooks, codebook_size, kind):
        self.k = k
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.kind = kind
        self.code_to_items = defaultdict(set)
        offsets = [i * codebook_size for i in range(num_codebooks)]
        for item_id, codes in cloud_codes.items():
            for code in codes:
                offset_code = tuple(int(code[i]) + offsets[i] for i in range(num_codebooks))
                self.code_to_items[offset_code].add(int(item_id))

    def __call__(self, inputs, pred_prefix, labels_prefix):
        predictions = inputs[pred_prefix].detach().cpu().long().numpy()
        labels = inputs[f"{labels_prefix}.ids"].detach().cpu().long().numpy().reshape(-1)
        out = []
        discounts = [1.0 / math.log2(i + 2) for i in range(self.k)]
        for row, label in zip(predictions, labels):
            value = 0.0
            for rank, pred_code in enumerate(row[: self.k]):
                if int(label) in self.code_to_items.get(tuple(int(x) for x in pred_code), set()):
                    value = discounts[rank] if self.kind == "ndcg" else 1.0
                    break
            out.append(value)
        return out


def make_tiger_model(config, cloud_codes, num_codebooks):
    codebook_size = config["model"]["codebook_size"]
    return TigerModel(
        embedding_dim=config["model"]["embedding_dim"],
        codebook_size=codebook_size,
        sem_id_len=num_codebooks,
        user_ids_count=config["model"]["user_ids_count"],
        num_positions=config["model"]["num_positions"],
        num_heads=config["model"]["num_heads"],
        num_encoder_layers=config["model"]["num_encoder_layers"],
        num_decoder_layers=config["model"]["num_decoder_layers"],
        dim_feedforward=config["model"]["dim_feedforward"],
        num_beams=config["model"]["num_beams"],
        num_return_sequences=config["model"]["top_k"],
        activation=config["model"]["activation"],
        d_kv=config["model"]["d_kv"],
        dropout=config["model"]["dropout"],
        layer_norm_eps=config["model"]["layer_norm_eps"],
        initializer_range=config["model"]["initializer_range"],
        logits_processor=lambda visited_items: CloudItemsLogitsProcessor(
            cloud_codes=cloud_codes,
            num_codebooks=num_codebooks,
            codebook_size=codebook_size,
            num_beams=config["model"]["num_beams"],
            visited_items=visited_items,
        ),
    ).to(utils.DEVICE)


def offset_tuple(code, num_codebooks, codebook_size):
    return tuple(int(code[i]) + i * codebook_size for i in range(num_codebooks))


def prediction_diagnostic(predictions, cloud_codes, num_codebooks, codebook_size):
    base_codes = set()
    alt_codes = set()
    for codes in cloud_codes.values():
        if not codes:
            continue
        base_codes.add(offset_tuple(codes[0], num_codebooks, codebook_size))
        for code in codes[1:]:
            alt_codes.add(offset_tuple(code, num_codebooks, codebook_size))

    out = {
        "predicted_codes": 0,
        "base_code_predictions": 0,
        "alt_code_predictions": 0,
        "unknown_code_predictions": 0,
        "top1_alt_examples": 0,
        "any_alt_topk_examples": 0,
    }
    unique = set()
    for row in predictions:
        has_alt = False
        for rank, pred_code in enumerate(row):
            key = tuple(int(x) for x in pred_code)
            unique.add(key)
            out["predicted_codes"] += 1
            if key in alt_codes:
                out["alt_code_predictions"] += 1
                has_alt = True
                if rank == 0:
                    out["top1_alt_examples"] += 1
            elif key in base_codes:
                out["base_code_predictions"] += 1
            else:
                out["unknown_code_predictions"] += 1
        if has_alt:
            out["any_alt_topk_examples"] += 1
    out["unique_predicted_codes"] = len(unique)
    out["alt_prediction_rate"] = out["alt_code_predictions"] / out["predicted_codes"] if out["predicted_codes"] else 0.0
    return out


def merge_prediction_diagnostics(parts):
    keys = [
        "predicted_codes",
        "base_code_predictions",
        "alt_code_predictions",
        "unknown_code_predictions",
        "top1_alt_examples",
        "any_alt_topk_examples",
    ]
    merged = {key: 0 for key in keys}
    unique_sum = 0
    for part in parts:
        for key in keys:
            merged[key] += part[key]
        unique_sum += part["unique_predicted_codes"]
    merged["unique_predicted_codes_sum_over_batches"] = unique_sum
    merged["alt_prediction_rate"] = merged["alt_code_predictions"] / merged["predicted_codes"] if merged["predicted_codes"] else 0.0
    return merged


def evaluate(model, dataloader, metrics, cloud_codes, num_codebooks, codebook_size):
    model.eval()
    collected = {name: [] for name in metrics}
    diagnostics = []
    with torch.inference_mode():
        for batch in dataloader:
            for key, value in batch.items():
                batch[key] = value.to(utils.DEVICE)
            batch.update(model(batch))
            for name, metric in metrics.items():
                collected[name].extend(metric(batch, "predictions", "labels"))
            diagnostics.append(
                prediction_diagnostic(
                    batch["predictions"].detach().cpu().numpy(),
                    cloud_codes,
                    num_codebooks,
                    codebook_size,
                )
            )
    return {
        "metrics": {name: float(np.mean(values)) for name, values in collected.items()},
        "prediction_diagnostic": merge_prediction_diagnostics(diagnostics),
    }


def make_metrics(cloud_codes, config):
    return {
        "ndcg@10": CloudMetric(
            cloud_codes,
            10,
            config["dataset"]["num_codebooks"],
            config["model"]["codebook_size"],
            "ndcg",
        ),
        "recall@10": CloudMetric(
            cloud_codes,
            10,
            config["dataset"]["num_codebooks"],
            config["model"]["codebook_size"],
            "recall",
        ),
    }


def train_steps(model, dataloader, steps, lr):
    model.train()
    loss_fn = IdentityLoss(predictions_prefix="loss", output_prefix="loss")
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    iterator = iter(dataloader)
    losses = []
    for step in range(steps):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(dataloader)
            batch = next(iterator)
        for key, value in batch.items():
            batch[key] = value.to(utils.DEVICE)
        batch.update(model(batch))
        loss = loss_fn(batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
        if (step + 1) % 100 == 0 or step + 1 == steps:
            print(f"[train] step={step + 1} loss={losses[-1]:.6f}", flush=True)
    return losses


def train_with_validation_selection(
    model,
    train_loader,
    validation_loader,
    static_cloud,
    config,
    steps,
    lr,
    eval_every,
    metric_name,
    base_updates,
):
    loss_fn = IdentityLoss(predictions_prefix="loss", output_prefix="loss")
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    iterator = iter(train_loader)
    losses = []
    history = []
    best = {
        "metric": -float("inf"),
        "step": base_updates,
        "checkpoint": copy.deepcopy(model.state_dict()),
    }
    metrics = make_metrics(static_cloud, config)

    def validate(global_step):
        nonlocal best
        model_eval = make_tiger_model(config, static_cloud, config["dataset"]["num_codebooks"])
        model_eval.load_state_dict(model.state_dict())
        result = evaluate(
            model_eval,
            validation_loader,
            metrics,
            static_cloud,
            config["dataset"]["num_codebooks"],
            config["model"]["codebook_size"],
        )
        score = result["metrics"][metric_name]
        row = {"step": global_step, **result["metrics"]}
        history.append(row)
        if score > best["metric"]:
            best = {
                "metric": score,
                "step": global_step,
                "checkpoint": copy.deepcopy(model.state_dict()),
            }
        print(f"[valid] step={global_step} {metric_name}={score:.6f} best_step={best['step']}", flush=True)

    validate(base_updates)
    model.train()
    for step in range(steps):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        for key, value in batch.items():
            batch[key] = value.to(utils.DEVICE)
        batch.update(model(batch))
        loss = loss_fn(batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
        global_step = base_updates + step + 1
        if (step + 1) % 100 == 0 or step + 1 == steps:
            print(f"[train] step={step + 1} global_step={global_step} loss={losses[-1]:.6f}", flush=True)
        if eval_every > 0 and ((step + 1) % eval_every == 0 or step + 1 == steps):
            validate(global_step)
            model.train()

    return losses, best, history


def build_dataloaders(config, eval_limit, validation_limit=None):
    dataset = Dataset.create(
        inter_json_path=config["dataset"]["inter_json_path"],
        max_sequence_length=config["dataset"]["max_sequence_length"],
        sampler_type=config["dataset"]["sampler_type"],
        is_extended=True,
    )
    train_sampler, validation_sampler, test_sampler = dataset.get_samplers()
    if validation_limit is None:
        validation_limit = eval_limit
    if validation_limit and validation_limit > 0:
        validation_sampler = Subset(validation_sampler, list(range(min(validation_limit, len(validation_sampler)))))
    if eval_limit and eval_limit > 0:
        test_sampler = Subset(test_sampler, list(range(min(eval_limit, len(test_sampler)))))
    batch_processor = BatchProcessor.create(
        config["dataset"]["index_json_path"],
        config["dataset"]["num_codebooks"],
        config["model"]["user_ids_count"],
    )
    train_loader = DataLoader(
        dataset=train_sampler,
        batch_size=config["dataloader"]["train_batch_size"],
        drop_last=True,
        shuffle=True,
        collate_fn=batch_processor,
    )
    eval_loader = DataLoader(
        dataset=test_sampler,
        batch_size=config["dataloader"]["validation_batch_size"],
        drop_last=False,
        shuffle=False,
        collate_fn=batch_processor,
    )
    validation_loader = DataLoader(
        dataset=validation_sampler,
        batch_size=config["dataloader"]["validation_batch_size"],
        drop_last=False,
        shuffle=False,
        collate_fn=batch_processor,
    )
    return train_loader, validation_loader, eval_loader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(TIGER_CODE / "configs" / "tiger_train_config.json"))
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--eval-limit", type=int, default=256)
    parser.add_argument("--beam", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--policies", nargs="+", default=["static", "transition", "in_context_random", "global_random"])
    parser.add_argument("--output", default=str(ROOT / "results" / "E03" / "tiger_cloud_smoke.json"))
    parser.add_argument("--checkpoint-in", default=None)
    parser.add_argument("--checkpoint-out", default=None)
    parser.add_argument("--base-updates", type=int, default=0)
    parser.add_argument("--validation-limit", type=int, default=None)
    parser.add_argument("--select-best-every", type=int, default=0)
    parser.add_argument("--selection-metric", default="ndcg@10")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    config = load_json(Path(args.config))
    config["dataset"]["inter_json_path"] = str((TIGER_CODE / config["dataset"]["inter_json_path"]).resolve())
    config["dataset"]["index_json_path"] = str((TIGER_CODE / config["dataset"]["index_json_path"]).resolve())
    config["model"]["num_beams"] = args.beam
    config["model"]["top_k"] = args.top_k
    config["dataloader"]["train_batch_size"] = args.batch_size
    config["dataloader"]["validation_batch_size"] = args.batch_size

    mapping = load_json(Path(config["dataset"]["index_json_path"]))
    interactions = load_json(Path(config["dataset"]["inter_json_path"]))
    clouds = {}
    summaries = {}
    for policy in args.policies:
        clouds[policy], summaries[policy] = make_cloud_codes(
            mapping=mapping,
            user_interactions=interactions,
            policy=policy,
            seed=SEEDS.get(policy, 0),
            replace_depth=1,
        )

    train_loader, validation_loader, eval_loader = build_dataloaders(config, args.eval_limit, args.validation_limit)
    model = make_tiger_model(config, clouds["static"], config["dataset"]["num_codebooks"])
    if args.checkpoint_in:
        checkpoint = torch.load(args.checkpoint_in, map_location=utils.DEVICE)
        model.load_state_dict(checkpoint)
        if args.select_best_every and args.steps > 0:
            losses, best, validation_history = train_with_validation_selection(
                model,
                train_loader,
                validation_loader,
                clouds["static"],
                config,
                args.steps,
                config["optimizer"]["lr"],
                args.select_best_every,
                args.selection_metric,
                args.base_updates,
            )
            checkpoint = best["checkpoint"]
        else:
            losses = train_steps(model, train_loader, args.steps, config["optimizer"]["lr"]) if args.steps > 0 else []
            checkpoint = copy.deepcopy(model.state_dict())
            validation_history = []
            best = None
        if args.checkpoint_out:
            Path(args.checkpoint_out).parent.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint, args.checkpoint_out)
    else:
        if args.select_best_every and args.steps > 0:
            losses, best, validation_history = train_with_validation_selection(
                model,
                train_loader,
                validation_loader,
                clouds["static"],
                config,
                args.steps,
                config["optimizer"]["lr"],
                args.select_best_every,
                args.selection_metric,
                args.base_updates,
            )
            checkpoint = best["checkpoint"]
        else:
            losses = train_steps(model, train_loader, args.steps, config["optimizer"]["lr"])
            checkpoint = copy.deepcopy(model.state_dict())
            validation_history = []
            best = None
        if args.checkpoint_out:
            Path(args.checkpoint_out).parent.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint, args.checkpoint_out)

    results = {
        "device": str(utils.DEVICE),
        "seed": args.seed,
        "steps": args.steps,
        "base_updates": args.base_updates,
        "total_updates": args.base_updates + args.steps,
        "eval_limit": args.eval_limit,
        "beam": args.beam,
        "top_k": args.top_k,
        "train_loss_first": losses[0] if losses else None,
        "train_loss_last": losses[-1] if losses else None,
        "selection_metric": args.selection_metric if args.select_best_every else None,
        "selection_eval_every": args.select_best_every,
        "validation_limit": args.validation_limit,
        "validation_history": validation_history,
        "best_validation": (
            {"step": best["step"], args.selection_metric: best["metric"]}
            if best is not None else None
        ),
        "policies": {},
    }
    for policy in args.policies:
        model = make_tiger_model(config, clouds[policy], config["dataset"]["num_codebooks"])
        model.load_state_dict(checkpoint)
        metrics = make_metrics(clouds[policy], config)
        policy_eval = evaluate(
            model,
            eval_loader,
            metrics,
            clouds[policy],
            config["dataset"]["num_codebooks"],
            config["model"]["codebook_size"],
        )
        results["policies"][policy] = {
            "cloud_summary": summaries[policy],
            **policy_eval,
        }

    save_json(Path(args.output), results)
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
