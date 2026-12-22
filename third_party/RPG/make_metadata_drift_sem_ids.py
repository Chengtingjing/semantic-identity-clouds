import argparse
import json
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", default="Beauty")
    parser.add_argument("--model_name", default="all-MiniLM-L6-v2")
    parser.add_argument("--index_factory", default="OPQ4,IVF1,PQ4x8")
    parser.add_argument("--strength", type=float, default=0.10)
    parser.add_argument("--copy_digits", type=int, default=1)
    parser.add_argument("--context_k", type=int, default=5)
    parser.add_argument("--min_transition_count", type=int, default=2)
    parser.add_argument("--sent_emb_dim", type=int, default=384)
    parser.add_argument("--encode_batch_size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output_suffix", default=None)
    return parser.parse_args()


def resolve_item(value, id2item, valid_items):
    if isinstance(value, int):
        return id2item[value]
    if isinstance(value, str) and value in valid_items:
        return value
    if isinstance(value, str) and value.isdigit() and int(value) in id2item:
        return id2item[int(value)]
    return value


def normalize(x):
    denom = np.linalg.norm(x, axis=1, keepdims=True)
    denom[denom == 0] = 1.0
    return x / denom


def snippet(text, max_chars=160):
    text = " ".join(str(text).split())
    if "." in text:
        text = text.split(".", 1)[0]
    return text[:max_chars]


def main():
    args = parse_args()
    if not (0 < args.strength <= 1.0):
        raise ValueError("--strength must be in (0, 1].")

    processed = Path("cache") / "AmazonReviews2014" / args.category / "processed"
    sem_path = processed / f"{args.model_name}_{args.index_factory}.sem_ids"
    emb_path = processed / f"{args.model_name}.sent_emb"
    meta_path = processed / "metadata.sentence.json"
    seq_path = processed / "all_item_seqs.json"
    id_path = processed / "id_mapping.json"
    if args.output_suffix is None:
        args.output_suffix = f"metadrift{int(args.strength * 100):02d}"
    out_path = processed / f"{args.model_name}_{args.index_factory}.{args.output_suffix}.sem_ids"
    manifest_path = processed / f"{args.model_name}_{args.index_factory}.{args.output_suffix}.manifest.json"

    item2sem = json.loads(sem_path.read_text())
    item2meta = json.loads(meta_path.read_text(encoding="utf-8"))
    all_item_seqs = json.loads(seq_path.read_text())
    id_mapping = json.loads(id_path.read_text())
    valid_items = set(item2sem.keys())
    if isinstance(id_mapping["id2item"], list):
        id2item = {idx: item for idx, item in enumerate(id_mapping["id2item"])}
    else:
        id2item = {int(k): v for k, v in id_mapping["id2item"].items()}

    ordered_items = [id2item[i] for i in range(1, len(id2item))]
    base_embs = np.fromfile(emb_path, dtype=np.float32).reshape(-1, args.sent_emb_dim)
    if base_embs.shape[0] != len(ordered_items):
        raise ValueError(
            f"Embedding/item mismatch: {base_embs.shape[0]} embeddings for {len(ordered_items)} items"
        )

    incoming = {}
    for user_seq in all_item_seqs.values():
        train_seq = user_seq[:-2]
        for prev_id, next_id in zip(train_seq[:-1], train_seq[1:]):
            prev_item = resolve_item(prev_id, id2item, valid_items)
            next_item = resolve_item(next_id, id2item, valid_items)
            if prev_item not in valid_items or next_item not in valid_items:
                continue
            counts = incoming.setdefault(next_item, {})
            counts[prev_item] = counts.get(prev_item, 0) + 1

    candidates = []
    for item, counts in incoming.items():
        contexts = [(ctx, c) for ctx, c in counts.items() if c >= args.min_transition_count]
        if contexts:
            contexts = sorted(contexts, key=lambda kv: (-kv[1], kv[0]))
            candidates.append((sum(c for _, c in contexts), item, contexts))
    candidates.sort(reverse=True)
    n_drift = max(1, int(round(len(candidates) * args.strength)))
    selected = candidates[:n_drift]

    perturbed_texts = []
    selected_items = []
    for _, item, contexts in selected:
        base_text = item2meta.get(item, "")
        context_bits = []
        for ctx, count in contexts[: args.context_k]:
            context_bits.append(f"{snippet(item2meta.get(ctx, ctx))} ({count})")
        perturbed = (
            f"{snippet(base_text, max_chars=480)}. "
            f"Updated catalog title and description context: {'; '.join(context_bits)}."
        )
        perturbed_texts.append(perturbed)
        selected_items.append(item)

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(f"sentence-transformers/{args.model_name}").to(args.device)
    drift_embs = model.encode(
        perturbed_texts,
        convert_to_numpy=True,
        batch_size=args.encode_batch_size,
        show_progress_bar=True,
        device=args.device,
    ).astype(np.float32)

    base_norm = normalize(base_embs.astype(np.float32))
    drift_norm = normalize(drift_embs)
    item_to_index = {item: idx for idx, item in enumerate(ordered_items)}

    changed = 0
    nearest_records = []
    copy_digits = max(1, min(args.copy_digits, len(next(iter(item2sem.values())))))
    for row_idx, item in enumerate(selected_items):
        sims = base_norm @ drift_norm[row_idx]
        self_idx = item_to_index[item]
        sims[self_idx] = -np.inf
        top = np.argpartition(-sims, kth=min(25, len(sims) - 1))[: min(25, len(sims))]
        top = top[np.argsort(-sims[top])]

        base_code = list(item2sem[item])
        chosen_idx = None
        drifted = None
        for idx in top:
            neighbor = ordered_items[int(idx)]
            neighbor_code = list(item2sem[neighbor])
            candidate = list(base_code)
            candidate[-copy_digits:] = neighbor_code[-copy_digits:]
            if candidate != base_code:
                chosen_idx = int(idx)
                drifted = candidate
                break

        if drifted is None:
            chosen_idx = int(top[0])
            drifted = list(base_code)

        neighbor_item = ordered_items[chosen_idx]
        if drifted != base_code:
            item2sem[item] = drifted
            changed += 1
        nearest_records.append(
            {
                "item": item,
                "nearest_metadata_item": neighbor_item,
                "nearest_cosine": float(sims[chosen_idx]),
                "changed": drifted != base_code,
            }
        )

    out_path.write_text(json.dumps(item2sem), encoding="utf-8")
    manifest = {
        "base_sem_ids": str(sem_path),
        "drift_sem_ids": str(out_path),
        "metadata_sentence_file": str(meta_path),
        "base_embedding_file": str(emb_path),
        "strength": args.strength,
        "copy_digits": copy_digits,
        "context_k": args.context_k,
        "min_transition_count": args.min_transition_count,
        "candidate_items": len(candidates),
        "target_drift_items": n_drift,
        "changed_items": changed,
        "mean_nearest_cosine": float(np.mean([r["nearest_cosine"] for r in nearest_records])),
        "median_nearest_cosine": float(np.median([r["nearest_cosine"] for r in nearest_records])),
        "sample_records": nearest_records[:10],
        "construction": (
            "Selected high-transition target items, appended top predecessor metadata snippets to "
            "their catalog text, re-encoded the perturbed text with MiniLM, and copied the final "
            "semantic-ID digit from the nearest metadata neighbor when that changed the target code."
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
