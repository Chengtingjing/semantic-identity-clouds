import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--category', default='Beauty')
    parser.add_argument('--model_name', default='all-MiniLM-L6-v2')
    parser.add_argument('--index_factory', default='OPQ4,IVF1,PQ4x8')
    parser.add_argument('--strength', type=float, default=0.1)
    parser.add_argument('--version_digits', type=int, default=1)
    parser.add_argument('--context_k', type=int, default=5)
    parser.add_argument('--min_transition_count', type=int, default=2)
    parser.add_argument('--output_suffix', default=None)
    return parser.parse_args()


def resolve_item(value, id2item, valid_items):
    if isinstance(value, int):
        return id2item[value]
    if isinstance(value, str) and value in valid_items:
        return value
    if isinstance(value, str) and value.isdigit() and int(value) in id2item:
        return id2item[int(value)]
    return value


def main():
    args = parse_args()
    processed = Path('cache') / 'AmazonReviews2014' / args.category / 'processed'
    sem_path = processed / f'{args.model_name}_{args.index_factory}.sem_ids'
    seq_path = processed / 'all_item_seqs.json'
    id_path = processed / 'id_mapping.json'
    if args.output_suffix is None:
        args.output_suffix = f'drift{int(args.strength * 100):02d}'
    out_path = processed / f'{args.model_name}_{args.index_factory}.{args.output_suffix}.sem_ids'

    item2sem = json.loads(sem_path.read_text())
    valid_items = set(item2sem.keys())
    all_item_seqs = json.loads(seq_path.read_text())
    id_mapping = json.loads(id_path.read_text())
    if isinstance(id_mapping['id2item'], list):
        id2item = {idx: item for idx, item in enumerate(id_mapping['id2item'])}
    else:
        id2item = {int(k): v for k, v in id_mapping['id2item'].items()}

    incoming = {}
    for user_seq in all_item_seqs.values():
        train_seq = user_seq[:-2]
        for prev_id, next_id in zip(train_seq[:-1], train_seq[1:]):
            prev_item = resolve_item(prev_id, id2item, valid_items)
            next_item = resolve_item(next_id, id2item, valid_items)
            item_counts = incoming.setdefault(next_item, {})
            item_counts[prev_item] = item_counts.get(prev_item, 0) + 1

    candidates = []
    for item, counts in incoming.items():
        contexts = [(ctx, c) for ctx, c in counts.items() if c >= args.min_transition_count]
        if contexts:
            candidates.append((sum(c for _, c in contexts), item, sorted(contexts, key=lambda x: (-x[1], x[0]))))
    candidates.sort(reverse=True)

    n_drift = max(1, int(round(len(candidates) * args.strength)))
    changed = 0
    for _, item, contexts in candidates[:n_drift]:
        base = list(item2sem[item])
        drifted = list(base)
        n_digit = len(base)
        for digit in range(max(0, n_digit - args.version_digits), n_digit):
            votes = {}
            for ctx, count in contexts[:args.context_k]:
                token = item2sem[ctx][digit]
                votes[token] = votes.get(token, 0) + count
            if votes:
                drifted[digit] = max(votes.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        if drifted != base:
            item2sem[item] = drifted
            changed += 1

    out_path.write_text(json.dumps(item2sem))
    manifest = {
        'base_sem_ids': str(sem_path),
        'drift_sem_ids': str(out_path),
        'strength': args.strength,
        'version_digits': args.version_digits,
        'candidate_items': len(candidates),
        'target_drift_items': n_drift,
        'changed_items': changed,
    }
    (processed / f'{args.model_name}_{args.index_factory}.{args.output_suffix}.manifest.json').write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
