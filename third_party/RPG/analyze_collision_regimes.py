# Local diagnostic: relate per-example wins to alternate-ID collision regimes.

import argparse
import json
import os
from collections import Counter, OrderedDict

import numpy as np
from accelerate import Accelerator

from genrec.utils import (
    get_config,
    init_device,
    init_logger,
    init_seed,
    get_dataset,
    get_tokenizer,
    parse_command_line_args,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='RPG')
    parser.add_argument('--dataset', type=str, default='AmazonReviews2014')
    parser.add_argument('--static_npz', type=str, required=True)
    parser.add_argument('--scoring_npz', type=str, required=True)
    parser.add_argument('--graph_npz', type=str, required=True)
    parser.add_argument('--full_npz', type=str, required=True)
    parser.add_argument('--output_json', type=str, required=True)
    parser.add_argument('--output_md', type=str, required=True)
    return parser.parse_known_args()


def hit(npz, metric='recall@10'):
    return np.asarray(npz[metric]) > 0


def mean_or_none(values):
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return None
    return float(values.mean())


def pct_or_none(numer, denom):
    if denom == 0:
        return None
    return float(numer / denom)


def summarize_subset(name, mask, target_has_collision, target_popularity, target_incoming_support):
    n = int(mask.sum())
    return OrderedDict([
        ('subset', name),
        ('n_examples', n),
        ('collision_rate', pct_or_none(int((mask & target_has_collision).sum()), n)),
        ('mean_train_popularity', mean_or_none(target_popularity[mask])),
        ('mean_incoming_support', mean_or_none(target_incoming_support[mask])),
        ('median_train_popularity', None if n == 0 else float(np.median(target_popularity[mask]))),
        ('median_incoming_support', None if n == 0 else float(np.median(target_incoming_support[mask]))),
    ])


def main():
    args, unparsed_args = parse_args()
    command_line_configs = parse_command_line_args(unparsed_args)
    config = get_config(
        model_name=args.model,
        dataset_name=args.dataset,
        config_file=None,
        config_dict=command_line_configs,
    )
    config['device'], config['use_ddp'] = init_device()
    project_dir = os.path.join(config['tensorboard_log_dir'], config['dataset'], config['model'])
    config['accelerator'] = Accelerator(log_with='tensorboard', project_dir=project_dir)

    init_seed(config['rand_seed'], config['reproducibility'])
    init_logger(config)

    raw_dataset = get_dataset(args.dataset)(config)
    split_datasets = raw_dataset.split()
    tokenizer = get_tokenizer(args.model)(config, raw_dataset)

    test_item_seqs = list(split_datasets['test']['item_seq'])
    target_item_ids = np.asarray(
        [raw_dataset.item2id[item_seq[-1]] for item_seq in test_item_seqs],
        dtype=np.int64,
    )
    assert len(target_item_ids) == len(np.load(args.static_npz)['recall@10'])

    train_popularity = Counter()
    incoming_support = Counter()
    for item_seq in raw_dataset.split_data['train']['item_seq']:
        for item in item_seq:
            train_popularity[raw_dataset.item2id[item]] += 1
        for prev_item, next_item in zip(item_seq[:-1], item_seq[1:]):
            incoming_support[raw_dataset.item2id[next_item]] += 1

    target_popularity = np.asarray([train_popularity[item_id] for item_id in target_item_ids], dtype=np.float64)
    target_incoming_support = np.asarray(
        [incoming_support[item_id] for item_id in target_item_ids],
        dtype=np.float64,
    )

    base_token_owner = {}
    for item, tokens in tokenizer.item2tokens.items():
        base_token_owner[tuple(tokens)] = raw_dataset.item2id[item]

    item_has_collision = np.zeros(raw_dataset.n_items, dtype=bool)
    item_alt_is_changed = np.zeros(raw_dataset.n_items, dtype=bool)
    for item, versions in tokenizer.item2token_versions.items():
        item_id = raw_dataset.item2id[item]
        base = tuple(versions[0])
        for alt in versions[1:]:
            alt = tuple(alt)
            if alt != base:
                item_alt_is_changed[item_id] = True
                owner = base_token_owner.get(alt)
                if owner is not None and owner != item_id:
                    item_has_collision[item_id] = True
                    break

    target_has_collision = item_has_collision[target_item_ids]
    target_has_changed_alt = item_alt_is_changed[target_item_ids]

    static_npz = np.load(args.static_npz)
    scoring_npz = np.load(args.scoring_npz)
    graph_npz = np.load(args.graph_npz)
    full_npz = np.load(args.full_npz)

    static_hit = hit(static_npz)
    scoring_hit = hit(scoring_npz)
    graph_hit = hit(graph_npz)
    full_hit = hit(full_npz)

    masks = OrderedDict([
        ('all_examples', np.ones_like(static_hit, dtype=bool)),
        ('static_hits', static_hit),
        ('scoring_new_hits', scoring_hit & ~static_hit),
        ('graph_new_hits', graph_hit & ~static_hit),
        ('full_new_hits', full_hit & ~static_hit),
        ('scoring_only_new_hits', (scoring_hit & ~static_hit) & ~(graph_hit & ~static_hit)),
        ('graph_only_new_hits', (graph_hit & ~static_hit) & ~(scoring_hit & ~static_hit)),
        ('target_has_changed_alt', target_has_changed_alt),
        ('target_has_collision', target_has_collision),
    ])

    summaries = [
        summarize_subset(name, mask, target_has_collision, target_popularity, target_incoming_support)
        for name, mask in masks.items()
    ]

    payload = OrderedDict([
        ('n_examples', int(len(target_item_ids))),
        ('n_target_items', int(len(set(target_item_ids.tolist())))),
        ('n_changed_alt_target_examples', int(target_has_changed_alt.sum())),
        ('n_collision_target_examples', int(target_has_collision.sum())),
        ('summaries', summaries),
    ])

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, 'w') as f:
        json.dump(payload, f, indent=2)

    headers = [
        'Subset', 'N', 'Collision rate', 'Mean pop.', 'Median pop.',
        'Mean incoming', 'Median incoming',
    ]
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for row in summaries:
        def fmt(value):
            if value is None:
                return ''
            if isinstance(value, float):
                return f'{value:.4f}'
            return str(value)
        lines.append(
            '| {subset} | {n_examples} | {collision_rate} | {mean_train_popularity} | '
            '{median_train_popularity} | {mean_incoming_support} | {median_incoming_support} |'.format(
                subset=row['subset'],
                n_examples=row['n_examples'],
                collision_rate=fmt(row['collision_rate']),
                mean_train_popularity=fmt(row['mean_train_popularity']),
                median_train_popularity=fmt(row['median_train_popularity']),
                mean_incoming_support=fmt(row['mean_incoming_support']),
                median_incoming_support=fmt(row['median_incoming_support']),
            )
        )
    with open(args.output_md, 'w') as f:
        f.write('\n'.join(lines) + '\n')

    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
