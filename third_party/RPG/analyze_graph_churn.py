# Local diagnostic: compare static and cloud-aware RPG graph neighborhoods.

import argparse
import gc
import json
import os
from collections import Counter, OrderedDict, defaultdict

import numpy as np
import torch
from accelerate import Accelerator

from genrec.utils import (
    get_config,
    init_device,
    init_logger,
    init_seed,
    get_dataset,
    get_tokenizer,
    get_model,
    parse_command_line_args,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='RPG')
    parser.add_argument('--dataset', type=str, default='AmazonReviews2014')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--cloud_name', type=str, required=True)
    parser.add_argument('--output_json', type=str, required=True)
    parser.add_argument('--output_md', type=str, required=True)
    return parser.parse_known_args()


def fmt(value):
    if value is None:
        return ''
    if isinstance(value, float):
        return f'{value:.4f}'
    return str(value)


def mean_or_none(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return None
    return float(values.mean())


def median_or_none(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return None
    return float(np.median(values))


def pct_or_none(count, denom):
    if denom == 0:
        return None
    return float(count / denom)


def clean_neighbor_set(row, source_id):
    return {int(node) for node in row.tolist() if int(node) not in (0, source_id)}


def build_adjacency(model, cloud_graph_enabled):
    model.cloud_graph_enabled = bool(cloud_graph_enabled)
    model.init_flag = False
    with torch.no_grad():
        item_item_sim = model.build_ii_sim_mat()
        adjacency = model.build_adjacency_list(item_item_sim).detach().cpu().numpy()
    del item_item_sim
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return adjacency


def summarize_sources(name, source_ids, static_sets, cloud_sets):
    new_counts = []
    dropped_counts = []
    jaccards = []
    changed = 0
    for source_id in source_ids:
        s = static_sets[source_id]
        c = cloud_sets[source_id]
        new = c - s
        dropped = s - c
        union = s | c
        new_counts.append(len(new))
        dropped_counts.append(len(dropped))
        jaccards.append(1.0 if not union else len(s & c) / len(union))
        if new or dropped:
            changed += 1
    n_sources = len(source_ids)
    return OrderedDict([
        ('subset', name),
        ('n_sources', int(n_sources)),
        ('changed_source_rate', pct_or_none(changed, n_sources)),
        ('mean_new_neighbors', mean_or_none(new_counts)),
        ('median_new_neighbors', median_or_none(new_counts)),
        ('mean_dropped_neighbors', mean_or_none(dropped_counts)),
        ('mean_jaccard', mean_or_none(jaccards)),
        ('median_jaccard', median_or_none(jaccards)),
    ])


def build_item_statistics(raw_dataset):
    train_popularity = Counter()
    incoming_support = Counter()
    outgoing_support = Counter()
    transition_counts = Counter()
    train_sequences = []
    for item_seq in raw_dataset.split_data['train']['item_seq']:
        ids = [raw_dataset.item2id[item] for item in item_seq]
        train_sequences.append(ids)
        for item_id in ids:
            train_popularity[item_id] += 1
        for prev_id, next_id in zip(ids[:-1], ids[1:]):
            transition_counts[(prev_id, next_id)] += 1
            outgoing_support[prev_id] += 1
            incoming_support[next_id] += 1
    n_items = raw_dataset.n_items
    popularity = np.zeros(n_items, dtype=np.float64)
    incoming = np.zeros(n_items, dtype=np.float64)
    outgoing = np.zeros(n_items, dtype=np.float64)
    for item_id in range(1, n_items):
        popularity[item_id] = train_popularity[item_id]
        incoming[item_id] = incoming_support[item_id]
        outgoing[item_id] = outgoing_support[item_id]
    return train_sequences, popularity, incoming, outgoing, transition_counts


def build_version_statistics(raw_dataset, tokenizer):
    n_items = raw_dataset.n_items
    base_tokens = [None] * n_items
    alt_tokens = [[] for _ in range(n_items)]
    changed_alt = np.zeros(n_items, dtype=bool)
    alt_has_base_collision = np.zeros(n_items, dtype=bool)
    base_owner = {}

    for item, tokens in tokenizer.item2tokens.items():
        item_id = raw_dataset.item2id[item]
        base = tuple(tokens)
        base_tokens[item_id] = base
        base_owner[base] = item_id

    for item, versions in tokenizer.item2token_versions.items():
        item_id = raw_dataset.item2id[item]
        base = tuple(versions[0])
        for version in versions[1:]:
            alt = tuple(version)
            if alt == base:
                continue
            changed_alt[item_id] = True
            alt_tokens[item_id].append(alt)
            owner = base_owner.get(alt)
            if owner is not None and owner != item_id:
                alt_has_base_collision[item_id] = True

    return base_tokens, alt_tokens, changed_alt, alt_has_base_collision


def count_query_cooccurrence(train_sequences, query_pairs):
    query_by_source = defaultdict(set)
    for source_id, target_id in query_pairs:
        query_by_source[source_id].add(target_id)

    cooccur = Counter()
    for seq in train_sequences:
        seq_set = set(seq)
        for source_id in seq_set:
            targets = query_by_source.get(source_id)
            if not targets:
                continue
            for target_id in targets.intersection(seq_set):
                if target_id != source_id:
                    cooccur[(source_id, target_id)] += 1
    return cooccur


def summarize_edges(
    name,
    pairs,
    popularity,
    incoming,
    transition_counts,
    cooccur_counts,
    static_indegree,
    cloud_indegree,
    high_pop_threshold,
    high_cloud_indegree_threshold,
    changed_alt,
    alt_has_base_collision,
    base_tokens,
    alt_tokens,
):
    n_edges = len(pairs)
    if n_edges == 0:
        return OrderedDict([
            ('edge_group', name),
            ('n_edges', 0),
            ('source_versioned_rate', None),
            ('target_versioned_rate', None),
            ('either_adjacent_rate', None),
            ('cooccurrence_rate', None),
            ('median_target_popularity', None),
            ('median_target_incoming', None),
            ('high_pop_target_rate', None),
            ('median_target_cloud_indegree', None),
            ('high_cloud_indegree_target_rate', None),
            ('source_alt_hits_target_base_rate', None),
        ])

    sources = np.asarray([p[0] for p in pairs], dtype=np.int64)
    targets = np.asarray([p[1] for p in pairs], dtype=np.int64)
    source_to_target = np.asarray(
        [transition_counts[(int(s), int(t))] > 0 for s, t in pairs],
        dtype=bool,
    )
    target_to_source = np.asarray(
        [transition_counts[(int(t), int(s))] > 0 for s, t in pairs],
        dtype=bool,
    )
    cooccurs = np.asarray(
        [cooccur_counts[(int(s), int(t))] > 0 for s, t in pairs],
        dtype=bool,
    )
    source_alt_hits_target_base = np.asarray([
        base_tokens[int(t)] in alt_tokens[int(s)]
        for s, t in pairs
    ], dtype=bool)

    return OrderedDict([
        ('edge_group', name),
        ('n_edges', int(n_edges)),
        ('source_versioned_rate', float(changed_alt[sources].mean())),
        ('target_versioned_rate', float(changed_alt[targets].mean())),
        ('source_alt_collision_rate', float(alt_has_base_collision[sources].mean())),
        ('source_to_target_transition_rate', float(source_to_target.mean())),
        ('target_to_source_transition_rate', float(target_to_source.mean())),
        ('either_adjacent_rate', float((source_to_target | target_to_source).mean())),
        ('cooccurrence_rate', float(cooccurs.mean())),
        ('median_target_popularity', median_or_none(popularity[targets])),
        ('median_target_incoming', median_or_none(incoming[targets])),
        ('high_pop_target_rate', float((popularity[targets] >= high_pop_threshold).mean())),
        ('median_target_static_indegree', median_or_none(static_indegree[targets])),
        ('median_target_cloud_indegree', median_or_none(cloud_indegree[targets])),
        ('high_cloud_indegree_target_rate', float(
            (cloud_indegree[targets] >= high_cloud_indegree_threshold).mean()
        )),
        ('source_alt_hits_target_base_rate', float(source_alt_hits_target_base.mean())),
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
    raw_dataset.split()
    tokenizer = get_tokenizer(args.model)(config, raw_dataset)
    model = get_model(args.model)(config, raw_dataset, tokenizer).to(config['device'])
    model.load_state_dict(torch.load(args.checkpoint, map_location=config['device']))
    model.eval()

    print('[GRAPH-CHURN] Building static adjacency...')
    static_adj = build_adjacency(model, cloud_graph_enabled=False)
    print('[GRAPH-CHURN] Building cloud adjacency...')
    cloud_adj = build_adjacency(model, cloud_graph_enabled=True)

    item_ids = list(range(1, raw_dataset.n_items))
    static_sets = {
        item_id: clean_neighbor_set(static_adj[item_id], item_id)
        for item_id in item_ids
    }
    cloud_sets = {
        item_id: clean_neighbor_set(cloud_adj[item_id], item_id)
        for item_id in item_ids
    }

    train_sequences, popularity, incoming, outgoing, transition_counts = build_item_statistics(raw_dataset)
    base_tokens, alt_tokens, changed_alt, alt_has_base_collision = build_version_statistics(
        raw_dataset,
        tokenizer,
    )

    static_edges = []
    cloud_edges = []
    retained_edges = []
    cloud_new_edges = []
    dropped_edges = []
    for source_id in item_ids:
        s = static_sets[source_id]
        c = cloud_sets[source_id]
        static_edges.extend((source_id, target_id) for target_id in s)
        cloud_edges.extend((source_id, target_id) for target_id in c)
        retained_edges.extend((source_id, target_id) for target_id in (s & c))
        cloud_new_edges.extend((source_id, target_id) for target_id in (c - s))
        dropped_edges.extend((source_id, target_id) for target_id in (s - c))

    static_indegree = np.zeros(raw_dataset.n_items, dtype=np.float64)
    cloud_indegree = np.zeros(raw_dataset.n_items, dtype=np.float64)
    for _, target_id in static_edges:
        static_indegree[target_id] += 1
    for _, target_id in cloud_edges:
        cloud_indegree[target_id] += 1

    query_pairs = set(static_edges) | set(cloud_edges)
    print(f'[GRAPH-CHURN] Counting cooccurrence for {len(query_pairs)} queried edge pairs...')
    cooccur_counts = count_query_cooccurrence(train_sequences, query_pairs)

    pop_values = popularity[1:]
    high_pop_threshold = float(np.quantile(pop_values, 0.90))
    high_cloud_indegree_threshold = float(np.quantile(cloud_indegree[1:], 0.90))

    versioned_sources = [item_id for item_id in item_ids if changed_alt[item_id]]
    nonversioned_sources = [item_id for item_id in item_ids if not changed_alt[item_id]]
    collision_sources = [item_id for item_id in item_ids if alt_has_base_collision[item_id]]
    popular_sources = [
        item_id for item_id in item_ids
        if popularity[item_id] >= high_pop_threshold
    ]

    source_summaries = [
        summarize_sources('all items', item_ids, static_sets, cloud_sets),
        summarize_sources('source has changed alternate coordinate', versioned_sources, static_sets, cloud_sets),
        summarize_sources('source has no changed alternate coordinate', nonversioned_sources, static_sets, cloud_sets),
        summarize_sources('source alternate collides with base ID', collision_sources, static_sets, cloud_sets),
        summarize_sources('source train popularity >= p90', popular_sources, static_sets, cloud_sets),
    ]

    cloud_new_from_versioned = [
        pair for pair in cloud_new_edges
        if changed_alt[pair[0]]
    ]
    cloud_new_from_nonversioned = [
        pair for pair in cloud_new_edges
        if not changed_alt[pair[0]]
    ]

    edge_summaries = [
        summarize_edges(
            'static edges',
            static_edges,
            popularity,
            incoming,
            transition_counts,
            cooccur_counts,
            static_indegree,
            cloud_indegree,
            high_pop_threshold,
            high_cloud_indegree_threshold,
            changed_alt,
            alt_has_base_collision,
            base_tokens,
            alt_tokens,
        ),
        summarize_edges(
            'retained edges',
            retained_edges,
            popularity,
            incoming,
            transition_counts,
            cooccur_counts,
            static_indegree,
            cloud_indegree,
            high_pop_threshold,
            high_cloud_indegree_threshold,
            changed_alt,
            alt_has_base_collision,
            base_tokens,
            alt_tokens,
        ),
        summarize_edges(
            'cloud-new edges',
            cloud_new_edges,
            popularity,
            incoming,
            transition_counts,
            cooccur_counts,
            static_indegree,
            cloud_indegree,
            high_pop_threshold,
            high_cloud_indegree_threshold,
            changed_alt,
            alt_has_base_collision,
            base_tokens,
            alt_tokens,
        ),
        summarize_edges(
            'cloud-new from versioned sources',
            cloud_new_from_versioned,
            popularity,
            incoming,
            transition_counts,
            cooccur_counts,
            static_indegree,
            cloud_indegree,
            high_pop_threshold,
            high_cloud_indegree_threshold,
            changed_alt,
            alt_has_base_collision,
            base_tokens,
            alt_tokens,
        ),
        summarize_edges(
            'cloud-new from nonversioned sources',
            cloud_new_from_nonversioned,
            popularity,
            incoming,
            transition_counts,
            cooccur_counts,
            static_indegree,
            cloud_indegree,
            high_pop_threshold,
            high_cloud_indegree_threshold,
            changed_alt,
            alt_has_base_collision,
            base_tokens,
            alt_tokens,
        ),
        summarize_edges(
            'dropped edges',
            dropped_edges,
            popularity,
            incoming,
            transition_counts,
            cooccur_counts,
            static_indegree,
            cloud_indegree,
            high_pop_threshold,
            high_cloud_indegree_threshold,
            changed_alt,
            alt_has_base_collision,
            base_tokens,
            alt_tokens,
        ),
    ]

    payload = OrderedDict([
        ('cloud_name', args.cloud_name),
        ('n_items_excluding_pad', int(raw_dataset.n_items - 1)),
        ('n_edges_requested', int(config['n_edges'])),
        ('n_versioned_items', int(changed_alt[1:].sum())),
        ('n_alt_collision_items', int(alt_has_base_collision[1:].sum())),
        ('high_popularity_threshold_p90', high_pop_threshold),
        ('high_cloud_indegree_threshold_p90', high_cloud_indegree_threshold),
        ('source_summaries', source_summaries),
        ('edge_summaries', edge_summaries),
    ])

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, 'w') as f:
        json.dump(payload, f, indent=2)

    lines = [
        f'# Graph-neighborhood churn: {args.cloud_name}',
        '',
        f'- Items excluding padding: {raw_dataset.n_items - 1}',
        f'- Requested graph edges: {config["n_edges"]}',
        f'- Versioned items: {int(changed_alt[1:].sum())}',
        f'- Alternate-ID collision items: {int(alt_has_base_collision[1:].sum())}',
        f'- Train-popularity p90 threshold: {high_pop_threshold:.4f}',
        f'- Cloud indegree p90 threshold: {high_cloud_indegree_threshold:.4f}',
        '',
        '## Source-level churn',
        '',
        '| Subset | Sources | Changed rate | Mean new | Median new | Mean dropped | Mean Jaccard | Median Jaccard |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in source_summaries:
        lines.append(
            '| {subset} | {n_sources} | {changed_source_rate} | {mean_new_neighbors} | '
            '{median_new_neighbors} | {mean_dropped_neighbors} | {mean_jaccard} | {median_jaccard} |'.format(
                subset=row['subset'],
                n_sources=row['n_sources'],
                changed_source_rate=fmt(row['changed_source_rate']),
                mean_new_neighbors=fmt(row['mean_new_neighbors']),
                median_new_neighbors=fmt(row['median_new_neighbors']),
                mean_dropped_neighbors=fmt(row['mean_dropped_neighbors']),
                mean_jaccard=fmt(row['mean_jaccard']),
                median_jaccard=fmt(row['median_jaccard']),
            )
        )

    lines.extend([
        '',
        '## Edge-level diagnostics',
        '',
        '| Edge group | Edges | Src versioned | Tgt versioned | Adjacent | Cooccur | Median tgt pop | High-pop tgt | Median tgt cloud indegree | High-cloud-indegree tgt | Src alt hits tgt base |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for row in edge_summaries:
        lines.append(
            '| {edge_group} | {n_edges} | {source_versioned_rate} | {target_versioned_rate} | '
            '{either_adjacent_rate} | {cooccurrence_rate} | {median_target_popularity} | '
            '{high_pop_target_rate} | {median_target_cloud_indegree} | '
            '{high_cloud_indegree_target_rate} | {source_alt_hits_target_base_rate} |'.format(
                edge_group=row['edge_group'],
                n_edges=row['n_edges'],
                source_versioned_rate=fmt(row.get('source_versioned_rate')),
                target_versioned_rate=fmt(row.get('target_versioned_rate')),
                either_adjacent_rate=fmt(row.get('either_adjacent_rate')),
                cooccurrence_rate=fmt(row.get('cooccurrence_rate')),
                median_target_popularity=fmt(row.get('median_target_popularity')),
                high_pop_target_rate=fmt(row.get('high_pop_target_rate')),
                median_target_cloud_indegree=fmt(row.get('median_target_cloud_indegree')),
                high_cloud_indegree_target_rate=fmt(row.get('high_cloud_indegree_target_rate')),
                source_alt_hits_target_base_rate=fmt(row.get('source_alt_hits_target_base_rate')),
            )
        )

    with open(args.output_md, 'w') as f:
        f.write('\n'.join(lines) + '\n')

    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
