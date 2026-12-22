"""CPU-only, training-side diagnosis of inherited TIGER ID positions.

No test ranks, target metrics or policy gains choose parameters in this script.
The checkpoint is frozen; likelihood samples are deterministic training prefixes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')

import e03_tiger as native
import e03_tiger_positions as extension


def hist_summary(counter, codebook_size):
    total = sum(counter.values())
    entropy = -sum((count / total) * math.log2(count / total) for count in counter.values() if count) if total else 0
    return {'total': total, 'observed_tokens': len(counter), 'entropy_bits': entropy,
            'max_entropy_bits': math.log2(codebook_size),
            'token_histogram': [counter[token] for token in range(codebook_size)]}


def positions_distribution(mapping, interactions, codebook_size):
    mapping = {int(item): code for item, code in mapping.items()}
    frequency = Counter(item for sequence in interactions.values() for item in map(int, sequence[:-2]))
    positions = []
    for position in range(4):
        catalog = Counter(code[position] for code in mapping.values())
        train = Counter()
        for item, count in frequency.items():
            train[mapping[item][position]] += count
        positions.append({'position': position, 'catalog': hist_summary(catalog, codebook_size),
                          'train_event_weighted': hist_summary(train, codebook_size)})
    groups = defaultdict(list)
    for item, code in mapping.items():
        groups[tuple(code[:3])].append((item, code[3]))
    group_sizes = Counter(len(items) for items in groups.values())
    return {'positions': positions, 'train_catalog_support_items': len(frequency),
        'three_code_prefix_groups': len(groups), 'collision_group_size_histogram': dict(sorted(group_sizes.items())),
        'largest_group': max(group_sizes),
        'last_token_unique_within_every_prefix_group': all(len(items) == len({token for _, token in items}) for items in groups.values()),
        'nontrivial_collision_groups': sum(count for size, count in group_sizes.items() if size > 1),
        'collision_solver_definition': 'local RQ notebooks append a unique random collision_solver per learned-code prefix',
        'interpretation_limit': 'marginal token use cannot alone establish whether a position is learned; execution provenance of inherited index is incomplete'}


def strict_mask_check(audit, family, suffix_clouds):
    from transformers import LogitsProcessor
    torch = audit.torch
    Processor = native.strict_processor_type(torch, LogitsProcessor)
    result, failures = [], []
    all_clouds = [('learned' + str(position), clouds['transition'], receipt['receipts'])
                  for position, (clouds, receipt) in family.items()]
    all_clouds.append(('collision3', suffix_clouds[0]['transition'], suffix_clouds[1]['receipts']))
    for label, cloud, receipts in all_clouds:
        selected = receipts[:16]
        processor = Processor(cloud, 256, 20, [set()], torch.device('cpu'))
        for entry in selected:
            recipient = entry['recipient']
            alternate = cloud[recipient][1]
            tokens = [token + position * 256 for position, token in enumerate(alternate)]
            allowed = []
            for depth in range(4):
                prefix = [3031] + tokens[:depth]
                inputs = torch.tensor([prefix] * 20, dtype=torch.long)
                scores = processor(inputs, torch.zeros(20, 3034))
                allowed.append(bool(torch.isfinite(scores[:, tokens[depth]]).all().item()))
            visited = Processor(cloud, 256, 20, [{recipient}], torch.device('cpu'))
            try:
                scores = visited(torch.tensor([[3031] + tokens[:3]] * 20), torch.zeros(20, 3034))
                blocked = bool(torch.isneginf(scores[:, tokens[3]]).all().item())
            except RuntimeError as error:
                if 'No legal unvisited continuation' not in str(error):
                    raise
                blocked = True
            row = {'position_role': label, 'recipient': recipient, 'alternate': alternate,
                   'all_depth_tokens_allowed_when_unvisited': all(allowed), 'allowed_by_depth': allowed,
                   'complete_alias_blocked_when_owner_visited': blocked}
            result.append(row)
            if not all(allowed) or not blocked:
                failures.append(row)
    # Synthetic item0 and padding checks are separate from checkpoint likelihood.
    cloud = {0: [[0, 1, 2, 3], [4, 1, 2, 3]], 1: [[5, 6, 7, 8]]}
    p = Processor(cloud, 256, 20, [set(), {0}], torch.device('cpu'))
    scores = p(torch.tensor([[3031]] * 40), torch.zeros(40, 3034))
    item0_preserved = bool(torch.isfinite(scores[:20, [0, 4]]).all().item())
    item0_masked = bool(torch.isneginf(scores[20:, [0, 4]]).all().item())
    return {'cpu_only': True, 'checks': result, 'failures': failures,
        'item0_available_without_visit': item0_preserved, 'item0_all_coordinates_masked_when_visited': item0_masked,
        'passed': not failures and item0_preserved and item0_masked,
        'scope': 'real constructed full alias paths and visited-owner masks; toy item0 checks; no test performance used'}


def training_likelihood(audit, config, checkpoint_path, family, suffix_clouds, sample_count, batch_size):
    torch = audit.torch
    audit.utils.DEVICE = torch.device('cpu')
    model = audit.make_tiger_model(config, family[0][0]['static'], 4)
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    model.eval()
    ds = audit.Dataset.create(config['dataset']['inter_json_path'],
        config['dataset']['max_sequence_length'], config['dataset']['sampler_type'], is_extended=False)
    sampler, _, _ = ds.get_samplers()
    sampler = audit.Subset(sampler, list(range(min(len(sampler), sample_count))))
    collate = audit.BatchProcessor.create(config['dataset']['index_json_path'], 4, config['model']['user_ids_count'])
    loader = audit.DataLoader(sampler, batch_size=batch_size, shuffle=False, drop_last=False, collate_fn=collate)
    policy_clouds = {(position, policy): clouds[policy] for position, (clouds, _) in family.items() for policy in native.POLICIES[1:]}
    policy_clouds.update({(3, policy): suffix_clouds[0][policy] for policy in native.POLICIES[1:]})
    rows, base_token_sums, total = [], [0.0] * 4, 0
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            semantic = batch['semantic_item.ids']
            semantic = semantic + (torch.arange(semantic.shape[0]) % 4) * 256
            input_ids, attention = audit.utils.create_masked_tensor(semantic, batch['semantic_item.length'], is_right_aligned=True)
            input_ids[~attention] = model.config.pad_token_id
            input_ids = torch.cat([input_ids, 1024 + batch['hashed_user.ids'][:, None]], dim=-1)
            attention = torch.cat([attention, torch.ones(len(batch['user.ids']), 1, dtype=attention.dtype)], dim=-1)
            targets = batch['labels.ids'].tolist()
            users = batch['user.ids'].tolist()
            labels = batch['semantic_labels.ids'].reshape(-1, 4) + torch.arange(4)[None] * 256
            start = torch.full((len(users), 1), model.config.decoder_start_token_id, dtype=torch.long)
            encoder = model.model.get_encoder()(input_ids=input_ids, attention_mask=attention, return_dict=True)

            def likelihood(target_labels):
                decoder = torch.cat([start, target_labels[:, :-1]], dim=1)
                output = model.model(encoder_outputs=encoder, attention_mask=attention,
                                     decoder_input_ids=decoder, return_dict=True)
                return output.logits.log_softmax(dim=-1).gather(-1, target_labels[..., None]).squeeze(-1)

            base = likelihood(labels)
            for position in range(4):
                base_token_sums[position] += float(base[:, position].sum().item())
            total += len(users)
            for (position, policy), cloud in policy_clouds.items():
                alternate_labels = labels.clone()
                eligible = []
                for index, target in enumerate(targets):
                    if len(cloud[target]) > 1:
                        alternate_labels[index] = torch.tensor(cloud[target][1]) + torch.arange(4) * 256
                        eligible.append(index)
                if not eligible:
                    continue
                alternate = likelihood(alternate_labels)
                for index in eligible:
                    delta = (alternate[index].sum() - base[index].sum()).item()
                    rows.append({'user_id': users[index], 'train_target': targets[index], 'edited_position': position,
                        'policy': policy, 'base_log_probability': float(base[index].sum().item()),
                        'alternate_log_probability': float(alternate[index].sum().item()),
                        'delta_alternate_minus_base': float(delta),
                        'edited_token_log_probability_base': float(base[index, position].item()),
                        'edited_token_log_probability_alternate': float(alternate[index, position].item())})
            print(json.dumps({'status': 'CPU_TRAIN_LIKELIHOOD', 'training_users_done': total,
                'training_users_total': len(sampler), 'progress_percent': round(100 * total / len(sampler), 2)}), flush=True)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['edited_position'], row['policy'])].append(row)
    summary = []
    for (position, policy), entries in sorted(grouped.items()):
        summary.append({'edited_position': position, 'policy': policy, 'eligible_training_users': len(entries),
            'mean_base_log_probability': sum(row['base_log_probability'] for row in entries) / len(entries),
            'mean_alternate_log_probability': sum(row['alternate_log_probability'] for row in entries) / len(entries),
            'mean_delta_alternate_minus_base': sum(row['delta_alternate_minus_base'] for row in entries) / len(entries),
            'alternate_higher_likelihood_fraction': sum(row['delta_alternate_minus_base'] > 0 for row in entries) / len(entries)})
    generation = model.model.generation_config.to_dict()
    blocking_keys = ['forced_bos_token_id', 'forced_eos_token_id', 'suppress_tokens', 'begin_suppress_tokens', 'bad_words_ids', 'force_words_ids']
    blocking = {key: generation.get(key) for key in blocking_keys}
    return {'cpu_only': True, 'sample_count': total,
        'sampling': 'first declared 128 users in source order, one final training-prefix target each; no val/test target',
        'checkpoint_sha256': native.digest(checkpoint_path), 'raw_rows': rows, 'summaries': summary,
        'mean_base_token_log_probability_by_position': [value / total for value in base_token_sums],
        'default_generation_blocking_fields': blocking,
        'default_generation_has_no_explicit_token_blocks': all(value is None for value in blocking.values()),
        'likelihood_scope': 'unconstrained native full-vocabulary teacher forcing; aliases do not modify weights or history IDs',
        'no_test_based_parameter_or_position_selection': True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--training-samples', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--cpu-threads', type=int, default=2)
    args = parser.parse_args()
    if args.training_samples != 128:
        raise ValueError('Diagnostic sample declaration is fixed at first128 training users')
    config = extension.load_configuration(args.source_root, args.batch_size)
    mapping = native.read_json(config['dataset']['index_json_path'])
    interactions = native.read_json(config['dataset']['inter_json_path'])
    family = extension.construct_family(mapping, interactions, 2024, 256)
    suffix_clouds = native.construct_matched_clouds(mapping, interactions, 2024, 256)
    report = {'status': 'TRAIN_SIDE_CPU_DIAGNOSTIC', 'created_utc': native.utc(),
        'notebook_evidence': extension.notebook_evidence(args.source_root),
        'mapping_sha256': native.digest(config['dataset']['index_json_path']),
        'interactions_sha256': native.digest(config['dataset']['inter_json_path']),
        'distribution': positions_distribution(mapping, interactions, 256)}
    audit = native.load_native_audit(args.source_root)
    audit.torch.set_num_threads(args.cpu_threads)
    audit.utils.DEVICE = audit.torch.device('cpu')
    report['strict_mask_check'] = strict_mask_check(audit, family, suffix_clouds)
    checkpoint_path = Path(__file__).resolve().parents[2] / 'checkpoints' / 'tiger' / 'tiger_ckpt_bestval_13312.pt'
    report['training_likelihood'] = training_likelihood(audit, config, checkpoint_path, family, suffix_clouds,
                                                       args.training_samples, args.batch_size)
    native.save_json(args.output / 'tiger_position_diagnostic.json', report)
    lines = ['# TIGER Audit Summary', '', ' RQ-VAE notebook cell6 cell7 collision_solver index schema notebook ', '',
        '| | catalog token | train token | train (bit) | |', '|---|---:|---:|---:|---|']
    for position in report['distribution']['positions']:
        lines.append(f"| {position['position']} | {position['catalog']['observed_tokens']} | {position['train_event_weighted']['observed_tokens']} | {position['train_event_weighted']['entropy_bits']:.6f} | {'learned_rq_codebook' if position['position'] < 3 else 'collision_disambiguation_token'} |")
    lines.extend(['', f" {report['distribution']['three_code_prefix_groups']} {report['distribution']['largest_group']} item {report['distribution']['last_token_unique_within_every_prefix_group']} ", '',
        f"CPU {report['strict_mask_check']['passed']} alias owner alias item0 padding ", '',
        'native TigerModel.forward logits_processor generation config token-block canonical-ID ', '',
        '| / | eligible | base mean logP | alias mean logP | alias−base | alias |', '|---|---:|---:|---:|---:|---:|'])
    for row in report['training_likelihood']['summaries']:
        lines.append(f"| {row['edited_position']}/{row['policy']} | {row['eligible_training_users']} | {row['mean_base_log_probability']:.5f} | {row['mean_alternate_log_probability']:.5f} | {row['mean_delta_alternate_minus_base']:.5f} | {row['alternate_higher_likelihood_fraction']:.4%} |")
    lines.extend(['', 'likelihood 128 / beam '])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'TIGER_POSITION_DIAGNOSTIC.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'status': report['status'], 'strict_mask_passed': report['strict_mask_check']['passed'],
        'extra_default_blockers': report['training_likelihood']['default_generation_blocking_fields'],
        'checkpoint_frozen': True, 'training_users': report['training_likelihood']['sample_count']}), flush=True)
    if not report['strict_mask_check']['passed']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
