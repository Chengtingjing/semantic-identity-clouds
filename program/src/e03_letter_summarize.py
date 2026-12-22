"""Independent verification of trained LETTER, complete policy families and effects.

No import of LETTER runner/support or any code which builds running clouds.
Completed prediction artifacts alone become evidence after this audit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

import e03_summarize as audit


CATEGORIES = ['Beauty', 'Toys_and_Games', 'Sports_and_Outdoors', 'CDs_and_Vinyl']
POSITIONS = (0, 1, 2, 3)
POLICIES = audit.POLICIES
FAMILY_SIZE, MAX_LOOKS = 160, 3


def state_hash(state):
    h = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        h.update(key.encode())
        h.update(str(tuple(tensor.shape)).encode())
        h.update(str(tensor.dtype).encode())
        h.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def interval(values):
    vector = np.asarray(values, dtype=np.float64)
    if len(vector) < 2 or not np.isfinite(vector).all() or np.max(np.abs(vector)) > 1 + 1e-12:
        raise ValueError('Paired bounded user-cluster differences invalid')
    mean, variance, n = float(vector.mean()), float(vector.var(ddof=1)), len(vector)
    ordinary_radius = 1.959963984540054 * math.sqrt(variance / n)
    ordinary = [max(-1, mean - ordinary_radius), min(1, mean + ordinary_radius)]
    delta = 0.05 / (FAMILY_SIZE * MAX_LOOKS)
    logarithm = math.log(2 / delta)
    radius = math.sqrt(2 * variance * logarithm / n) + 14 * logarithm / (3 * (n - 1))
    conservative = [max(-1, mean - radius), min(1, mean + radius)]
    return {'mean': mean, 'paired_normal_ci95': ordinary,
        'family_bounded3look_empirical_bernstein_ci95': conservative,
        'classification_ci95': audit.classify(mean, ordinary),
        'classification_family_bounded3look': audit.classify(mean, conservative),
        'users': n, 'sample_variance': variance, 'fixed_family_size': FAMILY_SIZE, 'maximum_seed_looks': MAX_LOOKS,
        'method': 'paired per-user seed-averaged differences in[-1,1], empirical-Bernstein radius with range2, Bonferroni160 contrasts×3 looks',
        'assumption': 'user clusters treated as independent for conditional user-population inference with frozen weights and observed histories; ordinary normal CI is an approximation'}


def verify_training(root, category_root, protocol, check):
    check.file(protocol['index_path'], protocol['index_sha256'], 'fresh neural RQ index')
    check.file(protocol['token_manifest_path'], protocol['token_manifest_sha256'], 'LETTER semantic token manifest')
    check.file(protocol['interactions_path'], protocol['interactions_sha256'], 'converted full user sequences')
    check.file(root / 'model/model.safetensors', protocol['frozen_generative_safetensors_sha256'], 'trained native generative weights')
    check.file(root / 'rqvae_best.pt', protocol['frozen_rq_checkpoint_sha256'], 'trained neural RQ weights')
    support_path = Path(__file__).with_name('letter_support.py')
    check.file(Path(__file__).with_name('e03_letter_backend.py'), protocol['runner_sha256'], 'LETTER execution runner')
    check.file(support_path, protocol['support_sha256'], 'LETTER support adapter')
    inputs = audit.read_json(category_root / 'inputs_receipt.json')
    check.check(audit.identity(inputs) == protocol['input_receipt_sha256'], 'Input receipt binding changed')
    for path, expected in inputs['output_hashes'].items():
        check.file(path, expected, 'prepared LETTER input')
    for path, expected in inputs['source_input_hashes'].items():
        check.file(path, expected, 'original RPG source input')
    binding = audit.read_json(category_root / 'row_binding.json')
    interactions = audit.read_json(protocol['interactions_path'])
    raw_paths = list(inputs['source_input_hashes'])
    raw_mapping = audit.read_json(next(path for path in raw_paths if Path(path).name == 'id_mapping.json'))
    raw_interactions = audit.read_json(next(path for path in raw_paths if Path(path).name == 'all_item_seqs.json'))
    check.check(binding['raw_items_by_row'] == raw_mapping['id2item'][1:], 'Raw item/embedding row binding differs')
    expected_sequences = {uid: [int(raw_mapping['item2id'][item]) - 1 for item in sequence] for uid, sequence in raw_interactions.items()}
    check.check(interactions == expected_sequences, 'Converted sequences differ from raw-user LOO source')
    fit_support = np.load(category_root / 'train_fit_mask.npy')
    actual_support = np.zeros(len(binding['raw_items_by_row']), dtype=np.bool_)
    for sequence in interactions.values():
        actual_support[sequence[:-2]] = True
    check.check(np.array_equal(actual_support, fit_support), 'RQ support mask includes future behavior or misses train items')
    rq_fit, rq_val = np.load(root / 'rq_fit_rows.npy'), np.load(root / 'rq_validation_rows.npy')
    supported = np.flatnonzero(actual_support)
    permutation = np.random.default_rng(protocol['master_seed']).permutation(supported)
    val_count = max(256, math.ceil(len(permutation) * 0.10))
    check.check(np.array_equal(rq_val, np.sort(permutation[:val_count])) and
                np.array_equal(rq_fit, np.sort(permutation[val_count:])), 'Train-only RQ fit/validation row split differs from declaration')
    stages = {}
    for path, expected in protocol['training_receipt_hashes'].items():
        check.file(path, expected, 'actual training stage receipt')
        stage = audit.read_json(path)
        name = stage['stage']
        stages[name] = stage
        check.check(stage['status'] == 'COMPLETE' and stage['master_seed'] == protocol['master_seed'], f'{name}: stage incomplete/seed differs')
        check.check(stage['initial_weight_hash'] != stage['selected_weight_hash'], f'{name}: weights did not change')
        for filename, hash_value in stage['output_hashes'].items():
            check.file(filename, hash_value, f'{name}: trained artifact')
        if name == 'cf':
            loss_name = 'validation_full_catalog_ce_loss'
            gradient_names = ['item']
            for filename, expected in stage['reference_source_hashes'].items():
                check.file(filename, expected, 'official SASRec adaptation reference')
        elif name == 'rq':
            loss_name = 'validation_total_loss'
            gradient_names = ['encoder', 'decoder', 'rq']
            check.check(stage['cf_alpha'] == 0.01 and stage['diversity_beta'] == 0.0001, 'Official CF/diversity loss weights disabled/changed')
            for entry in stage['history']:
                expected_total = entry['train_reconstruction_loss'] + entry['train_quantization_plus_diversity_loss'] + 0.01 * entry['train_cf_loss']
                check.check(abs(expected_total - entry['train_total_loss']) < 1e-5, 'RQ total loss decomposition differs')
        else:
            loss_name = 'validation_ranking_loss'
            gradient_names = ['encoder', 'decoder']
            check.check(stage['pretrained_weights_loaded'] is False and stage['remote_reporting'] is False, 'Undeclared pretrained/remote model path')
        check.check(all(stage['first_step_gradient_norms'].get(name, 0) > 0 for name in gradient_names), f'{name}: missing actual neural gradient')
        losses = [entry[loss_name] for entry in stage['history'] if loss_name in entry]
        check.check(losses and abs(stage['validation_loss'] - min(losses)) < 1e-8, f'{name}: selected checkpoint is not validation-loss minimum')
        selected_entries = [entry for entry in stage['history'] if entry['epoch'] == stage['selected_epoch']]
        check.check(len(selected_entries) == 1 and abs(selected_entries[0][loss_name] - stage['validation_loss']) < 1e-8, f'{name}: selected epoch receipt invalid')
        checkpoint_path = root / {'cf': 'cf_best.pt', 'rq': 'rqvae_best.pt', 'letter': 'letter_best.pt'}[name]
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        check.check(state_hash(checkpoint['model']) == stage['selected_weight_hash'], f'{name}: selected neural weight fingerprint invalid')
        if name == 'cf':
            exported = np.load(root / 'cf32.npy')
            check.check(exported.shape == (len(actual_support), 32) and np.array_equal(exported, checkpoint['model']['item.weight'][1:].numpy()), 'CF export is not the actual learned item embedding')
        if name == 'rq':
            for position in POSITIONS:
                key = f'rq.vq_layers.{position}.embedding.weight'
                check.check(key in checkpoint['model'] and tuple(checkpoint['model'][key].shape) == (256, 32), 'Missing actual learned RQ codebook')
        if name == 'letter':
            safetensors = load_file(str(root / 'model/model.safetensors'), device='cpu')
            check.check(all(key in checkpoint['model'] and torch.equal(tensor, checkpoint['model'][key]) for key, tensor in safetensors.items()), 'Native safetensors do not match selected trained LETTER checkpoint')
    check.check(set(stages) == {'cf', 'rq', 'letter'}, 'Missing real neural pipeline stage')
    compat = protocol['compatibility']
    check.file(compat['original_model_path'], compat['original_model_sha256'], 'official LETTER model source')
    check.file(compat['compat_model_path'], compat['compat_model_sha256'], 'local compatibility copy')
    check.file(compat['original_trie_path'], compat['original_trie_sha256'], 'official complete Trie source')
    for path, expected in compat['original_rq_source_hashes'].items():
        check.file(path, expected, 'official RQ source')
    return interactions, stages


def validate_clouds(protocol, mapping, manifest, clouds, receipt, check):
    position = receipt['edited_position']
    interactions = audit.read_json(protocol['interactions_path'])
    frequency, votes = Counter(), defaultdict(Counter)
    for sequence in interactions.values():
        train = sequence[:-2]
        frequency.update(train)
        for donor, recipient in zip(train[:-1], train[1:]):
            votes[recipient][donor] += 1
    check.check(position in POSITIONS, 'Alias edits nonlearned owner-disambiguation suffix')
    token_ids = manifest['semantic_token_ids']
    base = {tuple(code) for code in mapping.values()}
    check.check(len(base) == len(mapping), 'Base complete RQ codes ambiguous')
    capacities, owners = {}, {}
    for policy in POLICIES:
        check.check(set(clouds[policy]) == set(mapping), f'{position}/{policy}: catalog altered')
        capacities[policy], owners[policy] = {}, {}
        for item, codes in clouds[policy].items():
            capacities[policy][item] = len(codes)
            check.check(codes and codes[0] == mapping[item] and 1 <= len(codes) <= 2, f'{position}/{policy}/{item}: changed base/capacity')
            for coordinate, code in enumerate(codes):
                names = [f"<{'abcd'[offset] if offset < 4 else 'u'}_{token}>" for offset, token in enumerate(code)]
                check.check(all(name in token_ids for name in names), f'{position}/{policy}/{item}: unknown semantic token')
                full = tuple(token_ids[name] for name in names)
                check.check(full not in owners[policy], f'{position}/{policy}: ambiguous native token coordinate')
                owners[policy][full] = (item, coordinate)
                if coordinate:
                    check.check(tuple(code) not in base and code[position] != mapping[item][position] and
                        all(token == mapping[item][offset] for offset, token in enumerate(code) if offset != position), f'{position}/{policy}/{item}: invalid partial/full-ID rebinding')
        if policy == 'static':
            check.check(all(value == 1 for value in capacities[policy].values()), 'Static has aliases')
        elif policy != 'transition':
            check.check(capacities[policy] == capacities['transition'], f'{position}/{policy}: unfair recipient/capacity mask')
    recipients = sorted(item for item, value in capacities['transition'].items() if value == 2)
    check.check(len(recipients) == receipt['shared_recipients'] and audit.identity(recipients) == receipt['shared_recipient_hash'], 'Shared recipient count/hash invalid')
    check.check(audit.identity(capacities['transition']) == receipt['equal_capacity_mask_hash'], 'Receipt capacity hash invalid')
    check.check(sorted(entry['recipient'] for entry in receipt['receipts']) == recipients, 'Receipt recipient coverage differs')
    for entry in receipt['receipts']:
        recipient = entry['recipient']
        check.check(entry['effective_capacity'] == 2 and entry['recipient_train_frequency'] == frequency[recipient] and
                    entry['incoming_train_support'] == sum(votes[recipient].values()), 'Recipient train support receipt invalid')
        for policy in POLICIES[1:]:
            donor = entry['donors'][policy]
            item = donor['item']
            check.check(frequency[item] > 0 and donor['train_frequency'] == frequency[item] and
                donor['recipient_predecessor_votes'] == votes[recipient][item] and
                (frequency[item] + 1).bit_length() - 1 == entry['donor_support_bin'], 'Donor support bin/count not training-derived')
            if policy in {'transition', 'in_context_random'}:
                check.check(votes[recipient][item] > 0, 'Context donor not a training predecessor')
            expected = mapping[recipient].copy()
            expected[position] = mapping[item][position]
            check.check(expected == donor['alternate'] == clouds[policy][recipient][1], 'Receipt donor token/full alias differs from cloud')
    return owners, capacities['transition']


def validate_native_sequences(cell_root, check):
    paired_alias_rank_change = 0
    with (cell_root / 'predictions.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            user = row['user_id']
            scores = row['coordinate_sequence_scores']
            check.check(len(scores) == 10 and all(math.isfinite(value) for value in scores), f'{user}: invalid native sequence scores')
            check.check(all(scores[index] >= scores[index + 1] - 1e-5 for index in range(9)), f'{user}: native coordinate scores not ranked')
            check.check(len(row['native_generated_sequences']) == 10, f'{user}: native sequence count changed')
            for coordinate, sequence in zip(row['predicted_coordinates'], row['native_generated_sequences']):
                check.check(sequence[0] == 0 and 1 in sequence[1:], f'{user}: native BOS/EOS incomplete')
                eos = sequence.index(1, 1)
                check.check(sequence[1:eos] == coordinate['tokens'] and all(token == 0 for token in sequence[eos + 1:]), f'{user}: native sequences/coordinate export differ')
            paired_alias_rank_change += int(row['alternate_entering_returned_top10'] > 0 and row.get('item_ranking_changed', False))
    return paired_alias_rank_change


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--require-complete', action='store_true')
    parser.add_argument('--cpu-threads', type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.cpu_threads)
    check = audit.Checks()
    report = {'status': 'INCOMPLETE', 'categories': {}, 'contrasts': [], 'component_complete': False,
        'activation_evidence_requirement_met': False, 'e03_accepted': False, 'comparison_family_size': FAMILY_SIZE,
        'seed_cap': 3, 'source': 'independent completed-artifact audit of official LETTER local compatibility backend'}
    all_rows = {}
    for category in CATEGORIES:
        category_root = args.input_root / category
        category_data = {'seeds': {}}
        report['categories'][category] = category_data
        all_rows[category] = {}
        if not category_root.exists():
            continue
        for root in sorted(path for path in category_root.iterdir() if path.is_dir() and re.fullmatch(r'seed202[456]', path.name)):
            seed = int(root.name[4:])
            if not (root / 'protocol.json').exists():
                category_data['seeds'][str(seed)] = {'status': 'TRAINING_OR_EVALUATION_PENDING'}
                continue
            before = check.failure_count
            protocol = audit.read_json(root / 'protocol.json')
            declaration = audit.read_json(root / 'family_declaration.json')
            check.file(root / 'family_declaration.json', protocol['family_declaration_sha256'], 'full-position predeclaration')
            check.check(protocol['beam'] == 20 and protocol['returned_coordinate_top_k'] == 10 and protocol['full_population']
                        and protocol['no_retraining_after_aliases'], 'Frozen native generation protocol invalid')
            check.check(declaration['positions'] == list(POSITIONS) and declaration['augmented_cells'] == 12 and
                        not declaration['test_position_selection'], 'Position family omitted or selected on test')
            interactions, stages = verify_training(root, category_root, protocol, check)
            mapping = {int(item): code for item, code in audit.read_json(protocol['index_path']).items()}
            manifest = audit.read_json(protocol['token_manifest_path'])
            seed_data = {'status': 'INCOMPLETE', 'positions': {}, 'training_stages': {name: {'selected_epoch': data['selected_epoch'],
                'validation_loss': data['validation_loss']} for name, data in stages.items()}, 'paired_alias_rank_change_queries': 0}
            category_data['seeds'][str(seed)] = seed_data
            all_rows[category][seed] = {}
            static, static_summary, shared_capacity = None, None, None
            for position in POSITIONS:
                clouds = {policy: {int(item): alternatives for item, alternatives in cloud.items()}
                          for policy, cloud in audit.read_json(root / 'position' / str(position) / 'clouds.json').items()}
                receipt = audit.read_json(root / 'position' / str(position) / 'receipt.json')
                owners, capacity = validate_clouds(protocol, mapping, manifest, clouds, receipt, check)
                check.check(receipt['shared_recipient_hash'] == declaration['shared_recipient_hash'] and
                    receipt['equal_capacity_mask_hash'] == declaration['equal_capacity_mask_hash'], 'Position receipt differs from family matching declaration')
                if shared_capacity is None:
                    shared_capacity = capacity
                else:
                    check.check(capacity == shared_capacity, 'Capacity/support recipient mask differs across all4positions')
                if static_summary is None:
                    fingerprint = audit.identity({'protocol': protocol, 'cloud': clouds['static'], 'position': None, 'policy': 'static'})
                    static_summary, static = audit.validate_cell(root / 'test/static', 'static', fingerprint, owners['static'], interactions, 0, check)
                    if static_summary['status'] == 'VALIDATED':
                        validate_native_sequences(root / 'test/static', check)
                cells = {'static': static_summary}
                seed_data['positions'][str(position)] = {'cells': cells, 'shared_recipients': receipt['shared_recipients']}
                all_rows[category][seed][position] = {'static': static} if static_summary['status'] == 'VALIDATED' else {}
                for policy in POLICIES[1:]:
                    cell_root = root / 'test' / ('position' + str(position)) / policy
                    fingerprint = audit.identity({'protocol': protocol, 'cloud': clouds[policy], 'position': position, 'policy': policy})
                    cells[policy], rows = audit.validate_cell(cell_root, policy, fingerprint, owners[policy], interactions, 0, check, static)
                    if cells[policy]['status'] == 'VALIDATED':
                        metadata = audit.read_json(cell_root / 'cell.json')
                        check.check(declaration['created_utc'] <= metadata['completed_utc'], 'Full-position declaration postdates test cell')
                        count = validate_native_sequences(cell_root, check)
                        seed_data['paired_alias_rank_change_queries'] += count
                        cells[policy]['queries_with_alias_and_item_rank_change'] = count
                        all_rows[category][seed][position][policy] = rows
            seed_data['input_validation_passed'] = check.failure_count == before
            complete = seed_data['input_validation_passed'] and all(all(cell['status'] == 'VALIDATED' for cell in item['cells'].values()) for item in seed_data['positions'].values())
            seed_data['status'] = 'VERIFIED_COMPLETE' if complete else ('INVALID' if check.failure_count > before else 'INCOMPLETE')
    for category in CATEGORIES:
        for position in POSITIONS:
            for left, right in audit.CONTRASTS:
                available = sorted(seed for seed, rows in all_rows[category].items() if left in rows[position] and right in rows[position]
                                   and report['categories'][category]['seeds'][str(seed)].get('input_validation_passed'))
                if not available:
                    continue
                ids = sorted(all_rows[category][available[0]][position][left])
                for seed in available:
                    check.check(set(ids) == set(all_rows[category][seed][position][left]) == set(all_rows[category][seed][position][right]), 'Paired raw user IDs differ')
                    for user in ids:
                        check.check(all_rows[category][seed][position][left][user]['target'] == all_rows[category][seed][position][right][user]['target']
                                    == all_rows[category][available[0]][position][left][user]['target'], 'Paired target differs across seeds/policies')
                for metric in audit.METRICS:
                    differences = np.asarray([[all_rows[category][seed][position][left][user][metric] - all_rows[category][seed][position][right][user][metric]
                                               for user in ids] for seed in available])
                    report['contrasts'].append({'category': category, 'position': position, 'left': left, 'right': right, 'metric': metric,
                        'master_seeds': available, 'statistics': interval(differences.mean(axis=0)),
                        'paired_user_hash': audit.identity(ids), 'per_seed_means': {str(seed): float(differences[index].mean()) for index, seed in enumerate(available)}})
    report['validation'] = check.as_dict()
    report['component_complete'] = check.failure_count == 0 and all(any(seed['status'] == 'VERIFIED_COMPLETE' for seed in data['seeds'].values()) for data in report['categories'].values())
    report['activation_evidence_requirement_met'] = report['component_complete'] and any(seed.get('paired_alias_rank_change_queries', 0) > 0
        for data in report['categories'].values() for seed in data['seeds'].values() if seed['status'] == 'VERIFIED_COMPLETE')
    report['e03_extra_backend_evidence_ready'] = report['activation_evidence_requirement_met']
    report['e03_accepted'] = False
    report['status'] = 'INVALID' if check.failure_count else ('VERIFIED_REAL_LETTER_COMPONENT_COMPLETE' if report['component_complete'] else 'INCOMPLETE')
    report['accuracy_separated_positive_cells'] = [entry for entry in report['contrasts'] if entry['statistics']['classification_family_bounded3look'] == 'separated_positive']
    output = args.input_root / 'analysis'
    output.mkdir(parents=True, exist_ok=True)
    audit.save_json(output / 'letter_validation_summary.json', report)
    lines = ['# LETTER Audit Summary', '', f" {report['status']} ", '',
        ' × CF RQ-VAE LETTER fit/validation checkpoint validation loss ', '',
        '| /seed/ / | | NDCG@10 | Recall@10 | alias | item | alias |', '|---|---:|---:|---:|---:|---:|---:|']
    for category, data in report['categories'].items():
        for seed, detail in data['seeds'].items():
            for position, item in detail.get('positions', {}).items():
                for policy, cell in item['cells'].items():
                    if cell['status'] == 'PENDING':
                        lines.append(f'| {category}/{seed}/{position}/{policy} | PENDING | — | — | — | — | — |')
                    else:
                        m = cell['metrics']
                        lines.append(f"| {category}/{seed}/{position}/{policy} | {cell['users']} | {m.get('ndcg@10', 0):.8f} | {m.get('recall@10', 0):.8f} | {m.get('queries_with_any_returned_alias_rate', 0):.4%} | {m.get('item_ranking_changed', 0):.4%} | {cell.get('queries_with_alias_and_item_rank_change', 0)} |")
    lines.extend(['', f" {report['component_complete']} alias item {report['activation_evidence_requirement_met']} ", '',
        ' 160 3 seed empirical-Bernstein 95% / master seeds ', '',
        ' LETTER labels=None Transformers import kmeans catalog seed/thread RQ owner alias ', '',
        f" {check.total} /{check.failure_count} E03 TIGER "])
    (output / 'LETTER_ANALYSIS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    if report['component_complete']:
        audit.save_json(args.input_root / 'verification.json', {'status': 'VERIFIED_COMPLETE', 'component_complete': True,
            'validation_failures': 0, 'activation_evidence_requirement_met': report['activation_evidence_requirement_met'],
            'report_sha256': audit.sha256(output / 'letter_validation_summary.json'), 'e03_accepted': False})
    print(json.dumps({'status': report['status'], 'validation_failures': check.failure_count,
        'component_complete': report['component_complete'], 'activation_evidence_requirement_met': report['activation_evidence_requirement_met']}), flush=True)
    if check.failure_count:
        raise SystemExit(2)
    if args.require_complete and not report['component_complete']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
