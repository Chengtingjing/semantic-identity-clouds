"""Independent receipts/SID/metrics audit for the declared learned-position family.

Imports only the independent completed-cell validator, never the running adapter.
The fixed comparison family has 3 positions x 5 contrasts x 2 metrics = 30.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import e03_summarize as independent


POSITIONS = (0, 1, 2)
POLICIES = independent.POLICIES
independent.FAMILY_SIZE = 30
independent.MAX_LOOKS = 3


def validate_position(protocol, clouds, receipt, source_root, adapter, check):
    dataset = protocol['config']['dataset']
    position = protocol['edited_position']
    check.check(position in POSITIONS and protocol['declared_learned_positions'] == list(POSITIONS), 'Learned positions declaration invalid')
    check.check(receipt['edited_position'] == position, 'Receipt and protocol edited position differ')
    check.file(adapter, protocol['adapter_sha256'], 'position adapter')
    check.file(adapter.with_name('e03_tiger.py'), protocol['shared_native_adapter_sha256'], 'shared native adapter')
    check.file(protocol['checkpoint'], protocol['checkpoint_sha256'], 'frozen seed123 checkpoint')
    check.file(Path(__file__).resolve().with_name('tiger_cloud_audit.py'), protocol['native_audit_sha256'], 'native TIGER audit source')
    check.file(dataset['index_json_path'], protocol['mapping_sha256'], 'inherited base index')
    check.file(dataset['inter_json_path'], protocol['interactions_sha256'], 'native interaction sequences')
    check.check(protocol['beam'] == 20 and protocol['returned_coordinate_top_k'] == 10, 'Native beam/top-k changed')
    check.check(protocol['config']['model']['num_beams'] == 20 and protocol['config']['model']['top_k'] == 10, 'Native model budget changed')
    check.check(protocol['no_training'] and protocol['frozen_checkpoint_base_seed'] == 123, 'Frozen checkpoint scope invalid')
    mapping = {int(item): code for item, code in independent.read_json(dataset['index_json_path']).items()}
    interactions = {int(user): list(map(int, sequence)) for user, sequence in independent.read_json(dataset['inter_json_path']).items()}
    frequency, votes = Counter(), defaultdict(Counter)
    for sequence in interactions.values():
        train = sequence[:-2]
        frequency.update(train)
        for donor, recipient in zip(train[:-1], train[1:]):
            votes[recipient][donor] += 1
    base = {tuple(code): item for item, code in mapping.items()}
    check.check(len(base) == len(mapping), 'Base complete SID ownership ambiguous')
    size = protocol['config']['model']['codebook_size']
    check.check(dataset['num_codebooks'] == 4 and size == 256, 'Inherited native SID dimensions changed')
    owners, capacities = {}, {}
    for policy in POLICIES:
        cloud = clouds[policy]
        check.check(set(cloud) == set(mapping), f'{position}/{policy}: catalog differs from native mapping')
        owners[policy], capacities[policy] = {}, {}
        for item, codes in cloud.items():
            check.check(codes and codes[0] == mapping[item], f'{position}/{policy}/{item}: base was changed')
            check.check(1 <= len(codes) <= 2, f'{position}/{policy}/{item}: wrong capacity')
            capacities[policy][item] = len(codes)
            for index, code in enumerate(codes):
                check.check(len(code) == 4 and all(isinstance(token, int) and 0 <= token < size for token in code), f'{position}/{policy}/{item}: invalid full SID')
                full = tuple(token + offset * size for offset, token in enumerate(code))
                check.check(full not in owners[policy], f'{position}/{policy}: duplicate coordinate ownership')
                owners[policy][full] = (item, index)
                if index:
                    check.check(tuple(code) not in base, f'{position}/{policy}/{item}: rebinds full base SID')
                    check.check(all(code[offset] == mapping[item][offset] for offset in range(4) if offset != position)
                                and code[position] != mapping[item][position], f'{position}/{policy}/{item}: wrong partial edit')
        if policy == 'static':
            check.check(all(value == 1 for value in capacities[policy].values()), f'{position}: static has aliases')
        elif policy != 'transition':
            check.check(capacities[policy] == capacities['transition'], f'{position}/{policy}: recipient capacity mask differs')
    recipients = sorted(item for item, count in capacities['transition'].items() if count == 2)
    check.check(len(recipients) == receipt['shared_recipients'], f'{position}: shared count invalid')
    check.check(independent.identity(recipients) == receipt['shared_recipient_hash'], f'{position}: recipient hash invalid')
    check.check(independent.identity(capacities['transition']) == receipt['equal_capacity_mask_hash'], f'{position}: capacity hash invalid')
    check.check(sorted(entry['recipient'] for entry in receipt['receipts']) == recipients, f'{position}: receipt recipient rows invalid')
    for entry in receipt['receipts']:
        recipient = entry['recipient']
        check.check(entry['effective_capacity'] == 2, f'{position}/{recipient}: effective capacity invalid')
        check.check(entry['recipient_train_frequency'] == frequency[recipient], f'{position}/{recipient}: recipient frequency differs from train')
        check.check(entry['incoming_train_support'] == sum(votes[recipient].values()), f'{position}/{recipient}: train incoming support invalid')
        for policy in POLICIES[1:]:
            donor = entry['donors'][policy]
            source = donor['item']
            check.check(source in mapping and frequency[source] > 0, f'{position}/{policy}/{recipient}: donor missing/not training-supported')
            check.check(donor['train_frequency'] == frequency[source], f'{position}/{policy}/{recipient}: donor support invalid')
            check.check((frequency[source] + 1).bit_length() - 1 == entry['donor_support_bin'], f'{position}/{policy}/{recipient}: bin mismatch')
            check.check(donor['recipient_predecessor_votes'] == votes[recipient][source], f'{position}/{policy}/{recipient}: train predecessor count differs')
            if policy in {'transition', 'in_context_random'}:
                check.check(votes[recipient][source] > 0, f'{position}/{policy}/{recipient}: not a train predecessor')
            expected = mapping[recipient].copy()
            expected[position] = mapping[source][position]
            check.check(donor['alternate'] == expected == clouds[policy][recipient][1], f'{position}/{policy}/{recipient}: donor token/source edit mismatch')
    return interactions, owners, capacities['transition']


def validate_reference(reference, protocol, clouds, interactions, owners, check):
    source = Path(reference['source_root'])
    check.file(reference['source_protocol'], reference['source_protocol_sha256'], 'reused source protocol')
    check.file(reference['source_cell'], reference['source_cell_sha256'], 'reused source cell receipt')
    check.file(reference['predictions_path'], reference['predictions_sha256'], 'reused static predictions')
    old = independent.read_json(reference['source_protocol'])
    expected_keys = ['config', 'checkpoint_sha256', 'mapping_sha256', 'interactions_sha256',
                     'native_audit_sha256', 'beam', 'returned_coordinate_top_k', 'eval_limit',
                     'no_training', 'frozen_checkpoint_base_seed']
    for key in expected_keys:
        check.check(old[key] == protocol[key], f'Reused baseline generation invariant {key} differs')
    check.check(old['adapter_sha256'] == protocol['shared_native_adapter_sha256'], 'Reused baseline native adapter differs')
    check.check(independent.identity(clouds['static']) == reference['static_cloud_sha256'], 'Reused static cloud differs')
    invariant = {key: value for key, value in old.items() if key != 'created_utc'}
    fingerprint = independent.identity({'protocol': invariant, 'cloud': clouds['static']})
    check.check(fingerprint == reference['source_fingerprint'], 'Reused static fingerprint differs')
    return independent.validate_cell(source / 'static', 'static', fingerprint, owners['static'],
                                     interactions, protocol['eval_limit'], check)


def render(report, path):
    lines = ['# TIGER Audit Summary', '', f" {report['status']} ", '',
        ' 0 1 2 9 × recipient mask 3 ', '',
        '| seed/ / | | NDCG@10 | Recall@10 | alias | item |', '|---|---:|---:|---:|---:|---:|']
    for seed, data in report['seeds'].items():
        for position, item in data['positions'].items():
            for policy, cell in item['cells'].items():
                if cell['status'] == 'PENDING':
                    lines.append(f'| {seed}/{position}/{policy} | PENDING | — | — | — | — |')
                    continue
                m = cell['metrics']
                lines.append(f"| {seed}/{position}/{policy} | {cell['users']} | {m.get('ndcg@10', 0):.8f} | {m.get('recall@10', 0):.8f} | {m.get('queries_with_any_returned_alias_rate', 0):.4%} | {m.get('item_ranking_changed', 0):.4%} |")
    lines.extend(['', '| / / | mean delta | paired95% CI | 30 × 3look CI | |', '|---|---:|---|---|---|'])
    for entry in report['contrasts']:
        s = entry['statistics']
        lines.append(f"| {entry['position']}/{entry['left']}−{entry['right']}/{entry['metric']} | {s['mean']:.8f} | {s['ci95']} | {s['family_bounded3look_ci95']} | {s['classification_family_bounded3look']} |")
    lines.extend(['', 'paired user cluster alias seeds 30 3 Bonferroni percentile bootstrap anytime-valid confidence sequence JSON ', '',
        ' seed123 checkpoint 2024/25/26 alias aliases null bin token null transition donor ', '',
        ' top10 coordinate owner alias winning item alias base alias ', '',
        f" {report['validation']['checks']} {report['validation']['failure_count']} E03 "])
    if report['validation']['failures']:
        lines.extend(['', ' ', ''] + ['- ' + error for error in report['validation']['failures']])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--adapter', type=Path, default=Path(__file__).with_name('e03_tiger_positions.py'))
    parser.add_argument('--bootstrap-samples', type=int, default=20000)
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'tiger_positions_verified_complete.json').unlink(missing_ok=True)
    check = independent.Checks()
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'INCOMPLETE',
        'learned_position_family_complete': False, 'e03_complete': False, 'e03_accepted': False,
        'positions': list(POSITIONS), 'comparison_family_size': 30, 'max_looks': 3,
        'seeds': {}, 'contrasts': [], 'inference_scope': 'held-out users conditional on one frozen seed123 checkpoint and observed alias-construction seeds'}
    all_rows = {}
    for seed_root in sorted(path for path in args.input_root.iterdir() if path.is_dir() and re.fullmatch(r'seed202[456]', path.name)):
        seed = int(seed_root.name[4:])
        before_seed = check.failure_count
        declaration_path = seed_root / 'family_declaration.json'
        declaration = independent.read_json(declaration_path)
        check.check(declaration['positions'] == list(POSITIONS) and declaration['policies'] == POLICIES[1:]
                    and declaration['planned_augmented_cells'] == 9, f'{seed}: family declaration invalid')
        check.check(declaration['master_alias_seed'] == seed, f'{seed}: master seed differs')
        evidence = declaration['notebook_evidence']
        check.file(evidence['notebook'], evidence['notebook_sha256'], 'native RQ notebook evidence')
        notebook = independent.read_json(evidence['notebook'])
        check.check('num_codebooks = 3' in ''.join(notebook['cells'][6]['source']) and
                    'inter[item_id].append(collision_solver)' in ''.join(notebook['cells'][7]['source']), 'Native RQ schema source changed')
        reference = independent.read_json(seed_root / 'baseline_reference.json')
        data = {'positions': {}, 'shared_recipients': declaration['shared_recipients'], 'input_validation_passed': False}
        report['seeds'][str(seed)] = data
        all_rows[seed] = {}
        static = None
        family_capacity = None
        static_summary = None
        for position in POSITIONS:
            root = seed_root / ('position' + str(position))
            protocol = independent.read_json(root / 'protocol.json')
            raw = independent.read_json(root / 'clouds.json')
            clouds = {policy: {int(item): codes for item, codes in cloud.items()} for policy, cloud in raw.items()}
            receipt = independent.read_json(root / 'receipt.json')
            before_input = check.failure_count
            check.file(declaration_path, protocol['family_declaration_sha256'], f'{seed}/{position}: family declaration')
            check.file(seed_root / 'baseline_reference.json', protocol['baseline_reference_sha256'], f'{seed}/{position}: baseline reference')
            interactions, owners, capacity = validate_position(protocol, clouds, receipt, args.source_root, args.adapter, check)
            check.check(receipt['shared_recipient_hash'] == declaration['shared_recipient_hash'] and
                        receipt['equal_capacity_mask_hash'] == declaration['equal_capacity_mask_hash'], f'{seed}/{position}: declaration recipient/capacity hash differs')
            if family_capacity is None:
                family_capacity = capacity
            else:
                check.check(capacity == family_capacity, f'{seed}/{position}: capacity differs across learned positions')
            if static is None:
                static_summary, static = validate_reference(reference, protocol, clouds, interactions, owners, check)
            item = {'input_validation_passed': check.failure_count == before_input, 'eval_limit': protocol['eval_limit'],
                    'shared_recipients': receipt['shared_recipients'], 'cells': {'static': static_summary}}
            data['positions'][str(position)] = item
            all_rows[seed][position] = {'static': static} if static_summary['status'] == 'VALIDATED' else {}
            invariant = {key: value for key, value in protocol.items() if key != 'created_utc'}
            for policy in POLICIES[1:]:
                fingerprint = independent.identity({'protocol': invariant, 'alias_seed': seed, 'cloud': clouds[policy]})
                summary, rows = independent.validate_cell(root / policy, policy, fingerprint, owners[policy],
                                              interactions, protocol['eval_limit'], check, static)
                if summary['status'] != 'PENDING':
                    meta = independent.read_json(root / policy / 'cell.json')
                    check.check(declaration['created_utc'] <= meta['completed_utc'], f'{seed}/{position}/{policy}: declaration postdates completed cell')
                item['cells'][policy] = summary
                if summary['status'] == 'VALIDATED':
                    all_rows[seed][position][policy] = rows
        data['input_validation_passed'] = check.failure_count == before_seed
    for position in POSITIONS:
        for contrast_index, (left, right) in enumerate(independent.CONTRASTS):
            available = sorted(seed for seed, rows in all_rows.items() if left in rows[position] and right in rows[position]
                               and report['seeds'][str(seed)]['input_validation_passed'])
            if not available:
                continue
            ids = sorted(all_rows[available[0]][position][left])
            for seed in available:
                check.check(set(ids) == set(all_rows[seed][position][left]) == set(all_rows[seed][position][right]), f'{seed}/{position}/{left}-{right}: user set mismatch')
                for user in ids:
                    check.check(all_rows[seed][position][left][user]['target'] == all_rows[seed][position][right][user]['target']
                                == all_rows[available[0]][position][left][user]['target'], f'{seed}/{position}/{user}: target pairing differs')
            for metric_index, metric in enumerate(independent.METRICS):
                per_seed = independent.np.asarray([[all_rows[seed][position][left][user][metric] - all_rows[seed][position][right][user][metric]
                                                   for user in ids] for seed in available])
                statistics = independent.paired_ci(per_seed.mean(axis=0), args.bootstrap_samples,
                                                   20241003 + position * 100 + contrast_index * 10 + metric_index)
                report['contrasts'].append({'position': position, 'left': left, 'right': right, 'metric': metric,
                    'alias_seeds': available, 'statistics': statistics,
                    'per_alias_seed_means': {str(seed): float(per_seed[index].mean()) for index, seed in enumerate(available)},
                    'paired_user_id_hash': independent.identity(ids)})
    complete = [seed for seed, data in report['seeds'].items() if data['input_validation_passed'] and
                all(item['eval_limit'] == 0 and all(cell['status'] == 'VALIDATED' for cell in item['cells'].values())
                    for item in data['positions'].values())]
    report['complete_full_population_alias_seeds'] = complete
    report['learned_position_family_complete'] = bool(complete) and check.failure_count == 0
    report['actual_alias_use_observed'] = any(cell.get('metrics', {}).get('queries_with_any_returned_alias_rate', 0) > 0
        for data in report['seeds'].values() for item in data['positions'].values() for policy, cell in item['cells'].items()
        if policy != 'static' and cell['status'] == 'VALIDATED')
    report['actual_item_ranking_changes_observed'] = any(cell.get('metrics', {}).get('item_ranking_changed', 0) > 0
        for data in report['seeds'].values() for item in data['positions'].values() for policy, cell in item['cells'].items()
        if policy != 'static' and cell['status'] == 'VALIDATED')
    report['status'] = 'INVALID' if check.failure_count else ('FULL_LEARNED_POSITION_FAMILY_COMPLETE' if complete else 'INCOMPLETE')
    report['validation'] = check.as_dict()
    independent.save_json(args.output / 'tiger_positions_validation_summary.json', report)
    if report['learned_position_family_complete']:
        independent.save_json(args.output / 'tiger_positions_verified_complete.json', {
            'status': 'VERIFIED_COMPLETE', 'complete_alias_seeds': complete,
            'report_path': str((args.output / 'tiger_positions_validation_summary.json').resolve()),
            'report_sha256': independent.sha256(args.output / 'tiger_positions_validation_summary.json'),
            'validation_failures': 0, 'e03_accepted': False})
    render(report, args.output / 'TIGER_POSITIONS_ANALYSIS.md')
    print(json.dumps({'status': report['status'], 'complete_alias_seeds': complete, 'validation_failures': check.failure_count,
        'alias_use_observed': report['actual_alias_use_observed'], 'item_ranking_changes': report['actual_item_ranking_changes_observed'],
        'e03_accepted': False}), flush=True)
    if check.failure_count:
        raise SystemExit(2)
    if args.require_complete and not report['learned_position_family_complete']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
