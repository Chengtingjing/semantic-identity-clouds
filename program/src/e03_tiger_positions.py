"""All learned-codebook positions of the frozen native TIGER, declared together.

The original suffix-only experiment is untouched. Native RQ notebook appends
a random collision token after three learned RQ codebooks. This extension runs
positions 0, 1 and 2 without choosing a position using test gains. The recipient
mask is shared across every position and policy; beam=20, returned top-k=10.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import e03_tiger as native


LEARNED_POSITIONS = (0, 1, 2)
POLICIES = native.POLICIES


def construct_position_clouds(mapping, interactions, seed, codebook_size, position):
    bases = {int(item): tuple(map(int, code)) for item, code in mapping.items()}
    assert len(set(bases.values())) == len(bases)
    length = len(next(iter(bases.values())))
    assert length == 4 and position in LEARNED_POSITIONS
    assert all(len(code) == length and all(0 <= token < codebook_size for token in code) for code in bases.values())
    frequency = Counter()
    votes = defaultdict(Counter)
    for sequence in interactions.values():
        train = list(map(int, sequence[:-2]))
        frequency.update(train)
        for source, recipient in zip(train[:-1], train[1:]):
            votes[recipient][source] += 1
    by_bin_token = defaultdict(dict)
    for source in sorted(bases):
        if frequency[source]:
            by_bin_token[native.support_bin(frequency[source])].setdefault(bases[source][position], source)
    base_owners = set(bases.values())
    clouds = {policy: {item: [list(code)] for item, code in bases.items()} for policy in POLICIES}
    occupied = {policy: set(base_owners) for policy in POLICIES[1:]}
    rng = random.Random(seed)
    entries, skipped = [], Counter()

    def candidate(recipient, donor, policy):
        code = list(bases[recipient])
        code[position] = bases[donor][position]
        code = tuple(code)
        if code == bases[recipient] or code in base_owners or code in occupied[policy]:
            return None
        return list(code)

    for recipient in sorted(bases):
        donors = sorted(votes[recipient], key=lambda item: (-votes[recipient][item], item))
        if not donors:
            skipped['no_train_predecessor'] += 1
            continue
        transition = next(((donor, code) for donor in donors if donor in bases
                           and (code := candidate(recipient, donor, 'transition')) is not None), None)
        if transition is None:
            skipped['no_legal_transition_candidate'] += 1
            continue
        source, code = transition
        bin_id = native.support_bin(frequency[source])
        local = [donor for donor in donors if donor in bases and native.support_bin(frequency[donor]) == bin_id]
        global_pool = list(by_bin_token[bin_id].values())
        rng.shuffle(local)
        rng.shuffle(global_pool)
        selection = {'transition': (source, code)}
        for policy, pool in [('in_context_random', local), ('support_matched_random', global_pool)]:
            pool = [donor for donor in pool if donor != source] + [donor for donor in pool if donor == source]
            selected = next(((donor, code) for donor in pool
                             if (code := candidate(recipient, donor, policy)) is not None), None)
            if selected is None:
                break
            selection[policy] = selected
        if len(selection) != 3:
            skipped['not_in_joint_feasible_set'] += 1
            continue
        for policy, (donor, code) in selection.items():
            clouds[policy][recipient].append(code)
            occupied[policy].add(tuple(code))
        entries.append({'recipient': recipient, 'effective_capacity': 2,
            'incoming_train_support': sum(votes[recipient].values()),
            'recipient_train_frequency': frequency[recipient], 'donor_support_bin': bin_id,
            'donors': {policy: {'item': donor, 'train_frequency': frequency[donor],
                                'recipient_predecessor_votes': votes[recipient][donor], 'alternate': code}
                       for policy, (donor, code) in selection.items()}})
    receipt = {'seed': seed, 'seed_role': 'alias construction only; frozen training seed123',
        'catalog_items': len(bases), 'edited_position': position, 'declared_learned_positions': list(LEARNED_POSITIONS),
        'source_split': 'every original interaction sequence[:-2]',
        'support_definition': 'exact recipient frequency/incoming train support; donor log2-frequency bin matched',
        'bin_definition': 'floor(log2(train_frequency+1))',
        'ownership_checks': 'complete SID globally unique per policy; reject existing base full IDs',
        'global_null_sampling_unit': 'one representative per edited-position token in each train-frequency bin',
        'local_null_sampling': 'shuffled train predecessors in matched bin; prefer non-transition donor with singleton fallback',
        'joint_feasibility': 'per-position atomic commit, then shared train-side feasible-recipient intersection across all 3 positions',
        'pre_intersection_recipients': len(entries), 'skipped': dict(skipped), 'receipts': entries}
    return clouds, receipt


def construct_family(mapping, interactions, seed, codebook_size):
    family = {position: construct_position_clouds(mapping, interactions, seed, codebook_size, position)
              for position in LEARNED_POSITIONS}
    common = set.intersection(*[{row['recipient'] for row in receipt['receipts']} for _, receipt in family.values()])
    for position, (clouds, receipt) in family.items():
        removed = 0
        for policy in POLICIES[1:]:
            for item, codes in clouds[policy].items():
                if item not in common and len(codes) == 2:
                    codes.pop()
                    if policy == 'transition':
                        removed += 1
        receipt['receipts'] = [row for row in receipt['receipts'] if row['recipient'] in common]
        receipt['removed_for_cross_position_matching'] = removed
        receipt['shared_recipients'] = len(common)
        receipt['shared_recipient_hash'] = native.identity(sorted(common))
        capacity = {item: len(codes) for item, codes in clouds['transition'].items()}
        receipt['equal_capacity_mask_hash'] = native.identity(capacity)
        receipt['equal_receipt_control_coordinates'] = {
            policy: sum(clouds[policy][row['recipient']][1] == clouds['transition'][row['recipient']][1]
                        for row in receipt['receipts']) for policy in POLICIES[2:]}
        for policy, cloud in clouds.items():
            codes = [tuple(code) for alternatives in cloud.values() for code in alternatives]
            assert len(codes) == len(set(codes)), (position, policy)
            if policy != 'static':
                assert {item: len(alternatives) for item, alternatives in cloud.items()} == capacity
    assert len({receipt['equal_capacity_mask_hash'] for _, receipt in family.values()}) == 1
    return family


def load_configuration(source_root, batch_size):
    root = source_root / 'TIGER/tiger'
    config = native.read_json(root / 'configs/tiger_train_config.json')
    for key in ['inter_json_path', 'index_json_path']:
        config['dataset'][key] = str((root / config['dataset'][key]).resolve())
    config['model'].update({'num_beams': 20, 'top_k': 10})
    config['dataloader'].update({'train_batch_size': batch_size, 'validation_batch_size': batch_size})
    return config


def baseline_reference(baseline_root, source_root, config, checkpoint, clouds, eval_limit):
    protocol_path = baseline_root / 'seed2024/protocol.json'
    old = native.read_json(protocol_path)
    cell_path = baseline_root / 'static/cell.json'
    meta = native.read_json(cell_path)
    predictions_path = baseline_root / 'static/predictions.jsonl'
    expected = {'config': config, 'checkpoint_sha256': native.digest(checkpoint),
        'mapping_sha256': native.digest(config['dataset']['index_json_path']),
        'interactions_sha256': native.digest(config['dataset']['inter_json_path']),
        'native_audit_sha256': native.digest(Path(__file__).resolve().with_name('tiger_cloud_audit.py')),
        'adapter_sha256': native.digest(native.__file__), 'beam': 20, 'returned_coordinate_top_k': 10,
        'eval_limit': eval_limit, 'no_training': True, 'frozen_checkpoint_base_seed': 123}
    for key, value in expected.items():
        if old[key] != value:
            raise ValueError(f'Baseline reuse mismatch for {key}; no automatic protocol relaxation')
    invariant = {key: value for key, value in old.items() if key != 'created_utc'}
    fingerprint = native.identity({'protocol': invariant, 'cloud': clouds})
    if meta['status'] != 'COMPLETE' or meta['fingerprint'] != fingerprint:
        raise ValueError('Original static protocol fingerprint invalid')
    if native.digest(predictions_path) != meta['predictions_sha256']:
        raise ValueError('Original static prediction hash invalid')
    rows = [json.loads(line) for line in predictions_path.read_text(encoding='utf-8').splitlines()]
    if len(rows) != meta['users'] or len({row['user_id'] for row in rows}) != len(rows):
        raise ValueError('Original static user rows invalid')
    reference = {'status': 'CHECKED_SOURCE_BASELINE_REUSE', 'source_root': str(baseline_root.resolve()),
        'source_protocol': str(protocol_path.resolve()), 'source_protocol_sha256': native.digest(protocol_path),
        'source_cell': str(cell_path.resolve()), 'source_cell_sha256': native.digest(cell_path),
        'source_fingerprint': fingerprint, 'predictions_path': str(predictions_path.resolve()),
        'predictions_sha256': meta['predictions_sha256'], 'checked_generation_invariants': expected,
        'static_cloud_sha256': native.identity(clouds), 'source_metadata': meta,
        'reuse_scope': 'same source adapter, native model, weights, inputs, budget, mask, config and user population; new family protocol does not relabel old baseline fingerprint'}
    return reference, meta, rows


def notebook_evidence(source_root):
    notebook = source_root / 'TIGER/notebooks/RQVaePipeline.ipynb'
    cells = native.read_json(notebook)['cells']
    code6 = ''.join(cells[6]['source'])
    code7 = ''.join(cells[7]['source'])
    if 'num_codebooks = 3' not in code6 or 'inter[item_id].append(collision_solver)' not in code7:
        raise ValueError('Three-codebook plus collision-token notebook evidence changed')
    return {'notebook': str(notebook.resolve()), 'notebook_sha256': native.digest(notebook),
        'learning_cell_index': 6, 'collision_append_cell_index': 7,
        'learned_positions': list(LEARNED_POSITIONS), 'collision_position': 3,
        'schema_evidence': 'num_codebooks=3; each RQ cluster tuple followed by np.random.permutation(256) collision_solver',
        'provenance_limit': 'current index is inherited and schema-compatible; original RQ weights and notebook execution receipt are unavailable'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--baseline-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, choices=[2024, 2025, 2026], default=2024)
    parser.add_argument('--position', type=int, choices=LEARNED_POSITIONS)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--eval-limit', type=int, default=0)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--cpu-threads', type=int, default=3)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    config = load_configuration(args.source_root, args.batch_size)
    checkpoint_path = Path(__file__).resolve().parents[2] / 'checkpoints' / 'tiger' / 'tiger_ckpt_bestval_13312.pt'
    mapping = native.read_json(config['dataset']['index_json_path'])
    interactions = native.read_json(config['dataset']['inter_json_path'])
    family = construct_family(mapping, interactions, args.seed, config['model']['codebook_size'])
    evidence = notebook_evidence(args.source_root)
    reference, base_metadata, baseline = baseline_reference(args.baseline_root, args.source_root, config,
        checkpoint_path, family[0][0]['static'], args.eval_limit)
    declaration = {'status': 'ALL_POSITIONS_PREDECLARED_BEFORE_EXTENSION_TEST', 'master_alias_seed': args.seed,
        'positions': list(LEARNED_POSITIONS), 'policies': list(POLICIES[1:]), 'planned_augmented_cells': 9,
        'checkpoint_sha256': native.digest(checkpoint_path), 'beam': 20, 'returned_coordinate_top_k': 10,
        'shared_recipient_hash': family[0][1]['shared_recipient_hash'],
        'shared_recipients': family[0][1]['shared_recipients'],
        'equal_capacity_mask_hash': family[0][1]['equal_capacity_mask_hash'],
        'selection_rule': 'execute and retain all 3 positions, regardless of effects; seed continuation only after full-family audit',
        'mechanism_extension_trigger': 'original collision-token position3 audit showed zero use; local tokenizer source identifies 3 learned positions',
        'original_collision_position_results': str((args.baseline_root / 'seed2024/result.json').resolve()),
        'notebook_evidence': evidence, 'created_utc': native.utc()}
    seed_root = args.output / ('seed' + str(args.seed))
    declaration_path = seed_root / 'family_declaration.json'
    if declaration_path.exists():
        old = native.read_json(declaration_path)
        if {key: value for key, value in old.items() if key != 'created_utc'} != {
            key: value for key, value in declaration.items() if key != 'created_utc'}:
            raise ValueError('Family declaration changed on resume')
        declaration = old
    else:
        native.save_json(declaration_path, declaration)
    native.save_json(seed_root / 'baseline_reference.json', reference)
    protocols = {}
    for position, (clouds, receipt) in family.items():
        root = seed_root / ('position' + str(position))
        protocol = {'implementation': 'user-supplied third-party TIGER with original native forward/generate',
            'config': config, 'frozen_checkpoint_base_seed': 123, 'checkpoint': str(checkpoint_path.resolve()),
            'checkpoint_sha256': native.digest(checkpoint_path),
            'native_audit_sha256': native.digest(args.Path(__file__).resolve().with_name('tiger_cloud_audit.py')),
            'adapter_sha256': native.digest(__file__), 'shared_native_adapter_sha256': native.digest(native.__file__),
            'mapping_sha256': native.digest(config['dataset']['index_json_path']),
            'interactions_sha256': native.digest(config['dataset']['inter_json_path']),
            'family_declaration_sha256': native.digest(declaration_path),
            'baseline_reference_sha256': native.digest(seed_root / 'baseline_reference.json'),
            'edited_position': position, 'declared_learned_positions': list(LEARNED_POSITIONS),
            'seed': args.seed, 'beam': 20, 'returned_coordinate_top_k': 10, 'eval_limit': args.eval_limit,
            'no_training': True, 'no_test_target_alias_construction': True,
            'aggregation': 'first coordinate per item in native returned top10; no refill for duplicate aliases',
            'winning_definition': 'first returned coordinate for item is alias; not exhaustive unseen-base dominance',
            'graph_path': 'N/A; native TIGER has no graph path', 'created_utc': declaration['created_utc']}
        protocols[position] = protocol
        native.save_json(root / 'protocol.json', protocol)
        native.save_json(root / 'receipt.json', receipt)
        native.save_json(root / 'clouds.json', clouds)
    print(json.dumps({'status': 'ALL_POSITIONS_PREPARED', 'seed': args.seed,
        'shared_recipients': declaration['shared_recipients'], 'positions': list(LEARNED_POSITIONS),
        'progress_percent': 0}), flush=True)
    if args.prepare_only:
        return
    audit = native.load_native_audit(args.source_root)
    audit.torch.set_num_threads(args.cpu_threads)
    audit.torch.manual_seed(args.seed)
    audit.utils.DEVICE = audit.torch.device(args.device)
    checkpoint = audit.torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    positions = [args.position] if args.position is not None else LEARNED_POSITIONS
    for position in positions:
        clouds, receipt = family[position]
        protocol = protocols[position]
        invariant = {key: value for key, value in protocol.items() if key != 'created_utc'}
        results = {'static': {'status': 'VERIFIED_SOURCE_REUSE', 'source_metadata': base_metadata}}
        for policy in POLICIES[1:]:
            fingerprint = native.identity({'protocol': invariant, 'alias_seed': args.seed, 'cloud': clouds[policy]})
            root = seed_root / ('position' + str(position)) / policy
            results[policy], _ = native.run_cell(policy, clouds[policy], root, fingerprint, audit,
                                                config, checkpoint, args, baseline)
            done = sum((seed_root / ('position' + str(pos)) / pol / 'cell.json').is_file()
                       for pos in LEARNED_POSITIONS for pol in POLICIES[1:])
            print(json.dumps({'status': 'POSITION_POLICY_COMPLETE', 'position': position, 'policy': policy,
                'cells_done': done, 'cells_total': 9, 'progress_percent': round(100 * done / 9, 2)}), flush=True)
        native.save_json(seed_root / ('position' + str(position)) / 'result.json',
            {'status': 'POSITION_FAMILY_EVALUATION_COMPLETE', 'position': position, 'seed': args.seed,
             'shared_recipients': receipt['shared_recipients'], 'policies': results})
    complete = all((seed_root / ('position' + str(position)) / policy / 'cell.json').is_file()
                   for position in LEARNED_POSITIONS for policy in POLICIES[1:])
    native.save_json(seed_root / 'result.json', {'status': 'ALL_DECLARED_POSITIONS_EVALUATED' if complete else 'FAMILY_PARTIAL',
        'all_positions_evaluated': complete, 'seed': args.seed, 'positions': list(LEARNED_POSITIONS),
        'e03_accepted': False, 'interpretation': 'all position effects retained; this adapter does not independently accept whole E03'})


if __name__ == '__main__':
    main()
