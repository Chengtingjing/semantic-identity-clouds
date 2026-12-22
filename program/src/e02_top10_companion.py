"""CPU1 companion diagnostics for the untouched 260-cell frozen E02 matrix.

Every reducer retains a named MAX-coordinate diagnostic. In mean/LSE cells this
is not a causal winner or a claim that one coordinate determines the reducer.
Old runner NPZ/JSON files and their misnamed whole-beam counters remain intact.
"""
from __future__ import annotations

import os
for thread_variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[thread_variable] = '1'

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

import e02_summarize as audit
from common import CATEGORIES, PYTHON, ROOT, SEEDS, utc, write_json


SCOPE = 'reconstructed returned-item top10 MAX-coordinate diagnostic from frozen per-digit log probabilities; not an autoregressive token trace or a causal graph attribution'


def file_hash(path, cache):
    path = Path(path).resolve()
    if path not in cache:
        cache[path] = audit.digest(path)
    return cache[path]


def max_coordinate_diagnostic(logits, predictions, cloud, mask, batch=128):
    n, topk = predictions.shape
    dimension, capacity = cloud.shape[-1], cloud.shape[1]
    offsets = np.arange(dimension, dtype=np.int64) * 256
    winning_slots = np.zeros((n, topk), np.int16)
    robust = np.zeros((n, topk), bool)
    roundoff = np.zeros((n, topk), bool)
    for start in range(0, n, batch):
        stop = min(start+batch, n)
        item = predictions[start:stop]
        coordinates = cloud[item] + offsets
        values = np.asarray(logits[start:stop])[np.arange(stop-start)[:, None, None, None], coordinates]
        scores = values.mean(-1, dtype=np.float32)
        valid = mask[item]
        if not valid[:, :, 0].all():
            raise ValueError('Real returned item has no valid canonical coordinate')
        scores[~valid] = -np.inf
        winning_slots[start:stop] = scores.argmax(-1)  # Canonical slot wins exact ties.
        if capacity > 1:
            precise = values.mean(-1, dtype=np.float64)
            precise[~valid] = -np.inf
            alternate = precise[:, :, 1:].max(-1)
            gap = alternate - precise[:, :, 0]
            eligible = valid[:, :, 1:].any(-1)
            absolute_means = np.abs(values).mean(-1, dtype=np.float64)
            absolute_means[~valid] = 0
            eps = np.finfo(np.float32).eps
            gamma = dimension*eps/(1-dimension*eps)
            bound = gamma*(absolute_means[:, :, 0]+absolute_means[:, :, 1:].max(-1))
            robust[start:stop] = eligible & (gap > bound)
            roundoff[start:stop] = eligible & (np.abs(gap) <= bound)
    return winning_slots, robust, roundoff


def ordered_vectors(path, dataset):
    with np.load(path, allow_pickle=False) as z:
        users = z['user_id'].astype(str)
        where = {user: index for index, user in enumerate(users)}
        order = np.asarray([where[user] for user in dataset['users']], np.int64)
        return {key: np.asarray(z[key])[order] for key in ('target_id', 'predictions', 'alternate_winning_top10_count', *audit.METRICS)}


def save_npz(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + f'.{os.getpid()}.partial.npz')
    np.savez_compressed(temp, **values)
    os.replace(temp, path)


def companion_path(output, key):
    return output / (audit.cell_name(key) + '.npz')


def build(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    source_hash = audit.digest(Path(__file__))
    hash_cache, datasets, clouds, caches, baselines = {}, {}, {}, {}, {}
    report = {'experiment': 'E02', 'seed': args.seed, 'source_sha256': source_hash, 'created_utc': utc(),
              'status': 'INCOMPLETE', 'completed_cells': 0, 'planned_cells': 260, 'rows': [],
              'errors': [], 'pending': [], 'old_predictions_and_hashes_preserved': True,
              'diagnostic_scope': SCOPE, 'cpu_threads': 1, 'accepted': False}
    new = 0
    for key in audit.expected_cells(args.seed):
        seed, lane, category, maximum, policy, mode = key
        path = args.input_root / (audit.cell_name(key)+'.npz')
        if not path.exists() or not path.with_suffix('.json').exists():
            report['pending'].append(audit.cell_name(key))
            continue
        try:
            if category not in datasets:
                dataset = datasets[category] = audit.cached_dataset(category)
                cache_folder = ROOT/'program/cache/logits'/category/f'seed{seed}/test'
                cache_identity = json.loads((cache_folder/'identity.json').read_text(encoding='utf-8'))
                with np.load(cache_folder/'users_targets.npz', allow_pickle=False) as z:
                    if not np.array_equal(z['user_id'].astype(str), dataset['users']) or not np.array_equal(z['target_id'], dataset['targets']):
                        raise ValueError('Frozen scorer cache row IDs/targets do not match raw dataset')
                logits = np.load(cache_folder/'token_logits.npy', mmap_mode='r')
                if logits.shape != (len(dataset['users']), CATEGORIES[category]['digits']*256) or logits.dtype != np.float32:
                    raise ValueError('Frozen scorer cache shape/type invalid')
                for start in range(0, len(logits), 1024):
                    if not np.isfinite(logits[start:start+1024]).all():
                        raise ValueError('Nonfinite frozen scorer values')
                if cache_identity.get('complete') is not True or cache_identity.get('split') != 'test' or cache_identity.get('native_budget') != CATEGORIES[category]:
                    raise ValueError('Incomplete cache or changed native category budget')
                caches[category] = (logits, cache_identity, {str(file.resolve()): file_hash(file, hash_cache) for file in
                    (cache_folder/'token_logits.npy', cache_folder/'identity.json', cache_folder/'users_targets.npz')})
                baseline_path = args.input_root/f'seed{seed}/full-path/{category}/m1_static_max_test.npz'
                baseline_folder_key = (seed, 'full-path', category)
                if baseline_folder_key not in clouds:
                    clouds[baseline_folder_key] = audit.validate_cloud(baseline_path.parent, dataset)
                baseline_key = (seed, 'full-path', category, 1, 'static', 'max')
                baseline_cell = audit.identify_test(baseline_path, baseline_key, dataset, clouds[baseline_folder_key], hash_cache)
                baselines[category] = (ordered_vectors(baseline_path, dataset), baseline_cell)
            dataset = datasets[category]
            folder_key = (seed, lane, category)
            if folder_key not in clouds:
                clouds[folder_key] = audit.validate_cloud(path.parent, dataset)
            bundle = clouds[folder_key]
            cell = audit.identify_test(path, key, dataset, bundle, hash_cache)
            logits, cache_identity, cache_hashes = caches[category]
            for field, expected in cache_identity.items():
                if field not in ('split', 'complete', 'n_users') and cell['identity'].get(field) != expected:
                    raise ValueError(f'Cell/frozen cache identity differs at {field}')
            cloud = bundle[3]['transition' if policy == 'static' else policy][:, :maximum]
            mask = bundle[2][:, :maximum]
            binding = {'key': list(key), 'original_test_npz_sha256': cell['npz_sha256'], 'original_test_json_sha256': cell['json_sha256'],
                'cloud_snapshot_sha256': bundle[0]['clouds_file_sha256'], 'effective_cloud_mask_sha256': cell['identity']['mask_cloud_hash'],
                'baseline_npz_sha256': baselines[category][1]['npz_sha256'], 'cache_files': cache_hashes,
                'independent_audit_source_sha256': file_hash(Path(audit.__file__), hash_cache), 'companion_source_sha256': source_hash}
            target_path = companion_path(output, key)
            metadata_path = target_path.with_suffix('.json')
            if metadata_path.exists() and target_path.exists():
                metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
                if metadata['binding'] != binding or metadata['companion_npz_sha256'] != audit.digest(target_path):
                    raise ValueError('Existing companion diagnostic identity/hash changed')
            elif new < args.max_new_cells:
                measured = ordered_vectors(path, dataset)
                predictions, target = measured['predictions'], measured['target_id']
                legacy = measured['alternate_winning_top10_count']
                if not ((legacy >= 0) & (legacy <= CATEGORIES[category]['beams'])).all():
                    raise ValueError('Legacy whole-beam counter invalid')
                if abs(legacy.sum()/(10*len(legacy))-cell['summary']['alternate_winning_top10_rate']) > 1e-12:
                    raise ValueError('Legacy whole-beam count/summary mismatch')
                winning_slots, robust, roundoff = max_coordinate_diagnostic(logits, predictions, cloud, mask)
                alias_count = (winning_slots > 0).sum(-1)
                baseline_predictions = baselines[category][0]['predictions']
                changed = (predictions != baseline_predictions).any(-1)
                target_rank = np.where(predictions == target[:, None], np.arange(1,11), 11).min(-1)
                baseline_rank = np.where(baseline_predictions == target[:, None], np.arange(1,11), 11).min(-1)
                max_field = 'returned_top10_max_coordinate_alias_winner_count'
                values = {'user_id': dataset['users'], 'target_id': target, 'predictions': predictions,
                    'returned_top10_max_coordinate_winning_slot': winning_slots, max_field: alias_count,
                    'returned_top10_robust_max_coordinate_alias_winner_count': robust.sum(-1),
                    'returned_top10_max_score_roundoff_boundary_count': roundoff.sum(-1),
                    'item_ranking_changed_vs_static': changed, 'target_rank_changed_vs_static': target_rank != baseline_rank,
                    'max_coordinate_alias_win_and_item_ranking_changed': (alias_count > 0) & changed,
                    'legacy_whole_final_beam_alias_winner_count': legacy, **{metric: measured[metric] for metric in audit.METRICS}}
                save_npz(target_path, values)
                metadata = {'status': 'VERIFIED_COMPLETE', 'binding': binding, 'companion_npz_sha256': audit.digest(target_path),
                    'original_test_npz_path': str(path.resolve()), 'original_test_json_path': str(path.with_suffix('.json').resolve()),
                    'users': len(target), 'created_utc': utc(), 'diagnostic_scope': SCOPE,
                    'executed_reducer': mode, 'max_diagnostic_is_the_coordinate_reduction_used': mode in ('max', 'penalized_max'),
                    'causal_coordinate_winner_claim': False, 'mean_lse_note': 'For mean/logsumexp the MAX diagnostic is descriptive; all valid coordinates enter the executed reducer.',
                    'tie_rule': 'canonical slot0 wins exact float32 ties', 'roundoff_rule': 'conservative float32 mean reduction bound; robust max alias beats canonical outside bound',
                    'summary': {'returned_top10_max_coordinate_alias_winners': int(alias_count.sum()),
                        'returned_top10_max_coordinate_alias_winner_rate': float(alias_count.sum()/(10*len(target))),
                        'queries_with_returned_top10_max_coordinate_alias_winner': int((alias_count > 0).sum()),
                        'queries_with_max_coordinate_alias_win_and_item_ranking_changed': int(((alias_count > 0) & changed).sum()),
                        'item_ranking_changed_queries': int(changed.sum()), 'target_rank_changed_queries': int((target_rank != baseline_rank).sum()),
                        'robust_max_alias_winners': int(robust.sum()), 'roundoff_boundary_pairs': int(roundoff.sum()),
                        'legacy_whole_final_beam_alias_winners': int(legacy.sum()),
                        'legacy_misnamed_top10_rate_whole_beam_count_divided_by_N_times_10': float(cell['summary']['alternate_winning_top10_rate']),
                        **{metric: float(measured[metric].mean()) for metric in audit.METRICS}}}
                write_json(metadata_path, metadata)
                new += 1
            else:
                report['pending'].append(audit.cell_name(key)+' companion reconstruction pending')
                continue
            report['rows'].append({'key': list(key), 'path': str(target_path.resolve()), 'npz_sha256': metadata['companion_npz_sha256'],
                'json_path': str(metadata_path.resolve()), 'json_sha256': audit.digest(metadata_path),
                'binding': binding, 'summary': metadata['summary'], 'executed_reducer': mode,
                'causal_coordinate_winner_claim': False})
            report['completed_cells'] += 1
            print(json.dumps({'event': 'top10_companion_verified', 'cell': audit.cell_name(key),
                'completed': report['completed_cells'], 'total': 260, 'percent': round(100*report['completed_cells']/260,3)}, ensure_ascii=False), flush=True)
            write_json(output/'progress.json', {'completed_cells': report['completed_cells'], 'planned_cells': 260,
                'percent': round(100*report['completed_cells']/260,3), 'updated_utc': utc()})
        except (OSError, ValueError, KeyError, TypeError) as error:
            report['errors'].append({'cell': audit.cell_name(key), 'error_type': type(error).__name__, 'error': str(error)})
    report['original_source_file_bindings'] = [{'path': str(path), 'sha256': expected} for path, expected in hash_cache.items()]
    report['complete'] = report['completed_cells'] == 260 and not report['errors'] and not report['pending']
    report['status'] = 'INVALID' if report['errors'] else 'ALL_260_RETURNED_TOP10_MAX_DIAGNOSTICS_VERIFIED' if report['complete'] else 'INCOMPLETE'
    report['percent'] = round(100*report['completed_cells']/260,3)
    write_json(output/'summary.json', report)
    marker = output/'verified_complete.json'
    if report['complete']:
        write_json(marker, {'status': report['status'], 'component_complete': True, 'seed': args.seed, 'cells': 260,
            'accepted': False, 'report_path': str((output/'summary.json').resolve()), 'report_sha256': audit.digest(output/'summary.json'), 'created_utc': utc()})
    else:
        marker.unlink(missing_ok=True)
    print(json.dumps({'status': report['status'], 'completed_cells': report['completed_cells'], 'percent': report['percent'],
        'errors': len(report['errors']), 'pending': len(report['pending']), 'E02_accepted': False}), flush=True)
    return 2 if report['errors'] else 1 if args.require_complete and not report['complete'] else 0


def verify_companions(output, seed):
    marker = json.loads((output/'verified_complete.json').read_text(encoding='utf-8'))
    if marker.get('seed') != seed or marker.get('cells') != 260 or marker.get('component_complete') is not True or marker['report_sha256'] != audit.digest(output/'summary.json'):
        raise ValueError('Incomplete or changed 260-cell companion marker')
    report = json.loads((output/'summary.json').read_text(encoding='utf-8'))
    if report.get('source_sha256') != audit.digest(Path(__file__)):
        raise ValueError('Companion reconstruction source changed after execution')
    expected = {tuple(key) for key in audit.expected_cells(seed)}
    if report.get('complete') is not True or report.get('errors') or report.get('pending') or {tuple(row['key']) for row in report['rows']} != expected or len(report['rows']) != 260:
        raise ValueError('Companion report omits/duplicates a predeclared cell')
    cache = {}
    for binding in report['original_source_file_bindings']:
        if file_hash(binding['path'], cache) != binding['sha256']:
            raise ValueError('Original model/data/cache/source changed after companion reconstruction')
    for row in report['rows']:
        for field, expected_field in [('path', 'npz_sha256'), ('json_path', 'json_sha256')]:
            if file_hash(row[field], cache) != row[expected_field]:
                raise ValueError('Companion artifact changed')
        metadata = json.loads(Path(row['json_path']).read_text(encoding='utf-8'))
        for path_field, hash_field in [('original_test_npz_path', 'original_test_npz_sha256'), ('original_test_json_path', 'original_test_json_sha256')]:
            if file_hash(metadata[path_field], cache) != row['binding'][hash_field]:
                raise ValueError('Old original measured artifact changed')
        if metadata['binding'] != row['binding'] or metadata['causal_coordinate_winner_claim'] is not False:
            raise ValueError('Companion identity/scope differs')
        seed_cell, lane, category, maximum, policy, mode = row['key']
        with np.load(metadata['original_test_npz_path'], allow_pickle=False) as raw, np.load(row['path'], allow_pickle=False) as z:
            index = {user: i for i, user in enumerate(raw['user_id'].astype(str))}
            order = np.asarray([index[user] for user in z['user_id'].astype(str)], np.int64)
            if len(order) != len(raw['user_id']) or len(set(z['user_id'].astype(str))) != len(order):
                raise ValueError('Companion loses/duplicates original evaluation users')
            if not np.array_equal(z['target_id'], raw['target_id'][order]) or not np.array_equal(z['predictions'], raw['predictions'][order]):
                raise ValueError('Companion user-target-item ranking identity differs')
            slots = z['returned_top10_max_coordinate_winning_slot']
            if slots.shape != z['predictions'].shape or not ((slots >= 0) & (slots < maximum)).all():
                raise ValueError('Companion has invalid max-coordinate slots')
            counts = (slots > 0).sum(-1)
            if not np.array_equal(counts, z['returned_top10_max_coordinate_alias_winner_count']) or int(counts.sum()) != metadata['summary']['returned_top10_max_coordinate_alias_winners']:
                raise ValueError('Companion max-coordinate diagnostic count inconsistent')
            if not np.array_equal(z['legacy_whole_final_beam_alias_winner_count'], raw['alternate_winning_top10_count'][order]):
                raise ValueError('Companion does not preserve legacy whole-beam counter')
            for metric in audit.METRICS:
                if not np.array_equal(z[metric], raw[metric][order]) or abs(float(z[metric].mean())-metadata['summary'][metric]) > 1e-12:
                    raise ValueError('Companion changes original performance vectors')
    return report, cache


def require_final_statistical_resolution(summary):
    if summary.get('bootstrap_samples')!=2000000:raise ValueError('Final E02 analysis requires 2m statistical resamples')
    expected_tail=2000000*audit.ALPHA/(2*audit.FAMILY*audit.MAX_LOOKS)
    for row in summary.get('rows',[]):
        stat=row['statistics']
        if (stat.get('bootstrap_samples')!=2000000 or stat.get('family_size')!=audit.FAMILY
            or stat.get('maximum_formal_looks')!=audit.MAX_LOOKS or stat.get('mc_tail_resolved') is not True
            or stat.get('minimum_expected_draws_tail_resolution_rule')!=20
            or not np.isclose(stat.get('expected_draws_each_adjusted_tail',0),expected_tail,atol=1e-12,rtol=0)
            or stat.get('family_percentile_claim_formal')=='UNRESOLVED_MONTE_CARLO_TAIL'):
            raise ValueError('Final E02 fixed-family statistical tails are unresolved/inconsistent')

def finalize(args):
    analysis = args.analysis_output
    (analysis/'complete.json').unlink(missing_ok=True)
    try:
        companions, hashes = verify_companions(args.output, args.seed)
        if not args.no_refresh_analysis:
            command = [str(PYTHON), '-X', 'utf8', '-u', str(Path(audit.__file__)), '--input-root', str(args.input_root),
                       '--output', str(analysis), '--max-new-contrasts', '512', '--bootstrap-samples', '2000000']
            result = subprocess.run(command, cwd=Path(__file__).parent)
            if result.returncode:
                raise ValueError(f'Independent 512-contrast analysis exited {result.returncode}')
        summary = json.loads((analysis/'summary.json').read_text(encoding='utf-8'))
        verification = json.loads((analysis/'verification.json').read_text(encoding='utf-8'))
        if summary.get('accepted_complete_execution') is not True or verification.get('accepted_complete_execution') is not True or args.seed not in summary.get('complete_matrix_seeds', []):
            raise ValueError('Paired analysis has not accepted complete execution')
        if summary.get('available_analyzed_contrasts') != 512 or len(summary.get('rows', [])) != 512 or summary.get('pending_available_contrasts') != 0 or summary.get('validation_errors'):
            raise ValueError('Incomplete/invalid 512-contrast analysis')
        require_final_statistical_resolution(summary)
        seen = set()
        original = {tuple(row['key']): row for row in companions['rows']}
        for row in summary['rows']:
            key = (row['lane'], row['category'], row['maximum'], row['mode'], row['right'], row['metric'])
            if key in seen or row.get('inference_status') != 'COMPLETED_MATRIX_SEED_LOOK' or row.get('formal_look', 0) < 1:
                raise ValueError('Duplicate or exploratory-only statistical contrast')
            seen.add(key)
            provenance = row['provenance']
            if provenance['summarizer_source_sha256'] != file_hash(Path(audit.__file__), hashes):
                raise ValueError('Analysis source changed')
            for side in ('left_inputs', 'right_inputs'):
                for cell in provenance[side]:
                    key_cell = tuple(cell['key'])
                    if key_cell[0] == args.seed and (key_cell not in original or original[key_cell]['binding']['original_test_npz_sha256'] != cell['npz_sha256']):
                        raise ValueError('Statistical contrast does not use companion-bound original cell')
                    for field, hash_field in [('npz_path', 'npz_sha256'), ('json_path', 'json_sha256')]:
                        if file_hash(cell[field], hashes) != cell[hash_field]:
                            raise ValueError('Statistical input changed')
            if row['statistics']['mc_tail_resolved'] is False and row['statistics']['family_percentile_claim_formal'] != 'UNRESOLVED_MONTE_CARLO_TAIL':
                raise ValueError('Unresolved bootstrap tails promoted to formal support')
        manifest = json.loads((analysis/'hash_manifest.json').read_text(encoding='utf-8'))
        for binding in manifest['files']:
            if file_hash(binding['path'], hashes) != binding['sha256']:
                raise ValueError('Independent analysis manifest changed')
        complete = {'experiment': 'E02', 'status': 'ACCEPTED_COMPLETE_MATRIX_TOP10_DIAGNOSTICS_AND_PAIRED_ANALYSIS',
            'accepted': True, 'accepted_complete_execution': True, 'seed': args.seed, 'completed_test_cells': 260,
            'completed_top10_companion_cells': 260, 'completed_paired_contrasts': 512,
            'summary_sha256': audit.digest(analysis/'summary.json'), 'companion_summary_sha256': audit.digest(args.output/'summary.json'),
            'analysis_manifest_sha256': audit.digest(analysis/'hash_manifest.json'), 'source_sha256': audit.digest(Path(__file__)),
            'positive_performance_required': False, 'old_prediction_files_preserved': True, 'created_utc': utc(),
            'claim_boundary': 'MAX-coordinate diagnostics are descriptive for mean/LSE, no per-coordinate causal winner claim; statistical support retained separately'}
        write_json(analysis/'complete.json', complete)
        print(json.dumps(complete), flush=True)
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        (analysis/'complete.json').unlink(missing_ok=True)
        write_json(analysis/'finalization_pending.json', {'experiment': 'E02', 'accepted': False, 'status': 'INCOMPLETE_OR_INVALID',
            'error': str(error), 'error_type': type(error).__name__, 'created_utc': utc()})
        print(json.dumps({'accepted': False, 'error': str(error)}), flush=True)
        return 2


def self_check():
    predictions = np.asarray([[1, 2, 3]])
    cloud = np.asarray([[[0], [0], [0]], [[0], [1], [2]], [[2], [3], [4]], [[5], [6], [7]]])
    mask = np.asarray([[False]*3, [True, True, False], [True, True, False], [True, True, True]])
    logits = np.asarray([[1., 1., 99., 100., 1000., 2., 3., 4.]], np.float32)
    slots, robust, boundary = max_coordinate_diagnostic(logits, predictions, cloud, mask)
    assert slots.tolist() == [[0, 1, 2]] and robust.tolist() == [[False, True, True]] and boundary.tolist() == [[True, False, False]]
    static_slots, static_robust, static_boundary = max_coordinate_diagnostic(logits, predictions, cloud[:, :1], mask[:, :1])
    assert not static_slots.any() and not static_robust.any() and not static_boundary.any()
    assert len(audit.expected_cells(2024)) == len(set(audit.expected_cells(2024))) == 260
    print('PASS: multi-slot max diagnostic, invalid masks, canonical ties, M1 static and fixed 260-cell coverage; no scientific results written')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=('companion', 'finalize'), default='companion')
    parser.add_argument('--seed', type=int, choices=SEEDS, default=2024)
    parser.add_argument('--input-root', type=Path, default=ROOT/'results/E02')
    parser.add_argument('--output', type=Path, default=ROOT/'results/E02/analysis/top10_companion')
    parser.add_argument('--analysis-output', type=Path, default=ROOT/'results/E02/analysis')
    parser.add_argument('--max-new-cells', type=int, default=260)
    parser.add_argument('--require-complete', action='store_true')
    parser.add_argument('--no-refresh-analysis', action='store_true')
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    raise SystemExit(build(args) if args.phase == 'companion' else finalize(args))


if __name__ == '__main__':
    main()
