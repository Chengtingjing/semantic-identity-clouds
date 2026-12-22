"""Independent complete raw/structure and paired-statistics acceptance for E09/E16."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False); parser.add_argument('--cpu-threads', type=int, default=1)
    prelim, _ = parser.parse_known_args()
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = str(max(1, prelim.cpu_threads))
import numpy as np
from common import ROOT, CATEGORIES, SEEDS, sha256, write_json, utc
from e05_e07_summary import load_cell, memo_hash, brief
from e09_e16_structure import RECIPES, PROTOTYPES, verify_category, ensure

METRICS = ('ndcg@10', 'recall@10')
FAMILY = {'E09': 288, 'E16': 224}
STAT_TOTAL = {'E09': 544, 'E16': 480}
RUNNERS = {'E09': 'e09_construction_factors.py', 'E16': 'e16_design_prototypes.py'}


def tags(experiment):
    return [f'm{m}_{div}_{source}' for m, div, source in RECIPES] if experiment == 'E09' else [row[0] for row in PROTOTYPES]


def expected_cells(experiment):
    return ['static_base_full'] + [f'{tag}_{role}_{path}' for tag in tags(experiment)
                                  for role in ('signal', 'null') for path in ('full', 'score_only')]


def source_contract(experiment):
    sources = [RUNNERS[experiment], 'e09_e16_summary.py', 'e09_e16_structure.py', 'e05_e07_summary.py',
               'e08_paths.py', 'evidence.py', 'coordinate_builders.py', 'explicit_donor_controls.py',
               'e05_matched_controls.py', 'common.py', 'rpg_audit.py']
    return dict(experiment=experiment, primary_family_size=FAMILY[experiment], total_statistics=STAT_TOTAL[experiment],
                maximum_model_seed_looks=3, nominal_bootstrap_samples=10000,
                formal_inference='bounded independent user means; Hoeffding union over every primary contrast and all 3 seed looks',
                source_sha256={name: memo_hash(ROOT / 'program/src' / name) for name in sources})


def check_source_identity(experiment, cell):
    identity = cell['meta']['identity']
    if experiment == 'E09':
        expected = dict(runner_sha256=RUNNERS[experiment], evidence_sha256='evidence.py',
                        coordinate_helpers_sha256='coordinate_builders.py', geometry_checker_sha256='explicit_donor_controls.py')
    else:
        expected = dict(source_sha256=RUNNERS[experiment], control_builder_sha256='explicit_donor_controls.py',
                        frozen_balance_helpers_sha256='e05_matched_controls.py', coordinate_helpers_sha256='coordinate_builders.py')
    for key, file in expected.items():
        ensure(identity[key] == memo_hash(ROOT / 'program/src' / file), 'Frozen result source mismatch: ' + key)
    ensure(identity['temperature'] == .07, 'Native scorer temperature changed')


def check_design(experiment):
    design = json.loads((ROOT / 'results' / experiment / 'design.json').read_text(encoding='utf-8'))
    ensure(design['ready'] and design['total_cells'] == len(CATEGORIES) * len(expected_cells(experiment)), 'Producer design incomplete')
    pairs = dict(source_sha256=RUNNERS[experiment], coordinate_helpers_sha256='coordinate_builders.py')
    pairs.update(dict(geometry_checker_sha256='explicit_donor_controls.py', evidence_sha256='evidence.py') if experiment == 'E09'
                 else dict(explicit_control_sha256='explicit_donor_controls.py', frozen_balance_helpers_sha256='e05_matched_controls.py'))
    for key, file in pairs.items():
        ensure(design[key] == memo_hash(ROOT / 'program/src' / file), 'Producer design hash mismatch: ' + key)


def query_identity(a, category, vectors):
    from common import RPG_REPO
    folder = RPG_REPO / 'cache/AmazonReviews2014' / category / 'processed'
    mapping = json.loads((folder / 'id_mapping.json').read_text(encoding='utf-8'))
    sequences = json.loads((folder / 'all_item_seqs.json').read_text(encoding='utf-8'))
    users = np.asarray(list(sequences)); targets = np.asarray([mapping['item2id'][seq[-1]] for seq in sequences.values()])
    ensure(np.array_equal(users, vectors['user_id']) and np.array_equal(targets, vectors['target_id']),
           'Saved test queries do not cover the original split in original order')


def classify(bounds):
    if bounds is None: return 'not_estimable'
    return 'positive_separated' if bounds[0] > 0 else 'negative_separated' if bounds[1] < 0 else 'not_separated'


def infer(diff, users, label, family, primary, symmetric_bound, samples=10000):
    if not len(diff):
        return dict(status='empty_group_not_estimable', queries=0, users=0, mean=None, event_weighted_mean=None,
                    nominal95=None, formal_all_3_looks_ci=None, nominal_claim='not_estimable', formal_claim='not_estimable',
                    primary=primary, symmetric_user_bound=symmetric_bound, bootstrap_samples=0)
    ensure(np.isfinite(diff).all() and np.max(np.abs(diff)) <= symmetric_bound + 1e-12, 'Contrast boundedness')
    _, inv = np.unique(users, return_inverse=True); counts = np.bincount(inv)
    values = np.bincount(inv, weights=diff) / counts
    levels, frequencies = np.unique(values, return_counts=True)
    technical_seed = int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], 'little')
    if len(levels) == 1:
        interval = [float(levels[0]), float(levels[0])]; executed = 0
    else:
        rng = np.random.default_rng(technical_seed); distribution = np.empty(samples)
        batch = max(1, min(256, 1000000 // len(levels)))
        for start in range(0, samples, batch):
            stop = min(start + batch, samples)
            draw = rng.multinomial(len(values), frequencies / len(values), size=stop - start)
            distribution[start:stop] = draw @ levels / len(values)
        interval = np.quantile(distribution, [.025, .975]).tolist(); executed = samples
    mean = float(values.mean())
    radius = 2 * symmetric_bound * math.sqrt(math.log(2 * family * 3 / .05) / (2 * len(values)))
    formal = [max(-symmetric_bound, mean - radius), min(symmetric_bound, mean + radius)] if primary else None
    return dict(status='measured', queries=len(diff), users=len(values), mean=mean, event_weighted_mean=float(diff.mean()),
                nominal95=interval, formal_all_3_looks_ci=formal, nominal_claim=classify(interval),
                formal_claim=classify(formal) if primary else 'exploratory', primary=primary,
                symmetric_user_bound=symmetric_bound, formal_family_size=family if primary else None,
                maximum_model_seed_looks=3, formal_interval='Hoeffding simultaneous bound, independent user clusters',
                bootstrap_samples_requested=samples, bootstrap_samples=executed, technical_resampling_seed=technical_seed,
                uncertainty='conditional on this frozen checkpoint; does not quantify training-seed uncertainty')


def contrast_specs(experiment):
    specs = []
    def add(factor, kind, coefficients, primary, path, group='all'):
        specs.append(dict(factor=factor, kind=kind, coefficients=coefficients, primary=primary, path=path, group=group))
    for tag in tags(experiment):
        for path in ('full', 'score_only'):
            signal = f'{tag}_signal_{path}'; null = f'{tag}_null_{path}'
            for group in ('all',) if experiment == 'E09' else ('all', 'train_pop_tail'):
                add(tag, 'matched_residual', {signal: 1, null: -1}, True, path, group)
                add(tag, 'signal_static_gain', {signal: 1, 'static_base_full': -1}, False, path, group)
                add(tag, 'null_static_gain', {null: 1, 'static_base_full': -1}, False, path, group)
    def residual(tag, path, weight=1):
        return {f'{tag}_signal_{path}': weight, f'{tag}_null_{path}': -weight}
    if experiment == 'E09':
        for maximum in (2, 4):
            for path in ('full', 'score_only'):
                for diversity in ('low', 'high'):
                    add(f'm{maximum}_{diversity}', 'associated_minus_permuted_residual',
                        {**residual(f'm{maximum}_{diversity}_associated', path),
                         **residual(f'm{maximum}_{diversity}_permuted', path, -1)}, True, path)
                for source in ('associated', 'permuted'):
                    add(f'm{maximum}_{source}', 'high_minus_low_residual',
                        {**residual(f'm{maximum}_high_{source}', path),
                         **residual(f'm{maximum}_low_{source}', path, -1)}, True, path)
                add(f'm{maximum}', 'source_by_diversity_residual_interaction',
                    {**residual(f'm{maximum}_high_associated', path), **residual(f'm{maximum}_high_permuted', path, -1),
                     **residual(f'm{maximum}_low_associated', path, -1), **residual(f'm{maximum}_low_permuted', path)}, True, path)
    else:
        for tag in ('reuse_cap2', 'reuse_cap10', 'diversity4'):
            for path in ('full', 'score_only'):
                for group in ('all', 'train_pop_tail'):
                    add(tag, 'own_null_residual_minus_receipt_own_null_residual',
                        {**residual(tag, path), **residual('receipt', path, -1)}, True, path, group)
    ensure(len(specs) * len(CATEGORIES) * len(METRICS) == STAT_TOTAL[experiment], 'Statistical matrix count')
    ensure(sum(spec['primary'] for spec in specs) * len(CATEGORIES) * len(METRICS) == FAMILY[experiment], 'Primary family count')
    return specs


def summarize(experiment, seed=2024, cpu_threads=1):
    output = ROOT / 'results' / experiment / 'independent' / f'seed{seed}'; output.mkdir(parents=True, exist_ok=True)
    check_design(experiment); contract = source_contract(experiment); cp = output / 'source_contract.json'
    if cp.exists(): ensure(json.loads(cp.read_text(encoding='utf-8')) == contract, 'Independent source contract changed')
    else: write_json(cp, contract)
    loaded = {}; rows = []; missing = []; total = len(CATEGORIES) * len(expected_cells(experiment))
    for category in CATEGORIES:
        folder = ROOT / 'results' / experiment / f'seed{seed}' / category; loaded[category] = {}
        for name in expected_cells(experiment):
            cell = load_cell(folder, name, experiment, category, seed)
            if cell is None:
                missing.append(category + '/' + name); continue
            check_source_identity(experiment, cell); loaded[category][name] = cell
            rows.append(dict(category=category, cell=name, raw_sha256=cell['meta']['npz_sha256'],
                             raw_prediction_and_metric_recomputation_passed=True, **cell['meta']['summary']))
    verification = dict(experiment=experiment, seed=seed, status='pending' if missing else 'raw_complete_pending_full_checks',
                        accepted=False, full_matrix_complete=not missing, raw_completed=len(rows), raw_total=total,
                        raw_percent=round(100 * len(rows) / total, 3), missing_cells=missing,
                        independent_source_sha256=sha256(__file__), source_contract_sha256=sha256(cp),
                        updated_utc=utc(), no_gpu_started=True)
    write_json(output / 'matrix.json', dict(rows=rows)); write_json(output / 'verification.json', verification)
    write_json(output / 'progress.json', dict(phase='raw_matrix', completed=len(rows), total=total,
                                              percent=verification['raw_percent'], updated_utc=utc()))
    if missing:
        (output / 'results.md').write_text(f'# {experiment} \n\n cell {len(rows)}/{total} pending \n', encoding='utf-8')
        brief(verification); return verification
    structural = {}; contrasts = []; primary_count = 0
    specs = contrast_specs(experiment)
    for category, cells in loaded.items():
        a, structure = verify_category(experiment, category, seed, cells, cpu_threads); structural[category] = structure
        write_json(output / 'structure' / (category + '.json'), structure)
        base = cells['static_base_full']['vectors']; query_identity(a, category, base)
        selections = dict(all=np.ones(len(base['user_id']), bool),
                          train_pop_tail=a.pop[base['target_id']] <= np.quantile(a.pop[1:], .5))
        for spec in specs:
            selected = selections[spec['group']]
            for metric in METRICS:
                label = category + '|' + spec['factor'] + '|' + spec['kind'] + '|' + spec['path'] + '|' + spec['group'] + '|' + metric
                name = label.replace('|', '_').replace('@', '')
                identity = dict(source_contract_sha256=sha256(cp), category=category, seed=seed, metric=metric, **spec,
                                raw_sha256={key: cells[key]['meta']['npz_sha256'] for key in spec['coefficients']},
                                selection_sha256=hashlib.sha256(selected.tobytes()).hexdigest())
                raw_difference = sum(weight * cells[name]['vectors'][metric] for name, weight in spec['coefficients'].items())[selected]
                user_ids = base['user_id'][selected]; target_ids = base['target_id'][selected]
                path = output / 'contrasts' / (name + '.json'); rp = path.with_suffix('.npz')
                if path.exists() and rp.exists():
                    previous = json.loads(path.read_text(encoding='utf-8'))
                    ensure(previous['identity'] == identity and memo_hash(rp) == previous['raw_sha256'], 'Existing contrast identity/hash mismatch')
                    with np.load(rp, allow_pickle=False) as old:
                        ensure(np.array_equal(old['difference'], raw_difference) and np.array_equal(old['user_id'], user_ids) and
                               np.array_equal(old['target_id'], target_ids), 'Existing contrast raw query/difference mismatch')
                    result = previous['result']
                else:
                    bound = sum(abs(weight) for weight in spec['coefficients'].values()) / 2
                    result = {**dict(category=category, metric=metric),
                              **{k: v for k, v in spec.items() if k != 'coefficients'},
                              **infer(raw_difference, user_ids, experiment + '|' + str(seed) + '|' + label,
                                      FAMILY[experiment], spec['primary'], bound)}
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(rp, user_id=user_ids, target_id=target_ids, difference=raw_difference)
                    write_json(path, dict(identity=identity, result=result, raw_sha256=sha256(rp)))
                contrasts.append(result); primary_count += int(spec['primary'])
                write_json(output / 'progress.json', dict(phase='paired_statistics', completed=len(contrasts), total=STAT_TOTAL[experiment],
                                                          percent=round(100 * len(contrasts) / STAT_TOTAL[experiment], 3),
                                                          raw_completed=total, raw_total=total, updated_utc=utc()))
    ensure(len(contrasts) == STAT_TOTAL[experiment] and primary_count == FAMILY[experiment], 'Final complete statistical coverage')
    import torch
    ensure(not torch.cuda.is_initialized(), 'Independent CPU summary initialized CUDA')
    verification.update(dict(status='accepted_with_scope', accepted=True, full_construction_source_checks_pass=True,
                             all_contrasts_complete=True, contrasts_complete=len(contrasts), contrasts_total=STAT_TOTAL[experiment],
                             primary_family_size=primary_count, maximum_model_seed_looks=3, random_seeds_used=[seed],
                             positive_performance_required=False, all_signs_retained=True, continuous_smd_preserved=True,
                             structural_checks=structural, empty_statistical_groups=sum(r['status'] != 'measured' for r in contrasts),
                             scope='full factorial/prototype construction sensitivity with measured content/geometry proxies',
                             source_runner_sha256=sha256(ROOT / 'program/src' / RUNNERS[experiment]), updated_utc=utc()))
    write_json(output / 'contrasts.json', dict(contrasts=contrasts)); write_json(output / 'verification.json', verification)
    lines = [f'# {experiment} ', '', f' cell {total}/{total} {len(contrasts)} seed={seed} ',
             ' / masks token SMD ',
             f' {primary_count} Hoeffding 3 seed look 95% bootstrap checkpoint ',
             'E09 PCA ' if experiment == 'E09' else
             'E16 null / cap ', '',
             '| | | | / | | | 95%CI | 3 look CI | |',
             '|---|---|---|---|---|---:|---|---|---|']
    fmt = lambda ci: 'N/A' if ci is None else f'[{ci[0]:.7f}, {ci[1]:.7f}]'
    for r in contrasts:
        mean = 'N/A' if r['mean'] is None else f"{r['mean']:.7f}"
        lines.append(f"| {r['category']} | {r['factor']} | {r['kind']} | {r['path']}/{r['group']} | {r['metric']} | {mean} | {fmt(r['nominal95'])} | {fmt(r['formal_all_3_looks_ci'])} | {r['formal_claim']} |")
    (output / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    brief(verification); return verification


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--experiment', choices=('E09', 'E16'), required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, default=2024); parser.add_argument('--cpu-threads', type=int, default=1)
    args = parser.parse_args()
    if args.cpu_threads < 1: parser.error('Positive CPU threads required')
    try: summarize(args.experiment, args.seed, args.cpu_threads)
    except Exception as error:
        write_json(ROOT / 'results' / args.experiment / 'independent' / f'seed{args.seed}' / 'verification.json',
                   dict(experiment=args.experiment, seed=args.seed, status='failed_independent_check', accepted=False,
                        error=repr(error), updated_utc=utc(), no_gpu_started=True))
        raise
