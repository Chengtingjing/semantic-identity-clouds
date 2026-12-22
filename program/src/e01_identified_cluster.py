"""Incremental identity-bound E01 reanalysis; immutable legacy analysis is separate.

All three retained checkpoint outcomes stay within each user cluster. Fresh
exports retain the original receipt collision protocol. Their explicit identity
does not retrospectively authenticate unidentified historical vectors.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '3')
os.environ.setdefault('OMP_NUM_THREADS', '3')
os.environ.setdefault('MKL_NUM_THREADS', '3')
import numpy as np
from common import ROOT, RPG_REPO, SEEDS, sha256, write_json, utc
from e01_cluster import (CATEGORIES, POLICIES, METRICS, CONTRASTS, FAMILY_SIZE,
                         ALPHA, DIRECTIONAL_EPSILON, bootstrap, classify)

METHODS = ['static', *POLICIES]
OUT = ROOT/'results/E01/identified_analysis'
INPUT = ROOT/'results/E01/identified_vectors'

def record(path, kind):
    path = Path(path)
    return dict(path=str(path.resolve()), kind=kind, bytes=path.stat().st_size,
                sha256=sha256(path))

def digest(value):
    import hashlib
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def read_category(slug, category):
    processed = RPG_REPO/'cache/AmazonReviews2014'/category/'processed'
    seq_path = processed/'all_item_seqs.json'; mapping_path = processed/'id_mapping.json'
    sequences = json.loads(seq_path.read_text(encoding='utf-8'))
    mapping = json.loads(mapping_path.read_text(encoding='utf-8'))
    users = np.asarray(list(sequences))
    targets = np.asarray([mapping['item2id'][sequences[u][-1]] for u in users], dtype=np.int64)
    return dict(slug=slug, category=category, users=users, targets=targets,
                sequence_sha=sha256(seq_path), mapping_sha=sha256(mapping_path),
                n_items=len(mapping['id2item']), paths=[seq_path, mapping_path])

def load_cell(info, seed, method, hash_cache):
    name = f"official_vectors_{info['slug']}_seed{seed}_{method}"
    path = INPUT/(name+'.npz'); meta_path = path.with_suffix('.json')
    if not path.exists() or not meta_path.exists():
        return None, dict(category=info['category'], seed=seed, method=method,
                          status='MISSING_NPZ_OR_COMMITTED_JSON')
    meta = json.loads(meta_path.read_text(encoding='utf-8')); identity = meta['identity']
    checks = {}
    checks['npz_sha256'] = meta['npz_sha256'] == sha256(path)
    checks['experiment_and_protocol'] = identity.get('experiment') == 'E01' and identity.get('protocol') == 'legacy receipt statistic estimand'
    checks['seed_category_method'] = identity.get('seed') == seed and identity.get('training_seed') == seed and identity.get('category') == info['category'] and identity.get('method') == method
    checks['fixed_evaluation_rng'] = identity.get('evaluation_rng_seed') == 2024
    checks['legacy_collision_estimand_preserved'] = identity.get('legacy_collisions_preserved_for_reproduction') is True
    checks['split_mapping_binding'] = identity.get('split_sha256') == info['sequence_sha'] and identity.get('mapping_sha256') == info['mapping_sha']
    sources = {
        'checkpoint_sha256': Path(identity['checkpoint']),
        'quantizer_sha256': info['paths'][0].parent/f"text-embedding-3-large_OPQ{identity['native_budget']['digits']},IVF1,PQ{identity['native_budget']['digits']}x8.sem_ids",
        'scorer_source_sha256': RPG_REPO/'genrec/models/RPG/model.py',
        'audit_source_sha256': Path(__file__).with_name('rpg_audit.py'),
        'receipt_source_sha256': RPG_REPO/'genrec/models/RPG/tokenizer.py',
    }
    for key, source in sources.items():
        token = str(source)
        if token not in hash_cache:
            hash_cache[token] = sha256(source) if source.exists() else None
        checks[key] = identity.get(key) == hash_cache[token] and hash_cache[token] is not None
    with np.load(path, allow_pickle=False) as z:
        checks['required_fields'] = all(k in z for k in ['user_id', 'target_id', 'predictions', *METRICS])
        if not checks['required_fields']:
            raise ValueError(f'{path}: required explicit identities or predictions absent')
        users = np.asarray(z['user_id']).astype(str)
        checks['one_unique_row_per_user'] = users.ndim == 1 and len(users) == len(info['users']) and len(np.unique(users)) == len(users)
        index = {u: i for i, u in enumerate(users)}
        checks['same_observed_user_set'] = set(index) == set(info['users'].astype(str))
        if not checks['one_unique_row_per_user'] or not checks['same_observed_user_set']:
            raise ValueError(f'{path}: explicit user set differs from split')
        order = np.asarray([index[str(u)] for u in info['users']], dtype=np.int64)
        targets = np.asarray(z['target_id'])[order]; preds = np.asarray(z['predictions'])[order]
        checks['explicit_targets_match_split'] = np.array_equal(targets, info['targets'])
        checks['legal_distinct_top10'] = preds.shape == (len(users), 10) and np.issubdtype(preds.dtype, np.integer) and bool(np.all((preds > 0) & (preds < info['n_items']))) and bool(np.all(np.diff(np.sort(preds, axis=1), axis=1) != 0))
        metrics = {k: np.asarray(z[k], dtype=np.float64)[order] for k in METRICS}
        hit = preds == targets[:, None]
        derived = {'ndcg@10': (hit/np.log2(np.arange(1, 11)+1)).sum(1), 'recall@10': hit.any(1).astype(float)}
        for key in METRICS:
            values = metrics[key]
            checks[f'{key}_bounded'] = values.shape == (len(users),) and bool(np.all(np.isfinite(values)) and np.all((values >= 0) & (values <= 1)))
            checks[f'{key}_recomputed'] = bool(np.allclose(values, derived[key], atol=1e-12, rtol=0))
            checks[f'{key}_summary'] = abs(float(values.mean())-meta['summary'][key]) < 1e-12
    evidence = dict(category=info['category'], seed=seed, method=method,
                    status='VERIFIED' if all(checks.values()) else 'FAILED', checks=checks,
                    npz=record(path, 'fresh_identified_vectors'), metadata=record(meta_path, 'fresh_identity_receipt'),
                    identity=identity, canonical_user_order='current split sequence dict keys; observed IDs explicitly aligned')
    if not all(checks.values()):
        raise ValueError(f"{path}: failed checks {[k for k, v in checks.items() if not v]}")
    return dict(metrics=metrics, metadata=meta, evidence=evidence), evidence

def historical_difference(info, seed, method, fresh):
    """Historical order only supports provisional metric comparison, never identity proof."""
    path = ROOT/'results/E01/cluster_bootstrap.json'
    old_npz = ROOT/'results/legacy_vectors'/f"official_vectors_{info['slug']}_seed{seed}_{method}.npz"
    if not old_npz.exists():
        return dict(status='HISTORICAL_VECTOR_MISSING')
    diff = {}
    with np.load(old_npz, allow_pickle=False) as z:
        for metric in METRICS:
            old = np.asarray(z[metric], dtype=np.float64); new = fresh['metrics'][metric]
            diff[metric] = dict(historical_mean=float(old.mean()), fresh_mean=float(new.mean()),
                mean_change=float(new.mean()-old.mean()), historical_rows=len(old), fresh_rows=len(new),
                source_reconstructed_row_max_abs_difference=float(np.max(np.abs(new-old))) if old.shape == new.shape else None,
                source_reconstructed_row_changed_count=int(np.sum(np.abs(new-old)>1e-12)) if old.shape == new.shape else None)
            if old.shape==new.shape and metric=='ndcg@10':
                reference=np.r_[0.,1/np.log2(np.arange(1,11)+1)]
                historical_rank=np.abs(old[:,None]-reference).argmin(1)
                fresh_rank=np.abs(new[:,None]-reference).argmin(1)
                valid_encoding=bool(np.all(np.abs(old-reference[historical_rank])<1e-6))
                diff[metric]['historical_values_valid_rank_discount_encoding']=valid_encoding
                diff[metric]['source_reconstructed_rank_disagreement_count']=int((historical_rank!=fresh_rank).sum()) if valid_encoding else None
                diff[metric]['metric_encoding_tolerance']=1e-6
    return dict(status='HISTORICAL_ALIGNMENT_PROVISIONAL', historical_file=record(old_npz, 'historical_unidentified_vectors'),
        identity_caveat='Fresh IDs authenticate this new export only; historical rowwise comparison remains source-reconstructed.', metrics=diff)

def compute_row(info, metric, left, right, loaded, args, number):
    cells = [loaded[(p, s)] for p in (left, right) for s in SEEDS]
    signature = digest(dict(inputs=[c['evidence']['npz']['sha256'] for c in cells],
        source=sha256(__file__), bootstrap_source=sha256(Path(__file__).with_name('e01_cluster.py')),
        samples=args.bootstrap_samples, rng=args.bootstrap_rng_seed+number*2, family=FAMILY_SIZE))
    cache_path = OUT/'contrast_cache'/f'{info["slug"]}_{metric.replace("@", "_")}_{left}_{right}.json'
    if cache_path.exists():
        old = json.loads(cache_path.read_text(encoding='utf-8'))
        if old.get('signature') == signature:
            return old['row']
    a = np.stack([loaded[(left, s)]['metrics'][metric] for s in SEEDS])
    b = np.stack([loaded[(right, s)]['metrics'][metric] for s in SEEDS])
    paired = a-b
    cluster = bootstrap(paired.mean(0), args.bootstrap_samples, args.bootstrap_rng_seed+number*2, args.batch_size)
    concat = bootstrap(paired.reshape(-1), args.bootstrap_samples, args.bootstrap_rng_seed+number*2+1, args.batch_size)
    sd = paired.mean(1)
    row = dict(category=info['category'], category_slug=info['slug'], metric=metric, left=left, right=right,
        training_seeds=list(SEEDS), n_users=a.shape[1], n_seed_user_rows=int(paired.size),
        left_seed_means=a.mean(1).tolist(), right_seed_means=b.mean(1).tolist(),
        left_seed_mean=float(a.mean()), right_seed_mean=float(b.mean()),
        left_seed_sample_sd=float(a.mean(1).std(ddof=1)), right_seed_sample_sd=float(b.mean(1).std(ddof=1)),
        seed_deltas=sd.tolist(), seed_delta_sample_sd=float(sd.std(ddof=1)),
        positive_seed_count=int((sd>DIRECTIONAL_EPSILON).sum()), negative_seed_count=int((sd<-DIRECTIONAL_EPSILON).sum()),
        cluster=cluster, concat=concat, claim95=classify(cluster['ci95'], cluster['mean']),
        claim_family=classify(cluster['bonferroni_ci'], cluster['mean']),
        concat_claim95=classify(concat['ci95'], concat['mean']), alignment_status='EXPLICIT_FRESH_IDENTITIES_VERIFIED',
        dependency_signature=signature)
    write_json(cache_path, dict(signature=signature, row=row))
    return row

def ladder(rows):
    result = []
    for slug, category in CATEGORIES.items():
        for metric in METRICS:
            group = [r for r in rows if r['category_slug'] == slug and r['metric'] == metric]
            if len(group) != len(CONTRASTS):
                continue
            static = next(r for r in group if r['left']=='transition_1d' and r['right']=='static')
            nulls = [r for r in group if r['left']=='transition_1d' and r['right']!='static']
            entry = dict(category=category, metric=metric)
            for label, key in [('95', 'ci95'), ('family', 'bonferroni_ci')]:
                s = static['cluster'][key][0] > 0; n = all(r['cluster'][key][0] > 0 for r in nulls)
                entry['separated_above_all_nulls_'+label] = n
                entry['ladder_'+label] = ('L2_policy_residual_separated' if s and n else 'L1_above_static_not_all_nulls' if s else 'L0_directional_only' if static['cluster']['mean']>DIRECTIONAL_EPSILON else 'L0_no_positive_static_evidence')
            result.append(entry)
    return result

def invalidate_completion():
    marker=OUT/'complete.json'
    if marker.exists():
        # Keep a recoverable record, but existence must not satisfy a new run
        # that later fails or reports partial coverage.
        marker.replace(OUT/f'complete.superseded.{time.time_ns()}.json')

def commit_completion(verify):
    if not (verify.get('accepted') and verify.get('complete')):
        raise ValueError('Only complete accepted E01 evidence can commit a marker')
    write_json(OUT/'complete.json',{**verify,
        'verification_sha256':sha256(OUT/'verification.json'),
        'analysis_manifest_sha256':sha256(OUT/'hash_manifest.json'),
        'cluster_bootstrap_sha256':sha256(OUT/'cluster_bootstrap.json')})

def main():
    invalidate_completion()
    parser = argparse.ArgumentParser()
    parser.add_argument('--bootstrap-samples', type=int, default=100000)
    parser.add_argument('--bootstrap-rng-seed', type=int, default=20261001)
    parser.add_argument('--batch-size', type=int, default=1024)
    args = parser.parse_args()
    if args.bootstrap_samples < 100000:
        parser.error('Use at least 100,000 statistical bootstrap draws; these are not model seeds.')
    start=time.perf_counter(); OUT.mkdir(parents=True, exist_ok=True)
    cells=[]; missing=[]; errors=[]; rows=[]; pending=[]; historical=[]; descriptive=[]; manifest=[]
    hash_cache={}; all_loaded={}
    old_path=ROOT/'results/E01/cluster_bootstrap.json'
    old_payload=json.loads(old_path.read_text(encoding='utf-8')) if old_path.exists() else {'rows':[]}
    old_rows={(r['category_slug'],r['metric'],r['left'],r['right']):r for r in old_payload['rows']}
    for slug, category in CATEGORIES.items():
        info=read_category(slug,category); loaded={}
        manifest += [record(p,'current_split_mapping') for p in info['paths']]
        for seed in SEEDS:
            for method in METHODS:
                try:
                    cell, evidence=load_cell(info,seed,method,hash_cache)
                    if cell is None:
                        missing.append(evidence);continue
                    loaded[(method,seed)]=cell;cells.append(evidence)
                    manifest += [evidence['npz'], evidence['metadata']]
                    historical.append(dict(category=category, seed=seed, method=method,
                        comparison=historical_difference(info,seed,method,cell)))
                except Exception as exc:
                    errors.append(dict(category=category,seed=seed,method=method,error=f'{type(exc).__name__}: {exc}'))
        all_loaded[slug]=loaded
        for mi,metric in enumerate(METRICS):
            for ci,(left,right) in enumerate(CONTRASTS):
                available=[s for s in SEEDS if (left,s) in loaded and (right,s) in loaded]
                if len(available)<3:
                    pending.append(dict(category=category,metric=metric,left=left,right=right,available_seeds=available,
                        missing_seeds=[s for s in SEEDS if s not in available]))
                    if available:
                        descriptive.append(dict(category=category,metric=metric,left=left,right=right,
                            available_seeds=available,seed_deltas=[float((loaded[(left,s)]['metrics'][metric]-loaded[(right,s)]['metrics'][metric]).mean()) for s in available],
                            status='PARTIAL_DESCRIPTIVE_ONLY_NOT_THREE_SEED_INFERENCE'))
                    continue
                number=list(CATEGORIES).index(slug)*len(METRICS)*len(CONTRASTS)+mi*len(CONTRASTS)+ci
                row=compute_row(info,metric,left,right,loaded,args,number)
                old=old_rows.get((slug,metric,left,right))
                if old:
                    row['historical_provisional_comparison'] = dict(
                        historical_mean=old['cluster']['mean'], fresh_mean=row['cluster']['mean'],
                        mean_change=row['cluster']['mean']-old['cluster']['mean'],
                        historical_ci95=old['cluster']['ci95'], fresh_ci95=row['cluster']['ci95'],
                        historical_family_ci=old['cluster']['bonferroni_ci'],fresh_family_ci=row['cluster']['bonferroni_ci'],
                        historical_claim95=old['claim95'], fresh_claim95=row['claim95'],
                        historical_identity_remains='PROVISIONAL_SOURCE_RECONSTRUCTED')
                rows.append(row)
                print(json.dumps(dict(event='identified_contrast_complete',complete=len(rows),total=FAMILY_SIZE,
                    percent=round(100*len(rows)/FAMILY_SIZE,3),category=category,metric=metric,contrast=[left,right]),ensure_ascii=False),flush=True)
    variance_ok=all(r['cluster']['bootstrap_sd_over_analytical_se'] is None or abs(r['cluster']['bootstrap_sd_over_analytical_se']-1)<.03 for r in rows)
    mean_ok=all(abs(r['cluster']['mean']-r['concat']['mean'])<1e-12 for r in rows)
    complete=len(cells)==60 and len(rows)==FAMILY_SIZE and not missing and not errors
    accepted=complete and variance_ok and mean_ok
    limits=[
        'Fresh identified exports do not retrospectively prove historical unidentified NPZ identities.',
        'Legacy receipt collision/slot behavior is preserved for reproduction; corrected controls are E02.',
        'User-cluster intervals condition on all three retained checkpoints; training-seed population uncertainty is not estimated.',
        'Percentile bootstrap and Bonferroni family coverage are approximate with finite Monte Carlo error.',
        'Partial cells are descriptive and cannot satisfy three-seed acceptance or select stopping by result sign.',
    ]
    payload=dict(experiment='E01',analysis='fresh_identified_three_seed_user_cluster',created_utc=utc(),
        complete=complete,accepted=accepted,verified_cells=len(cells),total_cells=60,formal_comparisons=len(rows),total_comparisons=FAMILY_SIZE,
        training_seeds=list(SEEDS),new_training_runs=0,bootstrap_unit='user retaining all three checkpoint outcomes',
        family=dict(size=FAMILY_SIZE,alpha=ALPHA,contrasts=CONTRASTS,metrics=METRICS),
        rows=rows,claim_ladder=ladder(rows),claim_counts95=dict(Counter(r['claim95'] for r in rows)),
        claim_counts_family=dict(Counter(r['claim_family'] for r in rows)),
        missing_cells=missing,failed_cells=errors,pending_comparisons=pending,partial_descriptive=descriptive,
        fresh_vs_historical=historical,limits=limits,duration_seconds=time.perf_counter()-start)
    verify=dict(experiment='E01',complete=complete,accepted=accepted,
        status='IDENTIFIED_REANALYSIS_ACCEPTED' if accepted else 'IDENTIFIED_REANALYSIS_PARTIAL_OR_FAILED',
        checks=dict(all_60_explicit_identity_cells=len(cells)==60,all_56_three_seed_comparisons=len(rows)==FAMILY_SIZE,
            no_missing_or_failed_cells=not missing and not errors,bootstrap_variance_within_three_percent=variance_ok,
            cluster_concat_means_agree=mean_ok,all_three_retained_seeds_used_for_each_formal_comparison=True,
            historical_outputs_not_overwritten=True),cells=cells,limits=limits)
    write_json(OUT/'cluster_bootstrap.json',payload);write_json(OUT/'verification.json',verify)
    lines=['# E01 Audit Summary','',
        f' {len(cells)}/60 seed {len(rows)}/56 {accepted} ',
        ' user_id target_id / /checkpoint ','',
        '| | | | seed | 95% CI | 56 CI | |',
        '|---|---|---|---:|---|---|---|']
    for r in rows:
        lines.append(f"| {r['category']} | {r['metric']} | {r['left']} − {r['right']} | {r['cluster']['mean']:+.7f} | {r['cluster']['ci95']} | {r['cluster']['bonferroni_ci']} | {r['claim_family']} |")
    lines+=['',' seed JSON seed seed ','']
    for limit in limits:lines.append('- '+limit)
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    manifest+=[record(__file__,'analysis_source'),record(Path(__file__).with_name('e01_cluster.py'),'bootstrap_source')]
    if old_path.exists():manifest.append(record(old_path,'immutable_historical_analysis'))
    manifest += [record(OUT/p,'identified_analysis_output') for p in ['cluster_bootstrap.json','verification.json','RESULTS.md']]
    write_json(OUT/'hash_manifest.json',dict(created_utc=utc(),files=manifest))
    if accepted:commit_completion(verify)
    print(json.dumps(dict(complete=complete,accepted=accepted,cells=len(cells),comparisons=len(rows),missing=len(missing),errors=len(errors))),flush=True)

if __name__=='__main__':main()
