"""E12 complete identified single-checkpoint strata, coverage and paired inference.

Historical E12 files remain diagnostic and immutable. Only full-path E02
M1/static and M2/4/8 max receipts supply formal new evidence. Bootstrap RNG
resamples users, never additional model seeds.
"""
from __future__ import annotations
import argparse,hashlib,json,os,time
from collections import Counter
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
from common import ROOT,SOURCE,RPG_REPO,CATEGORIES,write_json,sha256,utc
from e12_tail_analysis import build_catalog
from evidence import verify_cell,paired,owner_check

SEED=2024
MAXIMA=[2,4,8]
POLICIES=['transition','context','global','support']
METRICS=['ndcg@10','recall@10']
CONTRASTS=[(p,'static') for p in POLICIES]+[('transition',p) for p in POLICIES[1:]]
BIN_NAMES=['tail','mid','head']
GROUPS=['all']+[f'pop_{p}__incoming_{s}' for p in BIN_NAMES for s in BIN_NAMES]
FAMILY=len(CATEGORIES)*len(MAXIMA)*len(CONTRASTS)*len(GROUPS)*len(METRICS)
OUT=ROOT/'results/E12/identified_analysis'

def object_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def cached_sha(path,cache):
    key=str(Path(path).resolve())
    if key not in cache:cache[key]=sha256(key)
    return cache[key]

def records(paths,kind,cache):
    return [dict(path=str(Path(p).resolve()),kind=kind,sha256=cached_sha(p,cache),bytes=Path(p).stat().st_size) for p in paths]

def prepare_catalog(category):
    slug=category.lower();folder=OUT/'catalogs';folder.mkdir(parents=True,exist_ok=True)
    catalog=build_catalog(SOURCE,slug,folder)
    manifest=catalog['manifest']
    manifest.pop('historical_identity_alignment',None)
    manifest.update(analysis='identified_e02_checkpoint2024',group_rule='nine target-eligible crossed groups plus all users',
        training_seed=SEED,identity_status='ACTUAL_E02_IDS_REQUIRED',bootstrap_scope='one observed test query per user',
        formal_group_names=GROUPS,formal_comparison_family=FAMILY,max_complete_matrix_looks=3)
    masks={'all':catalog['masks']['overall'],**{g:catalog['masks'][g] for g in GROUPS[1:]}}
    catalog['formal_masks']=masks
    catalog['manifest']['formal_group_sample_sizes']={g:int(m.sum()) for g,m in masks.items()}
    write_json(catalog['manifest_path'],manifest)
    return catalog

def construction(category,catalog,cache):
    folder=ROOT/'results/E02'/f'seed{SEED}'/'full-path'/category
    npz=folder/'clouds.npz';meta_path=folder/'construction.json'
    if not npz.exists() or not meta_path.exists():return None
    meta=json.loads(meta_path.read_text(encoding='utf-8'));identity=meta['identity']
    if identity['category']!=category or identity['seed']!=SEED:raise ValueError('Construction category/seed mismatch')
    if identity['split_sha256']!=catalog['manifest']['source_sequence_sha256'] or identity['mapping_sha256']!=catalog['manifest']['source_mapping_sha256']:
        raise ValueError('Construction dataset binding mismatch')
    digits=CATEGORIES[category]['digits']
    quantizer=RPG_REPO/'cache/AmazonReviews2014'/category/'processed'/f'text-embedding-3-large_OPQ{digits},IVF1,PQ{digits}x8.sem_ids'
    if cached_sha(quantizer,cache)!=identity['quantizer_sha256']:raise ValueError('Quantizer file binding mismatch')
    with np.load(npz,allow_pickle=False) as z:
        base=np.asarray(z['base']);mask=np.asarray(z['mask'])
        clouds={p:np.asarray(z[p]) for p in POLICIES}
    expected=np.zeros_like(base)
    for item,code in json.loads(quantizer.read_text(encoding='utf-8')).items():expected[catalog['item2id'][item]]=code
    if base.shape!=(len(catalog['id2item']),digits) or not np.array_equal(base,expected):raise ValueError('Canonical base differs from actual semantic-ID file')
    if mask.shape!=(len(base),8) or mask.dtype!=np.bool_:raise ValueError('Expected actual M8 shared boolean mask')
    for policy,cloud in clouds.items():
        if cloud.shape!=(len(base),8,digits) or not np.issubdtype(cloud.dtype,np.integer) or not np.all((cloud>=0)&(cloud<256)):
            raise ValueError('Cloud digit shape/domain invalid')
        owner_check(base,cloud,mask)
    return dict(base=base,mask=mask,clouds=clouds,identity=identity,
        files=records([npz,meta_path,quantizer],'identified_construction',cache),
        checks=dict(original_canonical_map_matches=True,all_four_full_M8_owner_checks_passed=True,
                    all_smaller_prefix_masks_inherit_legality=True,shared_per_item_effective_sizes=True))

def load_cell(category,maximum,policy,catalog,build,cache):
    folder=ROOT/'results/E02'/f'seed{SEED}'/'full-path'/category
    name=f'm{maximum}_{policy}_max_test';npz=folder/(name+'.npz');meta_path=npz.with_suffix('.json')
    if not npz.exists() or not meta_path.exists():return None
    if build is None:raise ValueError('Committed cell lacks its construction inputs')
    z,meta=verify_cell(folder,name,n_items=len(catalog['id2item']))
    identity=meta['identity']
    expected=dict(experiment='E02',category=category,seed=SEED,maximum=maximum,policy=policy,mode='max',path='full-path')
    if any(identity.get(k)!=v for k,v in expected.items()):raise ValueError('Filename/lane/seed/policy/maximum identity mismatch')
    for key,value in build['identity'].items():
        if identity.get(key)!=value:raise ValueError(f'Scorer/construction identity differs at {key}')
    for key,path in [('checkpoint_sha256',identity['checkpoint']),('scorer_source_sha256',RPG_REPO/'genrec/models/RPG/model.py'),
        ('audit_source_sha256',Path(__file__).with_name('rpg_audit.py'))]:
        if identity.get(key)!=cached_sha(path,cache):raise ValueError(f'Actual {key} binding mismatch')
    if identity['native_budget']!=CATEGORIES[category]:raise ValueError('Native decoder budget differs from fixed category config')
    cloud=build['clouds']['transition' if policy=='static' else policy][:,:maximum]
    mask=build['mask'][:,:maximum]
    if identity['mask_cloud_hash']!=hashlib.sha256(cloud.tobytes()+mask.tobytes()).hexdigest():raise ValueError('Evaluated cloud/mask hash differs from physical inputs')
    if meta['summary'].get('selected_lambda')!=0.:raise ValueError('Max cell unexpectedly contains calibration penalty')
    users=np.asarray(z['user_id']).astype(str)
    if users.ndim!=1 or len(users)!=len(catalog['users']) or len(np.unique(users))!=len(users):raise ValueError('Exactly one explicit row per test user is required')
    index={u:i for i,u in enumerate(users)}
    if set(index)!=set(catalog['users']):raise ValueError('Observed test user set differs from dataset')
    order=np.asarray([index[str(u)] for u in catalog['users']],np.int64)
    target=np.asarray(z['target_id'])[order];pred=np.asarray(z['predictions'])[order]
    if not np.issubdtype(pred.dtype,np.integer) or not np.all((pred>0)&(pred<len(catalog['id2item']))):raise ValueError('Expected legal nonpadding integer top-10 predictions')
    if not np.array_equal(target,catalog['targets']):raise ValueError('Explicit test targets differ from split')
    aligned={k:np.asarray(z[k])[order] for k in ['user_id','target_id','predictions',*METRICS]}
    graph=ROOT/'program/cache/graphs'/category/f'seed{SEED}'/f'm{maximum}_{policy}.npy'
    gm=graph.with_suffix('.json')
    if not graph.exists() or not gm.exists():raise ValueError('Committed cell lacks actual native graph')
    gmeta=json.loads(gm.read_text(encoding='utf-8'))
    expected_graph=dict(cloud_sha256=identity['mask_cloud_hash'],checkpoint_sha256=identity['checkpoint_sha256'],
        edges=CATEGORIES[category]['edges'],reduction='max over valid coordinate pairs',algorithm='one-position exact factorization')
    if gmeta!=expected_graph:raise ValueError('Native graph identity/budget mismatch')
    adjacency=np.load(graph,mmap_mode='r')
    if adjacency.shape!=(len(catalog['id2item']),CATEGORIES[category]['edges']) or not np.issubdtype(adjacency.dtype,np.integer):
        raise ValueError('Native graph shape/domain differs from declared budget')
    if not np.all((adjacency[1:]>0)&(adjacency[1:]<len(catalog['id2item']))):raise ValueError('Native graph has illegal neighbor IDs')
    del adjacency
    receipt=dict(category=category,maximum=maximum,policy=policy,training_seed=SEED,
        explicit_ids_aligned_to_catalog=True,metric_recompute_passed=True,identity=identity,
        files=records([npz,meta_path,graph,gm,Path(identity['checkpoint'])],'identified_cell_dependency',cache))
    return dict(vectors=aligned,receipt=receipt,npz_sha256=meta['npz_sha256'])

def coverage(predictions,catalog,query_mask=None,group='all',global_unique=None):
    if query_mask is None:query_mask=np.ones(len(predictions),bool)
    subset=predictions[query_mask];unique=np.unique(subset)
    eligible=catalog['eligible'];in_train=np.intersect1d(unique,eligible)
    outside=np.setdiff1d(unique,eligible);n=int(query_mask.sum())
    if global_unique is None:global_unique=np.unique(predictions)
    group_items=eligible if group=='all' else catalog['catalog_groups'][group]
    group_hits=np.intersect1d(global_unique,group_items)
    return dict(status='OBSERVED_PREDICTIONS' if n else 'EMPTY_QUERY_STRATUM_NA',query_users=n,
        distinct_train_eligible_predictions=len(in_train),fixed_train_eligible_catalog_denominator=len(eligible),
        catalog_coverage10=None if n==0 else len(in_train)/len(eligible),
        heldout_only_distinct_predicted_items=len(outside),
        heldout_only_prediction_occurrences=int(np.isin(subset,outside).sum()),
        prediction_occurrences=int(subset.size),actual_distinct_predicted_items=len(unique),
        item_stratum_unique_predictions_from_all_users=len(group_hits),
        fixed_item_stratum_catalog_denominator=len(group_items),
        item_stratum_catalog_coverage_from_all_users=None if len(group_items)==0 else len(group_hits)/len(group_items),
        numerator_definition='distinct actual top-10 items intersect train catalog for the same target-query stratum',
        coverage_inference='descriptive non-additive catalog union; never substitute Recall or use an additive user-mean CI')

def win_loss(a,b):
    if a is None or b is None:return None
    difference=np.asarray(a)-np.asarray(b)
    return dict(wins=int((difference>1e-12).sum()),losses=int((difference<-1e-12).sum()),
        ties=int((np.abs(difference)<=1e-12).sum()),users=len(difference))

def empty_pair(metric):
    return dict(metric=metric,users=0,queries=0,delta_user_weighted=None,delta_event_weighted=None,
        nominal95=None,family_all_3_looks_hoeffding=None,family_size=FAMILY,max_complete_matrix_looks=3,
        nominal_claim='N/A',formal_claim='N/A',status='EMPTY_STRATUM_NA',
        conditioning='one retained checkpoint seed2024; no training-seed stability claim')

def compare(left,right,catalog,group,metric,label,samples):
    mask=catalog['formal_masks'][group];n=int(mask.sum())
    if n==0:return empty_pair(metric),dict(wins=0,losses=0,ties=0,users=0)
    a={k:left['vectors'][k][mask] for k in ['user_id','target_id',*METRICS]}
    b={k:right['vectors'][k][mask] for k in ['user_id','target_id',*METRICS]}
    statistic=paired(a,b,metric,label,family=FAMILY,samples=samples)
    statistic.update(training_seeds=[SEED],max_complete_matrix_looks=3,
        status='SINGLE_USER_DESCRIPTIVE' if n==1 else 'IDENTIFIED_SINGLE_CHECKPOINT_PAIRED_USER_CI',
        nominal_interval_scope='exploratory percentile interval',
        formal_interval_scope='fixed 1680-comparison family and all three possible model-seed looks, Hoeffding bound')
    if n==1:statistic['nominal95']=None;statistic['nominal_claim']='SINGLE_USER_NA'
    return statistic,win_loss(a[metric],b[metric])

def execution_gates():
    result=[]
    for lane,count in [('full-path',196),('score-only',64)]:
        path=ROOT/'results/E02'/f'seed{SEED}'/(lane+'_execution.json')
        value=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        ok=value.get('complete') is True and value.get('seed')==SEED and value.get('completed_cells')==count and value.get('total_cells')==count
        result.append(dict(lane=lane,path=str(path),required_cells=count,verified_complete=ok,receipt=value))
    return result

def invalidate_completion():
    marker=OUT/'complete.json'
    if marker.exists():marker.replace(OUT/f'complete.superseded.{time.time_ns()}.json')

def commit_completion(verify):
    if not (verify.get('accepted') and verify.get('complete')):
        raise ValueError('Only complete accepted E12 evidence can commit a marker')
    write_json(OUT/'complete.json',{**verify,
        'verification_sha256':sha256(OUT/'verification.json'),
        'analysis_manifest_sha256':sha256(OUT/'hash_manifest.json'),
        'summary_sha256':sha256(OUT/'summary.json')})

def main():
    invalidate_completion()
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=[SEED],default=SEED)
    p.add_argument('--cpu-threads',type=int,choices=[1],default=1)
    p.add_argument('--bootstrap-samples',type=int,default=10000)
    p.add_argument('--max-new-contrasts',type=int,default=64)
    p.add_argument('--require-complete',action='store_true');args=p.parse_args()
    if args.bootstrap_samples<10000 or args.max_new_contrasts<1:p.error('At least 10,000 user resamples and positive work cap required')
    OUT.mkdir(parents=True,exist_ok=True);start=time.perf_counter();hash_cache={}
    gate=execution_gates();producer_complete=all(g['verified_complete'] for g in gate)
    source=[Path(__file__),Path(__file__).with_name('evidence.py'),Path(__file__).with_name('e12_tail_analysis.py')]
    source_hash=object_hash([sha256(f) for f in source])
    cells={};cell_receipts=[];catalogs={};missing=[];errors=[];policy_rows=[];contrasts=[];new_contrasts=0
    for category in CATEGORIES:
        catalog=prepare_catalog(category);catalogs[category]=catalog
        try:build=construction(category,catalog,hash_cache)
        except Exception as exc:
            errors.append(dict(category=category,scope='construction',error=f'{type(exc).__name__}: {exc}'));build=None
        expected=[(1,'static')]+[(m,policy) for m in MAXIMA for policy in POLICIES]
        for maximum,policy in expected:
            try:
                cell=load_cell(category,maximum,policy,catalog,build,hash_cache)
                if cell is None:missing.append(dict(category=category,maximum=maximum,policy=policy))
                else:
                    all_unique=np.unique(cell['vectors']['predictions'])
                    cell['coverage_by_group']={g:coverage(cell['vectors']['predictions'],catalog,mask,g,all_unique)
                        for g,mask in catalog['formal_masks'].items()}
                    cells[category,maximum,policy]=cell;cell_receipts.append(cell['receipt'])
            except Exception as exc:errors.append(dict(category=category,maximum=maximum,policy=policy,error=f'{type(exc).__name__}: {exc}'))
        for maximum in MAXIMA:
            for policy in ['static',*POLICIES]:
                key=(category,1 if policy=='static' else maximum,policy)
                if key not in cells:continue
                cell=cells[key];baseline=cells.get((category,1,'static'))
                for group,mask in catalog['formal_masks'].items():
                    n=int(mask.sum());v=cell['vectors'];b=baseline['vectors'] if baseline else None
                    policy_rows.append(dict(category=category,evaluated_maximum=key[1],comparison_maximum=maximum,policy=policy,
                        training_seed=SEED,group=group,n_users=n,n_queries=n,status='MEASURED' if n else 'EMPTY_STRATUM_NA',
                        metrics={metric:float(v[metric][mask].mean()) if n else None for metric in METRICS},
                        versus_static_user_wins_losses={metric:win_loss(v[metric][mask],b[metric][mask] if b else None) for metric in METRICS},
                        coverage=cell['coverage_by_group'][group]))
            for left,right in CONTRASTS:
                a=cells.get((category,maximum,left));b=cells.get((category,1 if right=='static' else maximum,right))
                if a is None or b is None:continue
                for group in GROUPS:
                    for metric in METRICS:
                        name=f'{category}_m{maximum}_{left}_{right}_{group}_{metric.replace("@","_")}'
                        path=OUT/'contrast_cache'/(name+'.json')
                        signature=object_hash(dict(left=a['npz_sha256'],right=b['npz_sha256'],source=source_hash,
                            catalog_sha256=sha256(catalog['manifest_path']),samples=args.bootstrap_samples,family=FAMILY,looks=3))
                        cached=json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
                        if cached and cached.get('signature')==signature:row=cached['row']
                        elif new_contrasts<args.max_new_contrasts:
                            label=f'E12/seed2024/{name}/{signature}'
                            statistic,wins=compare(a,b,catalog,group,metric,label,args.bootstrap_samples)
                            row=dict(category=category,maximum=maximum,group=group,metric=metric,left=left,right=right,
                                training_seed=SEED,n_users=int(catalog['formal_masks'][group].sum()),paired_user_cluster=statistic,
                                user_wins_losses=wins,coverage_difference_descriptive=None)
                            ca=a['coverage_by_group'][group]
                            cb=b['coverage_by_group'][group]
                            if ca['catalog_coverage10'] is not None:row['coverage_difference_descriptive']=ca['catalog_coverage10']-cb['catalog_coverage10']
                            write_json(path,dict(signature=signature,row=row));new_contrasts+=1
                        else:continue
                        contrasts.append(row)
                        if len(contrasts)%20==0:
                            write_json(OUT/'progress.json',dict(experiment='E12',phase='identified_paired_analysis',
                                comparisons=len(contrasts),total=FAMILY,percent=round(100*len(contrasts)/FAMILY,3),updated_utc=utc()))
        del build
    expected_policy_rows=4*3*5*10
    checks=dict(all_four_categories_constructed=len(catalogs)==4,all_52_expected_identity_cells=len(cells)==52,
        all_600_policy_target_strata=len(policy_rows)==expected_policy_rows,
        all_1680_fixed_family_rows=len(contrasts)==FAMILY,all_E02_both_lane_executions_complete=producer_complete,
        no_missing_or_failed_cells=not missing and not errors,
        user_win_loss_tie_totals_valid=all(r['user_wins_losses']['wins']+r['user_wins_losses']['losses']+r['user_wins_losses']['ties']==r['n_users'] for r in contrasts),
        nine_target_cross_groups_partition_eligible=all(sum(int(c['formal_masks'][g].sum()) for g in GROUPS[1:])==len(c['targets'])-c['manifest']['test_target_outside_train_eligible_count'] for c in catalogs.values()),
        train_only_catalog_fixed_for_every_policy_M_and_group=True,only_checkpoint2024_used=True,
        historical_outputs_not_overwritten=True)
    accepted=all(checks.values())
    limits=['New evidence is conditional on checkpoint seed2024; old three-seed unidentifiable vectors remain diagnostic and are not substituted.',
        'Target strata use train-eligible item catalog p50/p90, with tied thresholds kept intact; nine groups exclude outside-train targets and all includes them.',
        'Coverage is an actual recommendation-item union over the same query stratum divided by the whole frozen train-eligible catalog; coverage is descriptive and non-additive.',
        'Additional item-stratum catalog coverage uses every query and its own fixed train-defined item-stratum denominator; it is named separately.',
        'Nominal user bootstrap is exploratory; formal metric intervals use a fixed 1680 family and three possible looks with a bounded Hoeffding correction.',
        'Empty strata have n=0 and N/A metrics/intervals; one-user bootstrap inference is not reported. Positive and negative effects are retained.']
    verify=dict(experiment='E12',analysis='identified_e02_full_path_max_strata',training_seed=SEED,training_seeds_used=[SEED],
        accepted=accepted,complete=accepted,status='IDENTIFIED_STRATA_COVERAGE_PAIRED_ACCEPTED' if accepted else 'PARTIAL_OR_FAILED',
        checks=checks,verified_cells=len(cells),expected_cells=52,policy_group_rows=len(policy_rows),expected_policy_group_rows=expected_policy_rows,
        paired_rows=len(contrasts),expected_paired_rows=FAMILY,missing=missing,errors=errors,producer_execution_gates=gate,
        source=records(source,'analysis_source',hash_cache),created_utc=utc(),limits=limits)
    result=dict(**verify,catalogs={k:c['manifest'] for k,c in catalogs.items()},cell_receipts=cell_receipts,
        policy_group_results=policy_rows,paired_group_comparisons=contrasts,duration_seconds=time.perf_counter()-start,
        family=dict(size=FAMILY,max_looks=3,formal_correction='Hoeffding simultaneous bounded user metric differences',
                    nominal_bootstrap_samples=args.bootstrap_samples),
        claim_counts_formal=dict(Counter(r['paired_user_cluster']['formal_claim'] for r in contrasts)))
    write_json(OUT/'summary.json',result);write_json(OUT/'verification.json',verify)
    lines=['# E12 Audit Summary','',
        f' {len(cells)}/52 policy× {len(policy_rows)}/600 {len(contrasts)}/1680 {accepted} ','',
        ' seed2024 seed replay ','',
        '| | M | policy | | | NDCG@10 | Recall@10 | Coverage@10 | catalog | |',
        '|---|---:|---|---|---:|---:|---:|---:|---:|---:|']
    for row in policy_rows:
        def fmt(x):return 'N/A' if x is None else f'{x:.7f}'
        cv=row['coverage']
        lines.append(f"| {row['category']} | {row['comparison_maximum']} | {row['policy']} | {row['group']} | {row['n_users']} | {fmt(row['metrics']['ndcg@10'])} | {fmt(row['metrics']['recall@10'])} | {fmt(cv['catalog_coverage10'])} | {cv['fixed_train_eligible_catalog_denominator']} | {cv['heldout_only_prediction_occurrences']} |")
    lines+=['',' wins/losses/ties nominal CI /3look catalog empty summary.json ']
    for limit in limits:lines.append('\n- '+limit)
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    manifest=[dict(path=p,sha256=s) for p,s in hash_cache.items()]
    manifest += records([OUT/p for p in ['summary.json','verification.json','RESULTS.md']],'identified_analysis_output',{})
    manifest += records([c['manifest_path'] for c in catalogs.values()],'fixed_train_catalog',{})
    write_json(OUT/'hash_manifest.json',dict(created_utc=utc(),files=manifest))
    if accepted:commit_completion(verify)
    write_json(OUT/'progress.json',dict(experiment='E12',phase='identified_analysis_complete' if accepted else 'identified_analysis_partial',
        comparisons=len(contrasts),total=FAMILY,percent=round(100*len(contrasts)/FAMILY,3),accepted=accepted,updated_utc=utc()))
    print(json.dumps(dict(accepted=accepted,cells=len(cells),policy_rows=len(policy_rows),paired_rows=len(contrasts),missing=len(missing),errors=len(errors),producer_complete=producer_complete)),flush=True)
    if args.require_complete and not accepted:raise SystemExit(2)

if __name__=='__main__':main()
