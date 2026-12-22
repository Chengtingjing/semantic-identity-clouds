"""CPU-only incremental E13 identity verification, paired effects and OOD interactions."""
import argparse,json,hashlib,os
from collections import Counter
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','3');os.environ.setdefault('OPENBLAS_NUM_THREADS','3')
import numpy as np
from common import ROOT,RPG_REPO,CATEGORIES,SEEDS,sha256,write_json,utc

STAGES=['fixed_canonical','learnable_quantizer'];POLICIES=['static','transition','context','global','support']
CONTRASTS=[(p,'static') for p in POLICIES[1:]]+[('transition',p) for p in POLICIES[2:]]
METRICS=['ndcg@10','recall@10'];OUT=ROOT/'results/E13/analysis'

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

def cached_sha(path,cache):
    p=str(Path(path).resolve())
    if p not in cache:cache[p]=sha256(p)
    return cache[p]

def checkpoint_parameter_check(training,cache):
    initial=training['initial_checkpoint'];best=training['best_checkpoint']
    if cached_sha(initial,cache)!=training['initial_checkpoint_sha256']:raise ValueError('Initial checkpoint checksum mismatch')
    if cached_sha(best,cache)!=training['best_checkpoint_sha256']:raise ValueError('Best checkpoint checksum mismatch')
    # This import is CPU only and happens only for an actual committed model.
    # Use the experiment venv Python for completed E13 audits.
    import torch
    torch.set_num_threads(3)
    a=torch.load(initial,map_location='cpu',weights_only=True);b=torch.load(best,map_location='cpu',weights_only=True)
    if a['identity']!=training['identity'] or b['identity']!=training['identity']:raise ValueError('Checkpoint identity differs from training receipt')
    from checkpoint_transaction import state_hash,verify_selected
    if training.get('checkpoint_transaction_version')!=1:raise ValueError('Missing coherent checkpoint transaction')
    if state_hash(b['model'])!=training['selected_model_state_sha256'] or b['model_state_sha256']!=training['selected_model_state_sha256']:
        raise ValueError('Selected checkpoint parameter hash differs')
    latest=training['final_resume_checkpoint']
    if cached_sha(latest,cache)!=training['final_resume_checkpoint_sha256']:raise ValueError('Final resumable checkpoint checksum mismatch')
    committed=torch.load(latest,map_location='cpu',weights_only=True)
    selected=verify_selected(committed['state'],'validation_candidate_ce','min')
    if committed['identity']!=training['identity'] or selected['identity']!=training['identity']:
        raise ValueError('Committed selected checkpoint identity differs')
    if selected['model_state_sha256']!=training['selected_model_state_sha256'] or selected['epoch']+1!=training['best_epoch']:
        raise ValueError('Best export differs from committed selected checkpoint')
    for prefix,reported in training['parameter_changes'].items():
        names=[key for key in a['model'] if key.startswith(prefix)]
        sq=sum(float((b['model'][k].float()-a['model'][k].float()).square().sum()) for k in names)
        actual=sq**.5
        if not np.isclose(actual,reported['l2_change'],rtol=1e-6,atol=1e-9):raise ValueError(f'Parameter delta {prefix} does not match saved checkpoints')
    return True

def paired_bootstrap(values,samples,rng_seed,family):
    values=np.asarray(values,np.float64);n=len(values)
    distinct,counts=np.unique(values,return_counts=True);rng=np.random.default_rng(rng_seed)
    draws=np.empty(samples,np.float64)
    for start in range(0,samples,1024):
        count=min(1024,samples-start)
        draws[start:start+count]=(rng.multinomial(n,counts/n,size=count)@distinct)/n
    q=np.quantile(draws,[.025,.975,.05/(2*family),1-.05/(2*family)])
    nominal=[float(q[0]),float(q[1])];simultaneous=[float(q[2]),float(q[3])]
    mean=float(values.mean())
    def claim(ci):return 'separated_positive' if ci[0]>0 else 'separated_negative' if ci[1]<0 else 'not_separated'
    return dict(mean=mean,ci95=nominal,family_ci=simultaneous,family=family,draws=samples,technical_rng_seed=rng_seed,
        independent_units=n,unique_values=len(distinct),claim95=claim(nominal),
        claim_family=claim(simultaneous) if samples*.05/(2*family)>=30 else 'UNRESOLVED_MONTE_CARLO_TAIL',
        expected_draws_per_family_tail=samples*.05/(2*family),
        family_interval_status='APPROXIMATE_PERCENTILE_WITH_FINITE_MONTE_CARLO_ERROR' if samples*.05/(2*family)>=30 else 'UNRESOLVED_MONTE_CARLO_TAIL',
        bootstrap_sd=float(draws.std(ddof=1)),analytic_empirical_se=float(values.std(ddof=0)/n**.5))

def read_cell(path,expected,category,cache):
    npz=Path(path);mp=npz.with_suffix('.json')
    if not npz.exists() or not mp.exists():return None,None
    meta=json.loads(mp.read_text(encoding='utf-8'));identity=meta['identity']
    if cached_sha(npz,cache)!=meta['npz_sha256']:raise ValueError('Raw prediction checksum mismatch')
    for key,value in expected.items():
        if identity.get(key)!=value:raise ValueError(f'Cell identity {key} mismatch')
    p=RPG_REPO/'cache/AmazonReviews2014'/category/'processed'
    seq=json.loads((p/'all_item_seqs.json').read_text(encoding='utf-8'))
    mapping=json.loads((p/'id_mapping.json').read_text(encoding='utf-8'))
    canonical=np.asarray(list(seq)).astype(str)
    targets=np.asarray([mapping['item2id'][seq[u][-1]] for u in canonical])
    with np.load(npz,allow_pickle=False) as z:
        users=np.asarray(z['user_id']).astype(str)
        if len(np.unique(users))!=len(users) or set(users)!=set(canonical):raise ValueError('Observed test user identity mismatch')
        lookup={u:i for i,u in enumerate(users)};order=np.asarray([lookup[u] for u in canonical])
        actual=np.asarray(z['target_id'])[order];pred=np.asarray(z['predictions'])[order]
        if not np.array_equal(actual,targets):raise ValueError('Observed targets differ from held-out split')
        if pred.shape!=(len(targets),10) or not np.issubdtype(pred.dtype,np.integer):raise ValueError('Prediction shape/type invalid')
        if not np.all((pred>0)&(pred<len(mapping['id2item']))) or np.any(np.diff(np.sort(pred,axis=1),axis=1)==0):raise ValueError('Prediction illegal item or duplicate')
        hit=pred==targets[:,None];derived={'ndcg@10':(hit/np.log2(np.arange(1,11)+1)).sum(1),'recall@10':hit.any(1).astype(float)}
        for metric in METRICS:
            if not np.allclose(np.asarray(z[metric])[order],derived[metric],atol=1e-12,rtol=0):raise ValueError('Stored metric differs from predictions')
            if abs(float(derived[metric].mean())-meta['summary'][metric])>1e-12:raise ValueError('Mean differs from summary')
    graph=identity.get('trained_graph',identity.get('graph'))
    if not graph or cached_sha(graph['path'],cache)!=graph['graph_sha256']:raise ValueError('Trained graph checksum mismatch')
    if cached_sha(Path(graph['path']).with_suffix('.json'),cache)!=graph['metadata_sha256']:raise ValueError('Graph metadata checksum mismatch')
    if 'training_identity' in identity:
        training=json.loads((npz.parent/'training.json').read_text(encoding='utf-8'))
        if training['identity']!=identity['training_identity']:raise ValueError('Training receipt differs from native cell identity')
        if not training['complete'] or cached_sha(training['best_checkpoint'],cache)!=training['best_checkpoint_sha256']:raise ValueError('Best checkpoint binding failed')
        if training['best_checkpoint_sha256']!=identity['trained_checkpoint_sha256']:raise ValueError('Native model differs from best validation checkpoint')
        initial_rpg=training['identity']['initial_rpg']
        if initial_rpg['category']!=category:raise ValueError('Training category differs from evaluated split')
        if initial_rpg['split_sha256']!=cached_sha(p/'all_item_seqs.json',cache) or initial_rpg['mapping_sha256']!=cached_sha(p/'id_mapping.json',cache):
            raise ValueError('Training split/mapping hashes differ from actual current files')
        if cached_sha(initial_rpg['checkpoint'],cache)!=initial_rpg['checkpoint_sha256']:raise ValueError('Original warm-start checkpoint hash mismatch')
        for receipt in training['identity']['query_receipts']:
            if cached_sha(receipt['path'],cache)!=receipt['npz_sha256']:raise ValueError('Train/validation/test query receipt checksum mismatch')
        if not checkpoint_parameter_check(training,cache):raise ValueError('Actual checkpoint parameter audit failed')
        for item in training['identity']['source']:
            if cached_sha(item['path'],cache)!=item['sha256']:raise ValueError('Current source differs from measured training')
        history=training['history'];best=min(history,key=lambda r:(r['validation_candidate_ce'],r['epoch']))
        if best['epoch']!=training['best_epoch'] or abs(best['validation_candidate_ce']-training['best_validation_candidate_ce'])>1e-12:
            raise ValueError('Selected checkpoint is not the minimum validation candidate CE')
        if identity['stage']=='learnable_quantizer':
            for key in ['quantizer_encoder','quantizer_codebooks']:
                check=training['recommendation_gradient_audit'][key]
                if not check['finite'] or check['norm']<=0:raise ValueError('Recommendation gradient did not reach quantizer')
            for key in ['quantizer.encoder.','quantizer.codebooks']:
                if training['parameter_changes'][key]['l2_change']<=0:raise ValueError('Quantizer parameter change absent')
            content=training['identity']['content']
            if cached_sha(content['path'],cache)!=content['sha256']:raise ValueError('Content asset checksum differs')
        hp=npz.parent/'hard_base.npy'
        if cached_sha(hp,cache)!=training['hard_base_sha256']:raise ValueError('Hard learned base checksum mismatch')
        cp=npz.parent.parent/'hard_clouds.npz';cm=identity['hardening_receipt']
        if cached_sha(cp,cache)!=cm['npz_sha256']:raise ValueError('Hard cloud snapshot checksum mismatch')
        with np.load(cp,allow_pickle=False) as z:
            cloud=np.asarray(z[identity['policy']]);mask=np.asarray(z['common_mask']).copy()
            if identity['policy']=='static':mask[:,1]=False
            if hashlib.sha256(cloud.tobytes()+mask.tobytes()).hexdigest()!=identity['cloud_mask_sha256']:raise ValueError('Native cloud/mask binding mismatch')
    else:
        if not identity.get('OOD_sensitivity_only'):raise ValueError('Map swap must retain OOD boundary')
        if cached_sha(Path(__file__).with_name('e13_map_swap.py'),cache)!=identity['source_sha256']:raise ValueError('Map-swap source hash differs')
        for item in identity['source_helpers']:
            if cached_sha(item['path'],cache)!=item['sha256']:raise ValueError('Map-swap helper source differs')
        if identity['theta']=='joint' or identity['mapping']=='learned':
            tr_path=ROOT/'results/E13'/f"seed{identity['seed']}"/'learnable_quantizer'/category/identity['policy']/'training.json'
            tr=json.loads(tr_path.read_text(encoding='utf-8'))
            if identity['theta']=='joint' and identity['theta_checkpoint_sha256']!=cached_sha(tr['best_checkpoint'],cache):
                raise ValueError('Map-swap learned theta checkpoint mismatch')
            if identity['mapping']=='learned' and identity['mapping_sha256']!=cached_sha(Path(tr['best_checkpoint']).parent/'hard_base.npy',cache):
                raise ValueError('Map-swap learned hard-map checksum mismatch')
    evidence=dict(path=str(npz),npz_sha256=meta['npz_sha256'],metadata_sha256=cached_sha(mp,cache),
        rows=len(targets),identity=identity,all_metric_and_identity_checks=True)
    return derived,evidence

def cached_stat(key,values,evidence,args,family,index):
    signature=digest(dict(inputs=[e['npz_sha256'] for e in evidence],source=sha256(__file__),samples=args.bootstrap_samples,family=family,
        technical_rng=args.bootstrap_rng+index))
    path=OUT/'contrast_cache'/(key+'.json')
    if path.exists():
        stored=json.loads(path.read_text(encoding='utf-8'))
        if stored.get('signature')==signature:return stored['statistic'],False
    statistic=paired_bootstrap(values,args.bootstrap_samples,args.bootstrap_rng+index,family)
    write_json(path,dict(signature=signature,statistic=statistic));return statistic,True

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,default=2024)
    p.add_argument('--bootstrap-samples',type=int,default=500000);p.add_argument('--bootstrap-rng',type=int,default=20261002)
    p.add_argument('--max-new-contrasts',type=int,default=24);args=p.parse_args()
    if args.bootstrap_samples<100000:p.error('Use >=100,000 statistical resamples, not model seeds.')
    if args.max_new_contrasts<1:p.error('New contrast work cap must be positive.')
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'complete.json').unlink(missing_ok=True)
    cache={};loaded={};evidence={};missing=[];errors=[];rows=[];interactions=[];new_count=0
    for stage in STAGES:
        for category in CATEGORIES:
            for policy in POLICIES:
                key=(stage,category,policy)
                path=ROOT/'results/E13'/f'seed{args.seed}'/stage/category/policy/'native_test.npz'
                try:
                    values,receipt=read_cell(path,dict(experiment='E13',stage=stage,policy=policy,seed=args.seed,category=category),category,cache)
                    if values is None:missing.append(str(path))
                    else:loaded[key]=values;evidence[key]=receipt
                except Exception as exc:errors.append(dict(path=str(path),error=f'{type(exc).__name__}: {exc}'))
    index=0
    for stage in STAGES:
        for category in CATEGORIES:
            for metric in METRICS:
                for left,right in CONTRASTS:
                    a=(stage,category,left);b=(stage,category,right)
                    if a in loaded and b in loaded:
                        key=f'seed{args.seed}_{stage}_{category}_{metric.replace("@","_")}_{left}_{right}'
                        stat_path=OUT/'contrast_cache'/(key+'.json')
                        if new_count<args.max_new_contrasts or stat_path.exists():
                            statistic,computed=cached_stat(key,loaded[a][metric]-loaded[b][metric],[evidence[a],evidence[b]],args,112*3,index)
                            new_count+=int(computed)
                            rows.append(dict(stage=stage,category=category,metric=metric,left=left,right=right,
                                training_seed=args.seed,left_mean=float(loaded[a][metric].mean()),right_mean=float(loaded[b][metric].mean()),
                                conditional_on_single_training_seed=True,statistic=statistic))
                    index+=1
    map_loaded={};map_evidence={}
    for category in CATEGORIES:
        for policy in ['static','transition']:
            for theta in ['original','joint']:
                for mapping in ['canonical','learned']:
                    key=(category,policy,theta,mapping)
                    path=ROOT/'results/E13/map_swap'/f'seed{args.seed}'/category/policy/f'{theta}_{mapping}_test.npz'
                    try:
                        values,receipt=read_cell(path,dict(experiment='E13',part='restricted_map_swap',seed=args.seed,
                            category=category,policy=policy,theta=theta,mapping=mapping),category,cache)
                        if values is None:missing.append(str(path))
                        else:map_loaded[key]=values;map_evidence[key]=receipt
                    except Exception as exc:errors.append(dict(path=str(path),error=f'{type(exc).__name__}: {exc}'))
            for metric in METRICS:
                keys=[(category,policy,'joint','learned'),(category,policy,'joint','canonical'),
                    (category,policy,'original','learned'),(category,policy,'original','canonical')]
                if all(k in map_loaded for k in keys):
                    key=f'seed{args.seed}_interaction_{category}_{policy}_{metric.replace("@","_")}'
                    stat_path=OUT/'contrast_cache'/(key+'.json')
                    if new_count<args.max_new_contrasts or stat_path.exists():
                        values=[map_loaded[k][metric] for k in keys]
                        effect=(values[0]-values[1])-(values[2]-values[3])
                        stat,computed=cached_stat(key,effect,[map_evidence[k] for k in keys],args,16*3,index)
                        new_count+=int(computed)
                        interactions.append(dict(category=category,policy=policy,metric=metric,training_seed=args.seed,
                            cell_means={f'{k[2]}_{k[3]}':float(v.mean()) for k,v in zip(keys,values)},
                            joint_map_effect=float((values[0]-values[1]).mean()),original_map_effect=float((values[2]-values[3]).mean()),
                            statistic=stat,OOD_sensitivity_only=True,causal_interaction_claim=False))
                index+=1
    raw_complete=len(loaded)==40 and len(map_loaded)==32 and not missing and not errors
    complete=raw_complete and len(rows)==112 and len(interactions)==16
    verify=dict(experiment='E13',training_seed=args.seed,complete=complete,accepted=complete,
        status='IDENTITY_PAIRED_AND_OOD_INTERACTION_COVERAGE_COMPLETE' if complete else 'PARTIAL_OR_FAILED',
        main_verified_cells=len(loaded),map_verified_cells=len(map_loaded),main_paired_contrasts=len(rows),paired_interactions=len(interactions),
        expected=dict(main_cells=40,map_cells=32,main_contrasts=112,interactions=16),errors=errors,missing=missing,
        acceptance='Identity/coverage/methodology acceptance, independent of effect sign; no guarantee of reviewer score or universal superiority',
        source_sha256=sha256(__file__),created_utc=utc())
    summary=dict(**verify,rows=rows,interactions=interactions,verified_receipts=list(evidence.values())+list(map_evidence.values()),
        families=dict(primary_112_reserving_three_seed_matrices=336,interaction_16_reserving_three_seed_matrices=48),
        claim_counts_family=dict(Counter(r['statistic']['claim_family'] for r in rows)),
        limitations=['Single-seed paired user inference conditions on trained model; it does not estimate training-seed population uncertainty.',
            'Approximate percentile bootstrap family intervals retain finite Monte Carlo tail error; no equivalence claim from crossing zero.',
            'Map-swap cross combinations are OOD sensitivity with constant max pooling; primary training uses learned pooling.',
            'Original and newly initialized differentiable PQ architectures differ; learned hard-map changes and legality hardening remain explicit.',
            'Train matched candidate budget and actual early-stop optimizer work are reported separately.'])
    write_json(OUT/'summary.json',summary);write_json(OUT/'verification.json',verify)
    lines=['# E13 Audit Summary','',
        f' {len(loaded)}/40 cells {len(rows)}/112 map-swap {len(map_loaded)}/32 cells interaction {len(interactions)}/16 {complete} ','',
        '| / | | | | 95% CI | CI |','|---|---|---|---:|---|---|']
    for r in rows:
        s=r['statistic'];lines.append(f"| {r['stage']}/{r['category']} | {r['metric']} | {r['left']}−{r['right']} | {s['mean']:+.7f} | {s['ci95']} | {s['family_ci']} |")
    lines+=['','## OOD interaction','', '| /policy | | interaction | 95% CI | CI |','|---|---|---:|---|---|']
    for r in interactions:
        s=r['statistic'];lines.append(f"| {r['category']}/{r['policy']} | {r['metric']} | {s['mean']:+.7f} | {s['ci95']} | {s['family_ci']} |")
    for limit in summary['limitations']:lines.append('\n- '+limit)
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write_json(OUT/'hash_manifest.json',dict(created_utc=utc(),files=[dict(path=p,sha256=s) for p,s in cache.items()]
        +[dict(path=str(OUT/p),sha256=sha256(OUT/p)) for p in ['summary.json','verification.json','RESULTS.md']]
        +[dict(path=__file__,sha256=sha256(__file__))]))
    if complete:write_json(OUT/'complete.json',dict(**verify,
        verification_sha256=sha256(OUT/'verification.json'),summary_sha256=sha256(OUT/'summary.json'),
        analysis_manifest_sha256=sha256(OUT/'hash_manifest.json')))
    print(json.dumps(dict(complete=complete,main_cells=len(loaded),map_cells=len(map_loaded),contrasts=len(rows),interactions=len(interactions),errors=len(errors),missing=len(missing))),flush=True)

if __name__=='__main__':main()
