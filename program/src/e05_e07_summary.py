"""Independent CPU-only E05/E07 raw, cloud, ownership and paired-CI acceptance.

Incomplete matrices remain pending.  Producer source and producer verification
are never edited.  Outputs live under each experiment's independent/ directory.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
if __name__=='__main__':
    _p=argparse.ArgumentParser(add_help=False);_p.add_argument('--cpu-threads',type=int,default=3)
    _a,_=_p.parse_known_args()
    for _key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[_key]=str(max(1,_a.cpu_threads))
import numpy as np
from common import ROOT,RPG_REPO,CATEGORIES,SEEDS,sha256,write_json,utc
from e08_paths import validate_vectors
from e05_matched_controls import _hash,_indegree,_strata

POLICIES=('transition','context','global','support')
METRICS=('ndcg@10','recall@10')
_HASH_CACHE={}
_ITEM_COUNT_CACHE={}
_USER_ARRAY_CACHE={}


def brief(value):
    keys=('experiment','seed','status','accepted','full_matrix_complete','raw_completed','raw_total','raw_percent',
          'contrasts_complete','contrasts_total','primary_family_size','no_gpu_started')
    out={key:value[key] for key in keys if key in value}
    out['missing_cell_count']=len(value.get('missing_cells',[]))
    print(json.dumps(out,ensure_ascii=False),flush=True)


def memo_hash(path):
    path=Path(path);stat=path.stat();key=(str(path),stat.st_mtime_ns,stat.st_size)
    if key not in _HASH_CACHE:_HASH_CACHE[key]=sha256(path)
    return _HASH_CACHE[key]


def expected_cells(experiment,category):
    if experiment=='E05':
        return ['static_full_test','signal_score-only_test','signal_full_test',
                'geometry_graph_null_score-only_test','geometry_graph_null_full_test']
    return ['positionstatic_static_test']+[f'position{position}_{policy}_test'
        for position in [*range(CATEGORIES[category]['digits']),'random-per-item'] for policy in POLICIES]


def native_inputs(category,seed,identity):
    processed=RPG_REPO/'cache/AmazonReviews2014'/category/'processed'
    mapping_path=processed/'id_mapping.json';sequences_path=processed/'all_item_seqs.json'
    d=CATEGORIES[category]['digits']
    quantizer=processed/f'text-embedding-3-large_OPQ{d},IVF1,PQ{d}x8.sem_ids'
    for key,path in [('mapping_sha256',mapping_path),('split_sha256',sequences_path),
                     ('quantizer_sha256',quantizer),('checkpoint_sha256',Path(identity['checkpoint'])),
                     ('scorer_source_sha256',RPG_REPO/'genrec/models/RPG/model.py'),
                     ('audit_source_sha256',ROOT/'program/src/rpg_audit.py')]:
        if memo_hash(path)!=identity[key]:raise ValueError(f'Input/source hash mismatch: {key}/{path}')
    if identity['seed']!=seed or identity['native_budget']!=CATEGORIES[category]:raise ValueError('Seed/native protocol mismatch')
    mapping=json.loads(mapping_path.read_text(encoding='utf-8'));n=len(mapping['id2item'])
    sem=json.loads(quantizer.read_text(encoding='utf-8'));base=np.zeros((n,d),dtype=np.int64)
    for item,code in sem.items():base[mapping['item2id'][item]]=code
    pop=np.zeros(n,dtype=np.int64);incoming=[Counter() for _ in range(n)]
    sequences=json.loads(sequences_path.read_text(encoding='utf-8'))
    for sequence in sequences.values():
        ids=[mapping['item2id'][item] for item in sequence[:-2]]
        for i in ids:pop[i]+=1
        for a,b in zip(ids[:-1],ids[1:]):incoming[b][a]+=1
    support=np.array([sum(c.values()) for c in incoming]);pq=np.quantile(pop[1:],[.5,.9]);sq=np.quantile(support[1:],[.5,.9])
    bins=np.c_[np.where(pop<=pq[0],0,np.where(pop<pq[1],1,2)),
               np.where(support<=sq[0],0,np.where(support<sq[1],1,2))]
    return SimpleNamespace(n=n,d=d,k=256,seed=seed,base=base,pop=pop,support=support,bins=bins,incoming=incoming)


def load_cell(folder,name,experiment,category,seed):
    metadata=folder/(name+'.json');raw=folder/(name+'.npz')
    if not metadata.exists() or not raw.exists():return None
    meta=json.loads(metadata.read_text(encoding='utf-8'))
    if not all(key in meta for key in ('identity','summary','npz_sha256')):raise ValueError('Incomplete committed-cell metadata')
    identity=meta['identity']
    if identity['experiment']!=experiment or identity['category']!=category or identity['seed']!=seed:
        raise ValueError('Cell label/identity mismatch')
    if memo_hash(raw)!=meta['npz_sha256']:raise ValueError(f'Raw file hash mismatch: {raw}')
    processed=RPG_REPO/'cache/AmazonReviews2014'/category/'processed'
    if category not in _ITEM_COUNT_CACHE:
        _ITEM_COUNT_CACHE[category]=len(json.loads((processed/'id_mapping.json').read_text(encoding='utf-8'))['id2item'])
    n=_ITEM_COUNT_CACHE[category]
    with np.load(raw,allow_pickle=False) as z:vector={key:z[key] for key in z.files}
    check=validate_vectors(vector,n)
    for metric in METRICS:
        if not math.isclose(float(vector[metric].mean()),meta['summary'][metric],abs_tol=1e-12,rel_tol=0):
            raise ValueError('Raw metric mean differs from saved summary')
    if meta['summary']['users']!=len(vector['user_id']):raise ValueError('Saved users differs from raw users')
    # Predictions are independently checked above, then released.  Reuse one
    # aligned user/target array pair instead of holding hundreds of duplicates.
    cache_key=(experiment,category,seed)
    if cache_key in _USER_ARRAY_CACHE:
        users,targets=_USER_ARRAY_CACHE[cache_key]
        if not np.array_equal(users,vector['user_id']) or not np.array_equal(targets,vector['target_id']):
            raise ValueError('Raw cells have inconsistent user/target pairing')
        vector['user_id']=users;vector['target_id']=targets
    else:_USER_ARRAY_CACHE[cache_key]=(vector['user_id'],vector['target_id'])
    del vector['predictions']
    return dict(meta=meta,vectors=vector,raw_check=check,raw_path=str(raw))


def owner_check(cloud,mask,base):
    owners=defaultdict(set)
    for i in range(1,len(base)):owners[tuple(base[i])].add(i)
    registered={code:set(ids) for code,ids in owners.items()}
    for i in range(1,len(base)):
        seen=set()
        for slot in np.flatnonzero(mask[i]):
            code=tuple(cloud[i,slot])
            if code in seen:raise ValueError('Duplicate effective coordinate within item')
            seen.add(code)
            if slot:
                if registered.get(code,set())-{i}:raise ValueError('Other-item complete coordinate owner collision')
                registered.setdefault(code,set()).add(i)
    return True


def verify_e05(folder,a,cells,cpu_threads):
    balance=json.loads((folder/'balance.json').read_text(encoding='utf-8'))
    with np.load(folder/'clouds.npz',allow_pickle=False) as z:
        signal=z['signal'];null=z['geometry_graph_null'];mask=z['mask']
    if signal.shape!=(a.n,2,a.d) or null.shape!=signal.shape or mask.shape!=(a.n,2):raise ValueError('E05 cloud shape')
    if mask[0].any() or not mask[1:,0].all() or not mask[:,1].any():raise ValueError('E05 effective mask/common support')
    if not np.array_equal(signal[:,0],a.base) or not np.array_equal(null[:,0],a.base):raise ValueError('E05 canonical coordinate mismatch')
    owner_check(signal,mask,a.base);owner_check(null,mask,a.base)
    pos=a.d-1;active=np.flatnonzero(mask[:,1]);source=np.asarray(balance['signal_source_donor'])[active,1];control=np.asarray(balance['control_source_donor'])[active,1]
    if (source<=0).any() or (control<=0).any() or (source>=a.n).any() or (control>=a.n).any():raise ValueError('E05 donor bounds')
    if not np.array_equal(a.bins[source],a.bins[control]):raise ValueError('E05 source support/pop bins are not matched')
    for cloud in (signal,null):
        changed=cloud[active,1]!=a.base[active]
        if not np.all(changed.sum(1)==1) or not changed[:,pos].all():raise ValueError('E05 edit position/Hamming mismatch')
    if not np.all(signal[active,1,pos]!=null[active,1,pos]) or not np.all(source!=control):raise ValueError('E05 null duplicates signal')
    for i,s in zip(active,source):
        if a.incoming[i][int(s)]<2 or a.base[s,pos]!=signal[i,1,pos]:raise ValueError('E05 signal source not traceable to train')
    for name,cell in cells.items():
        if name=='static_full_test':
            c=a.base[:,None,:];m=np.zeros((a.n,1),bool);m[1:]=True
        else:c=signal if name.startswith('signal_') else null;m=mask
        digest=hashlib.sha256(c.tobytes()+m.tobytes()).hexdigest()
        if cell['meta']['identity']['cloud_mask_sha256']!=digest:raise ValueError('E05 actual cell cloud/mask mismatch')
        if cell['meta']['identity']['builder_sha256']!=memo_hash(ROOT/'program/src/e05_matched_controls.py'):
            raise ValueError('E05 builder version mismatch')
    category=folder.name
    graph_path=ROOT/'program/cache/graphs'/category/f'seed{a.seed}'/'m1_static.npy'
    adjacency=np.load(graph_path,mmap_mode='r')
    if _hash(adjacency)!=balance['static_graph']['input_sha256']:raise ValueError('E05 static graph hash mismatch')
    indegree,_=_indegree(adjacency,a.n);eligible=np.flatnonzero((a.pop>0)|(a.support>0));eligible=eligible[eligible>0]
    strata,edges=_strata(indegree,eligible)
    if not np.array_equal(strata[source],strata[control]):raise ValueError('E05 donor static-degree strata mismatch')
    # CPU-only checkpoint loading verifies the learned geometry proxy.  GPU and
    # CPU float32 kernels can differ at quantile boundaries; expose such cases.
    import torch
    torch.set_num_threads(cpu_threads)
    state=torch.load(cells['static_full_test']['meta']['identity']['checkpoint'],map_location='cpu',weights_only=True)
    weight=state['gpt2.wte.weight'][1:-1].float().numpy().reshape(a.d,256,-1)[pos]
    weight=weight/np.maximum(np.linalg.norm(weight,axis=1,keepdims=True),1e-12)
    learned=np.clip(1-weight@weight.T,0,2).astype(np.float64)
    del state
    geometry_edges=np.asarray(balance['geometry']['bin_edges'])
    ds=learned[a.base[active,pos],signal[active,1,pos]];dc=learned[a.base[active,pos],null[active,1,pos]]
    bs=np.searchsorted(geometry_edges,ds,side='right');bc=np.searchsorted(geometry_edges,dc,side='right')
    mismatch=bs!=bc
    near_s=np.min(np.abs(ds[:,None]-geometry_edges[None,:]),axis=1) if len(geometry_edges) else np.full(len(ds),np.inf)
    near_c=np.min(np.abs(dc[:,None]-geometry_edges[None,:]),axis=1) if len(geometry_edges) else np.full(len(ds),np.inf)
    roundoff=mismatch & ((near_s<5e-6)|(near_c<5e-6)) & (np.abs(bs-bc)<=1)
    if np.any(mismatch & ~roundoff):raise ValueError('E05 geometry strata fail independent CPU checkpoint reconstruction')
    return dict(passed=True,common_support=int(len(active)),recipient_retention=balance['recipient_retention'],
                raw_input_hashes_verified=True,train_sources_recomputed=True,owner_checks=True,
                source_bins_and_static_indegree_recomputed=True,geometry_checkpoint_cpu_only=True,
                cpu_geometry_quantile_boundary_roundoff_pairs=int(roundoff.sum()),
                geometry_semantics='learned token cosine proxy, not raw PQ distance',
                raw_balance=balance['geometry']['continuous_distance_balance'])


def verify_e07(folder,a,cells,cpu_threads):
    import torch
    torch.set_num_threads(cpu_threads)
    from rpg_audit import FrozenRPG
    eligible=np.ones(a.n,bool);eligible[0]=False
    random_pos=np.random.default_rng(a.seed).integers(a.d,size=a.n)
    random_clouds={p:np.repeat(a.base[:,None,:],2,axis=1) for p in POLICIES}
    cloud_hashes={}
    # Unbound builder has only train/base/NumPy dependencies.  No model object,
    # checkpoint-to-CUDA or GPU graph construction is invoked.
    for pos in range(a.d):
        clouds,mask,_=FrozenRPG.cloud_families(a,2,pos)
        eligible &= mask[:,1]
        for policy,cloud in clouds.items():
            owner_check(cloud,mask,a.base)
            cloud_hashes[(str(pos),policy)]=hashlib.sha256(cloud.tobytes()).hexdigest()
            random_clouds[policy][random_pos==pos,1]=cloud[random_pos==pos,1]
    before=int(eligible.sum())
    conflicts=set()
    for cloud in random_clouds.values():
        bindings=defaultdict(set)
        for i in np.flatnonzero(eligible):bindings[tuple(cloud[i,1])].add(int(i))
        for ids in bindings.values():
            if len(ids)>1:conflicts.update(ids)
    if conflicts:eligible[list(conflicts)]=False
    shared=np.zeros((a.n,2),bool);shared[1:,0]=True;shared[:,1]=eligible
    if not eligible.any():raise ValueError('E07 common editable support empty')
    for policy,cloud in random_clouds.items():
        owner_check(cloud,shared,a.base)
        cloud_hashes[('random-per-item',policy)]=hashlib.sha256(cloud.tobytes()).hexdigest()
    report=json.loads((folder/'eligibility.json').read_text(encoding='utf-8'))
    if report['common_recipients']!=int(eligible.sum()) or report['before_mixed_position_ownership']!=before or report['mixed_position_conflict_recipients']!=len(conflicts):
        raise ValueError('E07 reported common recipient/collision count not reproducible')
    base_mask=np.zeros((a.n,1),bool);base_mask[1:]=True
    for name,cell in cells.items():
        identity=cell['meta']['identity'];position=identity['position'];policy=identity['policy']
        expected_cloud=hashlib.sha256(a.base[:,None,:].tobytes()).hexdigest() if policy=='static' else cloud_hashes[(str(position),policy)]
        expected_mask=hashlib.sha256((base_mask if policy=='static' else shared).tobytes()).hexdigest()
        if identity['cloud_hash']!=expected_cloud or identity['common_mask_hash']!=expected_mask:
            raise ValueError(f'E07 rebuilt cloud/mask hash mismatch: {name}')
    return dict(passed=True,position_clouds_train_only_rebuilt=True,all_cloud_mask_hashes_match=True,
                all_position_owner_checks=True,random_position_owner_checks=True,
                common_recipients=int(eligible.sum()),before_mixed_position_ownership=before,
                mixed_position_conflicts_removed=len(conflicts),recipient_fraction=float(eligible.sum()/(a.n-1)),
                streamed_cpu_rebuild=True,no_gpu_initialized=not torch.cuda.is_initialized(),
                position_equivalence_established=False)


def contrast_ci(diff,users,samples,label,family,primary):
    _,inv=np.unique(users,return_inverse=True)
    values=np.bincount(inv,weights=diff)/np.bincount(inv)
    distinct,counts=np.unique(values,return_counts=True)
    alpha=.05/(family*3)
    actual=max(samples,int(math.ceil((40/alpha)/100000))*100000) if primary else samples
    if len(distinct)==1:
        bounds=[float(distinct[0]),float(distinct[0])];ci95=bounds;adjusted=bounds if primary else None;draws=0
    else:
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(label.encode()).digest()[:8],'little'))
        distribution=np.empty(actual);chunk=max(16,min(1000,6000000//len(distinct)))
        for start in range(0,actual,chunk):
            stop=min(actual,start+chunk)
            weight=rng.multinomial(len(values),counts/len(values),size=stop-start)
            distribution[start:stop]=weight@distinct/len(values)
        ci95=np.quantile(distribution,[.025,.975]).tolist()
        adjusted=np.quantile(distribution,[alpha/2,1-alpha/2]).tolist() if primary else None;draws=actual
    def classify(ci):return 'positive_separated' if ci[0]>0 else ('negative_separated' if ci[1]<0 else 'directional_or_unresolved')
    return dict(mean=float(values.mean()),users=len(values),ci95=ci95,claim95=classify(ci95),primary=primary,
                family_size=family if primary else None,maximum_looks=3,adjusted_alpha=alpha if primary else None,
                family_ci=adjusted,claim_family=classify(adjusted) if primary else 'exploratory',
                bootstrap_requested_samples=samples,bootstrap_samples_for_tail_precision=actual,bootstrap_draws_executed=draws,
                degenerate_empirical_bootstrap=len(distinct)==1,expected_draws_beyond_each_adjusted_bound=actual*alpha/2 if primary else None,
                technical_rng_label=label,uncertainty='paired users conditional on checkpoint seed; not training-seed uncertainty')


def summarize(experiment,seed=2024,samples=100000,cpu_threads=3):
    output=ROOT/'results'/experiment/'independent'/f'seed{seed}';output.mkdir(parents=True,exist_ok=True)
    runner='e05_geometry.py' if experiment=='E05' else 'e07_positions.py'
    dependencies=[runner,'rpg_audit.py','common.py',
                  'e05_matched_controls.py' if experiment=='E05' else 'general_graph.py']
    source_contract={'postprocessor_sha256':sha256(__file__),
                     'frozen_sources':{name:memo_hash(ROOT/'program/src'/name) for name in dependencies}}
    contract_path=output/'source_contract.json'
    if contract_path.exists():
        if json.loads(contract_path.read_text(encoding='utf-8'))!=source_contract:
            raise ValueError('Independent frozen source contract changed; preserve/archive prior version explicitly')
    else:write_json(contract_path,source_contract)
    total=sum(len(expected_cells(experiment,c)) for c in CATEGORIES)
    loaded={};missing=[];rows=[]
    for category in CATEGORIES:
        folder=ROOT/'results'/experiment/f'seed{seed}'/category;loaded[category]={}
        for name in expected_cells(experiment,category):
            item=load_cell(folder,name,experiment,category,seed)
            if item is None:missing.append(category+'/'+name);continue
            loaded[category][name]=item
            rows.append(dict(category=category,cell=name,raw_sha256=item['meta']['npz_sha256'],
                             metric_and_prediction_check=True,**item['meta']['summary']))
    verification=dict(experiment=experiment,seed=seed,status='pending' if missing else 'raw_complete_pending_structural_and_statistics',
                      accepted=False,full_matrix_complete=not missing,raw_completed=len(rows),raw_total=total,
                      raw_percent=round(100*len(rows)/total,3),missing_cells=missing,
                      completed_raw_metrics_and_hashes_pass=True,updated_utc=utc(),
                      independent_source_sha256=sha256(__file__),source_contract_sha256=sha256(contract_path),
                      no_gpu_started=True)
    write_json(output/'verification.json',verification);write_json(output/'matrix.json',dict(rows=rows))
    if missing:
        (output/'results.md').write_text(f"# {experiment} \n\n pending cell {len(rows)}/{total} ({verification['raw_percent']}%) cell / /hash \n",encoding='utf-8')
        brief(verification);return verification
    family=16 if experiment=='E05' else 2*3*sum(CATEGORIES[c]['digits']+1 for c in CATEGORIES)
    contrasts=[];structural={};stats_total=48 if experiment=='E05' else sum((CATEGORIES[c]['digits']+1)*8 for c in CATEGORIES)
    for category,items in loaded.items():
        folder=ROOT/'results'/experiment/f'seed{seed}'/category
        identity=next(iter(items.values()))['meta']['identity'];a=native_inputs(category,seed,identity)
        structural[category]=verify_e05(folder,a,items,cpu_threads) if experiment=='E05' else verify_e07(folder,a,items,cpu_threads)
        base=items['static_full_test' if experiment=='E05' else 'positionstatic_static_test']['vectors']
        for item in items.values():
            for key in ('user_id','target_id'):
                if not np.array_equal(base[key],item['vectors'][key]):raise ValueError('Within-category user/target pairing mismatch')
        cases=[]
        if experiment=='E05':
            for path in ('full','score-only'):
                s=items['signal_'+path+'_test'];null=items['geometry_graph_null_'+path+'_test']
                cases += [(path,'matched_residual',s,null,True),
                          (path,'signal_static_gain',s,items['static_full_test'],False),
                          (path,'null_static_gain',null,items['static_full_test'],False)]
        else:
            for position in [*range(a.d),'random-per-item']:
                s=items[f'position{position}_transition_test']
                cases += [(str(position),'transition_minus_'+p,s,items[f'position{position}_{p}_test'],True) for p in POLICIES[1:]]
                cases += [(str(position),'transition_static_gain',s,items['positionstatic_static_test'],False)]
        for factor,kind,left,right,primary in cases:
            for metric in METRICS:
                name=f'{category}_{factor}_{kind}_{metric}'.replace('@','').replace('/','_')
                metadata=dict(left_sha256=left['meta']['npz_sha256'],right_sha256=right['meta']['npz_sha256'],
                              independent_source_sha256=sha256(__file__),bootstrap_samples=samples,primary=primary,family_size=family)
                path=output/'contrasts'/(name+'.json');raw_path=path.with_suffix('.npz')
                if path.exists() and raw_path.exists():
                    old=json.loads(path.read_text(encoding='utf-8'))
                    if old['identity']!=metadata or memo_hash(raw_path)!=old['raw_sha256']:raise ValueError('Existing independent contrast cache mismatch')
                    result=old['result']
                else:
                    diff=left['vectors'][metric]-right['vectors'][metric]
                    result=dict(category=category,factor=factor,kind=kind,metric=metric,
                                **contrast_ci(diff,base['user_id'],samples,experiment+'|'+str(seed)+'|'+name,family,primary))
                    path.parent.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(raw_path,user_id=base['user_id'],target_id=base['target_id'],difference=diff)
                    write_json(path,dict(identity=metadata,result=result,raw_sha256=sha256(raw_path)))
                contrasts.append(result)
                write_json(output/'progress.json',dict(phase='paired_statistics',completed=len(contrasts),total=stats_total,
                           percent=round(100*len(contrasts)/stats_total,3),raw_completed=total,raw_total=total,updated_utc=utc()))
    verification.update(dict(status='accepted_with_scope',accepted=True,structural_checks=structural,
                            contrasts_complete=len(contrasts),contrasts_total=stats_total,all_contrasts_complete=len(contrasts)==stats_total,
                            primary_family_size=family,maximum_model_seed_looks=3,random_seeds_used=[seed],
                            all_signs_retained=True,training_uncertainty='one frozen checkpoint conditional paired user CI',
                            inference_limit='bootstrap percentile intervals approximate; finite tail Monte Carlo error; >=20 expected adjusted tail draws',
                            source_runner_sha256=sha256(ROOT/'program/src'/('e05_geometry.py' if experiment=='E05' else 'e07_positions.py'))))
    if len(contrasts)!=stats_total:raise ValueError('Independent statistical matrix is incomplete')
    write_json(output/'verification.json',verification);write_json(output/'contrasts.json',dict(contrasts=contrasts))
    lines=[f'# {experiment} ','',f" cell {total}/{total} /hash {len(contrasts)} paired seed={seed} ",
           f' {family} 3 model seed look CI common-support ',
           ' bootstrap checkpoint seed learned token geometry raw PQ ',
           ' ' if experiment=='E07' else 'score-only ','',
           '| | | | | | 95%CI | family CI | |',
           '|---|---|---|---|---:|---|---|---|']
    for row in contrasts:
        fmt=lambda ci:'—' if ci is None else f"[{ci[0]:.7f}, {ci[1]:.7f}]"
        lines.append(f"| {row['category']} | {row['factor']} | {row['kind']} | {row['metric']} | {row['mean']:.7f} | {fmt(row['ci95'])} | {fmt(row['family_ci'])} | {row['claim_family']} |")
    (output/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    brief(verification);return verification


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--experiment',choices=('E05','E07'),action='append')
    p.add_argument('--seed',type=int,choices=SEEDS,default=2024);p.add_argument('--bootstrap-samples',type=int,default=100000)
    p.add_argument('--cpu-threads',type=int,default=3);args=p.parse_args()
    if args.cpu_threads<1 or args.bootstrap_samples<100000:
        p.error('Positive CPU threads and at least100000 bootstrap samples required')
    for experiment in args.experiment or ('E05','E07'):
        try:summarize(experiment,args.seed,args.bootstrap_samples,args.cpu_threads)
        except Exception as error:
            output=ROOT/'results'/experiment/'independent'/f'seed{args.seed}'
            write_json(output/'verification.json',dict(experiment=experiment,status='failed_independent_check',accepted=False,
                       error=repr(error),updated_utc=utc(),no_gpu_started=True))
            raise
