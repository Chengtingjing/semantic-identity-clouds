"""E06: real train-only heuristic policy/null RPG audit, initially M=2.

Only --design-only is run during preparation.  Full evaluation requires the
parent's complete frozen query-logit cache; this runner never generates it.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
if __name__=="__main__":
    _p=argparse.ArgumentParser(add_help=False);_p.add_argument("--cpu-threads",type=int,default=3)
    _a,_=_p.parse_known_args()
    for _key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[_key]=str(max(1,_a.cpu_threads))
import numpy as np
from common import ROOT,CATEGORIES,SEEDS,RPG_REPO,sha256,write_json,progress,utc
from coordinate_builders import STRATEGIES,build_coordinate_pair,prepare_text_neighbors,fit_train_pca,exact_neighbors,array_hash
from e08_paths import validate_vectors,read_complete,save_cell

EXPERIMENT="E06"
PATHS=("full","score_only")
ROLES=("signal","null")
METRICS=("ndcg@10","recall@10")
TOTAL_CELLS=len(CATEGORIES)*(1+len(STRATEGIES)*len(PATHS)*len(ROLES))
PRIMARY_FAMILY=len(CATEGORIES)*len(STRATEGIES)*len(METRICS)


def source_hashes():
    here=Path(__file__).resolve()
    return {name:sha256(here.with_name(name)) for name in
            (here.name,"coordinate_builders.py","rpg_audit.py","common.py","e08_paths.py")}


def freeze_check(frozen):
    if source_hashes()!=frozen:raise RuntimeError("E06 or shared source changed; refusing mixed-source evidence")


def cells():
    return [("shared","static","static")]+[(s,r,p) for s in STRATEGIES for r in ROLES for p in PATHS]


def cell_name(strategy,role,path):
    return "shared_static" if path=="static" else f"{strategy}_{role}_{path}"


def matrix(seed_root,frozen,verify=False):
    rows=[]
    for category in CATEGORIES:
        for strategy,role,path in cells():
            name=cell_name(strategy,role,path);meta=read_complete(seed_root/category,name,verify_hash=verify)
            if meta is None:continue
            identity=meta['identity']
            if identity['e06_source_hashes']!=frozen or identity['experiment']!=EXPERIMENT:
                raise ValueError(f"Existing E06 source/version mismatch: {category}/{name}")
            if (identity['category'],identity['strategy'],identity['role'],identity['path'])!=(category,strategy,role,path):
                raise ValueError("Cell label and identity differ")
            rows.append(dict(category=category,strategy=strategy,role=role,path=path,cell=name,
                             raw_sha256=meta['npz_sha256'],**meta['summary']))
    result=dict(experiment=EXPERIMENT,rows=rows,completed_cells=len(rows),total_cells=TOTAL_CELLS,
                percent=round(100*len(rows)/TOTAL_CELLS,3),complete=len(rows)==TOTAL_CELLS,
                percentage_scope="accepted raw evaluation cells; excludes PCA/neighbor/graph preparation and inference")
    write_json(seed_root/'matrix.json',result)
    return result


def report_progress(seed_root,frozen,phase,**extra):
    state=matrix(seed_root,frozen)
    progress(EXPERIMENT,phase,state['completed_cells'],TOTAL_CELLS,matrix_percent=state['percent'],**extra)
    return state


def parent_logits(audit):
    """Read-only complete-identity reuse; no cache_logits writer is invoked."""
    folder=ROOT/'program/cache/logits'/audit.category/f'seed{audit.seed}'/'test'
    meta=folder/'identity.json';raw=folder/'token_logits.npy'
    if not meta.exists() or not raw.exists():
        raise RuntimeError(f"Parent complete query cache prerequisite not met: {folder}; do not launch a second writer")
    users,targets,_,_=audit.queries('test')
    expected={**audit.identity,'split':'test','n_users':len(users),'complete':True}
    if json.loads(meta.read_text(encoding='utf-8'))!=expected:
        raise ValueError(f"Parent query cache complete identity mismatch: {folder}")
    logits=np.load(raw,mmap_mode='r')
    if logits.shape!=(len(users),audit.d*audit.k) or logits.dtype!=np.float32:
        raise ValueError("Parent query cache shape/dtype mismatch")
    receipt=dict(logits_sha256=sha256(raw),cache_identity_sha256=sha256(meta),
                 users_sha256=array_hash(users),targets_sha256=array_hash(targets),readonly_parent_cache=True)
    return logits,users,targets,receipt


def owned_graph(audit,cloud,mask,tag,frozen):
    freeze_check(frozen)
    digest=hashlib.sha256(cloud.tobytes()+mask.tobytes()).hexdigest()
    key=f'e06_{tag}_{digest[:16]}'
    # Independent keys prevent graph-write collisions with E02/E05/E08.
    graph=audit.graph(cloud,mask,key,EXPERIMENT+'/prepare/'+audit.category+'/'+tag)
    folder=ROOT/'program/cache/graphs'/audit.category/f'seed{audit.seed}'
    raw=folder/(key+'.npy');meta=folder/(key+'.json')
    arr=np.load(raw,mmap_mode='r')
    if arr.shape!=(audit.n,audit.cfg['edges']) or not np.issubdtype(arr.dtype,np.integer) or (arr<0).any() or (arr>=audit.n).any():
        raise ValueError("E06 owned graph shape/ID mismatch")
    return graph,dict(path=str(raw),sha256=sha256(raw),metadata_sha256=sha256(meta),cloud_mask_sha256=digest)


def bootstrap(diff,users,samples,label,primary):
    ids,inverse=np.unique(users,return_inverse=True)
    grouped=np.bincount(inverse,weights=diff)/np.bincount(inverse)
    values,counts=np.unique(grouped,return_counts=True)
    technical=int.from_bytes(hashlib.sha256(label.encode()).digest()[:8],'little')
    rng=np.random.default_rng(technical)
    means=np.empty(samples);chunk=max(16,min(1000,6000000//max(1,len(values))))
    for start in range(0,samples,chunk):
        stop=min(samples,start+chunk)
        weights=rng.multinomial(len(grouped),counts/len(grouped),size=stop-start)
        means[start:stop]=weights@values/len(grouped)
    ci=np.quantile(means,[.025,.975]).tolist();alpha=.05/(PRIMARY_FAMILY*3)
    adjusted=np.quantile(means,[alpha/2,1-alpha/2]).tolist() if primary else None
    def classify(bounds):
        return 'positive_separated' if bounds[0]>0 else ('negative_separated' if bounds[1]<0 else 'directional_or_unresolved')
    return dict(mean=float(grouped.mean()),users=int(len(ids)),queries=len(diff),ci95=ci,claim95=classify(ci),
                primary=primary,primary_family_ci=adjusted,claim_primary=classify(adjusted) if primary else 'exploratory',
                family_size=PRIMARY_FAMILY if primary else None,maximum_looks=3,bootstrap_samples=samples,
                adjusted_alpha=alpha if primary else None,technical_rng_label=label,
                expected_tail_draws=samples*alpha/2 if primary else None,
                uncertainty='paired user clusters conditional on one checkpoint seed; not training uncertainty')


def load_vectors(folder,name):
    keys=('user_id','target_id',*METRICS,'visited','coordinate_evaluations','alternate_winning_top10_count')
    with np.load(folder/(name+'.npz'),allow_pickle=False) as z:return {k:z[k] for k in keys}


def paired_analysis(folder,strategy,seed,frozen,samples):
    names=['shared_static']+[cell_name(strategy,r,p) for r in ROLES for p in PATHS]
    metas={name:read_complete(folder,name) for name in names}
    if any(v is None for v in metas.values()):raise RuntimeError("E06 paired analysis missing cell")
    identity=dict(category=folder.name,strategy=strategy,seed=seed,sources=frozen,bootstrap_samples=samples,
                  raw_cell_sha256={name:v['npz_sha256'] for name,v in metas.items()},primary_family_size=PRIMARY_FAMILY)
    output=folder/'analysis'/strategy;output.mkdir(parents=True,exist_ok=True)
    summary_path=output/'summary.json'
    if summary_path.exists():
        previous=json.loads(summary_path.read_text(encoding='utf-8'))
        if previous['identity']!=identity:raise ValueError("Existing E06 inference identity mismatch")
        if previous.get('complete'):
            for path,digest in previous['artifact_sha256'].items():
                if sha256(output/path)!=digest:raise ValueError("Existing derived E06 artifact hash mismatch")
            return previous
    base=load_vectors(folder,'shared_static');rows=[];hashes={}
    for path in PATHS:
        signal=load_vectors(folder,cell_name(strategy,'signal',path));null=load_vectors(folder,cell_name(strategy,'null',path))
        for v in (signal,null):
            if not np.array_equal(v['user_id'],base['user_id']) or not np.array_equal(v['target_id'],base['target_id']):
                raise ValueError("E06 user/target pairing mismatch")
        raw=dict(user_id=base['user_id'],target_id=base['target_id'])
        for key in (*METRICS,'visited','coordinate_evaluations','alternate_winning_top10_count'):
            raw['signal_'+key]=signal[key];raw['null_'+key]=null[key];raw['static_'+key]=base[key]
            comparisons={'matched_residual':signal[key]-null[key],
                         'signal_static_gain':signal[key]-base[key],'null_static_gain':null[key]-base[key]}
            for kind,diff in comparisons.items():
                raw[kind+'_'+key]=diff
                if key in METRICS:
                    primary=(path=='full' and kind=='matched_residual')
                    label=f'E06|{seed}|{folder.name}|{strategy}|{path}|{kind}|{key}'
                    rows.append(dict(category=folder.name,strategy=strategy,path=path,kind=kind,metric=key,
                                     **bootstrap(diff,base['user_id'],samples,label,primary)))
        np.savez_compressed(output/(path+'.npz'),**raw);hashes[path+'.npz']=sha256(output/(path+'.npz'))
    result=dict(identity=identity,complete=True,contrasts=rows,artifact_sha256=hashes,
                primary_family='32 full-path policy-null comparisons across4 categories/4 strategies/2 metrics, Bonferroni times at most3 looks',
                other_comparisons='exploratory95 bootstrap intervals, all signs retained; no test selection',
                limits=['geometry is learned token proxy, not raw PQ/semantic truth',
                        'score-only fixes static adjacency, but scoring can change traversal',
                        'conditional common-support population and one frozen checkpoint seed'])
    write_json(summary_path,result)
    return result


def run(seed=2024,categories=None,cpu_threads=3,samples=100000):
    import torch
    from rpg_audit import FrozenRPG,evaluate_graph
    if cpu_threads<1 or samples<100000:raise ValueError("Positive CPU limit and at least100000 bootstrap draws required")
    torch.set_num_threads(cpu_threads);torch.backends.cuda.matmul.allow_tf32=False
    categories=categories or list(CATEGORIES)
    if len(set(categories))!=len(categories):raise ValueError("Duplicate category")
    frozen=source_hashes();seed_root=ROOT/'results/E06'/f'seed{seed}';seed_root.mkdir(parents=True,exist_ok=True)
    snapshots=seed_root/'sources';snapshots.mkdir(exist_ok=True)
    for name,digest in frozen.items():
        target=snapshots/name
        if target.exists() and sha256(target)!=digest:raise ValueError("E06 historical source snapshot differs")
        if not target.exists():shutil.copy2(Path(__file__).with_name(name),target)
    write_json(seed_root/'config.json',dict(seed=seed,maximum_seeds=3,strategies=list(STRATEGIES),paths=list(PATHS),
              categories=list(CATEGORIES),cpu_threads=cpu_threads,source_hashes=frozen,bootstrap_samples=samples,
              maximum_coordinates=2,position='last',no_test_tuning=True,primary_family=PRIMARY_FAMILY,
              required_parent_complete_logits=True,total_cells=TOTAL_CELLS))
    report_progress(seed_root,frozen,'resuming')
    for category in categories:
        freeze_check(frozen);audit=FrozenRPG(category,seed);folder=seed_root/category;folder.mkdir(parents=True,exist_ok=True)
        logits,users,targets,inputs=parent_logits(audit)
        report_progress(seed_root,frozen,'train_embedding_preparation',category=category)
        neighbors,text_meta=prepare_text_neighbors(audit,folder/'assets',seed,
            callback=lambda done,total:progress(EXPERIMENT+'/prepare/'+category+'/text_neighbors','exact_train_neighbors',done,total))
        canonical=audit.base[:,None,:].copy();canonical_mask=np.ones((audit.n,1),bool);canonical_mask[0]=False
        static_graph,static_receipt=owned_graph(audit,canonical,canonical_mask,'static',frozen)
        def evaluate(strategy,role,path,cloud,mask,graph,graph_receipt,construction=None):
            freeze_check(frozen)
            name=cell_name(strategy,role,path)
            identity={**audit.identity,'experiment':EXPERIMENT,'strategy':strategy,'role':role,'path':path,
                      'score_cloud_mask_sha256':hashlib.sha256(cloud.tobytes()+mask.tobytes()).hexdigest(),
                      'graph':graph_receipt,'e06_source_hashes':frozen,**inputs,'temperature':audit.temperature,
                      'beam_scale':1.0,'return_k':10,'no_test_tuning':True,'construction':construction}
            previous=read_complete(folder,name,identity)
            if previous is not None:
                report_progress(seed_root,frozen,'matrix',category=category,last_cell=name,reused=True);return
            child=EXPERIMENT+'/cells/'+category+'/'+name
            report_progress(seed_root,frozen,'evaluation',category=category,current_cell=name,
                            current_cell_progress=str(ROOT/'results'/child/'progress.json'))
            torch.cuda.reset_peak_memory_stats()
            vectors,summary=evaluate_graph(audit,logits,users,targets,cloud,mask,graph,
                         mode='max',penalty=0.,experiment=child,label=name,seeds=seed,beam_scale=1.)
            summary.update(dict(torch_cpu_threads=cpu_threads,native_budget=audit.cfg,
                                latency_scope='offline cached-query retrieval; encoder/graph build/online serving excluded'))
            save_cell(folder,name,vectors,summary,identity,audit.n)
            state=report_progress(seed_root,frozen,'matrix',category=category,last_cell=name,reused=False)
            print(f"E06 MATRIX {state['completed_cells']}/{TOTAL_CELLS} {state['percent']:.3f}% {category} {name}",flush=True)
        evaluate('shared','static','static',canonical,canonical_mask,static_graph,static_receipt)
        for strategy in STRATEGIES:
            signal,null,mask,construction=build_coordinate_pair(audit,strategy,seed,neighbor_donors=neighbors)
            construction_identity=dict(source_hashes=frozen,signal_cloud_sha256=array_hash(signal),
                  null_cloud_sha256=array_hash(null),mask_sha256=array_hash(mask),
                  text_embedding_identity=text_meta['identity'] if strategy=='embedding_neighbor' else None)
            stem=folder/(strategy+'_construction')
            if stem.with_suffix('.json').exists():
                prior=json.loads(stem.with_suffix('.json').read_text(encoding='utf-8'))
                if prior['identity']!=construction_identity or sha256(stem.with_suffix('.npz'))!=prior['npz_sha256']:
                    raise ValueError("Existing E06 coordinate construction mismatch")
            else:
                np.savez_compressed(stem.with_suffix('.npz'),signal=signal,null=null,mask=mask,
                    signal_source_donor=np.asarray(construction['signal_source_donor']),
                    null_source_donor=np.asarray(construction['null_source_donor']))
                write_json(stem.with_suffix('.json'),dict(identity=construction_identity,
                    construction=construction,npz_sha256=sha256(stem.with_suffix('.npz'))))
            for role,cloud in (('signal',signal),('null',null)):
                graph,graph_receipt=owned_graph(audit,cloud,mask,strategy+'_'+role,frozen)
                evaluate(strategy,role,'full',cloud,mask,graph,graph_receipt,construction_identity)
                evaluate(strategy,role,'score_only',cloud,mask,static_graph,static_receipt,construction_identity)
                del graph;torch.cuda.empty_cache()
            report_progress(seed_root,frozen,'paired_inference',category=category,strategy=strategy)
            paired_analysis(folder,strategy,seed,frozen,samples)
        del static_graph,audit,logits;torch.cuda.empty_cache()
    state=matrix(seed_root,frozen,verify=True)
    analyses=[];coverage=[]
    for category in CATEGORIES:
        for strategy in STRATEGIES:
            meta=seed_root/category/(strategy+'_construction.json')
            summary=seed_root/category/'analysis'/strategy/'summary.json'
            if meta.exists():
                c=json.loads(meta.read_text(encoding='utf-8'))['construction']
                coverage.append(dict(category=category,strategy=strategy,nonempty=not c['common_support_empty'],
                                     retained=c['retained_shared_recipients'],retention=c['recipient_retention']))
            if summary.exists():
                a=json.loads(summary.read_text(encoding='utf-8'))
                if a.get('complete'):analyses.append(dict(category=category,strategy=strategy))
    nonempty=len(coverage)==len(CATEGORIES)*len(STRATEGIES) and all(c['nonempty'] for c in coverage)
    complete=state['complete'] and len(analyses)==len(CATEGORIES)*len(STRATEGIES) and nonempty
    verification=dict(experiment=EXPERIMENT,study_complete=complete,evaluation_matrix_complete=state['complete'],
                      completed_cells=state['completed_cells'],total_cells=TOTAL_CELLS,
                      paired_analyses_completed=analyses,construction_coverage=coverage,all_common_support_nonempty=nonempty,
                      random_seeds_used=[seed],maximum_seeds=3,source_frozen=True,no_test_tuning=True,
                      primary_family_size=PRIMARY_FAMILY,maximum_looks=3,
                      asset_gap='Original serialized OPQ/PQ index plus original PCA/rotation/codebook parameters not identified; multiple-PQ assignments NOT claimed or filled with heuristic proxy',
                      acceptance='all4 categories x all4 policy/null constructions,68 cells,paired analyses,valid ownership/masks and nonempty common support; signs retained',
                      hypothesis_support='read actual paired confidence intervals; completion does not guarantee positive residual',created_utc=utc())
    write_json(seed_root/'verification.json',verification)
    lines=['# E06 Audit Summary','',
           f" cell {state['completed_cells']}/{TOTAL_CELLS} {complete} ",
           ' baseline multiple-PQ ',
           'PCA64 fit pop>0 / ID/ hash PCA cosine 3072 ',
           ' null recipient source pop/support bins learned geometry strata alias ',
           'full score-only score-only ',
           ' 32 full-path policy-null 3 look 95%CI seed ','',
           '| Category | Strategy | Role | Path | NDCG@10 | Recall@10 | Visited | Work |',
           '|---|---|---|---|---:|---:|---:|---:|']
    for row in state['rows']:
        lines.append(f"| {row['category']} | {row['strategy']} | {row['role']} | {row['path']} | {row['ndcg@10']:.7f} | {row['recall@10']:.7f} | {row['mean_visited']:.2f} | {row['mean_coordinate_evaluations']:.2f} |")
    lines+=['',' ID/target/pred/metrics/alias use/visited/work/hash cell npz/json common-support balance construction CI analysis ',verification['asset_gap']]
    (seed_root/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    report_progress(seed_root,frozen,'complete' if complete else 'partial_or_unmet',study_complete=complete)
    print(json.dumps(verification,ensure_ascii=False),flush=True)
    return verification


def fixture():
    rng=np.random.default_rng(701);n,d,k=385,3,64
    base=np.zeros((n,d),dtype=np.int64)
    for i in range(1,n):base[i]=[i//64,i%7,i%64]
    pop=10+np.arange(n)%19;pop[np.arange(n)%19==0]=0;pop[0]=0
    support=5+np.arange(n)%11;support[0]=0
    bins=np.c_[np.arange(n)%3,np.arange(n)%2]
    eligible=np.flatnonzero(pop>0)
    incoming=[Counter() for _ in range(n)]
    for i in eligible:
        for donor in rng.choice(eligible,size=5,replace=False):incoming[i][int(donor)]=int(rng.integers(2,12))
    token=rng.normal(size=(d,k,12));token/=np.linalg.norm(token,axis=-1,keepdims=True)
    sims=(token@token.transpose(0,2,1)+1)/2
    text=rng.normal(size=(len(eligible),8));text/=np.linalg.norm(text,axis=1,keepdims=True)
    neighbors=exact_neighbors(text,eligible,n,64)
    audit=SimpleNamespace(base=base,n=n,d=d,k=k,pop=pop,support=support,bins=bins,incoming=incoming,sims=sims)
    result={}
    for strategy in STRATEGIES:
        signal,null,mask,meta=build_coordinate_pair(audit,strategy,2024,neighbor_donors=neighbors)
        signal2,null2,mask2,_=build_coordinate_pair(audit,strategy,2024,neighbor_donors=neighbors)
        assert np.array_equal(signal,signal2) and np.array_equal(null,null2) and np.array_equal(mask,mask2)
        assert not mask[0].any() and mask[1:,0].all() and meta['retained_shared_recipients']>0
        occupied={tuple(base[i]):{i} for i in range(1,n)}
        for cloud in (signal,null):
            for i in np.flatnonzero(mask[:,1]):
                code=tuple(cloud[i,1]);assert not occupied.get(code,set())-{int(i)}
                occupied.setdefault(code,set()).add(int(i))
                assert np.sum(cloud[i,1]!=base[i])==1 and cloud[i,1,-1]!=base[i,-1]
        assert not mask[pop==0,1].any()
        result[strategy]=dict(retained=meta['retained_shared_recipients'],retention=meta['recipient_retention'],
                              exact_source_bins=meta['exact_source_pop_support_bin_match'],geometry_strata=meta['geometry']['exact_stratum_match'])
    mean,c,s,f=fit_train_pca(np.arange(120,dtype=np.float32).reshape(10,12)+rng.normal(size=(10,12)),2024,4)
    assert mean.shape==(12,) and c.shape==(4,12) and len(s)==4 and 0<=f<=1.00001
    # Brute-force tie/ownership order of the exact nearest-neighbor algorithm.
    tiny=np.array([[1.,0.],[1.,0.],[0.,1.],[-1.,0.]],dtype=np.float32)
    nn=exact_neighbors(tiny,np.array([1,2,3,4]),5,2)
    assert np.array_equal(nn[1:],[ [2,3],[1,3],[1,2],[3,1] ])
    ci=bootstrap(np.array([1.,-1.,.5,.5]),np.array(['a','a','b','b']),20000,'fixture',False)
    assert ci['users']==2 and ci['mean']==.25
    return dict(passed=True,evidence_type='engineering numerical fixture only, not E06 results',
                four_constructions=result,owner_legal=True,exact_common_masks_and_bins=True,
                deterministic_same_seed=True,train_eligible_only=True,pca_shapes=True,
                exact_neighbors_stable_tie_check=True,user_cluster_bootstrap=True,physical_cells=TOTAL_CELLS)


def write_design():
    test=fixture()
    design=dict(experiment=EXPERIMENT,status='runner_prepared_fixture_verified_not_started',ready=True,
                executable_fixture_verified=True,performance_experiment_complete=False,sources=source_hashes(),
                cli='python e06_constructions.py --seed 2024 --cpu-threads 3 [--category Beauty ...]',
                prerequisite='READ-ONLY parent complete test logits identity for each category; do not schedule before ready cache',
                categories=CATEGORIES,strategies=list(STRATEGIES),paths=list(PATHS),roles=list(ROLES),
                maximum_coordinates=2,edit_position='last',physical_cells=TOTAL_CELLS,
                protocol=dict(transition='top5 train predecessor count>=2; aggregate token votes; deterministic source anchor',
                              static_pool='rank suffix tokens by train-catalog occurrence counts, then tokenID; source smallest matching donorID',
                              embedding='existing text-embedding-3-large float32 ID-ordered asset; train pop>0-only PCA64, oversampling16,1 power iteration; exact top64 PCA-cosine donors',
                              diversity='same top5 transition candidates, maximize learned-token distance from canonical; M2 only',
                              null='exact signal-source pop/support bins and learned-cosine-distance quintile; same recipient/m_i/position; exclude actual signal donor/token; no unmatching fallback',
                              ownership='canonical and signal-alias namespace reserved; reject other full-code owner and cross-item alias collision; never rebind donor complete code',
                              common_support='first legal fixed policy candidate; when no matched null, both policies lose alias; report retention',
                              pca='fit train only, save mean/components/singulars/fitIDs/variance/sha; not original frozen quantizer PCA',
                              tuning='all policy/budget/hyperparameters fixed; all test outcomes retained'),
                caching='owned e06 graph keys perstrategy/role; query logits read-only; hash/identity checked before skipping complete cell',
                primary_family=dict(size=PRIMARY_FAMILY,maximum_looks=3,alpha=.05,membership='all4categories x4strategies x2metrics full policy-null residual; score-only/static gains exploratory'),
                resource=dict(cpu_threads_default=3,native_beam_scale=1.,native_edges_steps=True,return_k=10),
                asset_gap=dict(serialized_original_OPQ_PQ_index_identified=False,original_quantizer_PCA_rotation_codebook_parameters_identified=False,
                               multiple_PQ_assignments_available=False,
                               requirement='original serialized FAISS OPQ/PQ index plus original preprocessing/rotation/codebooks required for exact frozen-codebook multiple assignments',
                               no_proxy_baseline_claim=True),
                limitations=['genuine heuristics, not published complete baseline reproductions',
                             'source/support/geometry strata are coarse; raw continuous balance always reported',
                             'text/PQ learned similarities are proxies, not semantic ground truth',
                             'one checkpoint conditional user CI is not training uncertainty',
                             'common-support loss changes estimand; all nonempty checks required for completed evidence'],
                acceptance='all4 categories,4paired constructions,68 raw cells,all CI/ownership/hash checks; fixture is not performance evidence',fixture=test)
    write_json(ROOT/'results/E06/design.json',design)
    return design


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,default=2024)
    p.add_argument('--category',choices=list(CATEGORIES),action='append');p.add_argument('--cpu-threads',type=int,default=3)
    p.add_argument('--bootstrap-samples',type=int,default=100000);p.add_argument('--design-only',action='store_true')
    a=p.parse_args()
    if a.design_only:print(json.dumps(write_design(),ensure_ascii=False))
    else:run(a.seed,a.category,a.cpu_threads,a.bootstrap_samples)
