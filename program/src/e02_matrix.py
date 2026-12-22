"""E02 complete frozen-checkpoint variable-size/calibration matrix, resumable per cell."""
import argparse, json, time, traceback, sys
from pathlib import Path
import numpy as np
import torch
from common import ROOT, CATEGORIES, SEEDS, write_json, receipt, progress, sha256, utc
from rpg_audit import FrozenRPG, evaluate_graph, validate_padding

def save_cell(folder, name, vectors, summary, identity):
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/(name+'.npz'); tmp=folder/(name+'.partial.npz')
    np.savez_compressed(tmp,**vectors); tmp.replace(path)
    write_json(folder/(name+'.json'),dict(summary=summary,identity=identity,npz_sha256=sha256(path),created_utc=utc()))

def existing(folder,name,identity):
    p=folder/(name+'.json'); n=folder/(name+'.npz')
    if not p.exists() or not n.exists(): return None
    value=json.loads(p.read_text(encoding='utf-8'))
    if value['identity']!=identity or value['npz_sha256']!=sha256(n):
        raise ValueError(f'Existing cell provenance mismatch {p}')
    return value['summary']

def run(seed=2024, categories=None, max_sizes=(1,2,4,8), modes=('max','penalized_max','logsumexp','mean'),
        experiment='E02', position=None, scoring_only=False):
    torch.set_num_threads(10); torch.backends.cuda.matmul.allow_tf32=False
    categories=categories or list(CATEGORIES); rows=[]; finished=0
    total=len(categories)*(1+sum(4*len(modes) for m in max_sizes if m>1))
    validate_padding()
    for category in categories:
        audit=FrozenRPG(category,seed)
        lane='score-only' if scoring_only else 'full-path'
        folder=ROOT/'results'/experiment/f'seed{seed}'/lane/category
        cache={s:audit.cache_logits(s,experiment) for s in ('val','test')}
        clouds,mask,build=audit.cloud_families(maximum=max(max_sizes),position=position)
        write_json(folder/'construction.json',dict(identity=audit.identity,**build))
        np.savez_compressed(folder/'clouds.npz',mask=mask,base=audit.base,**clouds)
        for maximum in max_sizes:
            if maximum==1:
                pairs=[('static','max')]
            else: pairs=[(p,mode) for p in clouds for mode in modes]
            for policy,mode in pairs:
                cloud=(clouds['transition'] if policy=='static' else clouds[policy])[:,:maximum]
                valid=mask[:,:maximum]
                key=f'm{maximum}_{policy}'
                identity={**audit.identity,"experiment":experiment,"maximum":maximum,"policy":policy,"mode":mode,
                          "position":position,"path":"score-only-static-graph" if scoring_only else "full-path",
                          "mask_cloud_hash":__import__('hashlib').sha256(cloud.tobytes()+valid.tobytes()).hexdigest(),
                          "lambda_grid":[0.,.01,.05,.1,.2],"selection":"validation NDCG@10; ties choose smallest lambda"}
                name=f'{key}_{mode}_test';summary=existing(folder,name,identity)
                if summary is None:
                    graph_cloud=cloud if not scoring_only else audit.base[:,None,:]
                    graph_mask=valid if not scoring_only else np.ones((audit.n,1),bool)
                    graph_mask[0]=False
                    graph=audit.graph(graph_cloud,graph_mask,key if not scoring_only else 'static',experiment)
                    penalties=[0.,.01,.05,.1,.2] if mode=='penalized_max' else [0.]
                    val_results=[]
                    for lam in penalties:
                        vn=f'{key}_{mode}_lambda{lam:g}_val';vi={**identity,"split":"val","lambda":lam}
                        vs=existing(folder,vn,vi)
                        if vs is None:
                            vv,vs=evaluate_graph(audit,*cache['val'],cloud,valid,graph,mode,lam,experiment,vn)
                            save_cell(folder,vn,vv,vs,vi)
                        val_results.append((vs['ndcg@10'],-lam,lam))
                    chosen=max(val_results)[2]
                    vectors,summary=evaluate_graph(audit,*cache['test'],cloud,valid,graph,mode,chosen,experiment,name)
                    summary['selected_lambda']=chosen
                    save_cell(folder,name,vectors,summary,identity)
                rows.append(dict(category=category,maximum=maximum,policy=policy,mode=mode,**summary))
                finished+=1
                progress(experiment,'matrix',finished,total,seed=seed,last_cell=name,
                         experimental_units='complete test cells; excludes cache/graph preparation')
                write_json(ROOT/'results'/experiment/f'seed{seed}'/(lane+'_matrix.json'),dict(rows=rows,completed_cells=finished,total_cells=total))
                print(f'MATRIX {experiment} {finished}/{total} {100*finished/total:.3f}%',flush=True)
        del audit; torch.cuda.empty_cache()
    summary=dict(experiment=experiment,seed=seed,completed_cells=finished,total_cells=total,
                 complete=finished==total,padding_invariance=True,random_seeds_used=[seed],
                 max_model_seeds=3,acceptance='full matrix with valid masks, identities and paired per-user outputs; signs retained',
                 training_uncertainty='single frozen checkpoint seed, conditional inference only',
                 hypothesis_support='evaluate paired differences; completion is not guaranteed positive performance')
    write_json(ROOT/'results'/experiment/f'seed{seed}'/(lane+'_execution.json'),summary)
    print(json.dumps(summary),flush=True)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,default=2024)
    p.add_argument('--category',choices=list(CATEGORIES),action='append');p.add_argument('--maximum',type=int,action='append')
    p.add_argument('--lane',choices=['full-path','score-only','both'],default='both')
    args=p.parse_args()
    if args.lane in ('full-path','both'): run(args.seed,args.category,tuple(args.maximum) if args.maximum else (1,2,4,8))
    if args.lane in ('score-only','both'): run(args.seed,args.category,(2,8),('max','penalized_max'),scoring_only=True)
