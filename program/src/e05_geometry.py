"""E05 full four-category graph/geometry control audit, one complete seed before stop."""
import argparse, json, hashlib
import numpy as np
import torch
from common import ROOT,CATEGORIES,SEEDS,write_json,progress,sha256
from rpg_audit import FrozenRPG,evaluate_graph
from e02_matrix import save_cell,existing
from e05_matched_controls import build_matched_control

def run(seed=2024,categories=None):
    torch.set_num_threads(3);rows=[];done=0;cats=categories or list(CATEGORIES)
    total=5*len(cats)
    for cat in cats:
        a=FrozenRPG(cat,seed);logits,users,targets=a.cache_logits('test','E05')
        base=a.base[:,None,:];base_mask=np.ones((a.n,1),bool);base_mask[0]=False
        static_graph=a.graph(base,base_mask,'m1_static','E05')
        clouds,mask,construction=a.cloud_families(2)
        control,shared,balance=build_matched_control(a,clouds['transition'],mask,static_graph.cpu().numpy(),a.d-1,seed)
        folder=ROOT/'results/E05'/f'seed{seed}'/cat
        write_json(folder/'balance.json',balance)
        np.savez_compressed(folder/'clouds.npz',signal=clouds['transition'],geometry_graph_null=control,mask=shared)
        if shared[:,1:].sum()==0:raise ValueError(f'No common support for E05 {cat}; retain unmet result')
        cases=[('static','full',base,base_mask,static_graph)]
        for policy,cloud in [('signal',clouds['transition']),('geometry_graph_null',control)]:
            cloud_graph=a.graph(cloud,shared,f'e05_{policy}','E05')
            cases+=[(policy,'score-only',cloud,shared,static_graph),(policy,'full',cloud,shared,cloud_graph)]
        for policy,path,cloud,m,graph in cases:
            name=f'{policy}_{path}_test';identity={**a.identity,'experiment':'E05','policy':policy,'path':path,
                'builder_sha256':sha256(ROOT/'program/src/e05_matched_controls.py'),
                'cloud_mask_sha256':hashlib.sha256(cloud.tobytes()+m.tobytes()).hexdigest()}
            summary=existing(folder,name,identity)
            if summary is None:
                vectors,summary=evaluate_graph(a,logits,users,targets,cloud,m,graph,experiment='E05',label=name)
                save_cell(folder,name,vectors,summary,identity)
            rows.append(dict(category=cat,policy=policy,path=path,**summary));done+=1
            progress('E05','matrix',done,total,last_cell=f'{cat}/{name}')
            write_json(ROOT/'results/E05/matrix.json',dict(rows=rows,completed_cells=done,total_cells=total))
        del a;torch.cuda.empty_cache()
    write_json(ROOT/'results/E05/verification.json',dict(status='executed_pending_statistical_summary',accepted=False,
        full_matrix_complete=done==total,cells=done,total=total,seeds_executed=[seed],
        scope='Common-support subset, exact source bins and learned-token geometry strata; raw PQ Euclidean geometry not established'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,default=2024)
    p.add_argument('--category',action='append',choices=list(CATEGORIES));args=p.parse_args();run(args.seed,args.category)
