"""E07 every OPQ/PQ digit plus random position, on common editable recipient set."""
import argparse,hashlib
from collections import defaultdict
import numpy as np
import torch
from common import ROOT,CATEGORIES,SEEDS,write_json,progress
from rpg_audit import FrozenRPG,evaluate_graph
from general_graph import graph
from e02_matrix import save_cell,existing

def run(seed=2024,categories=None):
    torch.set_num_threads(3);done=0;rows=[];cats=categories or list(CATEGORIES)
    total=sum(4*(CATEGORIES[c]['digits']+1)+1 for c in cats)
    for cat in cats:
        a=FrozenRPG(cat,seed);logits,users,targets=a.cache_logits('test','E07')
        eligible=np.ones(a.n,bool);eligible[0]=False
        rng=np.random.default_rng(seed);random_pos=rng.integers(a.d,size=a.n)
        random_clouds={p:np.repeat(a.base[:,None,:],2,axis=1) for p in ('transition','context','global','support')}
        for pos in range(a.d):
            clouds,mask,build=a.cloud_families(2,pos);eligible&=mask[:,1]
            pick=random_pos==pos
            for p in clouds:random_clouds[p][pick,1]=clouds[p][pick,1]
        if not eligible.any():raise ValueError(f'No common editable recipients across all positions: {cat}')
        shared=np.zeros((a.n,2),bool);shared[1:,0]=True;shared[:,1]=eligible
        folder=ROOT/'results/E07'/f'seed{seed}'/cat
        requested=int(eligible.sum())
        # Different edited positions can collide after mixing individually legal clouds.
        # Drop every conflicted recipient from the entire predeclared position family.
        conflicts=set()
        for policy,cloud in random_clouds.items():
            owners=defaultdict(set)
            for i in np.flatnonzero(eligible):owners[tuple(cloud[i,1])].add(int(i))
            for ids in owners.values():
                if len(ids)>1:conflicts.update(ids)
        if conflicts:eligible[list(conflicts)]=False
        shared[:,1]=eligible
        if not eligible.any():raise ValueError('No legal common recipients after random-position owner validation')
        write_json(folder/'eligibility.json',dict(common_recipients=int(eligible.sum()),catalog=a.n-1,
            fraction=float(eligible.sum()/(a.n-1)),positions=list(range(a.d)),train_only=True,
            before_mixed_position_ownership=requested,mixed_position_conflict_recipients=len(conflicts),
            collision_rule='all conflicted recipients excluded from every position and policy'))
        base=a.base[:,None,:];bm=np.zeros((a.n,1),bool);bm[1:]=True
        static=graph(a,base,bm,'m1_static','E07')
        def cases():
            yield 'static',{'static':base}
            # Rebuild the deterministic train-only clouds one position at a time.
            # This preserves the original comparison and bounds host memory.
            for pos in range(a.d):
                c,_,_=a.cloud_families(2,pos)
                yield str(pos),c
            yield 'random-per-item',random_clouds
        for position,clouds in cases():
            for policy,cloud in clouds.items():
                m=bm if policy=='static' else shared
                adjacency=static if policy=='static' else graph(a,cloud,m,f'e07_{position}_{policy}','E07')
                name=f'position{position}_{policy}_test';identity={**a.identity,'experiment':'E07','position':position,
                    'policy':policy,'common_mask_hash':hashlib.sha256(m.tobytes()).hexdigest(),
                    'cloud_hash':hashlib.sha256(cloud.tobytes()).hexdigest()}
                summary=existing(folder,name,identity)
                if summary is None:
                    vectors,summary=evaluate_graph(a,logits,users,targets,cloud,m,adjacency,experiment='E07',label=name)
                    save_cell(folder,name,vectors,summary,identity)
                rows.append(dict(category=cat,position=position,policy=policy,**summary));done+=1
                progress('E07','matrix',done,total,last_cell=f'{cat}/{name}')
                write_json(ROOT/'results/E07/matrix.json',dict(rows=rows,completed_cells=done,total_cells=total))
        del a;torch.cuda.empty_cache()
    write_json(ROOT/'results/E07/verification.json',dict(status='executed_pending_statistical_summary',accepted=False,
        complete=done==total,cells=done,total=total,seeds_executed=[seed],
        claims='Digit-dependent contrasts and CIs; similar point estimates do not establish equivalence'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,default=2024)
    p.add_argument('--category',action='append',choices=list(CATEGORIES));args=p.parse_args();run(args.seed,args.category)
