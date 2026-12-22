"""E16 train-only donor reuse caps and diversity prototypes with own matched nulls."""
import argparse,json,hashlib
from collections import Counter,defaultdict
import numpy as np
import torch
from common import ROOT,CATEGORIES,SEEDS,write_json,sha256,progress
from rpg_audit import FrozenRPG,evaluate_graph
from explicit_donor_controls import build_control
from e02_matrix import existing,save_cell
from coordinate_builders import learned_distance
from evidence import owner_check,verify_cell,paired,METRICS

PROTOTYPES=[('receipt',2,None,False),('reuse_cap2',2,2,False),('reuse_cap10',2,10,False),('diversity4',4,None,True)]

def construct(a,maximum,cap,diverse,seed):
    pos=a.d-1;rng=np.random.default_rng(seed);dist=learned_distance(a,pos)
    signal=np.repeat(a.base[:,None,:],maximum,axis=1);mask=np.zeros((a.n,maximum),bool);mask[1:,0]=True
    owners=defaultdict(set)
    for i in range(1,a.n):owners[tuple(a.base[i])].add(i)
    usage=Counter();donors=np.zeros((a.n,maximum),np.int64);rejected=Counter()
    for i in rng.permutation(np.arange(1,a.n)):
        choices=[(int(j),int(c)) for j,c in sorted(a.incoming[i].items(),key=lambda q:(-q[1],q[0])) if c>=2 and a.pop[j]>0][:64]
        used={int(a.base[i,pos])}
        for slot in range(1,maximum):
            ranked=[]
            for j,count in choices:
                if cap is not None and usage[j]>=cap:rejected['reuse_cap']+=1;continue
                token=int(a.base[j,pos]);alt=a.base[i].copy();alt[pos]=token
                if token in used or owners[tuple(alt)]-{int(i)}:continue
                diversity=float(min(dist[token,v] for v in used))
                ranked.append((diversity if diverse else count,count,-j,j,alt))
            if not ranked:break
            _,_,_,j,alt=max(ranked,key=lambda x:x[:3])
            signal[i,slot]=alt;mask[i,slot]=True;donors[i,slot]=j;usage[j]+=1
            used.add(int(alt[pos]));owners[tuple(alt)].add(int(i))
    owner_check(a.base,signal,mask)
    if cap is not None and any(v>cap for v in usage.values()):raise ValueError('Donor cap not actually enforced')
    meta=dict(maximum=maximum,donor_reuse_cap=cap,diversity_selection=diverse,train_only=True,
      cap_scope='total accepted alias allocations per training predecessor donor across the catalog',
      reuse_histogram=dict(Counter(usage.values())),max_donor_reuse=max(usage.values(),default=0),
      donors_hash=hashlib.sha256(donors.tobytes()).hexdigest(),rejections=dict(rejected),
      not_test_selected=True)
    return signal,mask,meta,donors

def run(seed=2024):
    torch.set_num_threads(3);root=ROOT/'results/E16';rows=[];contrasts=[];done=0;total=68
    source=sha256(__file__)
    plan=json.loads((root/'design.json').read_text())
    if not plan.get('ready') or plan['source_sha256']!=source or plan['explicit_control_sha256']!=sha256(ROOT/'program/src/explicit_donor_controls.py') or plan['frozen_balance_helpers_sha256']!=sha256(ROOT/'program/src/e05_matched_controls.py') or plan['coordinate_helpers_sha256']!=sha256(ROOT/'program/src/coordinate_builders.py'):
        raise ValueError('E16 source/design contract changed')
    for cat in CATEGORIES:
        a=FrozenRPG(cat,seed);logits,users,targets=a.cache_logits('test','E16');folder=root/f'seed{seed}'/cat;folder.mkdir(parents=True,exist_ok=True)
        base=a.base[:,None,:];bm=np.ones((a.n,1),bool);bm[0]=False;static=a.graph(base,bm,'e16_static','E16')
        cases=[('static','base','full',base,bm,static)];balanced={}
        for tag,m,cap,diverse in PROTOTYPES:
            signal,mask,meta,donors=construct(a,m,cap,diverse,seed)
            null,shared,balance,raw=build_control(a,signal,mask,static.cpu().numpy(),a.d-1,seed,donors,cap)
            owner_check(a.base,signal,shared);owner_check(a.base,null,shared)
            raw_path=folder/(tag+'_clouds.npz')
            np.savez_compressed(raw_path,base=a.base,signal=signal,null=null,mask=shared,**raw)
            balanced[tag]=dict(prototype=meta,matched_control=balance,raw_path=str(raw_path),raw_sha256=sha256(raw_path))
            for role,cloud in [('signal',signal),('null',null)]:
                graph=a.graph(cloud,shared,f'e16_{tag}_{role}','E16')
                cases.extend([(tag,role,'full',cloud,shared,graph),(tag,role,'score_only',cloud,shared,static)])
        write_json(folder/'construction.json',balanced);vectors={}
        for tag,role,path,cloud,mask,graph in cases:
            name=f'{tag}_{role}_{path}';identity={**a.identity,'experiment':'E16','prototype':tag,'role':role,'path':path,
              'source_sha256':source,'control_builder_sha256':sha256(ROOT/'program/src/explicit_donor_controls.py'),
              'frozen_balance_helpers_sha256':sha256(ROOT/'program/src/e05_matched_controls.py'),
              'coordinate_helpers_sha256':sha256(ROOT/'program/src/coordinate_builders.py'),
              'raw_construction_sha256':balanced[tag]['raw_sha256'] if tag!='static' else None,
              'cloud_mask_sha256':hashlib.sha256(cloud.tobytes()+mask.tobytes()).hexdigest()}
            summary=existing(folder,name,identity)
            if summary is None:
                z,summary=evaluate_graph(a,logits,users,targets,cloud,mask,graph,experiment='E16',label=name)
                save_cell(folder,name,z,summary,identity)
            vectors[(tag,role,path)],_=verify_cell(folder,name,a.n)
            rows.append(dict(category=cat,prototype=tag,role=role,path=path,**summary));done+=1
            write_json(root/'matrix.json',dict(completed_cells=done,total_cells=total,rows=rows));progress('E16','matrix',done,total)
        tail=a.pop[targets]<=np.quantile(a.pop[1:],[.5])[0]
        for tag,_,_,_ in PROTOTYPES:
            for path in ('full','score_only'):
                for metric in METRICS:
                    left,right=vectors[(tag,'signal',path)],vectors[(tag,'null',path)]
                    for group,selected in [('all',np.ones(len(users),bool)),('train_pop_tail',tail)]:
                        if not selected.any():continue
                        aa={k:v[selected] for k,v in left.items()};bb={k:v[selected] for k,v in right.items()}
                        contrasts.append(dict(category=cat,prototype=tag,path=path,group=group,
                          **paired(aa,bb,metric,f'{cat}/{tag}/{path}/{group}/{metric}',128)))
        write_json(root/'paired_analysis.json',dict(contrasts=contrasts,tail_definition='train catalog median event popularity',
                 caution='prototype-vs-own-matched-null effects; overall positive gain does not establish tail recovery'))
        del a,vectors;torch.cuda.empty_cache()
    write_json(root/'verification.json',dict(accepted=done==total,status='accepted_measured_prototype_audit',
       cells=done,total=total,seeds_executed=[seed],source_sha256=source,
       positive_results_not_required=True,donor_caps_actually_enforced=True,negative_results_retained=True))

def fixture():
    from types import SimpleNamespace
    rng=np.random.default_rng(721);n,d,k=128,4,16;base=rng.integers(k,size=(n,d));base[0]=0
    e=rng.normal(size=(k,16));e/=np.linalg.norm(e,axis=1)[:,None]
    incoming=[Counter()]+[Counter({int(j):int(c) for j,c in zip(rng.choice(np.arange(1,n),30,replace=False),rng.integers(2,8,30))}) for _ in range(n-1)]
    a=SimpleNamespace(base=base,n=n,d=d,k=k,pop=np.r_[0,np.ones(n-1,int)],bins=np.zeros((n,2),int),
      support=np.array([sum(c.values()) for c in incoming]),sims=np.stack([.5*(e@e.T+1)]*d),
      incoming=incoming)
    adjacency=np.zeros((n,3),np.int64)
    for i in range(1,n):adjacency[i]=[(i-2)%(n-1)+1,i,i%(n-1)+1]
    checks=[]
    for tag,m,cap,diverse in PROTOTYPES:
        cloud,mask,meta,donors=construct(a,m,cap,diverse,2024);owner_check(base,cloud,mask)
        null,shared,balance,raw=build_control(a,cloud,mask,adjacency,d-1,2024,donors,cap)
        other,om,_,od=construct(a,m,cap,diverse,2024)
        if not np.array_equal(cloud,other) or not np.array_equal(mask,om) or not np.array_equal(donors,od):raise AssertionError('Prototype nondeterministic')
        usage=Counter(raw['actual_source_donors'][shared & (np.arange(m)[None,:]>0)].tolist())
        if cap is not None and max(usage.values(),default=0)>cap:raise AssertionError('Retained source cap not recomputable')
        if not balance['geometry']['exact_all_slot_pair_bins'] or not balance['source_bins_exact']:raise AssertionError('Actual matched control failed')
        checks.append(dict(prototype=tag,cap_pass=cap is None or meta['max_donor_reuse']<=cap,
            retained_cap_pass=cap is None or max(usage.values(),default=0)<=cap,
            actual_sources_preserved=np.array_equal(raw['actual_source_donors'],donors),
            exact_geometry_pairs=balance['geometry']['exact_all_slot_pair_bins'],
            valid_aliases=int(mask[:,1:].sum()),matched_aliases=int(shared[:,1:].sum())))
    design=dict(ready=True,cpu_fixture=checks,source_sha256=sha256(__file__),
       total_cells=68,prototypes=PROTOTYPES,seed_cap=3,fixture_not_paper_evidence=True,
        explicit_control_sha256=sha256(ROOT/'program/src/explicit_donor_controls.py'),
        frozen_balance_helpers_sha256=sha256(ROOT/'program/src/e05_matched_controls.py'),
        coordinate_helpers_sha256=sha256(ROOT/'program/src/coordinate_builders.py'),
        actual_sources_saved=True,original_and_common_masks_saved=True,within_cloud_geometry_matched=True)
    write_json(ROOT/'results/E16/design.json',design)
    print(json.dumps(dict(ready=True,checks=checks)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,default=2024);p.add_argument('--design-only',action='store_true')
    args=p.parse_args();fixture() if args.design_only else run(args.seed)
