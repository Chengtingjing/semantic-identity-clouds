"""Read-only trained checkpoints, restricted OOD 2x2 map-swap sensitivity.

Theta original/joint and canonical/learned hard map are crossed, with max pooling
held constant. It is not joint training evidence or a within-checkpoint causal
result. The four-category static/transition interactions receive paired CIs.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from common import ROOT,CATEGORIES,SEEDS,write_json,sha256,progress
from e02_matrix import existing,save_cell
from e13_joint_core import JointModel
from e13_joint_training import (legal_cloud,trained_graph,native_evaluate,validate_vectors,source_records)
import rpg_audit

POLICIES=['static','transition']
THETAS=['original','joint']
MAPS=['canonical','learned']

class Maximum(nn.Module):
    def forward(self,scores,mask):return scores.masked_fill(~mask,-float('inf')).max(-1).values

def design():
    value=dict(experiment='E13',part='restricted_map_swap',ready=True,complete=False,
        categories=list(CATEGORIES),policies=POLICIES,thetas=THETAS,maps=MAPS,cells_per_seed=32,
        common_reducer='max in every crossed cell; distinct estimand from primary learned selector',
        common_budget='native beam, edges and steps; per-item legal alternate recipient intersection across both maps for each policy',
        theta_joint='RPG theta from that policy in learnable_quantizer stage',
        map_learned='actual hard IDs saved from the same real learned quantizer checkpoint',
        interpretation='cross-map frozen scorer sensitivity, including OOD mismatched theta/map combinations; not causal transfer or proof of joint learning',
        interaction='(joint learned-map - joint canonical-map) - (original learned-map - original canonical-map), paired by explicit test user',
        requires='complete E13 primary 40 training and 40 native test cells; never tune on these test comparisons',
        source=[dict(path=__file__,sha256=sha256(__file__)),*source_records()],
        gpu_started=False,completion='results/E13/map_swap/verification.json')
    write_json(ROOT/'results/E13/map_swap/design.json',value);return value

def run(seed,cpu_threads=3):
    torch.set_num_threads(cpu_threads);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    out=ROOT/'results/E13/map_swap'/f'seed{seed}'
    execution=ROOT/'results/E13'/f'seed{seed}'/'execution.json'
    if not execution.exists() or not json.loads(execution.read_text(encoding='utf-8')).get('complete'):
        write_json(out/'pending.json',dict(complete=False,reason='Primary E13 two-stage matrix is incomplete'))
        return dict(complete=False,cells=0,missing_dependency=str(execution))
    if not torch.cuda.is_available():raise RuntimeError('A CUDA device is required for E13 map-swap evaluation')
    rows=[];construction=[];done=0;start=time.perf_counter()
    for category in CATEGORIES:
        audit=rpg_audit.FrozenRPG(category,seed);canonical=audit.base.copy();original_identity=audit.identity.copy()
        original_theta={k:v.detach().cpu().clone() for k,v in audit.model.state_dict().items()}
        query_path=ROOT/'program/cache/e13_queries'/category/f'seed{seed}'/'test_queries.npz'
        qmeta=json.loads(query_path.with_suffix('.json').read_text(encoding='utf-8'))
        if qmeta['npz_sha256']!=sha256(query_path):raise ValueError('Map-swap test query checksum mismatch')
        with np.load(query_path,allow_pickle=False) as z:data={k:np.asarray(z[k]) for k in z.files}
        donor_path=ROOT/'results/E13'/f'seed{seed}'/'construction'/category/'donors.npz'
        donor_meta=json.loads(donor_path.with_suffix('.json').read_text(encoding='utf-8'))
        if donor_meta['npz_sha256']!=sha256(donor_path):raise ValueError('Map-swap donor checksum mismatch')
        with np.load(donor_path,allow_pickle=False) as z:
            original_mask=np.asarray(z['mask']);donors={p:np.asarray(z[p]) for p in POLICIES}
            if not np.array_equal(z['base'],canonical):raise ValueError('Map-swap canonical base differs from train source')
        for policy in POLICIES:
            training_path=ROOT/'results/E13'/f'seed{seed}'/'learnable_quantizer'/category/policy/'training.json'
            train=json.loads(training_path.read_text(encoding='utf-8'));best=Path(train['best_checkpoint'])
            if sha256(best)!=train['best_checkpoint_sha256']:raise ValueError('Joint checkpoint checksum mismatch')
            hard_path=best.parent/'hard_base.npy'
            if sha256(hard_path)!=train['hard_base_sha256']:raise ValueError('Learned hard-map checksum mismatch')
            learned=np.load(hard_path)
            loaded=torch.load(best,map_location='cpu',weights_only=True)
            joint_theta={k.removeprefix('rpg.'):v for k,v in loaded['model'].items() if k.startswith('rpg.')}
            del loaded
            bases=dict(canonical=canonical,learned=learned);clouds={};valids={};diagnostics={}
            for mapping,base in bases.items():
                mask=original_mask.copy()
                if policy=='static':mask[:,1]=False
                clouds[mapping],valids[mapping],diagnostics[mapping]=legal_cloud(base,donors[policy],mask)
            common=valids['canonical']&valids['learned']
            construction.append(dict(category=category,policy=policy,common_recipients=int(common[:,1].sum()),
                per_map=diagnostics,common_mask_sha256=__import__('hashlib').sha256(common.tobytes()).hexdigest()))
            for theta in THETAS:
                audit.model.load_state_dict(original_theta if theta=='original' else joint_theta,strict=True)
                theta_sha=original_identity['checkpoint_sha256'] if theta=='original' else train['best_checkpoint_sha256']
                audit.identity={**original_identity,'checkpoint':original_identity['checkpoint'] if theta=='original' else str(best),
                    'checkpoint_sha256':theta_sha}
                for mapping,base in bases.items():
                    cloud=clouds[mapping];audit.base=base
                    tokens=F.normalize(audit.model.gpt2.wte.weight[1:-1],dim=-1).view(audit.d,256,-1)
                    audit.sims=.5*(torch.bmm(tokens,tokens.transpose(1,2))+1)
                    model=JointModel(audit.model,torch.as_tensor(base,device='cuda'),
                        torch.as_tensor(donors[policy],device='cuda'),torch.as_tensor(common,device='cuda'))
                    model.selector=Maximum();model.eval()
                    graph,graph_receipt=trained_graph(audit,f'map_swap_{theta}_{mapping}',policy,cloud,common)
                    identity=dict(experiment='E13',part='restricted_map_swap',seed=seed,category=category,policy=policy,
                        theta=theta,mapping=mapping,theta_checkpoint_sha256=theta_sha,
                        mapping_sha256=original_identity['quantizer_sha256'] if mapping=='canonical' else train['hard_base_sha256'],
                        graph=graph_receipt,query=qmeta,donor=donor_meta,source_sha256=sha256(__file__),
                        source_helpers=source_records(),reducer='max',OOD_sensitivity_only=True,
                        common_mask_sha256=construction[-1]['common_mask_sha256'])
                    folder=out/category/policy;name=f'{theta}_{mapping}_test';summary=existing(folder,name,identity)
                    if summary is None:
                        vectors,summary=native_evaluate(audit,model,base,cloud,common,graph,data,
                            f'map_swap/{category}/{policy}/{theta}/{mapping}',done,experiment='E13_map_swap',total_units=32)
                        summary['prediction_checks']=validate_vectors(vectors,data,audit.n)
                        save_cell(folder,name,vectors,summary,identity)
                    rows.append(dict(category=category,policy=policy,theta=theta,mapping=mapping,**summary));done+=1
                    progress('E13_map_swap','cell_complete',done,32,category=category,policy=policy,theta=theta,mapping=mapping)
                    del graph,model;torch.cuda.empty_cache()
            del joint_theta
        del audit,original_theta;torch.cuda.empty_cache()
    result=dict(experiment='E13',part='restricted_map_swap',training_seed=seed,complete=done==32,cells=done,total=32,
        new_training_runs=0,accepted=False,status='executed_pending_paired_interaction_summary',
        rows=rows,construction=construction,duration_seconds=time.perf_counter()-start,
        source_sha256=sha256(__file__),interpretation='OOD sensitivity with max pooling held fixed; not proof of causal adaptation or primary joint quantizer training')
    write_json(out/'execution.json',result)
    if result['complete']:write_json(ROOT/'results/E13/map_swap/verification.json',result)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,default=2024)
    p.add_argument('--cpu-threads',type=int,default=3);p.add_argument('--design-only',action='store_true');a=p.parse_args()
    print(json.dumps(design() if a.design_only else run(a.seed,a.cpu_threads),ensure_ascii=False),flush=True)
