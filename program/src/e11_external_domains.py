"""E11 independent RPG training across domains, temporal splits, and catalog scales."""
import argparse,hashlib,json,time,shutil
import numpy as np
import torch
from common import ROOT,RPG_REPO,SEEDS,write_json,sha256,progress
from domain_rpg import load_domain,quantize,make_model,train,DomainAudit,evaluate,training_windows,query_arrays
from e02_matrix import existing,save_cell
from evidence import verify_cell,owner_check,paired,METRICS,array_hash

REGIMES=[(dataset,protocol,fraction) for dataset in ('movielens1m','lastfm2')
         for protocol,fraction in [('per_user_loo',1.),('global_time_80_10_10',1.),
                                   ('global_time_80_10_10',.5),('global_time_80_10_10',.25)]]

def source_files():
    files={name:ROOT/'program/src'/name for name in ('e11_external_domains.py','domain_rpg.py',
        'checkpoint_transaction.py','rpg_audit.py','common.py','e02_matrix.py')}
    files['official_RPG_model.py']=RPG_REPO/'genrec/models/RPG/model.py'
    return files

def frozen_sources():return {name:sha256(path) for name,path in source_files().items()}

def freeze_check(expected):
    if frozen_sources()!=expected:raise ValueError('E11 execution source changed; refuse mixed-source model/cell evidence')

def design():
    # Verify every real prepared split and complete train-side catalog before queueing.
    rows=[]
    for dataset,protocol,fraction in REGIMES:
        data,report,n=load_domain(dataset,protocol,fraction,2024)
        x,y=training_windows(data);vu,vt,vx,vl=query_arrays(data,'val');tu,tt,tx,tl=query_arrays(data,'test')
        if not len(x) or not len(vt) or not len(tt) or n<=100:raise ValueError('Insufficient external split')
        if x.shape!=y.shape or x.shape[1]!=50 or np.any(x>=n) or np.any(y>=n):raise ValueError('External training window mismatch')
        rows.append(dict(**report,train_windows=len(x),val_queries=len(vt),test_queries=len(tt)))
    # Small CPU quantizer fixture exercises actual FAISS packing, unique owners, and roundtrip.
    rng=np.random.default_rng(711)
    fixture={'train':{str(i):rng.choice(np.arange(1,513),64).tolist() for i in range(96)},'val':{},'test':{}}
    # Preserve the earlier source-bound fixture for audit. This new task-owned
    # fixture binds the added official-model provenance; it is not a paper result.
    base,meta=quantize(fixture,513,2024,ROOT/'program/cache/fixtures/e11_pq_provenance_v2')
    mask=np.ones((513,1),bool);mask[0]=False;owner_check(base,base[:,None,:],mask)
    payload=dict(ready=True,real_split_cpu_checks=True,faiss_quantizer_fixture_passed=True,
       fixture_is_not_paper_result=True,regimes=rows,total_trained_systems=8,total_test_cells=40,
       epochs_cap=50,validation_patience=8,seed_cap=3,source_sha256=sha256(__file__),
       domain_source_sha256=sha256(ROOT/'program/src/domain_rpg.py'),
       checkpoint_transaction_sha256=sha256(ROOT/'program/src/checkpoint_transaction.py'),
       official_rpg_model_sha256=sha256(RPG_REPO/'genrec/models/RPG/model.py'),source_hashes=frozen_sources(),
       controls='four M2 policies share capacity/recipient within each independently frozen domain system',
       claims='domain/scale/protocol sensitivity; separately trained systems are not index-only effects')
    write_json(ROOT/'results/E11/design.json',payload);print(json.dumps(dict(ready=True,systems=8,test_cells=40)))

def run(seed=2024):
    torch.set_num_threads(10);torch.manual_seed(seed);np.random.seed(seed)
    root=ROOT/'results/E11';source=sha256(__file__);frozen=frozen_sources();rows=[];contrasts=[];done=0;total=40
    source_folder=root/f'seed{seed}'/'sources';source_folder.mkdir(parents=True,exist_ok=True)
    for name,path in source_files().items():
        target=source_folder/name
        if target.exists() and sha256(target)!=frozen[name]:raise ValueError('Existing E11 source snapshot differs; preserve old evidence')
        if not target.exists():shutil.copy2(path,target)
    write_json(root/f'seed{seed}'/'config.json',dict(seed=seed,total_cells=40,trained_systems=8,
        source_hashes=frozen,maximum_seeds=3,no_test_tuning=True))
    for dataset,protocol,fraction in REGIMES:
        freeze_check(frozen)
        tag=f'{dataset}_{protocol}_catalog{int(fraction*100)}';folder=root/f'seed{seed}'/tag;folder.mkdir(parents=True,exist_ok=True)
        torch.manual_seed(seed)
        data,report,n=load_domain(dataset,protocol,fraction,seed);write_json(folder/'data_protocol.json',report)
        base,q=quantize(data,n,seed,folder/'quantizer');model,config=make_model(base)
        write_json(folder/'model_config.json',config);training=train(model,base,data,folder/'model',seed)
        identity=dict(domain_report_sha256=sha256(folder/'data_protocol.json'),quantizer_sha256=q['sha256'],
                      training_receipt_sha256=sha256(folder/'model/training.json'),base_code_sha256=array_hash(base))
        a=DomainAudit(tag,data,base,model,config,folder/'model/best.pth',identity,seed)
        logits,users,targets=a.cache_logits('test');bm=np.ones((n,1),bool);bm[0]=False
        test_logits_sha256=sha256(logits.filename)
        clouds,mask,construction=a.cloud_families(2,position=0)
        write_json(folder/'construction.json',dict(**construction,edited_position=0,
                  owner_suffix_is_not_edited=True,training=training['identity'],heldout_queries=len(users)))
        np.savez_compressed(folder/'clouds.npz',base=base,mask=mask,**clouds)
        cloud_snapshot_sha256=sha256(folder/'clouds.npz')
        vectors={}
        for policy,cloud in [('static',base[:,None,:]),*clouds.items()]:
            freeze_check(frozen)
            valid=bm if policy=='static' else mask;owner_check(base,cloud,valid)
            graph=a.graph(cloud,valid,f'e11_{policy}','E11')
            graph_path=ROOT/'program/cache/graphs'/tag/f'seed{seed}'/f'e11_{policy}.npy'
            name=policy+'_test';ident={**a.identity,'experiment':'E11','policy':policy,'runner_sha256':source,
               'cloud_mask_sha256':hashlib.sha256(cloud.tobytes()+valid.tobytes()).hexdigest(),
               'e11_source_hashes':frozen,'graph_sha256':sha256(graph_path),
               'graph_metadata_sha256':sha256(graph_path.with_suffix('.json')),
               'test_logits_sha256':test_logits_sha256,'cloud_snapshot_sha256':cloud_snapshot_sha256}
            summary=existing(folder,name,ident)
            if summary is None:
                z,summary=evaluate(a,logits,users,targets,cloud,valid,graph,name)
                freeze_check(frozen)
                save_cell(folder,name,z,summary,ident)
            vectors[policy],_=verify_cell(folder,name,n)
            rows.append(dict(system=tag,policy=policy,**summary));done+=1
            write_json(root/'matrix.json',dict(completed_cells=done,total_cells=total,rows=rows));progress('E11','matrix',done,total,last_cell=f'{tag}/{policy}')
        for null in ('static','context','global','support'):
            for metric in METRICS:
                contrasts.append(dict(system=tag,null=null,**paired(vectors['transition'],vectors[null],metric,f'{tag}/{null}/{metric}',64)))
        write_json(root/'paired_analysis.json',dict(contrasts=contrasts,all_systems_distinct=True,
          no_metric_pooling_across_tasks=True,user_and_event_weighted_estimands_separated=True))
        del model,a,vectors,logits;torch.cuda.empty_cache()
    freeze_check(frozen)
    write_json(root/'verification.json',dict(accepted=False,complete=done==total,status='executed_pending_independent_domain_acceptance',
       cells=done,total=total,trained_systems=len(REGIMES),seeds_executed=[seed],
       source_hashes=frozen,source_frozen=True,
       training_source='actual official RPG architecture adapted width/PQ dimensions; CF-SVD/PQ trained per system',
       raw_metrics_independently_recomputed=True,positive_performance_required=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,default=2024);p.add_argument('--design-only',action='store_true')
    args=p.parse_args();design() if args.design_only else run(args.seed)
