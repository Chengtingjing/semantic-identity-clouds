"""E15 costs on every real E11 trained domain/catalog/protocol system; no retraining."""
import argparse,json,hashlib
import numpy as np
import torch
from common import ROOT,SEEDS,write_json,sha256,progress
from domain_rpg import load_domain,make_model,DomainAudit
from e11_external_domains import REGIMES
from evidence import array_hash
from systems_bench import Service,MAXIMUMS,BATCHES,CONCURRENCIES,WINDOWS,REQUESTS,hardware,fixture,measured_build,measure_cell

def design():
    torch.set_num_threads(3)
    fixture_result=fixture();systems=[]
    for dataset,protocol,fraction in REGIMES:
        data,report,n=load_domain(dataset,protocol,fraction,2024)
        systems.append(dict(tag=f'{dataset}_{protocol}_catalog{int(fraction*100)}',items=n-1,**report))
    payload=dict(ready=fixture_result['passed'],systems=systems,total_domain_cells=len(systems)*36,
        maximums=MAXIMUMS,batches=BATCHES,concurrencies=CONCURRENCIES,windows=WINDOWS,requests_per_window=REQUESTS,
        source_sha256=sha256(__file__),benchmark_source_sha256=sha256(ROOT/'program/src/systems_bench.py'),
        trained_checkpoint_read_only=True,domain_source_bound_at_execution=True,
        domains='MovieLens1M positive-rating next-item and LastFM2 artist tag-event next-item',
        scope='real retained train-catalog scales; separately trained tasks; no index-only scale causal claim',
        fresh_graph_construction=True,online_vs_cached_logit_separate=True,cpu_fixture=fixture_result)
    write_json(ROOT/'results/E15/external_design.json',payload);print(json.dumps(dict(ready=payload['ready'],domain_cells=payload['total_domain_cells'])))

def trained_audit(dataset,protocol,fraction,seed):
    tag=f'{dataset}_{protocol}_catalog{int(fraction*100)}'
    input_folder=ROOT/'results/E11'/f'seed{seed}'/tag
    required=('data_protocol.json','quantizer/quantizer.npz','quantizer/quantizer.json',
              'model_config.json','model/training.json','model/best.pth')
    if not all((input_folder/p).exists() for p in required):raise ValueError(f'Untrained/missing E11 system: {tag}')
    data,report,n=load_domain(dataset,protocol,fraction,seed)
    if json.loads((input_folder/'data_protocol.json').read_text())!=report:raise ValueError('E11/domain data source changed')
    qm=json.loads((input_folder/'quantizer/quantizer.json').read_text());qp=input_folder/'quantizer/quantizer.npz'
    if qm['sha256']!=sha256(qp):raise ValueError('E11 quantizer artifact changed')
    with np.load(qp,allow_pickle=False) as z:base=z['base']
    if base.shape[0]!=n:raise ValueError('E11 catalog/code row mismatch')
    training=json.loads((input_folder/'model/training.json').read_text());checkpoint=input_folder/'model/best.pth'
    if training['best_sha256']!=sha256(checkpoint):raise ValueError('E11 selected checkpoint hash changed')
    if training['identity']['source_sha256']!=sha256(ROOT/'program/src/domain_rpg.py'):raise ValueError('Trained domain source drift')
    train_hash=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
    if training['identity']['train_hash']!=train_hash or training['identity']['base_hash']!=array_hash(base):
        raise ValueError('E11 checkpoint training/base binding differs')
    model,config=make_model(base)
    if json.loads((input_folder/'model_config.json').read_text())!=config:raise ValueError('E11 architecture changed')
    state=torch.load(checkpoint,map_location='cuda',weights_only=False)
    if state['identity']!=training['identity']:raise ValueError('E11 selected checkpoint identity differs')
    model.load_state_dict(state['model'],strict=True);del state;model.eval()
    identity=dict(domain_report_sha256=sha256(input_folder/'data_protocol.json'),quantizer_sha256=qm['sha256'],
        training_receipt_sha256=sha256(input_folder/'model/training.json'),base_code_sha256=array_hash(base))
    a=DomainAudit(tag,data,base,model,config,checkpoint,identity,seed)
    a.items=[str(i) for i in range(n)];a.item2id={v:i for i,v in enumerate(a.items)}
    # Mandatory E11 cache exists and is checked by its identity. Never write a
    # missing domain cache in this costs experiment.
    cache=ROOT/'program/cache/domain_logits'/tag/f'seed{seed}'/'test'
    if not (cache/'token_logits.npy').exists() or not (cache/'identity.json').exists():
        raise ValueError('Missing complete read-only E11 test token cache')
    users,targets,x,l=a.queries('test')
    cache_identity={**a.identity,'split':'test','query_hash':array_hash(x)+array_hash(targets)+array_hash(users),'complete':True}
    if json.loads((cache/'identity.json').read_text())!=cache_identity:raise ValueError('E11 test cache source identity changed')
    logits=np.load(cache/'token_logits.npy',mmap_mode='r')
    if logits.shape!=(len(users),a.d*a.k):raise ValueError('E11 cache shape incomplete')
    return a,report,input_folder,users,targets,x,l,logits

def verified_e11_prerequisite(seed):
    """Execution receipts stay separate from independently committed acceptance."""
    producer_path=ROOT/'results/E11/verification.json'
    producer=json.loads(producer_path.read_text())
    if (producer.get('complete') is not True or producer.get('cells')!=40
            or producer.get('total')!=40 or producer.get('trained_systems')!=8
            or producer.get('seeds_executed')!=[seed]):
        raise ValueError('E11 real executed domain matrix prerequisite incomplete')
    folder=ROOT/'results/E11/independent'/f'seed{seed}'
    marker_path=folder/'verified_complete.json';report_path=folder/'verification.json'
    marker=json.loads(marker_path.read_text());report=json.loads(report_path.read_text())
    if (marker.get('accepted') is not True or report.get('accepted') is not True
            or report.get('full_matrix_complete') is not True or report.get('errors') or report.get('missing_cells')
            or report.get('seed')!=seed or report.get('training_seeds_used')!=[seed]
            or report.get('raw_completed')!=40 or report.get('raw_total')!=40
            or report.get('training_receipts_verified')!=8 or report.get('training_receipts_expected')!=8
            or report.get('contrasts_complete')!=64 or report.get('contrasts_total')!=64):
        raise ValueError('E11 full independent acceptance prerequisite incomplete')
    for field,name in [('verification_sha256','verification.json'),('contrasts_sha256','contrasts.json'),('manifest_sha256','hash_manifest.json')]:
        if marker.get(field)!=sha256(folder/name):raise ValueError('E11 accepted report binding changed')
    validator=folder/'sources/e11_independent_accept.py'
    if marker.get('validator_sha256')!=report.get('validator_sha256') or sha256(validator)!=marker['validator_sha256']:
        raise ValueError('E11 independent validator snapshot changed')
    manifest=json.loads((folder/'hash_manifest.json').read_text())
    for item in manifest['inputs']:
        if sha256(item['path'])!=item['sha256']:raise ValueError('E11 verified physical input changed')
    return dict(seed=seed,producer_execution_sha256=sha256(producer_path),
        independent_marker_path=str(marker_path),independent_marker_sha256=sha256(marker_path),
        independent_verification_sha256=sha256(report_path),verified_input_files=len(manifest['inputs']),
        executed_cells=40,independently_verified_training_systems=8,contrasts=64,
        producer_acceptance_flag_is_not_the_independent_gate=True)

def run(seed=2024):
    torch.set_num_threads(3);root=ROOT/'results/E15';source=sha256(__file__);rows=[];done=0;total=len(REGIMES)*36
    plan=json.loads((root/'external_design.json').read_text())
    if not plan['ready'] or plan['source_sha256']!=source or plan['benchmark_source_sha256']!=sha256(ROOT/'program/src/systems_bench.py'):
        raise ValueError('External E15 source/design contract mismatch')
    input_acceptance=verified_e11_prerequisite(seed)
    write_json(root/'external_e11_input_acceptance.json',input_acceptance)
    write_json(root/'external_hardware.json',hardware())
    for dataset,protocol,fraction in REGIMES:
        a,report,input_folder,users,targets,x,l,logits=trained_audit(dataset,protocol,fraction,seed)
        folder=root/'external'/f'seed{seed}'/a.category;folder.mkdir(parents=True,exist_ok=True)
        families,mask,construction=a.cloud_families(8,position=0)
        write_json(folder/'system.json',dict(identity=a.identity,report=report,input_folder=str(input_folder),
            checkpoint_path=str(input_folder/'model/best.pth'),checkpoint_sha256=sha256(input_folder/'model/best.pth'),
            quantizer_path=str(input_folder/'quantizer/quantizer.npz'),quantizer_sha256=sha256(input_folder/'quantizer/quantizer.npz'),
            selected_training_receipt=str(input_folder/'model/training.json'),construction=construction,
            actual_catalog_items=a.n-1,query_count=len(users),frozen_model_read_only=True,
            cloud_policy='M8 train transition receipts truncated at M1/M2/M4/M8, fixed capacity construction',
            owner_disambiguation_suffix_is_not_edited=True))
        for maximum in MAXIMUMS:
            cloud=families['transition'][:,:maximum];valid=mask[:,:maximum]
            graph,build=measured_build(a,cloud,valid,folder,maximum,'domain');service=Service(a,cloud,valid,graph)
            for batch in BATCHES:
                for concurrency in CONCURRENCIES:
                    row,path=measure_cell(a,service,logits,x,l,folder,maximum,batch,concurrency,build,source,'domain')
                    rows.append(dict(system=a.category,cell=path.stem,path=str(path),sha256=sha256(path)));done+=1
                    write_json(root/'external_matrix.json',dict(completed_cells=done,total_cells=total,rows=rows))
                    progress('E15','external_catalog_workloads',done,total,last_cell=f'{a.category}/{path.stem}')
                    print(f'E15_EXTERNAL {done}/{total} {100*done/total:.2f}%',flush=True)
            del service,graph;torch.cuda.empty_cache()
        del a,logits,families;torch.cuda.empty_cache()
    if done!=total:raise ValueError('Incomplete E15 external benchmark matrix')
    write_json(root/'external'/f'seed{seed}'/'domain_complete.json',dict(execution_complete=True,
        domain_cells=done,source_sha256=source,matrix_sha256=sha256(root/'external_matrix.json'),accepted=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,default=2024)
    p.add_argument('--design-only',action='store_true');args=p.parse_args()
    design() if args.design_only else run(args.seed)
