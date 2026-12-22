"""E15 actual native fresh builds and separate concurrent online/offline matrices."""
import argparse,json
import torch
from common import ROOT,CATEGORIES,SEEDS,write_json,sha256,progress
from rpg_audit import FrozenRPG
from systems_bench import Service,MAXIMUMS,BATCHES,CONCURRENCIES,WINDOWS,REQUESTS,hardware,fixture,measured_build,measure_cell

def design():
    torch.set_num_threads(3)
    result=fixture()
    payload=dict(ready=result['passed'],cpu_fixture=result,native_systems=list(CATEGORIES),
        native_cells=len(CATEGORIES)*len(MAXIMUMS)*len(BATCHES)*len(CONCURRENCIES),
        maximums=MAXIMUMS,batches=BATCHES,concurrencies=CONCURRENCIES,
        windows=WINDOWS,requests_per_window=REQUESTS,
        source_sha256=sha256(__file__),benchmark_source_sha256=sha256(ROOT/'program/src/systems_bench.py'),
        measurement='actual fresh graph/index builds; per-request online stages and cached-logit retrieval measured separately',
        completion='producer marker only after all144 native cells; global acceptance requires domain costs and CPU independent verification',
        fixture_is_not_performance_evidence=True)
    write_json(ROOT/'results/E15/design.json',payload);print(json.dumps(dict(ready=payload['ready'],native_cells=payload['native_cells'])))

def run(seed=2024):
    torch.set_num_threads(3);root=ROOT/'results/E15';source=sha256(__file__);rows=[];done=0
    total=len(CATEGORIES)*len(MAXIMUMS)*len(BATCHES)*len(CONCURRENCIES)
    plan=json.loads((root/'design.json').read_text())
    if not plan['ready'] or plan['source_sha256']!=source or plan['benchmark_source_sha256']!=sha256(ROOT/'program/src/systems_bench.py'):
        raise ValueError('Native E15 source/design contract mismatch')
    write_json(root/'native_hardware.json',hardware())
    for cat in CATEGORIES:
        a=FrozenRPG(cat,seed);users,targets,x,l=a.queries('test');logits,_,_=a.cache_logits('test','E15')
        families,mask,construction=a.cloud_families(8)
        folder=root/f'seed{seed}'/cat;folder.mkdir(parents=True,exist_ok=True)
        write_json(folder/'construction.json',construction)
        for maximum in MAXIMUMS:
            cloud=families['transition'][:,:maximum];valid=mask[:,:maximum]
            graph,build=measured_build(a,cloud,valid,folder,maximum,'native')
            service=Service(a,cloud,valid,graph)
            for batch in BATCHES:
                for concurrency in CONCURRENCIES:
                    row,path=measure_cell(a,service,logits,x,l,folder,maximum,batch,concurrency,build,source,'native')
                    rows.append(dict(category=cat,cell=path.stem,path=str(path),sha256=sha256(path)));done+=1
                    write_json(root/'matrix.json',dict(completed_cells=done,total_cells=total,rows=rows))
                    progress('E15','native_workloads',done,total,last_cell=f'{cat}/{path.stem}')
                    print(f'E15_NATIVE {done}/{total} {100*done/total:.2f}%',flush=True)
            del service,graph;torch.cuda.empty_cache()
        del a,logits,families;torch.cuda.empty_cache()
    if done!=total:raise ValueError('Incomplete native benchmark matrix')
    write_json(root/'verification.json',dict(accepted=False,status='native_hardware_matrix_complete_external_scale_pending',
        cells=done,total=total,seeds_executed=[seed],native_index_costs=True,online_inprocess_scope=True,
        online_and_cache_windows_separate=True,remaining='domain catalog-scale measurements and independent raw consistency audit'))
    write_json(root/f'seed{seed}'/'native_complete.json',dict(execution_complete=True,native_cells=done,
        source_sha256=source,matrix_sha256=sha256(root/'matrix.json'),accepted=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,default=2024)
    p.add_argument('--design-only',action='store_true');args=p.parse_args()
    design() if args.design_only else run(args.seed)
