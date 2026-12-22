"""Fresh identity-bound exports of the official three-seed 3-seed protocol for E01.

Legacy receipts, including their reported collision behavior, are preserved here
to reproduce the statistical estimand. E02 separately corrects effective size and
owner legality; fresh E01 exports must not be passed off as corrected E02 controls.
"""
import argparse,json,hashlib,time
from types import SimpleNamespace
import numpy as np
import torch
from common import ROOT,CATEGORIES,SEEDS,write_json,progress,sha256
from rpg_audit import FrozenRPG,evaluate_graph
from e02_matrix import save_cell,existing

METHODS={'static':None,'transition_1d':('transition_receipts',1),
         'in_context_random':('random_receipts',2),'global_random':('global_random_receipts',2),
         'support_matched_random':('support_matched_random_receipts',1)}

def run():
    from genrec.models.RPG.tokenizer import RPGTokenizer
    torch.set_num_threads(3);done=0;total=60
    for seed in SEEDS:
        for category in CATEGORIES:
            audit=FrozenRPG(category,seed)
            logits,users,targets=audit.cache_logits('test','E01')
            folder=ROOT/'results/E01/identified_vectors'
            training=[seq[:-2] for seq in audit.sequences.values() if len(seq)>2]
            dataset=SimpleNamespace(split_data={'train':{'item_seq':training}})
            token=audit.model.tokenizer
            for method,params in METHODS.items():
                name=f'official_vectors_{category.lower()}_seed{seed}_{method}'
                identity={**audit.identity,'experiment':'E01','protocol':'legacy receipt statistic estimand',
                    'training_seed':seed,'evaluation_rng_seed':2024,'method':method,
                    'receipt_source_sha256':sha256(__import__('common').RPG_REPO/'genrec/models/RPG/tokenizer.py'),
                    'legacy_collisions_preserved_for_reproduction':True}
                result=existing(folder,name,identity)
                if result is None:
                    token.config={'living_semantic_ids':method!='static','living_max_versions':2,
                        'living_version_digits':params[1] if params else 1,
                        'living_context_k':5,'living_min_transition_count':2,
                        'living_policy':params[0] if params else 'transition_receipts','rand_seed':2024}
                    token.item2token_versions=RPGTokenizer._init_living_token_versions(token,dataset)
                    audit.model.item_id2token_versions=audit.model._map_item_token_versions().cuda()
                    graph_path=ROOT/'program/cache/legacy_graphs'/f'{category}_{seed}_{method}.npy'
                    graph_path.parent.mkdir(parents=True,exist_ok=True)
                    if graph_path.exists():
                        adjacency=torch.as_tensor(np.load(graph_path),device='cuda')
                    else:
                        required=audit.n*audit.n*4+2*1024**3
                        free,total_memory=torch.cuda.mem_get_info()
                        if required>free:
                            raise RuntimeError(f'Native dense graph needs {required} bytes; available {free}. Isolate GPU and resume this cell.')
                        with torch.inference_mode():
                            sim=audit.model.build_ii_sim_mat()
                            adjacency=audit.model.build_adjacency_list(sim)
                            del sim
                        np.save(graph_path,adjacency.cpu().numpy());torch.cuda.empty_cache()
                    offset=np.arange(audit.d)*256+1
                    raw=audit.model.item_id2token_versions.cpu().numpy()-offset
                    raw[0]=0  # Ragged neighbor padding uses row 0, then masks it out.
                    # Mask all padded legacy slots for exact max reproduction, not size-aware calibration.
                    mask=np.ones(raw.shape[:2],bool);mask[0]=False
                    vectors,result=evaluate_graph(audit,logits,users,targets,raw,mask,adjacency,
                        experiment='E01',label=name,seeds=2024)
                    save_cell(folder,name,vectors,result,identity)
                    del adjacency;torch.cuda.empty_cache()
                done+=1;progress('E01','identified_legacy_replay',done,total,last_cell=name)
    write_json(ROOT/'results/E01/identified_replay_execution.json',dict(complete=done==total,cells=done,total=total,
        historical_training_seeds=list(SEEDS),new_training_runs=0,
        next_step='Run identity-aware 3-seed user-cluster reanalysis on identified_vectors; preserve historical provisional results.'))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,choices=SEEDS,action='append')
    args=parser.parse_args()
    if args.seed:raise SystemExit('E01 requires all three retained checkpoints; use the complete replay without seed override.')
    run()
