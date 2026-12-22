"""E13 two-stage differentiable PQ + RPG + coordinate gate joint training.

Never starts training on import or --write-design. No frozen map swap is counted
as quantizer learning. Both phases retain all measured signs and train/test IDs.
"""
from __future__ import annotations
import argparse
import contextlib
from collections import defaultdict,Counter
import hashlib
import json
import os
from pathlib import Path
import time
os.environ.setdefault('OMP_NUM_THREADS','3')
os.environ.setdefault('MKL_NUM_THREADS','3')
os.environ.setdefault('OPENBLAS_NUM_THREADS','3')
import numpy as np
import torch
import torch.nn.functional as F
from common import ROOT,RPG_REPO,CATEGORIES,SEEDS,sha256,write_json,utc,progress
import rpg_audit
from e02_matrix import save_cell,existing
from e13_joint_core import JointModel,LearnablePQ
from checkpoint_transaction import select_snapshot,verify_selected,state_hash

POLICIES=['static','transition','context','global','support']
STAGES=['fixed_canonical','learnable_quantizer']
SPEC=dict(max_epochs=20,patience=3,min_improvement=1e-4,batch_size=16,negatives=63,
    lr_rpg=1e-4,lr_selector=1e-3,lr_quantizer=1e-4,clip_grad_norm=1.,
    loss='candidate CE + canonical-token CE + reconstruction MSE + 0.1*(codebook MSE + 0.25*commitment MSE)',
    selection='smallest validation candidate CE; ties keep earlier epoch',
    edited_position='last digit',maximum_slots=2,subspace=16,vq_temperature=.2,
    checkpoint_every_batches=100)

def object_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def save_torch(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.partial');torch.save(value,temp);os.replace(temp,path)

def source_records():
    paths=[Path(__file__),Path(__file__).with_name('e13_joint_core.py'),
        Path(__file__).with_name('rpg_audit.py'),Path(__file__).with_name('checkpoint_transaction.py'),
        RPG_REPO/'genrec/models/RPG/model.py']
    return [dict(path=str(p),sha256=sha256(p),bytes=p.stat().st_size) for p in paths]

def write_design():
    assets=[];all_available=True
    for category in CATEGORIES:
        p=RPG_REPO/'cache/AmazonReviews2014'/category/'processed'
        mapping=json.loads((p/'id_mapping.json').read_text(encoding='utf-8'));n=len(mapping['id2item'])-1
        f=p/'text-embedding-3-large.sent_emb';ok=f.exists() and f.stat().st_size==n*3072*4
        all_available&=ok
        assets.append(dict(category=category,content_embedding_path=str(f),items=n,input_dim=3072,
            bytes=f.stat().st_size if f.exists() else None,shape_verified=ok,
            asset_hash_binding='SHA256 computed in runner before any training; no download is required for present assets'))
    design=dict(experiment='E13',ready=all_available,gpu_training_started=False,experiment_complete=False,
        stages=[
            dict(name=STAGES[0],estimand='joint sequence-model and coordinate-selector retraining with original canonical semantic IDs fixed',
                trainable='RPG parameters (including token embeddings) and 97-parameter selector',
                frozen='original item->digit assignment and original content quantizer; selector never sees val/test labels during training'),
            dict(name=STAGES[1],estimand='actual differentiable content-quantizer/codebook, RPG and coordinate-selector joint retraining',
                trainable='content encoder, product-VQ centroids, content reconstruction decoder, RPG, 97-parameter selector',
                assignment='hard nearest-centroid ST forward; soft distance derivative for recommendation loss',
                initialization='train eligible original-label centroid means in seeded projected content; this is a newly initialized learnable quantizer, not the original OPQ transform',
                proof='record actual recommendation-only gradients into encoder and VQ centroids, parameter deltas, hard-code changes, trained checkpoint hashes'),
        ],categories=list(CATEGORIES),policies=POLICIES,total_training_runs_per_seed=40,total_native_test_cells_per_seed=40,
        training_seed_cap=3,initial_seed=2024,new_positive_seed_selection=False,spec=SPEC,assets=assets,
        matched_controls='identical source RPG checkpoint, selector/quantizer initialization, every train transition, negatives, batch order, optimizer groups, max epochs and validation stopping rule; actual stopping epoch/work reported separately',
        training_queries='every prefix-target transition strictly within sequence[:-2]; max context 50',
        validation='second-last event, no test tuning; fixed train-eligible negatives, target column 0',
        test='last event, native graph propagation after retraining with the native per-category graph/beam/steps budget',
        hard_code_legality='per-model owner-safe distinct hard clouds; final alternate eligibility is the common per-item intersection across four retrained policies within stage/category',
        training_hardening_limit='soft training uses shared canonical feasibility; learning can change hard codes, and final legal common-mask hardening is recorded explicitly',
        frozen_theta_map_swap='not implemented here and never used as evidence for joint quantizer learning',
        statistics='execution is not positive-performance acceptance; explicit user predictions and paired comparison summary required',
        source=source_records(),completion_file='results/E13/verification.json',
        resource_policy='no CUDA until supervisor launches runner; CPU threads default 3; partial checkpoints resume batch/epoch')
    write_json(ROOT/'results/E13/design.json',design);return design

def prepare_queries(audit,folder):
    """Immutable all-train-transition tables, common to every stage/policy."""
    eligible=np.flatnonzero(audit.pop>0);result={};refs=[]
    for split in ['train','val','test']:
        identity=dict(split=split,training_seed=audit.seed,category=audit.category,
            split_sha256=audit.identity['split_sha256'],mapping_sha256=audit.identity['mapping_sha256'],
            max_context=50,train_rule='all prefix-next-target transitions in sequence[:-2]',
            negatives=min(SPEC['negatives'],len(eligible)-1),candidate_rule='true target then distinct train-eligible negatives',
            source_sha256=sha256(__file__))
        path=folder/(split+'_queries.npz');mp=path.with_suffix('.json')
        if path.exists() and mp.exists():
            meta=json.loads(mp.read_text(encoding='utf-8'))
            if meta['identity']!=identity or meta['npz_sha256']!=sha256(path):raise ValueError('Query/candidate provenance mismatch')
            with np.load(path,allow_pickle=False) as z:result[split]={k:np.asarray(z[k]) for k in z.files}
            refs.append(meta);continue
        inputs=[];lens=[];users=[];targets=[];positions=[]
        for user,sequence in audit.sequences.items():
            ids=[audit.item2id[item] for item in sequence]
            rows=range(1,len(ids)-2) if split=='train' else [len(ids)-2 if split=='val' else len(ids)-1]
            for pos in rows:
                context=ids[max(0,pos-50):pos]
                if not context:continue
                inputs.append(context+[0]*(50-len(context)));lens.append(len(context))
                users.append(user);targets.append(ids[pos]);positions.append(pos)
        targets=np.asarray(targets,np.int64)
        rng=np.random.default_rng(audit.seed+{'train':0,'val':100000,'test':200000}[split])
        candidates=np.empty((len(targets),identity['negatives']+1),np.int64);candidates[:,0]=targets
        eligible_index={int(x):i for i,x in enumerate(eligible)}
        for row,target in enumerate(targets):
            excluded=eligible_index.get(int(target));count=len(eligible)-(excluded is not None)
            chosen=rng.choice(count,identity['negatives'],replace=False)
            if excluded is not None:chosen=chosen+(chosen>=excluded)
            candidates[row,1:]=eligible[chosen]
        data=dict(inputs=np.asarray(inputs,np.int64),lens=np.asarray(lens,np.int64),
            user_id=np.asarray(users),target_id=targets,target_position=np.asarray(positions,np.int64),candidates=candidates)
        folder.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.stem+'.partial.npz')
        np.savez_compressed(temp,**data);os.replace(temp,path)
        meta=dict(identity=identity,npz_sha256=sha256(path),path=str(path),rows=len(targets),created_utc=utc())
        write_json(mp,meta);result[split]=data;refs.append(meta)
    return result,refs

def train_donors(audit,folder):
    clouds,mask,build=audit.cloud_families(maximum=2)
    available=defaultdict(list)
    for item in np.flatnonzero(audit.pop>0):available[int(audit.base[item,-1])].append(int(item))
    donor={};shared=mask.copy();rejected={}
    for policy in POLICIES[1:]:
        table=np.zeros(audit.n,np.int64);rejected[policy]=0
        for item in range(1,audit.n):
            if not mask[item,1]:continue
            value=int(clouds[policy][item,1,-1]);pool=available[value]
            if policy in ('transition','context'):
                possible=[i for i,count in sorted(audit.incoming[item].items(),key=lambda kv:(-kv[1],kv[0]))
                          if count>=2 and audit.pop[i]>0 and int(audit.base[i,-1])==value]
            elif policy=='support':possible=[i for i in pool if np.array_equal(audit.bins[i],audit.bins[item])]
            else:possible=pool
            if possible:table[item]=possible[0]
            else:shared[item,1]=False;rejected[policy]+=1
        donor[policy]=table
    shared[0]=False
    for table in donor.values():table[~shared[:,1]]=0
    donor['static']=np.zeros(audit.n,np.int64)
    identity=dict(audit.identity,source=sha256(__file__),maximum=2,train_only=True,
        construction=build,missing_train_eligible_donor=rejected,common_mask_sha256=hashlib.sha256(shared.tobytes()).hexdigest(),
        base_sha256=hashlib.sha256(audit.base.tobytes()).hexdigest(),
        donor_array_sha256={p:hashlib.sha256(donor[p].tobytes()).hexdigest() for p in POLICIES})
    folder.mkdir(parents=True,exist_ok=True);path=folder/'donors.npz'
    np.savez_compressed(path,mask=shared,base=audit.base,**donor)
    write_json(path.with_suffix('.json'),dict(identity=identity,npz_sha256=sha256(path),
        recipients=int(shared[:,1].sum()),rule='donor item chosen using train-only predecessor/eligible catalog; one common per-item two-slot mask'))
    return donor,shared,identity

def content_features(audit):
    path=audit.processed/'text-embedding-3-large.sent_emb'
    if path.stat().st_size!=(audit.n-1)*3072*4:raise ValueError('Content dimension/item alignment mismatch')
    x=np.fromfile(path,dtype=np.float32).reshape(audit.n-1,3072)
    eligible=np.flatnonzero(audit.pop>0)
    mean=x[eligible-1].mean(0,dtype=np.float64).astype(np.float32)
    # Scalar RMS computed over train metadata only; no behavior labels are used.
    sq=0.;count=0
    for a in range(0,len(eligible),512):
        block=x[eligible[a:a+512]-1]-mean
        sq+=float(np.square(block,dtype=np.float64).sum());count+=block.size
    scale=float(np.sqrt(sq/count));scale=max(scale,1e-8)
    features=np.zeros((audit.n,3072),np.float32);features[1:]=(x-mean)/scale
    receipt=dict(path=str(path),sha256=sha256(path),shape=list(x.shape),
        alignment='raw row i corresponds to original id2item[i+1] as in original tokenizer',
        normalization='train-eligible metadata mean and scalar RMS only',scale=scale,
        mean_sha256=hashlib.sha256(mean.tobytes()).hexdigest(),eligible_sha256=hashlib.sha256(eligible.tobytes()).hexdigest())
    return torch.as_tensor(features,device='cuda'),receipt

def build_model(audit,stage,policy,donors,mask,features,initialize=True):
    torch.manual_seed(audit.seed);torch.cuda.manual_seed_all(audit.seed)
    base=torch.as_tensor(audit.base,device='cuda');valid=torch.as_tensor(mask.copy(),device='cuda')
    if policy=='static':valid[:,1]=False
    donor=torch.as_tensor(donors[policy],device='cuda')
    eligible=torch.as_tensor(audit.pop>0,device='cuda')
    pq=None;initialization=None
    if stage=='learnable_quantizer':
        pq=LearnablePQ(3072,audit.d,SPEC['subspace'],SPEC['vq_temperature']).cuda()
        if initialize:initialization=pq.initialize(features,base,torch.nonzero(eligible,as_tuple=True)[0],audit.seed)
    # Reset selector initialization independently of quantizer initialization RNG use.
    torch.manual_seed(audit.seed+700000);torch.cuda.manual_seed_all(audit.seed+700000)
    model=JointModel(audit.model,base,donor,valid,features,eligible,pq).cuda()
    return model,initialization

def batch_tensors(data,indices):
    return (torch.as_tensor(data['inputs'][indices],device='cuda'),
        torch.as_tensor(data['lens'][indices],device='cuda'),torch.as_tensor(data['candidates'][indices],device='cuda'))

@torch.no_grad()
def validation_loss(model,data):
    model.eval();total=0.;count=0
    for start in range(0,len(data['lens']),SPEC['batch_size']):
        end=min(start+SPEC['batch_size'],len(data['lens']))
        _,parts=model.loss(*batch_tensors(data,slice(start,end)),auxiliary=False)
        total+=float(parts['candidate_ce'])*(end-start);count+=end-start
    return total/count

def parameter_deltas(initial,final,prefix):
    names=[k for k in initial if k.startswith(prefix)]
    sq=sum(float((final[k].detach().cpu().float()-initial[k].float()).square().sum()) for k in names)
    max_abs=max((float((final[k].detach().cpu().float()-initial[k].float()).abs().max()) for k in names),default=0.)
    return dict(l2_change=sq**.5,max_abs_change=max_abs,tensors=len(names))

def publish_selected(state,best_path,identity):
    """The resumable record owns the selected model; best is a derived export."""
    if not state['history']:
        if state.get('selected_best') is not None:raise ValueError('Selected model exists before validation')
        return None
    selected=verify_selected(state,'validation_candidate_ce','min')
    if selected['identity']!=identity:raise ValueError('Selected checkpoint identity changed')
    if selected['epoch']+1!=state['best_epoch'] or selected['metric']!=state['best_loss']:
        raise ValueError('Selected validation optimum differs from resumable state')
    export=dict(identity=identity,model=selected['model'],epoch=selected['epoch']+1,
        validation_candidate_ce=selected['metric'],model_state_sha256=selected['model_state_sha256'],
        transaction_version=1)
    save_torch(best_path,export)
    return export

def train_one(audit,stage,policy,donors,mask,features,query,refs,donor_identity,content_receipt,done_train):
    folder=ROOT/'results/E13'/f'seed{audit.seed}'/stage/audit.category/policy
    folder.mkdir(parents=True,exist_ok=True)
    identity=json.loads(json.dumps(dict(experiment='E13',stage=stage,policy=policy,
        initial_rpg=audit.identity,spec=SPEC,source=source_records(),query_receipts=refs,
        donor_identity=donor_identity,content=content_receipt if stage==STAGES[1] else None),default=str))
    complete_path=folder/'training.json';best_path=folder/'best.pth';last_path=folder/'last.pth'
    if complete_path.exists() and best_path.exists():
        prior=json.loads(complete_path.read_text(encoding='utf-8'))
        if prior['identity']!=identity or prior['best_checkpoint_sha256']!=sha256(best_path):raise ValueError('Training completion identity mismatch')
        return prior
    model,init_note=build_model(audit,stage,policy,donors,mask,features)
    initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    initial_path=folder/'initial.pth'
    if initial_path.exists():
        retained=torch.load(initial_path,map_location='cpu',weights_only=True)
        if retained['identity']!=identity or any(not torch.equal(initial[k],retained['model'][k]) for k in initial):
            raise ValueError('Retained initial parameter snapshot differs from deterministic initialization')
        del retained
    else:save_torch(initial_path,dict(identity=identity,model=initial))
    initial_codes=model.quantizer.hard_codes(features).cpu().numpy() if model.quantizer is not None else audit.base.copy()
    initial_codes[0]=0
    groups=[dict(params=model.rpg.parameters(),lr=SPEC['lr_rpg']),dict(params=model.selector.parameters(),lr=SPEC['lr_selector'])]
    if model.quantizer is not None:groups.append(dict(params=model.quantizer.parameters(),lr=SPEC['lr_quantizer']))
    optimizer=torch.optim.Adam(groups)
    state=dict(epoch=1,next_batch=0,best_loss=1e30,best_epoch=0,patience_reference_loss=1e30,stale=0,
        total_steps=0,total_queries=0,total_candidate_coordinates=0,elapsed_seconds=0.,
        epoch_loss_sum=0.,epoch_rows=0,history=[],recommendation_gradient_audit=None,selected_best=None)
    if last_path.exists():
        loaded=torch.load(last_path,map_location='cuda',weights_only=True)
        if loaded['identity']!=identity:raise ValueError('Partial training identity changed')
        model.load_state_dict(loaded['model'],strict=True);optimizer.load_state_dict(loaded['optimizer']);state=loaded['state']
        torch.set_rng_state(loaded['torch_rng'].cpu());torch.cuda.set_rng_state_all([x.cpu() for x in loaded['cuda_rng']])
        del loaded
        publish_selected(state,best_path,identity)
    start=time.perf_counter();previous_elapsed=state['elapsed_seconds']
    def save_resume():
        state['elapsed_seconds']=previous_elapsed+time.perf_counter()-start
        save_torch(last_path,dict(identity=identity,model=model.state_dict(),optimizer=optimizer.state_dict(),state=state,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
        publish_selected(state,best_path,identity)
    train=query['train'];batches=(len(train['lens'])+SPEC['batch_size']-1)//SPEC['batch_size']
    while state['epoch']<=SPEC['max_epochs'] and state['stale']<SPEC['patience']:
        epoch=state['epoch'];order=np.random.default_rng(audit.seed+epoch).permutation(len(train['lens']))
        if state['next_batch']==0:
            torch.manual_seed(audit.seed+epoch*1000);torch.cuda.manual_seed_all(audit.seed+epoch*1000)
        model.train()
        for batch in range(state['next_batch'],batches):
            ix=order[batch*SPEC['batch_size']:(batch+1)*SPEC['batch_size']]
            tensors=batch_tensors(train,ix);optimizer.zero_grad(set_to_none=True)
            loss,parts=model.loss(*tensors)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite joint training loss')
            if state['recommendation_gradient_audit'] is None:
                targets=[next(model.rpg.parameters()),next(model.selector.parameters())]
                labels=['rpg','selector']
                if model.quantizer is not None:
                    targets += [model.quantizer.encoder.weight,model.quantizer.codebooks];labels+=['quantizer_encoder','quantizer_codebooks']
                gradients=torch.autograd.grad(parts['candidate_ce'],targets,retain_graph=True,allow_unused=True)
                ga={label:dict(norm=0. if grad is None else float(grad.norm()),finite=grad is not None and bool(torch.isfinite(grad).all())) for label,grad in zip(labels,gradients)}
                # Static has a degenerate one-slot selector; its zero gate gradient is expected.
                if model.quantizer is not None and not all(ga[k]['finite'] and ga[k]['norm']>0 for k in ['quantizer_encoder','quantizer_codebooks']):
                    raise RuntimeError('Recommendation loss did not reach actual quantizer parameters')
                state['recommendation_gradient_audit']=ga
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),SPEC['clip_grad_norm']);optimizer.step()
            state['next_batch']=batch+1;state['total_steps']+=1;state['total_queries']+=len(ix)
            state['total_candidate_coordinates']+=int(model.mask[tensors[2]].sum())
            state['epoch_loss_sum']+=float(loss)*len(ix);state['epoch_rows']+=len(ix)
            if (batch+1)%SPEC['checkpoint_every_batches']==0 or batch+1==batches:
                save_resume()
                fraction=(epoch-1+(batch+1)/batches)/SPEC['max_epochs']
                progress('E13','joint_training',done_train+fraction,80,stage=stage,category=audit.category,policy=policy,
                    epoch=epoch,batch=batch+1,batches=batches,progress_basis='40 train completions and 40 native test cells; epoch fraction is a bounded work estimate')
                print(f'E13 TRAIN {stage} {audit.category} {policy} epoch {epoch}/{SPEC["max_epochs"]} batch {batch+1}/{batches}',flush=True)
        val=validation_loss(model,query['val'])
        mean_train=state['epoch_loss_sum']/max(1,state['epoch_rows'])
        selected=val<state['best_loss']
        improved=val<state['patience_reference_loss']-SPEC['min_improvement']
        if selected:
            state['best_loss']=val;state['best_epoch']=epoch
            state['selected_best']=select_snapshot(model,epoch-1,val,identity)
        if improved:state['patience_reference_loss']=val;state['stale']=0
        else:state['stale']+=1
        state['history'].append(dict(epoch=epoch,train_total_loss=mean_train,validation_candidate_ce=val,
            significant_patience_improvement=improved,selected_new_minimum=selected,total_optimizer_steps=state['total_steps']))
        state['epoch']+=1;state['next_batch']=0;state['epoch_loss_sum']=0.;state['epoch_rows']=0
        save_resume();write_json(folder/'history.json',dict(identity=identity,history=state['history']))
    if not state['history']:raise RuntimeError('Joint training ended without valid validation checkpoint')
    publish_selected(state,best_path,identity)
    best=torch.load(best_path,map_location='cuda',weights_only=True);model.load_state_dict(best['model'])
    hard=model.quantizer.hard_codes(features).cpu().numpy() if model.quantizer is not None else audit.base.copy();hard[0]=0
    np.save(folder/'hard_base.npy',hard);np.save(folder/'initial_hard_base.npy',initial_codes)
    final=model.state_dict();changes={name:parameter_deltas(initial,final,name) for name in
        ['rpg.','selector.','quantizer.','quantizer.encoder.','quantizer.codebooks','quantizer.decoder.']}
    summary=dict(identity=identity,complete=True,best_checkpoint=str(best_path),best_checkpoint_sha256=sha256(best_path),
        initial_checkpoint=str(initial_path),initial_checkpoint_sha256=sha256(initial_path),
        hard_base_sha256=sha256(folder/'hard_base.npy'),initial_hard_base_sha256=sha256(folder/'initial_hard_base.npy'),
        training_seed=audit.seed,best_epoch=state['best_epoch'],best_validation_candidate_ce=state['best_loss'],
        stop_epoch=state['epoch']-1,history=state['history'],actual_optimizer_steps=state['total_steps'],
        actual_training_queries=state['total_queries'],actual_candidate_coordinates=state['total_candidate_coordinates'],
        elapsed_seconds=state['elapsed_seconds'],recommendation_gradient_audit=state['recommendation_gradient_audit'],
        selected_model_state_sha256=state_hash(best['model']),checkpoint_transaction_version=1,
        final_resume_checkpoint=str(last_path),final_resume_checkpoint_sha256=sha256(last_path),
        parameter_changes=changes,quantizer_initialization=init_note,
        changed_hard_digits_from_initial=int((hard[1:]!=initial_codes[1:]).sum()),
        changed_hard_items_from_initial=int(np.any(hard[1:]!=initial_codes[1:],axis=1).sum()),
        original_canonical_digit_difference_rate=float(np.mean(hard[1:]!=audit.base[1:])),
        parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        selector_parameters=sum(p.numel() for p in model.selector.parameters()),
        native_budget=audit.cfg,selection_uses_test=False,
        cuda_peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
        note='Actual optimization work/early-stop epoch may differ; matched architecture, data and stopping rules do not imply equal realized compute.')
    if stage==STAGES[1] and any(changes[name]['l2_change']<=0 for name in ['quantizer.encoder.','quantizer.codebooks']):
        raise RuntimeError('Learnable quantizer encoder or codebook parameters did not change')
    write_json(complete_path,summary)
    del model,initial,optimizer,best;torch.cuda.empty_cache()
    return summary

def legal_cloud(base,donor,original_mask):
    """Hard code owner legality, duplicate rejection, and catalog-wide reservation."""
    cloud=np.repeat(base[:,None,:],2,axis=1);valid=original_mask.copy();owners=defaultdict(set)
    for item in range(1,len(base)):owners[tuple(base[item])].add(item)
    occupied={code:next(iter(ids)) if len(ids)==1 else -1 for code,ids in owners.items()}
    rejected=dict(duplicate=0,other_owner=0)
    for item in range(1,len(base)):
        if not valid[item,1]:continue
        code=base[item].copy();code[-1]=base[donor[item],-1]
        if np.array_equal(code,base[item]):valid[item,1]=False;rejected['duplicate']+=1;continue
        if tuple(code) in occupied and occupied[tuple(code)]!=item:
            valid[item,1]=False;rejected['other_owner']+=1;continue
        cloud[item,1]=code;occupied[tuple(code)]=item
    valid[0]=False
    return cloud,valid,dict(rejected=rejected,base_collision_items=sum(len(x) for x in owners.values() if len(x)>1),
        base_collision_groups=sum(len(x)>1 for x in owners.values()),effective_size_histogram=dict(Counter(valid[1:].sum(1).tolist())))

@contextlib.contextmanager
def private_graph_namespace(stage,policy):
    old=rpg_audit.ROOT
    rpg_audit.ROOT=ROOT/'program/cache/e13_private_graphs'/stage/policy
    try:yield
    finally:rpg_audit.ROOT=old

def trained_graph(audit,stage,policy,cloud,mask):
    namespace=ROOT/'program/cache/e13_private_graphs'/stage/policy
    folder=namespace/'program/cache/graphs'/audit.category/f'seed{audit.seed}'
    path=folder/'joint_learned_checkpoint.npy';meta=path.with_suffix('.json')
    checksum=folder/'joint_learned_checkpoint.checksum.json'
    if checksum.exists():
        prior=json.loads(checksum.read_text(encoding='utf-8'))
        if not path.exists() or prior['graph_sha256']!=sha256(path):raise ValueError('Trained graph checksum mismatch')
        if not meta.exists() or prior['metadata_sha256']!=sha256(meta):raise ValueError('Trained graph metadata checksum mismatch')
    with private_graph_namespace(stage,policy):graph=audit.graph(cloud,mask,'joint_learned_checkpoint','E13')
    receipt=dict(path=str(path),graph_sha256=sha256(path),metadata_sha256=sha256(meta),
        trained_checkpoint_sha256=audit.identity['checkpoint_sha256'],
        cloud_mask_sha256=hashlib.sha256(cloud.tobytes()+mask.tobytes()).hexdigest())
    write_json(checksum,receipt)
    return graph,receipt

def validate_vectors(vectors,data,n_items):
    pred=vectors['predictions'];target=data['target_id'];n=len(target)
    checks=dict(explicit_users_match_test=np.array_equal(vectors['user_id'],data['user_id']),
        explicit_targets_match_test=np.array_equal(vectors['target_id'],target),
        unique_user_rows=len(np.unique(data['user_id']))==n,
        legal_distinct_predictions=pred.shape==(n,10) and bool(np.all((pred>0)&(pred<n_items)))
            and bool(np.all(np.diff(np.sort(pred,axis=1),axis=1)!=0)))
    hit=pred==target[:,None]
    derived={'ndcg@10':(hit/np.log2(np.arange(1,11)+1)).sum(1),'recall@10':hit.any(1).astype(float)}
    for name,value in derived.items():checks[name+'_prediction_recomputed']=bool(np.allclose(vectors[name],value,atol=1e-12,rtol=0))
    if not all(checks.values()):raise ValueError(f'Native prediction verification failed: {checks}')
    return checks

def native_evaluate(audit,model,base,cloud,mask,graph,data,label,done_eval,experiment='E13',total_units=80):
    """Streaming trained scorer + native graph decoder; common fixed start RNG."""
    model.eval();n=len(data['lens']);beam=max(10,audit.cfg['beams']);batch=audit.cfg['batch']
    base_t=torch.as_tensor(base,device='cuda');versions=torch.as_tensor(cloud+np.arange(audit.d)*256,device='cuda')
    valid=torch.as_tensor(mask,device='cuda');rng=torch.Generator(device='cuda').manual_seed(2024)
    preds=np.zeros((n,10),np.int64);visited=np.zeros(n,np.int64);work=np.zeros(n,np.int64);lat=[]
    start=time.perf_counter()
    with torch.inference_mode():
        for a in range(0,n,batch):
            b=min(a+batch,n);inputs=torch.as_tensor(data['inputs'][a:b],device='cuda');lens=torch.as_tensor(data['lens'][a:b],device='cuda')
            logits=model.hard_query_logits(inputs,lens,base_t).flatten(1)
            nodes=torch.randint(1,audit.n,(b-a,beam),generator=rng,device='cuda')
            seen=[set(row) for row in nodes.cpu().tolist()];torch.cuda.synchronize();tick=time.perf_counter()
            for step in range(audit.cfg['steps']):
                neighbors=graph[nodes].reshape(b-a,-1);unique=[]
                for row in range(b-a):
                    ids=torch.unique(neighbors[row]);seen[row].update(ids.cpu().tolist())
                    if len(ids)<beam:raise ValueError('Native graph has fewer distinct neighbors than beam')
                    unique.append(ids)
                ids=torch.nn.utils.rnn.pad_sequence(unique,batch_first=True,padding_value=0)
                m=valid[ids];scores=logits.gather(1,versions[ids].reshape(b-a,-1)).reshape(b-a,ids.shape[1],2,audit.d).mean(-1)
                pooled=model.selector(scores,m).masked_fill(ids==0,-float('inf'))
                nodes=ids.gather(1,pooled.topk(beam,dim=1).indices);work[a:b]+=m.sum((1,2)).cpu().numpy()
            torch.cuda.synchronize();lat.append(time.perf_counter()-tick)
            preds[a:b]=nodes[:,:10].cpu().numpy();visited[a:b]=[len(x) for x in seen]
            if a==0 or b==n or a//batch%100==0:
                print(f'E13 TEST {label} {b}/{n} {100*b/n:.3f}%',flush=True)
                # Forty trainings are complete before native test starts within each group;
                # top-level counts are cumulative actual complete units, not performance signs.
                progress(experiment,'native_test',done_eval+b/n,total_units,label=label,test_users_complete=b,test_users_total=n)
    hit=preds==data['target_id'][:,None]
    ndcg=(hit/np.log2(np.arange(1,11)+1)).sum(1);recall=hit.any(1).astype(float)
    vectors=dict(user_id=data['user_id'],target_id=data['target_id'],predictions=preds,
        **{'ndcg@10':ndcg,'recall@10':recall},visited=visited,coordinate_evaluations=work)
    summary=dict(**{'ndcg@10':float(ndcg.mean()),'recall@10':float(recall.mean())},users=n,
        mean_visited=float(visited.mean()),mean_coordinate_evaluations=float(work.mean()),
        elapsed_seconds=time.perf_counter()-start,batch_decoder_latency_p50=float(np.quantile(lat,.5)),
        batch_decoder_latency_p95=float(np.quantile(lat,.95)),cuda_peak_allocated_bytes=int(torch.cuda.max_memory_allocated()))
    return vectors,summary

def run(seed=2024,categories=None,cpu_threads=3):
    torch.set_num_threads(cpu_threads);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available():raise RuntimeError('A CUDA device is required for E13 joint training')
    design=write_design()
    if not design['ready']:raise RuntimeError('Required real content assets are unavailable')
    categories=categories or list(CATEGORIES);training_rows=[];test_rows=[];construction=[];done_train=0;done_test=0
    start=time.perf_counter()
    for stage in STAGES:
        for category in categories:
            audit=rpg_audit.FrozenRPG(category,seed)
            initial_state={k:v.detach().cpu().clone() for k,v in audit.model.state_dict().items()}
            query,refs=prepare_queries(audit,ROOT/'program/cache/e13_queries'/category/f'seed{seed}')
            donors,original_mask,donor_identity=train_donors(audit,ROOT/'results/E13'/f'seed{seed}'/'construction'/category)
            features,content_receipt=(content_features(audit) if stage==STAGES[1] else (None,None))
            group=[]
            for policy in POLICIES:
                audit.model.load_state_dict(initial_state,strict=True)
                torch.cuda.reset_peak_memory_stats()
                row=train_one(audit,stage,policy,donors,original_mask,features,query,refs,donor_identity,content_receipt,done_train+done_test)
                training_rows.append(row);group.append(row);done_train+=1
                progress('E13','train_run_complete',done_train+done_test,80,stage=stage,category=category,policy=policy)
            # Hard codebooks differ after actual training. Apply a shared legal
            # recipient mask without hiding the policy-specific hardening changes.
            hard_clouds={};hard_bases={};hard_masks={};checks={}
            for policy,row in zip(POLICIES,group):
                base_path=Path(row['best_checkpoint']).parent/'hard_base.npy'
                if sha256(base_path)!=row['hard_base_sha256']:raise ValueError('Hard base checksum changed')
                base=np.load(base_path);pm=original_mask.copy()
                if policy=='static':pm[:,1]=False
                cloud,valid,diagnostic=legal_cloud(base,donors[policy],pm)
                hard_bases[policy]=base;hard_clouds[policy]=cloud;hard_masks[policy]=valid;checks[policy]=diagnostic
            common_mask=original_mask.copy()
            common_mask[:,1]=np.logical_and.reduce([hard_masks[p][:,1] for p in POLICIES[1:]])
            common_mask[0]=False
            cfolder=ROOT/'results/E13'/f'seed{seed}'/stage/category
            np.savez_compressed(cfolder/'hard_clouds.npz',common_mask=common_mask,
                **{p:hard_clouds[p] for p in POLICIES})
            cmeta=dict(stage=stage,category=category,seed=seed,npz_sha256=sha256(cfolder/'hard_clouds.npz'),
                matched_recipient_count=int(common_mask[:,1].sum()),canonical_training_recipient_count=int(original_mask[:,1].sum()),
                per_policy_before_intersection=checks,
                learning_hardening_caveat='Train soft allocations use original common feasibility; after learning hard-code legality requires recorded common-mask hardening.')
            write_json(cfolder/'hard_clouds.json',cmeta);construction.append(cmeta)
            for policy,row in zip(POLICIES,group):
                audit.model.load_state_dict(initial_state,strict=True)
                model,_=build_model(audit,stage,policy,donors,original_mask,features,initialize=False)
                checkpoint=torch.load(row['best_checkpoint'],map_location='cuda',weights_only=True)
                model.load_state_dict(checkpoint['model'],strict=True)
                base=hard_bases[policy];cloud=hard_clouds[policy];mask=common_mask.copy()
                if policy=='static':mask[:,1]=False
                audit.base=base
                table=F.normalize(model.rpg.gpt2.wte.weight[1:-1],dim=-1).view(audit.d,256,-1)
                audit.sims=.5*(torch.bmm(table,table.transpose(1,2))+1)
                original_identity=audit.identity.copy()
                audit.identity={**original_identity,'checkpoint':row['best_checkpoint'],'checkpoint_sha256':row['best_checkpoint_sha256']}
                identity=dict(experiment='E13',stage=stage,policy=policy,seed=seed,category=category,training_identity=row['identity'],
                    trained_checkpoint_sha256=row['best_checkpoint_sha256'],hard_base_sha256=row['hard_base_sha256'],
                    cloud_mask_sha256=hashlib.sha256(cloud.tobytes()+mask.tobytes()).hexdigest(),
                    hardening_receipt=cmeta,native_budget=audit.cfg,evaluation_rng_seed=2024,
                    query_test_receipt=next(r for r in refs if r['identity']['split']=='test'))
                name='native_test';folder=cfolder/policy
                graph,graph_receipt=trained_graph(audit,stage,policy,cloud,mask)
                identity['trained_graph']=graph_receipt
                summary=existing(folder,name,identity)
                if summary is None:
                    vectors,summary=native_evaluate(audit,model,base,cloud,mask,graph,query['test'],
                        f'{stage}/{category}/{policy}',done_train+done_test)
                    summary['prediction_checks']=validate_vectors(vectors,query['test'],audit.n)
                    summary['trained_checkpoint_sha256']=row['best_checkpoint_sha256']
                    save_cell(folder,name,vectors,summary,identity)
                test_rows.append(dict(stage=stage,category=category,policy=policy,**summary));done_test+=1
                audit.identity=original_identity
                del graph,model,checkpoint;torch.cuda.empty_cache()
                progress('E13','native_cell_complete',done_train+done_test,80,stage=stage,category=category,policy=policy)
            del audit,initial_state,features;torch.cuda.empty_cache()
            write_json(ROOT/'results/E13'/f'seed{seed}'/'execution.json',dict(complete=False,
                training_runs=done_train,test_cells=done_test,total_training_runs=40,total_test_cells=40,
                training=training_rows,test=test_rows,construction=construction))
    complete=done_train==40 and done_test==40 and set(categories)==set(CATEGORIES)
    quantizer_rows=[r for r in training_rows if r['identity']['stage']==STAGES[1]]
    verified_gradient=all(all(r['recommendation_gradient_audit'][k]['finite'] and r['recommendation_gradient_audit'][k]['norm']>0
        for k in ['quantizer_encoder','quantizer_codebooks']) for r in quantizer_rows)
    result=dict(experiment='E13',training_seed=seed,training_seeds_used=[seed],max_model_seeds=3,
        complete=complete,accepted=False,status='executed_pending_statistical_summary' if complete else 'partial',
        training_runs=done_train,test_cells=done_test,total_training_runs=40,total_test_cells=40,
        actual_quantizer_recommendation_gradients_verified=verified_gradient,
        quantizer_parameters_actually_changed=all(all(r['parameter_changes'][k]['l2_change']>0
            for k in ['quantizer.encoder.','quantizer.codebooks']) for r in quantizer_rows),
        training=training_rows,test=test_rows,construction=construction,duration_seconds=time.perf_counter()-start,
        source=source_records(),selection_uses_test=False,gpu_training_started=True,
        limitations=['Candidate CE training uses 63 train-eligible negatives; final test uses the native decoder.',
            'Learnable quantizer is a content-PQ architecture initialized from train centroids, not the original unpersisted OPQ transform.',
            'Final hard legal masks may shrink after learning; all per-policy rejections and common hardening are reported.',
            'Single seed is conditional evidence; no family significance or superior-performance claim without paired statistical summary.'])
    write_json(ROOT/'results/E13'/f'seed{seed}'/'execution.json',result)
    if complete and verified_gradient and result['quantizer_parameters_actually_changed']:
        write_json(ROOT/'results/E13/verification.json',result)
    print(json.dumps(dict(complete=complete,accepted=False,training_runs=done_train,test_cells=done_test)),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,default=2024)
    p.add_argument('--category',choices=list(CATEGORIES),action='append');p.add_argument('--cpu-threads',type=int,default=3)
    p.add_argument('--write-design','--design-only',dest='write_design',action='store_true');a=p.parse_args()
    if a.write_design:print(json.dumps(write_design(),ensure_ascii=False),flush=True)
    else:run(a.seed,a.category,a.cpu_threads)
