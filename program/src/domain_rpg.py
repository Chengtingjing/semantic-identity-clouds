"""Independent train-only CF-SVD/PQ and official RPG architecture on external domains.

This is an adapted, independently trained system, not a frozen Amazon intervention.
"""
import json,math,hashlib,sys,time
from collections import Counter,defaultdict
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from common import ROOT,RPG_REPO,write_json,sha256,utc,progress
from rpg_audit import FrozenRPG,aggregate
from e02_matrix import existing,save_cell
from evidence import array_hash,owner_check
from checkpoint_transaction import select_snapshot,commit_epoch,recover_selected,state_hash

def load_domain(dataset,protocol,fraction,seed):
    folder=ROOT/'program/assets/datasets'/dataset/'prepared'/protocol
    source=json.loads((folder/'sequences.json').read_text(encoding='utf-8'))
    catalog=json.loads((folder/'catalog.json').read_text(encoding='utf-8'))
    old=sorted(map(int,catalog['raw_item_to_id'].values()))
    ordered=sorted(old,key=lambda i:hashlib.sha256(f'{seed}:{i}'.encode()).hexdigest())
    retained=set(ordered[:max(32,int(len(old)*fraction))]);mapping={i:j+1 for j,i in enumerate(sorted(retained))}
    data={split:{u:[mapping[i] for i in seq if i in retained] for u,seq in users.items()}
          for split,users in source.items()}
    data['train']={u:s for u,s in data['train'].items() if len(s)>=2}
    report=dict(dataset=dataset,protocol=protocol,fraction=fraction,train_catalog=len(mapping),
       original_train_catalog=len(old),selection='fixed master-seed hash of training catalog IDs; no test selection',
       sequence_sha256=sha256(folder/'sequences.json'),catalog_sha256=sha256(folder/'catalog.json'),
       retained_id_hash=array_hash(np.array(sorted(retained))),
       event_retention={s:dict(before=sum(map(len,source[s].values())),after=sum(map(len,data[s].values()))) for s in source},
       task='positive movie rating next-item' if dataset=='movielens1m' else 'artist tag-event next-item; not listening chronology',
       interpretation='each catalog scale is a separately trained task; metric values across scales are not index-only causal effects')
    return data,report,len(mapping)+1

def quantize(data,n,seed,folder):
    import faiss
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    ident=dict(train_data_hash=hashlib.sha256(json.dumps(data['train'],sort_keys=True).encode()).hexdigest(),
               seed=seed,n_items=n,source_sha256=sha256(__file__),feature='train-only user-item event-count CF SVD32',
               quantizer='FAISS PQ8x4; actual fitted centroids; unique owner-disambiguation suffix when needed')
    p=folder/'quantizer.npz';meta=folder/'quantizer.json'
    if p.exists() and meta.exists():
        m=json.loads(meta.read_text());
        if m['identity']!=ident or m['sha256']!=sha256(p):raise ValueError('External quantizer identity mismatch')
        z=dict(np.load(p));return z['base'],m
    rr=[];cc=[];vv=[]
    for row,seq in enumerate(data['train'].values()):
        for item,count in Counter(seq).items():rr.append(row);cc.append(item-1);vv.append(count)
    matrix=csr_matrix((vv,(rr,cc)),shape=(len(data['train']),n-1),dtype=np.float32)
    rank=min(32,min(matrix.shape)-1)
    if rank<8:raise ValueError('Insufficient training feature rank')
    svd=TruncatedSVD(n_components=rank,random_state=seed,n_iter=7);svd.fit(matrix)
    x=(svd.components_.T*svd.singular_values_[None,:]).astype(np.float32)
    x=np.pad(x,((0,0),(0,32-rank)));x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    faiss.omp_set_num_threads(3);pq=faiss.ProductQuantizer(32,8,4);pq.cp.seed=seed;pq.cp.niter=25;pq.train(x)
    packed=pq.compute_codes(x);codes=np.stack([(packed[:,j//2]>>(4*(j%2)))&15 for j in range(8)],axis=1).astype(np.int64)
    centroids=faiss.vector_to_array(pq.centroids).reshape(8,16,4)
    reconstructed=np.concatenate([centroids[j,codes[:,j]] for j in range(8)],axis=1)
    err=float(np.max(np.abs(reconstructed-pq.decode(packed))))
    if err>1e-6:raise ValueError('Packed PQ digit interpretation mismatch')
    groups=defaultdict(list)
    for i,c in enumerate(codes):groups[tuple(c)].append(i)
    maximum=max(map(len,groups.values()));suffix=0 if maximum==1 else math.ceil(math.log(maximum,16))
    base=np.zeros((n,8+suffix),np.int64);base[1:,:8]=codes
    for ids in groups.values():
        for serial,i in enumerate(ids):
            for j in range(suffix):base[i+1,8+j]=(serial//(16**j))%16
    if len(set(map(tuple,base[1:])))!=n-1:raise ValueError('Non-unique external canonical owners')
    np.savez_compressed(p,base=base,pq_centroids=centroids,svd_components=svd.components_,
       svd_singular_values=svd.singular_values_,train_item_features=x)
    m=dict(identity=ident,sha256=sha256(p),learned_pq_digits=8,owner_suffix_digits=suffix,
       collision_groups=sum(len(v)>1 for v in groups.values()),max_original_collision=maximum,packed_decode_max_error=err,
       train_rows=matrix.shape[0],parameters_fit_without_heldout=True)
    write_json(meta,m);return base,m

def make_model(base,k=16,width=128,device='cuda'):
    sys.path.insert(0,str(RPG_REPO));from genrec.models.RPG.model import RPG
    n,d=base.shape;items={str(i):i for i in range(1,n)}
    tokens={str(i):tuple((base[i]+np.arange(d)*k+1).tolist()) for i in range(1,n)}
    tokenizer=SimpleNamespace(item2tokens=tokens,item2token_versions={i:(c,) for i,c in tokens.items()},
       n_digit=d,codebook_size=k,max_token_seq_len=50,vocab_size=d*k+2,eos_token=d*k+1,ignored_label=-100,log=print)
    dataset=SimpleNamespace(n_items=n,item2id=items)
    config=dict(device=device,n_embd=width,n_layer=2,n_head=4,n_inner=1024 if width==448 else width*4,activation_function='gelu_new',
       resid_pdrop=0. if width==448 else .1,embd_pdrop=.5 if width==448 else .1,attn_pdrop=.5 if width==448 else .1,layer_norm_epsilon=1e-12,initializer_range=.02,
       temperature=.07,chunk_size=256,num_beams=100,n_edges=min(30,n-1),propagation_steps=3,codebook_size=k)
    return RPG(config,dataset,tokenizer).to(device),config

def training_windows(data):
    inputs=[];labels=[]
    for seq in data['train'].values():
        for start in range(0,len(seq)-1,50):
            xx=seq[start:start+50];yy=seq[start+1:start+51];length=len(yy);xx=xx[:length]
            inputs.append(xx+[0]*(50-length));labels.append(yy+[-100]*(50-length))
    return np.array(inputs,np.int64),np.array(labels,np.int64)

def query_arrays(data,split):
    users=[];targets=[];contexts=[];lengths=[]
    for user,history in data['train'].items():
        context=list(history)
        if split=='test':context+=data.get('val',{}).get(user,[])
        for index,target in enumerate(data.get(split,{}).get(user,[])):
            prefix=context[-50:]
            if prefix:
                users.append(user);targets.append(target);contexts.append(prefix+[0]*(50-len(prefix)));lengths.append(len(prefix))
            context.append(target)
    return np.asarray(users),np.asarray(targets,np.int64),np.asarray(contexts,np.int64),np.asarray(lengths,np.int64)

def encode(model,inputs,lengths,d,k):
    ids=torch.as_tensor(inputs,device='cuda');lens=torch.as_tensor(lengths,device='cuda')
    h=model.gpt2(inputs_embeds=model.gpt2.wte(model.item_id2tokens[ids]).mean(-2),attention_mask=(ids!=0).long()).last_hidden_state
    h=h[torch.arange(len(ids),device='cuda'),lens-1]
    embedding=F.normalize(model.gpt2.wte.weight[1:-1],dim=-1).view(d,k,-1)
    return torch.stack([F.log_softmax(F.normalize(model.pred_heads[j](h),dim=-1)@embedding[j].T/model.temperature,dim=-1) for j in range(d)],dim=1).reshape(len(ids),d*k)

def train(model,base,data,folder,seed,epochs=50,patience=8):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);latest=folder/'latest.pth';best=folder/'best.pth';done=folder/'training.json'
    identity=dict(source_sha256=sha256(__file__),official_rpg_model_sha256=sha256(RPG_REPO/'genrec/models/RPG/model.py'),
       base_hash=array_hash(base),train_hash=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest(),
       checkpoint_transaction_sha256=sha256(ROOT/'program/src/checkpoint_transaction.py'),
       seed=seed,epochs_cap=epochs,patience=patience,batch=64,lr=.001,selection='validation token loss only',
       model='official RPG class; width128 2layers 4heads independently trained domain adaptation')
    if done.exists():
        meta=json.loads(done.read_text());
        if meta['identity']!=identity or meta['best_sha256']!=sha256(best):raise ValueError('Completed domain model identity changed')
        state=torch.load(best,map_location='cuda',weights_only=False);model.load_state_dict(state['model'],strict=True);return meta
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    x,y=training_windows(data);_,vt,vx,vl=query_arrays(data,'val');d=base.shape[1];k=16
    if len(vt)==0:raise ValueError('No domain validation queries')
    rng=np.random.default_rng(seed);start=0;best_loss=float('inf');bad=0;history=[];selected_best=None;training_seconds=0.
    initial_hash=hashlib.sha256(torch.cat([p.detach().flatten().cpu() for p in model.parameters()]).numpy().tobytes()).hexdigest()
    if latest.exists():
        state=torch.load(latest,map_location='cuda',weights_only=False)
        if state['identity']!=identity:raise ValueError('Partial training identity changed')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);start=state['epoch']+1
        best_loss,bad,history=state['best_loss'],state['bad'],state['history'];rng.bit_generator.state=state['numpy_rng']
        torch.set_rng_state(state['cpu_rng'].cpu());torch.cuda.set_rng_state(state['cuda_rng'].cpu())
        selected_best=recover_selected(state,best,'validation_token_loss','min')
        initial_hash=state['initial_hash'];training_seconds=state.get('training_seconds',0.)
    for epoch in range(start,epochs) if bad<patience else []:
        epoch_begin=time.perf_counter()
        model.train();losses=[]
        for begin in range(0,len(x),64):
            if begin==0:order=rng.permutation(len(x))
            ix=order[begin:begin+64];ii=torch.as_tensor(x[ix],device='cuda');ll=torch.as_tensor(y[ix],device='cuda')
            loss=model(dict(input_ids=ii,attention_mask=(ii!=0).long(),labels=ll)).loss
            if not torch.isfinite(loss):raise ValueError('Nonfinite RPG training loss')
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
        model.eval();values=[]
        with torch.inference_mode():
            for begin in range(0,len(vt),128):
                stop=min(begin+128,len(vt));logits=encode(model,vx[begin:stop],vl[begin:stop],d,k)
                idx=torch.as_tensor(base[vt[begin:stop]]+np.arange(d)*k,device='cuda')
                values.extend((-logits.gather(1,idx).mean(1)).cpu().tolist())
        val=float(np.mean(values));row=dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation_token_loss=val)
        history.append(row);improved=val<best_loss
        if improved:best_loss=val;bad=0;selected_best=select_snapshot(model,epoch,val,identity)
        else:bad+=1
        training_seconds+=time.perf_counter()-epoch_begin
        state=dict(identity=identity,model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,
            best_loss=best_loss,bad=bad,history=history,numpy_rng=rng.bit_generator.state,
            cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),selected_best=selected_best,
            initial_hash=initial_hash,training_seconds=training_seconds)
        commit_epoch(state,latest,best,'validation_token_loss','min')
        print('DOMAIN_TRAIN '+json.dumps(row),flush=True)
        progress('E11','domain_training',epoch+1,epochs,model_folder=str(folder),validation_loss=val)
        if bad>=patience:break
    state=torch.load(best,map_location='cuda',weights_only=False);model.load_state_dict(state['model'],strict=True);model.eval()
    final_hash=hashlib.sha256(torch.cat([p.detach().flatten().cpu() for p in model.parameters()]).numpy().tobytes()).hexdigest()
    if final_hash==initial_hash:raise ValueError('Neural training did not change weights')
    meta=dict(identity=identity,history=history,best_epoch=state['epoch']+1,best_sha256=sha256(best),
       selected_model_state_sha256=state_hash(state['model']),training_seconds=training_seconds,
       trained_windows=len(x),selected_validation_loss=best_loss,real_neural_weights_changed=True)
    write_json(done,meta);return meta

class DomainAudit(FrozenRPG):
    def __init__(self,category,data,base,model,config,checkpoint,identity,seed):
        self.category,self.seed,self.n,self.d,self.k=category,seed,len(base),base.shape[1],config['codebook_size']
        self.base,self.model,self.data=base,model.eval(),data
        self.cfg=dict(digits=self.d,beams=100,edges=min(30,self.n-1),steps=3,batch=32)
        self.identity={**identity,'category':category,'seed':seed,'checkpoint_sha256':sha256(checkpoint),
          'audit_source_sha256':sha256(__file__),'native_budget':self.cfg,'temperature':.07}
        emb=F.normalize(model.gpt2.wte.weight[1:-1],dim=-1).view(self.d,self.k,-1);self.sims=.5*(torch.bmm(emb,emb.transpose(1,2))+1)
        self.pop=np.zeros(self.n,np.int64);self.incoming=[Counter() for _ in range(self.n)]
        for seq in data['train'].values():
            for i,c in Counter(seq).items():self.pop[i]+=c
            for p,q in zip(seq[:-1],seq[1:]):self.incoming[q][p]+=1
        self.support=np.array([sum(c.values()) for c in self.incoming]);pq=np.quantile(self.pop[1:],[.5,.9]);sq=np.quantile(self.support[1:],[.5,.9])
        self.bins=np.stack([np.where(self.pop<=pq[0],0,np.where(self.pop<pq[1],1,2)),np.where(self.support<=sq[0],0,np.where(self.support<sq[1],1,2))],axis=1)

    def queries(self,split):return query_arrays(self.data,split)

    def cache_logits(self,split,experiment='E11',batch=128):
        folder=ROOT/'program/cache/domain_logits'/self.category/f'seed{self.seed}'/split;folder.mkdir(parents=True,exist_ok=True)
        p=folder/'token_logits.npy';m=folder/'identity.json';users,targets,x,l=self.queries(split)
        identity={**self.identity,'split':split,'query_hash':array_hash(x)+array_hash(targets)+array_hash(users),'complete':True}
        if p.exists() and m.exists():
            if json.loads(m.read_text())!=identity:raise ValueError('Domain query cache identity changed')
            return np.load(p,mmap_mode='r'),users,targets
        temp=p.with_name('token_logits.partial.npy');arr=np.lib.format.open_memmap(temp,mode='w+',dtype=np.float32,shape=(len(users),self.d*self.k))
        with torch.inference_mode():
            for begin in range(0,len(users),batch):
                stop=min(begin+batch,len(users));arr[begin:stop]=encode(self.model,x[begin:stop],l[begin:stop],self.d,self.k).cpu().numpy()
        arr.flush();del arr;temp.replace(p);write_json(m,identity);return np.load(p,mmap_mode='r'),users,targets

def evaluate(a,logits,users,targets,cloud,mask,graph,label,experiment='E11',batch=32):
    versions=torch.as_tensor(cloud+np.arange(a.d)*a.k,device='cuda');valid=torch.as_tensor(mask,device='cuda')
    rng=torch.Generator(device='cuda').manual_seed(a.seed);n=len(users);beam=a.cfg['beams']
    pred=np.zeros((n,10),np.int64);visited=np.zeros(n,np.int64);work=np.zeros(n,np.int64);winner=np.zeros(n,np.int64)
    start=time.perf_counter()
    with torch.inference_mode():
        for begin in range(0,n,batch):
            stop=min(begin+batch,n);token=torch.as_tensor(np.array(logits[begin:stop]),device='cuda')
            nodes=torch.randint(1,a.n,(stop-begin,beam),device='cuda',generator=rng);seen=[set(r) for r in nodes.cpu().tolist()]
            for _ in range(a.cfg['steps']):
                nei=graph[nodes].reshape(stop-begin,-1);uni=[]
                for q,row in enumerate(nei):
                    ids=torch.unique(row);ids=ids[ids>0];seen[q].update(ids.cpu().tolist());uni.append(ids)
                ids=torch.nn.utils.rnn.pad_sequence(uni,batch_first=True,padding_value=0);m=valid[ids]
                values=token.gather(1,versions[ids].reshape(stop-begin,-1)).reshape(stop-begin,ids.shape[1],cloud.shape[1],a.d).mean(-1)
                score=aggregate(values,m,'max').masked_fill(ids==0,-float('inf'));nodes=ids.gather(1,score.topk(beam,dim=1).indices)
                work[begin:stop]+=m.sum((1,2)).cpu().numpy()
            pred[begin:stop]=nodes[:,:10].cpu().numpy();visited[begin:stop]=list(map(len,seen))
            for q in range(stop-begin):
                scores=token[q][versions[nodes[q,:10]]].mean(-1).masked_fill(~valid[nodes[q,:10]],-float('inf'))
                winner[begin+q]=int((scores.argmax(-1)>0).sum())
            if begin==0 or stop==n or begin//batch%100==0:
                print(f'E11_EVAL {label} {stop}/{n} {100*stop/n:.2f}%',flush=True);progress(experiment,'evaluation',stop,n,cell=label)
    hit=pred==targets[:,None];ndcg=(hit/np.log2(np.arange(1,11)+1)).sum(1)
    z=dict(user_id=users,target_id=targets,predictions=pred,**{'ndcg@10':ndcg,'recall@10':hit.any(1).astype(float)},
       visited=visited,coordinate_evaluations=work,alternate_winning_top10_count=winner)
    return z,dict(users=n,**{'ndcg@10':float(ndcg.mean()),'recall@10':float(hit.any(1).mean())},
       elapsed_seconds=time.perf_counter()-start,mean_visited=float(visited.mean()),mean_coordinate_evaluations=float(work.mean()),
       alternate_winning_top10_rate=float(winner.sum()/(n*10)))
