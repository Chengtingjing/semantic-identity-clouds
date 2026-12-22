"""Frozen RPG scorer and mask-aware native graph audit, using existing full checkpoints."""
import sys, time, json, math, os
from pathlib import Path
from types import SimpleNamespace
from collections import Counter, defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from common import ROOT, RPG_REPO, CATEGORIES, sha256, write_json, progress, utc

sys.path.insert(0, str(RPG_REPO))

class FrozenRPG:
    def __init__(self, category, seed=2024, temperature=0.07):
        from genrec.models.RPG.model import RPG
        self.category, self.seed = category, seed
        self.cfg = CATEGORIES[category].copy()
        self.processed = RPG_REPO / "cache/AmazonReviews2014" / category / "processed"
        self.seq_path = self.processed / "all_item_seqs.json"
        self.sequences = json.loads(self.seq_path.read_text(encoding="utf-8"))
        self.mapping_path = self.processed / "id_mapping.json"
        self.mapping = json.loads(self.mapping_path.read_text(encoding="utf-8"))
        self.items = self.mapping['id2item']; self.item2id = self.mapping['item2id']
        self.n = len(self.items); self.d = self.cfg['digits']; self.k = 256
        self.sem_path = self.processed / f"text-embedding-3-large_OPQ{self.d},IVF1,PQ{self.d}x8.sem_ids"
        sem = json.loads(self.sem_path.read_text(encoding="utf-8"))
        self.base = np.zeros((self.n,self.d), dtype=np.int64)
        for item, code in sem.items(): self.base[self.item2id[item]] = code
        offsets = np.arange(self.d)*256 + 1
        item2tokens = {item: tuple((self.base[i]+offsets).tolist()) for item,i in self.item2id.items() if i}
        token = SimpleNamespace(item2tokens=item2tokens, item2token_versions={i:(c,) for i,c in item2tokens.items()},
                n_digit=self.d, codebook_size=256, max_token_seq_len=50, vocab_size=self.d*256+2,
                eos_token=self.d*256+1, ignored_label=-100, log=print)
        dataset = SimpleNamespace(n_items=self.n, item2id=self.item2id)
        config = dict(device='cuda', n_embd=448,n_layer=2,n_head=4,n_inner=1024,
                      activation_function='gelu_new',resid_pdrop=0.,embd_pdrop=.5,attn_pdrop=.5,
                      layer_norm_epsilon=1e-12,initializer_range=.02,temperature=temperature,
                      chunk_size=512,num_beams=self.cfg['beams'],n_edges=self.cfg['edges'],
                      propagation_steps=self.cfg['steps'],codebook_size=256)
        self.checkpoint = next(iter(sorted((RPG_REPO/'ckpt').glob(f"rpg_original_{category.lower()}_seed{seed}*.pth"))))
        self.model = RPG(config,dataset,token).cuda().eval()
        self.model.load_state_dict(torch.load(self.checkpoint,map_location='cuda',weights_only=True),strict=True)
        self.temperature = temperature
        emb = F.normalize(self.model.gpt2.wte.weight[1:-1],dim=-1).view(self.d,256,-1)
        self.sims = .5*(torch.bmm(emb,emb.transpose(1,2))+1)
        self.pop = np.zeros(self.n,dtype=np.int64)
        self.incoming = [Counter() for _ in range(self.n)]
        for sequence in self.sequences.values():
            ids = [self.item2id[item] for item in sequence[:-2]]
            for item in ids: self.pop[item] += 1
            for a,b in zip(ids[:-1],ids[1:]): self.incoming[b][a] += 1
        self.support = np.array([sum(x.values()) for x in self.incoming])
        pq = np.quantile(self.pop[1:],[.5,.9]); sq = np.quantile(self.support[1:],[.5,.9])
        self.bins = np.stack([np.where(self.pop<=pq[0],0,np.where(self.pop<pq[1],1,2)),
                              np.where(self.support<=sq[0],0,np.where(self.support<sq[1],1,2))],axis=1)
        self.identity = {"category":category,"seed":seed,"checkpoint":str(self.checkpoint),
            "checkpoint_sha256":sha256(self.checkpoint),"split_sha256":sha256(self.seq_path),
            "mapping_sha256":sha256(self.mapping_path),"quantizer_sha256":sha256(self.sem_path),
            "temperature":temperature,"scorer_source_sha256":sha256(RPG_REPO/'genrec/models/RPG/model.py'),
            "audit_source_sha256":sha256(__file__),"torch":torch.__version__,"native_budget":self.cfg}

    def queries(self, split):
        users, targets, inputs, lens = [], [], [], []
        for user, seq in self.sequences.items():
            seq = seq if split=='test' else seq[:-1]
            seq = seq[-51:]
            context = [self.item2id[i] for i in seq[:-1]]
            users.append(user); targets.append(self.item2id[seq[-1]])
            lens.append(len(context)); inputs.append(context+[0]*(50-len(context)))
        return np.asarray(users),np.asarray(targets),np.asarray(inputs),np.asarray(lens)

    def cache_logits(self, split, experiment='E02', batch=96):
        folder = ROOT/'program/cache/logits'/self.category/f'seed{self.seed}'/split
        folder.mkdir(parents=True,exist_ok=True)
        arr_path=folder/'token_logits.npy'; meta_path=folder/'identity.json'
        users, targets, inputs, lens = self.queries(split)
        identity={**self.identity,"split":split,"n_users":len(users),"complete":True}
        if meta_path.exists() and arr_path.exists():
            meta=json.loads(meta_path.read_text(encoding='utf-8'))
            if meta==identity: return np.load(arr_path,mmap_mode='r'),users,targets
            raise ValueError(f'Cached logit identity mismatch: {folder}')
        part=folder/'token_logits.partial.npy'
        state_path=folder/'cache_progress.json'
        start=0
        if state_path.exists() and part.exists():
            st=json.loads(state_path.read_text());
            if st['identity']!=self.identity: raise ValueError('Partial cache identity changed')
            start=st['done']; output=np.lib.format.open_memmap(part,mode='r+')
        else: output=np.lib.format.open_memmap(part,mode='w+',dtype=np.float32,shape=(len(users),self.d*256))
        with torch.inference_mode():
            for a in range(start,len(users),batch):
                b=min(a+batch,len(users)); ii=torch.as_tensor(inputs[a:b],device='cuda')
                ll=torch.as_tensor(lens[a:b],device='cuda')
                x=self.model.gpt2(inputs_embeds=self.model.gpt2.wte(self.model.item_id2tokens[ii]).mean(-2),
                    attention_mask=(ii!=0).long()).last_hidden_state
                x=x[torch.arange(b-a,device='cuda'),ll-1]
                token_emb=F.normalize(self.model.gpt2.wte.weight[1:-1],dim=-1).view(self.d,256,-1)
                logits=torch.stack([F.log_softmax(F.normalize(self.model.pred_heads[k](x),dim=-1)@token_emb[k].T/self.temperature,dim=-1)
                                    for k in range(self.d)],dim=1).reshape(b-a,-1)
                output[a:b]=logits.cpu().numpy(); output.flush()
                write_json(state_path,dict(identity=self.identity,done=b,total=len(users),updated_utc=utc()))
                if a==start or b==len(users) or a//batch%25==0:
                    print(f'LOGITS {self.category} {split} {b}/{len(users)} {100*b/len(users):.2f}%',flush=True)
                    progress(experiment,'cache_logits',b,len(users),category=self.category,split=split)
        del output; os.replace(part,arr_path); write_json(meta_path,identity)
        np.savez_compressed(folder/'users_targets.npz',user_id=users,target_id=targets)
        return np.load(arr_path,mmap_mode='r'),users,targets

    def cloud_families(self, maximum=8, position=None):
        """Train-only one-digit receipts. Controls share per-item exact distinct size."""
        pos=self.d-1 if position is None else position
        rng=np.random.default_rng(self.seed)
        policies=('transition','context','global','support')
        owners=defaultdict(set)
        for i in range(1,self.n): owners[tuple(self.base[i])].add(i)
        pools=defaultdict(list)
        for i in range(1,self.n): pools[tuple(self.bins[i])].append(i)
        candidates={p:{} for p in policies}; rejected={p:0 for p in policies}
        occupied={p:{code:next(iter(ids)) if len(ids)==1 else -1 for code,ids in owners.items()} for p in policies}
        for i in range(1,self.n):
            context_k=max(5,maximum-1)
            contexts=[(a,c) for a,c in sorted(self.incoming[i].items(),key=lambda kv:(-kv[1],kv[0])) if c>=2][:context_k]
            if not contexts:
                for p in policies: candidates[p][i]=[]
                continue
            votes=Counter()
            for a,c in contexts: votes[int(self.base[a,pos])]+=c
            signal=[x for x,c in sorted(votes.items(),key=lambda kv:(-kv[1],kv[0]))]
            local=list(dict.fromkeys(int(self.base[a,pos]) for a,c in contexts)); rng.shuffle(local)
            global_codes=np.unique(self.base[1:,pos]); rng.shuffle(global_codes)
            support_codes=np.unique(self.base[pools[tuple(self.bins[i])],pos]); rng.shuffle(support_codes)
            for p,codes in zip(policies,(signal,local,global_codes,support_codes)):
                valid=[]
                for code in codes:
                    if int(code)==int(self.base[i,pos]): continue
                    alt=self.base[i].copy(); alt[pos]=code; key=tuple(alt)
                    owner=occupied[p].get(key)
                    if owner is not None and owner!=i: rejected[p]+=1; continue
                    valid.append(alt)
                    if len(valid)>=maximum-1: break
                candidates[p][i]=valid
            shared=min(len(candidates[p][i]) for p in policies)
            for p in policies:
                candidates[p][i]=candidates[p][i][:shared]
                for alt in candidates[p][i]: occupied[p][tuple(alt)]=i
        clouds={}; mask=np.zeros((self.n,maximum),bool); mask[1:,0]=True
        for i in range(1,self.n):
            shared=len(candidates['transition'][i]); mask[i,1:1+shared]=True
        for p in policies:
            cloud=np.repeat(self.base[:,None,:],maximum,axis=1)
            for i,alts in candidates[p].items():
                for v,alt in enumerate(alts,1): cloud[i,v]=alt
            clouds[p]=cloud
        return clouds,mask,{"position":pos,"max_slots":maximum,"distinct_size_histogram":dict(Counter(mask[1:].sum(1).tolist())),
            "recipients":int((mask[1:].sum(1)>1).sum()),"rejected_other_owner":rejected,
            "padding_is_not_effective_coordinate":True,"support_bin_thresholds_train_only":True,
            "construction":f"top-{max(5,maximum-1)} predecessor count>=2; weighted distinct suffix choices; matched per-item feasible intersection",
            "base_collision_items":sum(len(v) for v in owners.values() if len(v)>1)}

    def graph(self, cloud, mask, key, experiment='E02'):
        """Streaming exact native max-pair graph. Single edited digit factorization."""
        folder=ROOT/'program/cache/graphs'/self.category/f'seed{self.seed}'
        folder.mkdir(parents=True,exist_ok=True); path=folder/f'{key}.npy';meta=folder/f'{key}.json'
        h=__import__('hashlib').sha256(cloud.tobytes()+mask.tobytes()).hexdigest()
        identity={"cloud_sha256":h,"checkpoint_sha256":self.identity['checkpoint_sha256'],"edges":self.cfg['edges'],
                  "reduction":"max over valid coordinate pairs","algorithm":"one-position exact factorization"}
        if path.exists() and meta.exists():
            if json.loads(meta.read_text())!=identity: raise ValueError('Graph identity mismatch')
            return torch.as_tensor(np.load(path),device='cuda')
        changed=np.any(cloud!=self.base[:,None,:],axis=(0,1)); positions=np.flatnonzero(changed)
        if len(positions)>1: raise NotImplementedError('Use general multi-position graph for this cloud')
        pos=int(positions[0]) if len(positions) else self.d-1
        base=torch.as_tensor(self.base,device='cuda'); alt=torch.as_tensor(cloud[:,:,pos],device='cuda'); valid=torch.as_tensor(mask,device='cuda')
        adjacency=np.zeros((self.n,self.cfg['edges']),np.int64)
        # Bound intermediate pair tensors below ~160 MiB; dense N^2 matrix is never allocated.
        block_i=256;block_j=2048
        with torch.inference_mode():
            for a in range(1,self.n,block_i):
                b=min(a+block_i,self.n); best_s=torch.full((b-a,self.cfg['edges']),-float('inf'),device='cuda')
                best_i=torch.zeros((b-a,self.cfg['edges']),dtype=torch.long,device='cuda')
                for c in range(1,self.n,block_j):
                    e=min(c+block_j,self.n); common=torch.zeros((b-a,e-c),device='cuda')
                    for k in range(self.d):
                        if k!=pos: common+=self.sims[k][base[a:b,k,None],base[None,c:e,k]]
                    pairs=self.sims[pos][alt[a:b,:,None,None],alt[None,None,c:e,:]]
                    pv=valid[a:b,:,None,None]&valid[None,None,c:e,:]
                    edited=pairs.masked_fill(~pv,-float('inf')).amax(dim=(1,3))
                    scores=(common+edited)/self.d
                    combined=torch.cat((best_s,scores),dim=1)
                    ids=torch.cat((best_i,torch.arange(c,e,device='cuda').expand(b-a,-1)),dim=1)
                    best_s,ix=combined.topk(self.cfg['edges'],dim=1);best_i=ids.gather(1,ix)
                adjacency[a:b]=best_i.cpu().numpy()
                if (a-1)//block_i%10==0 or b==self.n:
                    print(f'GRAPH {self.category} {key} {b-1}/{self.n-1} {100*(b-1)/(self.n-1):.2f}%',flush=True)
                    progress(experiment,'graph_build',b-1,self.n-1,category=self.category,graph=key)
        np.save(path,adjacency); write_json(meta,identity)
        return torch.as_tensor(adjacency,device='cuda')

def aggregate(scores, mask, mode, penalty=0.):
    """Padding-invariant coordinate reductions; invalid scores never count."""
    count=mask.sum(-1).clamp(min=1); masked=scores.masked_fill(~mask,-float('inf'))
    if mode=='max': return masked.max(-1).values
    if mode=='penalized_max': return masked.max(-1).values-penalty*count.float().log()
    if mode=='logsumexp': return torch.logsumexp(masked,dim=-1)-count.float().log()
    if mode=='mean': return scores.masked_fill(~mask,0).sum(-1)/count
    raise ValueError(mode)

def evaluate_graph(audit, logits, users, targets, cloud, mask, adjacency, mode='max', penalty=0.,
                   experiment='E02', label='eval', batch=None, seeds=2024, beam_scale=1.):
    """Original per-query stochastic initial nodes and graph propagation, valid sizes."""
    batch=batch or audit.cfg['batch']; n=len(users); beam=max(10,int(audit.cfg['beams']*beam_scale))
    versions=torch.as_tensor(cloud+np.arange(audit.d)*256,device='cuda')
    valid=torch.as_tensor(mask,device='cuda'); rng=torch.Generator(device='cuda').manual_seed(seeds)
    pred=np.zeros((n,10),np.int64); visited=np.zeros(n,np.int64); winner=np.zeros(n,np.int64)
    work=np.zeros(n,np.int64); latencies=[]
    start=time.perf_counter()
    with torch.inference_mode():
        for a in range(0,n,batch):
            b=min(a+batch,n); token=torch.as_tensor(np.array(logits[a:b]),device='cuda')
            nodes=torch.randint(1,audit.n,(b-a,beam),generator=rng,device='cuda')
            seen=[set(x) for x in nodes.cpu().tolist()]; torch.cuda.synchronize();t=time.perf_counter()
            for step in range(audit.cfg['steps']):
                neighbors=adjacency[nodes].reshape(b-a,-1); unique=[]
                for q in range(b-a):
                    ids=torch.unique(neighbors[q]); seen[q].update(ids.cpu().tolist())
                    if len(ids)<beam: raise ValueError('Insufficient graph neighbors for native beam')
                    unique.append(ids)
                ids=torch.nn.utils.rnn.pad_sequence(unique,batch_first=True,padding_value=0)
                m=valid[ids]; idx=versions[ids].reshape(b-a,-1)
                scores=token.gather(1,idx).reshape(b-a,ids.shape[1],cloud.shape[1],audit.d).mean(-1)
                item_scores=aggregate(scores,m,mode,penalty).masked_fill(ids==0,-float('inf'))
                selected=item_scores.topk(beam,dim=1).indices
                nodes=ids.gather(1,selected)
                work[a:b]+=m.sum(dim=(1,2)).cpu().numpy()
            torch.cuda.synchronize();latencies.append(time.perf_counter()-t)
            pred[a:b]=nodes[:,:10].cpu().numpy();visited[a:b]=[len(x) for x in seen]
            for q in range(b-a):
                ss=token[q][versions[nodes[q]]].mean(-1).masked_fill(~valid[nodes[q]],-float('inf'))
                winner[a+q]=int((ss.argmax(-1)>0).sum().item())
            if a==0 or (a//batch)%100==0 or b==n:
                print(f'EVAL {label} {b}/{n} {100*b/n:.2f}%',flush=True)
                progress(experiment,'evaluation',b,n,category=audit.category,cell=label)
    hit=pred==targets[:,None];ranks=np.arange(1,11); ndcg=(hit/np.log2(ranks+1)).sum(1)
    vectors=dict(user_id=users,target_id=targets,predictions=pred,**{'ndcg@10':ndcg,'recall@10':hit.any(1).astype(float)},
                 visited=visited,coordinate_evaluations=work,alternate_winning_top10_count=winner)
    return vectors,{"ndcg@10":float(ndcg.mean()),"recall@10":float(hit.any(1).mean()),"users":n,
                    "elapsed_seconds":time.perf_counter()-start,"mean_visited":float(visited.mean()),
                    "mean_coordinate_evaluations":float(work.mean()),"alternate_winning_top10_rate":float(winner.sum()/(n*10)),
                    "batch_latency_p50_seconds":float(np.quantile(latencies,.5)),"batch_latency_p95_seconds":float(np.quantile(latencies,.95)),
                    "cuda_peak_allocated_bytes":int(torch.cuda.max_memory_allocated())}

def validate_padding():
    s=torch.tensor([[1.,9.,1.],[2.,3.,100.]],device='cuda');m=torch.tensor([[True,True,False],[True,True,False]],device='cuda')
    for mode in ('max','penalized_max','logsumexp','mean'):
        x=aggregate(s,m,mode,.1);y=aggregate(s[:,:2],m[:,:2],mode,.1)
        if not torch.allclose(x,y): raise AssertionError(f'Padding invariance failed: {mode}')
    return True
