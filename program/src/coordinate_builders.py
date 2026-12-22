"""Train-only, owner-legal M=2 heuristic coordinate constructions for E06.

These are actual audit policies, not claimed reproductions of published complete
systems or multiple-PQ assignments.  All neural/PQ models stay frozen.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np

STRATEGIES=("transition_receipt","static_suffix_pool","embedding_neighbor","transition_diversity")
GEOMETRY_QUANTILES=[.2,.4,.6,.8]


def array_hash(a):
    a=np.ascontiguousarray(a);h=hashlib.sha256()
    h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def file_hash(path):
    h=hashlib.sha256()
    with open(path,"rb") as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def _save_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".partial")
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    temp.replace(path)


def _balance(a,b):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    if not a.size:return dict(n=0,signal_mean=None,null_mean=None,smd=None,wasserstein1=None)
    sd=np.sqrt((a.var()+b.var())/2)
    return dict(n=int(a.size),signal_mean=float(a.mean()),null_mean=float(b.mean()),
                smd=float((a.mean()-b.mean())/sd) if sd>0 else (0. if np.array_equal(a,b) else None),
                paired_max_abs=float(np.max(np.abs(a-b))),
                wasserstein1=float(np.mean(np.abs(np.sort(a)-np.sort(b)))))


def _hist(values):
    return {str(tuple(int(v) for v in k) if isinstance(k,tuple) else k):int(n) for k,n in Counter(values).items()}


def learned_distance(audit,position):
    sim=audit.sims[position]
    if hasattr(sim,"detach"):sim=sim.detach().cpu().numpy()
    sim=np.asarray(sim,dtype=np.float64)
    if sim.shape!=(audit.k,audit.k) or not np.isfinite(sim).all() or sim.min()<-1e-5 or sim.max()>1.00001:
        raise ValueError("Expected finite shifted learned-token cosine in [0,1]")
    return np.clip(2*(1-sim),0,2)


def fit_train_pca(train,seed=2024,dimensions=64):
    """Fixed randomized unwhitened PCA, fitted exclusively on supplied train rows."""
    x=np.asarray(train,dtype=np.float32)
    if x.ndim!=2 or len(x)<3 or not np.isfinite(x).all():raise ValueError("Invalid training embedding matrix")
    retained=min(dimensions,len(x)-1,x.shape[1]);rank=min(retained+16,len(x),x.shape[1])
    mean=x.mean(axis=0,dtype=np.float64).astype(np.float32)
    centered=x-mean
    omega=np.random.default_rng(seed).normal(size=(x.shape[1],rank)).astype(np.float32)
    q=np.linalg.qr(centered@omega,mode="reduced")[0]
    q=np.linalg.qr(centered@(centered.T@q),mode="reduced")[0]  # exactly one fixed power iteration
    _,singular,vt=np.linalg.svd(q.T@centered,full_matrices=False)
    components=vt[:retained].astype(np.float32)
    # Avoid a full double-precision copy of large catalog embeddings.
    total=sum(float(np.sum(centered[start:start+2048].astype(np.float64)**2))
              for start in range(0,len(centered),2048))
    fraction=float(np.sum(singular[:retained].astype(np.float64)**2)/total) if total>0 else 0.
    return mean,components,singular[:retained].astype(np.float32),fraction


def exact_neighbors(features,ids,n_items,topk=64,callback=None):
    """Exact cosine nearest neighbors in the fixed PCA space, with stable ID ties."""
    features=np.asarray(features,dtype=np.float32);ids=np.asarray(ids,dtype=np.int64)
    if len(ids)<2:raise ValueError("At least two usable train embeddings required")
    width=min(topk,len(ids)-1)
    output=np.zeros((n_items,width),dtype=np.int64)
    for start in range(0,len(ids),128):
        stop=min(start+128,len(ids));query=features[start:stop];query_ids=ids[start:stop]
        best_s=np.full((stop-start,width),-np.inf,dtype=np.float32)
        best_i=np.zeros((stop-start,width),dtype=np.int64)
        for rstart in range(0,len(ids),4096):
            rend=min(rstart+4096,len(ids));scores=query@features[rstart:rend].T
            donors=ids[rstart:rend]
            scores[query_ids[:,None]==donors[None,:]]=-np.inf
            joined_s=np.concatenate((best_s,scores),axis=1)
            joined_i=np.concatenate((best_i,np.broadcast_to(donors,(len(query_ids),len(donors)))),axis=1)
            chosen=np.argpartition(-joined_s,width-1,axis=1)[:,:width]
            for row in range(len(query_ids)):
                indexes=chosen[row];threshold=joined_s[row,indexes].min()
                higher=np.flatnonzero(joined_s[row]>threshold)
                ties=np.flatnonzero(joined_s[row]==threshold)
                needed=width-len(higher)
                if needed:
                    ties=ties[np.argsort(joined_i[row,ties],kind="stable")][:needed]
                indexes=np.r_[higher,ties]
                order=np.lexsort((joined_i[row,indexes],-joined_s[row,indexes]))
                indexes=indexes[order[:width]]
                best_s[row]=joined_s[row,indexes];best_i[row]=joined_i[row,indexes]
        if (best_i<=0).any():raise ValueError("Nearest-neighbor pool contains padding")
        output[query_ids]=best_i
        if callback:callback(stop,len(ids))
    return output


def prepare_text_neighbors(audit,folder,seed=2024,callback=None):
    """Read native raw sent_emb; train-only PCA and neighbor cache with receipts."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    path=Path(audit.processed)/"text-embedding-3-large.sent_emb"
    if not path.exists():raise FileNotFoundError(f"Required existing embedding asset missing: {path}")
    dimension=3072
    if path.stat().st_size!=(audit.n-1)*dimension*4:
        raise ValueError("sent_emb byte size does not agree with float32 ID1..n-1/3072 format")
    train_ids=np.flatnonzero(np.asarray(audit.pop)>0);train_ids=train_ids[train_ids>0]
    identity=dict(source=str(path),source_sha256=file_hash(path),mapping_sha256=audit.identity['mapping_sha256'],
                  builder_sha256=file_hash(__file__),train_ids_sha256=array_hash(train_ids),seed=seed,
                  pca_dimensions=64,oversampling=16,power_iterations=1,whiten=False,neighbor_topk=64)
    meta_path=folder/"text_neighbors.json";raw_path=folder/"text_neighbors.npz";pca_path=folder/"text_pca64.npz"
    if meta_path.exists() and raw_path.exists() and pca_path.exists():
        old=json.loads(meta_path.read_text(encoding="utf-8"))
        if old['identity']!=identity or old['neighbors_sha256']!=file_hash(raw_path) or old['pca_sha256']!=file_hash(pca_path):
            raise ValueError("Text-neighbor cache identity or parameter hash mismatch")
        with np.load(raw_path,allow_pickle=False) as z:return z['donor_ids'],old
    raw=np.memmap(path,mode="r",dtype=np.float32,shape=(audit.n-1,dimension))
    train=np.asarray(raw[train_ids-1],dtype=np.float32)
    mean,components,singular,fraction=fit_train_pca(train,seed,64)
    reduced=(train-mean)@components.T
    norm=np.linalg.norm(reduced,axis=1)
    good=norm>1e-12
    usable_ids=train_ids[good]
    normalized=reduced[good]/norm[good,None]
    donors=exact_neighbors(normalized,usable_ids,audit.n,64,callback)
    np.savez_compressed(pca_path,mean=mean,components=components,singular_values=singular,
                        fit_train_item_ids=train_ids,usable_item_ids=usable_ids,
                        explained_training_variance_fraction=np.array(fraction))
    np.savez_compressed(raw_path,donor_ids=donors)
    meta=dict(identity=identity,complete=True,fit_train_items=int(len(train_ids)),
              usable_train_items=int(len(usable_ids)),zero_projected_norm_items=int((~good).sum()),
              fitted_components=int(components.shape[0]),explained_training_variance_fraction=fraction,
              neighbor_geometry="exact cosine in normalized train-fit unwhitened randomized PCA64 text space, not original3072 cosine",
              row_order="native tokenizer float32 binary: row0->itemID1; mapping hash bound",
              no_test_fit=True,neighbors_sha256=file_hash(raw_path),pca_sha256=file_hash(pca_path))
    _save_json(meta_path,meta)
    return donors,meta


def build_coordinate_pair(audit,strategy,seed=2024,position=None,neighbor_donors=None):
    """Return signal_cloud, matched_null_cloud, shared_mask, construction_metadata."""
    if strategy not in STRATEGIES:raise ValueError(strategy)
    pos=audit.d-1 if position is None else int(position)
    if not 0<=pos<audit.d:raise ValueError("Invalid edit position")
    base=np.asarray(audit.base,dtype=np.int64);n,d=base.shape
    if (n,d)!=(audit.n,audit.d):raise ValueError("Audit shape mismatch")
    pop=np.asarray(audit.pop);support=np.asarray(audit.support);bins=np.asarray(audit.bins)
    eligible=np.flatnonzero(pop>0);eligible=eligible[eligible>0];eligible_set=set(eligible.tolist())
    rng=np.random.default_rng(seed)
    distance=learned_distance(audit,pos)
    tokens=np.unique(base[eligible,pos])
    pairs=distance[np.ix_(tokens,tokens)][np.triu_indices(len(tokens),1)]
    edges=np.unique(np.quantile(pairs,GEOMETRY_QUANTILES)) if len(pairs) else np.array([])
    geo=np.searchsorted(edges,distance,side="right")
    pools=defaultdict(lambda:defaultdict(list));all_tokens=defaultdict(list)
    for donor in eligible:
        token=int(base[donor,pos]);signature=tuple(int(v) for v in bins[donor])
        pools[signature][token].append(int(donor));all_tokens[token].append(int(donor))
    static_tokens=sorted(all_tokens,key=lambda t:(-len(all_tokens[t]),t))
    canonical_owners=defaultdict(set)
    for i in range(1,n):canonical_owners[tuple(base[i])].add(i)
    signal_owned={code:set(ids) for code,ids in canonical_owners.items()}
    signal=np.repeat(base[:,None,:],2,axis=1);null=signal.copy()
    requested=np.zeros((n,2),bool);requested[1:,0]=True
    signal_source=np.full(n,-1,dtype=np.int64);null_source=signal_source.copy()
    rejected=Counter();proposal_recipients=0;candidate_counts=[]
    def proposals(i):
        if strategy=="static_suffix_pool":
            return [(token,min(all_tokens[token])) for token in static_tokens]
        if strategy=="embedding_neighbor":
            if neighbor_donors is None:raise ValueError("Embedding strategy requires train-only prepared neighbors")
            rows=[];seen=set()
            for donor in neighbor_donors[i]:
                donor=int(donor)
                if donor not in eligible_set:continue
                token=int(base[donor,pos])
                if token not in seen:rows.append((token,donor));seen.add(token)
            return rows
        contexts=[(int(a),int(count)) for a,count in sorted(audit.incoming[i].items(),key=lambda v:(-v[1],v[0]))
                  if int(a) in eligible_set and count>=2][:5]
        votes=Counter();sources=defaultdict(list)
        for donor,count in contexts:
            token=int(base[donor,pos]);votes[token]+=count;sources[token].append((donor,count))
        if strategy=="transition_receipt":
            order=sorted(votes,key=lambda token:(-votes[token],token))
        else:
            order=sorted(votes,key=lambda token:(-distance[int(base[i,pos]),token],-votes[token],token))
        return [(token,min(sources[token],key=lambda pair:(-pair[1],pair[0]))[0]) for token in order]
    for i in rng.permutation(eligible):
        candidates=proposals(int(i))
        if candidates:proposal_recipients+=1
        for token,donor in candidates:
            if token==int(base[i,pos]):continue
            alt=base[i].copy();alt[pos]=token;code=tuple(alt)
            if signal_owned.get(code,set())-{int(i)}:
                rejected['signal_other_owner']+=1;continue
            signal[i,1]=alt;signal_source[i]=donor;requested[i,1]=True
            signal_owned.setdefault(code,set()).add(int(i));break
    # Reserve the provided signal vocabulary across interventions, then allocate
    # only distinct/null legal codes; no donor full ID is rebound to recipient.
    null_owned={code:set(ids) for code,ids in signal_owned.items()}
    shared=requested.copy()
    for i in rng.permutation(eligible):
        if not requested[i,1]:continue
        source=int(signal_source[i]);stoken=int(signal[i,1,pos]);btoken=int(base[i,pos])
        source_bins=tuple(int(v) for v in bins[source]);target_bin=int(geo[btoken,stoken])
        feasible=[]
        for token,donors in pools[source_bins].items():
            if token in (stoken,btoken) or int(geo[btoken,token])!=target_bin:continue
            alt=base[i].copy();alt[pos]=token;code=tuple(alt)
            if null_owned.get(code,set())-{int(i)}:
                rejected['null_other_owner']+=1;continue
            donor_pool=[a for a in donors if a!=source and a!=i]
            if donor_pool:feasible.append((token,donor_pool,code))
        candidate_counts.append(len(feasible))
        if not feasible:
            shared[i,1]=False;rejected['no_exact_bin_geometry_legal_null']+=1;continue
        token,donors,code=feasible[int(rng.integers(len(feasible)))]
        donor=int(donors[int(rng.integers(len(donors)))])
        null[i,1,pos]=token;null_source[i]=donor
        null_owned.setdefault(code,set()).add(int(i))
    recipients=np.flatnonzero(shared[:,1]);sd=signal_source[recipients];nd=null_source[recipients]
    st=signal[recipients,1,pos];nt=null[recipients,1,pos];bt=base[recipients,pos]
    assert np.array_equal(bins[sd],bins[nd]) and np.array_equal(geo[bt,st],geo[bt,nt])
    assert np.all(sd!=nd) and np.all(st!=nt)
    for cloud in (signal,null):
        for i in recipients:
            alt=cloud[i,1];assert np.sum(alt!=base[i])==1 and alt[pos]!=base[i,pos]
            assert not (canonical_owners.get(tuple(alt),set())-{int(i)})
    expected=int(requested[:,1].sum());kept=int(len(recipients))
    metadata=dict(strategy=strategy,seed=seed,position=pos,maximum_coordinates=2,
                  training_source_rule="donors and recipients pop>0; all bins/counts/incoming from train prefix sequence[:-2]",
                  proposed_recipients=proposal_recipients,original_legal_signal_recipients=expected,
                  retained_shared_recipients=kept,recipient_retention=kept/expected if expected else None,
                  common_support_empty=kept==0,signal_original_mask_sha256=array_hash(requested),
                  shared_mask_sha256=array_hash(shared),signal_cloud_sha256=array_hash(signal),null_cloud_sha256=array_hash(null),
                  valid_size_histogram=_hist(shared[1:].sum(1).tolist()),rejections=dict(rejected),
                  null_distinct_token_feasibility_histogram=_hist(candidate_counts),
                  exact_recipient_and_per_item_size_match=True,exact_source_pop_support_bin_match=True,
                  signal_source_joint_bin_histogram=_hist([tuple(x) for x in bins[sd]]),
                  null_source_joint_bin_histogram=_hist([tuple(x) for x in bins[nd]]),
                  donor_log1p_pop_balance=_balance(np.log1p(pop[sd]),np.log1p(pop[nd])),
                  donor_log1p_support_balance=_balance(np.log1p(support[sd]),np.log1p(support[nd])),
                  recipient_log1p_pop_balance=_balance(np.log1p(pop[recipients]),np.log1p(pop[recipients])),
                  recipient_log1p_support_balance=_balance(np.log1p(support[recipients]),np.log1p(support[recipients])),
                  geometry=dict(proxy="1-cosine of frozen learned token embedding, not raw PQ distance or semantic truth",
                                exact_stratum_match=True,bin_quantiles=GEOMETRY_QUANTILES,bin_edges=edges.tolist(),
                                quantile_population="unordered distinct train-available token pairs at edited position",
                                continuous_distance_balance=_balance(distance[bt,st],distance[bt,nt]),hamming_signal_and_null=1),
                  signal_source_donor=signal_source.tolist(),null_source_donor=null_source.tolist(),
                  actual_signal_donor_and_token_excluded_from_null=True,
                  owner_rule="reserve canonical plus signal alias owners; reject other item complete-code ownership; distinct alias; no full donor ID rebinding",
                  canonical_collision_items=int(sum(len(ids) for ids in canonical_owners.values() if len(ids)>1)),
                  selection="fixed train-only policy ranking, first legal signal; if matched null unavailable jointly drop alias, never relax bins or change signal ranking",
                  rng="one model seed, seeded recipient assignment order; null uniform distinct feasible token then matching donor",
                  scope="genuine heuristic audit policy; not published full-baseline reproduction or multi-PQ assignment",
                  limitations=["geometry/support strata do not imply exact continuous/count distributions",
                               "conditional shared-support estimand; excluded recipients must be reported",
                               "M2 diversity means base-to-alias distance; not evidence for higher-M diversity",
                               "source donor is a deterministic traceable representative when multiple donors supply same token"])
    return signal,null,shared,metadata
