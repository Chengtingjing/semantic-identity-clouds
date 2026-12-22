"""Shared measured-output verification and user-cluster inference, no run selection."""
import hashlib, json, math
from pathlib import Path
import numpy as np
from common import sha256, write_json

METRICS=('ndcg@10','recall@10')

def array_hash(x):
    x=np.ascontiguousarray(x)
    return hashlib.sha256(str(x.dtype).encode()+str(x.shape).encode()+x.tobytes()).hexdigest()

def verify_cell(folder,name,n_items=None):
    folder=Path(folder);p=folder/(name+'.npz');m=json.loads((folder/(name+'.json')).read_text(encoding='utf-8'))
    if sha256(p)!=m['npz_sha256']:raise ValueError(f'Raw hash mismatch: {p}')
    z=dict(np.load(p,allow_pickle=False));u,t,pred=z['user_id'],z['target_id'],z['predictions']
    if pred.shape!=(len(u),10) or t.shape!=(len(u),):raise ValueError('Prediction/user/target shape mismatch')
    if np.any(pred<0) or np.any(t<=0) or (n_items is not None and (np.any(pred>=n_items) or np.any(t>=n_items))):raise ValueError('Illegal item owner')
    for row in pred:
        ids=row[row>0]
        if len(np.unique(ids))!=len(ids):raise ValueError('Item predictions are not deduplicated')
    hit=(pred==t[:,None])&(pred>0)
    expected={'ndcg@10':(hit/np.log2(np.arange(1,11)+1)).sum(1),'recall@10':hit.any(1).astype(float)}
    for k,v in expected.items():
        if not np.allclose(z[k],v,atol=1e-12,rtol=0):raise ValueError(f'Raw {k} mismatch')
        if not np.isclose(v.mean(),m['summary'][k],atol=1e-12,rtol=0):raise ValueError(f'Summary {k} mismatch')
    return z,m

def paired(a,b,metric,label,family=1,samples=10000):
    if not np.array_equal(a['user_id'],b['user_id']) or not np.array_equal(a['target_id'],b['target_id']):raise ValueError('Paired query identities differ')
    raw=np.asarray(a[metric]-b[metric],dtype=float)
    ids,inv=np.unique(a['user_id'],return_inverse=True)
    counts=np.bincount(inv);diff=np.bincount(inv,weights=raw)/counts
    technical_seed=int.from_bytes(hashlib.sha256(label.encode()).digest()[:8],'little')
    rng=np.random.default_rng(technical_seed);dist=np.empty(samples)
    # Multinomial compression is exact for repeated user-level differences.
    levels,frequencies=np.unique(diff,return_counts=True)
    batch=max(1,min(128,1000000//max(len(levels),1)))
    for i in range(0,samples,batch):
        r=min(batch,samples-i)
        draws=rng.multinomial(len(diff),frequencies/len(diff),size=r)
        dist[i:i+r]=draws@levels/len(diff)
    ci=np.quantile(dist,[.025,.975]);mean=float(diff.mean())
    # Bounded user-cluster means lie in [-1,1]; conservative all-3-look gate.
    radius=2*math.sqrt(math.log(2*max(family,1)*3/.05)/(2*len(diff)))
    fci=[max(-1.,mean-radius),min(1.,mean+radius)]
    return dict(metric=metric,delta_user_weighted=mean,delta_event_weighted=float(raw.mean()),
                users=len(ids),queries=len(raw),bootstrap_samples=samples,nominal95=ci.tolist(),
                family_all_3_looks_hoeffding=fci,family_size=family,
                nominal_claim='positive_separated' if ci[0]>0 else 'negative_separated' if ci[1]<0 else 'not_separated',
                formal_claim='positive_separated' if fci[0]>0 else 'negative_separated' if fci[1]<0 else 'not_separated',
                conditioning='retained trained checkpoints; user uncertainty does not establish training-seed stability',
                bootstrap_unit='user; every observed query retained inside its user cluster',
                estimand='equal-weight user mean; event-weighted difference is separately reported',
                technical_resampling_seed=technical_seed)

def owner_check(base,cloud,mask):
    from collections import defaultdict
    owners=defaultdict(set)
    for i in range(1,len(base)):owners[tuple(base[i])].add(i)
    if mask[0].any() or not mask[1:,0].all() or not np.array_equal(cloud[:,0],base):raise ValueError('Canonical/padding invariant failed')
    for i in range(1,len(base)):
        seen=set()
        for slot in np.flatnonzero(mask[i]):
            key=tuple(cloud[i,slot])
            if key in seen:raise ValueError('Effective duplicate coordinate')
            if slot and owners[key]-{i}:raise ValueError('Alias bound to a different canonical owner')
            seen.add(key)
    for i in range(1,len(base)):
        for slot in np.flatnonzero(mask[i,1:])+1:
            key=tuple(cloud[i,slot])
            if owners[key]-{i}:raise ValueError('Cross-item alias binding')
            owners[key].add(i)
    return True
