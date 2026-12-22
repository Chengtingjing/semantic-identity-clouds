"""E16 controls matched to explicitly selected train donors and actual slot pairs.

The E05 producer/builder remain frozen. This separate builder preserves capped
source provenance rather than inferring a different donor from a token label.
"""
from collections import Counter,defaultdict
import numpy as np
from e05_matched_controls import _indegree,_strata,_position_similarity,_continuous_balance,_hash
from evidence import owner_check

def geometry_balance(signal,null,mask,position,distance,edges):
    """Recompute canonical and alias-alias paired distances from actual clouds."""
    bins=np.searchsorted(edges,distance,side='right');canonical_s=[];canonical_n=[];pair_s=[];pair_n=[]
    cmismatch=0;pmismatch=0
    for i in range(1,len(signal)):
        slots=np.flatnonzero(mask[i]);st=signal[i,slots,position];nt=null[i,slots,position]
        for v in range(1,len(slots)):
            canonical_s.append(distance[st[0],st[v]]);canonical_n.append(distance[nt[0],nt[v]])
            cmismatch+=int(bins[st[0],st[v]]!=bins[nt[0],nt[v]])
            for previous in range(1,v):
                pair_s.append(distance[st[previous],st[v]]);pair_n.append(distance[nt[previous],nt[v]])
                pmismatch+=int(bins[st[previous],st[v]]!=bins[nt[previous],nt[v]])
    report=dict(canonical_bin_mismatches=cmismatch,within_alias_bin_mismatches=pmismatch,
        canonical_pairs=len(canonical_s),within_alias_pairs=len(pair_s),
        canonical_continuous_balance=_continuous_balance(canonical_s,canonical_n),
        within_alias_continuous_balance=_continuous_balance(pair_s,pair_n),
        exact_all_slot_pair_bins=cmismatch==0 and pmismatch==0,
        proxy='1-cosine of frozen learned token embeddings; not raw PQ distance or semantic truth')
    raw=dict(canonical_distance_signal=np.array(canonical_s),canonical_distance_null=np.array(canonical_n),
        alias_pair_distance_signal=np.array(pair_s),alias_pair_distance_null=np.array(pair_n))
    return report,raw

def build_control(a,signal,original_mask,static_adjacency,position,seed,actual_source_donors,cap=None):
    base=np.asarray(a.base,np.int64);signal=np.asarray(signal,np.int64);valid=np.asarray(original_mask,bool)
    sources=np.asarray(actual_source_donors,np.int64);n,d=base.shape;maximum=signal.shape[1]
    if signal.shape!=(n,maximum,d) or valid.shape!=(n,maximum) or sources.shape!=valid.shape:
        raise ValueError('Explicit-donor cloud/mask/source shape mismatch')
    if not 0<=position<d or (signal<0).any() or (signal>=a.k).any():raise ValueError('Explicit-donor token/position mismatch')
    owner_check(base,signal,valid)
    for i,v in zip(*np.where(valid[:,1:])):
        v+=1;j=int(sources[i,v]);changed=np.flatnonzero(signal[i,v]!=base[i])
        if j<=0 or j>=n or a.pop[j]<=0 or a.incoming[i][j]<2 or a.base[j,position]!=signal[i,v,position]:
            raise ValueError('Actual selected source is not the train receipt supplying this alias')
        if len(changed)!=1 or changed[0]!=position:raise ValueError('Signal is not a distinct one-position edit')
    original_sources=sources[valid & (np.arange(maximum)[None,:]>0)]
    initial_usage=Counter(original_sources.tolist())
    if cap is not None and max(initial_usage.values(),default=0)>cap:raise ValueError('Original actual-donor cap fails')
    eligible=np.flatnonzero((a.pop>0)|(a.support>0));eligible=eligible[eligible>0]
    distance=_position_similarity(a,position);tokens=np.unique(base[eligible,position])
    pairs=distance[np.ix_(tokens,tokens)];population=pairs[np.triu_indices(len(tokens),1)]
    edges=np.unique(np.quantile(population,[.2,.4,.6,.8])) if len(population) else np.array([],float)
    geo=np.searchsorted(edges,distance,side='right');indegree,duplicates=_indegree(static_adjacency,n)
    degree_bin,degree_edges=_strata(indegree,eligible);pool=defaultdict(lambda:defaultdict(list))
    for j in eligible:pool[tuple(a.bins[j])+(int(degree_bin[j]),)][int(base[j,position])].append(int(j))
    reserved=defaultdict(set)
    for i in range(1,n):
        reserved[tuple(base[i])].add(i)
        for v in np.flatnonzero(valid[i,1:])+1:reserved[tuple(signal[i,v])].add(i)
    occupied={code:set(ids) for code,ids in reserved.items()}
    null=np.repeat(base[:,None,:],maximum,axis=1);shared=valid.copy();null_source=np.zeros_like(sources)
    rejection=Counter();rng=np.random.default_rng(seed)
    for i in rng.permutation(np.arange(1,n)):
        signal_previous=[int(base[i,position])];null_previous=signal_previous.copy()
        for v in np.flatnonzero(valid[i,1:])+1:
            actual=int(sources[i,v]);st=int(signal[i,v,position]);signature=tuple(a.bins[actual])+(int(degree_bin[actual]),)
            feasible=[]
            for nt,donors in pool[signature].items():
                if nt==st or nt in null_previous:continue
                if any(geo[np0,nt]!=geo[sp0,st] for sp0,np0 in zip(signal_previous,null_previous)):continue
                candidate=base[i].copy();candidate[position]=nt;code=tuple(candidate)
                if occupied.get(code,set())-{int(i)}:rejection['candidate_other_owner']+=1;continue
                donors=[j for j in donors if j!=actual]
                if donors:feasible.append((nt,donors,candidate,code))
            if not feasible:
                shared[i,v:]=False;rejection['no_joint_slot_pair_matched_null']+=1;break
            nt,donors,candidate,code=feasible[int(rng.integers(len(feasible)))];j=int(rng.choice(donors))
            null[i,v]=candidate;null_source[i,v]=j;occupied.setdefault(code,set()).add(int(i))
            signal_previous.append(st);null_previous.append(nt)
    owner_check(base,signal,shared);owner_check(base,null,shared)
    ii,vv=np.where(shared[:,1:]);vv+=1;sd=sources[ii,vv];nd=null_source[ii,vv]
    bins_pass=bool(np.array_equal(a.bins[sd],a.bins[nd]));degree_pass=bool(np.array_equal(degree_bin[sd],degree_bin[nd]))
    if not bins_pass or not degree_pass or (sd<=0).any() or (nd<=0).any():raise ValueError('Explicit-source retained matching failed')
    geometry,geometry_raw=geometry_balance(signal,null,shared,position,distance,edges)
    if not geometry['exact_all_slot_pair_bins']:raise ValueError('Actual within-cloud pair strata not matched')
    retained_usage=Counter(sd.tolist())
    if cap is not None and max(retained_usage.values(),default=0)>cap:raise ValueError('Retained actual donor cap fails')
    metadata=dict(actual_source_array_hash=_hash(sources),null_source_array_hash=_hash(null_source),
        original_mask_hash=_hash(valid),shared_mask_hash=_hash(shared),matching_anchor='explicit original selected train donor; never inferred from token',
        source_bins_exact=bins_pass,static_degree_bins_exact=degree_pass,donor_cap=cap,
        actual_donor_cap_pass=cap is None or max(retained_usage.values(),default=0)<=cap,
        original_max_actual_donor_reuse=max(initial_usage.values(),default=0),retained_max_actual_donor_reuse=max(retained_usage.values(),default=0),
        original_reuse_histogram=dict(Counter(initial_usage.values())),retained_reuse_histogram=dict(Counter(retained_usage.values())),
        requested_aliases=int(valid[:,1:].sum()),retained_aliases=len(sd),
        requested_recipients=int(valid[1:,1:].any(1).sum()),retained_recipients=int(shared[1:,1:].any(1).sum()),
        common_support_empty=len(sd)==0,rejections=dict(rejection),geometry_edges=edges.tolist(),geometry=geometry,
        static_degree_thresholds=degree_edges.tolist(),static_graph_hash=_hash(np.asarray(static_adjacency)),duplicate_static_edges=duplicates,
        count_scope='actual signal donors before and after common feasible matching; null donors have no signal reuse cap',
        no_candidate_policy='remove this slot and later alias slots from both signal and null; no relaxed matching')
    raw=dict(actual_source_donors=sources,null_source_donors=null_source,original_mask=valid,common_mask=shared,
        source_bins=np.asarray(a.bins),source_pop=np.asarray(a.pop),source_support=np.asarray(a.support),
        static_indegree=indegree,static_degree_bins=degree_bin,learned_token_distance=distance,geometry_edges=edges,**geometry_raw)
    return null,shared,metadata,raw
