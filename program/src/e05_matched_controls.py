"""CPU construction of train-only geometry/static-graph matched RPG controls.

Public API: build_matched_control(audit, signal_cloud, mask,
static_adjacency_np, position, seed) -> (control_cloud, shared_mask, metadata).
The caller MUST use shared_mask for both the unmodified signal_cloud and the
returned control_cloud.  This module does not evaluate or claim E05 completion.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

GEOMETRY_QUANTILES = [0.2, 0.4, 0.6, 0.8]
DEGREE_QUANTILES = [0.5, 0.9]


def _hash(array):
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def _position_similarity(audit, position):
    a = audit.sims[position]
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    a = np.asarray(a, dtype=np.float64)
    if a.shape != (audit.k, audit.k) or not np.isfinite(a).all():
        raise ValueError("Position similarity must be a finite k-by-k matrix")
    if np.min(a) < -1e-5 or np.max(a) > 1.00001:
        raise ValueError("Expected audit.sims = (learned token cosine + 1)/2")
    # FrozenRPG stores shifted/scaled learned-token cosine, not raw PQ distance.
    return np.clip(2.0 * (1.0 - a), 0.0, 2.0)


def _indegree(adjacency, n):
    adjacency = np.asarray(adjacency)
    if adjacency.ndim != 2 or adjacency.shape[0] != n:
        raise ValueError("Expected pre-intervention adjacency shape (items, edges)")
    if not np.issubdtype(adjacency.dtype, np.integer):
        raise ValueError("Static adjacency must contain integer item IDs")
    if (adjacency < 0).any() or (adjacency >= n).any():
        raise ValueError("Static adjacency contains illegal item IDs")
    incoming = np.zeros(n, dtype=np.int64)
    duplicate_edges = 0
    for row in adjacency[1:]:
        targets = row[row > 0]
        unique = np.unique(targets)
        duplicate_edges += targets.size - unique.size
        incoming[unique] += 1
    return incoming, int(duplicate_edges)


def _strata(values, population):
    thresholds = np.quantile(values[population], DEGREE_QUANTILES) if population.size else np.array([0.0, 0.0])
    strata = np.where(values <= thresholds[0], 0, np.where(values < thresholds[1], 1, 2))
    return strata.astype(np.int64), thresholds


def _hist(values):
    def label(k):
        return str(tuple(int(x) for x in k)) if isinstance(k,tuple) else str(k)
    return {label(k): int(v) for k, v in sorted(Counter(values).items(), key=lambda pair: label(pair[0]))}


def _continuous_balance(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if not a.size:
        return dict(n=0, mean_signal=None, mean_control=None, standardized_mean_difference=None,
                    paired_max_absolute_difference=None, empirical_wasserstein1=None)
    denom = np.sqrt((np.var(a) + np.var(b)) / 2)
    return dict(n=int(a.size), mean_signal=float(a.mean()), mean_control=float(b.mean()),
                standardized_mean_difference=float((a.mean()-b.mean())/denom) if denom > 0 else (0.0 if np.array_equal(a,b) else None),
                paired_max_absolute_difference=float(np.max(np.abs(a-b))),
                empirical_wasserstein1=float(np.mean(np.abs(np.sort(a)-np.sort(b)))))


def build_matched_control(audit, signal_cloud, mask, static_adjacency_np, position, seed):
    """Construct strict common-support null without relaxing failed strata.

    Matching anchor: the train predecessor donor with greatest incoming count
    supplying the signal alias token (ties: smallest donor ID).  Candidate donor
    matches that anchor's pop/support bins AND frozen static-graph indegree bin.
    The alias's learned-token cosine-distance stratum matches the signal alias
    relative to the same recipient canonical token.  Actual signal token/donor
    are excluded.  No test target, score, metric, graph churn or new graph enters.
    """
    base = np.asarray(audit.base, dtype=np.int64)
    signal = np.asarray(signal_cloud, dtype=np.int64)
    valid = np.asarray(mask, dtype=bool)
    n, d = base.shape
    if d != audit.d or n != audit.n or not 0 <= position < d:
        raise ValueError("Audit shape or position mismatch")
    if signal.ndim != 3 or signal.shape[0] != n or signal.shape[2] != d or valid.shape != signal.shape[:2]:
        raise ValueError("Cloud/mask shape mismatch")
    if (base < 0).any() or (base >= audit.k).any() or (signal < 0).any() or (signal >= audit.k).any():
        raise ValueError("Illegal token ID")
    if valid[0].any() or not np.array_equal(signal[1:,0],base[1:]) or not valid[1:,0].all():
        raise ValueError("Item 0 must be masked; all real-item slot-0 coordinates must be canonical and valid")
    bins = np.asarray(audit.bins, dtype=np.int64)
    pop = np.asarray(audit.pop, dtype=np.int64)
    support = np.asarray(audit.support, dtype=np.int64)
    if bins.shape != (n,2) or pop.shape != (n,) or support.shape != (n,):
        raise ValueError("Training-side bin/count shape mismatch")
    eligible = np.flatnonzero((pop > 0) | (support > 0))
    eligible = eligible[eligible > 0]
    train_available = set(eligible.tolist())
    tokens = np.unique(base[eligible,position])
    distance = _position_similarity(audit,position)
    pairs = distance[np.ix_(tokens,tokens)]
    pair_values = pairs[np.triu_indices(tokens.size,k=1)]
    geometry_edges = np.unique(np.quantile(pair_values,GEOMETRY_QUANTILES)) if pair_values.size else np.array([],dtype=float)
    geo_bin = np.searchsorted(geometry_edges,distance,side="right")
    static_degree, duplicates = _indegree(static_adjacency_np,n)
    degree_bin, degree_edges = _strata(static_degree,eligible)
    rng = np.random.default_rng(seed)
    slots = signal.shape[1]
    control = np.repeat(base[:,None,:],slots,axis=1)
    shared = valid.copy()
    signal_source = np.full((n,slots),-1,dtype=np.int64)
    control_source = np.full((n,slots),-1,dtype=np.int64)
    rejection = Counter()
    canonical_owners = defaultdict(set)
    signal_owners = defaultdict(set)
    for i in range(1,n):
        canonical_owners[tuple(base[i])].add(i)
        for v in np.flatnonzero(valid[i,1:])+1:
            signal_owners[tuple(signal[i,v])].add(i)
    # A coordinate vocabulary shared across the compared interventions: every
    # canonical owner and signal alias owner is reserved before random assignment.
    reserved = {key:set(ids) for key,ids in canonical_owners.items()}
    for key,ids in signal_owners.items():
        reserved.setdefault(key,set()).update(ids)
    occupied = {key:set(ids) for key,ids in reserved.items()}
    # Donor pools use only train-available canonical tokens and pre-graph strata.
    donor_pools = defaultdict(lambda:defaultdict(list))
    for donor in eligible:
        signature = (int(bins[donor,0]),int(bins[donor,1]),int(degree_bin[donor]))
        donor_pools[signature][int(base[donor,position])].append(int(donor))
    requested_aliases = int(valid[:,1:].sum())
    requested_recipients = int((valid[1:,1:].sum(1)>0).sum())
    candidate_counts = []
    item_order = rng.permutation(np.arange(1,n))
    for i in item_order:
        seen_signal = {tuple(base[i])}
        used_control = {tuple(base[i])}
        for v in np.flatnonzero(valid[i,1:])+1:
            alt = signal[i,v]
            key = tuple(alt)
            changed = np.flatnonzero(alt != base[i])
            reason = None
            if changed.size != 1 or changed[0] != position:
                reason = "signal_not_distinct_one_position_edit"
            elif key in seen_signal:
                reason = "signal_duplicate_coordinate"
            elif canonical_owners.get(key,set()) - {int(i)}:
                reason = "signal_other_canonical_owner"
            elif signal_owners[key] - {int(i)}:
                reason = "signal_cross_item_alias_owner"
            if reason:
                shared[i,v] = False; rejection[reason] += 1; continue
            seen_signal.add(key)
            signal_token = int(alt[position])
            possible_sources = [(int(donor),int(count)) for donor,count in audit.incoming[i].items()
                                if int(donor) in train_available and count >= 2 and int(base[int(donor),position]) == signal_token]
            if not possible_sources:
                shared[i,v] = False; rejection["signal_source_not_train_traceable"] += 1; continue
            anchor = min(possible_sources,key=lambda pair:(-pair[1],pair[0]))[0]
            signal_source[i,v] = anchor
            signature = (int(bins[anchor,0]),int(bins[anchor,1]),int(degree_bin[anchor]))
            pool = donor_pools[signature]
            target_stratum = int(geo_bin[int(base[i,position]),signal_token])
            feasible = []
            for token,donors in pool.items():
                if token == signal_token or token == int(base[i,position]):
                    continue
                if int(geo_bin[int(base[i,position]),token]) != target_stratum:
                    continue
                candidate = base[i].copy(); candidate[position] = token
                code = tuple(candidate)
                if code in used_control:
                    continue
                if occupied.get(code,set()) - {int(i)}:
                    rejection["candidate_other_owner"] += 1; continue
                candidates = [donor for donor in donors if donor != anchor]
                if candidates:
                    feasible.append((token,candidates,code))
            candidate_counts.append(len(feasible))
            if not feasible:
                shared[i,v] = False; rejection["no_exact_stratum_legal_distinct_null"] += 1; continue
            # Uniform distinct legal token, then uniform matching donor.  Donor
            # multiplicity cannot silently upweight common coordinate tokens.
            token,donors,code = feasible[int(rng.integers(len(feasible)))]
            donor = int(donors[int(rng.integers(len(donors)))])
            control[i,v,position] = token
            control_source[i,v] = donor
            used_control.add(code)
            occupied.setdefault(code,set()).add(int(i))
    active_i, active_v = np.where(shared[:,1:])
    active_v = active_v + 1
    sdon = signal_source[active_i,active_v]
    cdon = control_source[active_i,active_v]
    # Every retained alias must have a measured source pair; never infer success
    # from empty balance arrays without also exposing common-support retention.
    assert np.all(sdon > 0) and np.all(cdon > 0)
    stokens = signal[active_i,active_v,position]
    ctokens = control[active_i,active_v,position]
    btoken = base[active_i,position]
    sdist, cdist = distance[btoken,stokens],distance[btoken,ctokens]
    exact_source_bins = bool(np.array_equal(bins[sdon],bins[cdon]))
    exact_degree_bins = bool(np.array_equal(degree_bin[sdon],degree_bin[cdon]))
    exact_geometry_bins = bool(np.array_equal(geo_bin[btoken,stokens],geo_bin[btoken,ctokens]))
    assert exact_source_bins and exact_degree_bins and exact_geometry_bins
    assert np.all(stokens != ctokens) and np.all(sdon != cdon)
    kept_aliases = int(active_i.size)
    kept_recipients = int((shared[1:,1:].sum(1)>0).sum())
    signal_active = signal[shared]
    control_active = control[shared]
    changes = signal_active != control_active
    nonedited = [j for j in range(d) if j != position]
    assert not changes[:,nonedited].any()
    metadata = dict(
        experiment="E05", stage="control_builder_only", performance_experiment_complete=False,
        seed=int(seed), position=int(position), max_slots=int(slots),
        requested_alias_slots=requested_aliases, retained_alias_slots=kept_aliases,
        alias_slot_retention=kept_aliases/requested_aliases if requested_aliases else None,
        requested_recipients=requested_recipients, retained_recipients=kept_recipients,
        recipient_retention=kept_recipients/requested_recipients if requested_recipients else None,
        common_support_empty=kept_aliases == 0,
        valid_size_histogram=_hist(shared[1:].sum(1).tolist()),
        rejection=dict(rejection), candidate_distinct_token_count_histogram=_hist(candidate_counts),
        train_available_items=int(eligible.size), train_available_tokens=tokens.tolist(),
        geometry=dict(proxy="1-cosine of frozen learned token embeddings = 2*(1-audit.sims[position]); NOT raw PQ Euclidean distance",
                      bin_quantiles=GEOMETRY_QUANTILES, bin_edges=geometry_edges.tolist(),
                      quantile_population="all unordered distinct pairs of train-available canonical tokens at this position",
                      exact_distance_stratum_match=exact_geometry_bins,
                      continuous_distance_balance=_continuous_balance(sdist,cdist),
                      hamming_distance_signal_and_control=1,
                      nonedited_positions_exactly_equal=True,
                      pairwise_graph_geometry_matched=False),
        static_graph=dict(input_sha256=_hash(np.asarray(static_adjacency_np)),
                          definition="incoming unique directed edges from real item rows; row 0/padding destinations ignored",
                          duplicate_edge_entries_removed=duplicates, indegree_quantiles=DEGREE_QUANTILES,
                          indegree_thresholds=degree_edges.tolist(),
                          threshold_population="train-available real items",
                          exact_donor_indegree_stratum_match=exact_degree_bins,
                          donor_indegree_balance=_continuous_balance(static_degree[sdon],static_degree[cdon]),
                          post_intervention_graph_used=False),
        source_donor_balance=dict(exact_pop_support_bin_match=exact_source_bins,
                                  signal_joint_bin_histogram=_hist([tuple(x) for x in np.c_[bins[sdon],degree_bin[sdon]]]),
                                  control_joint_bin_histogram=_hist([tuple(x) for x in np.c_[bins[cdon],degree_bin[cdon]]]),
                                  log1p_pop_balance=_continuous_balance(np.log1p(pop[sdon]),np.log1p(pop[cdon])),
                                  log1p_support_balance=_continuous_balance(np.log1p(support[sdon]),np.log1p(support[cdon])),
                                  actual_signal_donor_excluded=True, actual_signal_alias_token_excluded=True),
        recipient_balance=dict(exact_recipient_ids=True, exact_per_item_effective_size=True,
                               pop_support_bin_histogram=_hist([tuple(x) for x in bins[active_i]]),
                               log1p_pop_balance=_continuous_balance(np.log1p(pop[active_i]),np.log1p(pop[active_i])),
                               log1p_support_balance=_continuous_balance(np.log1p(support[active_i]),np.log1p(support[active_i]))),
        canonical_collision_items=int(sum(len(ids) for ids in canonical_owners.values() if len(ids)>1)),
        legal_vocabulary="canonical owners plus all provided signal alias owners reserved; selected controls may only allocate codes unowned or already owned by same recipient",
        policy_comparison_mask="caller must apply returned shared_mask to original signal_cloud AND returned control_cloud; no separate compaction",
        signal_source_donor=signal_source.tolist(), control_source_donor=control_source.tolist(),
        hashes=dict(base=_hash(base),signal_cloud=_hash(signal),input_mask=_hash(valid),
                    control_cloud=_hash(control),shared_mask=_hash(shared),position_geometry=_hash(distance)),
        boundaries=["exact strata do not imply exact raw pop/support/degree or continuous-distance distributions",
                    "learned token cosine is not a semantic label or raw PQ distance",
                    "native canonical collisions preserved and reported; new other-owner aliases rejected",
                    "no test target/metric, post-intervention graph, graph churn or unmatching fallback pool used"])
    return control,shared,metadata


def numerical_fixture():
    """Ownership, common mask, train-stratum and deterministic-RNG checks only."""
    rng = np.random.default_rng(701)
    n,d,k,m = 385,3,64,4
    base = np.zeros((n,d),dtype=np.int64)
    for i in range(1,n):
        base[i] = [i//64,i%7,i%64]
    bins = np.zeros((n,2),dtype=np.int64)
    bins[:,0] = np.arange(n)%3; bins[:,1] = np.arange(n)%2
    pop = 10 + np.arange(n)%19; support = 5 + np.arange(n)%11
    pop[0]=support[0]=0
    emb=rng.normal(size=(d,k,12)); emb/=np.linalg.norm(emb,axis=-1,keepdims=True)
    sims=(emb@emb.transpose(0,2,1)+1)/2
    adjacency=np.zeros((n,3),dtype=np.int64)
    for i in range(1,n):
        adjacency[i]=[(i+1-1)%(n-1)+1,(i%32)+1,(i%16)+1]
    cloud=np.repeat(base[:,None,:],m,axis=1)
    mask=np.zeros((n,m),dtype=bool);mask[1:,0]=True
    incoming=[Counter() for _ in range(n)]
    owners=defaultdict(set)
    for i in range(1,n):owners[tuple(base[i])].add(i)
    used=set(owners)
    for i in range(1,n):
        for donor in rng.permutation(np.arange(1,n)):
            alt=base[i].copy();alt[-1]=base[donor,-1]
            code=tuple(alt)
            if alt[-1]==base[i,-1] or code in used:continue
            v=int(mask[i].sum())
            if v>=m:break
            cloud[i,v]=alt;mask[i,v]=True;incoming[i][int(donor)]=10-v;used.add(code)
    # Explicit invalid inputs must be masked out in BOTH policies.
    cloud[1,1]=base[8]                         # other canonical owner, one-digit edit
    cloud[1,2]=[0,1,10];cloud[8,2]=[0,1,10]    # cross-item signal alias collision
    mask[1,1:3]=True;mask[8,2]=True
    cloud[2,1]=base[2];cloud[2,1,1]=(base[2,1]+1)%k # wrong position
    mask[2,1]=True
    cloud[10,2]=cloud[10,1]                    # within-item repeated coordinate
    mask[10,2]=True
    audit=SimpleNamespace(base=base,n=n,d=d,k=k,sims=sims,pop=pop,support=support,bins=bins,incoming=incoming)
    control,shared,meta=build_matched_control(audit,cloud,mask,adjacency,2,2024)
    control2,shared2,meta2=build_matched_control(audit,cloud,mask,adjacency,2,2024)
    assert np.array_equal(control,control2) and np.array_equal(shared,shared2)
    assert not shared[1,1] and not shared[1,2] and not shared[8,2] and not shared[2,1] and not shared[10,2]
    assert meta['retained_alias_slots']>0
    assert meta['retained_alias_slots']<meta['requested_alias_slots']
    all_owners={code:set(ids) for code,ids in owners.items()}
    for i in range(1,n):
        own=set()
        for v in np.flatnonzero(shared[i]):
            code=tuple(control[i,v]); assert code not in own; own.add(code)
            if v>0:
                assert not all_owners.get(code,set())-{i}
                all_owners.setdefault(code,set()).add(i)
                assert np.sum(control[i,v]!=base[i])==1
                assert control[i,v,-1]!=cloud[i,v,-1]
    assert np.array_equal(control[shared][:,:-1],cloud[shared][:,:-1])
    assert not shared[0].any()
    empty_audit=SimpleNamespace(**{**vars(audit),"incoming":[Counter() for _ in range(n)]})
    _,empty_mask,empty_meta=build_matched_control(empty_audit,cloud,mask,adjacency,2,2024)
    assert empty_meta['common_support_empty'] and empty_meta['retained_alias_slots']==0
    assert not empty_mask[:,1:].any() and empty_mask[1:,0].all()
    return dict(passed=True, evidence_type="implementation fixture only; NOT E05 performance evidence",
                deterministic_same_seed=True, forced_other_owner_rejected=True,
                forced_cross_alias_collision_rejected=True, forced_wrong_position_rejected=True,
                forced_duplicate_signal_coordinate_rejected=True,
                exact_matching_and_common_mask=True, requested_alias_slots=meta['requested_alias_slots'],
                retained_alias_slots=meta['retained_alias_slots'], alias_slot_retention=meta['alias_slot_retention'],
                recipient_retention=meta['recipient_retention'], rejection=meta['rejection'],
                empty_common_support_rejected_as_success=True)


def write_design(path):
    fixture=numerical_fixture()
    design=dict(experiment="E05", status="builder_prepared_and_fixture_verified",
                performance_experiment_complete=False,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                interface="build_matched_control(audit, signal_cloud, mask, static_adjacency_np, position, seed) -> control_cloud, shared_mask, balance_metadata",
                dependencies="numpy only; optional one-position torch tensor copied to CPU; no GPU compute launched",
                caller_contract="Apply identical shared_mask to original signal and control before scoring AND graph rebuilding. Retain original slot alignment; persist raw metadata, cloud/mask hashes and source IDs.",
                matching=dict(signal_donor="train predecessor count>=2 supplying the alias token; highest count, ties smallest ID",
                              candidate_donor="train-available canonical-code donors with exact signal-source pop/support bins and pre-static-graph indegree stratum",
                              exclusion="actual signal donor and same signal alias token; canonical token; duplicate coordinate; other canonical/signal/control owner",
                              geometry="learned cosine distance 1-cos = 2*(1-sims); quantiles [0.2,0.4,0.6,0.8] over all unordered pairs of distinct train-available position tokens; fixed before test evaluation",
                              indegree="unique directed incoming static graph edges, excluding item0; quantiles [0.5,0.9] over train-available items; source-donor stratum",
                              no_fallback="untraceable/illegal/unmatched slot dropped in shared_mask for both policies; keep canonical base, report retention/common-support",
                              rng="np.random.default_rng(seed); seeded recipient permutation; uniform feasible distinct token, then uniform matching donor; no test performance selection",
                              seed_limit="2024/2025/2026 only when parent runner authorizes; builder itself does not loop seeds",
                              graph_boundary="static_adjacency_np must be the canonical pre-intervention graph; no post graph or churn passed to constructor"),
                balance_outputs=["recipient IDs and exact per-item m_i", "source pop/support joint bins", "source static indegree strata/raw values", "geometry strata/raw learned cosine distances", "Hamming=1 and unchanged nonedited code positions", "continuous log1p pop/support standardized differences and Wasserstein", "collision, rejection, candidate-count and retention distributions"],
                limitations=["quantile strata match is not exact continuous or raw-count match", "not raw PQ Euclidean or semantic truth", "not pairwise geometry matching", "common-support exclusion changes estimand; full catalog claim requires reporting excluded recipients", "signal source identity is a deterministic traceable donor anchor, not an oracle unique semantic donor"],
                numerical_fixture=fixture)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(design,indent=2,ensure_ascii=False),encoding="utf-8")
    return design


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--design",type=Path,default=Path(__file__).parents[2]/"results"/"E05"/"design.json")
    a=p.parse_args()
    print(json.dumps(write_design(a.design),ensure_ascii=False))
