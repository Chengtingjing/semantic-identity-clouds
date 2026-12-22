"""E09 train-side source association/diversity/content-proxy factorial audit."""
import argparse, hashlib, json
from collections import defaultdict, Counter
import numpy as np
import torch
from common import ROOT,CATEGORIES,SEEDS,write_json,progress,sha256
from rpg_audit import FrozenRPG,evaluate_graph
from e02_matrix import existing,save_cell
from coordinate_builders import fit_train_pca,learned_distance
from evidence import owner_check,verify_cell,paired,METRICS
from explicit_donor_controls import geometry_balance

RECIPES=[(m,div,source) for m in (2,4) for div in ('low','high') for source in ('associated','permuted')]

def features(a,seed):
    path=a.processed/'text-embedding-3-large.sent_emb'
    if path.stat().st_size!=(a.n-1)*3072*4:raise ValueError('Content embedding ID/shape mismatch')
    raw=np.memmap(path,mode='r',dtype=np.float32,shape=(a.n-1,3072))
    train=np.flatnonzero(a.pop>0);train=train[train>0]
    mean,components,sv,var=fit_train_pca(np.asarray(raw[train-1]),seed,64)
    x=np.zeros((a.n,len(components)),np.float32);x[1:]=(raw-mean)@components.T
    norms=np.linalg.norm(x,axis=1);x=x/np.maximum(norms[:,None],1e-12)
    return x,dict(source=str(path),source_sha256=sha256(path),train_fit_items=len(train),
                  train_pca_dimensions=len(components),explained_variance=var,
                  interpretation='content cosine proxy; not semantic truth; no held-out fitting'),dict(
                      content_features=x,pca_mean=mean,pca_components=components,pca_singular_values=sv,train_fit_ids=train)

def build(a,seed):
    rng=np.random.default_rng(seed);pos=a.d-1;distance=learned_distance(a,pos)
    available=np.flatnonzero(a.pop>0);available=available[available>0];available_tokens=np.unique(a.base[available,pos])
    dd=distance[np.ix_(available_tokens,available_tokens)];population=dd[np.triu_indices(len(available_tokens),1)]
    edges=np.unique(np.quantile(population,[.2,.4,.6,.8])) if len(population) else np.array([],float)
    geo=np.searchsorted(edges,distance,side='right');x,feature_meta,feature_raw=features(a,seed)
    pools=defaultdict(list);by_token=defaultdict(lambda:defaultdict(list));canonical=defaultdict(set)
    for i in range(1,a.n):
        canonical[tuple(a.base[i])].add(i)
        if a.pop[i]>0:
            key=tuple(a.bins[i]);pools[key].append(i);by_token[key][int(a.base[i,pos])].append(i)
    # One source permutation is fixed before all recipes; each replacement keeps donor bins.
    permutation={}
    for ids in pools.values():
        mapped=rng.permutation(ids)
        permutation.update(zip(ids,map(int,mapped)))
    clouds={};masks={};metadata={};raw_recipes={}
    for maximum,div,source in RECIPES:
        tag=f'm{maximum}_{div}_{source}'
        signal=np.repeat(a.base[:,None,:],maximum,axis=1);null=signal.copy()
        mask=np.zeros((a.n,maximum),bool);mask[1:,0]=True
        so={k:set(v) for k,v in canonical.items()};no={k:set(v) for k,v in canonical.items()}
        src=np.zeros((a.n,maximum),np.int64);nsrc=src.copy();predecessor=src.copy();reject=Counter()
        for i in rng.permutation(np.arange(1,a.n)):
            before=[int(j) for j,c in sorted(a.incoming[i].items(),key=lambda q:(-q[1],q[0])) if c>=2 and a.pop[j]>0][:64]
            donors=[(permutation[j] if source=='permuted' else j,j) for j in before]
            used={int(a.base[i,pos])};null_used=set(used)
            signal_previous=[int(a.base[i,pos])];null_previous=signal_previous.copy()
            for slot in range(1,maximum):
                options=[]
                for donor,origin in donors:
                    token=int(a.base[donor,pos]);alt=a.base[i].copy();alt[pos]=token;key=tuple(alt)
                    if token in used or so.get(key,set())-{int(i)}:continue
                    diversity=float(np.mean(distance[token,list(used)]))
                    content=float(x[i]@x[donor])
                    options.append((diversity if div=='high' else -diversity,content,-donor,donor,token,alt,origin))
                if not options:break
                _,_,_,donor,token,alt,origin=max(options,key=lambda v:v[:3])
                signature=tuple(a.bins[donor]);candidate_tokens=list(by_token[signature]);rng.shuffle(candidate_tokens)
                found=None
                for nt in candidate_tokens:
                    if nt in null_used or nt==token or geo[int(a.base[i,pos]),nt]!=geo[int(a.base[i,pos]),token]:continue
                    # Match the actual corresponding signal/null previous slots.
                    if any(geo[np0,nt]!=geo[sp0,token] for sp0,np0 in zip(signal_previous,null_previous)):continue
                    nc=a.base[i].copy();nc[pos]=nt;nk=tuple(nc)
                    if no.get(nk,set())-{int(i)}:reject['owner']+=1;continue
                    nd=int(rng.choice(by_token[signature][nt]));found=(nd,nc);break
                if found is None:reject['no_matched_null']+=1;break
                nd,nc=found;signal[i,slot]=alt;null[i,slot]=nc;mask[i,slot]=True
                src[i,slot]=donor;nsrc[i,slot]=nd;predecessor[i,slot]=origin;used.add(token);null_used.add(int(nc[pos]))
                signal_previous.append(token);null_previous.append(int(nc[pos]))
                so.setdefault(tuple(alt),set()).add(int(i));no.setdefault(tuple(nc),set()).add(int(i))
        clouds[tag]=(signal,null);masks[tag]=mask
        metadata[tag]=dict(maximum=maximum,diversity_selection=div,source_association=source,
                            rejections=dict(reject),original_aliases=int(mask[:,1:].sum()))
        raw_recipes[tag]=dict(source_donors=src,null_source_donors=nsrc,source_predecessors=predecessor,original_mask=mask.copy())
    # Comparisons within each M use exactly the same per-item feasible capacity.
    for maximum in (2,4):
        tags=[t for t in clouds if t.startswith(f'm{maximum}_')]
        capacity=np.min(np.stack([masks[t].sum(1) for t in tags]),axis=0)
        shared=np.arange(maximum)[None,:]<capacity[:,None];shared[0]=False
        for tag in tags:
            masks[tag]=shared.copy();sig,nul=clouds[tag];owner_check(a.base,sig,shared);owner_check(a.base,nul,shared)
            rec=metadata[tag];valid=shared[:,1:];raw=raw_recipes[tag];s=raw['source_donors'];n=raw['null_source_donors']
            ii,ss=np.where(valid);slots=ss+1
            align=(x[ii]*x[s[ii,slots]]).sum(1);nalign=(x[ii]*x[n[ii,slots]]).sum(1)
            bins_exact=bool(np.array_equal(a.bins[s[ii,slots]],a.bins[n[ii,slots]]))
            for i,v in zip(ii,slots):
                origin=int(raw['source_predecessors'][i,v]);actual=int(s[i,v]);control=int(n[i,v])
                expected=permutation[origin] if rec['source_association']=='permuted' else origin
                if a.incoming[i][origin]<2 or actual!=expected or a.base[actual,pos]!=sig[i,v,pos] or a.base[control,pos]!=nul[i,v,pos]:
                    raise ValueError('Factorial actual source/predecessor traceability failed')
                if a.pop[actual]<=0 or a.pop[control]<=0:raise ValueError('Factorial source is not train-supported')
                if not np.array_equal(a.bins[origin],a.bins[actual]):raise ValueError('Source permutation changed donor bins')
            geometry,geometry_raw=geometry_balance(sig,nul,shared,pos,distance,edges)
            if not bins_exact or not geometry['exact_all_slot_pair_bins']:raise ValueError('Factorial actual source/geometry bins mismatch')
            raw.update(common_mask=shared.copy(),**geometry_raw)
            rec.update(recipients=int((capacity>1).sum()),size_histogram=dict(Counter(capacity[1:].tolist())),
                       source_content_cosine_mean=float(align.mean()) if len(align) else None,
                       null_content_cosine_mean=float(nalign.mean()) if len(nalign) else None,
                       exact_source_bins=bins_exact,source_predecessor_traceable=True,
                       common_capacity=True,geometry_edges=edges.tolist(),
                       geometry_matching='all actual corresponding canonical/alias slot-pair strata; continuous balance and SMD measured',
                       geometry=geometry,retained_aliases=int(shared[:,1:].sum()),
                       common_support_empty=not shared[:,1:].any(),
                       no_candidate_policy='drop current and later alias slots for both clouds; no relaxed matching',
                       source_array_sha256=hashlib.sha256(s.tobytes()+n.tobytes()).hexdigest())
    permutation_array=np.zeros(a.n,np.int64)
    for before,after in permutation.items():permutation_array[before]=after
    provenance=dict(**feature_raw,source_permutation=permutation_array,train_pop=np.asarray(a.pop),
        train_bins=np.asarray(a.bins),learned_token_distance=distance,geometry_edges=edges,train_available_tokens=available_tokens)
    return clouds,masks,dict(recipes=metadata,content_features=feature_meta,train_only=True,
        identification='factorial construction sensitivity; content alignment measured as proxy, not isolated semantic causality'),dict(recipes=raw_recipes,provenance=provenance)

def run(seed=2024):
    torch.set_num_threads(3);root=ROOT/'results/E09';rows=[];contrasts=[];done=0;total=4*(1+8*4)
    source=sha256(__file__);plan=json.loads((root/'design.json').read_text())
    if not plan.get('ready') or plan['source_sha256']!=source or plan['geometry_checker_sha256']!=sha256(ROOT/'program/src/explicit_donor_controls.py') or plan['coordinate_helpers_sha256']!=sha256(ROOT/'program/src/coordinate_builders.py') or plan['evidence_sha256']!=sha256(ROOT/'program/src/evidence.py'):
        raise ValueError('E09 source/design contract changed')
    for cat in CATEGORIES:
        a=FrozenRPG(cat,seed);logits,users,targets=a.cache_logits('test','E09');folder=root/f'seed{seed}'/cat
        folder.mkdir(parents=True,exist_ok=True);families,masks,construction,raw=build(a,seed)
        provenance_path=folder/'train_provenance.npz';np.savez_compressed(provenance_path,**raw['provenance'])
        construction['train_provenance']=dict(path=str(provenance_path),sha256=sha256(provenance_path))
        base=a.base[:,None,:];bm=np.zeros((a.n,1),bool);bm[1:]=True
        static=a.graph(base,bm,'e09_static','E09')
        cases=[('static','base','full',base,bm,static)]
        for tag,(signal,null) in families.items():
            raw_path=folder/(tag+'_cloud.npz')
            np.savez_compressed(raw_path,base=a.base,signal=signal,null=null,mask=masks[tag],**raw['recipes'][tag])
            construction['recipes'][tag].update(raw_path=str(raw_path),raw_sha256=sha256(raw_path))
            for role,cloud in [('signal',signal),('null',null)]:
                graph=a.graph(cloud,masks[tag],f'e09_{tag}_{role}','E09')
                cases.extend([(tag,role,'full',cloud,masks[tag],graph),(tag,role,'score_only',cloud,masks[tag],static)])
        write_json(folder/'construction.json',construction);vectors={}
        for tag,role,path,cloud,mask,graph in cases:
            name=f'{tag}_{role}_{path}';identity={**a.identity,'experiment':'E09','recipe':tag,'role':role,'path':path,
              'runner_sha256':source,'evidence_sha256':sha256(ROOT/'program/src/evidence.py'),
              'coordinate_helpers_sha256':sha256(ROOT/'program/src/coordinate_builders.py'),
              'geometry_checker_sha256':sha256(ROOT/'program/src/explicit_donor_controls.py'),
              'raw_construction_sha256':construction['recipes'][tag]['raw_sha256'] if tag!='static' else None,
              'train_provenance_sha256':sha256(provenance_path),
              'cloud_mask_sha256':hashlib.sha256(cloud.tobytes()+mask.tobytes()).hexdigest()}
            summary=existing(folder,name,identity)
            if summary is None:
                z,summary=evaluate_graph(a,logits,users,targets,cloud,mask,graph,experiment='E09',label=name)
                save_cell(folder,name,z,summary,identity)
            vectors[(tag,role,path)],_=verify_cell(folder,name,a.n)
            rows.append(dict(category=cat,recipe=tag,role=role,path=path,**summary));done+=1
            write_json(root/'matrix.json',dict(completed_cells=done,total_cells=total,rows=rows));progress('E09','matrix',done,total)
        for tag in families:
            for path in ('full','score_only'):
                for metric in METRICS:
                    label=f'{cat}/{tag}/{path}/{metric}'
                    contrasts.append(dict(category=cat,recipe=tag,path=path,**paired(vectors[(tag,'signal',path)],vectors[(tag,'null',path)],metric,label,128)))
        del a,vectors;torch.cuda.empty_cache()
        write_json(root/'paired_analysis.json',dict(contrasts=contrasts,all_predeclared_results=True))
    write_json(root/'verification.json',dict(accepted=done==total,status='accepted_measured_factorial_audit',
       cells=done,total=total,seeds_executed=[seed],positive_performance_required=False,
       valid_scope='source/diversity construction sensitivity with content proxy; matching is strata-based',
       source_sha256=source,negative_results_retained=True))

def fixture():
    from types import SimpleNamespace
    folder=ROOT/'program/cache/fixtures/e09';folder.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(711);n,d,k=96,4,16
    base=rng.integers(k,size=(n,d));base[0]=0
    token=rng.normal(size=(k,12));token/=np.linalg.norm(token,axis=1)[:,None]
    sims=np.stack([.5*(token@token.T+1)]*d)
    rng.normal(size=(n-1,3072)).astype('float32').tofile(folder/'text-embedding-3-large.sent_emb')
    a=SimpleNamespace(n=n,d=d,k=k,base=base,pop=np.r_[0,np.ones(n-1,int)],bins=np.zeros((n,2),int),
       incoming=[Counter()]+[Counter({int(v):int(c) for v,c in zip(rng.choice(np.arange(1,n),25,replace=False),rng.integers(2,10,25))}) for _ in range(n-1)],
       sims=sims,processed=folder)
    clouds,masks,meta,raw=build(a,2024)
    other,om,_,orr=build(a,2024)
    for tag,(sig,nul) in clouds.items():
        owner_check(base,sig,masks[tag]);owner_check(base,nul,masks[tag])
        if not np.array_equal(masks[tag],om[tag]) or not all(np.array_equal(x,y) for x,y in zip(clouds[tag],other[tag])):raise AssertionError('Non deterministic construction')
        if not meta['recipes'][tag]['geometry']['exact_all_slot_pair_bins'] or not meta['recipes'][tag]['exact_source_bins']:
            raise AssertionError('Actual factorial source/pair geometry matching failed')
        if not np.array_equal(raw['recipes'][tag]['source_donors'],orr['recipes'][tag]['source_donors']):raise AssertionError('Raw source provenance nondeterministic')
    design=dict(ready=True,cpu_fixture_passed=True,recipes=RECIPES,total_cells=132,max_seeds=3,
       source_sha256=sha256(__file__),evidence_sha256=sha256(ROOT/'program/src/evidence.py'),
       geometry_checker_sha256=sha256(ROOT/'program/src/explicit_donor_controls.py'),
       coordinate_helpers_sha256=sha256(ROOT/'program/src/coordinate_builders.py'),
       all_actual_slot_pair_bins_checked=True,raw_sources_and_original_common_masks_saved=True,
       geometry_cpu_checks={tag:meta['recipes'][tag]['geometry'] for tag in clouds},
       fixture_is_algorithm_check_not_paper_result=True)
    write_json(ROOT/'results/E09/design.json',design)
    print(json.dumps(dict(ready=True,total_cells=132,cpu_fixture_passed=True,
        actual_slot_pair_geometry_checked=True,raw_source_provenance_saved=True)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,default=2024);p.add_argument('--design-only',action='store_true')
    args=p.parse_args();fixture() if args.design_only else run(args.seed)
