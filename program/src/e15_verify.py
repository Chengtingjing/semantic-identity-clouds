"""CPU-only independent complete native+domain cost and raw consistency audit."""
from __future__ import annotations
import argparse,json,hashlib,math,os,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from common import ROOT,RPG_REPO,CATEGORIES,SEEDS,write_json,sha256,utc
from evidence import array_hash
from e05_e07_summary import native_inputs,owner_check
from domain_rpg import load_domain,query_arrays
from e11_external_domains import REGIMES
from rpg_audit import FrozenRPG

MAXIMUMS=(1,2,4,8);BATCHES=(1,8,32);CONCURRENCIES=(1,2,4)
WINDOWS=3;REQUESTS=128
_HASH_CACHE={}

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(path):
    p=Path(path);s=p.stat();key=(str(p),s.st_size,s.st_mtime_ns)
    if key not in _HASH_CACHE:_HASH_CACHE[key]=sha256(p)
    return _HASH_CACHE[key]
def close(x,y,label,atol=1e-10):
    if not math.isfinite(float(x)) or not math.isfinite(float(y)) or not math.isclose(x,y,rel_tol=1e-10,abs_tol=atol):
        raise ValueError(f'Raw arithmetic differs: {label}/{x}/{y}')

def resources_check(resource):
    samples=resource['samples']
    if len(samples)<2:raise ValueError('Resource sampling incomplete')
    if any(r['rss_bytes']<=0 or r['host_available_bytes']<=0 for r in samples):raise ValueError('Invalid host resource sample')
    if any(a['monotonic_seconds']>b['monotonic_seconds'] for a,b in zip(samples[:-1],samples[1:])):
        raise ValueError('Resource sample timestamps not ordered')
    if resource['process_peak_sampled_rss_bytes']!=max(r['rss_bytes'] for r in samples):raise ValueError('RSS max not recomputable')
    if resource['host_min_available_bytes']!=min(r['host_available_bytes'] for r in samples):raise ValueError('Available memory min not recomputable')
    for label in ('allocated','reserved'):
        if resource['cuda_peak_'+label+'_bytes']<max(r.get('cuda_'+label+'_bytes',0) for r in samples):
            raise ValueError('CUDA peak smaller than a raw sample')
    if resource['cuda_peak_reserved_bytes']<resource['cuda_peak_allocated_bytes']:raise ValueError('CUDA reserved below allocated peak')
    return dict(samples=len(samples),rss_max_recomputed=True,host_min_recomputed=True,
        cuda_peak_counter_bounds_pass=True,scope='CUDA peaks are instrument counters; sampled RSS peak is not an exact host allocator peak')

def input_system(scope,tag,seed,first_cell):
    identity=first_cell['identity']['audit_identity']
    if scope=='native':
        a=native_inputs(tag,seed,identity);a.cfg=CATEGORIES[tag]
        folder=RPG_REPO/'cache/AmazonReviews2014'/tag/'processed'
        mapping=read(folder/'id_mapping.json');sequences=read(folder/'all_item_seqs.json')
        a.items=mapping['id2item'];a.item2id=mapping['item2id'];xs=[];ls=[]
        for seq in sequences.values():
            seq=seq[-51:];context=[a.item2id[v] for v in seq[:-1]]
            xs.append(context+[0]*(50-len(context)));ls.append(len(context))
        x=np.asarray(xs,np.int64);l=np.asarray(ls,np.int64)
        cache=ROOT/'program/cache/logits'/tag/f'seed{seed}'/'test'
        expected={**identity,'split':'test','n_users':len(x),'complete':True}
        if read(cache/'identity.json')!=expected:raise ValueError('Native read-only logit identity changed')
        clouds,mask,construction=FrozenRPG.cloud_families(a,8)
    else:
        dataset,protocol,fraction=next(r for r in REGIMES if f'{r[0]}_{r[1]}_catalog{int(r[2]*100)}'==tag)
        data,report,n=load_domain(dataset,protocol,fraction,seed)
        folder=ROOT/'results/E11'/f'seed{seed}'/tag
        if read(folder/'data_protocol.json')!=report:raise ValueError('Domain protocol source changed')
        q=read(folder/'quantizer/quantizer.json');qp=folder/'quantizer/quantizer.npz'
        if q['sha256']!=digest(qp) or identity['quantizer_sha256']!=digest(qp):raise ValueError('Domain quantizer hash changed')
        with np.load(qp,allow_pickle=False) as z:base=z['base']
        if len(base)!=n or base.shape[1]<8 or not np.all((base>=0)&(base<16)):raise ValueError('Invalid real domain quantizer codes')
        if len(set(map(tuple,base[1:])))!=n-1:raise ValueError('Domain canonical owner disambiguation invalid')
        training=read(folder/'model/training.json');checkpoint=folder/'model/best.pth'
        if training['best_sha256']!=digest(checkpoint) or identity['checkpoint_sha256']!=digest(checkpoint):
            raise ValueError('Selected trained checkpoint binding changed')
        if training['identity']['source_sha256']!=digest(ROOT/'program/src/domain_rpg.py'):
            raise ValueError('Trained domain source changed')
        if not training['real_neural_weights_changed'] or training['identity']['base_hash']!=array_hash(base):
            raise ValueError('External system is not the real independently trained model')
        if training['identity']['train_hash']!=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest():
            raise ValueError('Domain model training data binding changed')
        expected_id=dict(domain_report_sha256=digest(folder/'data_protocol.json'),quantizer_sha256=q['sha256'],
            training_receipt_sha256=digest(folder/'model/training.json'),base_code_sha256=array_hash(base),
            category=tag,seed=seed,checkpoint_sha256=digest(checkpoint),audit_source_sha256=digest(ROOT/'program/src/domain_rpg.py'),
            native_budget=dict(digits=base.shape[1],beams=100,edges=min(30,n-1),steps=3,batch=32),temperature=.07)
        if identity!=expected_id:raise ValueError('External audit identity incomplete/different')
        from collections import Counter
        pop=np.zeros(n,np.int64);incoming=[Counter() for _ in range(n)]
        for seq in data['train'].values():
            for item,count in Counter(seq).items():pop[item]+=count
            for p,q in zip(seq[:-1],seq[1:]):incoming[q][p]+=1
        support=np.array([sum(c.values()) for c in incoming]);pq=np.quantile(pop[1:],[.5,.9]);sq=np.quantile(support[1:],[.5,.9])
        bins=np.c_[np.where(pop<=pq[0],0,np.where(pop<pq[1],1,2)),np.where(support<=sq[0],0,np.where(support<sq[1],1,2))]
        a=SimpleNamespace(base=base,n=n,d=base.shape[1],k=16,seed=seed,pop=pop,incoming=incoming,support=support,bins=bins,
            cfg=expected_id['native_budget'],items=[str(i) for i in range(n)])
        a.item2id={v:i for i,v in enumerate(a.items)}
        users,targets,x,l=query_arrays(data,'test')
        cache=ROOT/'program/cache/domain_logits'/tag/f'seed{seed}'/'test'
        expected={**identity,'split':'test','query_hash':array_hash(x)+array_hash(targets)+array_hash(users),'complete':True}
        if read(cache/'identity.json')!=expected:raise ValueError('External read-only logit cache identity changed')
        clouds,mask,construction=FrozenRPG.cloud_families(a,8,position=0)
        system=read(ROOT/'results/E15/external'/f'seed{seed}'/tag/'system.json')
        if system['identity']!=identity or system['report']!=report or system['actual_catalog_items']!=n-1 or system['query_count']!=len(users):
            raise ValueError('Domain cost system receipt differs from actual inputs')
    logits=np.load(cache/'token_logits.npy',mmap_mode='r')
    if logits.shape!=(len(x),a.d*a.k):raise ValueError('Token cache matrix incomplete')
    return a,x,l,logits,clouds['transition'],mask,construction

def build_check(path,a,cloud,mask,identity,scope,maximum):
    build=read(path)
    expected=dict(audit_identity=identity,cloud_mask_hash=hashlib.sha256(cloud.tobytes()+mask.tobytes()).hexdigest(),
        maximum=maximum,scope=scope,benchmark_source_sha256=digest(ROOT/'program/src/systems_bench.py'),
        graph_key=f'e15_measured_{scope}_m{maximum}')
    if build['identity']!=expected:raise ValueError('Fresh build identity mismatch')
    paths=[Path(build[k]) for k in ('graph_path','graph_meta_path','cloud_path')]
    for p,k in zip(paths,('graph_sha256','graph_meta_sha256','cloud_sha256')):
        if digest(p)!=build[k]:raise ValueError('Index artifact hash changed')
    graph=np.load(paths[0],mmap_mode='r')
    if graph.shape!=(a.n,a.cfg['edges']) or graph.dtype!=np.int64 or graph[0].any():raise ValueError('Graph array shape/padding')
    for begin in range(1,a.n,2048):
        rows=np.asarray(graph[begin:begin+2048])
        if (rows<=0).any() or (rows>=a.n).any() or np.any(np.diff(np.sort(rows,axis=1),axis=1)==0):
            raise ValueError('Graph owner bounds/duplicates')
    with np.load(paths[2],allow_pickle=False) as z:
        if not np.array_equal(z['cloud'],cloud) or not np.array_equal(z['mask'],mask):raise ValueError('Rebuilt train-only cloud not identical')
    owner_check(cloud,mask,a.base)
    if build['graph_bytes']!=paths[0].stat().st_size or build['graph_metadata_bytes']!=paths[1].stat().st_size or build['serialized_cloud_bytes']!=paths[2].stat().st_size:
        raise ValueError('Serialized bytes do not match filesystem')
    if build['serialized_index_bytes']!=sum(p.stat().st_size for p in paths):raise ValueError('Total index bytes do not sum')
    if build['native_uncompressed_cloud_bytes']!=cloud.nbytes+mask.nbytes or build['actual_graph_array_bytes']!=graph.nbytes:
        raise ValueError('Uncompressed byte count mismatch')
    if build['valid_coordinates']!=int(mask.sum()):raise ValueError('Effective coordinate count mismatch')
    close(build['effective_coordinate_count_mean'],float(mask[1:].sum(1).mean()),'effective m')
    if build['build_seconds']<=0 or build['cloud_serialization_seconds']<=0:raise ValueError('Invalid actual build timings')
    gm=read(paths[1])
    expected_meta=dict(cloud_sha256=expected['cloud_mask_hash'],checkpoint_sha256=identity['checkpoint_sha256'],
        edges=a.cfg['edges'],reduction='max over valid coordinate pairs',algorithm='one-position exact factorization')
    if gm!=expected_meta:raise ValueError('Measured graph metadata recipe mismatch')
    resource=resources_check(build['resources'])
    return graph,build,dict(passed=True,index_bytes_independently_counted=True,all_graph_rows_owner_legal=True,
        train_cloud_mask_independently_rebuilt=True,raw_hashes_pass=True,resources=resource)

def predictions_check(pred,batch,n):
    z=np.asarray(pred)
    if z.shape!=(batch,10) or not np.issubdtype(z.dtype,np.integer) or (z<=0).any() or (z>=n).any():
        raise ValueError('Raw returned owner IDs/shape invalid')
    if np.any(np.diff(np.sort(z,axis=1),axis=1)==0):raise ValueError('Raw returned owners duplicate')
    return z

def probe_check(receipt,a,x,l,logits,cloud,mask,graph,batch):
    raw_path=Path(receipt['raw_path'])
    if digest(raw_path)!=receipt['raw_sha256']:raise ValueError('Probe raw changed')
    with np.load(raw_path,allow_pickle=False) as z:raw={k:z[k] for k in z.files}
    count=min(2,batch);ix=np.arange(count)%len(x)
    if not np.array_equal(raw['inputs'],x[ix]) or not np.array_equal(raw['lengths'],l[ix]):raise ValueError('Probe fixed query sample changed')
    if not np.array_equal(raw['cached_logits'],logits[ix]):raise ValueError('Probe cached values do not match real logits')
    error=float(np.max(np.abs(raw['online_logits']-raw['cached_logits'])))
    close(error,receipt['online_logit_max_abs_error'],'probe online logits')
    if error>receipt['tolerance'] or receipt['tolerance']!=5e-5:raise ValueError('Probe encoding consistency failed')
    for key,array in [('online_logits_hash','online_logits'),('cached_logits_hash','cached_logits'),('inputs_hash','inputs'),('lengths_hash','lengths')]:
        if array_hash(raw[array])!=receipt[key]:raise ValueError('Probe raw array hash mismatch')
    pred=predictions_check(raw['online_predictions'],count,a.n);offline=predictions_check(raw['offline_predictions'],count,a.n)
    if not np.array_equal(pred,offline) or not receipt['same_seed_predictions_identical']:raise ValueError('Probe online/offline owners differ')
    nodes=raw['initial_nodes'];trace=raw['selected_steps'];beam=a.cfg['beams']
    if nodes.shape!=(count,beam) or trace.shape!=(a.cfg['steps'],count,beam):raise ValueError('Probe path shape')
    if (nodes<=0).any() or (nodes>=a.n).any():raise ValueError('Probe initial owner range')
    codes=cloud+np.arange(a.d)*a.k;seen=[set(row) for row in nodes.tolist()];work=0;max_score_shortfall=0.
    tolerance=5e-5
    for step in range(a.cfg['steps']):
        for q in range(count):
            ids=np.unique(graph[nodes[q]].reshape(-1));ids=ids[ids>0];seen[q].update(ids.tolist())
            work+=int(mask[ids].sum());selected=trace[step,q]
            if len(set(selected.tolist()))!=beam or not np.isin(selected,ids).all():raise ValueError('Probe selected nodes are not unique candidates')
            values=raw['online_logits'][q,codes[ids]].mean(-1);values=np.where(mask[ids],values,-np.inf).max(-1)
            cut=np.partition(values,len(values)-beam)[len(values)-beam]
            lookup={int(item):float(value) for item,value in zip(ids,values)}
            scores=np.array([lookup[int(item)] for item in selected]);shortfall=float(max(0.,cut-scores.min()))
            max_score_shortfall=max(max_score_shortfall,shortfall)
            if shortfall>tolerance or np.any(np.diff(scores)>tolerance):raise ValueError('Probe actual selection is not top native beam within float tolerance')
        nodes=trace[step]
    if not np.array_equal(nodes[:,:10],pred):raise ValueError('Probe raw final owners differ from recorded path')
    if receipt['coordinate_evaluations']!=work or receipt['visited']!=sum(map(len,seen)):raise ValueError('Probe work/visited counts not reproducible')
    return dict(passed=True,query_count=count,all_steps_cpu_score_validated=True,score_tolerance=tolerance,
        max_native_topk_score_shortfall=max_score_shortfall,
        rng_scope='recorded CUDA initial nodes validated for range; CPU RNG is not substituted for CUDA RNG')

def cell_check(path,a,x,l,logits,cloud,mask,graph,build,scope,maximum,batch,concurrency):
    row=read(path);identity=row['identity'];audit=identity['audit_identity'];workload=row['workload']
    runner='e15_systems.py' if scope=='native' else 'e15_external_scale.py'
    expected=dict(audit_identity=audit,runner_sha256=digest(ROOT/'program/src'/runner),
        benchmark_source_sha256=digest(ROOT/'program/src/systems_bench.py'),maximum=maximum,batch=batch,
        concurrency=concurrency,workload_hash=workload['workload_hash'],windows=WINDOWS,requests_per_window=REQUESTS,
        scope=scope,build_sha256=digest(path.parent/f'm{maximum}_build.json'))
    if identity!=expected or row['build']!=build:raise ValueError('Measured workload contract/build drift')
    indices=[((np.arange(batch)+request*batch)%len(x)).tolist() for request in range(REQUESTS)]
    if workload['request_query_indices']!=indices:raise ValueError('Actual fixed workload query indices mismatch')
    payloads=[json.dumps(dict(histories=[[a.items[int(i)] for i in x[q,:l[q]]] for q in ix])) for ix in indices]
    payload_hashes=[hashlib.sha256(p.encode()).hexdigest() for p in payloads]
    cached_hashes=[array_hash(np.asarray(logits[ix])) for ix in indices]
    if workload['payloads']!=payloads or workload['payload_sha256']!=payload_hashes or workload['cached_batch_hashes']!=cached_hashes:
        raise ValueError('Workload raw histories/logits do not match real input queries')
    if workload['workload_hash']!=hashlib.sha256(''.join(payloads).encode()).hexdigest():raise ValueError('Workload digest mismatch')
    if workload['query_inputs_hash']!=array_hash(x) or workload['query_lengths_hash']!=array_hash(l):raise ValueError('Whole query arrays hash mismatch')
    paired_predictions={};windows_summary=[];request_count=0;disagreements=0
    for mode,key in [('online','online_windows'),('offline','offline_cached_logits_windows')]:
        windows=row[key]
        if len(windows)!=WINDOWS:raise ValueError('Missing timing windows')
        for wi,w in enumerate(windows):
            requests=w['requests']
            if w['mode']!=mode or len(requests)!=REQUESTS or [r['request_id'] for r in requests]!=list(range(REQUESTS)):
                raise ValueError('Raw request order/count incomplete')
            if not np.isfinite(w['elapsed_seconds']) or w['elapsed_seconds']<=0:raise ValueError('Invalid wall time')
            if w['queries']!=REQUESTS*batch:raise ValueError('Window query count mismatch')
            seconds=[]
            for ri,r in enumerate(requests):
                if r['seed']!=audit['seed']+wi*1000+ri or r['queries']!=batch or r['seconds']<=0 or not np.isfinite(r['seconds']):
                    raise ValueError('Raw request seed/query/timing invalid')
                pred=predictions_check(r['predictions'],batch,a.n);seconds.append(r['seconds']);request_count+=1
                if not 0<r['visited']<=batch*(a.n-1) or not 0<r['coordinate_evaluations']<=batch*a.cfg['steps']*int(mask.sum()):
                    raise ValueError('Raw work counters outside valid bounds')
                if mode=='online':
                    if r['payload_sha256']!=payload_hashes[ri]:raise ValueError('Online payload identity mismatch')
                    output=json.dumps({'items':[[a.items[int(i)] for i in p] for p in pred]})
                    if r['response_bytes']!=len(output.encode()) or r['response_sha256']!=hashlib.sha256(output.encode()).hexdigest():
                        raise ValueError('Actual online output bytes/hash not reproducible')
                    stage=sum(r[s] for s in ('parse_map_seconds','encoding_seconds','retrieval_seconds','serialization_seconds'))
                    if stage>r['seconds']+1e-6 or any(r[s]<0 for s in ('parse_map_seconds','encoding_seconds','retrieval_seconds','serialization_seconds')):
                        raise ValueError('Online stage timing arithmetic invalid')
                    paired_predictions[(wi,ri)]=pred
                else:
                    if r['logits_array_hash']!=cached_hashes[ri]:raise ValueError('Offline input logits digest mismatch')
                    disagreements+=int(not np.array_equal(pred,paired_predictions[(wi,ri)]))
            if not np.array_equal(np.asarray(seconds),np.asarray(w['request_latencies_seconds'])):raise ValueError('Latency raw list differs')
            if max(seconds)>w['elapsed_seconds']+1e-6:raise ValueError('Request time exceeds containing window')
            for q,k in [(.5,'p50_seconds'),(.95,'p95_seconds'),(.99,'p99_seconds')]:close(float(np.quantile(seconds,q)),w[k],k)
            close(w['queries']/w['elapsed_seconds'],w['throughput_queries_per_second'],'throughput')
            for k in ('visited','coordinate_evaluations'):
                if w[k]!=sum(r[k] for r in requests):raise ValueError('Workload total differs from raw requests')
            windows_summary.append(dict(mode=mode,window=wi,
                encoding_p50_seconds=float(np.quantile([r['encoding_seconds'] for r in requests],.5)) if mode=='online' else None,
                retrieval_p50_seconds=float(np.quantile([r['retrieval_seconds'] if mode=='online' else r['seconds'] for r in requests],.5)),
                **{k:w[k] for k in ('p50_seconds','p95_seconds','p99_seconds','throughput_queries_per_second')}))
        resources_check(row['resources'][mode])
    probe=probe_check(row['encoding_cache_consistency'],a,x,l,logits,cloud,mask,graph,batch)
    return dict(passed=True,raw_requests=request_count,windows=windows_summary,
        resource_measurements={mode:{k:value[k] for k in ('process_peak_sampled_rss_bytes','host_min_available_bytes',
            'cuda_peak_allocated_bytes','cuda_peak_reserved_bytes')} for mode,value in row['resources'].items()},
        all_percentiles_and_throughput_recomputed=True,online_owner_serialization_recomputed=True,
        online_offline_pair_disagreement_requests=disagreements,online_offline_paired_requests=WINDOWS*REQUESTS,
        disagreement_scope='all differences retained; small encoding float/batch effects may change ties; no timing mode pooling',
        independent_retrieval_probe=probe)

def expected(seed):
    root=ROOT/'results/E15';out=[]
    for scope,tags,prefix in [('native',list(CATEGORIES),root/f'seed{seed}'),
        ('domain',[f'{d}_{p}_catalog{int(f*100)}' for d,p,f in REGIMES],root/'external'/f'seed{seed}')]:
        for tag in tags:
            for maximum in MAXIMUMS:
                for batch in BATCHES:
                    for concurrency in CONCURRENCIES:
                        out.append((scope,tag,maximum,batch,concurrency,prefix/tag/f'm{maximum}_batch{batch}_concurrency{concurrency}.json'))
    return out

def verify(seed=2024):
    root=ROOT/'results/E15';output=root/'independent'/f'seed{seed}';output.mkdir(parents=True,exist_ok=True)
    # Invalidate committed acceptance before any pending return or exception.
    marker=output/'verified_complete.json'
    if marker.exists():marker.replace(output/f'verified_complete.superseded.{time.time_ns()}.json')
    cells=expected(seed);missing=[str(p) for *_,p in cells if not p.exists()]
    markers=[root/f'seed{seed}'/'native_complete.json',root/'external'/f'seed{seed}'/'domain_complete.json']
    missing += [str(p) for p in markers if not p.exists()]
    if missing:
        result=dict(accepted=False,status='pending_native_or_external_matrix',missing_files=missing,
            raw_completed=sum(p.exists() for *_,p in cells),raw_total=len(cells),no_gpu_started=True,updated_utc=utc())
        write_json(output/'verification.json',result);print(json.dumps(dict(accepted=False,status=result['status'],cells=result['raw_completed'],total=len(cells))))
        return result
    native_matrix=read(root/'matrix.json');domain_matrix=read(root/'external_matrix.json')
    for matrix,marker,count,key in [(native_matrix,read(markers[0]),144,'native'),(domain_matrix,read(markers[1]),288,'domain')]:
        if matrix['completed_cells']!=count or matrix['total_cells']!=count or len(matrix['rows'])!=count:
            raise ValueError('Producer matrix count is not complete')
        mpath=root/('matrix.json' if key=='native' else 'external_matrix.json')
        if marker['matrix_sha256']!=digest(mpath) or not marker['execution_complete']:raise ValueError('Producer completion marker hash mismatch')
        if len({r['path'] for r in matrix['rows']})!=count:raise ValueError('Duplicate committed benchmark path')
        for r in matrix['rows']:
            if r['sha256']!=digest(r['path']):raise ValueError('Producer committed-cell digest mismatch')
    contract=dict(verification_source_sha256=sha256(__file__),sources={f:digest(ROOT/'program/src'/f) for f in
        ('e15_systems.py','e15_external_scale.py','systems_bench.py','domain_rpg.py','e11_external_domains.py','rpg_audit.py','common.py')})
    contract_path=output/'source_contract.json'
    if contract_path.exists() and read(contract_path)!=contract:raise ValueError('Independent E15 source contract drift')
    write_json(contract_path,contract);checks=[];systems=[];completed=0
    grouped={}
    for cell in cells:grouped.setdefault(cell[:2],[]).append(cell)
    for (scope,tag),group in grouped.items():
        first=read(group[0][-1]);a,x,l,logits,clouds,mask,construction=input_system(scope,tag,seed,first)
        builds={};graphs={};audit=first['identity']['audit_identity']
        for maximum in MAXIMUMS:
            p=group[0][-1].parent/f'm{maximum}_build.json'
            graph,build,check=build_check(p,a,clouds[:,:maximum],mask[:,:maximum],audit,scope,maximum)
            builds[maximum]=build;graphs[maximum]=graph
            systems.append(dict(scope=scope,system=tag,maximum=maximum,catalog_items=a.n-1,valid_coordinates=build['valid_coordinates'],
                build_seconds=build['build_seconds'],serialized_index_bytes=build['serialized_index_bytes'],
                resources={k:build['resources'][k] for k in ('process_peak_sampled_rss_bytes','host_min_available_bytes',
                    'cuda_peak_allocated_bytes','cuda_peak_reserved_bytes')},check=check))
        for _,_,maximum,batch,concurrency,path in group:
            check_path=output/'cells'/scope/tag/(path.stem+'.json')
            identity=dict(raw_sha256=digest(path),verifier_sha256=sha256(__file__),source_contract_sha256=digest(contract_path),
                build_sha256=digest(path.parent/f'm{maximum}_build.json'),probe_sha256=digest(path.with_name(path.stem+'_probe.npz')))
            if check_path.exists():
                old=read(check_path)
                if old['identity']!=identity:raise ValueError('Independent cost check raw/source identity changed')
                check=old['check']
            else:
                check=cell_check(path,a,x,l,logits,clouds[:,:maximum],mask[:,:maximum],graphs[maximum],builds[maximum],scope,maximum,batch,concurrency)
                write_json(check_path,dict(identity=identity,check=check))
            if not check['passed']:raise ValueError('Saved independent cost check did not pass')
            checks.append(dict(scope=scope,system=tag,maximum=maximum,batch=batch,concurrency=concurrency,path=str(path),**check));completed+=1
            write_json(output/'progress.json',dict(phase='raw_cost_validation',completed=completed,total=len(cells),
                percent=round(100*completed/len(cells),3),updated_utc=utc()))
            print(f'E15_VERIFY {completed}/{len(cells)} {100*completed/len(cells):.2f}%',flush=True)
        del a,logits,clouds,graphs
    if completed!=432:raise ValueError('Independent E15 full matrix incomplete')
    import torch
    if torch.cuda.is_initialized():raise ValueError('Independent costs check unexpectedly initialized CUDA')
    result=dict(accepted=True,status='accepted_complete_native_domain_cost_audit',seed=seed,raw_completed=completed,raw_total=432,
        native_cells=144,external_cells=288,total_index_builds=len(systems),all_request_arithmetic_recomputed=True,
        actual_requests=sum(r['raw_requests'] for r in checks),all_cell_fixed_probes_cpu_retrieval_validated=True,
        all_graph_cloud_sizes_and_hashes_independently_recomputed=True,
        online_offline_pair_disagreement_requests=sum(r['online_offline_pair_disagreement_requests'] for r in checks),
        online_scope='local in-process parse/map/encoder/retrieval/serialization; no network or multi-device cluster claim',
        catalog_scale_scope='real E11 separately trained retained catalog/protocol tasks; no index-only scale causal effect',
        timing_uncertainty='three repeated windows, same checkpoint seed; descriptive min/median/max, not independent model-seed CI',
        memory_scope='sampled process RSS and CUDA process allocator peaks; no total server cluster footprint claim',
        updated_utc=utc(),no_gpu_started=True,source_contract_sha256=digest(contract_path))
    write_json(output/'builds.json',dict(builds=systems));write_json(output/'cells.json',dict(cells=checks))
    write_json(output/'verification.json',result)
    lines=['# E15 Audit Summary','',f' native 144 + external 288 = 432 cells {len(systems)} fresh graph/index build ',
        f" {result['actual_requests']} online/offline owner cell min(2,batch) CPU ",
        f" seed owner {result['online_offline_pair_disagreement_requests']} ",
        ' cached-logit seed task ',
        ' RSS 100ms CUDA allocator ','',
        '| / | M | items | | Fresh graph build | index bytes |',
        '|---|---:|---:|---:|---:|---:|']
    for r in systems:lines.append(f"| {r['system']} | {r['maximum']} | {r['catalog_items']} | {r['valid_coordinates']} | {r['build_seconds']:.6f} | {r['serialized_index_bytes']} |")
    lines += ['','| | M | batch | concurrency | | p50 median[min,max] | p95 median[min,max] | p99 median[min,max] | QPS median[min,max] | p50 | p50 | CUDA allocated peak MiB | RSS sampled peak MiB |',
        '|---|---:|---:|---:|---|---|---|---|---|---:|---:|---:|---:|']
    for r in checks:
        for mode in ('online','offline'):
            windows=[w for w in r['windows'] if w['mode']==mode];vals=[]
            for k in ('p50_seconds','p95_seconds','p99_seconds','throughput_queries_per_second'):
                a=np.array([w[k] for w in windows]);vals.append(f'{np.median(a):.6f}[{a.min():.6f},{a.max():.6f}]')
            encoding='—' if mode=='offline' else f"{np.median([w['encoding_p50_seconds'] for w in windows]):.6f}"
            memory=r['resource_measurements'][mode]
            vals += [encoding,f"{np.median([w['retrieval_p50_seconds'] for w in windows]):.6f}",
                f"{memory['cuda_peak_allocated_bytes']/2**20:.3f}",f"{memory['process_peak_sampled_rss_bytes']/2**20:.3f}"]
            lines.append(f"| {r['system']} | {r['maximum']} | {r['batch']} | {r['concurrency']} | {mode} | "+' | '.join(vals)+' |')
    (output/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write_json(output/'verified_complete.json',dict(accepted=True,cells=completed,verification_sha256=digest(output/'verification.json'),
        builds_sha256=digest(output/'builds.json'),cells_sha256=digest(output/'cells.json'),updated_utc=utc()))
    print(json.dumps(result));return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,default=2024)
    p.add_argument('--cpu-threads',type=int,default=3);args=p.parse_args()
    if args.cpu_threads<1:p.error('positive cpu threads required')
    import torch;torch.set_num_threads(args.cpu_threads)
    try:
        result=verify(args.seed)
        if not result.get('accepted'):raise SystemExit('E15 pending: no complete marker')
        if torch.cuda.is_initialized():raise ValueError('Independent cost check unexpectedly initialized CUDA')
    except Exception as error:
        (ROOT/'results/E15/independent'/f'seed{args.seed}'/'verified_complete.json').unlink(missing_ok=True)
        write_json(ROOT/'results/E15/independent'/f'seed{args.seed}'/'verification.json',
            dict(accepted=False,status='failed_independent_cost_check',error=repr(error),updated_utc=utc(),no_gpu_started=True))
        raise
