"""Measured E15 service work; online encoding and cached-logit replay stay distinct."""
from __future__ import annotations
import hashlib,json,os,time,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
import torch
import psutil
from common import ROOT,write_json,sha256,utc
from rpg_audit import aggregate
from domain_rpg import encode
from evidence import owner_check,array_hash

BATCHES=(1,8,32)
CONCURRENCIES=(1,2,4)
MAXIMUMS=(1,2,4,8)
WINDOWS=3
REQUESTS=128

def sync(device='cuda'):
    if str(device).startswith('cuda'):torch.cuda.synchronize()

def reset_peaks():
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()

class ResourceSample:
    """Process RSS and device counters sampled at 100ms, plus CUDA peak counters."""
    def __init__(self,device='cuda'):
        self.device=str(device);self.samples=[];self.stop=threading.Event();self.thread=None
    def collect(self):
        proc=psutil.Process();row=dict(monotonic_seconds=time.perf_counter(),rss_bytes=proc.memory_info().rss,
             host_available_bytes=psutil.virtual_memory().available)
        if self.device.startswith('cuda'):
            row.update(cuda_allocated_bytes=int(torch.cuda.memory_allocated()),cuda_reserved_bytes=int(torch.cuda.memory_reserved()))
        self.samples.append(row)
    def __enter__(self):
        self.collect()
        def worker():
            while not self.stop.wait(.1):self.collect()
        self.thread=threading.Thread(target=worker,daemon=True);self.thread.start();return self
    def __exit__(self,*args):
        self.stop.set();self.thread.join();self.collect()
    def summary(self):
        gpu=self.device.startswith('cuda')
        return dict(process_peak_sampled_rss_bytes=max(r['rss_bytes'] for r in self.samples),
            host_min_available_bytes=min(r['host_available_bytes'] for r in self.samples),
            cuda_peak_allocated_bytes=int(torch.cuda.max_memory_allocated()) if gpu else 0,
            cuda_peak_reserved_bytes=int(torch.cuda.max_memory_reserved()) if gpu else 0,
            sampling_interval_seconds=.1,sampled_rss_is_not_allocator_peak=True,
            cuda_scope='whole process CUDA allocator, including model/index and simultaneous requests',
            samples=self.samples)

class Service:
    def __init__(self,a,cloud,mask,graph,device='cuda',encoder=encode):
        self.a,self.graph,self.device,self.encoder=a,graph,str(device),encoder
        self.codes=torch.as_tensor(cloud+np.arange(a.d)*a.k,device=device)
        self.mask=torch.as_tensor(mask,device=device);self.maximum=cloud.shape[1]
    def retrieve(self,token,seed,capture=False):
        a=self.a;b=len(token);rng=torch.Generator(device=self.device).manual_seed(seed)
        beam=a.cfg['beams'];nodes=torch.randint(1,a.n,(b,beam),device=self.device,generator=rng)
        initial=nodes.cpu().numpy() if capture else None;trace=[]
        seen=[set(r) for r in nodes.cpu().tolist()];work=0
        for _ in range(a.cfg['steps']):
            near=self.graph[nodes].reshape(b,-1);unique=[]
            for q,row in enumerate(near):
                ids=torch.unique(row);ids=ids[ids>0]
                if len(ids)<beam:raise ValueError('Insufficient actual candidates for configured beam')
                unique.append(ids);seen[q].update(ids.cpu().tolist())
            ids=torch.nn.utils.rnn.pad_sequence(unique,batch_first=True,padding_value=0)
            valid=self.mask[ids]
            values=token.gather(1,self.codes[ids].reshape(b,-1)).reshape(b,ids.shape[1],self.maximum,a.d).mean(-1)
            score=aggregate(values,valid,'max').masked_fill(ids==0,-float('inf'))
            nodes=ids.gather(1,score.topk(beam,dim=1).indices);work+=int(valid.sum())
            if capture:trace.append(nodes.cpu().numpy())
        result=nodes[:,:10].cpu().numpy()
        if result.shape!=(b,10) or any(len(set(row))!=10 or min(row)<=0 or max(row)>=a.n for row in result):
            raise ValueError('Service returned duplicate/invalid owners')
        receipt=dict(visited=sum(map(len,seen)),coordinate_evaluations=work)
        if capture:receipt.update(initial_nodes=initial,selected_steps=np.stack(trace))
        return result,receipt
    def request(self,payload,seed,request_id):
        sync(self.device);start=time.perf_counter();body=json.loads(payload)
        histories=[[self.a.item2id[v] for v in row][-50:] for row in body['histories']]
        lengths=np.array(list(map(len,histories)),np.int64)
        if np.any(lengths==0):raise ValueError('Empty service history')
        inputs=np.array([row+[0]*(50-len(row)) for row in histories],np.int64)
        parse_seconds=time.perf_counter()-start;encoding_start=time.perf_counter()
        with torch.inference_mode():token=self.encoder(self.a.model,inputs,lengths,self.a.d,self.a.k)
        sync(self.device);encoding_seconds=time.perf_counter()-encoding_start;retrieval_start=time.perf_counter()
        with torch.inference_mode():pred,work=self.retrieve(token,seed)
        sync(self.device);retrieval_seconds=time.perf_counter()-retrieval_start;output_start=time.perf_counter()
        output=json.dumps({'items':[[self.a.items[int(i)] for i in row] for row in pred]})
        output_seconds=time.perf_counter()-output_start
        return dict(request_id=request_id,seed=seed,seconds=time.perf_counter()-start,queries=len(histories),
            parse_map_seconds=parse_seconds,encoding_seconds=encoding_seconds,retrieval_seconds=retrieval_seconds,
            serialization_seconds=output_seconds,response_bytes=len(output.encode()),
            response_sha256=hashlib.sha256(output.encode()).hexdigest(),payload_sha256=hashlib.sha256(payload.encode()).hexdigest(),
            predictions=pred.tolist(),**work)
    def offline(self,logits,seed,request_id):
        sync(self.device);start=time.perf_counter()
        with torch.inference_mode():
            token=torch.as_tensor(np.array(logits),device=self.device);pred,work=self.retrieve(token,seed)
        sync(self.device)
        return dict(request_id=request_id,seed=seed,seconds=time.perf_counter()-start,queries=len(logits),
            predictions=pred.tolist(),logits_array_hash=array_hash(np.asarray(logits)),**work)
    def encoding_consistency(self,inputs,lengths,logits,seed):
        with torch.inference_mode():token=self.encoder(self.a.model,inputs,lengths,self.a.d,self.a.k)
        sync(self.device);actual=token.cpu().numpy();reference=np.asarray(logits)
        error=float(np.max(np.abs(actual-reference)))
        if actual.shape!=reference.shape or not np.isfinite(actual).all() or error>5e-5:
            raise ValueError(f'Online encoding differs from frozen cached logits: {error}')
        with torch.inference_mode():
            online,trace=self.retrieve(token,seed,capture=True)
            offline,_=self.retrieve(torch.as_tensor(np.array(logits),device=self.device),seed)
        agree=bool(np.array_equal(online,offline))
        if not agree:raise ValueError('Same-seed online/cache retrieval predictions differ')
        receipt=dict(online_logit_max_abs_error=error,tolerance=5e-5,online_logits_hash=array_hash(actual),
            cached_logits_hash=array_hash(reference),same_seed_predictions_identical=agree,
            online_predictions=online.tolist(),offline_predictions=offline.tolist(),seed=seed,
            queries=len(inputs),inputs_hash=array_hash(inputs),lengths_hash=array_hash(lengths),
            visited=trace['visited'],coordinate_evaluations=trace['coordinate_evaluations'])
        raw=dict(inputs=inputs,lengths=lengths,online_logits=actual,cached_logits=reference,
            online_predictions=online,offline_predictions=offline,
            initial_nodes=trace['initial_nodes'],selected_steps=trace['selected_steps'])
        return receipt,raw

def window(service,payloads,cached_batches,concurrency,seed,mode):
    sync(service.device);start=time.perf_counter();rows=[]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        if mode=='online':futures=[pool.submit(service.request,p,seed+i,i) for i,p in enumerate(payloads)]
        elif mode=='offline':futures=[pool.submit(service.offline,z,seed+i,i) for i,z in enumerate(cached_batches)]
        else:raise ValueError(mode)
        for f in as_completed(futures):rows.append(f.result())
    sync(service.device);elapsed=time.perf_counter()-start;rows.sort(key=lambda r:r['request_id'])
    latencies=[r['seconds'] for r in rows];queries=sum(r['queries'] for r in rows)
    totals={k:sum(r[k] for r in rows) for k in ('visited','coordinate_evaluations')}
    return dict(mode=mode,elapsed_seconds=elapsed,requests=rows,request_latencies_seconds=latencies,
        p50_seconds=float(np.quantile(latencies,.5)),p95_seconds=float(np.quantile(latencies,.95)),
        p99_seconds=float(np.quantile(latencies,.99)),throughput_queries_per_second=queries/elapsed,
        queries=queries,**totals)

def make_workload(a,x,l,logits,batch):
    payloads=[];cached=[];indices=[]
    for request in range(REQUESTS):
        ix=(np.arange(batch)+request*batch)%len(x);indices.append(ix.tolist())
        payloads.append(json.dumps(dict(histories=[[a.items[int(i)] for i in x[q,:l[q]]] for q in ix])))
        cached.append(np.asarray(logits[ix]))
    workload=dict(batch=batch,request_query_indices=indices,payloads=payloads,
        payload_sha256=[hashlib.sha256(p.encode()).hexdigest() for p in payloads],
        workload_hash=hashlib.sha256(''.join(payloads).encode()).hexdigest(),
        cached_batch_hashes=[array_hash(v) for v in cached],
        query_inputs_hash=array_hash(x),query_lengths_hash=array_hash(l))
    return payloads,cached,workload

def measured_build(a,cloud,mask,folder,maximum,scope):
    owner_check(a.base,cloud,mask);folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    key=f'e15_measured_{scope}_m{maximum}';path=folder/f'm{maximum}_build.json'
    raw=folder/f'm{maximum}_index.npz'
    graph_path=ROOT/'program/cache/graphs'/a.category/f'seed{a.seed}'/(key+'.npy')
    graph_meta=graph_path.with_suffix('.json')
    identity=dict(audit_identity=a.identity,cloud_mask_hash=hashlib.sha256(cloud.tobytes()+mask.tobytes()).hexdigest(),
        maximum=maximum,scope=scope,benchmark_source_sha256=sha256(__file__),graph_key=key)
    if path.exists():
        build=json.loads(path.read_text())
        if build['identity']!=identity or build['graph_sha256']!=sha256(graph_path) or build['cloud_sha256']!=sha256(raw):
            raise ValueError('Actual measured build identity/hash changed')
        graph=a.graph(cloud,mask,key,'E15');return graph,build
    if graph_path.exists() or graph_meta.exists():
        raise ValueError('Interrupted build cached graph lacks measurement receipt; diagnose explicitly')
    reset_peaks();sync();begin=time.perf_counter()
    with ResourceSample() as resource:graph=a.graph(cloud,mask,key,'E15');sync()
    build_seconds=time.perf_counter()-begin;serialize_start=time.perf_counter()
    np.savez_compressed(raw,cloud=cloud,mask=mask)
    cloud_serialization_seconds=time.perf_counter()-serialize_start
    build=dict(identity=identity,build_seconds=build_seconds,cloud_serialization_seconds=cloud_serialization_seconds,
        build_scope='actual fresh native graph construction, CPU->GPU conversion and graph cache write; cloud serialization separate',
        graph_path=str(graph_path),graph_meta_path=str(graph_meta),cloud_path=str(raw),
        graph_bytes=graph_path.stat().st_size,graph_metadata_bytes=graph_meta.stat().st_size,
        serialized_cloud_bytes=raw.stat().st_size,
        serialized_index_bytes=graph_path.stat().st_size+raw.stat().st_size+graph_meta.stat().st_size,
        native_uncompressed_cloud_bytes=cloud.nbytes+mask.nbytes,
        actual_graph_array_bytes=(a.n*a.cfg['edges']*8),valid_coordinates=int(mask.sum()),
        effective_coordinate_count_mean=float(mask[1:].sum(1).mean()),
        graph_sha256=sha256(graph_path),graph_meta_sha256=sha256(graph_meta),cloud_sha256=sha256(raw),resources=resource.summary())
    write_json(path,build);return graph,build

def measure_cell(a,service,logits,x,l,folder,maximum,batch,concurrency,build,runner_hash,scope):
    payloads,cached,workload=make_workload(a,x,l,logits,batch)
    name=f'm{maximum}_batch{batch}_concurrency{concurrency}';path=Path(folder)/(name+'.json')
    identity=dict(audit_identity=a.identity,runner_sha256=runner_hash,benchmark_source_sha256=sha256(__file__),
        maximum=maximum,batch=batch,concurrency=concurrency,workload_hash=workload['workload_hash'],
        windows=WINDOWS,requests_per_window=REQUESTS,scope=scope,build_sha256=sha256(Path(folder)/f'm{maximum}_build.json'))
    if path.exists():
        row=json.loads(path.read_text())
        if row['identity']!=identity:raise ValueError('Measured cell identity changed')
        return row,path
    # Warm-up is fixed, never picked according to latency.
    for i in range(5):service.request(payloads[i],a.seed+i,i);service.offline(cached[i],a.seed+i,i)
    ix=np.array(workload['request_query_indices'][0])[:2]
    consistency,probe=service.encoding_consistency(x[ix],l[ix],cached[0][:2],a.seed)
    probe_path=path.with_name(path.stem+'_probe.npz');np.savez_compressed(probe_path,**probe)
    consistency.update(raw_path=str(probe_path),raw_sha256=sha256(probe_path),
        sampling='first min(2,batch) fixed requests in every cell; all request arithmetic checked separately')
    measurements={};resources={}
    for mode in ('online','offline'):
        reset_peaks()
        with ResourceSample() as resource:
            measurements[mode]=[window(service,payloads,cached,concurrency,a.seed+w*1000,mode) for w in range(WINDOWS)]
        resources[mode]=resource.summary()
    row=dict(identity=identity,build=build,workload=workload,encoding_cache_consistency=consistency,
        online_windows=measurements['online'],offline_cached_logits_windows=measurements['offline'],resources=resources,
        online_scope='in-process concurrent service: JSON parse, raw-ID mapping, sequence encoding, graph retrieval, owner output serialization; no remote network',
        offline_scope='fixed cached token logits input, transfer and graph retrieval; no encoder, JSON parse or output serialization',
        percentile_unit='request batch; batch size separately reported',
        stage_timing='wall time with CUDA synchronize; concurrent stage time includes interference from simultaneous requests, not exclusive kernel time',
        statistics='three complete timing windows; technical requests do not add model training seeds')
    write_json(path,row);return row,path

def hardware():
    return dict(cpu_logical=psutil.cpu_count(),cpu_physical=psutil.cpu_count(logical=False),
        ram_bytes=psutil.virtual_memory().total,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,pid=os.getpid(),updated_utc=utc(),
        benchmark_isolated_by_registry_threads=14,inprocess_service=True,no_network_latency_measured=True)

def fixture():
    """CPU engineering test; actual tensor retrieval, not a paper timing result."""
    from types import SimpleNamespace
    n=40;d=2;k=64;base=np.c_[np.arange(n),np.arange(n)]
    cloud=base[:,None,:];mask=np.ones((n,1),bool);mask[0]=False
    graph=torch.tensor(np.tile(np.arange(1,n),(n,1)),dtype=torch.long)
    items=[str(i) for i in range(n)]
    a=SimpleNamespace(n=n,d=d,k=k,cfg=dict(beams=10,steps=2),model=None,seed=2024,
        items=items,item2id={v:i for i,v in enumerate(items)},base=base)
    def cpu_encode(model,x,l,d,k):
        scores=-np.arange(d*k,dtype=np.float32)[None,:];return torch.tensor(np.repeat(scores,len(x),axis=0))
    service=Service(a,cloud,mask,graph,device='cpu',encoder=cpu_encode)
    x=np.zeros((64,50),np.int64);x[:,0]=np.arange(64)%39+1;l=np.ones(64,np.int64)
    logits=cpu_encode(None,x,l,d,k).numpy()
    payloads,cached,workload=make_workload(a,x,l,logits,1)
    assert len(payloads)==REQUESTS and len(workload['request_query_indices'])==REQUESTS
    check,raw=service.encoding_consistency(x[:1],l[:1],logits[:1],2024)
    assert raw['selected_steps'].shape==(2,1,10)
    for mode in ('online','offline'):
        with ResourceSample('cpu') as resource:
            row=window(service,payloads[:4],cached[:4],2,2024,mode)
        assert len(row['requests'])==4 and row['queries']==4
        assert np.allclose([r['seconds'] for r in row['requests']],row['request_latencies_seconds'])
        assert resource.summary()['process_peak_sampled_rss_bytes']>0
        assert sorted(r['request_id'] for r in row['requests'])==list(range(4))
    return dict(passed=True,cpu_tensor_retrieval_and_order_checks=True,encoding_cache_consistency=check,
        cuda_initialized=torch.cuda.is_initialized(),fixture_is_not_performance_evidence=True)
