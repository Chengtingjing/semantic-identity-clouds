"""Exact streaming max-valid-pair graph for per-item different edit positions."""
import hashlib,json
import numpy as np
import torch
from common import ROOT,write_json,progress

def graph(audit,cloud,mask,key,experiment):
    changed=np.flatnonzero(np.any(cloud!=audit.base[:,None,:],axis=(0,1)))
    if len(changed)<=1:return audit.graph(cloud,mask,key,experiment)
    folder=ROOT/'program/cache/graphs'/audit.category/f'seed{audit.seed}'
    folder.mkdir(parents=True,exist_ok=True);path=folder/f'{key}.npy';meta=folder/f'{key}.json'
    identity={'cloud_sha256':hashlib.sha256(cloud.tobytes()+mask.tobytes()).hexdigest(),
        'checkpoint_sha256':audit.identity['checkpoint_sha256'],'edges':audit.cfg['edges'],
        'reduction':'exact max over valid pairs','algorithm':'general streaming pair sum'}
    if path.exists() and meta.exists():
        if json.loads(meta.read_text())!=identity:raise ValueError('Graph identity mismatch')
        return torch.as_tensor(np.load(path),device='cuda')
    codes=torch.as_tensor(cloud,device='cuda');valid=torch.as_tensor(mask,device='cuda');m=cloud.shape[1]
    result=np.zeros((audit.n,audit.cfg['edges']),np.int64);bi=128;bj=1024
    with torch.inference_mode():
        for a in range(1,audit.n,bi):
            b=min(a+bi,audit.n);bs=torch.full((b-a,audit.cfg['edges']),-float('inf'),device='cuda')
            ids=torch.zeros((b-a,audit.cfg['edges']),dtype=torch.long,device='cuda')
            for c in range(1,audit.n,bj):
                d=min(c+bj,audit.n);scores=torch.zeros((b-a,m,d-c,m),device='cuda')
                for k in range(audit.d):scores+=audit.sims[k][codes[a:b,:,None,None,k],codes[None,None,c:d,:,k]]
                pair=valid[a:b,:,None,None]&valid[None,None,c:d,:]
                scores=(scores/audit.d).masked_fill(~pair,-float('inf')).amax((1,3))
                comb=torch.cat((bs,scores),1);inds=torch.cat((ids,torch.arange(c,d,device='cuda').expand(b-a,-1)),1)
                bs,ix=comb.topk(audit.cfg['edges'],dim=1);ids=inds.gather(1,ix)
            result[a:b]=ids.cpu().numpy()
            if (a-1)//bi%10==0 or b==audit.n:
                print(f'GENERAL GRAPH {key} {b-1}/{audit.n-1}',flush=True)
                progress(experiment,'graph_build',b-1,audit.n-1,category=audit.category,graph=key)
    np.save(path,result);write_json(meta,identity);return torch.as_tensor(result,device='cuda')
