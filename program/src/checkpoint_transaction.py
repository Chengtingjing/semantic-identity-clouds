"""One atomic resumable epoch contains the selected model as well as latest state.

The derived best.pth can always be reconstructed after an interrupted publication.
No epoch is accepted from a best file that is ahead of or behind the latest record.
"""
import hashlib,json
from pathlib import Path
import torch

def state_hash(model_state):
    digest=hashlib.sha256()
    for name,value in sorted(model_state.items()):
        x=value.detach().cpu().contiguous()
        digest.update(json.dumps([name,str(x.dtype),list(x.shape)]).encode())
        digest.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()

def select_snapshot(model,epoch,metric,identity):
    weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    return dict(model=weights,epoch=epoch,metric=float(metric),identity=identity,
                model_state_sha256=state_hash(weights),transaction_version=1)

def atomic_save(value,path):
    path=Path(path);tmp=path.with_name(path.name+'.partial')
    torch.save(value,tmp);tmp.replace(path)

def verify_selected(state,key,mode):
    selected=state.get('selected_best')
    if not selected or selected.get('transaction_version')!=1:
        raise ValueError('Checkpoint lacks coherent selected-model transaction')
    if state_hash(selected['model'])!=selected['model_state_sha256']:
        raise ValueError('Embedded selected-model hash mismatch')
    history=state['history']
    pick=(min if mode=='min' else max)(range(len(history)),key=lambda i:history[i][key])
    if selected['epoch']!=history[pick]['epoch']-1 or selected['metric']!=history[pick][key]:
        raise ValueError('Selected model is not the earliest strict validation optimum')
    return selected

def commit_epoch(state,latest,best,key,mode):
    selected=verify_selected(state,key,mode)
    # Atomic latest is the single commit point, including the immutable best copy.
    atomic_save(state,latest)
    atomic_save(selected,best)

def recover_selected(state,best,key,mode):
    selected=verify_selected(state,key,mode)
    atomic_save(selected,best)
    return selected
