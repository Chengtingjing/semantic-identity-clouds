"""One substantive equivalence check before the new cached scorer is used."""
import numpy as np
import torch
import torch.nn.functional as F
from common import ROOT,write_json,utc
from rpg_audit import FrozenRPG,validate_padding

torch.set_num_threads(10);torch.backends.cuda.matmul.allow_tf32=False
audit=FrozenRPG('Beauty',2024);validate_padding()
users,targets,inputs,lens=audit.queries('test')
ii=torch.as_tensor(inputs[:4],device='cuda');ll=torch.as_tensor(lens[:4],device='cuda')
batch=dict(input_ids=ii,seq_lens=ll,attention_mask=(ii!=0).long())
with torch.inference_mode():
    old=audit.model.forward(batch,return_loss=False).final_states
    old=old[torch.arange(4,device='cuda'),ll-1]
    x=audit.model.gpt2(inputs_embeds=audit.model.gpt2.wte(audit.model.item_id2tokens[ii]).mean(-2),attention_mask=batch['attention_mask']).last_hidden_state
    x=x[torch.arange(4,device='cuda'),ll-1]
    new=torch.stack([audit.model.pred_heads[k](x) for k in range(audit.d)],dim=1)
    error=float((old-new).abs().max().item())
    assert torch.allclose(old,new,atol=2e-5,rtol=1e-5),(error,'Frozen scorer changes')
    # Exact factorization of max over masks for a one-position edit.
    rng=np.random.default_rng(2024);base=torch.as_tensor(audit.base[1:14],device='cuda')
    cloud=base[:,None,:].repeat(1,3,1);cloud[:,1,-1]=(cloud[:,1,-1]+1)%256
    cloud[:,2,-1]=(cloud[:,2,-1]+2)%256
    mask=torch.as_tensor(rng.random((13,3))>.3,device='cuda');mask[:,0]=True
    direct=torch.zeros((13,3,13,3),device='cuda')
    for k in range(audit.d):direct+=audit.sims[k][cloud[:,:,None,None,k],cloud[None,None,:,:,k]]
    direct=(direct/audit.d).masked_fill(~(mask[:,:,None,None]&mask[None,None,:,:]),-float('inf')).amax((1,3))
    factor=torch.zeros((13,13),device='cuda')
    for k in range(audit.d-1):factor+=audit.sims[k][base[:,None,k],base[None,:,k]]
    pair=audit.sims[-1][cloud[:,:,None,None,-1],cloud[None,None,:,:,-1]]
    pair=pair.masked_fill(~(mask[:,:,None,None]&mask[None,None,:,:]),-float('inf')).amax((1,3))
    factor=(factor+pair)/audit.d;graph_error=float((factor-direct).abs().max().item())
    assert torch.allclose(factor,direct,atol=2e-6,rtol=1e-5),graph_error
out=dict(passed=True,scorer_max_error=error,graph_factorization_max_error=graph_error,
         padding_invariance=True,identity=audit.identity,completed_utc=utc(),
         scope='Implementation equivalence checks only; not a performance experiment')
write_json(ROOT/'results/preflight/core_verification.json',out);print(out)
