"""Differentiable E13 mechanisms; no file mutation or GPU initialization on import."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F


class Selector(nn.Module):
    """Train-only learned convex coordinate selection, with 97 parameters."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(4,16),nn.GELU(),nn.Linear(16,1))

    def forward(self,scores,mask):
        valid=mask.bool();counts=valid.sum(-1);empty=counts==0
        safe=valid.clone();safe[...,0]|=empty
        clean=scores.masked_fill(~valid,0.)
        features=torch.stack((clean,clean-clean[...,:1],
            counts.clamp(min=1).float().log().unsqueeze(-1).expand_as(clean),
            (torch.arange(scores.shape[-1],device=scores.device)>0).float().expand_as(clean)),dim=-1)
        weights=self.net(features).squeeze(-1).masked_fill(~safe,-float('inf')).softmax(-1)
        return (weights*clean).sum(-1).masked_fill(empty,-float('inf'))


class LearnablePQ(nn.Module):
    """Real content encoder + product-VQ codebooks + reconstruction decoder.

    ST forward assignments are hard nearest-centroid onehots. Their soft-distance
    derivative sends recommendation gradients into both encoder and centroids.
    Metadata normalization, centroid initialization and all fitting use train
    eligible items; held-out behavior never enters them.
    """
    def __init__(self,input_dim,digits,subspace=16,temperature=.2,code_size=256):
        super().__init__()
        self.input_dim=input_dim;self.digits=digits;self.subspace=subspace
        self.code_size=code_size;self.temperature=temperature
        self.encoder=nn.Linear(input_dim,digits*subspace)
        self.codebooks=nn.Parameter(torch.empty(digits,code_size,subspace))
        self.decoder=nn.Linear(digits*subspace,input_dim)
        nn.init.normal_(self.encoder.weight,std=input_dim**-.5)
        nn.init.zeros_(self.encoder.bias)
        nn.init.normal_(self.codebooks,std=.02)
        nn.init.zeros_(self.decoder.bias)
        with torch.no_grad():self.decoder.weight.copy_(self.encoder.weight.T)

    @torch.no_grad()
    def initialize(self,features,base,eligible,seed,batch=256):
        sums=torch.zeros_like(self.codebooks);counts=torch.zeros(self.digits,self.code_size,device=features.device)
        for start in range(0,len(eligible),batch):
            ids=eligible[start:start+batch];z=self.encoder(features[ids]).view(-1,self.digits,self.subspace)
            for digit in range(self.digits):
                sums[digit].index_add_(0,base[ids,digit],z[:,digit])
                counts[digit].index_add_(0,base[ids,digit],torch.ones(len(ids),device=features.device))
        gen=torch.Generator(device=features.device).manual_seed(seed)
        for digit in range(self.digits):
            choices=eligible[torch.randint(len(eligible),(self.code_size,),generator=gen,device=features.device)]
            fallback=self.encoder(features[choices]).view(-1,self.digits,self.subspace)[:,digit]
            self.codebooks[digit].copy_(torch.where((counts[digit]>0)[:,None],
                sums[digit]/counts[digit].clamp(min=1)[:,None],fallback))
        return dict(train_initialized_code_counts=counts.cpu().tolist(),
                    rule='train-only means in each original canonical digit bucket; unused buckets use seeded train content')

    def forward(self,features,return_aux=True):
        z=self.encoder(features).view(-1,self.digits,self.subspace)
        dist=(z.square().sum(-1,keepdim=True)+self.codebooks.square().sum(-1)[None]
              -2*torch.einsum('uds,dks->udk',z,self.codebooks))
        probs=(-dist/self.temperature).softmax(-1)
        hard=F.one_hot(dist.argmin(-1),self.code_size).to(probs.dtype)
        assignment=hard+probs-probs.detach()
        if not return_aux:return assignment,None
        chosen=torch.einsum('udk,dks->uds',hard,self.codebooks)
        quantized=z+(chosen-z).detach()
        reconstruction=F.mse_loss(self.decoder(quantized.flatten(1)),features)
        book=F.mse_loss(chosen,z.detach());commit=F.mse_loss(z,chosen.detach())
        return assignment,dict(reconstruction=reconstruction,codebook=book,commitment=commit)

    @torch.no_grad()
    def hard_codes(self,features,batch=256):
        outputs=[]
        for start in range(0,len(features),batch):
            p,_=self(features[start:start+batch],False);outputs.append(p.argmax(-1))
        return torch.cat(outputs)


class JointModel(nn.Module):
    def __init__(self,rpg,base,donor,mask,features=None,eligible=None,quantizer=None):
        super().__init__();self.rpg=rpg;self.selector=Selector();self.quantizer=quantizer
        # Buffer-free data references: checkpoints only contain actual trainable model.
        self.base=base;self.donor=donor;self.mask=mask;self.features=features;self.eligible=eligible
        self.digits=base.shape[1];self.code_size=256

    def token_logits(self,input_embedding,attention,lens):
        hidden=self.rpg.gpt2(inputs_embeds=input_embedding,attention_mask=attention.long()).last_hidden_state
        state=hidden[torch.arange(len(lens),device=lens.device),lens-1]
        table=F.normalize(self.rpg.gpt2.wte.weight[1:-1],dim=-1).view(self.digits,self.code_size,-1)
        return torch.stack([F.log_softmax(F.normalize(self.rpg.pred_heads[d](state),dim=-1)@table[d].T/self.rpg.temperature,dim=-1)
                            for d in range(self.digits)],dim=1)

    def loss(self,inputs,lens,candidates,auxiliary=True):
        attention=inputs!=0;b=len(inputs); donor=self.donor[candidates]
        ids=torch.unique(torch.cat((inputs.flatten(),candidates.flatten(),donor.flatten())))
        # Unique order permits small differentiable code tensors rather than full catalog soft assignments.
        inverse=torch.searchsorted(ids,inputs);ci=torch.searchsorted(ids,candidates);di=torch.searchsorted(ids,donor)
        if self.quantizer is None:
            offsets=torch.arange(self.digits,device=inputs.device)*256+1
            embs=self.rpg.gpt2.wte(self.base[inputs]+offsets).mean(-2)
            embs=embs*attention[...,None]
            logits=self.token_logits(embs,attention,lens)
            codes=self.base[candidates]
            base_score=logits.gather(2,codes.transpose(1,2)).mean(1)
            old_last=logits[:,-1].gather(1,codes[:,:,-1])
            new_last=logits[:,-1].gather(1,self.base[donor,-1])
            alternate=base_score+(new_last-old_last)/self.digits
            true_codes=codes[:,0]
            token_loss=-logits.gather(2,true_codes[:,:,None]).mean()
            aux=dict(reconstruction=logits.new_zeros(()),codebook=logits.new_zeros(()),commitment=logits.new_zeros(()))
        else:
            codes,_=self.quantizer(self.features[ids],False)
            table=self.rpg.gpt2.wte.weight[1:-1].view(self.digits,self.code_size,-1)
            item_emb=torch.einsum('udk,dkh->uh',codes,table)/self.digits
            embs=item_emb[inverse]*attention[...,None]
            logits=self.token_logits(embs,attention,lens)
            cp=codes[ci];dp=codes[di]
            base_score=(cp*logits[:,None]).sum((-1,-2))/self.digits
            alternate=base_score+((dp[:,:,-1]-cp[:,:,-1])*logits[:,None,-1]).sum(-1)/self.digits
            token_loss=-(cp[:,0]*logits).sum(-1).mean()
            eligible_ids=ids[(ids>0)&self.eligible[ids]]
            if auxiliary and len(eligible_ids):_,aux=self.quantizer(self.features[eligible_ids],True)
            else:aux=dict(reconstruction=logits.new_zeros(()),codebook=logits.new_zeros(()),commitment=logits.new_zeros(()))
        scores=torch.stack((base_score,alternate),dim=-1)
        pooled=self.selector(scores,self.mask[candidates])
        item_loss=F.cross_entropy(pooled,torch.zeros(b,dtype=torch.long,device=inputs.device))
        total=item_loss+token_loss+aux['reconstruction']+.1*(aux['codebook']+.25*aux['commitment'])
        return total,dict(candidate_ce=item_loss,canonical_token_ce=token_loss,**aux)

    def hard_query_logits(self,inputs,lens,base):
        offset=torch.arange(self.digits,device=inputs.device)*256+1
        attention=inputs!=0
        embs=self.rpg.gpt2.wte(base[inputs]+offset).mean(-2)*attention[...,None]
        return self.token_logits(embs,attention,lens)
