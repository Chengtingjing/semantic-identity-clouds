"""Independent GPU cache preparation while E02 evaluates Beauty; no model training."""
import argparse
import torch
from common import CATEGORIES,SEEDS
from rpg_audit import FrozenRPG

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,default=2024)
    p.add_argument('--category',action='append',choices=list(CATEGORIES));args=p.parse_args()
    torch.set_num_threads(1)
    for category in args.category or ['Toys_and_Games','Sports_and_Outdoors','CDs_and_Vinyl']:
        model=FrozenRPG(category,args.seed)
        for split in ('val','test'):model.cache_logits(split,'CACHE_PREPARATION',batch=96)
        del model;torch.cuda.empty_cache()
