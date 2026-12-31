"""Read the raw residual at the current frame only for adjacent pairs in the actual window."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
import torch
from .tracknet import input_indices

@lru_cache(4)
def _index(folder):
    return json.loads((Path(folder)/'index.json').read_bytes())

@lru_cache(64)
def _load(folder, root):
    index=_index(folder)
    if root not in index:
        original=json.loads((Path(folder)/"aliases.json").read_bytes())[root]
        if not (Path(original)/"frames").samefile(Path(root)/"frames"):
            raise ValueError(f"Different underlying RGB for {root}")
        root=original
    idx=index[root]
    meta=json.loads((Path(folder)/f'{idx}.json').read_bytes())
    arr=np.load(Path(folder)/f'{idx}.npy',mmap_mode='r')
    if meta['root']!=root or arr.shape!=(len(meta['ids']),360,640):
        raise ValueError(f"Residual cache mismatch {root}")
    return {f:j for j,f in enumerate(meta['ids'])},arr

def attach(x,clip,indices,folder,flip=False):
    paths=[Path(clip['frames'][j]) for j in indices]
    root=str(paths[0].absolute().parents[1])
    ids=[int(''.join(v for v in p.stem if v.isdigit())) for p in paths]
    rows,arr=_load(folder,root)
    if len(ids)!=5 or x.shape[0]!=15:
        raise ValueError("Only the 5/5 pipeline supports high resolution residuals")
    result=torch.empty((19,*x.shape[1:]),dtype=x.dtype)
    result[:15].copy_(x)
    for k,(a,b) in enumerate(zip(ids,ids[1:])):
        if b!=a+1:
            result[15+k].zero_()
        else:
            dst=result[15+k].numpy()
            np.multiply(arr[rows[b],:,::-1] if flip else arr[rows[b]],1/255.,out=dst)
    return result

def attach_eval(x,ds,clip,center):
    ids=input_indices(clip,center+ds.start,ds.seq_len,ds.input_context)
    return attach(x,clip,ids,ds.residual_cache)
