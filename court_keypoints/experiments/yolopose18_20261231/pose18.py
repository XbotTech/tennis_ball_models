"""Offline single-output 18-class adapter. Base-point recovery is unchanged."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "inference"))
import court_pose_768x448_infer as det
import numpy as np, ast

def session(model):
    ort=det.ort
    if hasattr(ort,'preload_dlls'):ort.preload_dlls()
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    opts.inter_op_num_threads=1
    sess=ort.InferenceSession(str(model),opts,providers=[('CUDAExecutionProvider',dict(device_id=0,gpu_mem_limit=2147483648,arena_extend_strategy='kSameAsRequested',cudnn_conv_algo_search='HEURISTIC')),'CPUExecutionProvider'])
    sess.disable_fallback()
    assert sess.get_providers()[0]=='CUDAExecutionProvider'
    assert len(sess.get_outputs())==1 and sess.get_outputs()[0].shape==[1,300,9]
    assert sess.get_inputs()[0].shape==[1,3,448,768]
    meta=sess.get_modelmeta().custom_metadata_map
    assert ast.literal_eval(meta['names'])=={i:f'point_{i+1}' for i in range(18)} and ast.literal_eval(meta['kpt_shape'])==[1,3]
    return sess

def decode(out,shape,scale,pad,conf=.25,kpt_conf=.5):
    pred=out[0][0]
    if not np.isfinite(pred).all() or not np.isin(pred[:,5],range(18)).all():
        raise ValueError('Invalid output')
    base=det.decode_points(pred[pred[:,5]<16],shape,scale,pad,0.)
    ds=det.assemble_court(base,kpt_conf,conf,shape)
    if not ds:return ds
    if len(out)==2:
        det.attach_post_tops(ds[0],out[1][0],shape,scale,pad,conf)
        return ds
    post=np.zeros((2,9),np.float32)
    post[:,5]=[16,17]
    seen={(round(p['x'],3),round(p['y'],3)) for p in ds[0]['keypoints']}
    valid=pred[(pred[:,5]>=16)&(pred[:,4]>conf)&(pred[:,8]>=kpt_conf)]
    for row in valid[np.argsort(-valid[:,4])]:
        idx=int(row[5])-16
        x,y=(row[6:8].astype(float)-pad)/scale
        loc=(round(x,3),round(y,3))
        if post[idx,4]==0 and 0<=x<shape[1] and 0<=y<shape[0] and loc not in seen:
            post[idx]=row
            seen.add(loc)
    det.attach_post_tops(ds[0],post,shape,scale,pad,conf)
    for key in ['raw_point_detections','keypoints']:
        for p in ds[0][key]:
            if p['id']>=17:p['source']='trusted_detection'
    return ds
