"""Joint 15/30/60-minute baselines, with validation-only selection and fixed test replay."""
from pathlib import Path
import sys
import argparse
import json
import time
import random
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from embc2027.deep.models import build,NAMES,CGM_ONLY
from run_cusp_fusion import Samples,apply_cgm_missingness,subject_weights
from TEFNmodel.personal_calibration import select_calibration,personal_bias

HERE=ROOT/'output'/'embc_deep'
LEADS=(15,30,60)
SCALE=25.


def features(s, mean, std, fallback):
    """Normalized context, primary observation mask, local change and last observed level."""
    x = s.windows
    obs = np.isfinite(x[:,:,0])
    anchor = np.where(np.isfinite(s.anchors),s.anchors,fallback).astype('f')
    level = np.broadcast_to((anchor[:,None]-mean[0])/std[0],obs.shape)
    relative = np.where(obs,(x[:,:,0]-anchor[:,None])/SCALE,0.)
    y = s.targets[:,[2,5,11],0]
    extra = np.stack([obs,relative,level],axis=-1).astype('f')
    values = np.concatenate([np.nan_to_num((x-mean)/std),extra],axis=2)
    return values.astype('f'), (y-anchor[:,None])/SCALE, anchor


def load_split(seed):
    folder = HERE/str(seed)
    meta = pd.read_parquet(folder/'metadata.parquet')
    with np.load(folder/'compact.npz') as z:
        x,y=z['windows'],z['targets']
    cfg=json.loads((folder/'config.json').read_text())
    idx = {p: np.flatnonzero(meta.subject_id.isin(ids)) for p,ids in cfg['split'].items()}
    train=x[idx['train']]
    mean=np.nanmean(train,axis=(0,1),dtype=float).astype('f')
    std=np.nanstd(train,axis=(0,1),dtype=float).astype('f')
    std[std<1.e-5]=1.
    fallback=float(np.average(y[idx['train'],-1,0],weights=subject_weights(meta.subject_id.to_numpy()[idx['train']])))
    def encode(role, spec):
        i=idx[role]
        base = Samples(meta.iloc[i].reset_index(drop=True),x[i],y[i],x[i,-1,0])
        masked = apply_cgm_missingness(base,*spec)
        a,b,c=features(masked,mean,std,fallback)
        return a,b,c,masked.metadata,y[i][:,[2,5,11],0].astype(float)
    dense=cfg['scenarios']['dense']
    train_x,train_y=encode('train',dense)[:2]
    mixed=[(train_x,train_y)]+[encode('train',spec)[:2] for spec in cfg['augmentation']]
    val=encode('validation',dense)
    tests={k:encode('test',spec) for k,spec in cfg['scenarios'].items()}
    ref=pd.read_parquet(ROOT/'output'/'embc_v2'/cfg['reference']/'dense.parquet')
    for k,(_,_,_,m,t) in tests.items():
        old=ref[ref.condition==k].reset_index(drop=True)
        pd.testing.assert_frame_equal(old[m.columns],m,check_dtype=False)
        np.testing.assert_array_equal(old.actual,t[:,-1])
    norm=dict(mean=mean.tolist(),std=std.tolist(),fallback=fallback)
    return {'dense':(train_x,train_y),'augmented':tuple(np.concatenate(group) for group in zip(*mixed))},val,tests,norm


def predict(net,x,bs=768):
    with torch.no_grad():
        return torch.cat([net(part) for part in x.split(bs)])


def fit(name,init,train,val,epochs):
    random.seed(init)
    torch.manual_seed(init)
    tx,ty=train
    vx,vy,vw=val
    net=build(name,tx.shape[-1]).to(tx.device)
    opt=torch.optim.AdamW(net.parameters(),lr=.001 if name!='DLinear' else .0006,weight_decay=.001)
    best=float('inf')
    best_epoch=0
    history=[]
    for epoch in range(1,epochs+1):
        net.train()
        for i in torch.randperm(len(tx),device=tx.device).split(512 if len(tx)<10000 else 1536):
            opt.zero_grad(set_to_none=True)
            loss=(net(tx[i])-ty[i]).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        net.eval()
        err = predict(net,vx)-vy
        score = (err.square()*vw[:,None]).sum(0).sqrt()*SCALE
        history.append(score.tolist())
        metric=history[-1][-1]
        if not np.isfinite(metric):
            raise RuntimeError('nonfinite validation score')
        if metric<best:
            best,best_epoch=metric,epoch
            state={k:v.detach().clone() for k,v in net.state_dict().items()}
        if epoch-best_epoch>=5:
            break
    net.load_state_dict(state)
    net.eval()
    return net,dict(epochs=history,best_epoch=best_epoch,validation_60=best,
                    n_parameters=sum(p.numel() for p in net.parameters()))


def forecast(net,val,tests,inputs,cgm_only=False):
    v=val[2][:,None]+SCALE*predict(net,inputs[0]).cpu().numpy().astype(float)
    valmeta=val[3].assign(minutes_since_meal=np.nan) if cgm_only else val[3]
    settings={h:select_calibration(valmeta,val[4][:,i],v[:,i],h)
              for i,h in enumerate(LEADS) if h>15}
    pred=predict(net,inputs[1]).cpu().numpy().astype(float)
    outputs=[]
    start=0
    for label,(_,_,anchor,meta,truth) in tests.items():
        stop=start+len(meta)
        forecasts=anchor[:,None]+SCALE*pred[start:stop]
        start=stop
        if cgm_only:
            meta=meta.assign(minutes_since_meal=np.nan)
        out=meta[['subject_id','forecast_time']].copy()
        out['scenario']=label
        for i,h in enumerate(LEADS):
            raw=forecasts[:,i]
            corrected=raw
            if h in settings:
                cfg=settings[h]
                bias,_=personal_bias(meta,truth[:,i],raw,h,cfg['lookback_hours'],cfg['same_meal_context'])
                corrected=raw+cfg['strength']*bias
            out[f'actual_{h}']=truth[:,i]
            out[f'raw_{h}']=raw
            out[f'pred_{h}']=corrected
        outputs.append(out)
    assert start==len(pred)
    table=pd.concat(outputs,ignore_index=True)
    if not np.isfinite(table.select_dtypes('number')).all().all():
        raise ValueError('Forecasts not finite')
    return table,settings


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--splits',type=int,nargs='+',default=[321,42])
    p.add_argument('--inits',type=int,nargs='+',default=[11,29,47])
    p.add_argument('--models',nargs='+',choices=NAMES,default=NAMES)
    p.add_argument('--training',nargs='+',choices=['dense','augmented'],default=['dense','augmented'])
    p.add_argument('--epochs',type=int,default=24)
    p.add_argument('--device',default='cuda')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.set_float32_matmul_precision('high')
    print(torch.__version__,args.device,flush=True)
    for split in args.splits:
        training,val,tests,norm=load_split(split)
        def tensor(x):
            return torch.as_tensor(x,dtype=torch.float32,device=args.device)
        vw=subject_weights(val[3].subject_id.to_numpy())
        validation=(tensor(val[0]),tensor(val[1]),tensor(vw/vw.sum()))
        inputs=(validation[0],tensor(np.concatenate([d[0] for d in tests.values()])))
        for mode in args.training:
            train=tuple(map(tensor,training[mode]))
            folder=HERE/str(split)/mode
            folder.mkdir(parents=True,exist_ok=True)
            print(split,mode,train[0].shape,inputs[1].shape,flush=True)
            for init in args.inits:
                for name in args.models:
                    base=folder/f'{name}_{init}'
                    if args.resume and all(base.with_suffix(e).exists() for e in ('.json','.pt','.parquet')):
                        continue
                    start=time.perf_counter()
                    net,report=fit(name,init,train,validation,args.epochs)
                    pred,cfg=forecast(net,val,tests,inputs,name in CGM_ONLY)
                    report.update(model=name,init=init,split=split,training=mode,calibration=cfg,
                                  norm=norm,torch=torch.__version__,device=args.device,limit=args.epochs,
                                  seconds=time.perf_counter()-start)
                    pred.to_parquet(base.with_suffix('.parquet'),index=False)
                    torch.save(net.state_dict(),base.with_suffix('.pt'))
                    base.with_suffix('.json').write_text(json.dumps(report,indent=2))
                    print(split,mode,init,name,report['best_epoch'],round(report['validation_60'],3),
                          round(report['seconds'],2),'s',flush=True)


if __name__=='__main__':
    main()
