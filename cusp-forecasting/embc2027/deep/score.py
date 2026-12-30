"""Score single-network runs, averaging scores across initializations (no ensemble)."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from embc2027.deep.models import NAMES

DATA=ROOT/'output'/'embc_deep'
V2=ROOT/'output'/'embc_v2'
OUT=Path(__file__).resolve().parent/'results'
SEEDS=(11,29,47)
KEY=['scenario','subject_id','forecast_time']


def aggregate(errors,groups):
    mse=np.stack([np.square(errors[:,i]).mean(1) for i in groups],axis=1)
    mae=np.stack([np.abs(errors[:,i]).mean(1) for i in groups],axis=1)
    return mse,np.sqrt(mse.mean(axis=1)),mae.mean(axis=1)


def paired(mse,base,draws):
    def boot(m):
        return np.sqrt(m[:,draws].mean(2)).mean(0)
    delta=np.sqrt(mse.mean(1)).mean()-np.sqrt(base.mean(1)).mean()
    lo,hi=np.quantile(boot(mse)-boot(base),[.025,.975])
    return delta,lo,hi


def main():
    OUT.mkdir(exist_ok=True)
    rows, runs, training, changes = [],[],[],[]
    seen=set()
    past={}
    full=pd.read_csv(V2/'cg_full/single_gap0/test_predictions.csv',parse_dates=['forecast_time','target_time'])
    for seed in (321,42):
        folder=DATA/str(seed)
        config=json.loads((folder/'config.json').read_text())
        people=sorted(config['split']['test'])
        assert len(people)==7 and seen.isdisjoint(people)
        seen.update(people)
        for mode in ('dense','augmented'):
            ref=pd.read_parquet(V2/config['reference']/(mode+'.parquet')).rename(columns={'condition':'scenario'})
            ref=ref.sort_values(KEY).reset_index(drop=True)
            assert (ref.target_time==ref.forecast_time+pd.Timedelta(minutes=60)).all()
            assert not ref.duplicated(KEY).any() and set(ref.scenario)==set(config['scenarios'])
            if seed==321 and mode=='dense':
                controls={}
                for h,df in full.groupby('horizon_min'):
                    f=df.sort_values(KEY[1:]).reset_index(drop=True)
                    assert (f.forecast_time+pd.Timedelta(minutes=h)==f.target_time).all()
                    pd.testing.assert_frame_equal(f[KEY[1:]],ref.loc[ref.scenario=='dense',KEY[1:]].reset_index(drop=True),
                                                  check_dtype=False)
                    controls[h]=f
            true=None
            predictions={}
            for name in NAMES:
                raw,post=[],[]
                for init in SEEDS:
                    base=folder/mode/f'{name}_{init}'
                    report=json.loads(base.with_suffix('.json').read_text())
                    assert (report['init'],report['split'],report['model'],report['training'])==(init,seed,name,mode)
                    assert report['best_epoch']==np.argmin(np.array(report['epochs'])[:,-1])+1
                    assert base.with_suffix('.pt').is_file()
                    training.append({k:report[k] for k in ('split','training','model','init','best_epoch',
                                                         'n_parameters','validation_60','seconds')})
                    table=pd.read_parquet(base.with_suffix('.parquet')).sort_values(KEY).reset_index(drop=True)
                    pd.testing.assert_frame_equal(table[KEY],ref[KEY],check_dtype=False)
                    arr=lambda tag:table[[f'{tag}_{h}' for h in (15,30,60)]].to_numpy()
                    if true is None:
                        true=arr('actual')
                        np.testing.assert_array_equal(true[:,-1],ref.actual)
                    np.testing.assert_array_equal(arr('actual'),true)
                    raw.append(arr('raw'))
                    post.append(arr('pred'))
                    assert np.isfinite(post[-1]).all() and np.isfinite(raw[-1]).all()
                    np.testing.assert_array_equal(raw[-1][:,0],post[-1][:,0])
                predictions[name]=(np.stack(raw),np.stack(post))
            for cond,part in ref.groupby('scenario'):
                ix=part.index.to_numpy()
                ids=part.subject_id.to_numpy()
                assert set(ids)==set(people)
                groups=[np.flatnonzero(ids==s) for s in people]
                draws=np.random.default_rng(42).integers(7,size=(5000,7))
                for j,h in enumerate((15,30,60)):
                    truth=true[ix,j]
                    key=dict(split=seed,training=mode,scenario=cond,horizon=h,people=7,windows=len(ix))
                    streams={}
                    if h==60:
                        for tag,col in [('CUSP','ensemble'),('CatBoost','catboost')]:
                            streams[tag]=(part[col+'_raw'].to_numpy()[None,:],part[col].to_numpy()[None,:])
                        x=part.persistence_or_train_mean.to_numpy()[None,:]
                        streams['Persistence*']=(x,x)
                    elif seed==321 and mode=='dense' and cond=='dense':
                        f=controls[h]
                        np.testing.assert_allclose(truth,f.actual_mg_dl)
                        for tag,a,b in [('CUSP','uncalibrated_mg_dl','forecast_mg_dl'),
                                        ('CatBoost','catboost_mg_dl','catboost_calibrated_mg_dl')]:
                            streams[tag]=(f[a].to_numpy()[None,:],f[b].to_numpy()[None,:])
                        x=part.persistence_or_train_mean.to_numpy()[None,:]
                        streams['Persistence*']=(x,x)
                    for tag,(raw,post) in predictions.items():
                        streams[tag]=(raw[:,ix,j],post[:,ix,j])
                    cache={}
                    for name,(raw,post) in streams.items():
                        _,raw_score,_=aggregate(raw-truth,groups)
                        mse,rmse,mae=aggregate(post-truth,groups)
                        cache[name]=mse
                        k=dict(**key,model=name)
                        r=dict(**k,raw_rmse=raw_score.mean(),rmse=rmse.mean(),mae=mae.mean(),
                               init_sd=rmse.std(ddof=1) if len(rmse)>1 else np.nan)
                        for tag in ('CUSP','CatBoost'):
                            if tag in cache and name not in ('CUSP','CatBoost','Persistence*'):
                                diff,lo,hi=paired(mse,cache[tag],draws)
                                r.update({f'{tag}_delta':diff,f'{tag}_lo':lo,f'{tag}_hi':hi})
                        rows.append(r)
                        if name in NAMES:
                            for i,init in enumerate(SEEDS):
                                runs.append(dict(**k,init=init,rmse=rmse[i],raw_rmse=raw_score[i],mae=mae[i]))
                        item=(seed,cond,h,name)
                        if mode=='dense':
                            past[item]=mse
                        elif item in past:
                            diff,lo,hi=paired(mse,past[item],draws)
                            changes.append(dict(split=seed,scenario=cond,horizon=h,model=name,
                                                augmented_minus_dense=diff,lower=lo,upper=hi))
    frame=pd.DataFrame(rows)
    for stem,table in [('scores',frame),('per_init',pd.DataFrame(runs)),('training',pd.DataFrame(training)),
                       ('training_effect',pd.DataFrame(changes))]:
        table.to_csv(OUT/(stem+'.csv'),index=False,float_format='%.7f')
    print(len(training),'fits;',len(runs),'model/initialization/condition/horizon scores')
    for seed in (321,42):
        data=frame.query("split==@seed and horizon==60 and scenario in ('dense','gap30','gap60','gap120','gap240')")
        print(seed,data.pivot(index='model',columns=['training','scenario'],values='rmse').round(2).to_string())


if __name__=='__main__':
    main()
