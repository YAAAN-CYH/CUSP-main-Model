"""Independent checkpoint reload and calibration replay on the primary split."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import json
import numpy as np
import torch
import pandas as pd
from embc2027.deep.train import HERE,load_split,predict
from embc2027.deep.models import build,NAMES,CGM_ONLY
from TEFNmodel.personal_calibration import personal_bias


def main():
    torch.set_num_threads(3)
    _,val,tests,norm=load_split(321)
    for mode,condition in [('dense','dense'),('augmented','gap120')]:
        x,_,a,meta,y=tests[condition]
        for name in NAMES:
            path=HERE/'321'/mode/f'{name}_11'
            cfg=json.loads(path.with_suffix('.json').read_text())
            assert norm==cfg['norm']
            table=pd.read_parquet(path.with_suffix('.parquet'))
            sub=table[table.scenario==condition].reset_index(drop=True)
            net=build(name,13)
            net.load_state_dict(torch.load(path.with_suffix('.pt'),map_location='cpu',weights_only=True))
            net.eval()
            pred=predict(net,torch.tensor(x)).numpy().astype(float)*25+a[:,None]
            if name in CGM_ONLY:
                assert all(not c['same_meal_context'] for c in cfg['calibration'].values())
            for i,h in enumerate((15,30,60)):
                np.testing.assert_allclose(pred[:,i],sub[f'raw_{h}'],atol=.25,rtol=0)
                raw=sub[f'raw_{h}'].to_numpy()
                corrected=raw
                if h>15:
                    params=cfg['calibration'][str(h)]
                    bias,_=personal_bias(meta,y[:,i],raw,h,params['lookback_hours'],params['same_meal_context'])
                    corrected=raw+params['strength']*bias
                np.testing.assert_allclose(corrected,sub[f'pred_{h}'],rtol=0,atol=1e-8)
            print(mode,name,'max |CPU - GPU|',round(float(abs(pred-sub[['raw_15','raw_30','raw_60']].values).max()),5))


if __name__=='__main__':
    main()
