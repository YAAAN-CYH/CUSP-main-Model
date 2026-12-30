"""Build training-only PCA representations once, then mask primary CGM in the runner."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import run_cgmacros_multimodal as cg

OUT = ROOT/'output'/'embc_deep'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cgmacros',type=Path,default=cg.tirex.DEFAULT_CGMACROS)
    opts = parser.parse_args()
    archive = opts.cgmacros/cg.ZIP_NAME if opts.cgmacros.is_dir() else opts.cgmacros
    print('Reading',archive,flush=True)
    grids, baseline, _ = cg.load_cgmacros(archive)
    for seed,ref in [(321,'cg60'),(42,'cg60_dev42')]:
        s, features, split, _ = cg.prepare_windows(grids,8,6,seed,single_cgm=True)
        assert features[0]=='glucose' and not any(k.startswith('libre') for k in features)
        folder = ROOT/'output'/'embc_v2'/ref
        cfg = json.loads((folder/'dense.json').read_text())
        aug = json.loads((folder/'augmented.json').read_text())
        assert cfg['split']==aug['split']==split
        assert cfg['scenarios']==aug['scenarios']
        assert len(set(sum(split.values(),[])))==sum(map(len,split.values()))==45
        names = s.metadata.subject_id.to_numpy()
        train = np.flatnonzero(np.isin(names, split['train']))
        profile = cg.baseline_features(baseline,split['train'],sorted(set(names)))
        x = cg.compress_modalities(s,features,profile,train)
        np.testing.assert_array_equal(x[:,:,0],s.windows[:,:,0])
        assert x.shape[1:]==(48,10)
        dest = OUT/str(seed)
        dest.mkdir(parents=True,exist_ok=True)
        s.metadata.to_parquet(dest/'metadata.parquet',index=False)
        np.savez(dest/'compact.npz',windows=x,targets=s.targets)
        config = dict(split=split,seed=seed,reference=ref,features=features,
                      scenarios=cfg['scenarios'],augmentation=aug['augmentation'])
        (dest/'config.json').write_text(json.dumps(config,indent=2))
        print(seed,x.shape,len(train),len(split['test']),flush=True)


if __name__=='__main__':
    main()
