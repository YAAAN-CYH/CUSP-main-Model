"""Build an offline model comparison from aggregate results only."""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
out = HERE / 'results'
scores = pd.read_csv(out / 'scores.csv')
effects = pd.read_csv(out / 'training_effect.csv')
data = scores.merge(effects, how='left', on=['split','scenario','horizon','model'], validate='m:1')
assert len(data) == 2022 and data.groupby(['split','scenario','horizon','training']).ngroups == 168
template = (HERE / 'comparison.html').read_text(encoding='utf-8')
page = template.replace('/*SCORES*/[]', data.to_json(orient='records', double_precision=7))
(out / 'index.html').write_text(page, encoding='utf-8')
print('Report', out / 'index.html')
