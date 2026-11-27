# CUSP glucose forecasting

CUSP compares glucose forecasts from XGBoost, TEFN, Ridge and CatBoost using participant-held-out evaluation on [BIG IDEAs Lab 1.1.3](https://physionet.org/content/big-ideas-glycemic-wearable/1.1.3/). The models can forecast 15, 30 or 60 minutes ahead. The same evaluation runner covers dense CGM and simulated schedules with four, two, one or zero recent readings.

## Run the extended experiment

Install the tabular dependencies and put the extracted dataset path in `--data`. The path should contain participant folders `001` through `016` and `Demographics.csv`. TEFN and fusion also require `pypots==1.5` and a compatible PyTorch installation.

```sh
python -m pip install -r requirements.txt
python XGBOOSTmodel/glucose_prediction.py --data /path/to/big-ideas --feature-set extended --cgm-mode g2_a15 --horizon-min 30 --paired-density --compare-models --output-model catboost
```

Add `--fold 001` for a single-fold check. The first extended run streams the high-frequency CSV files and caches five-minute summaries under `output/cusp_grid_cache`. Repeated runs share this cache.

The extended inputs include CGM when visible, heart rate, EDA, temperature, three-axis accelerometry, blood volume pulse, interbeat intervals, meal nutrients and study-reported gender. `--baseline-hba1c` is available for settings where the lab result was already known at forecast issuance. The no-CGM condition uses a training-participant mean as its comparison baseline.

Use `--intervals` to reserve separate calibration participants, or `--fusion` to train the two-model fusion. `--paired-density` matches the same eligible forecast origins across all CGM schedules, including the no-CGM condition. The masks applied to those windows determine which glucose observations reach the model.

See [the experiment guide](CUSP_FUSION.md) and [aggregate metrics](reports/density_ablation_metrics.csv) for the five matched density comparisons. Obtain the dataset directly from PhysioNet under its published access terms.
