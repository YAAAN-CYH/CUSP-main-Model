# CUSP glucose forecasting

**Single-CGM baseline comparison** · [Experiment design and results](embc2027/deep/README.md) · [Aggregate metrics](embc2027/deep/results/scores.csv) · [Download the offline comparison](https://raw.githubusercontent.com/YAAAN-CYH/CUSP-main-Model/main/cusp-forecasting/embc2027/deep/results/index.html)

The exploratory benchmark evaluates 11 neural and linear configurations with Dexcom as the only CGM. It simulates reporting delays for both input readings and personal calibration. The earlier optimized CGMacros results below use the dual-sensor pipeline. To reproduce that earlier implementation, use [the previous revision](https://github.com/YAAAN-CYH/CUSP-main-Model/tree/8611d27a3a506636b986fa0a7f0fe82d80f94ccd/cusp-forecasting).

CUSP compares glucose forecasts from XGBoost, TEFN, Ridge and CatBoost using participant-held-out evaluation on [BIG IDEAs Lab 1.1.3](https://physionet.org/content/big-ideas-lab-glycemic-wearable/1.1.3/). The models can forecast 15, 30 or 60 minutes ahead. The same evaluation runner covers dense CGM and simulated schedules with four, two, one or zero recent readings.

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

## Test on CGMacros

The external evaluation fits XGBoost and TEFN on BIG IDEAs and uses separate BIG IDEAs participants for model selection, fusion weights and optional interval calibration. It scores the frozen models on [CGMacros 1.0.0](https://physionet.org/content/cgmacros/1.0.0/) using Dexcom glucose history and time of day as shared inputs.

```sh
python run_cgmacros_external.py --data /path/to/big-ideas --cgmacros /path/to/CGMacros_dateshifted365.zip --intervals
```

The runner reads the original ZIP directly. The [dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12462512/) describes how the published one-minute glucose was interpolated between five-minute Dexcom readings. For each uninterrupted run, the loader infers the five-minute phase from changes in slope and checks that integer values on that phase reproduce the published interpolation. It retains those five-minute values and drops runs with ambiguous phases. This retrospective reconstruction estimates the original sample grid from the release, so eligibility is conditional on recoverable runs.

Both dense and two-reading tests score the same origins and targets. The sparse test exposes readings from 15 and 75 minutes before issuance. The common eligibility rule requires a complete 60-minute reference trajectory even for the default 30-minute forecast. Use `--horizon-min 15` or `--horizon-min 60` to test other lead times. Outputs include aggregate errors, paired comparisons, run settings and, with `--intervals`, empirical interval coverage and width on the external cohort. The default output path depends on the lead time and interval setting.

## Fine-tune TiRex-2

`train_tirex2.py` fine-tunes the public [NX-AI/TiRex-2 weights](https://huggingface.co/NX-AI/TiRex-2). It uses the differentiable forward path from the pinned `tirex-2==0.5.0` release and trains on 15-, 30- and 60-minute glucose targets jointly. By default it updates the original output projection. `--trainable full` unfreezes the backbone and uses more memory.

Install `requirements-tirex2.txt` in an environment with Python 3.11+ and PyTorch 2.8+. For GPU training, install a CUDA-enabled PyTorch first. The following examples use a separate environment for the TiRex-2 dependencies.

```sh
python -m pip install -r requirements-tirex2.txt
python train_tirex2.py --cgmacros /path/to/CGMacros_dateshifted365.zip --epochs 1 --max-windows-per-person 4
python train_tirex2.py --cgmacros /path/to/CGMacros_dateshifted365.zip --cgm-mode g2_a15 --past-time
```

The first command checks the pipeline on a small sample. The second uses the full available split with two visible glucose readings and adds past time-of-day covariates. Omit `--cgm-mode` for dense CGM. Supply `--cgmacros` with the original ZIP or its enclosing folder on other machines. `--train-on bigideas --data /path/to/big-ideas` trains on BIG IDEAs. Add `--test-on-cgmacros` to reserve all CGMacros participants for external testing.

The runner reuses verified five-minute Dexcom segments and separates participants for training, validation and testing. The default training stride uses one window out of every three per participant. Set `--train-stride 1` to use every eligible training window. `--checkpoint` accepts a Hugging Face model ID or a local directory containing `config.json` and `model.safetensors`.

Each run saves `training.csv`, `metrics.csv` and `run.json` under `output/`. Metrics compare the most recent visible glucose, the pretrained checkpoint and the fine-tuned checkpoint on the same test windows. The `checkpoint/` directory reloads with `tirex2.load_model`. For matching inference settings, use `pad_context=False, tta_diff=False, tta_sign_flip=False` and the same input features as the training run. When loading directly on Windows without the MSVC compiler, set `TORCH_COMPILE_DISABLE=1` before importing TiRex-2.

## Compare multimodal CGMacros ensembles

The [original calibration update](UPDATE_2026-12-01.md) documents the weighted XGBoost and TEFN configuration. The [optimized profile](#run-the-optimized-cgmacros-profile) adds horizon-specific fusion.

Run the experiment with XGBoost, PyPOTS, PyTorch and Pillow installed. The default profile uses the weighted XGBoost and TEFN ensemble. Add `--include-tirex2` to run the full three-model comparison using TiRex-2 with `requirements-tirex2.txt` installed. Use `--cgmacros` to supply the ZIP or its enclosing directory. Add `--device cpu` to run without a CUDA-enabled PyTorch installation.

```sh
python -m pip install -r requirements-cgmacros.txt
python run_cgmacros_multimodal.py --cgmacros /path/to/CGMacros_dateshifted365.zip --out output/cgmacros_multimodal_ensembles
```

The experiment uses four hours of history, reconstructs the five-minute Dexcom and fifteen-minute Libre observation phases, and adds wearable activity and heart-rate history. Meal starts encode breakfast, lunch, dinner and snacks. Total calories, carbohydrate, protein, fat, fiber, consumed proportion and any recorded sugar become available at the uniquely matched post-meal photograph. Photographs are represented by colour and edge statistics from already available images. Enrollment profiles include participant characteristics, laboratory and fingerstick glucose measurements, gut-health scores and a training-participant PCA of taxon indicators. The experiment assumes those baseline reports are available and represents missing values explicitly. See the [CGMacros data description](https://physionet.org/content/cgmacros/1.0.0/).

XGBoost uses detailed tabular features. TEFN and the optional TiRex-2 model use source-specific compressed channels fit on training participants. Base-model tuning, blend-weight fitting and testing use separate participants. The runner scores equal weights and nonnegative weights learned for each forecast lead. The output includes aggregate errors, paired differences, learned weights, input coverage and run settings.

### Run the optimized CGMacros profile

Use `--ensemble-profile optimized` to train and backtest the four-hour profile. The 15-minute lead reuses the original XGBoost and TEFN blend. The 30- and 60-minute leads learn separate weights for XGBoost, CatBoost and Ridge. Personal calibration is enabled by default at those two leads and uses resolved forecasts only after the corresponding CGM readings arrive. Separate participant groups fit the models, select model and calibration settings, learn fusion weights, and test the result.

From `cusp-forecasting/`, run the following commands with the original [CGMacros 1.0.0 ZIP](https://physionet.org/content/cgmacros/1.0.0/).

```sh
python -m pip install -r requirements-cgmacros.txt
python run_cgmacros_multimodal.py --cgmacros /path/to/CGMacros_dateshifted365.zip --ensemble-profile optimized --seed 321 --save-predictions --out output/cgmacros_optimized
```

The reported replay used CUDA. Add `--device cpu` for a CPU-only environment. Use `--ensemble-profile xgboost-tefn --personal-calibration` to run the original calibrated profile.

Each run saves `metrics.csv`, `paired_differences.csv`, `learned_weights.csv`, `dynamic_input_coverage.csv` and `run.json`. The optional `--save-predictions` output, `test_predictions.csv`, includes issuance time, target time, measured glucose and both profiles' forecasts for matched test windows.

#### Matched results

Each split held out seven participants. The test participant groups do not overlap. The first three rows summarize the corresponding forecast routes from earlier replays that informed profile selection. Seed 321 was chosen by participant membership and run after fixing the final profile. Values show original → optimized participant-weighted RMSE in mg/dL.

| Seed | Test windows | 15 min | 30 min | 60 min | 60 min, issued within 90 min after a meal |
|---|---:|---:|---:|---:|---:|
| 42 | 3,196 | 11.29 → 11.29 | 17.99 → 17.82 | 26.20 → 25.81 | 37.32 → 36.60 |
| 43 | 3,200 | 10.51 → 10.51 | 17.84 → 17.74 | 26.28 → 26.17 | 36.26 → 36.50 |
| 48 | 3,159 | 11.50 → 11.50 | 18.09 → 17.91 | 25.55 → 25.11 | 33.63 → 32.98 |
| 321 | 3,210 | 9.03 → 9.03 | 15.57 → 15.61 | 22.65 → 22.33 | 29.86 → 28.15 |

In the final holdout, overall 60-minute RMSE fell by 0.31 mg/dL and its paired 95% interval crossed zero. The post-meal 60-minute difference was −1.70 mg/dL with a paired 95% interval of [−3.10, −0.27], based on 664 windows. These are retrospective replays within CGMacros. [RMSE and MAE](reports/cgmacros_optimized_profile_metrics.csv) · [Paired differences](reports/cgmacros_optimized_profile_paired.csv)

### Early meal information

For the weighted fusion benchmark, add meal-start photo estimates using the local embeddings prepared from the CGMacros archive.

```sh
python run_cgmacros_multimodal.py --cgmacros /path/to/CGMacros_dateshifted365.zip --early-meal-photos output/cgmacros_early_meal_assets/meal_start_embeddings.npz --out output/cgmacros_early_meals
```

The photo path uses frozen MobileNetV3 Small features to estimate calories, carbohydrate, protein, fat and fiber. The nutrient estimator is cross-fitted by participant for training rows and fit on training participants for all other participants. Estimates become available at the time-stamped meal-start image while the current meal's intake is unconfirmed. A later meal-start event or a paired intake report supersedes the estimate. Confirmed intake continues to use the corresponding post-meal evidence. Generate embeddings with prepare_cgmacros_meal_photos.py using official MobileNetV3 Small weights and compatible PyTorch and torchvision builds.

Use --planned-meals for real time-stamped planned menus. A CSV row uses shifted local timestamps on the same axis as the participant's CGMacros records.

```csv
subject_id,logged_at,meal_at,meal_type,calories,carbs,protein,fat,fiber
cgmacros-001,2026-01-01 07:45,2026-01-01 08:00,breakfast,425,49,21,16,6
```

Plans are visible once recorded and within 60 minutes before the scheduled start or four hours afterward. A later update for the same scheduled meal applies at its own logging time. The runner can train with actual historical plans passed through this interface. Use real recording times when constructing such a file.

### Personal calibration

Add `--personal-calibration` to the weighted fusion command to use a participant's previously resolved forecast errors as a bias correction. This option defaults to 30- and 60-minute forecasts. Use `--personal-calibration-horizons 15 30 60` to reproduce the comparison that also evaluated 15-minute corrections.

```sh
python run_cgmacros_multimodal.py --cgmacros /path/to/CGMacros_dateshifted365.zip --personal-calibration --out output/cgmacros_personal_calibration
```

The replay uses the original forecast error only once the corresponding glucose measurement time has arrived, assumes that the measurement is available at that time, and skips missing observations. Each correction requires at least three resolved forecasts in the selected lookback. The validation participants determine the lookback length, whether to prefer comparable meal context, and how much of the estimated bias to add for each prediction horizon. The held-out run reports original and corrected predictions' aggregate errors and paired participant-level differences.
