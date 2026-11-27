# CUSP 30 分钟血糖预测与输出融合

用同一份 PhysioNet 1.1.3 原始数据，在相同预测窗口上比较 XGBoost、TEFN 和两种输出融合。密集 CGM 是参照，`g2_a15` 对应现有 TEFN Experiment D，模拟预测时只看到距预测时刻 15 和 75 分钟的 CGM 读数。

## 在这台电脑上运行

在 `CUSP` 文件夹打开 PowerShell。现有 `cyh01` 环境提供 CUDA 版 PyTorch、XGBoost 和 Parquet 支持，PyPOTS 1.5 及缺少的依赖安装在工作区的 `.cusp_env`。

```powershell
$python = 'D:\anaconda3\envs\cyh01\python.exe'
$env:PYTHONPATH = (Resolve-Path '.cusp_env\Lib\site-packages').Path
$env:PYTHONUTF8 = '1'
& $python -u .\XGBOOSTmodel\glucose_prediction.py
& $python -u .\TEFNmodel\run_comparison5.py --device cuda
& $python -u .\XGBOOSTmodel\glucose_prediction.py --fusion --device cuda --output-model mean
& $python -u .\TEFNmodel\run_comparison5.py --fusion --device cuda --cgm-mode g2_a15 --output-model mean
```

原始数据默认取 `D:\cyh_use\cyh_study_other\big-ideas-lab-glycemic-variability-and-wearable-device-data-1.1.3`，可用 `--data` 指定其他位置。首次运行读取高频 CSV 并写入 `output/cusp_grid_cache`，单模型、融合与两个 CGM 场景共用缓存。`run_cusp_fusion.py` 也可以直接执行双模型实验。原 A–E 特征对比和 TEFN 的受试者内特征对比使用 `--legacy`，TEFN 的旧流程还需要 `--data`。

TEFN 默认训练上限为 24 轮，批量大小为 1024。融合结果默认写入 `output/cusp_fusion_dense_e24` 或 `output/cusp_fusion_g2_a15_e24`。可用 `--fold 001 --out output/cusp_smoke --epochs 2` 验证完整流程。复现到另一台电脑时，在已有 PyTorch 环境中安装 `pypots==1.5`、`xgboost>=2`、`pandas>=2` 和 `pyarrow`，并根据设备选择 `--device cuda` 或 `--device cpu`。

## 模型与评估

| 项目 | 做法 |
|---|---|
| 共用样本 | 5 分钟网格，24 个历史位置，预测第 6 步。输入和标签只匹配网格端点当时或之前 2 分钟内的实测 CGM。可穿戴特征按右端点聚合，饮食回看窗口用日志的进食时间。 |
| XGBoost | 比较直接预测与两组浅树残差模型。残差模型预测未来值相对最近可见 CGM 的变化，并用血糖滞后、长短窗变化、传感器统计量和观测覆盖率。 |
| TEFN | 比较 24 步直接预测，以及 24 步和 12 步历史的残差预测。沿用 PyPOTS 的 TEFN 网络，预先批量构造缺失掩码，用训练参与者标准化。训练学习未来 6 步，按第 6 步选早停点和进行融合。 |
| 外层测试 | 每一折留出一名受试者。另留两人选模型和早停、两人拟合融合权重，其余用于训练。权重拟合和模型选择均按受试者等权。 |
| 融合 | 同时计算 50/50 平均和验证过后再单独拟合的加权平均。若融合权重把一个模型压到 0，该折的输出等于另一个模型。 |

`pred_fusion = weight_xgb * pred_xgb + (1 - weight_xgb) * pred_tefn`

各场景在自己的同一批窗口上比较所有方法。间歇场景是在原始 CGM 上做的窗口掩码实验，样本要求有可验证的连续 6 步未来标签、预测时刻的参考 CGM 和两个指定位置的输入读数。两场景的样本数可能不同。12 步历史在间歇场景只含较近的读数。可穿戴或营养数据缺失时保留缺失状态，进食特征假设日志中的记录在对应进食时刻已经可用。

主页的 Ridge 指标来自四人实验。本流程采用全队列 LOSO 与另一套时间对齐，比较应使用同一份 `metrics.csv` 的各模型行。若接着验证个体化，可将两模型对齐后，再做独立的受试者内前训后测，按个人历史长度评估增益。

## 实测结果

用 16 名受试者做留一受试者评估。密集场景有 36,064 个窗口，模拟间歇场景有 35,759 个窗口。下表为 24 轮上限实验的受试者等权 RMSE，单位 mg/dL。

| 方法 | 密集 CGM | 模拟间歇 CGM |
|---|---:|---:|
| 最近可见 CGM 持平 | 16.29 | 19.94 |
| XGBoost 直接预测基线 | 15.73 | 17.68 |
| XGBoost 验证集选型 | 14.43 | 17.24 |
| TEFN 24 步直接预测 | 14.50 | 17.24 |
| TEFN 验证集选型 | 14.60 | 17.38 |
| 50/50 平均 | **14.04** | **16.99** |
| 独立受试者拟合权重 | 14.49 | 17.15 |

XGBoost 残差配置在密集场景入选 16 折，在间歇场景入选 15 折。TEFN 在两个场景各有 15 折选择 24 步直接预测。提高轮数上限使同一 TEFN 直接预测配置的 RMSE 从 17.54 降至 14.50、从 18.94 降至 17.24。

等权融合相对调优后 XGBoost 的 RMSE 差在密集场景为 −0.39 mg/dL，配对 bootstrap 95% 区间为 [−1.88, 0.55]，在间歇场景为 −0.25 mg/dL，区间为 [−0.82, 0.14]。当前以调优后 XGBoost 为默认输出，将等权融合作为待独立验证的方案。密集场景有 4/16 名受试者的 RMSE 随等权融合下降，间歇场景有 10/16 名。

## 输出

| 文件 | 用途 |
|---|---|
| `predictions.parquet` | 受试者、预测时刻、目标时刻、实测值、单模型与融合结果，单位 mg/dL |
| `metrics.csv` | 受试者等权 RMSE／MAE 与全部窗口汇总指标 |
| `metrics_by_subject.csv` | 逐受试者误差与样本数 |
| `paired_bootstrap.csv` | 受试者层级配对 bootstrap 的 RMSE 差与 95% 区间。负值表示相对对照误差更小。区间基于已有预测，反映测试受试者差异。测试受试者少于 6 人时只输出表头。 |
| `folds.json` | 各折人群划分、入选配置、验证 RMSE 和融合权重 |

`prediction_mg_dl` 是所选方法的单一预测列，`prediction_model` 记录方法名称。双模型模式默认取 XGBoost，`--output-model mean` 取等权平均，`--output-model weighted` 取拟合权重的融合。双模型运行会保留全部候选输出列。

## 预测提前量与 CGM 读数时间

`--horizon-min` 可选择提前 15、30 或 60 分钟，默认 30。点预测模型按所选目标单独训练，TEFN 使用对应长度的未来序列，区间也按该时点重新校准。预测文件中的 `forecast_time` 和 `target_time` 分别是发出预测和所预测的时刻。

固定提前 30 分钟，可对照三个等密度的 CGM 掩码。`g2_a0` 允许模型看预测时刻和 60 分钟前的两点，`g2_a15` 对应 15 和 75 分钟前，`g2_a30` 对应 30 和 90 分钟前。读数距预测时刻越久，距目标时刻也越久。每个窗口单独模拟该场景。

`--paired-timing` 让所有组合在同一批预测时刻上比较。评估窗口要求三个方案指定的历史读数都可用于构造掩码，并且未来 60 分钟都有参考标签。实际输入仍只有所选掩码指定的两次读数。这个选项用于离线对照。

```powershell
foreach ($horizon in 15, 30, 60) {
    & $python -u .\XGBOOSTmodel\glucose_prediction.py --cgm-mode g2_a15 --horizon-min $horizon --paired-timing --compare-models --output-model catboost --threads 2
}
foreach ($mode in 'g2_a0', 'g2_a30') {
    & $python -u .\XGBOOSTmodel\glucose_prediction.py --cgm-mode $mode --horizon-min 30 --paired-timing --compare-models --output-model catboost --threads 2
}
```

### 同一批窗口的 16 折实测

五组均使用 16 名受试者的 35,389 个预测时刻。下表的误差是 CatBoost 的受试者等权指标，单位为 mg/dL。固定最新读数时间的组用于比较提前量，固定 30 分钟提前量的组用于比较读数时间。

| 预测提前量 | 最近可见 CGM 距预测时刻 | RMSE | MAE |
|---:|---:|---:|---:|
| 15 分钟 | 15 分钟 | 14.24 | 9.55 |
| 30 分钟 | 15 分钟 | 16.73 | 11.37 |
| 60 分钟 | 15 分钟 | 19.68 | 13.71 |
| 30 分钟 | 0 分钟 | 14.31 | 9.58 |
| 30 分钟 | 30 分钟 | 17.87 | 12.34 |

固定提前 30 分钟时，使用刚更新的 CGM 相对最新读数已过去 15 分钟，RMSE 低 2.42 mg/dL，配对 95% bootstrap 差值区间为 [−2.86, −1.95]。刚更新时提前 30 分钟与读数已过去 15 分钟时提前 15 分钟的误差接近，两者预测的目标时刻距各自最近可见读数都是约 30 分钟。旧默认 30 分钟的样本和标签已核对，五组测试未使用 `--intervals`。60 分钟的双模型融合和区间另用受试者 001 完成端到端验证。

## 预测区间和其他点预测模型

沿用上面的 `$python` 和 `PYTHONPATH` 设置。CatBoost 1.2.10 已安装在本机工作区的 `.cusp_env`。另配环境时使用 `catboost` 和 `scikit-learn` 来运行候选模型对比。

```powershell
& $python -u .\XGBOOSTmodel\quantile_interval.py --compare-models
& $python -u .\XGBOOSTmodel\quantile_interval.py --compare-models --cgm-mode g2_a15
& $python -u .\XGBOOSTmodel\quantile_interval.py --compare-models --cgm-mode g2_a15 --output-model catboost --interval-method adaptive --out output/cusp_catboost_g2_a15_pi90
& $python -u .\XGBOOSTmodel\quantile_interval.py --fusion --output-model mean --interval-method adaptive --device cuda
```

- `--compare-models` 在相同训练、验证和测试人群上比较残差 Ridge、CatBoost 和 XGBoost。`--output-model ridge` 和 `--output-model catboost` 可选为导出点预测。
- 区间入口默认训练 XGBoost，并另外留 4 名受试者校准区间。双模型融合另留 2 人拟合权重、3 人校准区间。选择轮数、拟合融合权重和校准区间分别使用各自的标签。
- `constant` 是围绕所选点预测的固定宽度区间。`raw` 是原始条件分位数。`cqr` 是按独立校准受试者的误差扩大后的分位数区间。`adaptive` 以所选点预测为中心，用条件分位数间距调整每个窗口的宽度，再校准缩放系数。[CQR 论文](https://proceedings.neurips.cc/paper_files/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html)
- `pi90_lower` 和 `pi90_upper` 取 `--interval-method` 所选方法，`interval_metrics.csv` 报告覆盖率、宽度和区间评分。评分越低越好，漏掉真实值的区间会受罚。覆盖率按受试者等权计算。90% 是经验覆盖目标，校准每折只有 3–4 名受试者，滑窗之间也有重叠。[分层共形推断](https://arxiv.org/abs/2306.06342)

### 独立区间校准实验的 16 折结果

| 受试者等权 RMSE（mg/dL） | 密集 CGM | 模拟间歇 CGM |
|---|---:|---:|
| 调优后 XGBoost | 15.32 | 17.61 |
| 残差 Ridge | 13.51 | 17.58 |
| 残差 CatBoost | 13.37 | 16.78 |

CatBoost 在密集和间歇场景分别有 5/16 和 12/16 名受试者优于 XGBoost。两个场景的配对 95% RMSE 差区间均跨零。密集场景的整体差异主要来自饮食记录无法对齐的受试者 015。去掉该受试者后，XGBoost 与 CatBoost 的密集场景等权 RMSE 分别是 13.47 和 13.55 mg/dL。这一排除仅用于检查结果的敏感性，全队列指标保留全部 16 名受试者。

| CatBoost 区间 | 密集覆盖率 | 密集平均宽度 | 间歇覆盖率 | 间歇平均宽度 |
|---|---:|---:|---:|---:|
| 独立校准固定宽度 | 90.2% | 43.33 | 90.0% | 53.32 |
| 独立校准自适应宽度 | 89.8% | 39.57 | 90.0% | 49.99 |

区间宽度单位为 mg/dL。自适应区间在距最近可见 CGM 的实测变化超过 10 mg/dL 的窗口中，覆盖率为密集 72.7%、间歇 76.4%。这个事后分组用于查看区间漏覆盖。融合区间另完成单折运行验证。

## 外部数据候选

| 数据集 | 适合的验证 | 获取方式 |
|---|---|---|
| CGMacros | 45 人，双 CGM、Fitbit 和餐食宏量营养素。优先用健康和糖尿病前期的 31 人评估餐后和间歇 CGM。发布的 1 分钟 CGM 由相邻实测值双向插值，输入侧应先确认或恢复实测时点。 | [PhysioNet 开放下载及许可](https://physionet.org/content/cgmacros/1.0.0/) · [采样与插值说明](https://pmc.ncbi.nlm.nih.gov/articles/PMC12462512/) |
| AI-READI v3 | 发布队列共约 2,280 人，Dexcom G6 与 Garmin 同期采集，适合按人和站点检查泛化及新区间覆盖。 | [FAIRhub](https://fairhub.io/datasets/3) · [CGM 说明](https://docs.aireadi.org/docs/3/dataset/wearable-glucose-monitor/) |
| PhysioCGM | 10 名 1 型糖尿病受试者，Dexcom、Empatica E4 的 PPG/EDA 和胸带 ECG。适合对照同类可穿戴通道在不同人群的表现。 | [作者数据与代码说明](https://github.com/PSI-TAMU/PhysioCGM) |
| OhioT1DM | 12 名 1 型糖尿病受试者，每人约 8 周，含 CGM、胰岛素和生活事件。适合做长历史个体化与跨人群压力测试。 | [申请流程](https://webpages.charlotte.edu/rbunescu/ohiot1dm.html) · [数据论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC7881904/) |

## 扩展特征与缺失场景

`--feature-set extended` 扩展标准输入。BVP、IBI 和三轴 ACC 按五分钟右闭窗口分块计算统计量及观测数。IBI 的 RMSSD 只在同窗内相邻、时间差不超过 3 秒的有效读数上计算。食物记录增加膳食纤维、糖、蛋白质和脂肪的 30、120 分钟汇总，缺失值保持为缺失。人口信息纳入研究记录的性别，HbA1c 只有在预测前已知并指定 `--baseline-hba1c` 的情况下才作为输入。[PhysioNet 字段说明](https://physionet.org/content/big-ideas-glycemic-wearable/1.1.3/)

CGM 可见性共 15 个预设条件。`dense` 使用完整可见历史。`g4_a0`、`g4_a15` 间隔 30 分钟，`g2_a0`、`g2_a15`、`g2_a30`、`g2_a45` 间隔 60 分钟。`g1_a0`、`g1_a15`、`g1_a30`、`g1_a45`、`g1_a60`、`g1_a90`、`g1_a115` 只提供指定年龄的一点。`no_glucose` 隐藏全部血糖历史，参考基线为折内训练受试者的平均血糖。

`--paired-density` 对齐所有条件，在原始数据允许构造全部历史掩码且未来 60 分钟有参考血糖的窗口上比较。设备编号、受试者 ID、由血糖触发的提醒、无法统一单位的食物描述和事后才可知的字段保留在数据来源记录中。各预测时点的实验输入按可见信息构建。

```powershell
& $python -u .\XGBOOSTmodel\glucose_prediction.py --feature-set extended --cgm-mode g1_a15 --horizon-min 30 --paired-density --compare-models --output-model catboost
& $python -u .\XGBOOSTmodel\glucose_prediction.py --feature-set extended --cgm-mode no_glucose --horizon-min 30 --paired-density --compare-models --output-model catboost
```

### 扩展特征实测

全部 15 种掩码的输入和时间戳已核对。对代表五种密度的条件，使用同一批 16 名受试者的 35,255 个预测时刻，分别以标准和扩展特征完成 16 折。目标是提前 30 分钟，以下为 CatBoost 的受试者等权 RMSE，单位 mg/dL。

| 可见 CGM | 条件 | 标准特征 | 扩展特征 |
|---|---|---:|---:|
| 密集历史 | `dense` | 13.29 | 13.20 |
| 4 次 | `g4_a15` | 16.65 | 16.58 |
| 2 次 | `g2_a15` | 16.71 | 16.61 |
| 1 次 | `g1_a15` | 16.77 | 16.63 |
| 0 次 | `no_glucose` | 21.81 | 21.53 |

五种条件的平均 RMSE 都小幅下降，配对受试者 bootstrap 的 95% 差值区间均跨零。零 CGM 下的误差明显高于有近期读数的条件。主对照使用 34 个生理、营养和人口特征，另加两列时刻编码，HbA1c 仅在一折融合与区间流程中验证接入。各模型汇总指标见 [CSV](reports/density_ablation_metrics.csv)。
