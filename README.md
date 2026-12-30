# CUSP-main-Model

CUSP 是一个多模态血糖预测研究项目，探索在连续血糖监测（CGM）读数较少、更新较慢或缺失时，可穿戴信号和饮食信息能为短期预测提供多少帮助。模型可预测未来 15、30 或 60 分钟的血糖，并输出点预测与预测区间。

[CUSP 项目主页](https://yihanzhang-unc.github.io/Home/CUSP/) · [预测代码](cusp-forecasting/) · [实验说明](cusp-forecasting/CUSP_FUSION.md) · [汇总结果](cusp-forecasting/reports/density_ablation_metrics.csv)

## 单 CGM 深度学习与线性基线

[实验设计与复现](cusp-forecasting/embc2027/deep/README.md) · [全部指标](cusp-forecasting/embc2027/deep/results/scores.csv) · [交互表 HTML](cusp-forecasting/embc2027/deep/results/index.html)（下载后用浏览器打开）

新增 11 个模型配置，在 CGMacros 的两个受试者划分上完成 132 次训练。连续血糖只使用 Dexcom。每次预测使用过去 4 小时的输入，延迟同时影响血糖读数和个人校准反馈。下表给出主划分的 60 分钟预测 RMSE，单位为 mg/dL，越低越好。

| 模型 | 完整训练，按时到达 | 完整训练，延迟 120 分钟 | 混合缺失训练，延迟 120 分钟 |
|---|---:|---:|---:|
| CUSP | 22.32 | 40.76 | 31.40 |
| CatBoost | 22.56 | 42.18 | 30.93 |
| LSTM | 24.09 | 38.34 | 34.68 |
| Transformer | 24.35 | 36.65 | 32.98 |
| TCN | 24.54 | 38.65 | 31.96 |

表中为最终误差。混合训练下延迟 120 分钟时，TCN 的原始 RMSE 为 41.76，个人校准后为 31.96。主划分该条件下 CUSP 的权重全部给了 XGBoost。每个划分仅有 7 名测试参与者，结果用于探索。公开文件只包含代码和汇总指标，复训需自行取得 CGMacros 数据。

## 早期双 CGM 优化版

以下结果使用 Dexcom 和 Libre，特征与本次单 CGM 实验有差异。复现这组历史结果请使用[对应的代码版本](https://github.com/YAAAN-CYH/CUSP-main-Model/tree/8611d27a3a506636b986fa0a7f0fe82d80f94ccd)。

用过去 4 小时的 CGMacros 数据预测未来血糖。新版按预测时距选择融合模型。

| 预测时距 | 加权融合 | 个人血糖校正 |
|---|---|---|
| 15 分钟 | XGBoost＋TEFN | 关闭 |
| 30、60 分钟 | XGBoost＋CatBoost＋Ridge | 启用，仅使用预测发出时已经测到的 CGM 读数 |

### 运行优化版

从 [PhysioNet](https://physionet.org/content/cgmacros/1.0.0/) 获取 CGMacros 1.0.0。把命令中的 ZIP 路径替换成本机路径。以下命令复现最终留出组的回测。

```sh
cd cusp-forecasting
python -m pip install -r requirements-cgmacros.txt
python run_cgmacros_multimodal.py --cgmacros /path/to/CGMacros_dateshifted365.zip --ensemble-profile optimized --seed 321 --save-predictions --out output/cgmacros_optimized
```

仅使用 CPU 时添加 `--device cpu`。`--save-predictions` 会导出 `test_predictions.csv`，包含目标时间、实测血糖和两个版本的预测。[详细运行说明](cusp-forecasting/README.md#run-the-optimized-cgmacros-profile)

### CGMacros 回测结果

数值为旧版 → 优化版的 RMSE，单位为 mg/dL，越低越好。每组有 7 名留出测试参与者，组间测试人员不重叠。前三组用于选定配置，种子 321 是配置确定后运行的复核。餐后列统计进餐后 90 分钟内发出的 60 分钟预测。

| 随机种子 | 测试窗口 | 15 分钟 | 30 分钟 | 60 分钟 | 餐后 60 分钟预测 |
|---|---:|---:|---:|---:|---:|
| 42 | 3,196 | 11.29 → 11.29 | 17.99 → 17.82 | 26.20 → 25.81 | 37.32 → 36.60 |
| 43 | 3,200 | 10.51 → 10.51 | 17.84 → 17.74 | 26.28 → 26.17 | 36.26 → 36.50 |
| 48 | 3,159 | 11.50 → 11.50 | 18.09 → 17.91 | 25.55 → 25.11 | 33.63 → 32.98 |
| 321 | 3,210 | 9.03 → 9.03 | 15.57 → 15.61 | 22.65 → 22.33 | 29.86 → 28.15 |

四组的 60 分钟整体 RMSE 均下降 0.11 至 0.44 mg/dL。最终复核组的 30 分钟整体误差略有上升，60 分钟整体降幅的配对 95% 区间跨零。[完整 RMSE 和 MAE](cusp-forecasting/reports/cgmacros_optimized_profile_metrics.csv) · [配对差值和区间](cusp-forecasting/reports/cgmacros_optimized_profile_paired.csv) · [此前版本说明](cusp-forecasting/UPDATE_2026-12-01.md)

## 项目内容

- **预测模型**支持 XGBoost、TEFN、CatBoost 和 Ridge，可比较单模型和加权融合。
- **多模态输入**包括可见的 CGM、心率、皮肤电、皮温、三轴加速度、血容量脉搏（BVP）、心搏间期（IBI）和饮食营养。扩展模式可使用研究记录的性别。预测前已取得的 HbA1c 可选接入。
- **评估设计**按受试者留出测试，设有 15 种 CGM 可见条件。预测区间使用独立受试者校准。

## BIG IDEAs Lab 快速运行

从 [PhysioNet](https://physionet.org/content/big-ideas-lab-glycemic-wearable/1.1.3/) 获取并解压 BIG IDEAs Lab 数据集 v1.1.3。将 `--data` 指向包含 `001` 至 `016` 受试者目录和 `Demographics.csv` 的文件夹。在仓库根目录执行下列命令，先验证一折。

```sh
cd cusp-forecasting
python -m pip install -r requirements.txt
python XGBOOSTmodel/glucose_prediction.py --data /path/to/big-ideas --feature-set extended --cgm-mode g2_a15 --horizon-min 30 --paired-density --compare-models --output-model catboost --fold 001
```

完整评估时省略 `--fold 001`。TEFN 与双模型融合还需要 PyTorch 和 `pypots==1.5`。各入口、输出字段和区间参数见 [运行指南](cusp-forecasting/README.md)。

## BIG IDEAs Lab 回测结果

以下是 16 名受试者、35,255 个配对窗口的 30 分钟 CatBoost 预测。RMSE 按受试者等权计算，单位为 mg/dL。

| 可见 CGM | 标准特征 RMSE | 扩展特征 RMSE |
|---|---:|---:|
| 密集历史 | 13.29 | 13.20 |
| 4 次 | 16.65 | 16.58 |
| 2 次 | 16.71 | 16.61 |
| 1 次 | 16.77 | 16.63 |
| 0 次 | 21.81 | 21.53 |

扩展特征在五组中的平均 RMSE 均小幅下降，配对差值的 95% 区间均跨零。结果来自单一队列的离线研究评估，间歇场景由对已有 CGM 进行掩码模拟得到。[完整指标](cusp-forecasting/reports/density_ablation_metrics.csv)

## 文件入口

| 路径 | 用途 |
|---|---|
| [`cusp-forecasting/`](cusp-forecasting/) | 当前可复现的预测、融合和区间代码 |
| [`cusp-forecasting/CUSP_FUSION.md`](cusp-forecasting/CUSP_FUSION.md) | 特征、数据切分、校准与实验记录 |
| [`run_experimentD_density_recency_ci.py`](run_experimentD_density_recency_ci.py) | 早期 CGM 密度与读数时间实验 |
