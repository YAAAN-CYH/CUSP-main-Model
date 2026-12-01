# CUSP-main-Model

CUSP 是一个多模态血糖预测研究项目，探索在连续血糖监测（CGM）读数较少、更新较慢或缺失时，可穿戴信号和饮食信息能为短期预测提供多少帮助。模型可预测未来 15、30 或 60 分钟的血糖，并输出点预测与预测区间。

[CUSP 项目主页](https://yihanzhang-unc.github.io/Home/CUSP/) · [预测代码](cusp-forecasting/) · [实验说明](cusp-forecasting/CUSP_FUSION.md) · [汇总结果](cusp-forecasting/reports/density_ablation_metrics.csv)

## 最新优化版

新版使用过去 4 小时的 CGMacros 数据。15 分钟预测采用 XGBoost＋TEFN 加权融合。30 和 60 分钟改用 XGBoost＋CatBoost＋Ridge 加权融合，并用个人已经测得的 CGM 读数校正偏差。运行时使用 `--ensemble-profile optimized`。

相对上一版，四组回测的整体 60 分钟 RMSE 均下降 0.11 至 0.44 mg/dL。最终配置在新留出组的 60 分钟 RMSE 从 22.65 降至 22.33 mg/dL，餐后发出的 60 分钟预测从 29.86 降至 28.15 mg/dL。该组的整体 30 分钟 RMSE 从 15.57 升至 15.61 mg/dL。[优化版运行说明](cusp-forecasting/README.md#run-the-optimized-cgmacros-profile) · [四组回测汇总](cusp-forecasting/reports/cgmacros_optimized_profile_metrics.csv) · [此前版本说明](cusp-forecasting/UPDATE_2026-12-01.md)

## 项目内容

- **预测模型**使用 XGBoost 和 TEFN，支持输出融合，并提供 Ridge 和 CatBoost 对照。
- **多模态输入**包括可见的 CGM、心率、皮肤电、皮温、三轴加速度、血容量脉搏（BVP）、心搏间期（IBI）和饮食营养。扩展模式可使用研究记录的性别。预测前已取得的 HbA1c 可选接入。
- **评估设计**按受试者留出测试，设有 15 种 CGM 可见条件。预测区间使用独立受试者校准。

## 快速运行

从 [PhysioNet](https://physionet.org/content/big-ideas-lab-glycemic-wearable/1.1.3/) 获取并解压 BIG IDEAs Lab 数据集 v1.1.3。将 `--data` 指向包含 `001` 至 `016` 受试者目录和 `Demographics.csv` 的文件夹。在仓库根目录执行下列命令，先验证一折。

```sh
cd cusp-forecasting
python -m pip install -r requirements.txt
python XGBOOSTmodel/glucose_prediction.py --data /path/to/big-ideas --feature-set extended --cgm-mode g2_a15 --horizon-min 30 --paired-density --compare-models --output-model catboost --fold 001
```

完整评估时省略 `--fold 001`。TEFN 与双模型融合还需要 PyTorch 和 `pypots==1.5`。各入口、输出字段和区间参数见 [运行指南](cusp-forecasting/README.md)。

## 同一批测试窗口的结果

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
