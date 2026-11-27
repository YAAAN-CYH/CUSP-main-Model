# 血糖预测代码交付说明

`glucose_prediction.py` 默认从原始 PhysioNet CSV 训练调优后的 XGBoost。`--fusion` 同时训练 XGBoost 和 TEFN，`--output-model mean` 将两者等权平均作为导出列 `prediction_mg_dl`。`quantile_interval.py` 默认运行新版独立受试者校准实验，可加 `--compare-models` 对照 Ridge 和 CatBoost。具体命令见 `CUSP_FUSION.md`。下面是原 A–E 特征对比、分位数分析和绘图流程。

## 1. 内容说明

本目录包含血糖预测、预测区间计算和结果绘图代码，以及已经生成的部分中间数据和结果文件。

注意：本目录**不包含原始数据集**。原始数据需要另外准备，不能仅凭本目录重新生成全部 Parquet 数据。

目录中的 `convert_big_to_parquet.py` 是数据预处理脚本，不是数据集本身。它负责读取原始 BIG 数据集中的 CSV 文件，并转换为后续预测代码使用的 Parquet 文件。

## 2. 数据处理流程

```text
原始 BIG 数据集 CSV
        |
        | convert_big_to_parquet.py
        v
parquet_output/
        |
        | parse_food_log.py 读取原始饮食 CSV
        v
food_log.parquet
        |
        | glucose_prediction.py
        v
glucose_predictions.parquet
        |
        | quantile_interval.py
        v
quantile_predictions.parquet
quantile_scenario_calibration.csv
```

## 3. 原始数据要求

### 生理信号数据

`convert_big_to_parquet.py` 默认处理 001 至 016 共 16 位受试者。原始数据目录应大致如下：

```text
big/
  001/
    bvp_001.csv
    eda_001.csv
    temp_001.csv
    ibi_001.csv
    hr_001.csv
    dexcom_001.csv
    acc_001.csv
  002/
    ...
  ...
  016/
    ...
```

### 饮食数据

`parse_food_log.py` 需要读取：

```text
food_log_001.csv
food_log_002.csv
...
food_log_016.csv
```

## 4. 推荐运行顺序

在 `team_delivery` 目录中打开终端。

### 第一步：转换生理信号数据

```bash
python convert_big_to_parquet.py
```

如果只需要转换部分信号，可以指定信号名称，例如：

```bash
python convert_big_to_parquet.py hr,dexcom,acc
```

### 第二步：解析饮食日志

```bash
python parse_food_log.py
```

该脚本会生成：

```text
food_log.parquet
```

### 第三步：运行点预测

```bash
python glucose_prediction.py --legacy
```

该脚本会生成：

```text
glucose_predictions.parquet
```

预测目标是提前 30 分钟的血糖值，并使用留一受试者交叉验证进行评估。

### 第四步：运行预测区间计算

```bash
python quantile_interval.py --legacy
```

该脚本会生成：

```text
quantile_predictions.parquet
quantile_scenario_calibration.csv
```

其中预测区间目标约为 90% 覆盖率，并包含共形校准前后的结果。

### 第五步：生成图表

普通点预测结果图：

```bash
python plots.py
```

分位数预测和预测区间图：

```bash
python plot_quantile.py
```

图表会保存到：

```text
figures/
```

## 5. 已有文件说明

| 文件 | 作用 |
|---|---|
| `convert_big_to_parquet.py` | 将原始生理信号 CSV 转换为 Parquet |
| `parse_food_log.py` | 将原始饮食 CSV 聚合为 `food_log.parquet` |
| `glucose_prediction.py` | 训练点预测模型并生成逐样本预测结果 |
| `quantile_interval.py` | 生成预测区间并进行校准分析 |
| `plots.py` | 绘制点预测结果图 |
| `plot_quantile.py` | 绘制预测区间和分位数结果图 |
| `parquet_output/` | 生理信号 Parquet 输入数据；由转换脚本生成 |
| `food_log.parquet` | 饮食特征输入数据；由饮食解析脚本生成 |
| `glucose_predictions.parquet` | 点预测结果 |
| `quantile_predictions.parquet` | 分位数预测和预测区间结果 |
| `quantile_scenario_calibration.csv` | 不同场景的区间校准统计结果 |

## 6. 交付注意事项

- 原始数据集未包含在本目录中，需要单独提供。
- `parquet_output/` 是后续预测阶段的输入数据，但它本身由原始 CSV 转换得到。
- 如果团队只需要查看已有结果，可以直接使用现有的 Parquet、CSV 和 `figures/` 文件，不必重新运行全部流程。
- 如果团队需要从原始数据复现结果，必须同时取得原始生理信号 CSV 和原始饮食 CSV，并修改脚本中的路径。
