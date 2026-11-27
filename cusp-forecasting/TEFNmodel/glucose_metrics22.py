"""
glucose_metrics2.py - 血糖预测评估模块
"""

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 基础指标
# ----------------------------------------------------------------------------
def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))

def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))

def mard(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ok = y_true > 1e-6
    if ok.sum() == 0:
        return float('nan')
    return float(np.mean(np.abs(y_pred[ok] - y_true[ok]) / y_true[ok]) * 100)

def basic_metrics(Y_true, Y_pred, horizon=None):
    yt = np.squeeze(np.asarray(Y_true), axis=-1) if np.asarray(Y_true).ndim == 3 else np.asarray(Y_true)
    yp = np.squeeze(np.asarray(Y_pred), axis=-1) if np.asarray(Y_pred).ndim == 3 else np.asarray(Y_pred)
    if horizon is not None:
        yt, yp = yt[:, horizon-1], yp[:, horizon-1]
    return {"RMSE": rmse(yt, yp), "MAE": mae(yt, yp), "MARD_%": mard(yt, yp), "n": int(yt.size)}

def skill_score(Y_true, Y_pred, Y_ref, horizon=None):
    r_model = basic_metrics(Y_true, Y_pred, horizon)["RMSE"]
    r_ref = basic_metrics(Y_true, Y_ref, horizon)["RMSE"]
    return float(1.0 - r_model / r_ref) if r_ref > 0 else float("nan")

# ----------------------------------------------------------------------------
# 分层与时滞等（可选，保留未用）
# ----------------------------------------------------------------------------
# ... (省略，但之前已有完整实现)