"""
绘制 30 分钟血糖预测 (A-E 五模型 + 基线) 的误差与准确率图表。

调色板: 经 validate_palette.js 验证的 5 色类别调色板 (light 模式全部通过),
        基线用中性灰; 对比度不足 3:1 的颜色按规范配直接标签补偿。
输出: figures/ 下 6 张 PNG。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

SURF = "#fcfcfb"
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
             "#256abf", "#184f95", "#0d366b"])

# 实体颜色: A-E 按固定类别色槽, 基线为中性灰
COLOR = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a",
         "D": "#eda100", "E": "#e87ba4", "base": "#898781"}
MODELS = [
    ("基线(血糖不变)", "pred_persistence", "base"),
    ("A 仅血糖", "pred_A_glucose_only", "A"),
    ("B 血糖+可穿戴", "pred_B_glucose_wear", "B"),
    ("C 仅可穿戴", "pred_C_wear_only", "C"),
    ("D 可穿戴+活动+饮食", "pred_D_wear_acc_food", "D"),
    ("E 全部特征", "pred_E_glucose_all", "E"),
]

FIG_DIR = "figures"


def style_ax(ax, xlabel=None, ylabel=None):
    """统一画布: 浅色底、细网格、淡化坐标轴。"""
    ax.set_facecolor(SURF)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK, fontsize=10)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    pred = pd.read_parquet("glucose_predictions.parquet")
    y = pred["y"]

    err = {name: pred[col].values - y.values for name, col, _ in MODELS}

    # ---------- 图 1: RMSE / MAE 横向柱图 ----------
    rmse = {n: np.sqrt(np.mean(e ** 2)) for n, e in err.items()}
    mae = {n: np.mean(np.abs(e)) for n, e in err.items()}
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.6), facecolor=SURF)
    for ax, metric, unit in [(axes[0], rmse, "RMSE"), (axes[1], mae, "MAE")]:
        names = sorted(metric, key=metric.get, reverse=True)
        vals = [metric[n] for n in names]
        cols = [COLOR[dict((m[0], m[2]) for m in MODELS)[n]] for n in names]
        ax.barh(names, vals, color=cols, height=0.62)
        for n, v in zip(names, vals):
            ax.text(v + 0.18, n, f"{v:.2f}", va="center", ha="left",
                    color=INK, fontsize=9)
        style_ax(ax)
        ax.set_xlim(0, max(vals) * 1.16)
        ax.set_title(f"{unit} (mg/dL) — 越低越好", color=INK, fontsize=11,
                     loc="left", pad=8)
    fig.suptitle("30 分钟血糖预测误差 (16 折留一受试者交叉验证)",
                 color=INK, fontsize=13, x=0.01, ha="left", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(f"{FIG_DIR}/fig_metrics.png", dpi=160, bbox_inches="tight",
                facecolor=SURF)
    plt.close(fig)

    # ---------- 图 2: 准确率 (误差在 ±10/±15/±20 mg/dL 内的占比) ----------
    ths = [10, 15, 20]
    th_colors = ["#6da7ec", "#2a78d6", "#104281"]  # 蓝色序数渐变: 松→严
    acc = {n: [np.mean(np.abs(e) <= t) * 100 for t in ths]
           for n, e in err.items()}
    fig, ax = plt.subplots(figsize=(8.2, 4.4), facecolor=SURF)
    names = list(acc)
    ypos = np.arange(len(names))
    h = 0.26
    for i, t in enumerate(ths):
        vals = [acc[n][i] for n in names]
        ax.barh(ypos + (1 - i) * h, vals, height=h, color=th_colors[i],
                label=f"±{t} mg/dL")
        for j, v in enumerate(vals):
            ax.text(v + 0.4, ypos[j] + (1 - i) * h, f"{v:.0f}%", va="center",
                    color=INK, fontsize=8)
    style_ax(ax)
    ax.set_yticks(ypos, names)
    ax.set_xlim(0, 100)
    ax.set_xlabel("预测值落在真实血糖 ±10 / ±15 / ±20 mg/dL 内的比例 (%)")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.set_title("预测准确率 — 越高越好", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig_accuracy.png", dpi=160, bbox_inches="tight",
                facecolor=SURF)
    plt.close(fig)

    # ---------- 图 3: 预测 vs 真实 散点 (hexbin 小多图, ISO 15197 精度带) ----------
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 7.2), facecolor=SURF)
    r = np.linspace(40, 280, 200)
    band = np.maximum(15.0, 0.15 * r)  # ISO 15197: ±15 mg/dL 或 ±15%
    for ax, (name, col, _) in zip(axes.flat, MODELS):
        ax.set_facecolor(SURF)
        ax.fill_between(r, r - band, r + band, color="#cde2fb", alpha=0.35,
                        linewidth=0)
        ax.plot([40, 280], [40, 280], color=INK, linewidth=1.2)
        ax.hexbin(y, pred[col], gridsize=42, extent=(40, 280, 40, 280),
                  cmap=BLUE_RAMP, mincnt=1, linewidths=0.1)
        e = err[name]
        ax.set_title(
            f"{name}\nRMSE {np.sqrt(np.mean(e**2)):.1f} · MAE "
            f"{np.mean(np.abs(e)):.1f}", color=INK, fontsize=10)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.set_aspect("equal")
    for ax in axes[1]:
        ax.set_xlabel("真实血糖 (mg/dL)", color=INK, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("预测血糖 (mg/dL)", color=INK, fontsize=9)
    fig.suptitle("预测 vs 真实 (对角线上=完全准确, 浅蓝带=ISO 15197 临床精度范围)",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(f"{FIG_DIR}/fig_scatter.png", dpi=160, bbox_inches="tight",
                facecolor=SURF)
    plt.close(fig)

    # ---------- 图 4: 误差分布箱线图 ----------
    fig, ax = plt.subplots(figsize=(8.2, 4.8), facecolor=SURF)
    names = list(err)
    bp = ax.boxplot([err[n] for n in names], orientation="horizontal",
                    patch_artist=True, widths=0.55,
                    medianprops=dict(color=INK, linewidth=1.6),
                    flierprops=dict(marker=".", markersize=2,
                                    markeredgecolor=MUTED, alpha=0.25))
    for patch, n in zip(bp["boxes"], names):
        patch.set_facecolor(COLOR[dict((m[0], m[2]) for m in MODELS)[n]])
        patch.set_alpha(0.75)
    ax.axvline(0, color=INK, linewidth=1.2)
    style_ax(ax)
    ax.set_yticks(np.arange(1, len(names) + 1), names)
    ax.set_xlabel("预测误差 = 预测 − 真实 (mg/dL)")
    ax.set_xlim(-100, 100)
    ax.set_title("各模型预测误差分布 (箱=四分位距, 竖线=±1.5×IQR, 点=离群值)",
                 color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig_error_box.png", dpi=160, bbox_inches="tight",
                facecolor=SURF)
    plt.close(fig)

    # ---------- 图 5: 各受试者 RMSE 热图 ----------
    fig, ax = plt.subplots(figsize=(10.8, 3.6), facecolor=SURF)
    names = list(err)
    mat = np.array([[np.sqrt(np.mean((pred[pred.subject_id == s][col]
                                      - pred[pred.subject_id == s]["y"]) ** 2))
                     for s in range(1, 17)] for _, col, _ in MODELS])
    im = ax.imshow(mat, cmap=BLUE_RAMP, aspect="auto")
    ax.set_yticks(range(len(names)), names)
    ax.set_xticks(range(16), [f"{s:02d}" for s in range(1, 17)])
    ax.set_xlabel("受试者", color=INK, fontsize=10)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center",
                    fontsize=7, color="white" if mat[i, j] > np.median(mat)
                    else INK)
    ax.tick_params(colors=MUTED, labelsize=9)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("RMSE (mg/dL)", color=INK, fontsize=9)
    cbar.ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_title("各受试者 × 各模型 RMSE (mg/dL) — 颜色越深误差越大",
                 color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig_subject_heatmap.png", dpi=160,
                bbox_inches="tight", facecolor=SURF)
    plt.close(fig)

    # ---------- 图 6: 受试者 1 一天的时间序列 ----------
    fig, ax = plt.subplots(figsize=(10.5, 4.4), facecolor=SURF)
    day = "2020-02-16"
    sub = pred[(pred.subject_id == 1) &
               (pred.datetime >= day) & (pred.datetime < "2020-02-17")]
    lines = [("真实血糖", "y", INK),
             ("A 仅血糖", "pred_A_glucose_only", COLOR["A"]),
             ("D 无血糖", "pred_D_wear_acc_food", COLOR["D"]),
             ("E 全部特征", "pred_E_glucose_all", COLOR["E"])]
    for name, col, c in lines:
        ax.plot(sub["datetime"], sub[col], color=c, linewidth=1.8,
                label=name)
    style_ax(ax, xlabel=f"时间 ({day})")
    ax.set_ylabel("血糖 (mg/dL)", color=INK, fontsize=10)
    ax.set_ylim(40, 240)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set_title("受试者 001 · 2020-02-16 全天预测对比 (每 5 分钟一个预测点)",
                 color=INK, fontsize=11, loc="left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig_timeseries.png", dpi=160, bbox_inches="tight",
                facecolor=SURF)
    plt.close(fig)

    print("已生成 6 张图 ->", FIG_DIR)
    print("\n准确率表 (%):")
    print(pd.DataFrame(acc, index=[f"±{t} mg/dL" for t in ths]).T.round(1)
          .to_string())


if __name__ == "__main__":
    main()
