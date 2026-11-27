"""
预测区间可视化: 分场景校准图 + 一天的时间序列区间带。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

SURF = "#fcfcfb"
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE = "#2a78d6"
BAND = "#cde2fb"

q = pd.read_parquet("quantile_predictions.parquet")
data = pd.read_parquet("glucose_predictions.parquet")
data = data[["subject_id", "datetime", "y", "pred_persistence"]].rename(
    columns={"pred_persistence": "cur"})
# 与 quantile 训练时相同的场景定义 (min_since_meal 需重建)
meals = pd.read_parquet("food_log.parquet")
food = {}
for s in range(1, 17):
    m = meals[meals.subject_id == s]
    mt = m["meal_start"].astype("datetime64[ns]").astype("int64").values
    sub = q[q.subject_id == s]
    t_ns = sub["datetime"].astype("datetime64[ns]").astype("int64").values
    hi = np.searchsorted(mt, t_ns, side="right")
    food[s] = np.where(hi > 0, (t_ns - mt[np.maximum(hi - 1, 0)]) / 6e10, np.nan)
q["min_since_meal"] = pd.concat(
    [pd.Series(food[s], index=q.index[q.subject_id == s]) for s in range(1, 17)])
q = q.merge(data, on=["subject_id", "datetime"], suffixes=("", "_d"))

y = q["y"].values
in_band = (y >= q["q05"]) & (y <= q["q95"])
width = q["q95"] - q["q05"]
hour = q["datetime"].dt.hour.values
scen = {
    "夜间 0-6 点": hour < 6,
    "空腹 >4h": q["min_since_meal"] > 240,
    "正常 70-180": (y >= 70) & (y <= 180),
    "餐后 90 分钟内": q["min_since_meal"] <= 90,
    "快速变化 |Δ|>10": np.abs(y - q["cur"]) > 10,
    "低血糖 <70": y < 70,
    "高血糖 >180": y > 180,
}

# ---------- 图 1: 分场景校准 ----------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), facecolor=SURF)
names = list(scen)
cov = [in_band[m].mean() * 100 for m in scen.values()]
w = [width[m].mean() for m in scen.values()]
order = np.argsort(cov)[::-1]
names = [names[i] for i in order]
cov = [cov[i] for i in order]
w = [w[i] for i in order]

for ax in axes:
    ax.set_facecolor(SURF)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)

axes[0].barh(names, cov, color=BLUE, height=0.6)
axes[0].axvline(90, color=INK, linewidth=1.2, linestyle="--")
axes[0].set_xlim(0, 100)
axes[0].set_xlabel("覆盖率 (%) — 虚线为 90% 目标")
axes[0].set_title("各场景覆盖率 (区间是否罩得住真实值)", color=INK,
                  fontsize=10.5, loc="left")
for i, v in enumerate(cov):
    axes[0].text(v + 1, i, f"{v:.0f}%", va="center", color=INK, fontsize=8.5)

axes[1].barh(names, w, color=BAND, edgecolor=BLUE, height=0.6, linewidth=1)
axes[1].set_xlim(0, max(w) * 1.15)
axes[1].set_xlabel("平均区间宽度 (mg/dL)")
axes[1].set_title("各场景区间宽度 (难场景应该更宽)", color=INK,
                  fontsize=10.5, loc="left")
for i, v in enumerate(w):
    axes[1].text(v + 1, i, f"{v:.0f}", va="center", color=INK, fontsize=8.5)

fig.suptitle("90% 预测区间的分场景校准 (16 折留一受试者)", color=INK,
             fontsize=12, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig("figures/fig_interval_calibration.png", dpi=160,
            bbox_inches="tight", facecolor=SURF)
plt.close(fig)

# ---------- 图 2: 一天的时间序列区间带 ----------
fig, ax = plt.subplots(figsize=(10.5, 4.6), facecolor=SURF)
day = "2020-02-16"
sub = q[(q.subject_id == 1) & (q.datetime >= day) & (q.datetime < "2020-02-17")]
ax.set_facecolor(SURF)
ax.fill_between(sub["datetime"], sub["q05"], sub["q95"], color=BAND,
                alpha=0.9, linewidth=0, label="90% 预测区间")
ax.plot(sub["datetime"], sub["q50"], color=BLUE, linewidth=1.8,
        label="中位数预测")
ax.plot(sub["datetime"], sub["y"], color=INK, linewidth=2.2,
        label="真实血糖 (30 分钟后)")
miss = (sub["y"] < sub["q05"]) | (sub["y"] > sub["q95"])
ax.scatter(sub.loc[miss, "datetime"], sub.loc[miss, "y"], color="#e34948",
           s=18, zorder=5, label="落在区间外")
ax.grid(color=GRID, linewidth=0.8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color(AXIS)
ax.spines["bottom"].set_color(AXIS)
ax.tick_params(colors=MUTED, labelsize=9)
ax.set_ylabel("血糖 (mg/dL)", color=INK, fontsize=10)
ax.set_ylim(40, 240)
ax.legend(frameon=False, loc="upper left", fontsize=9)
ax.set_title("受试者 001 · 2020-02-16 全天 90% 预测区间 (红点 = 真实值跑出区间)",
             color=INK, fontsize=11, loc="left")
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig("figures/fig_interval_timeseries.png", dpi=160,
            bbox_inches="tight", facecolor=SURF)
plt.close(fig)
print("figures/fig_interval_calibration.png")
print("figures/fig_interval_timeseries.png")
