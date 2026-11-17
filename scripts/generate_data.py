"""生成模拟实验数据：20,000 用户、50/50 hash 分流、14 天实验期 + 7 天实验前基线。

生成模型的唯一原则：**所有指标必须由同一个潜变量推导出来，互相可以对账**。

潜变量：每个用户 i 有一个「单次曝光点击概率」 q_i（logit 空间建模）。
  - 14 天曝光数 n_i ~ Σ Poisson(3)  （每人每天约 3 次曝光）
  - 14 天点击数 c_i ~ Binomial(n_i, q_i)   ← 只在这里产生随机性
  - 用户级点击渗透率 = 1{c_i > 0}          ← 由 c_i 直接导出，不是独立采样
因此：
  - `clicked` 与 `clicks_14d` 天然一致（c_i = 0 才可能 clicked = 0）
  - 曝光级 CTR = Σc_i / Σn_i 与用户级点击渗透率来自同一个 q_i，不会互相矛盾
  - 每日指标由 user-day 汇总得到，可加总回用户级

护栏指标（加购/下单/停留/负反馈）**不是独立生成的**，而是挂在点击强度与组效应上，
因此「护栏是否恶化」是数据里真实存在的信号，不是恒真命题。

实验效应设定（模拟设定，非分析结果）：
  - 稳定期效应：Android +0.17 logit、iOS +0.00 logit（大图在小屏上视觉占比更高）
  - 新奇效应：实验组额外 +0.20 logit，按 exp(-(t-1)/3.5) 衰减到 0
  - 这两条是「已知答案」，用来检验分析流程能否把它检出来（含交互项、新奇效应、CUPED）
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ab_test_utils import assign_groups  # noqa: E402

# ---------------------------------------------------------------------------
# 参数
# ---------------------------------------------------------------------------
SEED = 42
N_USERS = 20_000
DAYS = 14          # 实验期
PRE_DAYS = 28      # 实验前基线期（4 周，供 CUPED / 平衡性检查）
EXPO_LAMBDA = 3.0  # 每人每天曝光次数 ~ Poisson(3)
BASE_CTR = 0.0085  # 基线曝光级 CTR（推荐流 0.8%~1% 是常见量级）
NOVELTY_LOGIT = 0.20
NOVELTY_HALFLIFE = 3.5
# 稳定期实验效应（logit 空间）。这是模拟设定，用于验证分析流程能否检出已知异质性
EFFECT_LOGIT = {"Android": 0.17, "iOS": 0.00}


def logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


rng = np.random.default_rng(SEED)

df = pd.DataFrame({"user_id": np.arange(1, N_USERS + 1)})

# ---------------------------------------------------------------------------
# 1) hash 分流（稳定、均匀、可复现）
# ---------------------------------------------------------------------------
df["group"] = assign_groups(df["user_id"], split=0.5, seed="dy-guess-you-like-v1").values

# ---------------------------------------------------------------------------
# 2) 用户画像（与分流无关地独立生成 → 两组天然平衡，用于分层与平衡性检查）
# ---------------------------------------------------------------------------
df["platform"] = rng.choice(["Android", "iOS"], N_USERS, p=[0.55, 0.45])
df["city_tier"] = rng.choice([1, 2, 3], N_USERS, p=[0.30, 0.40, 0.30])
df["is_new_user"] = rng.binomial(1, 0.15, N_USERS)
df["app_version"] = rng.choice(["v7.2.0", "v7.2.1"], N_USERS, p=[0.60, 0.40])

# ---------------------------------------------------------------------------
# 3) 潜变量：单次曝光点击概率 q_i（logit 空间）
# ---------------------------------------------------------------------------
base_logit = logit(BASE_CTR)
u = rng.normal(0, 0.35, N_USERS)                                    # 用户异质性
platform_effect = np.where(df["platform"] == "Android", 0.10, -0.05)
new_user_effect = np.where(df["is_new_user"] == 1, 0.10, 0.0)
city_effect = np.where(df["city_tier"] == 1, 0.05,
                       np.where(df["city_tier"] == 3, -0.08, 0.0))
stable_effect = np.where(
    df["group"] == "treatment",
    np.where(df["platform"] == "Android", EFFECT_LOGIT["Android"], EFFECT_LOGIT["iOS"]),
    0.0,
)

# 实验前基线期的 q_i（不含任何实验效应——CUPED 协变量必须是实验前数据）
q_pre = sigmoid(base_logit + u + platform_effect + new_user_effect + city_effect)

# ---------------------------------------------------------------------------
# 4) user-day 曝光与点击（14 天实验期）——所有指标的源头
# ---------------------------------------------------------------------------
day_idx = np.arange(DAYS)
novelty = NOVELTY_LOGIT * np.exp(-day_idx / NOVELTY_HALFLIFE)       # 新奇效应按天衰减
is_treat = (df["group"] == "treatment").values.astype(float)

logit_q = (base_logit + u + platform_effect + new_user_effect + city_effect + stable_effect)[:, None]
logit_q = logit_q + is_treat[:, None] * novelty[None, :]            # 新奇效应只作用于实验组
q_day = sigmoid(logit_q)                                            # (N, DAYS)

expo_day = rng.poisson(EXPO_LAMBDA, size=(N_USERS, DAYS))           # (N, DAYS) 曝光次数
click_day = rng.binomial(expo_day, q_day)                           # (N, DAYS) 点击数

df["exposure_count"] = expo_day.sum(axis=1)
df["clicks_14d"] = click_day.sum(axis=1)
df["clicked"] = (df["clicks_14d"] > 0).astype(int)                  # 由点击数导出，口径自洽

# ---------------------------------------------------------------------------
# 5) 实验前 28 天基线：曝光数、点击数、CTR（CUPED 协变量 + 平衡性检查）
# ---------------------------------------------------------------------------
pre_expo = rng.poisson(EXPO_LAMBDA, size=(N_USERS, PRE_DAYS)).sum(axis=1)
pre_click = rng.binomial(pre_expo, q_pre)
df["hist_exposure_28d"] = pre_expo
df["hist_clicks_28d"] = pre_click
df["hist_ctr_28d"] = pre_click / np.maximum(pre_expo, 1)

# ---------------------------------------------------------------------------
# 6) 护栏与下游指标：挂在点击强度 + 用户异质性 + 组效应上
#    （不是独立采样，所以"是否恶化"是真信号）
# ---------------------------------------------------------------------------
z_click = (df["clicks_14d"] - df["clicks_14d"].mean()) / df["clicks_14d"].std()
treat_f = (df["group"] == "treatment").values.astype(float)

# 加购：点击越多越可能加购；大图带来的点击转化质量略低 → 组效应轻微为负
p_cart = sigmoid(logit(0.18) + 0.35 * u + 0.20 * z_click - 0.04 * treat_f)
df["added_to_cart"] = rng.binomial(1, p_cart)

# 下单：加购是强前置条件
p_order = sigmoid(logit(0.08) + 0.45 * u + 0.30 * z_click + 0.90 * df["added_to_cart"]
                  - 0.05 * treat_f)
df["placed_order"] = rng.binomial(1, p_order)

# GMV：只有下单用户有金额，客单价随城市层级上浮
aov_base = np.where(df["city_tier"] == 1, 168.0, np.where(df["city_tier"] == 2, 121.0, 86.0))
df["gmv"] = np.where(df["placed_order"] == 1,
                     aov_base * rng.lognormal(0, 0.45, N_USERS), 0.0).round(2)

# 人均单次停留时长：点击数越多停留越长
df["session_time_avg"] = np.clip(rng.normal(185 + 18 * z_click, 42, N_USERS), 5, None).round(1)

# 负反馈：曝光/点击越多暴露机会越多，大图更容易被误触"不感兴趣"
p_fb = sigmoid(logit(0.015) + 0.25 * u + 0.22 * z_click + 0.12 * treat_f)
df["negative_feedback"] = rng.binomial(1, p_fb)

# ---------------------------------------------------------------------------
# 7) 每日指标：由 user-day 明细汇总（可与用户级数据逐项对账）
# ---------------------------------------------------------------------------
daily_rows = []
for d in range(DAYS):
    expo_d, click_d = expo_day[:, d], click_day[:, d]
    for g in ["control", "treatment"]:
        m = (df["group"] == g).values
        users_d = int((expo_d[m] > 0).sum())
        expo_s = int(expo_d[m].sum())
        click_s = int(click_d[m].sum())
        click_users = int((click_d[m] > 0).sum())
        daily_rows.append({
            "day": d + 1, "group": g,
            "exposed_users": users_d, "exposures": expo_s, "clicks": click_s,
            "ctr": click_s / expo_s if expo_s else np.nan,               # 曝光级 CTR
            "click_users": click_users,
            "user_ctr": click_users / users_d if users_d else np.nan,    # 当日点击渗透率
        })
daily = pd.DataFrame(daily_rows)

# ---------------------------------------------------------------------------
# 8) 落盘
# ---------------------------------------------------------------------------
data_dir = ROOT / "data"
data_dir.mkdir(exist_ok=True)
df.to_csv(data_dir / "simulated_users.csv", index=False)
daily.to_csv(data_dir / "simulated_daily_metrics.csv", index=False)

# ---------------------------------------------------------------------------
# 9) 自检 + 关键口径打印
# ---------------------------------------------------------------------------
assert ((df["clicked"] == 0) & (df["clicks_14d"] > 0)).sum() == 0, "clicked 与 clicks_14d 不一致"
assert ((df["clicked"] == 1) & (df["clicks_14d"] == 0)).sum() == 0, "clicked 与 clicks_14d 不一致"
assert daily["clicks"].sum() == df["clicks_14d"].sum(), "每日点击数无法加总回用户级"
assert daily["exposures"].sum() == df["exposure_count"].sum(), "每日曝光无法加总回用户级"

g = df.groupby("group")
summary = pd.DataFrame({
    "n": g.size(),
    "曝光数": g["exposure_count"].sum(),
    "点击数": g["clicks_14d"].sum(),
    "曝光级CTR": g["clicks_14d"].sum() / g["exposure_count"].sum(),
    "点击用户": g["clicked"].sum(),
    "点击渗透率": g["clicked"].mean(),
    "加购率": g["added_to_cart"].mean(),
    "下单率": g["placed_order"].mean(),
    "人均GMV": g["gmv"].mean(),
    "停留时长": g["session_time_avg"].mean(),
    "负反馈率": g["negative_feedback"].mean(),
    "历史CTR": g["hist_ctr_28d"].mean(),
})
print("=== 分组指标总览 ===")
print(summary.T.round(4).to_string())
print()
print("口径一致性检查：clicked 与 clicks_14d 完全自洽；每日指标可加总回用户级 ✓")
print("点击渗透率提升：%.2f pp；曝光级 CTR 提升：%.3f pp (相对 %.1f%%)" % (
    (summary.loc["treatment", "点击渗透率"] - summary.loc["control", "点击渗透率"]) * 100,
    (summary.loc["treatment", "曝光级CTR"] - summary.loc["control", "曝光级CTR"]) * 100,
    (summary.loc["treatment", "曝光级CTR"] / summary.loc["control", "曝光级CTR"] - 1) * 100,
))
print()
print("分平台点击渗透率：")
print(df.groupby(["platform", "group"])["clicked"].mean().unstack().round(4).to_string())
print()
print("已生成: %s (%d 行)" % (data_dir / "simulated_users.csv", len(df)))
print("已生成: %s (%d 行)" % (data_dir / "simulated_daily_metrics.csv", len(daily)))
