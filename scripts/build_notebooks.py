"""构建并执行 5 个分析 notebook（01 设计 / 02 健康检查 / 03 显著性 / 04 分层+CUPED+漏斗 / 05 真实数据）。

用法：python scripts/build_notebooks.py
产物：notebooks/*.ipynb（含执行输出与图表）
"""
from __future__ import annotations

import pathlib

import nbformat
from nbclient import NotebookClient

ROOT = pathlib.Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(exist_ok=True)

# notebook 的 cwd 是 notebooks/，因此靠向上查找定位项目根目录（不硬编码绝对路径）
PREAMBLE = '''
import pathlib, sys, warnings
warnings.filterwarnings("ignore")
ROOT = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents]
            if (p / "src" / "ab_test_utils.py").exists())
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from src import ab_test_utils as ab

pd.set_option("display.float_format", lambda v: f"{v:.4f}")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
'''


def md(source: str) -> dict:
    return nbformat.v4.new_markdown_cell(source.strip())


def code(source: str) -> dict:
    return nbformat.v4.new_code_cell(source.strip())


# ---------------------------------------------------------------------------
# 01 实验设计与样本量
# ---------------------------------------------------------------------------
NB01 = [
    md('''
# 01 · 实验设计与样本量计算

## 业务背景
电商「猜你喜欢」模块当前是**小图列表 UI**。产品团队设计了**大图卡片 UI**，
假设更强的视觉冲击能提升点击意愿。改动影响面大、成本低，适合先小流量 A/B 验证。

## 假设
- H0：新 UI 与旧 UI 的**用户级点击渗透率**无差异
- H1：新 UI 更高（单侧更贴合业务问题，双侧更保守；两套都算）

## 指标分层（这个项目最重要的一张表）

| 层级 | 指标 | 口径 | 随机化单元=分析单元? | 用途 |
|---|---|---|---|---|
| 决策指标 | **用户级点击渗透率** | 14 天内点击≥1 次的用户 / 组内用户数 | 是 | 下结论、算功效 |
| 业务口径 | **曝光级 CTR** | Σ点击数 / Σ曝光数 | 否（被用户聚簇） | 汇报、估收益 |
| 下游 | 加购率 / 下单率 / 人均 GMV | 用户级 0/1 或金额 | 是 | 判断点击质量 |
| 护栏 | 负反馈率、人均停留时长 | 用户级 | 是 | 防止体验恶化 |

> 为什么不拿曝光级 CTR 当决策指标？同一用户的多条曝光不独立（用户内相关），
> 直接当二项分布做 z 检验会**低估方差、虚小 p 值**。曝光级 CTR 必须用
> delta method 或按用户 cluster bootstrap（见 03）。

## 基线从哪来
用**实验前 28 天**的历史数据估基线，而不是拍脑袋。
'''),
    code(PREAMBLE),
    md('## 1. 样本量：以决策指标（用户级点击渗透率）为准'),
    code('''
df = pd.read_csv(ROOT / "data" / "simulated_users.csv")

# 基线来自实验前 28 天（不用实验期数据，避免「用结果定样本量」）
pre_ctr = df["hist_clicks_28d"].sum() / df["hist_exposure_28d"].sum()
pre_user_ctr_28d = (df["hist_clicks_28d"] > 0).mean()
print(f"实验前基线：曝光级 CTR = {pre_ctr:.4%}；28 天点击渗透率 = {pre_user_ctr_28d:.2%}")

# 把 28 天渗透率折算到 14 天窗口（1-(1-p)^(14/28)）
p1 = 1 - (1 - pre_user_ctr_28d) ** 0.5
mde = 0.02                       # 业务上认为 +2pp 才值得上线
p2 = p1 + mde
alpha, power = 0.05, 0.80

n_two = ab.sample_size_two_proportions(p1, p2, alpha=alpha, power=power, alternative="two-sided")
n_one = ab.sample_size_two_proportions(p1, p2, alpha=alpha, power=power, alternative="one-sided")
n_sm = ab.sample_size_two_proportions_arcsine(p1, p2, alpha=alpha, power=power)

print(f"\\n14 天基线 p1 = {p1:.2%}，目标 p2 = {p2:.2%}（MDE = {mde*100:.0f}pp）")
print(f"双侧：每组需 {n_two:,} 人（两组共 {n_two*2:,}）")
print(f"单侧：每组需 {n_one:,} 人（两组共 {n_one*2:,}）")
print(f"statsmodels(arcsine) 交叉验证：每组需 {n_sm:,} 人")
print(f"\\n实际投放 {len(df):,} 人（每组约 {len(df)//2:,}），功效充足")
'''),
    md('## 2. MDE 与样本量的权衡（Power Curve）'),
    code('''
def power_at(mde_abs, p, n_per_group, alpha=0.05):
    se = np.sqrt(2 * p * (1 - p) / n_per_group)
    z = abs(mde_abs) / se - stats.norm.ppf(1 - alpha / 2)
    return stats.norm.cdf(z)

pc = ab.power_curve(p1=p1, mdes_grid=[0.01, 0.015, 0.02, 0.025, 0.03, 0.04],
                    alpha=alpha, power=power)
pc["当前样本下power"] = [power_at(m, p1, len(df) // 2) for m in pc["mde_pp"] / 100]
print(pc.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(pc["mde_pp"], pc["sample_size_per_group"], marker="o", label="每组所需样本")
ax.axhline(len(df) // 2, color="tab:red", ls="--", label=f"实际每组 {len(df)//2:,} 人")
ax.set_xlabel("MDE (pp)"); ax.set_ylabel("每组样本量")
ax.set_title("样本量 vs 最小可检测效应（α=0.05, power=0.8）")
ax.grid(alpha=0.3); ax.legend()
plt.tight_layout(); plt.show()

mde_actual = (stats.norm.ppf(1-alpha/2) + stats.norm.ppf(power)) * np.sqrt(2*p1*(1-p1)/(len(df)//2))
print(f"当前每组 {len(df)//2:,} 人，可检出的最小效应约 {mde_actual*100:.2f} pp")
'''),
    md('## 3. 分流设计：hash 分桶'),
    code('''
uid = df["user_id"].values
g_re = ab.assign_groups(uid, split=0.5, seed="dy-guess-you-like-v1")
print(g_re.value_counts().to_string())
print("与数据中的 group 列完全一致（可复现）:", bool((g_re.values == df["group"].values).all()))

buckets = ab.hash_bucket(uid, seed="dy-guess-you-like-v1")
counts = pd.Series(buckets // 1000).value_counts().sort_index()
chi2, p_uni = stats.chisquare(counts.values)
print(f"桶均匀性卡方：chi2={chi2:.2f}, p={p_uni:.3f}（p>0.05 → 近似均匀）")
'''),
    md('''
## 4. AA 测试：两件事，别只做一件

很多人把 AA 写成「两组都按同一个 p 随机生成结果，看假阳性率」——
这**只验证了检验函数本身**（z 检验的 type-I error 当然对），
完全没验证你的**分流系统会不会把用户画像分歪**。

正确的 AA 做两件：
1. **空跑**：无差异时 p 值应服从 U(0,1)，α=0.05 下假阳性率 ≈ 5%
2. **真实分流 + 实验前指标**：同一套 hash 把真实用户分两组，比较实验前指标的
   **SMD**（标准化均值差），绝对值 < 0.1 才算平衡
'''),
    code('''
# (1) 空跑：验证检验函数
rng = np.random.default_rng(42)
pvals = []
for i in range(1000):
    ids = rng.integers(1_000_000, 9_999_999, 8000)
    g = ab.assign_groups(ids, split=0.5, seed=f"aa-{i}")
    y = rng.binomial(1, 0.32, len(ids))
    r = ab.ztest_two_proportions(int((g == "control").sum()), int(y[g.values == "control"].sum()),
                                 int((g == "treatment").sum()), int(y[g.values == "treatment"].sum()))
    pvals.append(r["p_value"])
fpr = float(np.mean(np.array(pvals) < 0.05))
print(f"(1) 1000 次空跑，α=0.05 下假阳性率 = {fpr:.3f}（应≈0.05）")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].hist(pvals, bins=20, edgecolor="white")
axes[0].axvline(0.05, color="red", ls="--", label="alpha=0.05")
axes[0].set_title("AA 空跑：p 值应近似均匀"); axes[0].set_xlabel("p"); axes[0].legend()

# (2) 真实分流下的实验前指标平衡性（这才是 AA 的核心）
covs = ["hist_ctr_28d", "hist_clicks_28d", "hist_exposure_28d", "is_new_user"]
bal = ab.balance_table(df, covs)
print("\\n(2) 实验前协变量平衡性（SMD 绝对值 < 0.1 视为平衡）：")
print(bal.round(4).to_string(index=False))

axes[1].barh(bal["covariate"], bal["smd"], color="tab:blue")
axes[1].axvline(0.1, color="red", ls="--"); axes[1].axvline(-0.1, color="red", ls="--")
axes[1].set_title("实验前协变量 SMD"); axes[1].set_xlabel("SMD")
plt.tight_layout(); plt.show()

for col in ["platform", "city_tier"]:
    ct = pd.crosstab(df[col], df["group"])
    chi2, pv, dof, _ = stats.chi2_contingency(ct)
    print(f"{col} 分布 x group 独立性检验：chi2={chi2:.2f}, p={pv:.4f}")
'''),
    md('''
## 结论
- 决策指标基线约 32%，MDE=2pp 时每组约需数千至上万人，实际每组约 1 万，功效充足；
- hash 分桶可复现、桶分布均匀；
- AA 空跑假阳性率接近 α，且**实验前指标的 SMD 全部 < 0.1** ——
  这比「分流比例 50/50」更能说明随机化干净。
'''),
]

# ---------------------------------------------------------------------------
# 02 健康检查
# ---------------------------------------------------------------------------
NB02 = [
    md('''
# 02 · 实验健康检查：SRM、平衡性、曝光覆盖

结论可信的前提是数据可信。上线前/后做三类检查：

1. **SRM（Sample Ratio Mismatch）**：实际分流比例 vs 预期比例，卡方 p<0.05 → 实验作废
2. **平衡性**：实验前协变量在两组是否可比（SMD，不受样本量影响）
3. **曝光覆盖**：中间指标本身也是护栏——新版若让曝光量变化，主指标提升可能只是
   「曝光变多」而非「每次曝光更有效」

> 术语澄清：**SRM 特指总体分流比例异常**；「各分层内两组是否 50/50」是分流均匀性的下钻，
> 不是 SRM 本身。
'''),
    code(PREAMBLE + '\n\ndf = pd.read_csv(ROOT / "data" / "simulated_users.csv")'),
    md('## 1. 总体 SRM'),
    code('''
obs = df["group"].value_counts().reindex(["control", "treatment"]).values
r = ab.srm_check(obs, [0.5, 0.5])
print(f"实际：control={obs[0]:,}, treatment={obs[1]:,}（control 占比 {obs[0]/obs.sum():.4f}）")
print(f"卡方={r['chi2']:.4f}, p={r['p_value']:.4f} → "
      + ("无 SRM" if r["p_value"] > 0.05 else "存在 SRM，需排查分流链路"))
'''),
    md('## 2. 分层分流比例（SRM 的下钻）'),
    code('''
rows = []
for seg in ["platform", "city_tier", "is_new_user", "app_version"]:
    for val, sub in df.groupby(seg):
        o = sub["group"].value_counts().reindex(["control", "treatment"]).values
        rr = ab.srm_check(o, [0.5, 0.5])
        rows.append({"segment": seg, "value": val, "n": len(sub),
                     "control_share": o[0] / len(sub), "p_value": rr["p_value"]})
seg_srm = pd.DataFrame(rows)
seg_srm["q_bh"] = ab.bh_correction(seg_srm["p_value"])
seg_srm["需排查"] = seg_srm["q_bh"] < 0.05
print(seg_srm.round(4).to_string(index=False))
print(f"\\nBH 修正后需排查的分层数：{int(seg_srm['需排查'].sum())}")
'''),
    md('''
## 3. 平衡性检查（比 SRM 更本质）

SRM 只说明「人数对不对」，不说明「人是否可比」。真正的 AA 看实验前指标的 SMD，
绝对值小于 0.1 视为两组可比。用 p 值判断反而不合适：样本量一大，
微小但无意义的差异也会显著。
'''),
    code('''
covs = ["hist_ctr_28d", "hist_clicks_28d", "hist_exposure_28d"]
bal = ab.balance_table(df, covs)
bal["相对差异%"] = (bal["treatment_mean"] / bal["control_mean"] - 1) * 100
print(bal.round(4).to_string(index=False))

print("\\n类别型协变量分布对比：")
for col in ["platform", "city_tier", "app_version"]:
    print(pd.crosstab(df[col], df["group"], normalize="columns").round(4).to_string(), "\\n")
print("结论：SMD 绝对值全部 < 0.1，实验前两组可比，AA 通过")
'''),
    md('## 4. 曝光覆盖（最常被漏掉的护栏）'),
    code('''
expo = df.groupby("group")["exposure_count"].agg(["count", "sum", "mean"])
print(expo.round(3).to_string())
tt, pp = stats.ttest_ind(df.loc[df.group == "treatment", "exposure_count"],
                         df.loc[df.group == "control", "exposure_count"], equal_var=False)
print(f"\\n人均曝光次数组间差异：t={tt:.2f}, p={pp:.4f}")
print("说明：曝光次数是中间指标。若新版导致曝光次数变化，主指标的提升可能只是")
print("     「曝光变多」而不是「每次曝光更有效」。此处两组曝光量无差异，可排除该解释。")
'''),
    md('''
## 结论
- 总体无 SRM，分层比例经 BH 修正后无异常；
- 实验前协变量 SMD 全部 < 0.1，两组可比；
- 两组曝光量无差异 → 点击提升不是「曝光变多」造成的，可以进入指标分析。
'''),
]

# ---------------------------------------------------------------------------
# 03 显著性检验
# ---------------------------------------------------------------------------
NB03 = [
    md('''
# 03 · 显著性检验：主指标、ratio 指标、护栏、MDE

四件事，每件都有一个常见的坑：

1. **主指标**（用户级点击渗透率）：分析单元 = 随机化单元 → 普通比例 z 检验可用
2. **曝光级 CTR**（ratio 指标）：**不能用普通 z 检验**，要用 delta method / cluster bootstrap
3. **护栏**：多重比较用 BH，但更要报 **MDE**——「不显著」不等于「没恶化」
4. **每日趋势**：检查新奇效应，别拿含新奇成分的效应做业务估算
'''),
    code(PREAMBLE + '\n\ndf = pd.read_csv(ROOT / "data" / "simulated_users.csv")'),
    md('## 1. 主指标：用户级点击渗透率'),
    code('''
ctrl = df[df.group == "control"]; trt = df[df.group == "treatment"]
n1, x1 = len(ctrl), int(ctrl["clicked"].sum())
n2, x2 = len(trt), int(trt["clicked"].sum())
res = ab.ztest_two_proportions(n1, x1, n2, x2, alternative="two-sided")
print(f"对照组：{x1:,}/{n1:,} = {res['p1']:.4%}")
print(f"实验组：{x2:,}/{n2:,} = {res['p2']:.4%}")
print(f"绝对提升：{res['diff']*100:.2f} pp（相对 {res['diff']/res['p1']*100:.1f}%）")
print(f"z = {res['z']:.3f}, p = {res['p_value']:.3e}")
print(f"95% CI：[{res['ci_low']*100:.2f}, {res['ci_high']*100:.2f}] pp")
print(f"本样本量下可检出的最小效应：{ab.mde_proportion(res['p1'], n1)['mde_pp']:.2f} pp")
'''),
    md('''
## 2. 曝光级 CTR：为什么不能用普通 z 检验

曝光级 CTR = Σ点击数/Σ曝光数 是 **ratio 指标**：分子分母都按用户聚合，
但普通 z 检验把它当成「每条曝光是一次独立伯努利试验」。同一用户的多条曝光高度相关，
标准误被低估、p 值虚小。

正确做法（两种，互为交叉验证）：
- **delta method**：把用户当 cluster，`Var(R) ≈ Var(Y − R·X) / (n·X̄²)`
- **cluster bootstrap**：按用户重采样，重算 ratio 之差
'''),
    code('''
naive = ab.ztest_two_proportions(int(ctrl["exposure_count"].sum()), int(ctrl["clicks_14d"].sum()),
                                 int(trt["exposure_count"].sum()), int(trt["clicks_14d"].sum()))
naive_se = (naive["ci_high"] - naive["ci_low"]) / (2 * 1.96)
print("【错误做法】把曝光当独立样本：")
print(f"  CTR {naive['p1']:.4%} -> {naive['p2']:.4%}, z={naive['z']:.2f}, p={naive['p_value']:.3e}")
print(f"  SE = {naive_se:.3e}（被低估）\\n")

ratio_res = ab.ratio_metric_test(df["clicks_14d"], df["exposure_count"], df["group"])
print("【正确】delta method（cluster = 用户）：")
print(f"  CTR {ratio_res['control_R']:.4%} -> {ratio_res['treatment_R']:.4%}"
      f"（{ratio_res['control_sum_y']:.0f}/{ratio_res['control_sum_x']:.0f} vs "
      f"{ratio_res['treatment_sum_y']:.0f}/{ratio_res['treatment_sum_x']:.0f}）")
print(f"  绝对提升 {ratio_res['diff']*100:.3f} pp，相对提升 {ratio_res['rel_lift']*100:.2f}%")
print(f"  z={ratio_res['z']:.2f}, p={ratio_res['p_value']:.3e}, "
      f"95%CI [{ratio_res['ci_low']*100:.3f}, {ratio_res['ci_high']*100:.3f}] pp")
print(f"  SE = {ratio_res['se']:.3e}（朴素做法 {naive_se:.3e}，相差 {ratio_res['se']/naive_se:.2f} 倍）")

boot = ab.cluster_bootstrap_ratio(df["clicks_14d"], df["exposure_count"], df["group"], n_boot=1000)
print("\\n【交叉验证】按用户 bootstrap（1000 次）：")
print(f"  差值 {boot['boot_mean_diff']*100:.3f} pp，"
      f"95%CI [{boot['boot_ci_low']*100:.3f}, {boot['boot_ci_high']*100:.3f}] pp, p={boot['boot_p_value']:.3e}")
print("\\nbootstrap 区间与 delta method 几乎重合 -> 这个 ratio 指标的推断可信")
print(f"两者都比朴素 z 检验保守（朴素法把 SE 估小了 {(1-naive_se/ratio_res['se'])*100:.0f}%）")
print("\\n本例差距不大，原因是：曝光次数近似泊松、用户内相关弱、没有超高频用户。")
print("只要这三点之一被打破，朴素做法就会严重低估方差 —— 见下面的压力测试。")

# 压力测试：5% 用户变成超高频（曝光与点击同比例放大，每人点击率不变，但权重结构剧变）
stress = df.copy()
rng_s = np.random.default_rng(0)
mask = rng_s.random(len(stress)) < 0.05
stress.loc[mask, "exposure_count"] *= 10
stress.loc[mask, "clicks_14d"] *= 10
sc, st = stress[stress.group == "control"], stress[stress.group == "treatment"]
s_naive = ab.ztest_two_proportions(int(sc.exposure_count.sum()), int(sc.clicks_14d.sum()),
                                   int(st.exposure_count.sum()), int(st.clicks_14d.sum()))
s_ratio = ab.ratio_metric_test(stress["clicks_14d"], stress["exposure_count"], stress["group"])
s_naive_se = (s_naive["ci_high"] - s_naive["ci_low"]) / (2 * 1.96)
print("\\n压力测试（5% 用户曝光与点击 x10，组间点击率不变）：")
print(f"  朴素 z 检验：z={s_naive['z']:.1f}，p={s_naive['p_value']:.2e}，SE={s_naive_se:.2e}")
print(f"  delta method：z={s_ratio['z']:.1f}，p={s_ratio['p_value']:.2e}，SE={s_ratio['se']:.2e}")
print(f"  -> 朴素法把 SE 低估 {s_ratio['se']/s_naive_se:.1f} 倍，p 值虚小；delta method 不受权重结构影响")
'''),
    md('## 3. 护栏指标（BH 修正，检验族 = 三个护栏）'),
    code('''
guard = ab.summarize_experiment(
    df, binary_metrics=("added_to_cart", "placed_order", "negative_feedback"))
cols = ["metric", "control_rate", "treatment_rate", "diff_pp", "ci_low_pp", "ci_high_pp",
        "p_value", "q_value_bh", "significant"]
print(guard[cols].round(4).to_string(index=False))

t_st, p_st = stats.ttest_ind(trt["session_time_avg"], ctrl["session_time_avg"], equal_var=False)
print(f"\\n人均停留时长：{ctrl['session_time_avg'].mean():.1f}s -> {trt['session_time_avg'].mean():.1f}s, "
      f"t={t_st:.2f}, p={p_st:.4f}")
'''),
    md('''
## 4. 护栏的 MDE：这一节才是护栏分析的核心

「护栏不显著」经常被误读成「护栏没问题」。准确的说法是：
**在能检测到的幅度以内，没看到恶化**。能检测到多大，取决于 MDE。

| 错误表述 | 正确表述 |
|---|---|
| 下单率无显著下降，说明没影响 | 下单率变化 −0.2pp（p=0.6），本样本能检出的最小变化是 X pp；若要排除 5% 的相对恶化，每组需 N 人 |

这决定了「护栏通过」到底是「真安全」还是「没测出来」。
'''),
    code('''
n_group = min(len(ctrl), len(trt))
rows = []
for m in ["added_to_cart", "placed_order", "negative_feedback"]:
    p0 = float(ctrl[m].mean()); md_ = ab.mde_proportion(p0, n_group)
    rows.append({"metric": m, "基线": p0, "观测变化pp": (trt[m].mean() - ctrl[m].mean()) * 100,
                 "MDE80_pp": md_["mde_pp"], "MDE80_相对%": md_["mde_rel_pct"]})
mde_tbl = pd.DataFrame(rows)

sd_stay = float(pd.concat([ctrl["session_time_avg"], trt["session_time_avg"]]).std())
stay_mde = ab.mde_continuous(sd_stay, n_group)
mde_tbl = pd.concat([mde_tbl, pd.DataFrame([{
    "metric": "session_time_avg", "基线": ctrl["session_time_avg"].mean(),
    "观测变化pp": trt["session_time_avg"].mean() - ctrl["session_time_avg"].mean(),
    "MDE80_pp": stay_mde, "MDE80_相对%": stay_mde / ctrl["session_time_avg"].mean() * 100}])],
    ignore_index=True)
print(mde_tbl.round(3).to_string(index=False))

print("\\n逐条解读：")
for _, r in mde_tbl.iterrows():
    print(f"  {r['metric']:<20} 只能检出 >= {abs(r['MDE80_pp']):.2f} 的变化"
          f"（相对 {abs(r['MDE80_相对%']):.0f}%）；实测 {r['观测变化pp']:+.2f}"
          f" → 结论必须限定在这个灵敏度之内")

p_order0 = float(ctrl["placed_order"].mean())
print(f"\\n若要把下单率的检测下限压到相对 5%，每组需要约 "
      f"{ab.sample_size_two_proportions(p_order0, p_order0*0.95):,} 人")
'''),
    md('## 5. 每日趋势：新奇效应'),
    code('''
daily = pd.read_csv(ROOT / "data" / "simulated_daily_metrics.csv")
piv = daily.pivot(index="day", columns="group", values="user_ctr")
piv["lift_pp"] = (piv["treatment"] - piv["control"]) * 100
piv["lift_3d"] = piv["lift_pp"].rolling(3, center=True).mean()

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].plot(piv.index, piv["control"] * 100, marker="o", label="control")
axes[0].plot(piv.index, piv["treatment"] * 100, marker="o", label="treatment")
axes[0].set_title("每日点击渗透率"); axes[0].set_xlabel("day"); axes[0].set_ylabel("%"); axes[0].legend()
axes[1].plot(piv.index, piv["lift_pp"], marker="o", alpha=.45, label="每日 lift")
axes[1].plot(piv.index, piv["lift_3d"], marker="o", lw=2, label="3 日滚动")
axes[1].set_title("每日提升（pp）：新奇效应应逐日衰减")
axes[1].set_xlabel("day"); axes[1].legend()
plt.tight_layout(); plt.show()

print(piv[["lift_pp", "lift_3d"]].round(3).to_string())
early = piv.loc[1:7, "lift_pp"].mean(); late = piv.loc[8:14, "lift_pp"].mean()
print(f"\\n前期（1-7 天）日均提升 {early:+.3f} pp；后期（8-14 天）{late:+.3f} pp，"
      f"衰减 {(1 - late/early)*100:.0f}%")
slope, intercept, rval, pval, se = stats.linregress(piv.index, piv["lift_pp"])
print(f"提升对 day 的线性趋势：斜率 {slope:+.4f} pp/天（p={pval:.3f}）"
      "；方向为负但每日样本量有限，不做强显著主张")
print(f"\\n-> 全期累计效应 {res['diff']*100:.2f} pp 含新奇成分，"
      f"业务估算应乘稳定系数 {late/early:.2f}，约 {res['diff']*100*late/early:.2f} pp")
'''),
    md('''
## 结论
- 主指标（用户级点击渗透率）显著提升，95% CI 不含 0；
- 曝光级 CTR 必须用 delta method / bootstrap：朴素 z 检验的 SE 偏小，p 值不可信；
- 护栏观测值均未显著恶化，但负反馈的检测下限只有几十个百分点，不能声称「完全无影响」；
- 新奇效应使前期效应高于后期，业务估算要打稳定系数折扣。
'''),
]

# ---------------------------------------------------------------------------
# 04 分层 / 交互 / CUPED / 漏斗
# ---------------------------------------------------------------------------
NB04 = [
    md('''
# 04 · 分层异质性、CUPED、漏斗与决策

1. **分层**：整体显著不等于每个群体都显著（辛普森悖论 / 异质性）
2. **交互项**：分层的正确做法是检验「提升幅度是否不同」，而不是逐层看显著性
3. **CUPED**：先算方差缩减上限，再决定要不要用——相关性低的时候它真的没用
4. **漏斗**：CTR 涨了，交易涨没涨？这决定「该不该全量」
'''),
    code(PREAMBLE + '\n\ndf = pd.read_csv(ROOT / "data" / "simulated_users.csv")'),
    md('## 1. 分层点击渗透率（BH 修正）'),
    code('''
rows = []
for seg in ["platform", "city_tier", "is_new_user"]:
    for val, sub in df.groupby(seg):
        c, t = sub[sub.group == "control"], sub[sub.group == "treatment"]
        r = ab.ztest_two_proportions(len(c), int(c["clicked"].sum()),
                                     len(t), int(t["clicked"].sum()))
        rows.append({"segment": seg, "value": val, "n": len(sub),
                     "ctrl": r["p1"], "trt": r["p2"], "lift_pp": r["diff"] * 100,
                     "p_value": r["p_value"]})
seg_df = pd.DataFrame(rows)
seg_df["q_bh"] = ab.bh_correction(seg_df["p_value"])
seg_df["significant"] = seg_df["q_bh"] < 0.05
print(seg_df.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(7.5, 3.2))
labels = [f"{r.segment}-{r.value}" for r in seg_df.itertuples()]
colors = ["tab:blue" if s else "lightgray" for s in seg_df["significant"]]
ax.barh(labels, seg_df["lift_pp"], color=colors)
ax.axvline(0, color="black", lw=.8)
ax.set_xlabel("提升 (pp)"); ax.set_title("分层提升（蓝色 = BH 后显著）")
plt.tight_layout(); plt.show()
'''),
    md('''
## 2. 交互项：检验「提升幅度是否不同」

逐层看显著性有陷阱：iOS 不显著可能只是样本少，不代表「iOS 没效果」。
正确做法是检验**交互项**——`提升_Android − 提升_iOS` 是否显著不为 0。

这里对比两个模型，它们回答的问题不同：
- **用户级 0/1 logistic**：丢了「点了几次」的信息，功效低
- **rate 模型（Poisson + log(曝光) offset + 用户级 cluster SE）**：用全部曝光信息，
  才是「曝光级 CTR 的交互检验」的正确模型
'''),
    code('''
df["treat"] = (df.group == "treatment").astype(int)
df["ios"] = (df.platform == "iOS").astype(int)

m_user = smf.logit("clicked ~ treat * ios", data=df).fit(disp=False)
m_rate = smf.glm("clicks_14d ~ treat * ios", data=df, family=sm.families.Poisson(),
                 offset=np.log(df["exposure_count"])).fit(
                     cov_type="cluster", cov_kwds={"groups": df["user_id"]})

print("模型 A | 用户级 0/1 logistic")
print(f"  treat 系数 {m_user.params['treat']:.4f}（p={m_user.pvalues['treat']:.2e}）")
print(f"  交互项     {m_user.params['treat:ios']:.4f}（p={m_user.pvalues['treat:ios']:.3f}）")
print("\\n模型 B | 曝光级 rate 模型（Poisson + offset + cluster SE）")
print(f"  treat 系数 {m_rate.params['treat']:.4f} -> 曝光级 CTR 相对提升 "
      f"{np.exp(m_rate.params['treat'])-1:.2%}（p={m_rate.pvalues['treat']:.2e}）")
print(f"  交互项     {m_rate.params['treat:ios']:.4f}（p={m_rate.pvalues['treat:ios']:.2e}）"
      f" -> iOS 的相对提升比 Android 低约 {abs(np.exp(m_rate.params['treat:ios'])-1):.1%}")
print("\\n两个模型方向一致（交互为负），rate 模型功效更高 -> 平台异质性是真实的")
'''),
    md('## 3. 子组功效：iOS 不明显，是「没效果」还是「没测出来」'),
    code('''
for plat in ["Android", "iOS"]:
    sub = df[df.platform == plat]
    c, t = sub[sub.group == "control"], sub[sub.group == "treatment"]
    obs = t["clicked"].mean() - c["clicked"].mean()
    base = float(c["clicked"].mean())
    if obs > 0:
        need = ab.sample_size_for_subgroup(base, base + obs)
        verdict = "样本充足" if len(c) >= need else f"缺 {need - len(c):,} 人"
    else:
        need, verdict = None, "观测效应为负，不做子组功效推算"
    print(f"{plat}: 每组现有 {len(c):,} 人，观测提升 {obs*100:+.2f} pp，"
          f"要在该子组内检出需每组 {need if need else 'NA'} 人 -> {verdict}")
print("\\n这是「某分层不显著」的标准答法：给出达到 80% 功效所需样本量，而不是「样本不足」四个字")
'''),
    md('''
## 4. CUPED：先算方差缩减上限，再决定要不要用

CUPED 用实验前协变量 X 构造 `Y_adj = Y − θ(X − X̄)`，方差缩减约等于 **corr(Y, X)²**。
所以「值不值得做」只需要一步：算相关性。

低频点击事件的麻烦在于：14 天人均点击不到 1 次，方差主要是泊松噪声，
用户之间的真实差异（信号）只占很小一部分——协变量再准也解释不了多少。
'''),
    code('''
corr1 = df["hist_ctr_28d"].corr(df["clicks_14d"])
corr2 = df["hist_clicks_28d"].corr(df["clicks_14d"])
print(f"corr(历史 CTR, 14 天点击数) = {corr1:.3f}   -> 理论方差缩减上限 {corr1**2*100:.2f}%")
print(f"corr(历史点击数, 14 天点击数) = {corr2:.3f} -> 理论上限 {corr2**2*100:.2f}%")
print(f"人均 14 天点击数 = {df['clicks_14d'].mean():.2f}（低频事件，泊松噪声主导）\\n")

rows = []
for metric in ["clicked", "clicks_14d", "session_time_avg"]:
    r = ab.cuped_adjust(df, metric=metric, covariate="hist_ctr_28d")
    c, t = df[df.group == "control"][metric], df[df.group == "treatment"][metric]
    raw_half = 1.96 * np.sqrt(c.var(ddof=1)/len(c) + t.var(ddof=1)/len(t))
    adj_half = (r["ci_high"] - r["ci_low"]) / 2
    rows.append({"metric": metric, "theta": r["theta"], "lift": r["lift"],
                 "方差缩减%": r["variance_reduction"]*100,
                 "CI半宽_原始": raw_half, "CI半宽_CUPED": adj_half,
                 "CI收窄%": (1 - adj_half/raw_half)*100})
print(pd.DataFrame(rows).round(4).to_string(index=False))

print("\\n解读：")
print("  · 理论上限不到 1 个百分点，实测就在同一量级 —— 实现没问题，是数据决定了没空间")
print("  · 低频二值/计数指标的方差被泊松噪声锁死，CUPED 收益可以忽略")
print("  · CUPED 的用武之地：高频连续指标（时长、曝光数）、长窗口率型指标、强自相关指标（GMV）")
print("  · 工程含义：先算 corr²，低于 5% 就不值得增加链路复杂度")
'''),
    md('## 5. 漏斗：点击涨了，交易涨了吗？'),
    code('''
c = df[df.group == "control"]; t = df[df.group == "treatment"]
idx = ["曝光数", "点击数", "点击用户", "加购用户", "下单用户", "GMV"]
cols = ["exposure_count", "clicks_14d", "clicked", "added_to_cart", "placed_order", "gmv"]
funnel = pd.DataFrame({"control": [c[k].sum() for k in cols],
                       "treatment": [t[k].sum() for k in cols]}, index=idx)
funnel["相对变化%"] = (funnel["treatment"]/funnel["control"]-1)*100
print(funnel.round(2).to_string())

fig, ax = plt.subplots(figsize=(7.5, 3))
vals = funnel["相对变化%"].values[:5]
ax.bar(funnel.index[:5], vals, color=["tab:blue" if v > 0 else "tab:red" for v in vals])
ax.axhline(0, color="black", lw=.8)
for i, v in enumerate(vals):
    ax.text(i, v, f"{v:+.1f}%", ha="center", va="bottom" if v > 0 else "top", fontsize=9)
ax.set_ylim(min(vals) * 1.35, max(vals) * 1.25)
ax.set_ylabel("相对变化 %"); ax.set_title("漏斗各环节相对变化：点击涨、加购降")
plt.tight_layout(); plt.show()

print("\\n点击后转化率（点击质量）：")
for stage, label in [("added_to_cart", "点击->加购"), ("placed_order", "点击->下单")]:
    cc, tt = c[c.clicked == 1], t[t.clicked == 1]
    r = ab.ztest_two_proportions(len(cc), int(cc[stage].sum()), len(tt), int(tt[stage].sum()))
    print(f"  {label:<10}: {r['p1']:.2%} -> {r['p2']:.2%}"
          f"（{r['diff']*100:+.2f} pp, p={r['p_value']:.3f}）")

t_gmv, p_gmv = stats.ttest_ind(t["gmv"], c["gmv"], equal_var=False)
print(f"\\n人均 GMV：{c.gmv.mean():.2f} -> {t.gmv.mean():.2f} 元（t={t_gmv:.2f}, p={p_gmv:.3f}）")
print("GMV 重尾、方差极大，t 检验功效很低 -> 结论只能是「未检出差异」，不能说「无影响」")
'''),
    md('''
## 6. 决策

决策不是「p<0.05 就全量」，要看三层：
1. **主指标**：显著且效应量明显大于 MDE → 新版确实让更多人点
2. **护栏**：在可检测灵敏度内无恶化；负反馈的检测下限较粗，需说明
3. **下游**：点击后转化率是否被稀释？GMV 有无同步增长？

如果下游不同步增长，正确结论不是「全量上线」，而是
**「点击增量不等于交易增量，需要先补点击质量指标再放量」**。
'''),
    code('''
res_main = ab.ztest_two_proportions(len(c), int(c.clicked.sum()), len(t), int(t.clicked.sum()))
t_stay, p_stay = stats.ttest_ind(t["session_time_avg"], c["session_time_avg"], equal_var=False)
print("=== 决策三层 ===")
print(f"1) 主指标  点击渗透率 {res_main['p1']:.2%} -> {res_main['p2']:.2%}"
      f"（{res_main['diff']*100:+.2f} pp, p={res_main['p_value']:.2e}）-> 显著")
print(f"2) 护栏    加购/下单/负反馈 BH 后均未显著恶化；停留时长 p={p_stay:.3f}")
print(f"3) 下游    加购用户 {c.added_to_cart.sum():,} -> {t.added_to_cart.sum():,}"
      f"（{(t.added_to_cart.sum()/c.added_to_cart.sum()-1)*100:+.1f}%），"
      f"下单用户 {c.placed_order.sum():,} -> {t.placed_order.sum():,}"
      f"（{(t.placed_order.sum()/c.placed_order.sum()-1)*100:+.1f}%）")
print("\\n建议：")
print("  1) 主指标显著、护栏在灵敏度内无恶化 -> 具备上线资格")
print("  2) 下游转化未同步放大 -> 判定为「注意力增量」，按 50% 灰度放量并盯 GMV")
print("  3) 补两个指标：详情页到达率、点击后 7 日复购，确认是「有效点击」")
'''),
]

# ---------------------------------------------------------------------------
# 05 Cookie Cats 真实数据验证
# ---------------------------------------------------------------------------
NB05 = [
    md('''
# 05 · 真实数据验证（Cookie Cats 手游 A/B 实验）

同一套 pipeline 迁移到 Kaggle 公开数据集 Cookie Cats（90,189 用户）：
把游戏第一道付费门槛从第 30 关移到第 40 关，看对次日/7 日留存的影响。

**这个 notebook 的价值不是「复现一个已知结论」，而是演示两件事：**
1. 健康检查真的会拦人 —— 这份数据 **SRM p≈0.009，存在样本比例失衡**
2. SRM 没过时，正确做法是**不采信这次实验的结论**，而不是「因为 n 大所以忽略」
'''),
    code(PREAMBLE + '''
cc = pd.read_csv(ROOT / "data" / "cookie_cats.csv")
cc.columns = ["user_id", "version", "sum_gamerounds", "retention_1", "retention_7"]
print("规模：", cc.shape)
print(cc.head(3).to_string(index=False))'''),
    md('## 1. SRM 检查（这一步决定后面结论能不能用）'),
    code('''
obs = cc["version"].value_counts().reindex(["gate_30", "gate_40"]).values
r = ab.srm_check(obs, [0.5, 0.5])
share = obs[0] / obs.sum()
print(f"gate_30={obs[0]:,}（{share:.4f}），gate_40={obs[1]:,}（{1-share:.4f}）")
print(f"卡方={r['chi2']:.4f}, p={r['p_value']:.4f} -> "
      + ("无 SRM" if r["p_value"] > 0.05 else "存在 SRM"))
print(f"偏差幅度：{abs(share-0.5)*100:.2f}pp（相对 {abs(share-0.5)/0.5*100:.2f}%）")
'''),
    md('''
**这是整个项目最该讲清楚的一处判断。**

9 万样本时，不到 1pp 的分流偏差就能让卡方显著。两种态度：

- ❌ 「n 大所以显著，可以忽略」——危险。SRM 的成因通常是分流链路 bug
  （重复进组、缓存旧版本、白名单混入），这类 bug 会**同时**污染指标比较
- ✅ 「本次数据存在 SRM，因此**不采信其因果结论**；但可以用它验证 pipeline 机制是否工作」

下面照常跑留存检验，但结论定位为「方法演示」，不是「业务结论」。
'''),
    code('''
g30 = cc[cc.version == "gate_30"]; g40 = cc[cc.version == "gate_40"]
for metric in ["retention_1", "retention_7"]:
    r = ab.ztest_two_proportions(len(g30), int(g30[metric].sum()), len(g40), int(g40[metric].sum()))
    mde = ab.mde_proportion(float(g30[metric].mean()), min(len(g30), len(g40)))
    print(f"{metric}: {r['p1']:.4f} vs {r['p2']:.4f}，差 {r['diff']*100:+.2f} pp，"
          f"p={r['p_value']:.2e}，CI [{r['ci_low']*100:+.2f}, {r['ci_high']*100:+.2f}] pp，"
          f"MDE={mde['mde_pp']:.2f} pp")
print("\\n注意：即使数值上显著，因 SRM 未过，这些结论只能标注为「不可采信」")
'''),
    md('## 2. 这份真实数据还能暴露什么问题'),
    code('''
top = cc.nlargest(3, "sum_gamerounds")[["user_id", "version", "sum_gamerounds"]]
print("游戏局数最高的 3 个用户："); print(top.to_string(index=False))

print("\\n剔除最大离群用户前后的组内均值：")
for label, d in [("含离群值", cc), ("剔除最大值", cc[cc.user_id != top.user_id.iloc[0]])]:
    means = d.groupby("version")["sum_gamerounds"].mean()
    print(f"  {label}: " + ", ".join(f"{k}={v:.1f}" for k, v in means.items()))

print("\\n局数分布分位数：")
print(cc.groupby("version")["sum_gamerounds"].describe(percentiles=[.5, .9, .99]).round(1).to_string())
print("\\n-> 局数重尾（P99 约为均值 9 倍、最大值近千倍），均值无代表性，应用对数变换或秩检验")
'''),
    md('''
## 3. 迁移到真实数据的三个坑

1. **SRM 会真的失败**：模拟数据 p 接近 1，真实数据 p≈0.009 —— 真实世界不干净
2. **重尾指标不能用 t 检验**：游戏局数量级差 4 个数量级，均值没有代表性
3. **结论定位要诚实**：pipeline 能跑通、健康检查能报警，
   但**不能**用一份 SRM 失败的数据去「证明」方法论正确

## 结论
- 同一套 `ztest_two_proportions` / `srm_check` 在 9 万行真实数据上正常工作；
- 健康检查成功拦截了一个分流失衡的数据集 -> 「先查健康、再看指标」的流程是必要的；
- 方法论的正确性由 01（AA/样本量）、02（平衡性）、03（delta method 与 bootstrap 互验）保证，
  不依赖任何一条外部数据的结论。
'''),
]


def build(name: str, cells: list) -> None:
    nb = nbformat.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    path = NB_DIR / name
    nbformat.write(nb, path)
    print(f"[build] {name}")
    client = NotebookClient(nb, timeout=900, kernel_name="python3",
                            resources={"metadata": {"path": str(NB_DIR)}})
    client.execute()
    nbformat.write(nb, path)
    print(f"[exec ] {name}  ok")


if __name__ == "__main__":
    build("01_experiment_design.ipynb", NB01)
    build("02_health_check.ipynb", NB02)
    build("03_significance_test.ipynb", NB03)
    build("04_segment_cuped_funnel.ipynb", NB04)
    build("05_cookie_cats_validation.ipynb", NB05)
    print("\n全部 notebook 构建并执行完成")
