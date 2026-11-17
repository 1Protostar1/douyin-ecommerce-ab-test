"""电商「猜你喜欢」大图卡片 UI 改版 A/B 实验——分析工具库。

覆盖面试高频考点：
1. 样本量计算（双样本比例检验，双侧/单侧，含 arcsine 交叉验证）
2. hash 分桶（稳定、均匀、可复现的分流）
3. SRM 检验（卡方拟合优度）
4. 双样本比例 z 检验 + 置信区间
5. Benjamini-Hochberg 多重比较修正
6. CUPED 方差缩减
7. MDE 反解（护栏指标为什么要报 MDE）
8. 随机化平衡性检查（SMD）——比 SRM 更本质的 AA 检查
9. Ratio 指标的 delta method 检验 + 用户级 cluster bootstrap（曝光级 CTR）

生产环境常用 murmur3（mmh3）做分桶；这里用 md5 保证零依赖、跨进程可复现，
hash 的均匀性/稳定性性质一致。
"""
from __future__ import annotations

import hashlib
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize


# ---------------------------------------------------------------------------
# 1. 分流：hash 分桶
# ---------------------------------------------------------------------------
def hash_bucket(user_ids: Iterable, seed: str = "douyin-2026") -> np.ndarray:
    """把 user_id 稳定映射到 [0, 10000) 的 hash 桶。

    性质：
    - 确定性：同一 seed 下跨进程/跨运行结果一致；
    - 均匀性：近似均匀分布，可直接按比例切分；
    - 无碰撞依赖：天然支持分层抽样（在桶上做二次分配）。
    """
    ids = np.asarray(list(user_ids))
    out = np.empty(len(ids), dtype=np.int64)
    for i, uid in enumerate(ids):
        raw = f"{seed}:{uid}".encode("utf-8")
        out[i] = int.from_bytes(hashlib.md5(raw).digest()[:8], "big") % 10000
    return out


def assign_groups(
    user_ids: Iterable,
    split: float = 0.5,
    seed: str = "douyin-2026",
    control_label: str = "control",
    treatment_label: str = "treatment",
) -> pd.Series:
    """按 hash 桶把用户分成 control/treatment 两组。"""
    buckets = hash_bucket(user_ids, seed=seed)
    groups = np.where(buckets < split * 10000, treatment_label, control_label)
    return pd.Series(groups, index=pd.Index(user_ids), name="group")


# ---------------------------------------------------------------------------
# 2. 样本量计算
# ---------------------------------------------------------------------------
def sample_size_two_proportions(
    p1: float,
    p2: float,
    alpha: float = 0.05,
    power: float = 0.80,
    alternative: str = "two-sided",
) -> int:
    """双样本比例检验的每组所需样本量（正态近似公式）。

    公式：n = (z_alpha + z_beta)^2 * 2 * pbar * (1 - pbar) / delta^2
    - two-sided: z_alpha = z_{1 - alpha/2}
    - one-sided: z_alpha = z_{1 - alpha}
    """
    if not 0 < p1 < 1 or not 0 < p2 < 1:
        raise ValueError("p1/p2 必须在 (0, 1) 之间")
    if alternative == "two-sided":
        z_alpha = stats.norm.ppf(1 - alpha / 2)
    elif alternative in ("one-sided", "greater", "smaller"):
        z_alpha = stats.norm.ppf(1 - alpha)
    else:
        raise ValueError(f"不支持的 alternative: {alternative}")
    z_beta = stats.norm.ppf(power)
    pbar = (p1 + p2) / 2
    delta = abs(p2 - p1)
    if delta == 0:
        raise ValueError("p1 与 p2 相同，效应量为 0，无法计算样本量")
    n = (z_alpha + z_beta) ** 2 * 2 * pbar * (1 - pbar) / delta**2
    return int(np.ceil(n))


def sample_size_two_proportions_arcsine(
    p1: float,
    p2: float,
    alpha: float = 0.05,
    power: float = 0.80,
    alternative: str = "two-sided",
) -> int:
    """statsmodels 实现（Cohen's h / arcsine 变换），用于交叉验证。"""
    effect_size = proportion_effectsize(p1, p2)
    analysis = NormalIndPower()
    try:
        n = analysis.solve_power(
            effect_size=effect_size,
            alpha=alpha,
            power=power,
            ratio=1.0,
            alternative=alternative,
        )
    except TypeError:  # 旧版本 statsmodels 不支持 alternative 参数
        n = analysis.solve_power(effect_size=effect_size, alpha=alpha, power=power, ratio=1.0)
    return int(np.ceil(n))


def power_curve(
    p1: float,
    mdes_grid: Sequence[float],
    alpha: float = 0.05,
    power: float = 0.80,
    alternative: str = "two-sided",
) -> pd.DataFrame:
    """给定基线 CTR，画出不同 MDE（最小可检测提升）对应的所需样本量。"""
    rows = []
    for mde in mdes_grid:
        n = sample_size_two_proportions(p1, p1 + mde, alpha=alpha, power=power, alternative=alternative)
        rows.append({"mde_pp": mde * 100, "sample_size_per_group": n})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. SRM 检验（Sample Ratio Mismatch）
# ---------------------------------------------------------------------------
def srm_check(observed: Sequence[int], expected_ratio: Sequence[float]) -> dict:
    """卡方拟合优度检验：实际分流比例 vs 预期比例。

    返回 chi2 统计量、p 值、自由度。p < 0.05 说明存在 SRM，实验结论不可信。
    """
    observed = np.asarray(observed, dtype=float)
    expected_ratio = np.asarray(expected_ratio, dtype=float)
    if not np.isclose(expected_ratio.sum(), 1.0):
        raise ValueError("expected_ratio 之和必须为 1")
    total = observed.sum()
    expected = expected_ratio * total
    chi2 = float(((observed - expected) ** 2 / expected).sum())
    df = len(observed) - 1
    p_value = float(stats.chi2.sf(chi2, df))
    return {"chi2": chi2, "p_value": p_value, "df": df, "observed": observed, "expected": expected}


# ---------------------------------------------------------------------------
# 4. 双样本比例 z 检验 + 置信区间
# ---------------------------------------------------------------------------
def wald_diff_ci(p1: float, n1: int, p2: float, n2: int, alpha: float = 0.05) -> tuple:
    """两组比例之差的 Wald 置信区间。"""
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    z = stats.norm.ppf(1 - alpha / 2)
    diff = p2 - p1
    return float(diff - z * se), float(diff + z * se)


def ztest_two_proportions(
    n1: int,
    x1: int,
    n2: int,
    x2: int,
    alternative: str = "two-sided",
    alpha: float = 0.05,
) -> dict:
    """双样本比例 z 检验（pooled 标准误）+ 差值置信区间。

    H0: p2 - p1 = 0。alternative 支持 'two-sided' / 'greater' / 'smaller'。
    """
    p1, p2 = x1 / n1, x2 / n2
    pbar = (x1 + x2) / (n1 + n2)
    se = np.sqrt(pbar * (1 - pbar) * (1 / n1 + 1 / n2))
    z = (p2 - p1) / se
    if alternative == "two-sided":
        p_value = 2 * stats.norm.sf(abs(z))
    elif alternative == "greater":
        p_value = stats.norm.sf(z)
    elif alternative == "smaller":
        p_value = stats.norm.cdf(z)
    else:
        raise ValueError(f"不支持的 alternative: {alternative}")
    ci_low, ci_high = wald_diff_ci(p1, n1, p2, n2, alpha=alpha)
    return {
        "n1": n1, "n2": n2, "x1": x1, "x2": x2,
        "p1": p1, "p2": p2, "diff": p2 - p1,
        "z": float(z), "p_value": float(p_value),
        "ci_low": ci_low, "ci_high": ci_high,
    }


# ---------------------------------------------------------------------------
# 5. Benjamini-Hochberg 多重比较修正
# ---------------------------------------------------------------------------
def bh_correction(p_values: Sequence[float]) -> np.ndarray:
    """BH-FDR 修正，控制错误发现率（多重比较时使用）。"""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    sorted_p = p[order]
    adjusted = sorted_p * m / np.arange(1, m + 1)
    adjusted = np.minimum(adjusted, 1.0)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]  # 单调性约束
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out


# ---------------------------------------------------------------------------
# 6. CUPED 方差缩减
# ---------------------------------------------------------------------------
def cuped_adjust(
    df: pd.DataFrame,
    metric: str,
    covariate: str,
    group_col: str = "group",
    control_label: str = "control",
    alpha: float = 0.05,
) -> dict:
    """CUPED（Controlled-experiment Using Pre-Experiment Data）。

    在对照组上估计 theta = Cov(Y, X) / Var(X)，然后计算
    Y_adjusted = Y - theta * (X - X_mean)，最后对调整后的指标做 Welch t 检验。
    """
    ctrl = df[df[group_col] == control_label]
    trt = df[df[group_col] != control_label]
    theta = float(ctrl[metric].cov(ctrl[covariate]) / ctrl[covariate].var())
    mean_cov = float(df[covariate].mean())

    y_adj_ctrl = ctrl[metric] - theta * (ctrl[covariate] - mean_cov)
    y_adj_trt = trt[metric] - theta * (trt[covariate] - mean_cov)

    t_stat, p_value = stats.ttest_ind(y_adj_trt, y_adj_ctrl, equal_var=False)
    lift = float(y_adj_trt.mean() - y_adj_ctrl.mean())
    se = float(np.sqrt(y_adj_trt.var(ddof=1) / len(y_adj_trt) + y_adj_ctrl.var(ddof=1) / len(y_adj_ctrl)))
    z = stats.norm.ppf(1 - alpha / 2)
    raw_pooled_var = (ctrl[metric].var(ddof=1) * (len(ctrl) - 1) + trt[metric].var(ddof=1) * (len(trt) - 1)) / (len(df) - 2)
    adj_pooled_var = (y_adj_ctrl.var(ddof=1) * (len(ctrl) - 1) + y_adj_trt.var(ddof=1) * (len(trt) - 1)) / (len(df) - 2)
    return {
        "theta": theta,
        "lift": lift,
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "ci_low": lift - z * se,
        "ci_high": lift + z * se,
        "variance_reduction": float(1 - adj_pooled_var / raw_pooled_var),
        "mean_adj_control": float(y_adj_ctrl.mean()),
        "mean_adj_treatment": float(y_adj_trt.mean()),
    }


# ---------------------------------------------------------------------------
# 7. 汇总报告（主指标 + 护栏指标一次性输出）
# ---------------------------------------------------------------------------
def summarize_experiment(
    df: pd.DataFrame,
    group_col: str = "group",
    control_label: str = "control",
    alpha: float = 0.05,
    binary_metrics: Sequence[str] = ("clicked", "negative_feedback", "placed_order"),
) -> pd.DataFrame:
    """对若干二分类指标批量跑 z 检验 + BH 修正，输出决策表格。

    注意 BH 的「检验族」必须按决策边界划分：护栏指标一族、分层指标一族，
    主指标单独报告（主指标是决策指标，不应该和护栏混在一起降低其显著性）。
    """
    rows = []
    p_vals = []
    for metric in binary_metrics:
        ctrl = df[df[group_col] == control_label]
        trt = df[df[group_col] != control_label]
        x1 = int(ctrl[metric].sum()); n1 = len(ctrl)
        x2 = int(trt[metric].sum()); n2 = len(trt)
        res = ztest_two_proportions(n1, x1, n2, x2, alternative="two-sided", alpha=alpha)
        rows.append({
            "metric": metric,
            "control_rate": res["p1"],
            "treatment_rate": res["p2"],
            "diff_pp": res["diff"] * 100,
            "z": res["z"],
            "p_value": res["p_value"],
            "ci_low_pp": res["ci_low"] * 100,
            "ci_high_pp": res["ci_high"] * 100,
        })
        p_vals.append(res["p_value"])
    adj = bh_correction(p_vals)
    for row, q in zip(rows, adj):
        row["q_value_bh"] = q
        row["significant"] = q < alpha
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 8. MDE（最小可检测效应）——护栏指标必须报这个，"不显著"才有意义
# ---------------------------------------------------------------------------
def mde_proportion(
    p: float,
    n_per_group: int,
    alpha: float = 0.05,
    power: float = 0.80,
    alternative: str = "two-sided",
) -> dict:
    """给定基线比例 p 与每组样本量，反解 80% 功效下能检出的最小绝对变化。

    MDE = (z_alpha + z_beta) * sqrt(2 * p * (1-p) / n)
    回报绝对值（pp）与相对值（%）。「护栏不显著」只有配上 MDE 才可解释：
    p 值不显著只说明「没检出」，MDE 才说明「多大的恶化我本来能检出」。
    """
    if alternative == "two-sided":
        z_alpha = stats.norm.ppf(1 - alpha / 2)
    else:
        z_alpha = stats.norm.ppf(1 - alpha)
    z_beta = stats.norm.ppf(power)
    se = np.sqrt(2 * p * (1 - p) / n_per_group)
    mde = (z_alpha + z_beta) * se
    return {"mde_abs": float(mde), "mde_pp": float(mde * 100), "mde_rel_pct": float(mde / p * 100)}


def mde_continuous(
    sd: float,
    n_per_group: int,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float:
    """连续型指标的 MDE（绝对单位）。"""
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    return float((z_alpha + z_beta) * np.sqrt(2 * sd**2 / n_per_group))


def sample_size_for_subgroup(
    p1: float, p2: float, alpha: float = 0.05, power: float = 0.80
) -> int:
    """「这个分层为什么不显著」的标准答法：给出达到 80% 功效所需的每组样本量。"""
    return sample_size_two_proportions(p1, p2, alpha=alpha, power=power)


# ---------------------------------------------------------------------------
# 9. 随机化平衡性检查（SMD）——比 SRM 更本质的 AA 检查
# ---------------------------------------------------------------------------
def smd(x_control, x_treatment) -> float:
    """标准化均值差（Standardized Mean Difference）。

    SMD = (mean_t - mean_c) / sqrt((var_t + var_c) / 2)
    经验阈值：|SMD| < 0.1 视为平衡。与 p 值相比，SMD 不受样本量影响，
    大样本下不会因为「微小但无意义」的差异被判显著，因此更适合做平衡性检查。
    """
    xc = np.asarray(x_control, dtype=float)
    xt = np.asarray(x_treatment, dtype=float)
    pooled = np.sqrt((xc.var(ddof=1) + xt.var(ddof=1)) / 2)
    if pooled == 0:
        return 0.0
    return float((xt.mean() - xc.mean()) / pooled)


def balance_table(
    df: pd.DataFrame,
    covariates: Sequence[str],
    group_col: str = "group",
    control_label: str = "control",
) -> pd.DataFrame:
    """输出实验前协变量的平衡性表：两组均值、SMD、是否平衡。"""
    ctrl = df[df[group_col] == control_label]
    trt = df[df[group_col] != control_label]
    rows = []
    for col in covariates:
        rows.append({
            "covariate": col,
            "control_mean": ctrl[col].mean(),
            "treatment_mean": trt[col].mean(),
            "smd": smd(ctrl[col], trt[col]),
        })
    out = pd.DataFrame(rows)
    out["balanced"] = out["smd"].abs() < 0.1
    return out


# ---------------------------------------------------------------------------
# 10. Ratio 指标：曝光级 CTR（分子分母都以用户为单位聚合，随机化单元 ≠ 分析单元）
#     普通 z 检验假设每条曝光独立 → 方差被低估 → p 值虚小
# ---------------------------------------------------------------------------
def ratio_metric_test(
    numerator,
    denominator,
    group,
    control_label: str = "control",
    alpha: float = 0.05,
) -> dict:
    """ratio 指标（R = ΣY / ΣX）的 delta method 检验。

    用户级聚合：每个用户贡献 (Y_i, X_i) = (点击数, 曝光数)，
    R 的方差用「残差法」估计（等价于 delta method）：
        Var(R) ≈ Var(Y - R*X) / (n * X̄²)
    这自动吸收了「同一用户多次曝光不独立」的问题（cluster = user）。
    """
    y = np.asarray(numerator, dtype=float)
    x = np.asarray(denominator, dtype=float)
    g = np.asarray(group)

    stats_by_group = {}
    for label in [control_label] + [v for v in pd.unique(g) if v != control_label]:
        m = g == label
        yy, xx = y[m], x[m]
        n = int(m.sum())
        r = yy.sum() / xx.sum()
        resid = yy - r * xx
        var_r = resid.var(ddof=1) / (n * xx.mean() ** 2)
        stats_by_group[label] = {"n": n, "R": float(r), "var": float(var_r),
                                 "sum_y": float(yy.sum()), "sum_x": float(xx.sum())}

    trt_label = [l for l in stats_by_group if l != control_label][0]
    c, t = stats_by_group[control_label], stats_by_group[trt_label]
    diff = t["R"] - c["R"]
    se = float(np.sqrt(c["var"] + t["var"]))
    z = diff / se
    p_value = float(2 * stats.norm.sf(abs(z)))
    z_crit = stats.norm.ppf(1 - alpha / 2)
    return {
        "control_R": c["R"], "treatment_R": t["R"],
        "control_sum_y": c["sum_y"], "control_sum_x": c["sum_x"],
        "treatment_sum_y": t["sum_y"], "treatment_sum_x": t["sum_x"],
        "diff": float(diff), "se": se, "z": float(z), "p_value": p_value,
        "ci_low": float(diff - z_crit * se), "ci_high": float(diff + z_crit * se),
        "rel_lift": float(diff / c["R"]),
    }


def cluster_bootstrap_ratio(
    numerator,
    denominator,
    group,
    control_label: str = "control",
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """按用户重采样的 bootstrap：对 ratio 指标给区间与 p 值。

    这是 ratio 指标的「不依赖分布假设」的交叉验证：
    每次重采样用户（cluster），重算两组的 ΣY/ΣX 与差值。
    """
    y = np.asarray(numerator, dtype=float)
    x = np.asarray(denominator, dtype=float)
    g = np.asarray(group)
    mc, mt = g == control_label, g != control_label
    yc, xc, yt, xt = y[mc], x[mc], y[mt], x[mt]
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        ic = rng.integers(0, len(yc), len(yc))
        it = rng.integers(0, len(yt), len(yt))
        diffs[b] = yt[it].sum() / xt[it].sum() - yc[ic].sum() / xc[ic].sum()
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    # 双侧 p：差值分布落在 0 另一侧的比例（两倍取小侧）
    p_value = float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {
        "boot_mean_diff": float(diffs.mean()),
        "boot_ci_low": float(lo), "boot_ci_high": float(hi),
        "boot_p_value": float(min(p_value, 1.0)),
        "boot_se": float(diffs.std(ddof=1)),
    }
