"""ab_test_utils 单元测试：可用 pytest 或直接 python 运行。

测试分两类：
- 纯函数正确性（样本量、hash、z 检验、SRM、BH、CUPED、MDE、SMD、ratio 指标）
- 数据契约（生成的数据必须满足的口径一致性）—— 防止"同一 p 既当单次曝光概率
  又当 14 天是否点击"这类口径矛盾再次出现
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import stats

from src import ab_test_utils as ab

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"


# ---------------------------------------------------------------------------
# 1) 纯函数
# ---------------------------------------------------------------------------
def test_sample_size():
    n_two = ab.sample_size_two_proportions(0.08, 0.10, alternative="two-sided")
    n_one = ab.sample_size_two_proportions(0.08, 0.10, alternative="one-sided")
    assert 3100 <= n_two <= 3300, f"two-sided n={n_two}"
    assert 2400 <= n_one <= 2650, f"one-sided n={n_one}"
    # 手动公式交叉验证
    z = stats.norm.ppf(1 - 0.05 / 2) + stats.norm.ppf(0.80)
    expect = np.ceil(z**2 * 2 * 0.09 * 0.91 / 0.02**2)
    assert n_two == int(expect)
    # arcsine 交叉验证（±3%）
    n_sm = ab.sample_size_two_proportions_arcsine(0.08, 0.10)
    assert abs(n_sm - n_two) / n_two < 0.03


def test_hash_split():
    ids = np.arange(1, 20001)
    g1 = ab.assign_groups(ids, seed="dy-guess-you-like-v1")
    g2 = ab.assign_groups(ids, seed="dy-guess-you-like-v1")
    pd.testing.assert_series_equal(g1, g2)              # 确定性
    assert abs((g1 == "treatment").mean() - 0.5) < 0.01  # 均匀性
    assert not g1.equals(ab.assign_groups(ids, seed="other-seed"))   # 换盐值结果不同


def test_ztest():
    res = ab.ztest_two_proportions(100, 20, 100, 30, alternative="two-sided")
    assert abs(res["z"] - 1.6330) < 0.01
    assert abs(res["p_value"] - 0.1025) < 0.005
    assert res["ci_low"] < res["diff"] < res["ci_high"]
    assert ab.ztest_two_proportions(500, 50, 500, 50)["p_value"] > 0.9


def test_srm():
    assert ab.srm_check([1000, 1000], [0.5, 0.5])["p_value"] == 1.0
    assert ab.srm_check([900, 1100], [0.5, 0.5])["p_value"] < 0.05


def test_bh():
    q = ab.bh_correction([0.01, 0.02, 0.03])
    np.testing.assert_allclose(q, [0.03, 0.03, 0.03], atol=1e-12)
    q2 = ab.bh_correction([0.001, 0.01, 0.5])
    np.testing.assert_allclose(q2, [0.003, 0.015, 0.5], atol=1e-12)


def test_cuped():
    rng = np.random.default_rng(1)
    n = 4000
    x = rng.normal(0, 1, n)
    y = 2 * x + rng.normal(0, 1, n)
    df = pd.DataFrame({"y": y, "x": x})
    df["group"] = np.where(rng.random(n) < 0.5, "control", "treatment")
    res = ab.cuped_adjust(df, metric="y", covariate="x")
    assert res["variance_reduction"] > 0.5
    assert res["ci_low"] < res["lift"] < res["ci_high"]


def test_mde():
    # MDE 与样本量互逆：给定 MDE 反解出的 n，再用该 n 算 MDE 应回到原值
    p1, p2 = 0.31, 0.33
    n = ab.sample_size_two_proportions(p1, p2, power=0.80)
    assert abs(ab.mde_proportion(p1, n)["mde_abs"] - (p2 - p1)) / (p2 - p1) < 0.02
    # 样本量翻 4 倍，MDE 约减半
    m1 = ab.mde_proportion(0.31, 10000)["mde_abs"]
    m2 = ab.mde_proportion(0.31, 40000)["mde_abs"]
    assert abs(m1 / m2 - 2) < 0.02
    # 连续型
    assert ab.mde_continuous(sd=42, n_per_group=10000) > 0


def test_smd():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    b = rng.normal(0, 1, 5000)
    assert abs(ab.smd(a, b)) < 0.05                      # 同分布
    c = rng.normal(0.5, 1, 5000)
    assert 0.4 < ab.smd(a, c) < 0.6                      # 半个标准差的偏移
    # SMD 不受样本量影响：同一偏移下，样本量差 10 倍结论一致
    assert abs(ab.smd(a[:500], c[:500]) - ab.smd(a, c)) < 0.1


def test_ratio_metric():
    # 构造一个"无用户内相关"的情形：ratio 的 delta method 应与朴素做法接近
    rng = np.random.default_rng(7)
    n = 20000
    expo = rng.poisson(40, n)
    group = np.where(rng.random(n) < 0.5, "control", "treatment")
    p = np.where(group == "treatment", 0.011, 0.010)
    clicks = rng.binomial(expo, p)
    ratio = ab.ratio_metric_test(clicks, expo, group)
    naive = ab.ztest_two_proportions(int(expo[group == "control"].sum()),
                                     int(clicks[group == "control"].sum()),
                                     int(expo[group == "treatment"].sum()),
                                     int(clicks[group == "treatment"].sum()))
    naive_se = (naive["ci_high"] - naive["ci_low"]) / (2 * 1.96)
    assert 0.8 < ratio["se"] / naive_se < 1.25
    assert ratio["p_value"] < 0.05
    # bootstrap 与 delta method 的区间应高度重合
    boot = ab.cluster_bootstrap_ratio(clicks, expo, group, n_boot=300)
    assert abs(boot["boot_ci_low"] - ratio["ci_low"]) < 3 * ratio["se"]


# ---------------------------------------------------------------------------
# 2) 数据契约（防止口径矛盾回归）
# ---------------------------------------------------------------------------
def test_data_contract():
    csv = DATA / "simulated_users.csv"
    if not csv.exists():
        return
    df = pd.read_csv(csv)

    # clicked 必须由 clicks_14d 导出，不能各自独立采样
    assert ((df["clicked"] == 0) & (df["clicks_14d"] > 0)).sum() == 0
    assert ((df["clicked"] == 1) & (df["clicks_14d"] == 0)).sum() == 0
    assert df["clicked"].corr(df["clicks_14d"]) > 0.5

    # 点击数不能超过曝光数
    assert (df["clicks_14d"] <= df["exposure_count"]).all()

    # 每日指标必须能加总回用户级
    daily = pd.read_csv(DATA / "simulated_daily_metrics.csv")
    assert daily["clicks"].sum() == df["clicks_14d"].sum()
    assert daily["exposures"].sum() == df["exposure_count"].sum()


def test_summarize_on_simulated():
    csv = DATA / "simulated_users.csv"
    if not csv.exists():
        return
    df = pd.read_csv(csv)
    guard = ab.summarize_experiment(
        df, binary_metrics=("added_to_cart", "placed_order", "negative_feedback"))
    assert list(guard["metric"]) == ["added_to_cart", "placed_order", "negative_feedback"]
    assert guard["q_value_bh"].between(0, 1).all()
    # 主指标不应混进护栏的检验族（否则会不必要地降低主指标的显著性）
    assert "clicked" not in list(guard["metric"])


if __name__ == "__main__":
    import traceback

    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"[PASS] {fn.__name__}")
        except Exception:
            failed += 1
            print(f"[FAIL] {fn.__name__}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
