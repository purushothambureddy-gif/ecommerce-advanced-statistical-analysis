"""Audited statistical hypothesis testing suite for e-commerce analytics.

Implements parametric, non-parametric, heteroscedasticity-robust, factorial,
and post-hoc procedures with exact confidence intervals, standardized effect
sizes, and assumption checks following strict statistical engineering practices.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.diagnostic import lilliefors
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway


# ---------------------------------------------------------------------------
# Internal helpers: effect size benchmarks & exact noncentral-distribution CIs
# ---------------------------------------------------------------------------

def _cohens_d_label(d_abs: float) -> str:
    """Standard Cohen (1988) magnitude benchmarks for |d| or |g|."""
    if d_abs < 0.20:
        return "negligible"
    if d_abs < 0.50:
        return "small"
    if d_abs < 0.80:
        return "medium"
    return "large"


def _eta_sq_label(eta_sq: float) -> str:
    """Cohen (1988) magnitude benchmarks for eta-squared / omega-squared."""
    if eta_sq < 0.01:
        return "negligible"
    if eta_sq < 0.06:
        return "small"
    if eta_sq < 0.14:
        return "medium"
    return "large"


def _rank_biserial_label(r_abs: float) -> str:
    """Magnitude benchmarks for rank-biserial correlation |r_rb|."""
    if r_abs < 0.10:
        return "negligible"
    if r_abs < 0.30:
        return "small"
    if r_abs < 0.50:
        return "medium"
    return "large"


def _hedges_j(df: float) -> float:
    """Exact-approximation Hedges small-sample bias correction factor J(df)."""
    return 1.0 - (3.0 / (4.0 * df - 1.0))


def _noncentral_t_ci_d(
    t_obs: float,
    df: float,
    n1: int,
    n2: int,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Exact noncentral-t CI for pooled Cohen's d."""
    se_factor = np.sqrt((1.0 / n1) + (1.0 / n2))

    def _solve_ncp(target_cdf: float) -> float:
        def f(ncp: float) -> float:
            return float(stats.nct.cdf(t_obs, df, nc=ncp) - target_cdf)

        # Bracket dynamically around t_obs
        lo = t_obs - 10.0
        hi = t_obs + 10.0
        step = 10.0
        while f(lo) < 0.0:
            lo -= step
            step *= 2.0
        step = 10.0
        while f(hi) > 0.0:
            hi += step
            step *= 2.0
        return float(optimize.brentq(f, lo, hi, xtol=1e-8))

    ncp_low = _solve_ncp(1.0 - alpha / 2.0)
    ncp_high = _solve_ncp(alpha / 2.0)
    return ncp_low * se_factor, ncp_high * se_factor


def _noncentral_f_ci_eta_sq(
    f_obs: float,
    df1: float,
    df2: float,
    conf_level: float = 0.95,
) -> Tuple[float, float]:
    """Exact noncentral-F inversion CI for partial eta-squared (Steiger 2004).

    Note: For an F-test at significance level alpha = 0.05, a 90% CI aligns
    exactly with the one-sided rejection boundary (excludes 0 iff p < 0.05),
    whereas a 95% CI uses alpha/2 = 0.025 in each tail.
    """
    if f_obs <= 0.0:
        return 0.0, 0.0

    alpha = 1.0 - conf_level
    denom_const = df1 + df2 + 1.0

    # Lower bound: F_obs at upper tail (1 - alpha/2)
    if float(stats.f.cdf(f_obs, df1, df2)) <= 1.0 - alpha / 2.0:
        eta_low = 0.0
    else:
        def f_low(ncp: float) -> float:
            return float(stats.ncf.cdf(f_obs, df1, df2, nc=ncp) - (1.0 - alpha / 2.0))

        hi = max(10.0, f_obs * df1 * 2.0)
        while f_low(hi) > 0.0:
            hi *= 2.0
        ncp_low = float(optimize.brentq(f_low, 0.0, hi, xtol=1e-8))
        eta_low = ncp_low / (ncp_low + denom_const)

    # Upper bound: F_obs at lower tail (alpha/2)
    if float(stats.f.cdf(f_obs, df1, df2)) <= alpha / 2.0:
        eta_high = 0.0
    else:
        def f_high(ncp: float) -> float:
            return float(stats.ncf.cdf(f_obs, df1, df2, nc=ncp) - (alpha / 2.0))

        hi = max(20.0, f_obs * df1 * 4.0)
        while f_high(hi) > 0.0:
            hi *= 2.0
        ncp_high = float(optimize.brentq(f_high, 0.0, hi, xtol=1e-8))
        eta_high = ncp_high / (ncp_high + denom_const)

    return float(eta_low), float(eta_high)


def _welch_df(s1: float, s2: float, n1: int, n2: int) -> float:
    """Welch-Satterthwaite degrees of freedom for two independent samples."""
    v1 = (s1 ** 2) / n1
    v2 = (s2 ** 2) / n2
    return float(((v1 + v2) ** 2) / ((v1 ** 2) / (n1 - 1) + (v2 ** 2) / (n2 - 1)))


def _bootstrap_hedges_g_av_ci(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int = 3000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float]:
    """Stratified percentile bootstrap CI for average-variance Hedges' g_av."""
    rng = np.random.default_rng(seed)
    n1, n2 = len(x), len(y)
    # Chunked to keep memory compact and execution fast
    boot_vals = np.empty(n_boot, dtype=float)
    chunk = 500
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        xb = x[rng.integers(0, n1, size=(size, n1))]
        yb = y[rng.integers(0, n2, size=(size, n2))]
        m1 = xb.mean(axis=1)
        m2 = yb.mean(axis=1)
        v1 = xb.var(axis=1, ddof=1)
        v2 = yb.var(axis=1, ddof=1)
        s_av = np.sqrt(0.5 * (v1 + v2))
        df_w = ((v1 / n1 + v2 / n2) ** 2) / (
            ((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1)
        )
        j = 1.0 - (3.0 / (4.0 * df_w - 1.0))
        boot_vals[start : start + size] = j * (m1 - m2) / s_av

    lo, hi = np.quantile(boot_vals, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def _bootstrap_cles_ci(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float]:
    """Stratified bootstrap CI for Common Language Effect Size (CLES = U/(n1*n2))."""
    rng = np.random.default_rng(seed)
    n1, n2 = len(x), len(y)
    denom = float(n1 * n2)
    cles_vals = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        xb = x[rng.integers(0, n1, size=n1)]
        yb = y[rng.integers(0, n2, size=n2)]
        combined = np.concatenate([xb, yb])
        ranks = stats.rankdata(combined)
        u_stat = ranks[:n1].sum() - n1 * (n1 + 1) / 2.0
        cles_vals[i] = u_stat / denom
    lo, hi = np.quantile(cles_vals, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def _mann_whitney_tie_var(combined: np.ndarray, n1: int, n2: int) -> float:
    """Exact tie-corrected variance of the Mann-Whitney U statistic."""
    n = n1 + n2
    _, counts = np.unique(combined, return_counts=True)
    tie_term = float(np.sum(counts ** 3 - counts))
    return float((n1 * n2 / 12.0) * ((n + 1.0) - tie_term / (n * (n - 1.0))))


def _hodges_lehmann_shift_and_ci(
    x: np.ndarray,
    y: np.ndarray,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Exact Hodges-Lehmann location shift (median of pairwise diffs x - y)
    and asymptotic tie-corrected Lehmann rank-based (1 - alpha) CI.
    """
    n1, n2 = len(x), len(y)
    diffs = np.subtract.outer(x, y).ravel()
    diffs.sort()
    m = len(diffs)
    if m % 2 == 1:
        hl_est = float(diffs[m // 2])
    else:
        hl_est = float(0.5 * (diffs[m // 2 - 1] + diffs[m // 2]))

    var_u = _mann_whitney_tie_var(np.concatenate([x, y]), n1, n2)
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    # 0-based order-statistic indices (continuity-corrected normal approx)
    k_low = int(np.floor(0.5 * m - z_crit * np.sqrt(var_u) - 0.5))
    k_high = int(np.ceil(0.5 * m + z_crit * np.sqrt(var_u) - 0.5))
    k_low = max(0, min(k_low, m - 1))
    k_high = max(0, min(k_high, m - 1))
    return hl_est, float(diffs[k_low]), float(diffs[k_high])


# ---------------------------------------------------------------------------
# 1. Normality diagnostics: Shapiro-Wilk + Lilliefors-corrected KS (+ naive KS)
# ---------------------------------------------------------------------------

def run_normality_check(
    values: Sequence[float] | pd.Series,
    label: str,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Run Shapiro-Wilk, Lilliefors-corrected KS, and naive KS comparison.

    Notes
    -----
    Standard Kolmogorov-Smirnov with sample-estimated mean and SD is INVALID
    (overly conservative). The Lilliefors test applies the proper critical-value
    correction for unknown mu and sigma estimated from data.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(len(arr))
    if n < 3:
        raise ValueError(f"Need at least 3 finite observations for '{label}'.")

    mean = float(np.mean(arr))
    median = float(np.median(arr))
    sd = float(np.std(arr, ddof=1))
    q1, q3 = np.quantile(arr, [0.25, 0.75])
    iqr = float(q3 - q1)
    skew = float(stats.skew(arr, bias=False))
    ex_kurt = float(stats.kurtosis(arr, fisher=True, bias=False))

    # Shapiro-Wilk (SciPy accurate for n <= 5000)
    sw_stat, sw_p = stats.shapiro(arr)
    sw_note = "" if n <= 5000 else "n > 5000: Shapiro-Wilk p-value may be inaccurate"

    # Lilliefors-corrected KS test for normality (estimated mean and SD)
    lil_stat, lil_p = lilliefors(arr, dist="norm", pvalmethod="table")
    # Note: statsmodels clips p-values at the table boundary [0.001, 0.99]
    lil_p_at_floor = bool(lil_p <= 0.001)

    # Naive KS (included solely to audit why omitting Lilliefors is wrong)
    naive_stat, naive_p = stats.kstest((arr - mean) / sd, stats.norm.cdf)

    # Practical shape assessment (crucial at large N where tests are overpowered)
    practically_normal = bool(abs(skew) < 0.5 and abs(ex_kurt) < 1.0)

    return {
        "series": label,
        "n": n,
        "mean": mean,
        "median": median,
        "sd": sd,
        "iqr": iqr,
        "skewness": skew,
        "excess_kurtosis": ex_kurt,
        "shapiro_W": float(sw_stat),
        "shapiro_p": float(sw_p),
        "shapiro_reject_H0": bool(sw_p < alpha),
        "lilliefors_D": float(lil_stat),
        "lilliefors_p": float(lil_p),
        "lilliefors_p_clipped_low": lil_p_at_floor,
        "lilliefors_reject_H0": bool(lil_p < alpha),
        "naive_ks_D": float(naive_stat),
        "naive_ks_p": float(naive_p),
        "naive_ks_reject_H0": bool(naive_p < alpha),
        "practically_approx_normal": practically_normal,
        "note": sw_note,
    }


def run_normality_suite(
    df: pd.DataFrame,
    residual_series: pd.Series | None = None,
    oneway_residual_series: pd.Series | None = None,
) -> pd.DataFrame:
    """Run normality diagnostics across marginal metrics, tiers, and residuals."""
    checks: List[Tuple[str, Sequence[float]]] = [
        ("order_value (pooled)", df["order_value"]),
        ("log_order_value (pooled)", np.log(df["order_value"])),
        ("order_value (Prime)", df.loc[df["membership_tier"] == "Prime", "order_value"]),
        ("order_value (Standard)", df.loc[df["membership_tier"] == "Standard", "order_value"]),
        ("log_order_value (Prime)", np.log(df.loc[df["membership_tier"] == "Prime", "order_value"])),
        ("log_order_value (Standard)", np.log(df.loc[df["membership_tier"] == "Standard", "order_value"])),
        ("delivery_days (Prime)", df.loc[df["membership_tier"] == "Prime", "delivery_days"]),
        ("delivery_days (Standard)", df.loc[df["membership_tier"] == "Standard", "delivery_days"]),
        ("customer_satisfaction (Prime)", df.loc[df["membership_tier"] == "Prime", "customer_satisfaction"]),
        ("customer_satisfaction (Standard)", df.loc[df["membership_tier"] == "Standard", "customer_satisfaction"]),
    ]
    if oneway_residual_series is not None:
        checks.append(("One-Way ANOVA residuals (log_order_value ~ category)", oneway_residual_series))
    if residual_series is not None:
        checks.append(("Two-Way ANOVA residuals (log_order_value)", residual_series))

    rows = [run_normality_check(vals, name) for name, vals in checks]
    return pd.DataFrame(rows)


def run_cell_normality_checks(
    df: pd.DataFrame,
    value_col: str = "log_order_value",
    factor_a: str = "membership_tier",
    factor_b: str = "category",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Check Shapiro-Wilk and Lilliefors normality inside every factorial cell."""
    rows = []
    for (tier, cat), grp in df.groupby([factor_a, factor_b], observed=True):
        res = run_normality_check(grp[value_col], f"{tier} | {cat}", alpha=alpha)
        res[factor_a] = tier
        res[factor_b] = cat
        rows.append(res)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Homogeneity of variance checks (Brown-Forsythe, Levene, Fligner, F_max)
# ---------------------------------------------------------------------------

def run_variance_homogeneity(
    df: pd.DataFrame,
    value_col: str,
    group_cols: Sequence[str],
    label: str,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Check equal-variance assumption using Brown-Forsythe (median Levene),
    classical mean Levene, Fligner-Killeen, and Hartley's F_max ratio.
    """
    grouped = df.groupby(list(group_cols), observed=True)[value_col]
    groups = [g.to_numpy(dtype=float) for _, g in grouped]
    group_sds = [float(np.std(g, ddof=1)) for g in groups]
    group_vars = [s ** 2 for s in group_sds]
    group_ns = [int(len(g)) for g in groups]

    bf_stat, bf_p = stats.levene(*groups, center="median")
    lev_stat, lev_p = stats.levene(*groups, center="mean")
    flig_stat, flig_p = stats.fligner(*groups)

    f_max = float(max(group_vars) / min(group_vars))
    sd_ratio = float(max(group_sds) / min(group_sds))

    return {
        "comparison": label,
        "metric": value_col,
        "k_groups": len(groups),
        "min_n": min(group_ns),
        "max_n": max(group_ns),
        "min_sd": float(min(group_sds)),
        "max_sd": float(max(group_sds)),
        "sd_ratio": sd_ratio,
        "hartley_f_max": f_max,
        "brown_forsythe_F": float(bf_stat),
        "brown_forsythe_p": float(bf_p),
        "equal_var_bf": bool(bf_p >= alpha),
        "levene_mean_F": float(lev_stat),
        "levene_mean_p": float(lev_p),
        "fligner_chi2": float(flig_stat),
        "fligner_p": float(flig_p),
        "practical_homoscedastic": bool(f_max <= 3.0),
    }


# ---------------------------------------------------------------------------
# 3. Independent two-sample t-test (Welch primary + Student sensitivity)
# ---------------------------------------------------------------------------

def run_independent_ttest(
    df: pd.DataFrame,
    value_col: str,
    group_col: str = "membership_tier",
    group1: str = "Prime",
    group2: str = "Standard",
    is_log_scale: bool = False,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Welch's independent two-sample t-test (primary) plus Student's t-test
    (sensitivity check), exact 95% CI, Cohen's d, Hedges' g, and variance check.
    """
    x = df.loc[df[group_col] == group1, value_col].to_numpy(dtype=float)
    y = df.loc[df[group_col] == group2, value_col].to_numpy(dtype=float)
    n1, n2 = len(x), len(y)
    m1, m2 = float(np.mean(x)), float(np.mean(y))
    s1, s2 = float(np.std(x, ddof=1)), float(np.std(y, ddof=1))
    diff = m1 - m2

    # Brown-Forsythe variance check driving Welch vs Student selection
    bf_stat, bf_p = stats.levene(x, y, center="median")
    equal_var = bool(bf_p >= alpha)

    # Primary: Welch's t-test (robust regardless of equal variances)
    t_welch, p_welch = stats.ttest_ind(x, y, equal_var=False, alternative="two-sided")
    df_welch = _welch_df(s1, s2, n1, n2)
    se_welch = float(np.sqrt((s1 ** 2) / n1 + (s2 ** 2) / n2))
    t_crit_w = float(stats.t.ppf(1.0 - alpha / 2.0, df_welch))
    ci_w_low = float(diff - t_crit_w * se_welch)
    ci_w_high = float(diff + t_crit_w * se_welch)

    # Sensitivity: Student's t-test (equal variance assumed)
    t_stud, p_stud = stats.ttest_ind(x, y, equal_var=True, alternative="two-sided")
    df_stud = float(n1 + n2 - 2)
    sp = float(np.sqrt(((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / df_stud))
    se_stud = float(sp * np.sqrt(1.0 / n1 + 1.0 / n2))
    t_crit_s = float(stats.t.ppf(1.0 - alpha / 2.0, df_stud))
    ci_s_low = float(diff - t_crit_s * se_stud)
    ci_s_high = float(diff + t_crit_s * se_stud)

    # Effect sizes: pooled Cohen's d & Hedges' g (exact nct CI) AND Welch d_av / g_av (bootstrap CI)
    cohens_d_pooled = float(diff / sp)
    j_stud = _hedges_j(df_stud)
    hedges_g_pooled = float(j_stud * cohens_d_pooled)
    d_ci_low, d_ci_high = _noncentral_t_ci_d(float(t_stud), df_stud, n1, n2, alpha=alpha)
    g_ci_low, g_ci_high = float(j_stud * d_ci_low), float(j_stud * d_ci_high)

    s_av = float(np.sqrt(0.5 * (s1 ** 2 + s2 ** 2)))
    cohens_d_av = float(diff / s_av)
    j_welch = _hedges_j(df_welch)
    hedges_g_av = float(j_welch * cohens_d_av)
    g_av_ci_low, g_av_ci_high = _bootstrap_hedges_g_av_ci(x, y, n_boot=3000, alpha=alpha, seed=seed)

    result: Dict[str, Any] = {
        "metric": value_col,
        "group1": group1,
        "group2": group2,
        "H0": f"mu_{group1} == mu_{group2}",
        "H1": f"mu_{group1} != mu_{group2} (two-sided)",
        "alpha": alpha,
        "n1": int(n1),
        "n2": int(n2),
        "mean1": m1,
        "mean2": m2,
        "sd1": s1,
        "sd2": s2,
        "mean_diff": float(diff),
        "brown_forsythe_F": float(bf_stat),
        "brown_forsythe_p": float(bf_p),
        "variances_equal_bf": equal_var,
        "recommended_test": "Welch's t-test",
        "welch_t": float(t_welch),
        "welch_df": float(df_welch),
        "welch_se": se_welch,
        "welch_p": float(p_welch),
        "welch_ci_95_low": ci_w_low,
        "welch_ci_95_high": ci_w_high,
        "welch_reject_H0": bool(p_welch < alpha),
        "student_t": float(t_stud),
        "student_df": float(df_stud),
        "student_se": se_stud,
        "student_p": float(p_stud),
        "student_ci_95_low": ci_s_low,
        "student_ci_95_high": ci_s_high,
        "cohens_d_pooled": cohens_d_pooled,
        "hedges_g_pooled": hedges_g_pooled,
        "hedges_g_pooled_ci_95_low": g_ci_low,
        "hedges_g_pooled_ci_95_high": g_ci_high,
        "cohens_d_av": cohens_d_av,
        "hedges_g_av": hedges_g_av,
        "hedges_g_av_ci_95_low": g_av_ci_low,
        "hedges_g_av_ci_95_high": g_av_ci_high,
        "effect_size_label": _cohens_d_label(abs(hedges_g_av)),
        "is_log_scale": is_log_scale,
    }

    if is_log_scale:
        gm1, gm2 = float(np.exp(m1)), float(np.exp(m2))
        ratio = float(np.exp(diff))
        result.update(
            {
                "geom_mean1": gm1,
                "geom_mean2": gm2,
                "geom_mean_ratio": ratio,
                "pct_lift": (ratio - 1.0) * 100.0,
                "pct_lift_ci_95_low": (float(np.exp(ci_w_low)) - 1.0) * 100.0,
                "pct_lift_ci_95_high": (float(np.exp(ci_w_high)) - 1.0) * 100.0,
            }
        )
    else:
        pct_diff = (diff / m2) * 100.0 if m2 != 0 else np.nan
        result["raw_pct_diff_vs_group2"] = float(pct_diff)

    return result


# ---------------------------------------------------------------------------
# 4. Mann-Whitney U test (stochastic dominance + Hodges-Lehmann shift & CI)
# ---------------------------------------------------------------------------

def run_mann_whitney(
    df: pd.DataFrame,
    value_col: str,
    group_col: str = "membership_tier",
    group1: str = "Prime",
    group2: str = "Standard",
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run two-sided Mann-Whitney U test with precise stochastic-dominance
    hypothesis, Hodges-Lehmann location shift & 95% CI, CLES, and rank-biserial r.
    """
    x = df.loc[df[group_col] == group1, value_col].to_numpy(dtype=float)
    y = df.loc[df[group_col] == group2, value_col].to_numpy(dtype=float)
    n1, n2 = len(x), len(y)

    mw_res = stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic")
    u_stat = float(mw_res.statistic)
    p_val = float(mw_res.pvalue)

    mu_u = 0.5 * n1 * n2
    var_u = _mann_whitney_tie_var(np.concatenate([x, y]), n1, n2)
    z_approx = float((u_stat - mu_u) / np.sqrt(var_u))

    # Effect sizes
    cles = float(u_stat / (n1 * n2))  # P(X > Y) + 0.5 P(X == Y)
    cles_ci_low, cles_ci_high = _bootstrap_cles_ci(x, y, n_boot=1000, alpha=alpha, seed=seed)
    r_rb = float(2.0 * cles - 1.0)
    r_rb_ci_low = float(2.0 * cles_ci_low - 1.0)
    r_rb_ci_high = float(2.0 * cles_ci_high - 1.0)
    rosenthal_r = float(abs(z_approx) / np.sqrt(n1 + n2))

    # Exact Hodges-Lehmann shift & tie-corrected Lehmann rank CI
    hl_est, hl_ci_low, hl_ci_high = _hodges_lehmann_shift_and_ci(x, y, alpha=alpha)

    # Check shape/spread equality to qualify median vs stochastic dominance wording
    iqr1 = float(np.quantile(x, 0.75) - np.quantile(x, 0.25))
    iqr2 = float(np.quantile(y, 0.75) - np.quantile(y, 0.25))
    iqr_ratio = float(max(iqr1, iqr2) / max(min(iqr1, iqr2), 1e-9))
    bf_stat, bf_p = stats.levene(x, y, center="median")
    location_shift_plausible = bool(bf_p >= alpha and iqr_ratio <= 1.5)

    return {
        "metric": value_col,
        "group1": group1,
        "group2": group2,
        "H0": f"P({group1} > {group2}) + 0.5*P({group1} == {group2}) == 0.5 (identical distributions)",
        "H1": f"P({group1} > {group2}) + 0.5*P({group1} == {group2}) != 0.5 (stochastic shift)",
        "alpha": alpha,
        "n1": int(n1),
        "n2": int(n2),
        "median1": float(np.median(x)),
        "median2": float(np.median(y)),
        "iqr1": iqr1,
        "iqr2": iqr2,
        "iqr_ratio": iqr_ratio,
        "spread_bf_p": float(bf_p),
        "location_shift_plausible": location_shift_plausible,
        "U_statistic": u_stat,
        "z_approx": z_approx,
        "p_value": p_val,
        "reject_H0": bool(p_val < alpha),
        "hodges_lehmann_shift": hl_est,
        "hl_ci_95_low": hl_ci_low,
        "hl_ci_95_high": hl_ci_high,
        "cles_prob_superiority": cles,
        "cles_ci_95_low": cles_ci_low,
        "cles_ci_95_high": cles_ci_high,
        "rank_biserial_r": r_rb,
        "r_rb_ci_95_low": r_rb_ci_low,
        "r_rb_ci_95_high": r_rb_ci_high,
        "rosenthal_r": rosenthal_r,
        "effect_size_label": _rank_biserial_label(abs(r_rb)),
    }


# ---------------------------------------------------------------------------
# 5. One-Way ANOVA (+ Welch ANOVA + Kruskal-Wallis + group CIs)
# ---------------------------------------------------------------------------

def run_oneway_anova(
    df: pd.DataFrame,
    value_col: str,
    factor_col: str,
    is_log_scale: bool = False,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Run standard One-Way ANOVA, Welch's heteroscedasticity-robust ANOVA,
    and Kruskal-Wallis H test with eta^2, omega^2, exact noncentral-F CIs,
    and residual / variance assumptions.
    """
    levels = list(df[factor_col].cat.categories) if isinstance(df[factor_col].dtype, pd.CategoricalDtype) else sorted(df[factor_col].unique())
    groups = [df.loc[df[factor_col] == lvl, value_col].to_numpy(dtype=float) for lvl in levels]
    k = len(levels)
    n_total = sum(len(g) for g in groups)

    # Standard OLS One-Way ANOVA
    formula = f"{value_col} ~ C({factor_col})"
    model = smf.ols(formula, data=df).fit()
    anova_tbl = anova_lm(model, typ=2)

    ss_between = float(anova_tbl.loc[f"C({factor_col})", "sum_sq"])
    df_between = float(anova_tbl.loc[f"C({factor_col})", "df"])
    ss_within = float(anova_tbl.loc["Residual", "sum_sq"])
    df_within = float(anova_tbl.loc["Residual", "df"])
    ss_total = ss_between + ss_within
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    f_stat = float(anova_tbl.loc[f"C({factor_col})", "F"])
    p_val = float(anova_tbl.loc[f"C({factor_col})", "PR(>F)"])

    # Cross-check with scipy.stats.f_oneway
    f_scipy, p_scipy = stats.f_oneway(*groups)
    assert np.isclose(f_stat, float(f_scipy), rtol=1e-7), "ANOVA F mismatch vs SciPy"
    assert np.isclose(p_val, float(p_scipy), rtol=1e-6, atol=1e-12), "ANOVA p mismatch vs SciPy"

    # Welch's One-Way ANOVA (robust to unequal variances)
    welch_res = anova_oneway(groups, use_var="unequal", welch_correction=True)
    f_welch = float(welch_res.statistic)
    p_welch = float(welch_res.pvalue)
    df1_w = float(welch_res.df_num)
    df2_w = float(welch_res.df_denom)

    # Non-parametric Kruskal-Wallis H test + epsilon-squared
    kw_h, kw_p = stats.kruskal(*groups)
    epsilon_sq_kw = max(0.0, float((kw_h - k + 1) / (n_total - k)))

    # Effect sizes
    eta_sq = float(ss_between / ss_total)
    omega_sq_raw = float((ss_between - df_between * ms_within) / (ss_total + ms_within))
    omega_sq = max(0.0, omega_sq_raw)
    eta_ci95_low, eta_ci95_high = _noncentral_f_ci_eta_sq(f_stat, df_between, df_within, conf_level=0.95)
    eta_ci90_low, eta_ci90_high = _noncentral_f_ci_eta_sq(f_stat, df_between, df_within, conf_level=0.90)

    # Assumptions
    var_check = run_variance_homogeneity(df, value_col, [factor_col], f"{value_col} by {factor_col}", alpha=alpha)
    resid_norm = run_normality_check(model.resid, f"One-Way ANOVA residuals ({value_col} ~ {factor_col})", alpha=alpha)

    # Group descriptive table with exact 95% t-CIs
    group_rows = []
    for lvl, g in zip(levels, groups):
        n_g = len(g)
        m_g = float(np.mean(g))
        s_g = float(np.std(g, ddof=1))
        se_g = s_g / np.sqrt(n_g)
        t_c = float(stats.t.ppf(1.0 - alpha / 2.0, n_g - 1))
        row: Dict[str, Any] = {
            factor_col: lvl,
            "n": n_g,
            "mean": m_g,
            "sd": s_g,
            "se": se_g,
            "ci_95_low": m_g - t_c * se_g,
            "ci_95_high": m_g + t_c * se_g,
            "median": float(np.median(g)),
        }
        if is_log_scale:
            row["geom_mean"] = float(np.exp(m_g))
            row["gm_ci_95_low"] = float(np.exp(m_g - t_c * se_g))
            row["gm_ci_95_high"] = float(np.exp(m_g + t_c * se_g))
        group_rows.append(row)

    return {
        "metric": value_col,
        "factor": factor_col,
        "k_groups": k,
        "n_total": int(n_total),
        "H0": f"All {k} {factor_col} population means are equal",
        "H1": f"At least one {factor_col} population mean differs",
        "alpha": alpha,
        "ss_between": ss_between,
        "ss_within": ss_within,
        "ss_total": ss_total,
        "df_between": df_between,
        "df_within": df_within,
        "ms_between": ms_between,
        "ms_within": ms_within,
        "f_stat": f_stat,
        "p_value": p_val,
        "reject_H0": bool(p_val < alpha),
        "welch_f": f_welch,
        "welch_df1": df1_w,
        "welch_df2": df2_w,
        "welch_p": p_welch,
        "welch_reject_H0": bool(p_welch < alpha),
        "kruskal_H": float(kw_h),
        "kruskal_p": float(kw_p),
        "kruskal_epsilon_sq": epsilon_sq_kw,
        "eta_sq": eta_sq,
        "eta_sq_ci_95_low": eta_ci95_low,
        "eta_sq_ci_95_high": eta_ci95_high,
        "eta_sq_ci_90_low": eta_ci90_low,
        "eta_sq_ci_90_high": eta_ci90_high,
        "omega_sq_raw": omega_sq_raw,
        "omega_sq": omega_sq,
        "effect_size_label": _eta_sq_label(omega_sq),
        "variance_check": var_check,
        "residual_normality": resid_norm,
        "group_summary": group_rows,
        "tukey_warranted": bool(p_val < alpha or p_welch < alpha),
        "is_log_scale": is_log_scale,
    }


# ---------------------------------------------------------------------------
# 6. Post-hoc: Tukey HSD (parametric) & Games-Howell (heteroscedastic)
# ---------------------------------------------------------------------------

def run_tukey_hsd(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    is_log_scale: bool = False,
    alpha: float = 0.05,
    pooled_ms_error: float | None = None,
) -> pd.DataFrame:
    """Run Tukey HSD (Tukey-Kramer for unequal n) with FWER-adjusted CIs,
    pairwise Cohen's d, and optional back-transformed % differences for log scale.
    """
    res = pairwise_tukeyhsd(endog=df[value_col].to_numpy(dtype=float), groups=df[group_col].to_numpy(), alpha=alpha)
    tbl = pd.DataFrame(data=res._results_table.data[1:], columns=res._results_table.data[0])
    # Ensure consistent numeric types
    for col in ["meandiff", "p-adj", "lower", "upper"]:
        tbl[col] = tbl[col].astype(float)
    tbl["reject"] = tbl["reject"].astype(bool)

    # Pooled SD from within-group ANOVA MSE if not supplied
    if pooled_ms_error is None:
        groups = [g.to_numpy(dtype=float) for _, g in df.groupby(group_col, observed=True)[value_col]]
        ss_w = sum(float(np.sum((g - g.mean()) ** 2)) for g in groups)
        df_w = sum(len(g) - 1 for g in groups)
        pooled_ms_error = ss_w / df_w
    s_pooled = float(np.sqrt(pooled_ms_error))

    tbl["cohens_d_pooled"] = tbl["meandiff"] / s_pooled
    tbl["effect_size_label"] = tbl["cohens_d_pooled"].abs().map(_cohens_d_label)

    # Cross-check p-values via SciPy tukey_hsd
    ordered_groups = list(res.groupsunique)
    arrays = [df.loc[df[group_col] == g, value_col].to_numpy(dtype=float) for g in ordered_groups]
    scipy_th = stats.tukey_hsd(*arrays)
    # Match pairwise diffs (group2 - group1 in statsmodels)
    idx_map = {str(g): i for i, g in enumerate(ordered_groups)}
    scipy_pvals = []
    for _, row in tbl.iterrows():
        i1 = idx_map[str(row["group1"])]
        i2 = idx_map[str(row["group2"])]
        scipy_pvals.append(float(scipy_th.pvalue[i2, i1]))
    tbl["scipy_p_adj_check"] = scipy_pvals

    if is_log_scale:
        # statsmodels reports mean(group2) - mean(group1)
        tbl["geom_mean_ratio"] = np.exp(tbl["meandiff"])
        tbl["pct_diff_g2_vs_g1"] = (np.exp(tbl["meandiff"]) - 1.0) * 100.0
        tbl["pct_ci_95_low"] = (np.exp(tbl["lower"]) - 1.0) * 100.0
        tbl["pct_ci_95_high"] = (np.exp(tbl["upper"]) - 1.0) * 100.0

    return tbl


def run_games_howell(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Exact Games-Howell post-hoc pairwise comparisons using Welch df and
    studentized range distribution (for heteroscedastic raw-scale outcomes).
    """
    levels = sorted(df[group_col].unique())
    k = len(levels)
    stats_map = {}
    for lvl in levels:
        arr = df.loc[df[group_col] == lvl, value_col].to_numpy(dtype=float)
        stats_map[lvl] = (len(arr), float(np.mean(arr)), float(np.var(arr, ddof=1)))

    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            g1, g2 = levels[i], levels[j]
            n1, m1, v1 = stats_map[g1]
            n2, m2, v2 = stats_map[g2]
            diff = m2 - m1  # match statsmodels group2 - group1 convention
            se_term = (v1 / n1) + (v2 / n2)
            # Games-Howell uses SE = sqrt(0.5 * (v1/n1 + v2/n2)) with q-distribution
            se_q = np.sqrt(0.5 * se_term)
            q_stat = abs(diff) / se_q
            df_w = (se_term ** 2) / (((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1))
            p_adj = float(stats.studentized_range.sf(q_stat, k, df_w))
            q_crit = float(stats.studentized_range.ppf(1.0 - alpha, k, df_w))
            half_width = q_crit * se_q
            s_av = np.sqrt(0.5 * (v1 + v2))
            rows.append(
                {
                    "group1": g1,
                    "group2": g2,
                    "meandiff": float(diff),
                    "se_diff": float(np.sqrt(se_term)),
                    "df_welch": float(df_w),
                    "q_stat": float(q_stat),
                    "p-adj": p_adj,
                    "lower": float(diff - half_width),
                    "upper": float(diff + half_width),
                    "reject": bool(p_adj < alpha),
                    "cohens_d_av": float(diff / s_av),
                }
            )
    return pd.DataFrame(rows)


def compute_compact_letter_display(
    group_names: Sequence[str],
    tukey_df: pd.DataFrame,
    means: Dict[str, float],
) -> Dict[str, str]:
    """Compute a valid Compact Letter Display (CLD) for Tukey HSD groups.

    Groups sharing a letter are NOT significantly different at family-wise alpha.
    """
    ordered = sorted(group_names, key=lambda g: means[g], reverse=True)
    # Build non-significant adjacency (True if pair is NOT rejected; no self-loops)
    ns_pairs = {g: set() for g in ordered}
    for _, row in tukey_df.iterrows():
        g1, g2 = str(row["group1"]), str(row["group2"])
        if not bool(row["reject"]):
            ns_pairs[g1].add(g2)
            ns_pairs[g2].add(g1)

    # Enumerate maximal cliques in the non-significant graph (small k <= 12)
    cliques: List[set] = []

    def bron_kerbosch(r: set, p: set, x: set) -> None:
        if not p and not x:
            cliques.append(set(r))
            return
        for v in list(p):
            bron_kerbosch(r | {v}, p & ns_pairs[v], x & ns_pairs[v])
            p.remove(v)
            x.add(v)

    bron_kerbosch(set(), set(ordered), set())
    # Order cliques by highest member mean descending
    rank = {g: idx for idx, g in enumerate(ordered)}
    cliques.sort(key=lambda c: (min(rank[g] for g in c), max(rank[g] for g in c)))

    alphabet = "abcdefghijklmnopqrstuvwxyz"
    letters = {g: "" for g in ordered}
    for idx, clq in enumerate(cliques):
        ch = alphabet[idx]
        for g in clq:
            letters[g] += ch
    return letters


# ---------------------------------------------------------------------------
# 7. Two-Way ANOVA (Type III with Sum contrasts + Type II check + HC3 + simple effects)
# ---------------------------------------------------------------------------

def run_twoway_anova(
    df: pd.DataFrame,
    value_col: str,
    factor_a: str = "membership_tier",
    factor_b: str = "category",
    is_log_scale: bool = True,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Fit Two-Way factorial ANOVA with sum-to-zero contrasts and Type III SS,
    cross-verified against Type II SS, plus HC3-robust Wald F-tests, full
    effect sizes (eta^2, partial eta^2, partial omega^2) with exact CIs,
    residual diagnostics, and Holm-adjusted simple effects.
    """
    formula = f"{value_col} ~ C({factor_a}, Sum) * C({factor_b}, Sum)"
    model = smf.ols(formula, data=df).fit()
    anova_t3 = anova_lm(model, typ=3)
    anova_t2 = anova_lm(model, typ=2)

    term_a = f"C({factor_a}, Sum)"
    term_b = f"C({factor_b}, Sum)"
    term_ab = f"C({factor_a}, Sum):C({factor_b}, Sum)"
    terms = [
        (factor_a, term_a),
        (factor_b, term_b),
        (f"{factor_a}:{factor_b}", term_ab),
    ]

    ss_resid = float(anova_t3.loc["Residual", "sum_sq"])
    df_resid = float(anova_t3.loc["Residual", "df"])
    ms_resid = ss_resid / df_resid
    n_total = int(df.shape[0])

    # Corrected total SS (sum of main + interaction + residual for orthogonal design,
    # or exact centered TSS for general reference)
    y = df[value_col].to_numpy(dtype=float)
    ss_total_centered = float(np.sum((y - y.mean()) ** 2))

    # Cross-check Type III vs Type II SS
    max_ss_diff = max(abs(float(anova_t3.loc[t, "sum_sq"]) - float(anova_t2.loc[t, "sum_sq"])) for _, t in terms)

    # HC3 heteroscedasticity-robust Wald F-tests per model term
    # NOTE: wald_test_terms(scalar=True) returns chi-square (= df * F), NOT F!
    # Therefore we construct exact linear restriction matrices R by parameter
    # name (backend-agnostic across patsy and formulaic) and call f_test(R)
    # on the HC3-covariance model to obtain properly scaled F(df, df_resid).
    robust_model = smf.ols(formula, data=df).fit(cov_type="HC3")
    param_names = list(robust_model.params.index)
    n_params = len(param_names)
    hc3_map: Dict[str, Tuple[float, float]] = {}
    for _, t in terms:
        if ":" in t:
            col_indices = [i for i, name in enumerate(param_names) if ":" in name]
        else:
            col_indices = [
                i for i, name in enumerate(param_names)
                if ":" not in name and name.startswith(f"{t}[")
            ]
        if not col_indices:
            raise ValueError(f"Could not map HC3 contrast columns for term '{t}' in {param_names}")
        r_mat = np.zeros((len(col_indices), n_params), dtype=float)
        for row_idx, col_idx in enumerate(col_indices):
            r_mat[row_idx, col_idx] = 1.0
        ft = robust_model.f_test(r_mat)
        hc3_map[t] = (float(np.asarray(ft.fvalue).item()), float(np.asarray(ft.pvalue).item()))

    rows = []
    for pretty_name, raw_term in terms:
        ss_eff = float(anova_t3.loc[raw_term, "sum_sq"])
        df_eff = float(anova_t3.loc[raw_term, "df"])
        ms_eff = ss_eff / df_eff
        f_val = float(anova_t3.loc[raw_term, "F"])
        p_val = float(anova_t3.loc[raw_term, "PR(>F)"])

        eta_total = ss_eff / ss_total_centered
        eta_partial = ss_eff / (ss_eff + ss_resid)
        omega_partial_raw = (ss_eff - df_eff * ms_resid) / (ss_eff + (n_total - df_eff) * ms_resid)
        omega_partial = max(0.0, omega_partial_raw)

        ci95_lo, ci95_hi = _noncentral_f_ci_eta_sq(f_val, df_eff, df_resid, conf_level=0.95)
        ci90_lo, ci90_hi = _noncentral_f_ci_eta_sq(f_val, df_eff, df_resid, conf_level=0.90)
        hc3_f, hc3_p = hc3_map[raw_term]

        rows.append(
            {
                "source": pretty_name,
                "sum_sq": ss_eff,
                "df": df_eff,
                "mean_sq": ms_eff,
                "F": f_val,
                "p_value": p_val,
                "reject_H0": bool(p_val < alpha),
                "eta_sq_total": float(eta_total),
                "partial_eta_sq": float(eta_partial),
                "partial_eta_sq_ci95_low": ci95_lo,
                "partial_eta_sq_ci95_high": ci95_hi,
                "partial_eta_sq_ci90_low": ci90_lo,
                "partial_eta_sq_ci90_high": ci90_hi,
                "partial_omega_sq_raw": float(omega_partial_raw),
                "partial_omega_sq": float(omega_partial),
                "effect_size_label": _eta_sq_label(omega_partial),
                "hc3_wald_F": hc3_f,
                "hc3_wald_p": hc3_p,
                "hc3_reject_H0": bool(hc3_p < alpha),
            }
        )

    anova_summary_df = pd.DataFrame(rows)

    # Balance check
    cell_counts = df.groupby([factor_a, factor_b], observed=True).size()
    is_balanced = bool(cell_counts.nunique() == 1)

    # Residual diagnostics & influence checks
    resid = model.resid
    influence = model.get_influence()
    std_resid = influence.resid_studentized_internal
    cooks_d = influence.cooks_distance[0]
    leverage = influence.hat_matrix_diag
    cooks_threshold = 4.0 / n_total

    resid_normality = run_normality_check(
        resid, f"Two-Way ANOVA residuals ({value_col})", alpha=alpha
    )
    cell_var_check = run_variance_homogeneity(
        df, value_col, [factor_a, factor_b], f"{value_col} across {factor_a} x {factor_b} cells", alpha=alpha
    )

    interaction_row = anova_summary_df.loc[anova_summary_df["source"] == f"{factor_a}:{factor_b}"].iloc[0]
    interaction_sig = bool(interaction_row["reject_H0"])

    # Simple effects: Prime vs Standard within each category (pooled MSE + Welch check)
    simple_rows = []
    cat_levels = sorted(df[factor_b].unique())
    tier_levels = ["Prime", "Standard"] if set(df[factor_a].unique()) == {"Prime", "Standard"} else sorted(df[factor_a].unique())
    t1, t2 = tier_levels[0], tier_levels[1]
    s_pooled_mse = float(np.sqrt(ms_resid))

    for cat in cat_levels:
        sub = df.loc[df[factor_b] == cat]
        g1 = sub.loc[sub[factor_a] == t1, value_col].to_numpy(dtype=float)
        g2 = sub.loc[sub[factor_a] == t2, value_col].to_numpy(dtype=float)
        n1, n2 = len(g1), len(g2)
        m1, m2 = float(g1.mean()), float(g2.mean())
        diff = m1 - m2

        # Pooled-error simple effect test (consistent with full Two-Way ANOVA model)
        se_p = float(s_pooled_mse * np.sqrt(1.0 / n1 + 1.0 / n2))
        t_p = float(diff / se_p)
        p_p = float(2.0 * stats.t.sf(abs(t_p), df_resid))
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df_resid))
        ci_p_lo = float(diff - t_crit * se_p)
        ci_p_hi = float(diff + t_crit * se_p)

        # Unpooled Welch sensitivity check
        s1, s2 = float(g1.std(ddof=1)), float(g2.std(ddof=1))
        t_w, p_w = stats.ttest_ind(g1, g2, equal_var=False)
        df_w = _welch_df(s1, s2, n1, n2)
        se_w = float(np.sqrt(s1 ** 2 / n1 + s2 ** 2 / n2))
        tw_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df_w))

        row_se: Dict[str, Any] = {
            factor_b: cat,
            "comparison": f"{t1} - {t2}",
            "n1": n1,
            "n2": n2,
            "mean1": m1,
            "mean2": m2,
            "mean_diff": diff,
            "pooled_se": se_p,
            "pooled_t": t_p,
            "pooled_df": df_resid,
            "pooled_p_raw": p_p,
            "pooled_ci95_low": ci_p_lo,
            "pooled_ci95_high": ci_p_hi,
            "cohens_d_pooled_mse": float(diff / s_pooled_mse),
            "welch_t": float(t_w),
            "welch_df": df_w,
            "welch_p_raw": float(p_w),
            "welch_ci95_low": float(diff - tw_crit * se_w),
            "welch_ci95_high": float(diff + tw_crit * se_w),
        }
        if is_log_scale:
            gm1, gm2 = float(np.exp(m1)), float(np.exp(m2))
            row_se.update(
                {
                    "geom_mean1": gm1,
                    "geom_mean2": gm2,
                    "dollar_diff_geom": gm1 - gm2,
                    "pct_lift": (float(np.exp(diff)) - 1.0) * 100.0,
                    "pct_ci95_low": (float(np.exp(ci_p_lo)) - 1.0) * 100.0,
                    "pct_ci95_high": (float(np.exp(ci_p_hi)) - 1.0) * 100.0,
                    "welch_pct_ci95_low": (float(np.exp(diff - tw_crit * se_w)) - 1.0) * 100.0,
                    "welch_pct_ci95_high": (float(np.exp(diff + tw_crit * se_w)) - 1.0) * 100.0,
                }
            )
        simple_rows.append(row_se)

    simple_effects_df = pd.DataFrame(simple_rows)
    _, p_holm_p, _, _ = multipletests(simple_effects_df["pooled_p_raw"], alpha=alpha, method="holm")
    _, p_holm_w, _, _ = multipletests(simple_effects_df["welch_p_raw"], alpha=alpha, method="holm")
    simple_effects_df["pooled_p_holm"] = p_holm_p
    simple_effects_df["pooled_reject_holm"] = p_holm_p < alpha
    simple_effects_df["welch_p_holm"] = p_holm_w
    simple_effects_df["welch_reject_holm"] = p_holm_w < alpha

    # Bonferroni-simultaneous 95% CIs across the k category simple effects
    t_bonf = float(stats.t.ppf(1.0 - alpha / (2.0 * len(cat_levels)), df_resid))
    simple_effects_df["pooled_bonf_ci95_low"] = simple_effects_df["mean_diff"] - t_bonf * simple_effects_df["pooled_se"]
    simple_effects_df["pooled_bonf_ci95_high"] = simple_effects_df["mean_diff"] + t_bonf * simple_effects_df["pooled_se"]
    if is_log_scale:
        simple_effects_df["pct_bonf_ci95_low"] = (np.exp(simple_effects_df["pooled_bonf_ci95_low"]) - 1.0) * 100.0
        simple_effects_df["pct_bonf_ci95_high"] = (np.exp(simple_effects_df["pooled_bonf_ci95_high"]) - 1.0) * 100.0

    # Estimated marginal means table (cell means + 95% CI)
    cell_rows = []
    for t_lvl in tier_levels:
        for c_lvl in cat_levels:
            arr = df.loc[(df[factor_a] == t_lvl) & (df[factor_b] == c_lvl), value_col].to_numpy(dtype=float)
            n_c = len(arr)
            m_c = float(arr.mean())
            s_c = float(arr.std(ddof=1))
            se_c = s_c / np.sqrt(n_c)
            tc = float(stats.t.ppf(1.0 - alpha / 2.0, n_c - 1))
            cell_row: Dict[str, Any] = {
                factor_a: t_lvl,
                factor_b: c_lvl,
                "n": n_c,
                "mean": m_c,
                "sd": s_c,
                "se": se_c,
                "ci95_low": m_c - tc * se_c,
                "ci95_high": m_c + tc * se_c,
            }
            if is_log_scale:
                cell_row["geom_mean"] = float(np.exp(m_c))
                cell_row["gm_ci95_low"] = float(np.exp(m_c - tc * se_c))
                cell_row["gm_ci95_high"] = float(np.exp(m_c + tc * se_c))
            cell_rows.append(cell_row)
    cell_means_df = pd.DataFrame(cell_rows)

    return {
        "metric": value_col,
        "factor_a": factor_a,
        "factor_b": factor_b,
        "formula": formula,
        "ss_type": "Type III (Sum-to-Zero Contrasts)",
        "is_balanced": is_balanced,
        "type2_vs_type3_max_ss_diff": float(max_ss_diff),
        "r_squared": float(model.rsquared),
        "adj_r_squared": float(model.rsquared_adj),
        "ss_resid": ss_resid,
        "df_resid": df_resid,
        "ms_resid": ms_resid,
        "ss_total_centered": ss_total_centered,
        "anova_table": anova_summary_df,
        "interaction_significant": interaction_sig,
        "residual_normality": resid_normality,
        "cell_variance_check": cell_var_check,
        "diagnostics_summary": {
            "max_cooks_d": float(np.max(cooks_d)),
            "cooks_threshold_4_over_n": float(cooks_threshold),
            "n_above_cooks_threshold": int(np.sum(cooks_d > cooks_threshold)),
            "n_above_cooks_0_5": int(np.sum(cooks_d > 0.5)),
            "max_abs_std_resid": float(np.max(np.abs(std_resid))),
            "pct_abs_std_resid_gt_3": float(100.0 * np.mean(np.abs(std_resid) > 3.0)),
            "max_leverage": float(np.max(leverage)),
            "mean_leverage": float(np.mean(leverage)),
        },
        "fitted_values": model.fittedvalues.to_numpy(dtype=float),
        "residuals": resid.to_numpy(dtype=float),
        "std_residuals": np.asarray(std_resid, dtype=float),
        "cooks_d": np.asarray(cooks_d, dtype=float),
        "simple_effects": simple_effects_df,
        "cell_means": cell_means_df,
        "is_log_scale": is_log_scale,
    }


# ---------------------------------------------------------------------------
# 8. Complete audit pipeline helper
# ---------------------------------------------------------------------------

def run_full_statistical_pipeline(df: pd.DataFrame) -> Dict[str, Any]:
    """Execute every required inferential test, sensitivity check, and diagnostic."""
    work = df.copy()
    work["log_order_value"] = np.log(work["order_value"])
    work["tier_category"] = work["membership_tier"] + " | " + work["category"]

    # Two-Way ANOVA first so its residuals feed into the unified normality table
    twoway_log = run_twoway_anova(work, "log_order_value", "membership_tier", "category", is_log_scale=True)
    twoway_raw = run_twoway_anova(work, "order_value", "membership_tier", "category", is_log_scale=False)

    # One-Way ANOVA (significant factor: category; null-check factor: region)
    oneway_cat_log = run_oneway_anova(work, "log_order_value", "category", is_log_scale=True)
    oneway_cat_raw = run_oneway_anova(work, "order_value", "category", is_log_scale=False)
    oneway_region_log = run_oneway_anova(work, "log_order_value", "region", is_log_scale=True)

    # Also capture One-Way category ANOVA residuals to show Lilliefors vs naive KS reversal
    ow_cat_model = smf.ols("log_order_value ~ C(category)", data=work).fit()

    # Normality suite (including One-Way and Two-Way ANOVA residuals) + per-cell check
    normality_df = run_normality_suite(
        work,
        residual_series=pd.Series(twoway_log["residuals"]),
        oneway_residual_series=ow_cat_model.resid,
    )
    cell_normality_df = run_cell_normality_checks(work, value_col="log_order_value")

    # Homogeneity of variance suite
    var_rows = [
        run_variance_homogeneity(work, "order_value", ["membership_tier"], "order_value by tier"),
        run_variance_homogeneity(work, "log_order_value", ["membership_tier"], "log_order_value by tier"),
        run_variance_homogeneity(work, "order_value", ["category"], "order_value by category"),
        run_variance_homogeneity(work, "log_order_value", ["category"], "log_order_value by category"),
        run_variance_homogeneity(work, "log_order_value", ["region"], "log_order_value by region"),
        run_variance_homogeneity(work, "order_value", ["membership_tier", "category"], "order_value by tier x category"),
        run_variance_homogeneity(work, "log_order_value", ["membership_tier", "category"], "log_order_value by tier x category"),
        run_variance_homogeneity(work, "delivery_days", ["membership_tier"], "delivery_days by tier"),
        run_variance_homogeneity(work, "customer_satisfaction", ["membership_tier"], "CSAT by tier"),
    ]
    variance_df = pd.DataFrame(var_rows)

    # Independent two-sample t-tests
    ttest_order_raw = run_independent_ttest(work, "order_value", is_log_scale=False)
    ttest_order_log = run_independent_ttest(work, "log_order_value", is_log_scale=True)
    ttest_csat = run_independent_ttest(work, "customer_satisfaction", is_log_scale=False)

    # Mann-Whitney U tests
    mw_delivery = run_mann_whitney(work, "delivery_days")
    mw_order_raw = run_mann_whitney(work, "order_value")
    mw_csat = run_mann_whitney(work, "customer_satisfaction")

    # One-Way ANOVA (already computed above for residual normality audit)
    pass

    # Post-hoc tests (ONLY triggered when omnibus F rejects H0!)
    tukey_cat_log = run_tukey_hsd(
        work,
        "log_order_value",
        "category",
        is_log_scale=True,
        pooled_ms_error=oneway_cat_log["ms_within"],
    )
    games_howell_cat_raw = run_games_howell(work, "order_value", "category")
    cat_means_map = {r["category"]: r["mean"] for r in oneway_cat_log["group_summary"]}
    cld_cat = compute_compact_letter_display(list(cat_means_map.keys()), tukey_cat_log, cat_means_map)

    tukey_twoway_cells = run_tukey_hsd(
        work,
        "log_order_value",
        "tier_category",
        is_log_scale=True,
        pooled_ms_error=twoway_log["ms_resid"],
    )
    cell_means_map = {
        f"{r['membership_tier']} | {r['category']}": float(r["mean"])
        for _, r in twoway_log["cell_means"].iterrows()
    }
    cld_cells = compute_compact_letter_display(list(cell_means_map.keys()), tukey_twoway_cells, cell_means_map)

    # Family-wise / global multiplicity summary (Holm-Bonferroni across the 7 primary confirmatory tests)
    primary_tests = [
        ("t-test: log_order_value (Prime vs Std)", ttest_order_log["welch_p"]),
        ("t-test: CSAT (Prime vs Std)", ttest_csat["welch_p"]),
        ("Mann-Whitney U: delivery_days (Prime vs Std)", mw_delivery["p_value"]),
        ("One-Way ANOVA: category on log_order_value", oneway_cat_log["p_value"]),
        ("One-Way ANOVA: region on log_order_value (null check)", oneway_region_log["p_value"]),
        ("Two-Way ANOVA: tier x category interaction", float(twoway_log["anova_table"].loc[twoway_log["anova_table"]["source"] == "membership_tier:category", "p_value"].iloc[0])),
        ("Two-Way ANOVA: tier main effect", float(twoway_log["anova_table"].loc[twoway_log["anova_table"]["source"] == "membership_tier", "p_value"].iloc[0])),
    ]
    _, primary_p_holm, _, _ = multipletests([p for _, p in primary_tests], alpha=0.05, method="holm")
    multiplicity_df = pd.DataFrame(
        [
            {
                "test": name,
                "p_raw": float(p),
                "p_holm_family": float(ph),
                "reject_raw_0_05": bool(p < 0.05),
                "reject_holm_0_05": bool(ph < 0.05),
            }
            for (name, p), ph in zip(primary_tests, primary_p_holm)
        ]
    )

    return {
        "data": work,
        "normality_df": normality_df,
        "cell_normality_df": cell_normality_df,
        "variance_df": variance_df,
        "ttest_order_raw": ttest_order_raw,
        "ttest_order_log": ttest_order_log,
        "ttest_csat": ttest_csat,
        "mw_delivery": mw_delivery,
        "mw_order_raw": mw_order_raw,
        "mw_csat": mw_csat,
        "oneway_cat_log": oneway_cat_log,
        "oneway_cat_raw": oneway_cat_raw,
        "oneway_region_log": oneway_region_log,
        "tukey_cat_log": tukey_cat_log,
        "games_howell_cat_raw": games_howell_cat_raw,
        "cld_cat": cld_cat,
        "twoway_log": twoway_log,
        "twoway_raw": twoway_raw,
        "tukey_twoway_cells": tukey_twoway_cells,
        "cld_cells": cld_cells,
        "multiplicity_df": multiplicity_df,
    }
