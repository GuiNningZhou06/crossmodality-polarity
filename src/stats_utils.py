"""Statistical utilities shared by all analysis steps.

Conventions
-----------
- Two-sided Fisher exact test (scipy.stats.fisher_exact).
- Odds ratio from 2x2 table [[a, b], [c, d]] = (a*d)/(b*c).
- Woolf log-odds confidence intervals use the exact two-sided 97.5% standard normal quantile
  norm.ppf(0.975) = 1.959963984540054, never an approximate literal such as 1.96.
- Wilson score intervals for proportions.
- Benjamini-Hochberg FDR adjustment is performed explicitly per pre-specified family of tests
  (family size m is always reported alongside the adjusted q-value).
- Bootstrap intervals use numpy.random.Generator with an explicit deterministic seed.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy import stats

Z_975 = float(stats.norm.ppf(0.975))


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score confidence interval (proportions 0-1) for k successes in n trials."""
    if n == 0:
        return (float('nan'), float('nan'))
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def fisher_2x2(a: int, b: int, c: int, d: int) -> dict:
    """Fisher exact test and Woolf CI for table [[a, b], [c, d]] (group 1 vs group 2)."""
    a, b, c, d = int(a), int(b), int(c), int(d)
    _, p_val = stats.fisher_exact([[a, b], [c, d]], alternative='two-sided')
    zero_cell = min(a, b, c, d) == 0
    if not zero_cell:
        log_or = math.log((a * d) / (b * c))
        se = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
        or_val = math.exp(log_or)
        lo = math.exp(log_or - Z_975 * se)
        hi = math.exp(log_or + Z_975 * se)
        or_rep, lo_rep, hi_rep = or_val, lo, hi
        or_note = 'Woolf log-odds (uncorrected)'
    else:
        or_val, lo, hi = float('nan'), float('nan'), float('nan')
        # Haldane-Anscombe 0.5 continuity correction used ONLY to report effect size and 95% CI;
        # the significance P value always comes from the uncorrected two-sided Fisher exact test.
        aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        log_or_ha = math.log((aa * dd) / (bb * cc))
        se_ha = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
        or_rep = math.exp(log_or_ha)
        lo_rep = math.exp(log_or_ha - Z_975 * se_ha)
        hi_rep = math.exp(log_or_ha + Z_975 * se_ha)
        or_note = 'Haldane-Anscombe 0.5 correction for zero cell'
    return {
        'a': a, 'b': b, 'c': c, 'd': d,
        'n1': a + b, 'n2': c + d,
        'pct1': 100.0 * a / (a + b) if (a + b) else float('nan'),
        'pct2': 100.0 * c / (c + d) if (c + d) else float('nan'),
        'OR': or_val, 'lo': lo, 'hi': hi, 'P': float(p_val),
        'OR_report': or_rep, 'lo_report': lo_rep, 'hi_report': hi_rep,
        'zero_cell_corrected': bool(zero_cell), 'or_ci_note': or_note,
    }


def relative_reduction_ci(a1: int, n1: int, a0: int, n0: int) -> dict:
    """Risk ratio (p1/p0) and log-Wald CI on log scale; group 1 is target (ge) and group 0 reference (naive)."""
    p1, p0 = a1 / n1, a0 / n0
    rr = p1 / p0
    se_log = math.sqrt((1.0 - p1) / (n1 * p1) + (1.0 - p0) / (n0 * p0))
    lo, hi = math.exp(math.log(rr) - Z_975 * se_log), math.exp(math.log(rr) + Z_975 * se_log)
    return {
        'RR': rr, 'RR_lo': lo, 'RR_hi': hi,
        'rel_reduction_pct': 100.0 * (1.0 - rr),
        'rel_reduction_lo_pct': 100.0 * (1.0 - hi),
        'rel_reduction_hi_pct': 100.0 * (1.0 - lo),
    }


def bh_adjust(pvals: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg FDR within the explicitly passed family of tests."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = q
    return out.tolist()


def rank_biserial(x: Sequence[float], y: Sequence[float]) -> float:
    """Rank-biserial correlation r_rb = 2*U/(n1*n2) - 1 for x vs y (>0 means x tends larger)."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    u_stat = stats.mannwhitneyu(x_arr, y_arr, alternative='two-sided').statistic
    return float(2.0 * u_stat / (len(x_arr) * len(y_arr)) - 1.0)


def mann_whitney_with_effect(
    x: Sequence[float], y: Sequence[float], seed: int = 20261228, n_boot: int = 10000
) -> dict:
    """Two-sided Mann-Whitney U test with rank-biserial effect size and fixed-seed bootstrap CIs."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    res = stats.mannwhitneyu(x_arr, y_arr, alternative='two-sided')
    r_rb = rank_biserial(x_arr, y_arr)
    rng = np.random.default_rng(seed)
    n1, n2 = len(x_arr), len(y_arr)
    boots_rb = np.empty(n_boot, dtype=float)
    boots_md = np.empty(n_boot, dtype=float)
    for b_i in range(n_boot):
        xs = x_arr[rng.integers(0, n1, size=n1)]
        ys = y_arr[rng.integers(0, n2, size=n2)]
        u = stats.mannwhitneyu(xs, ys, alternative='two-sided').statistic
        boots_rb[b_i] = 2.0 * u / (n1 * n2) - 1.0
        boots_md[b_i] = float(np.median(xs) - np.median(ys))
    rb_lo, rb_hi = np.percentile(boots_rb, [2.5, 97.5])
    md_lo, md_hi = np.percentile(boots_md, [2.5, 97.5])
    return {
        'n1': n1, 'n2': n2,
        'med1': float(np.median(x_arr)), 'q1_1': float(np.percentile(x_arr, 25)), 'q3_1': float(np.percentile(x_arr, 75)),
        'med2': float(np.median(y_arr)), 'q1_2': float(np.percentile(y_arr, 25)), 'q3_2': float(np.percentile(y_arr, 75)),
        'median_diff': float(np.median(x_arr) - np.median(y_arr)),
        'median_diff_ci_lo': float(md_lo), 'median_diff_ci_hi': float(md_hi),
        'U': float(res.statistic), 'P': float(res.pvalue),
        'rank_biserial': r_rb, 'rb_ci_lo': float(rb_lo), 'rb_ci_hi': float(rb_hi),
        'n_boot': int(n_boot), 'seed': int(seed),
    }
