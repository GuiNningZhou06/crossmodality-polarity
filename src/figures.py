"""Generate all main (Fig. 1-6) and supplementary (Fig. S1-S2) figures from analysis outputs.

Every numeric annotation is read from statistics.json or analysis result CSVs.
Three-colour palette (#23364D, #9E2A2B, neutral grey); pure black text; marker shape + line-style
redundancy; no legend boxes; zero ticks shown. Physical width = 174 mm, RGB, 600 dpi.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

from src.plot_style import (
    C_PRIMARY, C_ACCENT, C_GREY, C_RULE, C_BLACK, FULL_WIDTH_IN,
    apply_rcparams, clean_ax, panel_label, sci_math, q_math,
    draw_col_text, draw_row_rules, save_figure,
)


# =============================================================================
# Helpers
# =============================================================================

def _rect(l: float, b: float, w: float, h: float) -> list[float]:
    return [l, b, w, h]


def _fnum(v: float, digits: int = 1) -> str:
    """Format a numeric value with a true typographic minus sign."""
    s = f'{v:.{digits}f}'
    return s.replace('-', '−')


def _forest_ci(ax, lo: float, hi: float, y: float, *, cap_half: float = 0.10,
               color: str = C_BLACK, lw: float = 1.15, zorder: int = 2) -> None:
    ax.plot([lo, hi], [y, y], color=color, lw=lw, solid_capstyle='butt', zorder=zorder)
    ax.plot([lo, lo], [y - cap_half, y + cap_half], color=color, lw=lw, solid_capstyle='butt', zorder=zorder)
    ax.plot([hi, hi], [y - cap_half, y + cap_half], color=color, lw=lw, solid_capstyle='butt', zorder=zorder)


def _ecdf_val(x_arr: np.ndarray, y_arr: np.ndarray, q: float) -> float:
    idx = int(np.searchsorted(x_arr, q, side='right')) - 1
    return float(y_arr[max(0, idx)])


def _sunflower_jitter(x_vals: np.ndarray, y_vals: np.ndarray, radius: float = 0.17) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic non-overlapping circular spread for coincident integer coordinates."""
    xs = np.array(x_vals, dtype=float)
    ys = np.array(y_vals, dtype=float)
    groups: dict[tuple[float, float], list[int]] = {}
    for i, (xv, yv) in enumerate(zip(xs, ys)):
        groups.setdefault((round(float(xv), 6), round(float(yv), 6)), []).append(i)
    for (_, _), idxs in groups.items():
        k = len(idxs)
        if k == 1:
            continue
        # inner ring for up to 6 points, outer concentric ring for the remainder
        for j, ii in enumerate(idxs):
            ring = 0 if j < 6 else 1
            cnt_ring = min(k, 6) if ring == 0 else (k - 6)
            a_ring = (2.0 * np.pi * (j if ring == 0 else j - 6) / max(1, cnt_ring)) + np.pi / 2.0
            r_use = radius * (0.82 if ring == 0 else 1.55)
            xs[ii] += r_use * np.cos(a_ring)
            ys[ii] += r_use * np.sin(a_ring)
    return xs, ys


def _unit_dot_pair(ax, n_left: int, n_right: int, *, total: int, ncols: int = 10, pitch_in: float = 0.0285,
                   y_base: float = 0.05, max_col_top: float = 0.80, pitch_x_in: float | None = None) -> tuple[float, float]:
    """Two square-grid unit-dot columns centred at x=0 (open circles) and x=100 (filled circles).

    Both columns share identical column count and physical pitch, so stack height reflects counts.
    """
    nrows_l = int(np.ceil(n_left / ncols))
    nrows_r = int(np.ceil(n_right / ncols))
    nrows_max = max(nrows_l, nrows_r)
    ax_w_in = ax.get_position().width * ax.figure.get_figwidth()
    ax_h_in = ax.get_position().height * ax.figure.get_figheight()
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    span_x = xlim[1] - xlim[0]
    span_y = ylim[1] - ylim[0]

    pitch_w_in = pitch_in  # physical pitch in inches (same in x and y for square grid)
    pitch_h_in = ((max_col_top - y_base) / max(1, nrows_max - 1)) * ax_h_in
    pitch_use = min(pitch_w_in, pitch_h_in)
    if pitch_x_in is not None:
        dx_data = pitch_x_in * span_x / ax_w_in
        dy_data = (max_col_top - y_base) / max(1, nrows_max - 1)
        min_pitch_pt = min(pitch_x_in * 72.0, dy_data * ax_h_in * 72.0)
        diam_pt = 0.72 * min_pitch_pt
        s_pt2 = max(1.5, diam_pt ** 2)
    else:
        dx_data = pitch_use * span_x / ax_w_in
        dy_data = pitch_use * span_y / ax_h_in
        diam_pt = 0.76 * pitch_use * 72.0
        s_pt2 = max(1.8, diam_pt ** 2)

    def _col(x_center: float, n: int, hollow: bool) -> float:
        xs_list, ys_list = [], []
        nrows = int(np.ceil(n / ncols))
        for r in range(nrows):
            cnt = min(ncols, n - r * ncols)
            row_xs = [x_center + (j - (ncols - 1) / 2.0) * dx_data for j in range(ncols)]
            if cnt < ncols:
                row_xs = row_xs[(ncols - cnt) // 2: (ncols - cnt) // 2 + cnt]
            for xv in row_xs:
                xs_list.append(xv)
                ys_list.append(y_base + r * dy_data)
        ax.scatter(xs_list, ys_list, s=s_pt2, marker='o',
                   facecolor='white' if hollow else C_ACCENT,
                   edgecolor=C_PRIMARY if hollow else C_ACCENT,
                   linewidth=0.45 if hollow else 0.15, zorder=3, clip_on=False)
        top_y = y_base + (nrows - 1) * dy_data
        half_ped = ((ncols - 1) / 2.0) * dx_data + 0.55 * dx_data
        ax.plot([x_center - half_ped, x_center + half_ped], [y_base - 0.65 * dy_data, y_base - 0.65 * dy_data],
                color=C_BLACK, lw=0.9, zorder=2)
        ax.text(x_center, top_y + 0.104, f"{n}", ha='center', va='bottom', fontsize=11.5, fontweight='bold', color=C_BLACK)
        ax.text(x_center, top_y + 0.020, f"{100.0 * n / total:.1f}%", ha='center', va='bottom',
                fontsize=7.3, color=C_BLACK, zorder=5)
        return top_y

    top_l = _col(0.0, n_left, True)
    top_r = _col(100.0, n_right, False)
    return top_l, top_r


def fig1(stats: dict, tables_dir: Path, fig_dir: Path) -> tuple[Path, Path]:
    apply_rcparams()
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 136 / 25.4))

    # Panel a: share of Open Targets eqtl study records per molecular class
    ra = _rect(0.235, 0.695, 0.365, 0.235)
    ax1 = fig.add_axes(ra)
    clean_ax(ax1)
    eq_map = {x['mol_class']: x for x in stats['label_audit']['eqtl_classes']}
    order_a = ['gene_level_ge', 'tx_isoform', 'exon', 'eqtl_other']
    labels_a = {
        'gene_level_ge': 'Gene-level (ge)',
        'tx_isoform': 'Transcript isoform (tx)',
        'exon': 'Exon interval (exon)',
        'eqtl_other': 'Array probe / other',
    }
    ya = [3.0, 2.0, 1.0, 0.0]
    for y, mc in zip(ya, order_a):
        item = eq_map[mc]
        is_ge = mc == 'gene_level_ge'
        ax1.plot([0.0, item['ci_lo']], [y, y], color=C_RULE, lw=1.0, zorder=1)
        _forest_ci(ax1, item['ci_lo'], item['ci_hi'], y, cap_half=0.11, color=C_BLACK, lw=1.2)
        ax1.scatter(item['pct'], y, marker='s' if is_ge else 'o', s=42,
                    facecolor=C_ACCENT if is_ge else 'white',
                    edgecolor=C_ACCENT if is_ge else C_PRIMARY, linewidth=1.15, zorder=4)
        draw_col_text(ax1, y, 0.632, f"{item['n_studies']:,}", size=7.8)
        draw_col_text(ax1, y, 0.756, f"{item['pct']:.2f}% ({item['ci_lo']:.2f}–{item['ci_hi']:.2f}%)", size=7.6)
    draw_col_text(ax1, 3.86, 0.632, 'Study count', bold=True, size=7.8)
    draw_col_text(ax1, 3.86, 0.756, 'Percentage (95% CI)', bold=True, size=7.8)
    draw_row_rules(ax1, [2.5, 1.5, 0.5], x0=0.622, x1=0.99, header_boundary_y=3.52)
    ax1.set_yticks(ya)
    ax1.set_yticklabels([labels_a[k] for k in order_a], fontsize=8.2)
    ax1.set_xlim(0, 42)
    ax1.set_xticks([0, 10, 20, 30, 40])
    ax1.set_ylim(-0.6, 4.25)
    ax1.set_xlabel(f"Share of all eQTL studies (total n = {stats['label_audit']['eqtl_total']:,})", fontsize=8.4)
    panel_label(ax1, 'a', x=-0.30, y=1.03)

    # Panel b: pair-level opposite-direction rates across mutually exclusive strata
    rb = _rect(0.235, 0.105, 0.365, 0.435)
    ax2 = fig.add_axes(rb)
    clean_ax(ax2)
    s_map = {x['key']: x for x in stats['pair_level']['strata']}
    order_b = ['naive', 'non_ge', 'tx_isoform', 'exon', 'eqtl_other', 'gene_level_ge']
    labels_b = {
        'naive': 'Naive pooled eQTL',
        'non_ge': 'Non-ge (mutually excl.)',
        'tx_isoform': 'Transcript isoform (tx)',
        'exon': 'Exon interval (exon)',
        'eqtl_other': 'Array probe (other)',
        'gene_level_ge': 'Pure gene-level (ge)',
    }
    naive_pct = s_map['naive']['pct']
    yb = [5.0, 4.0, 3.0, 2.0, 1.0, 0.0]
    ax2.axvline(naive_pct, color=C_GREY, ls=(0, (4, 2.5)), lw=1.0, zorder=1)
    for y, key in zip(yb, order_b):
        it = s_map[key]
        if key == 'naive':
            mk, fc, ec = 'D', '#C8CDD5', C_PRIMARY
        elif key == 'gene_level_ge':
            mk, fc, ec = 's', C_ACCENT, C_ACCENT
        else:
            mk, fc, ec = 'o', 'white', C_PRIMARY
        _forest_ci(ax2, it['ci_lo'], it['ci_hi'], y, cap_half=0.11, color=C_BLACK, lw=1.2)
        ax2.scatter(it['pct'], y, marker=mk, s=42, facecolor=fc, edgecolor=ec, linewidth=1.1, zorder=4)
        draw_col_text(ax2, y, 0.632, f"{it['opp']:,}/{it['n']:,}", size=7.8)
        draw_col_text(ax2, y, 0.756, f"{it['pct']:.2f}% ({it['ci_lo']:.2f}–{it['ci_hi']:.2f}%)", size=7.6)
    draw_col_text(ax2, 5.86, 0.632, 'Opp / total', bold=True, size=7.8)
    draw_col_text(ax2, 5.86, 0.756, 'Percentage (95% CI)', bold=True, size=7.8)
    draw_row_rules(ax2, [4.5, 3.5, 2.5, 1.5, 0.5], x0=0.622, x1=0.99, header_boundary_y=5.52)
    ax2.text(naive_pct, 5.86, f"Naive {naive_pct:.2f}%", ha='center', va='center', fontsize=7.3,
             color=C_BLACK, bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='none'), zorder=6)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([labels_b[k] for k in order_b], fontsize=8.2)
    ax2.set_xlim(0, 80)
    ax2.set_xticks([0, 20, 40, 60, 80])
    ax2.set_ylim(-0.6, 6.25)
    ax2.set_xlabel('Opposite-direction pairs (%, Wilson 95% CI)', fontsize=8.4)
    panel_label(ax2, 'b', x=-0.30, y=1.03)
    return save_figure(fig, fig_dir, 'Fig1')


# =============================================================================
# Fig. 2
# =============================================================================

def fig2(stats: dict, tables_dir: Path, fig_dir: Path) -> tuple[Path, Path]:
    apply_rcparams()
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 178 / 25.4))

    # Panel a: study-level signal opposite-direction rates with Fisher tests vs pure ge
    ra = _rect(0.215, 0.695, 0.33, 0.235)
    ax1 = fig.add_axes(ra)
    clean_ax(ax1)
    s_map = {x['key']: x for x in stats['signal_level']['strata']}
    comp_map = {x['key']: x for x in stats['signal_level']['fisher_vs_ge']}
    order = ['non_ge', 'tx_isoform', 'exon', 'eqtl_other', 'gene_level_ge']
    ylabels = {
        'non_ge': 'Non-ge (mutually excl.)', 'tx_isoform': 'Transcript isoform (tx)',
        'exon': 'Exon interval (exon)', 'eqtl_other': 'Array probe (other)',
        'gene_level_ge': 'Pure gene-level (ge)',
    }
    naive_sig = stats['signal_level']['naive_pct']
    ax1.axvline(naive_sig, color=C_GREY, ls=(0, (4, 2.5)), lw=1.0, zorder=1)
    key_to_ck = {'non_ge': 'non_ge_vs_ge', 'tx_isoform': 'tx_isoform_vs_ge',
                 'exon': 'exon_vs_ge', 'eqtl_other': 'eqtl_other_vs_ge'}
    ya = [4.0, 3.0, 2.0, 1.0, 0.0]
    for y, key in zip(ya, order):
        it = s_map[key]
        is_ge = key == 'gene_level_ge'
        _forest_ci(ax1, it['ci_lo'], it['ci_hi'], y, cap_half=0.11, color=C_BLACK, lw=1.2)
        ax1.scatter(it['pct'], y, marker='s' if is_ge else 'o', s=42,
                    facecolor=C_ACCENT if is_ge else 'white',
                    edgecolor=C_ACCENT if is_ge else C_PRIMARY, linewidth=1.1, zorder=4)
        draw_col_text(ax1, y, 0.575, f"{it['opp']:,}/{it['n']:,}", size=7.6)
        if key != 'gene_level_ge':
            f = comp_map[key_to_ck[key]]
            draw_col_text(ax1, y, 0.672, f"{f['OR']:.2f} ({f['lo']:.2f}–{f['hi']:.2f})", size=7.4)
            draw_col_text(ax1, y, 0.882, q_math(f['q_BH']), size=7.4)
        else:
            draw_col_text(ax1, y, 0.672, 'reference', size=7.4)
            draw_col_text(ax1, y, 0.882, '—', size=7.4)
    draw_col_text(ax1, 4.86, 0.575, 'Opp / total', bold=True, size=7.6)
    draw_col_text(ax1, 4.86, 0.672, 'OR (95% CI)', bold=True, size=7.6)
    draw_col_text(ax1, 4.86, 0.882, 'BH q', bold=True, size=7.6)
    draw_row_rules(ax1, [3.5, 2.5, 1.5, 0.5], x0=0.565, x1=0.99, header_boundary_y=4.52)
    ax1.text(naive_sig, 4.86, f"Pool {naive_sig:.2f}%", ha='center', va='center', fontsize=7.0,
             color=C_BLACK, bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='none'), zorder=6)
    ax1.set_yticks(ya)
    ax1.set_yticklabels([ylabels[k] for k in order], fontsize=8.2)
    ax1.set_xlim(0, 82)
    ax1.set_xticks([0, 20, 40, 60, 80])
    ax1.set_ylim(-0.6, 5.25)
    ax1.set_xlabel('Opposite-direction study-level QTL signals (%, Wilson 95% CI)', fontsize=8.4)
    panel_label(ax1, 'a', x=-0.33, y=1.03)

    # Panel b: ECDF of GWAS anchors bridged per signal (full width)
    rb = _rect(0.095, 0.385, 0.86, 0.235)
    ax2 = fig.add_axes(rb)
    clean_ax(ax2, grid_axis='y')
    sig_df = pd.read_csv(tables_dir / 'plot_independent_signals.csv')
    opp_a = np.sort(sig_df.loc[sig_df['is_opp'] == 1, 'n_gwas_anchors'].to_numpy(dtype=float))
    con_a = np.sort(sig_df.loc[sig_df['is_opp'] == 0, 'n_gwas_anchors'].to_numpy(dtype=float))
    xmax_ecdf = 120.0
    op = np.concatenate([[0], opp_a])
    oy = np.concatenate([[0], np.arange(1, len(opp_a) + 1) / len(opp_a)])
    cp = np.concatenate([[0], con_a])
    cy = np.concatenate([[0], np.arange(1, len(con_a) + 1) / len(con_a)])
    ax2.step(op[op <= xmax_ecdf], oy[op <= xmax_ecdf], where='post', color=C_ACCENT, lw=1.55, zorder=3)
    ax2.step(cp[cp <= xmax_ecdf], cy[cp <= xmax_ecdf], where='post', color=C_PRIMARY, lw=1.4, ls=(0, (4, 2)), zorder=3)

    mx_opp = np.array([5, 14, 28, 48, 75, 110], dtype=float)
    mx_con = np.array([5, 14, 28, 48, 75, 110], dtype=float)
    ax2.plot(mx_opp, [_ecdf_val(op, oy, q) for q in mx_opp], ls='none', marker='o', ms=4.6,
             mfc=C_ACCENT, mec='white', mew=0.7, zorder=6)
    ax2.plot(mx_con, [_ecdf_val(cp, cy, q) for q in mx_con], ls='none', marker='s', ms=4.7,
             mfc='white', mec=C_PRIMARY, mew=1.1, zorder=6)

    # Direct curve labels in clear regions with thin leaders and opaque white backing
    ax2.annotate(f"Concordant signals (n = {mw_n2(stats):,})", xy=(24, _ecdf_val(cp, cy, 24) + 0.006),
                 xytext=(24, 0.955),
                 ha='center', va='bottom', fontsize=7.4, color=C_BLACK,
                 bbox=dict(boxstyle='square,pad=0.12', fc='white', ec='none'),
                 arrowprops=dict(arrowstyle='-', color=C_GREY, lw=0.7, shrinkA=2, shrinkB=2), zorder=7)
    ax2.annotate(f"Opposite signals (n = {mw_n1(stats):,})", xy=(36, _ecdf_val(op, oy, 36) - 0.006),
                 xytext=(41, 0.62),
                 ha='left', va='center', fontsize=7.4, color=C_BLACK,
                 bbox=dict(boxstyle='square,pad=0.12', fc='white', ec='none'),
                 arrowprops=dict(arrowstyle='-', color=C_GREY, lw=0.7, shrinkA=2, shrinkB=2), zorder=7)

    mw = stats['anchor_multiplication']
    stat_lines = [
        f"Median: {mw['med1']:.0f} vs {mw['med2']:.0f} anchors",
        f"Mann–Whitney {sci_math(mw['P'], 2, with_p=True)}",
        f"Rank-biserial r = {mw['rank_biserial']:.3f} ({_fnum(mw['rb_ci_lo'], 3)} to {_fnum(mw['rb_ci_hi'], 3)})",
    ]
    for k, s_txt in enumerate(stat_lines):
        ax2.text(0.985, 0.335 - k * 0.088, s_txt, transform=ax2.transAxes, ha='right', va='top',
                 fontsize=7.4, fontweight='bold' if k == 1 else 'normal', color=C_BLACK)

    ax2.set_xlim(0, xmax_ecdf)
    ax2.set_xticks([0, 20, 40, 60, 80, 100, 120])
    ax2.set_ylim(0, 1.03)
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_yticklabels(['0', '0.25', '0.50', '0.75', '1.00'])
    ax2.set_xlabel('Distinct GWAS anchors bridged per signal', fontsize=8.4)
    ax2.set_ylabel('Cumulative proportion of signals', fontsize=8.4)
    panel_label(ax2, 'b', x=-0.05, y=1.04)

    # Panel c: cumulative concentration of reverse pairs on log k axis (full width)
    rc = _rect(0.095, 0.075, 0.86, 0.235)
    ax3 = fig.add_axes(rc)
    clean_ax(ax3)
    ex_all = pd.read_csv(tables_dir / 'esm_exon_intervals_all_419.csv')
    enst_s = pd.read_csv(tables_dir / 'plot_enst_sorted_opp.csv')
    ex_sorted = ex_all.sort_values(['opp', 'n'], ascending=[False, False], kind='mergesort')['opp'].to_numpy(dtype=float)
    tx_sorted = enst_s['opp'].to_numpy(dtype=float)
    kmax = 60
    ks = np.arange(1, kmax + 1)
    ex_cum = 100.0 * np.cumsum(ex_sorted[:kmax]) / ex_sorted.sum()
    tx_cum = 100.0 * np.cumsum(tx_sorted[:kmax]) / tx_sorted.sum()

    ax3.plot(ks, ex_cum, color=C_ACCENT, lw=1.55, ls='-', zorder=3)
    ax3.plot(ks, tx_cum, color=C_PRIMARY, lw=1.45, ls=(0, (4, 2)), zorder=3)
    mk_ks = np.array([1, 2, 5, 10, 20, 35, 60])
    ex_mk = np.array([ex_cum[k - 1] for k in mk_ks])
    tx_mk = np.array([tx_cum[k - 1] for k in mk_ks])
    ax3.plot(mk_ks, ex_mk, ls='none', marker='o', ms=4.3, mfc=C_ACCENT, mec='white', mew=0.6, zorder=5)
    ax3.plot(mk_ks, tx_mk, ls='none', marker='s', ms=4.3, mfc='white', mec=C_PRIMARY, mew=1.0, zorder=5)

    ex5 = stats['intrinsic_polarity']['exon']['top5_opp_share_pct']
    tx5 = stats['intrinsic_polarity']['tx']['top5_opp_share_pct']
    ax3.plot([5, 5], [0, ex5], color=C_GREY, lw=0.95, ls='--', zorder=1)
    ax3.scatter([5], [ex5], marker='o', s=46, facecolor=C_ACCENT, edgecolor=C_BLACK, lw=0.8, zorder=8)
    ax3.scatter([5], [tx5], marker='s', s=48, facecolor='white', edgecolor=C_PRIMARY, lw=1.3, zorder=8)
    ax3.annotate(f"{ex5:.2f}% (exon)", xy=(5, ex5 + 1.2), xytext=(5.0, 104.5),
                 ha='center', va='bottom', fontsize=7.5, fontweight='bold', color=C_BLACK,
                 bbox=dict(boxstyle='square,pad=0.12', fc='white', ec='none'),
                 arrowprops=dict(arrowstyle='-', color=C_GREY, lw=0.75, shrinkA=2, shrinkB=3), zorder=9)
    ax3.annotate(f"{tx5:.2f}% (tx)", xy=(5, tx5 - 1.4), xytext=(5.0, 54.0),
                 ha='center', va='top', fontsize=7.5, fontweight='bold', color=C_BLACK,
                 bbox=dict(boxstyle='square,pad=0.12', fc='white', ec='none'),
                 arrowprops=dict(arrowstyle='-', color=C_GREY, lw=0.75, shrinkA=2, shrinkB=3), zorder=9)

    # Inline line-style key in the empty lower-left region (no legend box)
    ax3.plot([1.12, 1.68], [18.5, 18.5], color=C_ACCENT, lw=1.55, ls='-')
    ax3.plot([1.38], [18.5], marker='o', ms=4.2, mfc=C_ACCENT, mec='white', mew=0.5)
    ax3.text(1.92, 18.5, 'Exon intervals', va='center', ha='left', fontsize=7.4, color=C_BLACK)
    ax3.plot([1.12, 1.68], [9.5, 9.5], color=C_PRIMARY, lw=1.45, ls=(0, (4, 2)))
    ax3.plot([1.38], [9.5], marker='s', ms=4.2, mfc='white', mec=C_PRIMARY, mew=0.9)
    ax3.text(1.92, 9.5, 'Transcript isoforms', va='center', ha='left', fontsize=7.4, color=C_BLACK)

    ax3.set_xscale('log')
    ax3.set_xlim(1, kmax)
    ax3.set_xticks([1, 2, 5, 10, 20, 50])
    ax3.set_xticklabels(['1', '2', '5', '10', '20', '50'])
    ax3.set_ylim(0, 114)
    ax3.set_yticks([0, 20, 40, 60, 80, 100])
    ax3.set_xlabel('Top-k entities ranked by reverse pairs (log scale)', fontsize=8.4)
    ax3.set_ylabel('Cumulative share of reverse pairs (%)', fontsize=8.4)
    panel_label(ax3, 'c', x=-0.05, y=1.04)
    return save_figure(fig, fig_dir, 'Fig2')


def mw_n1(stats: dict) -> int:
    return int(stats['anchor_multiplication']['n1'])


def mw_n2(stats: dict) -> int:
    return int(stats['anchor_multiplication']['n2'])


# =============================================================================
# Fig. 3
# =============================================================================

def fig3(stats: dict, tables_dir: Path, fig_dir: Path) -> tuple[Path, Path]:
    apply_rcparams()
    ip = stats['intrinsic_polarity']
    s_t = pd.read_csv(tables_dir / 'esm_table_s5_enst_entities.csv')
    s_e = pd.read_csv(tables_dir / 'esm_exon_intervals_all_419.csv')
    dual = pd.read_csv(tables_dir / 'esm_dual_polarity_genes_34.csv')
    fw, fh = FULL_WIDTH_IN, 154 / 25.4
    fig = plt.figure(figsize=(fw, fh))
    ax1 = fig.add_axes(_rect(0.115, 0.655, 0.335, 0.255))
    ax2 = fig.add_axes(_rect(0.575, 0.655, 0.335, 0.255))
    ax3 = fig.add_axes(_rect(0.115, 0.095, 0.335, 0.405))
    ax4 = fig.add_axes(_rect(0.575, 0.095, 0.335, 0.405))

    # a: ENST unit-dot columns
    ax1.set_xlim(-22, 122)
    ax1.set_ylim(0, 1.0)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.set_yticks([])
    clean_ax(ax1)
    _unit_dot_pair(ax1, int(ip['tx']['pure_concordant']), int(ip['tx']['pure_opposite']),
                   total=int(ip['tx']['total_enst']), ncols=10, pitch_in=0.029, y_base=0.055, max_col_top=0.76)
    ax1.text(50, 0.42, f"{int(ip['tx']['mixed'])}\nmixed isoforms", ha='center', va='center', fontsize=8.2, color=C_BLACK, linespacing=1.3)
    ax1.text(50, 0.985, f"{ip['tx']['total_enst']} ENST isoforms", ha='center', va='top', fontsize=8.2, fontweight='bold', color=C_BLACK)
    ax1.set_xlabel('Opposite pairs per ENST (%)', fontsize=8.3)

    # b: exon interval unit-dot columns plus 6 labelled intermediate diamonds (right-side badges)
    ax2.set_xlim(-22, 122)
    ax2.set_ylim(0, 1.0)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_yticks([])
    clean_ax(ax2)
    _unit_dot_pair(ax2, int(ip['exon']['pure_concordant']), int(ip['exon']['pure_opposite']),
                   total=int(ip['exon']['total_intervals']), ncols=8, pitch_in=0.0285,
                   y_base=0.05, max_col_top=0.64, pitch_x_in=0.0235)
    mid = s_e[(s_e['pct_opp'] > 0) & (s_e['pct_opp'] < 100)].copy().sort_values('pct_opp').reset_index(drop=True)
    slots_y = [0.18, 0.30, 0.42, 0.54, 0.71, 0.82]
    slot_assign = [slots_y[0], slots_y[2], slots_y[1], slots_y[5], slots_y[3], slots_y[4]]
    for i, r in mid.iterrows():
        xp = float(r['pct_opp'])
        yd = slot_assign[i]
        ax2.scatter([xp], [yd], s=30, marker='D', color=C_ACCENT, edgecolors=C_ACCENT, zorder=6, clip_on=False)
        ax2.text(xp + 2.4, yd, str(r['symbol']), ha='left', va='center', fontsize=7.2, fontstyle='italic',
                 color=C_BLACK, bbox=dict(boxstyle='square,pad=0.06', fc='white', ec='none'), zorder=7)
    ax2.text(50, 0.985, f"{ip['exon']['total_intervals']} exon intervals", ha='center', va='top',
             fontsize=8.2, fontweight='bold', color=C_BLACK)
    ax2.set_xlabel('Opposite pairs per exon interval (%)', fontsize=8.3)

    # c: pure-concordant vs pure-opposite ENST counts per gene (deterministic non-crowding cell spread)
    x_con = s_t.groupby('geneId')['all_con'].sum()
    y_opp = s_t.groupby('geneId')['all_opp'].sum()
    g = pd.DataFrame({'x': x_con, 'y': y_opp}).fillna(0).astype(int)
    both = g[(g['x'] > 0) & (g['y'] > 0)]
    single = g[~((g['x'] > 0) & (g['y'] > 0))]

    def cell_offsets(k: int, half: float = 0.35):
        if k <= 1:
            return [(0.0, 0.0)]
        rng = np.random.default_rng(20261229 + k)
        pts = []
        for _ in range(k):
            cands = rng.uniform(-half, half, size=(64, 2))
            if not pts:
                pts.append((float(cands[0][0]), float(cands[0][1])))
                continue
            arr = np.asarray(pts)
            d = np.min(np.sqrt(((cands[:, None, :] - arr[None, :, :]) ** 2).sum(axis=2)), axis=1)
            best = cands[int(np.argmax(d))]
            pts.append((float(best[0]), float(best[1])))
        return pts

    for (gx, gy), grp in g.groupby(['x', 'y']):
        is_both = (gx > 0 and gy > 0)
        offs = cell_offsets(len(grp), half=0.35)
        xs = [gx + ox for ox, _ in offs]
        ys = [gy + oy for _, oy in offs]
        sz = 28 if len(grp) <= 4 else (20 if len(grp) <= 12 else 12)
        if is_both:
            ax3.scatter(xs, ys, s=sz, marker='D', facecolor=C_ACCENT, edgecolor='white', linewidth=0.3, zorder=5)
        else:
            ax3.scatter(xs, ys, s=sz, marker='o', facecolor='white', edgecolor=C_PRIMARY, linewidth=0.85, zorder=4)
    ax3.set_xlim(-0.75, 11.8)
    ax3.set_ylim(-0.65, 5.5)
    ax3.set_xticks(range(0, int(max(g['x'].max(), 3)) + 1))
    ax3.set_yticks(range(0, int(max(g['y'].max(), 5)) + 1))
    clean_ax(ax3, grid_axis='both')
    ax3.set_xlabel('Pure-concordant (0%) ENSTs per gene', fontsize=8.3)
    ax3.set_ylabel('Pure-opposite (100%) ENSTs per gene', fontsize=8.3)
    ax3.text(0.98, 0.96, f"Single-polarity\n{len(single)} genes (circles)", transform=ax3.transAxes,
             ha='right', va='top', fontsize=7.1, color=C_BLACK, linespacing=1.38)
    ax3.text(0.98, 0.75, f"Dual-polarity\n{len(both)}/{ip['tx']['n_genes_with_tx']} genes ({ip['tx']['pct_genes_both_polarities']:.2f}%)", transform=ax3.transAxes,
             ha='right', va='top', fontsize=7.1, color=C_BLACK, linespacing=1.38)
    assert len(single) + len(both) == ip['tx']['n_genes_with_tx']

    # d: dumbbell of ENST counts for the six genes with highest pure-opposite ENST burden
    top6 = dual.sort_values(['n_pure_opp_enst', 'n_pure_con_enst', 'symbol'], ascending=[False, False, True],
                            kind='mergesort').head(6)
    order_names = list(top6['symbol'])
    assert order_names == ['CTSH', 'NQO2', 'TYMP', 'CHMP1A', 'PRKAB1', 'CD6']
    sub = dual.set_index('symbol').loc[order_names].reset_index()
    ys = list(range(len(sub)))[::-1]
    xmax_c = int(max(sub['n_pure_con_enst'].max(), sub['n_pure_opp_enst'].max())) + 1
    for y, (_, r) in zip(ys, sub.iterrows()):
        ax4.plot([r['n_pure_con_enst'], r['n_pure_opp_enst']], [y, y], color='#B8BEC6', lw=1.5, zorder=2)
    ax4.scatter(sub['n_pure_con_enst'], ys, s=40, marker='s', facecolor='white', edgecolor=C_PRIMARY, lw=1.25, zorder=5, clip_on=False)
    ax4.scatter(sub['n_pure_opp_enst'], ys, s=42, marker='o', facecolor=C_ACCENT, edgecolor=C_ACCENT, lw=0.8, zorder=6, clip_on=False)
    ax4.set_yticks(ys)
    ax4.set_yticklabels(list(sub['symbol']), fontsize=8.2)
    for t in ax4.get_yticklabels():
        t.set_fontstyle('italic')
    ax4.set_xlim(-0.4, xmax_c + 0.4)
    ax4.set_xticks(range(0, xmax_c + 1))
    ax4.set_xlabel('Pure ENST isoforms (count)', fontsize=8.3)
    clean_ax(ax4, grid_axis='y')
    draw_col_text(ax4, max(ys) + 0.85, 0.932, 'Opp\nENST', bold=True, size=7.4)
    for y, v in zip(ys, sub['n_pure_opp_enst']):
        draw_col_text(ax4, y, 0.948, f"{int(v)}", size=8.2)
    draw_row_rules(ax4, [y - 0.5 for y in ys[:-1]], x0=0.925, x1=0.985, header_boundary_y=max(ys) + 0.52)

    panel_label(ax1, 'a', x=-0.13, y=1.05)
    panel_label(ax2, 'b', x=-0.13, y=1.05)
    panel_label(ax3, 'c', x=-0.18, y=1.03)
    panel_label(ax4, 'd', x=-0.25, y=1.03)
    return save_figure(fig, fig_dir, 'Fig3')


def fig4(stats: dict, tables_dir: Path, fig_dir: Path) -> tuple[Path, Path]:
    apply_rcparams()
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 158 / 25.4))

    # Panel a: cluster-robust OR forest (ENST entities filled circles, tx signals open squares)
    ra = _rect(0.255, 0.44, 0.335, 0.475)
    ax1 = fig.add_axes(ra)
    clean_ax(ax1)
    tfc = stats['sensitivity']['translation_fate_cluster']
    et = tfc['enst_tests']
    st_t = tfc['signal_tests']
    rows = [
        ('Non-PC vs PC\n(ENST entities)', et[0], 'enst'),
        ('Non-canonical vs canonical\n(PC ENST entities)', et[1], 'enst'),
        ('Truncated <80% vs ≥80%\n(PC ENST entities)', et[2], 'enst'),
        ('Non-PC vs PC\n(tx signals)', st_t[0], 'sig'),
        ('Non-canonical vs canonical\n(PC tx signals)', st_t[1], 'sig'),
        ('Truncated <80% vs ≥80%\n(PC tx signals)', st_t[2], 'sig'),
    ]
    ypos = [7.2, 6.1, 5.0, 3.1, 2.0, 0.9]
    max_hi = max(max(float(r['ci_hi_cluster']) for _, r, _ in rows), 20.0)
    xmax = max(60.0, max_hi * 1.2)
    ax1.axvline(1.0, color=C_BLACK, lw=0.95, ls=(0, (4, 2.5)), zorder=1)
    for y, (lab, f, grp) in zip(ypos, rows):
        _forest_ci(ax1, f['ci_lo_cluster'], f['ci_hi_cluster'], y, cap_half=0.13, color=C_BLACK, lw=1.2)
        is_enst = grp == 'enst'
        ax1.scatter(f['OR_cluster'], y, marker='o' if is_enst else 's', s=40,
                    facecolor=C_ACCENT if is_enst else 'white',
                    edgecolor=C_ACCENT if is_enst else C_PRIMARY, lw=1.15, zorder=4)
        draw_col_text(ax1, y, 0.632, f"{f['OR_cluster']:.2f} ({f['ci_lo_cluster']:.2f}–{f['ci_hi_cluster']:.2f})", size=7.6)
        draw_col_text(ax1, y, 0.885, f"{f['q_cluster_BH']:.3f}", size=7.6)
    draw_col_text(ax1, 8.15, 0.632, 'OR (95% CI)', bold=True, size=7.8)
    draw_col_text(ax1, 8.15, 0.885, 'BH q', bold=True, size=7.8)
    draw_row_rules(ax1, [6.65, 5.55, 4.05, 2.55, 1.45], x0=0.622, x1=0.99, header_boundary_y=7.68)
    # Group headers placed in left margin clear vertical bands (never touch OR = 1 reference line)
    draw_col_text(ax1, 8.15, 0.018, 'ENST entity level (m = 3)', bold=True, size=7.6)
    draw_col_text(ax1, 4.05, 0.018, 'Tx-signal sensitivity (m = 3)', bold=True, size=7.6)
    ax1.set_xscale('log')
    ax1.set_xlim(0.5, xmax)
    ax1.set_xticks([0.5, 1, 2, 5, 10, 20, 50])
    ax1.set_xticklabels(['0.5', '1', '2', '5', '10', '20', '50'])
    ax1.set_yticks(ypos)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=7.5)
    ax1.set_ylim(0.1, 8.75)
    ax1.set_xlabel('Gene-cluster robust odds ratio (log scale, 95% CI)', fontsize=8.3)
    panel_label(ax1, 'a', x=-0.46, y=1.03)

    # Panel b: raincloud (KDE profile + IQR box + vertically spread deterministic points)
    rb = _rect(0.165, 0.115, 0.495, 0.245)
    ax2 = fig.add_axes(rb)
    clean_ax(ax2)
    enst_df = pd.read_csv(tables_dir / 'esm_table_s5_enst_entities.csv')
    pc = enst_df[enst_df['biotype'] == 'protein_coding']
    opp_vals = 100.0 * pc.loc[pc['all_opp'] == 1, 'prot_ratio'].to_numpy()
    con_vals = 100.0 * pc.loc[pc['all_opp'] == 0, 'prot_ratio'].to_numpy()

    ax2.axvline(80.0, color=C_GREY, ls=(0, (4, 2.5)), lw=0.95, zorder=1)
    rng = np.random.default_rng(20261230)
    for y0, vals, is_opp in [(1.0, opp_vals, True), (0.0, con_vals, False)]:
        col = C_ACCENT if is_opp else C_PRIMARY
        try:
            kde = gaussian_kde(vals, bw_method=0.35)
            xx = np.linspace(max(0.0, float(np.min(vals)) - 6.0), min(104.0, float(np.max(vals)) + 6.0), 400)
            dd = kde(xx)
            dd = dd / dd.max() * 0.27
            ax2.fill_between(xx, y0 + 0.11, y0 + 0.11 + dd, color=col, alpha=0.12, lw=0, zorder=1)
            ax2.plot(xx, y0 + 0.11 + dd, color=col, lw=1.0, zorder=2)
        except Exception:
            pass
        bp = ax2.boxplot([vals], positions=[y0], vert=False, widths=0.19,
                         patch_artist=True, showfliers=False, showcaps=True, manage_ticks=False)
        for patch in bp['boxes']:
            patch.set_facecolor('white')
            patch.set_edgecolor(col)
            patch.set_linewidth(1.0)
            patch.set_zorder(3)
        for whisker in bp['whiskers']:
            whisker.set_color(col)
            whisker.set_linewidth(0.9)
            whisker.set_zorder(3)
        for cap in bp['caps']:
            cap.set_color(col)
            cap.set_linewidth(0.9)
            cap.set_zorder(3)
        for med in bp['medians']:
            med.set_color(col)
            med.set_linewidth(1.8)
            med.set_zorder(4)
        # deterministic slot permutation so y position carries no spurious trend with x
        slots = rng.permutation(np.linspace(y0 - 0.13, y0 - 0.40, num=len(vals)))
        ax2.scatter(vals, slots, marker='o', s=13,
                    facecolor=C_ACCENT if is_opp else 'white',
                    edgecolor='none' if is_opp else C_PRIMARY,
                    linewidth=0.0 if is_opp else 0.65, alpha=0.9 if is_opp else 1.0, zorder=5)
    ax2.text(81.8, 1.53, '80% threshold', fontsize=7.2, color=C_BLACK, ha='left', va='center', zorder=6)

    mw = stats['translation_fate']['pc_prot_ratio_continuous']
    # right-hand statistics block
    fx = 0.695
    fig.text(fx, 0.345, 'Mann–Whitney test (two-sided)', fontsize=7.6, fontweight='bold', color=C_BLACK, va='top')
    fig.text(fx, 0.305, sci_math(mw['P'], 2, with_p=True), fontsize=9.0, fontweight='bold', color=C_BLACK, va='top')
    fig.lines.append(Line2D([fx, 0.985], [0.272, 0.272], transform=fig.transFigure, color=C_RULE, lw=0.7))
    fig.text(fx, 0.252, f"Median: {_fnum(100 * mw['med1'], 1)}% vs {_fnum(100 * mw['med2'], 1)}%", fontsize=7.4, color=C_BLACK, va='top')
    fig.text(fx, 0.212, f"Difference: {_fnum(100 * mw['median_diff'], 1)} pp", fontsize=7.8, fontweight='bold', color=C_BLACK, va='top')
    fig.text(fx, 0.176, f"95% CI {_fnum(100 * mw['median_diff_ci_lo'], 1)} to {_fnum(100 * mw['median_diff_ci_hi'], 1)} pp",
             fontsize=7.3, color=C_BLACK, va='top')
    fig.lines.append(Line2D([fx, 0.985], [0.143, 0.143], transform=fig.transFigure, color=C_RULE, lw=0.7))
    fig.text(fx, 0.123, f"Rank-biserial r = {_fnum(mw['rank_biserial'], 3)}", fontsize=7.6, fontweight='bold', color=C_BLACK, va='top')
    fig.text(fx, 0.087, f"95% CI {_fnum(mw['rb_ci_lo'], 3)} to {_fnum(mw['rb_ci_hi'], 3)}", fontsize=7.3, color=C_BLACK, va='top')

    ax2.set_xlim(0, 108)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels([f"Concordant at 0%\n(n = {len(con_vals)})", f"Opposite at 100%\n(n = {len(opp_vals)})"], fontsize=8.0)
    ax2.set_ylim(-0.58, 1.66)
    ax2.set_xlabel('Relative protein length (% of longest protein-coding reference)', fontsize=8.2)
    panel_label(ax2, 'b', x=-0.17, y=1.04)
    return save_figure(fig, fig_dir, 'Fig4')


# =============================================================================
# Fig. 5
# =============================================================================

def fig5(stats: dict, tables_dir: Path, fig_dir: Path, data_dir: Path) -> tuple[Path, Path]:
    apply_rcparams()
    f = stats['folr3']
    w = f['window']
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 190 / 25.4))

    # Panels a and b: stacked locus association plots sharing x axis and lead position
    ge_cc = pd.read_parquet(data_dir / 'folr3' / 'QTD000356_FOLR3_cc.parquet')
    tx_cc = pd.read_parquet(data_dir / 'folr3' / 'QTD000358_FOLR3_ENST00000612844_cc.parquet')
    rects_ab = [('a', _rect(0.095, 0.755, 0.86, 0.19), ge_cc), ('b', _rect(0.095, 0.515, 0.86, 0.19), tx_cc)]
    lead_x_fig = None
    for lab, rect, d in rects_ab:
        ax = fig.add_axes(rect)
        clean_ax(ax)
        pos = d['position'].astype(int).to_numpy()
        pv = np.clip(d['pvalue'].astype(float).to_numpy(), 1e-300, 1.0)
        nlp = -np.log10(pv)
        m = (pos >= w['w_lo']) & (pos <= w['w_hi'])
        xs_mb = pos[m] / 1e6
        ys_lp = nlp[m]
        order_draw = np.argsort(ys_lp, kind='mergesort')
        col = C_PRIMARY if lab == 'a' else C_ACCENT
        ax.scatter(xs_mb[order_draw], ys_lp[order_draw], s=5.2, color=col, alpha=0.82, edgecolors='none', zorder=3)

        lead_x = w['lead_pos'] / 1e6
        lead_y = -np.log10(max(w['lead_ge_p'] if lab == 'a' else w['lead_tx_p'], 1e-300))
        thr_y = -np.log10(5e-8)
        ax.axhline(thr_y, color=C_GREY, ls='--', lw=0.85, zorder=1)
        ax.axvline(lead_x, color=C_GREY, ls=(0, (2.5, 2.5)), lw=0.85, zorder=2)
        # larger solid marker highlighting the lead variant (matches caption wording)
        ax.scatter([lead_x], [lead_y], s=62, facecolor=col, edgecolor='white', lw=0.6, zorder=9)
        ax.text(w['w_lo'] / 1e6 + 0.004, thr_y + 2.5, r'$P = 5 \times 10^{-8}$', fontsize=6.9, color=C_BLACK,
                bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none', alpha=0.9), zorder=6)

        if lab == 'a':
            lines_info = [
                'Gene expression QTD000356',
                'GTEx v10 whole blood (N = 853)',
                f"{w['n_win_ge']:,} variants; r = +1; β = {_fnum(w['lead_ge_beta'], 2)}",
            ]
            ax.set_ylim(0, lead_y * 1.28)
            ax.set_yticks([0, 25, 50, 75, 100])
        else:
            lines_info = [
                'NMD isoform QTD000358',
                'ENST00000612844 (N = 853)',
                f"{w['n_win_tx']:,} variants; r = −1; β = +{w['lead_tx_beta']:.2f}",
            ]
            ax.set_ylim(0, lead_y * 1.30)
            ax.set_yticks([0, 20, 40, 60, 80])
        for k_ln, txt_ln in enumerate(lines_info):
            ax.text(0.018, 0.97 - k_ln * 0.155, txt_ln, transform=ax.transAxes, va='top', ha='left',
                    fontsize=8.2 if k_ln == 0 else 7.2, fontweight='bold' if k_ln == 0 else 'normal',
                    color=C_BLACK,
                    bbox=dict(boxstyle='square,pad=0.08', fc='white', ec='none'), zorder=10)
        ax.set_xlim(w['w_lo'] / 1e6, w['w_hi'] / 1e6)
        ax.set_xticks([71.9, 72.0, 72.1, 72.2, 72.3, 72.4])
        ax.set_xlabel('Chromosome 11 position (Mb, GRCh38)' if lab == 'b' else '', fontsize=8.3, labelpad=3)
        ax.set_ylabel(r'$-\log_{10}(P)$', fontsize=8.4)
        panel_label(ax, lab, x=-0.05, y=1.04)
        if lab == 'a':
            lead_x_fig = rect[0] + rect[2] * ((lead_x - w['w_lo'] / 1e6) / (w['w_hi'] / 1e6 - w['w_lo'] / 1e6))

    # Bridge the vertical lead line across the inter-panel gap
    fig.add_artist(Line2D([lead_x_fig, lead_x_fig], [0.705, 0.755], transform=fig.transFigure,
                          color=C_GREY, lw=0.9, ls=(0, (2.5, 2.5)), zorder=2))

    # Panel c: lead beta forest + aligned right-hand annotations
    rc = _rect(0.145, 0.275, 0.335, 0.145)
    ax3 = fig.add_axes(rc)
    clean_ax(ax3)
    ax3.axvline(0.0, color=C_BLACK, lw=1.0, zorder=2)
    ge_lo, ge_hi = w['lead_ge_ci'][0], w['lead_ge_ci'][1]
    tx_lo, tx_hi = w['lead_tx_ci'][0], w['lead_tx_ci'][1]
    for y, beta, lo, hi, col, mk in [
        (1.0, w['lead_ge_beta'], ge_lo, ge_hi, C_PRIMARY, 'o'),
        (0.0, w['lead_tx_beta'], tx_lo, tx_hi, C_ACCENT, 's'),
    ]:
        _forest_ci(ax3, lo, hi, y, cap_half=0.11, color=C_BLACK, lw=1.25, zorder=3)
        ax3.scatter(beta, y, s=30, marker=mk, facecolor=col, edgecolor='white', lw=0.6, zorder=6)
        sgn = (lambda v: f"{v:+.2f}".replace('-', '−'))
        draw_col_text(ax3, y + 0.19, 0.525, f"{sgn(beta)} ({sgn(lo)} to {sgn(hi)})", bold=True, size=7.8)
    # P value lines placed cleanly beneath each beta CI line
    ax3.text(0.525, 1.0 - 0.19, sci_math(w['lead_ge_p'], 2, with_p=True), transform=matplotlib.transforms.blended_transform_factory(fig.transFigure, ax3.transData),
             fontsize=7.2, color=C_BLACK, ha='left', va='center')
    ax3.text(0.525, 0.0 - 0.19, sci_math(w['lead_tx_p'], 2, with_p=True), transform=matplotlib.transforms.blended_transform_factory(fig.transFigure, ax3.transData),
             fontsize=7.2, color=C_BLACK, ha='left', va='center')
    draw_col_text(ax3, 1.66, 0.525, 'β (95% CI) and P value', bold=True, size=7.6)

    alt_iv = f['leafcutter_interval_summary'][0]
    can_iv = f['leafcutter_interval_summary'][1]
    sx_txt = 0.765
    fig.text(sx_txt, 0.418, 'Shared variants opposite', fontsize=7.2, color=C_BLACK, va='top')
    fig.text(sx_txt, 0.388, f"{w['n_shared_opp']:,}/{w['n_shared']:,} ({w['pct_shared_opp']:.1f}%)",
             fontsize=8.4, fontweight='bold', color=C_BLACK, va='top')
    fig.text(sx_txt, 0.354, f"Both significant: {w['n_sig_both_opp']}/{w['n_sig_both']} opposite",
             fontsize=7.0, color=C_BLACK, va='top')
    fig.lines.append(Line2D([sx_txt, 0.99], [0.331, 0.331], transform=fig.transFigure, color=C_RULE, lw=0.7))
    fig.text(sx_txt, 0.318, 'LeafCutter junction signs', fontsize=7.2, fontweight='bold', color=C_BLACK, va='top')
    fig.text(sx_txt, 0.288, f"Alternative: {alt_iv['n_neg']}/{alt_iv['n_studies']} r = −1", fontsize=7.1, color=C_BLACK, va='top')
    fig.text(sx_txt, 0.261, f"Canonical: {can_iv['n_pos']}/{can_iv['n_studies']} r = +1", fontsize=7.1, color=C_BLACK, va='top')

    ax3.set_yticks([0.0, 1.0])
    ax3.set_yticklabels(['NMD isoform\n(QTD000358)', 'Gene expression\n(QTD000356)'], fontsize=7.6)
    ax3.set_xlim(-1.70, 1.92)
    ax3.set_xticks([-1.5, -1.0, -0.5, 0, 0.5, 1.0, 1.5])
    ax3.set_xticklabels(['−1.5', '−1.0', '−0.5', '0', '0.5', '1.0', '1.5'])
    ax3.set_ylim(-0.75, 1.92)
    ax3.set_xlabel(f"{w['lead_ge_rsid']} ({w['lead_ge_alt']} allele) effect β", fontsize=8.0, labelpad=3)
    panel_label(ax3, 'c', x=-0.28, y=1.06)

    # Panel d: true GRCh38 CDS/UTR gene model with UTR lower boxes, CDS full-height boxes,
    # compressed exon 2-3 intron, strand arrows, stop codon, PTC, +128 nt leader and 100-bp scale bar
    ax4 = fig.add_axes(_rect(0.012, 0.022, 0.976, 0.185))
    ax4.set_xticks([])
    ax4.set_yticks([])
    ax4.axis('off')
    ax4.set_xlim(0, 1000)
    ax4.set_ylim(-0.80, 2.35)

    gs_json = json.loads((Path(data_dir) / 'folr3' / 'FOLR3_gene_structure.json').read_text(encoding='utf-8'))
    ex_map = {}
    for t in gs_json['transcripts']:
        if t['id'] in ('ENST00000611028', 'ENST00000612844'):
            ex_map[t['id']] = sorted([(int(e['start']), int(e['end'])) for e in t['exons']], key=lambda z: z[0])
    ex_can = ex_map['ENST00000611028']
    ex_nmd = ex_map['ENST00000612844']
    cds_ann = f['cds_annotation']
    cds_start = int(cds_ann['cds_start_genomic_canon_ex2'])
    stop_can = int(cds_ann['stop_position_canonical'])
    ptc_nmd = int(cds_ann['ptc_position_nmd'])
    ex4_end = ex_nmd[3][1]  # exon 4 / exon 5 junction boundary

    # Piecewise mapping: [72135680, 72136145] -> [185, 345], intron gap -> [345, 415], [72138810, 72139915] -> [425, 985]
    def xmap(gpos: float) -> float:
        if gpos <= 72136145:
            return 185.0 + (gpos - 72135680.0) / (72136145.0 - 72135680.0) * (345.0 - 185.0)
        if gpos >= 72138810:
            return 425.0 + (gpos - 72138810.0) / (72139915.0 - 72138810.0) * (985.0 - 425.0)
        # inside compressed intron (linear only used for junction endpoints which are exactly mapped)
        return 345.0 + (gpos - 72136120.0) / (72138833.0 - 72136120.0) * (415.0 - 345.0)

    def draw_segments(y_c: float, segs, extra_128: tuple[float, float] | None = None) -> None:
        """segs: list of (g_start, g_end, kind) where kind in {'cds', 'cds_extra', 'utr', 'noncoding'}."""
        # draw intron backbone line from first segment start to last segment end
        x_first = xmap(segs[0][0])
        x_last = xmap(segs[-1][1])
        ax4.plot([x_first, x_last], [y_c, y_c], color=C_BLACK, lw=0.85, zorder=1)
        # draw exon gaps explicitly with breaks on the large intron
        for i in range(len(ex_nmd) - 1):
            a_end = xmap(ex_nmd[i][1])
            b_start = xmap(ex_nmd[i + 1][0])
            if i == 1:
                # compressed intron: white mask over backbone then clean line + double break marks
                ax4.add_patch(plt.Rectangle((a_end - 1, y_c - 0.35), (b_start - a_end) + 2, 0.7,
                                            facecolor='white', edgecolor='none', zorder=1))
                ax4.plot([a_end, b_start], [y_c, y_c], color=C_BLACK, lw=0.85, zorder=2)
                xm = (a_end + b_start) / 2.0
                for dxb in (-4.5, 4.5):
                    ax4.plot([xm + dxb - 3.2, xm + dxb + 3.2], [y_c - 0.085, y_c + 0.085],
                             color=C_BLACK, lw=0.9, zorder=5)
            # strand direction arrow on intron (positive strand +1)
            xa_m = (a_end + b_start) / 2.0
            if i != 1:
                ax4.annotate('', xy=(xa_m + 6.0, y_c), xytext=(xa_m - 6.0, y_c),
                             arrowprops=dict(arrowstyle='->', color=C_BLACK, lw=0.85), zorder=4)
        for (gs, ge, kind) in segs:
            xs, xe = xmap(gs), xmap(ge)
            if kind in ('cds', 'cds_extra'):
                h = 0.36
                fc = C_ACCENT if kind == 'cds_extra' else C_PRIMARY
                ax4.add_patch(plt.Rectangle((xs, y_c - h / 2), xe - xs, h, facecolor=fc, edgecolor=C_BLACK, lw=0.6, zorder=4))
            else:
                h = 0.17
                ax4.add_patch(plt.Rectangle((xs, y_c - h / 2), xe - xs, h, facecolor='white', edgecolor=C_BLACK, lw=0.75, zorder=4))
        # add compressed-intron annotation above ex2-ex3 gap only on top track (handled outside)

    # Canonical segments
    e1c, e2c, e3c, e4c, e5c = ex_can
    can_segs = [
        (e1c[0], e1c[1], 'utr'),
        (e2c[0], cds_start - 1, 'utr'),
        (cds_start, e2c[1], 'cds'),
        (e3c[0], e3c[1], 'cds'),
        (e4c[0], e4c[1], 'cds'),
        (e5c[0], stop_can, 'cds'),
        (stop_can + 1, e5c[1], 'utr'),
    ]
    # NMD segments
    e1n, e2n, e3n, e4n, e5n = ex_nmd
    nmd_segs = [
        (e1n[0], e1n[1], 'utr'),
        (e2n[0], cds_start - 1, 'utr'),
        (cds_start, e2n[1], 'cds'),
        (e3n[0], e3c[0] - 1, 'cds_extra'),
        (e3c[0], e3n[1], 'cds'),
        (e4n[0], ptc_nmd, 'cds'),
        (ptc_nmd + 1, e4n[1], 'noncoding'),
        (e5n[0], e5n[1], 'noncoding'),
    ]
    # merge adjacent touching segments of same drawing style except keep extra-128 distinct
    def _merge_touching(segs):
        out = []
        for s in segs:
            if out and out[-1][1] + 1 == s[0] and out[-1][2] == s[2]:
                out[-1] = (out[-1][0], s[1], s[2])
            else:
                out.append(s)
        return out

    can_segs = _merge_touching(can_segs)
    nmd_segs = _merge_touching(nmd_segs)

    y_can, y_nmd = 1.42, 0.22
    draw_segments(y_can, can_segs)
    draw_segments(y_nmd, nmd_segs)

    # Strand arrows on the compressed intron too (two small arrows)
    xm_intr = (xmap(72136120) + xmap(72138833)) / 2.0
    for y_c in (y_can, y_nmd):
        for dxs in (-19, 19):
            ax4.annotate('', xy=(xm_intr + dxs + 4, y_c), xytext=(xm_intr + dxs - 4, y_c),
                         arrowprops=dict(arrowstyle='->', color=C_BLACK, lw=0.8), zorder=4)
    ax4.text(xm_intr, y_can + 0.47, f"{(72138833 - 72136120) / 1000.0:.2f} kb intron", ha='center', va='bottom',
             fontsize=7.0, color=C_BLACK)

    # Exon number labels above canonical track (exons 1..5)
    ex_labels_x = [(xmap(a) + xmap(b)) / 2.0 for a, b in ex_can]
    for k, xx in enumerate(ex_labels_x, 1):
        if k == 5:
            xx = xmap((e5c[0] + stop_can) / 2.0)  # centre in coding portion left of Stop label
        ax4.text(xx, y_can + 0.24, f'{k}', ha='center', va='bottom', fontsize=7.0, color=C_BLACK)

    # Normal stop codon tick on canonical track
    xs_stop = xmap(stop_can)
    ax4.plot([xs_stop, xs_stop], [y_can - 0.20, y_can + 0.19], color=C_BLACK, lw=1.2, zorder=7)
    ax4.text(xs_stop, y_can + 0.23, 'Stop', ha='center', va='bottom', fontsize=7.0, color=C_BLACK, zorder=8)

    # PTC vertical bar and 102-nt distance dimension line to exon 4/exon 5 junction
    xs_ptc = xmap(ptc_nmd)
    xs_e4end = xmap(ex4_end)
    ax4.plot([xs_ptc, xs_ptc], [y_nmd - 0.19, y_nmd + 0.23], color=C_ACCENT, lw=1.9, zorder=8)
    ax4.text(xs_ptc - 3.5, y_nmd + 0.26, 'PTC', ha='right', va='bottom', fontsize=8.0, fontweight='bold', color=C_BLACK)
    y_dim = y_nmd - 0.30
    ax4.plot([xs_ptc, xs_ptc], [y_nmd - 0.20, y_dim], color=C_GREY, lw=0.6, ls=':', zorder=5)
    ax4.plot([xs_e4end, xs_e4end], [y_nmd - 0.12, y_dim], color=C_GREY, lw=0.6, ls=':', zorder=5)
    ax4.annotate('', xy=(xs_e4end - 1.0, y_dim), xytext=(xs_ptc + 1.0, y_dim),
                 arrowprops=dict(arrowstyle='<->', color=C_BLACK, lw=0.95, shrinkA=0, shrinkB=0, mutation_scale=8), zorder=7)
    ax4.text((xs_ptc + xs_e4end) / 2.0, y_dim - 0.10, f"{f['ptc_to_last_junction_nt']} nt", ha='center', va='top',
             fontsize=7.2, fontweight='bold', color=C_BLACK, zorder=8)

    # +128 nt earlier 5' start arrow from canonical exon 3 start to NMD exon 3 start
    xs_nmd_ex3 = xmap(e3n[0])
    xs_can_ex3 = xmap(e3c[0])
    ax4.annotate('', xy=(xs_nmd_ex3, y_nmd + 0.21), xytext=(xs_can_ex3 - 2.0, y_can - 0.20),
                 arrowprops=dict(arrowstyle='->', color=C_BLACK, lw=1.0, ls=(0, (3, 2)), shrinkA=1, shrinkB=1), zorder=6)
    ax4.text(xs_nmd_ex3 - 8.0, (y_can + y_nmd) / 2.0 - 0.02, f"+{f['extra_5p_exon3_nt']} nt",
             ha='right', va='center', fontsize=8.2, fontweight='bold', color=C_BLACK,
             bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none'), zorder=9)

    # Exon number labels on NMD track (exons 1..5; exon 4 number placed right of PTC tick to avoid overlap)
    ex_labels_nmd = [
        (xmap(e1n[0]) + xmap(e1n[1])) / 2.0,
        (xmap(e2n[0]) + xmap(e2n[1])) / 2.0,
        (xmap(e3n[0]) + xmap(e3n[1])) / 2.0,
        (xs_ptc + xmap(e4n[1])) / 2.0,
        (xmap(e5n[0]) + xmap(e5n[1])) / 2.0,
    ]
    for k, xx in enumerate(ex_labels_nmd, 1):
        ax4.text(xx, y_nmd + 0.23, f'{k}', ha='center', va='bottom', fontsize=7.0, color=C_BLACK, zorder=8)

    # Left-hand isoform labels
    ax4.text(166, y_can + 0.10, 'ENST00000611028', ha='right', va='center', fontsize=7.8, fontweight='bold', color=C_BLACK)
    ax4.text(166, y_can - 0.12, f"Canonical, {cds_ann['protein_len_aa_canonical']} aa", ha='right', va='center', fontsize=7.0, color=C_BLACK)
    ax4.text(166, y_nmd + 0.10, 'ENST00000612844', ha='right', va='center', fontsize=7.8, fontweight='bold', color=C_BLACK)
    ax4.text(166, y_nmd - 0.12, f"NMD, {cds_ann['protein_len_aa_nmd']} aa", ha='right', va='center', fontsize=7.0, color=C_BLACK)
    ax4.text(34, y_can + 0.50, 'FOLR3 (+ strand)', ha='left', va='bottom', fontsize=8.4, fontweight='bold', color=C_BLACK)

    # Bottom key: CDS vs UTR/non-coding box heights + 100-bp scale bar (at right 1:1 scale)
    y_key = -0.60
    ax4.add_patch(plt.Rectangle((176, y_key - 0.09), 14, 0.18, facecolor=C_PRIMARY, edgecolor=C_BLACK, lw=0.6))
    ax4.text(195, y_key, 'Coding sequence (full height)', ha='left', va='center', fontsize=7.0, color=C_BLACK)
    ax4.add_patch(plt.Rectangle((392, y_key - 0.045), 14, 0.09, facecolor='white', edgecolor=C_BLACK, lw=0.75))
    ax4.text(411, y_key, 'UTR / non-coding (lower height)', ha='left', va='center', fontsize=7.0, color=C_BLACK)
    ax4.add_patch(plt.Rectangle((640, y_key - 0.09), 14, 0.18, facecolor=C_ACCENT, edgecolor=C_BLACK, lw=0.6))
    ax4.text(659, y_key, 'Exon 3 extension', ha='left', va='center', fontsize=7.0, color=C_BLACK)

    sb_len = 100.0 / (72139915.0 - 72138810.0) * (985.0 - 425.0)
    ax4.plot([985 - sb_len, 985], [y_key, y_key], color=C_BLACK, lw=1.3)
    ax4.plot([985 - sb_len, 985 - sb_len], [y_key - 0.045, y_key + 0.045], color=C_BLACK, lw=1.1)
    ax4.plot([985, 985], [y_key - 0.045, y_key + 0.045], color=C_BLACK, lw=1.1)
    ax4.text(985 - sb_len / 2.0, y_key + 0.09, '100 bp', ha='center', va='bottom', fontsize=7.0, color=C_BLACK)

    # panel d letter placed in figure coordinates to the far left of model area
    fig.text(0.008, 0.205, 'd', fontsize=11.5, fontweight='bold', color=C_BLACK, ha='left', va='bottom')
    return save_figure(fig, fig_dir, 'Fig5')


# =============================================================================
# Fig. 6
# =============================================================================

def fig6(stats: dict, tables_dir: Path, fig_dir: Path) -> tuple[Path, Path]:
    apply_rcparams()
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 158 / 25.4))

    # Panel a: 9 study-signal-validated purification genes dumbbells (same order as Table 3)
    ra = _rect(0.125, 0.545, 0.435, 0.35)
    ax1 = fig.add_axes(ra)
    clean_ax(ax1)
    t3 = pd.read_csv(tables_dir / 'main_table3_hotspot_purification.csv')
    y_pos = list(range(len(t3) - 1, -1, -1))
    for yi, (_, r) in zip(y_pos, t3.iterrows()):
        ax1.plot([r['pct_ge_sig'], r['pct_ng_sig']], [yi, yi], color='#B8BEC6', lw=1.2, zorder=1)
        ax1.scatter(r['pct_ng_sig'], yi, marker='o', s=38, facecolor='white', edgecolor=C_PRIMARY, lw=1.15, zorder=4, clip_on=False)
        ax1.scatter(r['pct_ge_sig'], yi, marker='s', s=36, facecolor=C_ACCENT, edgecolor=C_ACCENT, lw=0.9, zorder=5, clip_on=False)
        draw_col_text(ax1, yi, 0.592, f"{r['pct_ng_sig']:.1f} → {r['pct_ge_sig']:.2f}%", size=7.6)
        draw_col_text(ax1, yi, 0.758, f"{int(r['opp_ng_sig'])}/{int(r['n_ng_sig'])} vs {int(r['opp_ge_sig'])}/{int(r['n_ge_sig'])}", size=7.5)
    draw_col_text(ax1, 8.85, 0.592, 'non-ge → pure ge', bold=True, size=7.6)
    draw_col_text(ax1, 8.85, 0.758, 'Opp/n (non-ge vs ge)', bold=True, size=7.5)
    draw_row_rules(ax1, [7.5, 6.5, 5.5, 4.5, 3.5, 2.5, 1.5, 0.5], x0=0.582, x1=0.99, header_boundary_y=8.5)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(list(t3['symbol']), fontsize=8.2)
    for t in ax1.get_yticklabels():
        t.set_fontstyle('italic')
    ax1.set_xlim(0, 105)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylim(-0.6, 9.35)
    ax1.set_xlabel('Opposite-direction study-level signals (%)', fontsize=8.3)
    panel_label(ax1, 'a', x=-0.14, y=1.03)

    # Panel b: 9 cross-biosample candidates (same order as Table 4), uniform marker size
    rb = _rect(0.125, 0.095, 0.355, 0.335)
    ax2 = fig.add_axes(rb)
    clean_ax(ax2)
    t4 = pd.read_csv(tables_dir / 'main_table4_genuine_candidates.csv')
    y_pos2 = list(range(len(t4) - 1, -1, -1))
    ge_mean_pct = [x for x in stats['pair_level']['strata'] if x['key'] == 'gene_level_ge'][0]['pct']
    ax2.axvline(ge_mean_pct, color=C_GREY, ls=(0, (4, 2.5)), lw=0.95, zorder=1)
    for yi, (_, r) in zip(y_pos2, t4.iterrows()):
        single_dir = r['polarity_pos_neg'] == 0 or r['polarity_neg_pos'] == 0
        _forest_ci(ax2, r['ci_lo'], r['ci_hi'], yi, cap_half=0.10, color=C_BLACK, lw=1.0)
        ax2.scatter(r['pct_opp_ge'], yi, marker='D' if single_dir else 'o', s=36,
                    facecolor=C_ACCENT if single_dir else 'white',
                    edgecolor=C_ACCENT if single_dir else C_PRIMARY, lw=1.05, zorder=5, clip_on=False)
        draw_col_text(ax2, yi, 0.512, f"{r['opp_ge']}/{r['n_ge']} ({r['pct_opp_ge']:.1f}%)", size=7.5)
        draw_col_text(ax2, yi, 0.695, f"{r['n_biosamples_opp']}/{r['n_biosamples_tested']}", size=7.6)
        draw_col_text(ax2, yi, 0.80, r['polarity_split'], size=7.6)
    draw_col_text(ax2, 8.85, 0.512, 'Opp/n (%)', bold=True, size=7.6)
    draw_col_text(ax2, 8.85, 0.695, 'BS R/T', bold=True, size=7.6)
    draw_col_text(ax2, 8.85, 0.80, 'Split', bold=True, size=7.6)
    draw_row_rules(ax2, [7.5, 6.5, 5.5, 4.5, 3.5, 2.5, 1.5, 0.5], x0=0.502, x1=0.90, header_boundary_y=8.5)
    ax2.text(ge_mean_pct + 1.8, 4.0, f"Pool\n{ge_mean_pct:.2f}%", ha='left', va='center', fontsize=7.0,
             color=C_BLACK, bbox=dict(boxstyle='square,pad=0.12', fc='white', ec='none'), zorder=6)
    ax2.set_yticks(y_pos2)
    ax2.set_yticklabels(list(t4['symbol']), fontsize=8.2)
    for t in ax2.get_yticklabels():
        t.set_fontstyle('italic')
    ax2.set_xlim(0, 108)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylim(-0.6, 9.35)
    ax2.set_xlabel('Pure-ge opposite-direction pairs (%, Wilson 95% CI)', fontsize=8.3)
    panel_label(ax2, 'b', x=-0.14, y=1.04)
    return save_figure(fig, fig_dir, 'Fig6')


# =============================================================================
# Supplementary figures
# =============================================================================

def fig_s1(stats: dict, tables_dir: Path, fig_dir: Path) -> tuple[Path, Path]:
    apply_rcparams()
    import matplotlib.transforms as mtrans
    fig = plt.figure(figsize=(FULL_WIDTH_IN * 0.92, 112 / 25.4))
    rect = _rect(0.105, 0.20, 0.60, 0.73)
    ax = fig.add_axes(rect)
    clean_ax(ax, grid_axis='y')
    rows = pd.DataFrame(stats['signal_level']['clpp_sensitivity'])
    thrs = [0.3, 0.5, 0.7, 0.9]
    styles = [
        ('gene_level_ge', 's', C_ACCENT, '-', True, 'Pure ge'),
        ('eqtl_other', 'D', C_GREY, ':', False, 'Array probe'),
        ('exon', '^', C_PRIMARY, '--', False, 'Exon interval'),
        ('tx_isoform', 'o', C_PRIMARY, '-.', True, 'Transcript isoform'),
    ]
    x = np.arange(len(thrs))
    series = {}
    ends = {}
    for mc, *_ in styles:
        sub = rows[rows['mol_class'] == mc].set_index('clpp_threshold').loc[thrs]
        series[mc] = sub
        ends[mc] = float(sub['pct'].iloc[-1])

    # Non-crossing right-end labels with safe distance above x axis
    ordered_mc = sorted(ends.keys(), key=lambda k: -ends[k])
    label_y = {}
    min_gap = 8.6
    cur = None
    for mc in ordered_mc:
        target = ends[mc]
        if cur is not None and target > cur - min_gap:
            target = cur - min_gap
        label_y[mc] = target
        cur = target
    # Lift all labels together if lowest label is too close to x axis (keep >= 11.0)
    lowest = min(label_y.values())
    if lowest < 11.0:
        shift = 11.0 - lowest
        for mc in label_y:
            label_y[mc] += shift

    tf = mtrans.blended_transform_factory(ax.transAxes, ax.transData)
    for mc, mk, col, ls, is_bold, lab in styles:
        sub = series[mc]
        yv = sub['pct'].to_numpy(dtype=float)
        lo = yv - sub['ci_lo'].to_numpy(dtype=float)
        hi = sub['ci_hi'].to_numpy(dtype=float) - yv
        ax.errorbar(x, yv, yerr=[lo, hi], fmt=mk, color=col,
                    markerfacecolor=col if mc == 'gene_level_ge' else 'white',
                    markeredgecolor=col, markersize=6.2, markeredgewidth=1.1, lw=1.3, ls=ls, capsize=3, zorder=3)
        ly = label_y[mc]
        ax.plot([1.0, 1.028], [float(yv[-1]), ly], transform=tf, color=col, lw=0.85, zorder=2, clip_on=False)
        ax.text(1.036, ly, f"{lab} ({yv[-1]:.2f}%)", transform=tf, va='center', ha='left', fontsize=7.9,
                fontweight='bold' if is_bold else 'normal', color=C_BLACK, clip_on=False)
    ax.set_xlim(-0.3, 3.3)
    ax.set_xticks(x)
    ax.set_xticklabels(['clpp ≥ 0.3\n(baseline)', 'clpp ≥ 0.5', 'clpp ≥ 0.7', 'clpp ≥ 0.9'], fontsize=8.2)
    ax.set_ylim(0, 88)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylabel('Opposite-direction signals (%, Wilson 95% CI)', fontsize=8.4)
    ax.set_xlabel('CLPP threshold applied to pairings before signal deduplication', fontsize=8.3)
    return save_figure(fig, fig_dir, 'FigS1')


def fig_s2(stats: dict, tables_dir: Path, fig_dir: Path) -> tuple[Path, Path]:
    apply_rcparams()
    fig = plt.figure(figsize=(FULL_WIDTH_IN * 0.94, 120 / 25.4))
    L, R = 0.205, 0.48
    rect = _rect(L, 0.18, R - L, 0.64)
    ax = fig.add_axes(rect)
    clean_ax(ax)
    gx = stats['blood_and_internal_controls']['gtex_cross_biosample_matrix']
    label_map = {
        'pure_ge_vs_ge': 'Pure ge vs pure ge', 'ge_vs_exon': 'Pure ge vs exon',
        'exon_vs_exon': 'Exon vs exon', 'naive_eqtl_pool': 'Naive eQTL pool',
        'tx_vs_tx': 'Transcript vs transcript', 'ge_vs_tx': 'Pure ge vs transcript',
    }
    # Fix axis limits BEFORE drawing right-hand table rules (draw_row_rules converts data-y at call time)
    n_rows = len(gx)
    y_vals = list(range(n_rows - 1, -1, -1))
    y_top = n_rows - 1
    ax.set_xlim(0, 50)
    ax.set_ylim(-0.75, y_top + 1.30)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_yticks(y_vals)
    ax.set_yticklabels([label_map[r['category']] for r in gx], fontsize=8.2)
    ax.set_xlabel('Opposite-direction QTL–QTL pairs in GTEx cross-biosample matrix (%)', fontsize=8.3)

    dodge = 0.18
    for yi, r in zip(y_vals, gx):
        xp = 100.0 * r['pair_frac_opp']
        xg = 100.0 * r['gene_equal_weight_frac']
        lo = 100.0 * r['gene_boot95_lo']
        hi = 100.0 * r['gene_boot95_hi']
        yp = yi + dodge
        yg = yi - dodge
        ax.scatter([xp], [yp], marker='s', s=30, facecolor=C_PRIMARY,
                   edgecolor='white', linewidth=0.6, zorder=6, clip_on=False)
        _forest_ci(ax, lo, hi, yg, cap_half=0.09, color=C_GREY, lw=1.15, zorder=2)
        ax.scatter([xg], [yg], marker='D', s=40, facecolor='white',
                   edgecolor=C_BLACK, linewidth=1.05, zorder=5, clip_on=False)
        draw_col_text(ax, yi, 0.508, f"{int(r['n_opp']):,}/{int(r['n_pairs']):,}", size=7.3)
        draw_col_text(ax, yi, 0.688, f"{xp:.2f}%", size=7.4)
        draw_col_text(ax, yi, 0.764, f"{xg:.2f}% ({lo:.1f}–{hi:.1f}%)", size=7.2)

    draw_col_text(ax, y_top + 0.70, 0.508, 'Opp / total', bold=True, size=7.4)
    draw_col_text(ax, y_top + 0.70, 0.688, 'Pair %', bold=True, size=7.4)
    draw_col_text(ax, y_top + 0.70, 0.764, 'Gene-equal % (95% CI)', bold=True, size=7.4)
    draw_row_rules(ax, [i - 0.5 for i in range(1, n_rows)], x0=0.500, x1=0.995, header_boundary_y=y_top + 0.38)

    # Full-width hidden top key axis (shape-based encoding, no legend box, no colour encoding across rows)
    ax_key = fig.add_axes([0.205, 0.875, 0.785, 0.07])
    ax_key.set_xlim(0, 100)
    ax_key.set_ylim(-1, 1)
    ax_key.axis('off')
    ax_key.scatter([2.0], [0.0], marker='s', s=30, facecolor=C_PRIMARY, edgecolor='white', linewidth=0.6, zorder=6)
    ax_key.text(4.5, 0.0, 'Pair-weighted rate', fontsize=7.8, color=C_BLACK, va='center', ha='left')
    kx2 = 36.0
    ax_key.plot([kx2 - 2.2, kx2 + 2.2], [0.0, 0.0], color=C_GREY, lw=1.15, zorder=3)
    ax_key.scatter([kx2], [0.0], marker='D', s=40, facecolor='white', edgecolor=C_BLACK, linewidth=1.05, zorder=5)
    ax_key.text(kx2 + 4.2, 0.0, 'Gene-equal-weight mean (95% CI)', fontsize=7.8, color=C_BLACK, va='center', ha='left')
    return save_figure(fig, fig_dir, 'FigS2')


def make_all_figures(stats: dict, tables_dir: Path | str, data_dir: Path | str, fig_dir: Path | str) -> dict:
    """Generate all 6 main and 2 supplementary figures, returning saved paths."""
    tdir = Path(tables_dir)
    ddir = Path(data_dir)
    fdir = Path(fig_dir)
    fdir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for stem, fn in [
        ('Fig1', lambda: fig1(stats, tdir, fdir)),
        ('Fig2', lambda: fig2(stats, tdir, fdir)),
        ('Fig3', lambda: fig3(stats, tdir, fdir)),
        ('Fig4', lambda: fig4(stats, tdir, fdir)),
        ('Fig5', lambda: fig5(stats, tdir, fdir, ddir)),
        ('Fig6', lambda: fig6(stats, tdir, fdir)),
        ('FigS1', lambda: fig_s1(stats, tdir, fdir)),
        ('FigS2', lambda: fig_s2(stats, tdir, fdir)),
    ]:
        tif_p, png_p = fn()
        paths[stem] = {'tiff': str(tif_p), 'png': str(png_p)}
    (fdir / 'figure_files_manifest.json').write_text(json.dumps(paths, indent=2), encoding='utf-8')
    return paths
