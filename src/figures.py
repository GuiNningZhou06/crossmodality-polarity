"""Generate all main (Fig. 1-6) and supplementary (Fig. S1-S2) figures from analysis outputs.

Every numeric annotation is read from statistics.json or analysis result CSVs.
Three-colour palette (#23364D, #9E2A2B, neutral grey); pure black text; marker shape + line-style
redundancy; no in-figure titles or legend boxes; zero ticks shown. Physical width = 174 mm, RGB, 600 dpi.
All column annotations use blended transforms (x in figure fraction via axes transform, y in data coords)
so positions are exact regardless of the order in which limits are set.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
import numpy as np
import pandas as pd

from .plot_style import (
    C_ACCENT, C_BLACK, C_GREY, C_GREY_LIGHT, C_PRIMARY,
    FULL_WIDTH_IN, apply_rcparams, clean_ax, panel_label, q_math, save_figure, sci_math,
)


def _rect(x0: float, y0: float, w: float, h: float) -> list[float]:
    return [x0, y0, w, h]


def _col(ax, rect, fig_x: float, y_data: float, text: str, bold: bool = False, ha: str = 'left', size: float = 7.8):
    """Place text at exact figure-fraction horizontal position fig_x and exact data y."""
    ax_frac_x = (fig_x - rect[0]) / rect[2]
    tf = blended_transform_factory(ax.transAxes, ax.transData)
    return ax.text(ax_frac_x, y_data, text, transform=tf, va='center', ha=ha, fontsize=size,
                   fontweight='bold' if bold else 'normal', color=C_BLACK, clip_on=False)


# =============================================================================
# Fig. 1: label audit and pair-level reversal gradient
# =============================================================================
def fig1(stats: dict, tables_dir: Path, fig_dir: Path) -> tuple[Path, Path]:
    apply_rcparams()
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 136 / 25.4))
    L, R = 0.25, 0.60
    aw = R - L

    # Panel a
    ra = _rect(L, 0.57, aw, 0.31)
    ax1 = fig.add_axes(ra)
    clean_ax(ax1, grid_axis='x')
    eq = sorted(stats['label_audit']['eqtl_classes'], key=lambda x: x['n_studies'])
    label_map = {
        'gene_level_ge': 'Gene-level expression (ge)', 'exon': 'Exon-interval (exon)',
        'tx_isoform': 'Transcript isoform (tx)', 'eqtl_other': 'Array probe / other (probe)',
    }
    for y, item in enumerate(eq):
        mc = item['mol_class']
        is_ge = mc == 'gene_level_ge'
        ax1.plot([0, item['pct']], [y, y], color=C_GREY, lw=0.9, zorder=1)
        ax1.plot([item['ci_lo'], item['ci_hi']], [y, y], color=C_BLACK, lw=1.2, zorder=2)
        ax1.scatter(item['pct'], y, marker='s' if is_ge else ('o' if mc != 'eqtl_other' else 'D'), s=44,
                    facecolor=C_ACCENT if is_ge else 'white', edgecolor=C_ACCENT if is_ge else C_BLACK, lw=1.0, zorder=4)
        _col(ax1, ra, 0.63, y, f"{item['n_studies']:,}", size=8.2)
        _col(ax1, ra, 0.78, y, f"{item['pct']:.2f}% ({item['ci_lo']:.2f}–{item['ci_hi']:.2f})", size=8.2)
    _col(ax1, ra, 0.63, 4.0, 'Study count', bold=True, size=8.2)
    _col(ax1, ra, 0.78, 4.0, 'Percentage (95% Wilson CI)', bold=True, size=8.2)
    ax1.set_yticks(range(len(eq)))
    ax1.set_yticklabels([label_map[x['mol_class']] for x in eq], fontsize=8.4)
    ax1.set_xlim(0, 42)
    ax1.set_xticks([0, 10, 20, 30, 40])
    ax1.set_ylim(-0.6, 4.5)
    ax1.set_xlabel(f"Share of all eQTL studies (total n = {stats['label_audit']['eqtl_total']:,})", fontsize=8.6)
    panel_label(ax1, 'a', x=-0.29, y=1.12)

    # Panel b
    rb = _rect(L, 0.11, aw, 0.33)
    ax2 = fig.add_axes(rb)
    clean_ax(ax2, grid_axis='x')
    s_map = {x['key']: x for x in stats['pair_level']['strata']}
    order = ['naive', 'non_ge', 'tx_isoform', 'exon', 'eqtl_other', 'gene_level_ge']
    ylabels = {
        'naive': 'Naive pooled eQTL', 'non_ge': 'Non-ge (mutually exclusive)',
        'tx_isoform': 'Transcript isoform (tx)', 'exon': 'Exon interval (exon)',
        'eqtl_other': 'Array probe (other)', 'gene_level_ge': 'Pure gene-level (ge)',
    }
    naive_pct = s_map['naive']['pct']
    ax2.axvline(naive_pct, color=C_GREY, ls='--', lw=0.9, zorder=1)
    for y, key in enumerate(reversed(order)):
        it = s_map[key]
        st = {
            'naive': ('D', C_GREY, C_GREY), 'non_ge': ('P', 'white', C_PRIMARY),
            'tx_isoform': ('o', 'white', C_PRIMARY), 'exon': ('^', 'white', C_PRIMARY),
            'eqtl_other': ('D', 'white', C_PRIMARY), 'gene_level_ge': ('s', C_ACCENT, C_ACCENT),
        }[key]
        ax2.plot([it['ci_lo'], it['ci_hi']], [y, y], color=C_BLACK, lw=1.2, zorder=2)
        ax2.scatter(it['pct'], y, marker=st[0], s=44, facecolor=st[1], edgecolor=st[2], lw=1.1, zorder=4)
        _col(ax2, rb, 0.63, y, f"{it['opp']:,}/{it['n']:,}", size=8.2)
        _col(ax2, rb, 0.78, y, f"{it['pct']:.2f}% ({it['ci_lo']:.2f}–{it['ci_hi']:.2f})", size=8.2)
    _col(ax2, rb, 0.63, 6.0, 'Reverse / total', bold=True, size=8.2)
    _col(ax2, rb, 0.78, 6.0, 'Percentage (95% Wilson CI)', bold=True, size=8.2)
    ax2.text(naive_pct + 1.2, 5.25, f'Naive {naive_pct:.2f}%', fontsize=7.5, color=C_BLACK, va='center')
    ax2.set_yticks(range(len(order)))
    ax2.set_yticklabels([ylabels[k] for k in reversed(order)], fontsize=8.4)
    ax2.set_xlim(0, 80)
    ax2.set_xticks([0, 20, 40, 60, 80])
    ax2.set_ylim(-0.7, 6.55)
    ax2.set_xlabel('Opposite-direction pairs (%, Wilson 95% CI)', fontsize=8.6)
    panel_label(ax2, 'b', x=-0.29, y=1.12)
    return save_figure(fig, fig_dir, 'Fig1')


# =============================================================================
# Fig. 2: study-level signals, anchor-bridging ECDF and cumulative concentration
# =============================================================================
def fig2(stats: dict, tables_dir: Path, fig_dir: Path) -> tuple[Path, Path]:
    apply_rcparams()
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 168 / 25.4))
    L, R = 0.23, 0.55
    ra = _rect(L, 0.56, R - L, 0.31)
    ax1 = fig.add_axes(ra)
    clean_ax(ax1, grid_axis='x')
    s_map = {x['key']: x for x in stats['signal_level']['strata']}
    comp_map = {x['key']: x for x in stats['signal_level']['fisher_vs_ge']}
    order = ['non_ge', 'tx_isoform', 'exon', 'eqtl_other', 'gene_level_ge']
    ylabels = {
        'non_ge': 'Non-ge (mutually excl.)', 'tx_isoform': 'Transcript isoform (tx)',
        'exon': 'Exon interval (exon)', 'eqtl_other': 'Array probe (other)',
        'gene_level_ge': 'Pure gene-level (ge)',
    }
    naive_sig = stats['signal_level']['naive_pct']
    ax1.axvline(naive_sig, color=C_GREY, ls='--', lw=0.9, zorder=1)
    key_to_ck = {'non_ge': 'non_ge_vs_ge', 'tx_isoform': 'tx_isoform_vs_ge', 'exon': 'exon_vs_ge', 'eqtl_other': 'eqtl_other_vs_ge'}
    for y, key in enumerate(reversed(order)):
        it = s_map[key]
        st = {
            'non_ge': ('P', 'white', C_PRIMARY), 'tx_isoform': ('o', 'white', C_PRIMARY),
            'exon': ('^', 'white', C_PRIMARY), 'eqtl_other': ('D', 'white', C_PRIMARY),
            'gene_level_ge': ('s', C_ACCENT, C_ACCENT),
        }[key]
        ax1.plot([it['ci_lo'], it['ci_hi']], [y, y], color=C_BLACK, lw=1.3, zorder=2)
        ax1.scatter(it['pct'], y, marker=st[0], s=44, facecolor=st[1], edgecolor=st[2], lw=1.1, zorder=4)
        _col(ax1, ra, 0.58, y, f"{it['opp']:,}/{it['n']:,}", size=8.0)
        if key != 'gene_level_ge':
            f = comp_map[key_to_ck[key]]
            _col(ax1, ra, 0.69, y, f"{f['OR']:.2f} ({f['lo']:.2f}–{f['hi']:.2f})", size=8.0)
            _col(ax1, ra, 0.90, y, q_math(f['q_BH']), size=8.0)
        else:
            _col(ax1, ra, 0.69, y, 'reference', size=8.0)
            _col(ax1, ra, 0.90, y, '—', size=8.0)
    _col(ax1, ra, 0.58, 4.9, 'Opp/n', bold=True, size=8.0)
    _col(ax1, ra, 0.69, 4.9, 'OR (95% CI) vs ge', bold=True, size=8.0)
    _col(ax1, ra, 0.90, 4.9, 'BH q (m = 4)', bold=True, size=8.0)
    ax1.text(naive_sig + 1.0, -0.42, f'Pool {naive_sig:.2f}%', fontsize=7.3, color=C_BLACK)
    ax1.set_yticks(range(len(order)))
    ax1.set_yticklabels([ylabels[k] for k in reversed(order)], fontsize=8.2)
    ax1.set_xlim(0, 82)
    ax1.set_xticks([0, 20, 40, 60, 80])
    ax1.set_ylim(-0.65, 5.4)
    ax1.set_xlabel('Opposite-direction study-level QTL signals (%, Wilson 95% CI)', fontsize=8.6)
    panel_label(ax1, 'a', x=-0.27, y=1.12)

    # Panel b: ECDF of GWAS anchors bridged per signal
    ax2 = fig.add_axes(_rect(0.10, 0.10, 0.35, 0.33))
    clean_ax(ax2, grid_axis='y')
    sig_df = pd.read_csv(tables_dir / 'plot_independent_signals.csv')
    opp_a = np.sort(sig_df.loc[sig_df['is_opp'] == 1, 'n_gwas_anchors'].to_numpy(dtype=float))
    con_a = np.sort(sig_df.loc[sig_df['is_opp'] == 0, 'n_gwas_anchors'].to_numpy(dtype=float))
    xmax_ecdf = 120.0
    op = np.concatenate([[0], opp_a])
    oy = np.concatenate([[0], np.arange(1, len(opp_a) + 1) / len(opp_a)])
    cp = np.concatenate([[0], con_a])
    cy = np.concatenate([[0], np.arange(1, len(con_a) + 1) / len(con_a)])
    ax2.step(op[op <= xmax_ecdf], oy[op <= xmax_ecdf], where='post', color=C_ACCENT, lw=1.5, zorder=3)
    ax2.step(cp[cp <= xmax_ecdf], cy[cp <= xmax_ecdf], where='post', color=C_PRIMARY, lw=1.4, ls='--', zorder=3)
    ax2.plot([22], [np.interp(22, op, oy)], marker='o', ms=5.5, color=C_ACCENT, zorder=6)
    ax2.plot([48], [np.interp(48, cp, cy)], marker='s', ms=5.5, mfc='white', mec=C_PRIMARY, zorder=6)
    mw = stats['anchor_multiplication']
    ax2.text(0.97, 0.45, f"Opposite (n = {mw['n1']:,}): mean {mw['opp_mean']:.2f}, IQR {mw['q1_1']:.0f}–{mw['q3_1']:.0f}",
             transform=ax2.transAxes, ha='right', va='top', fontsize=7.2, fontweight='bold', color=C_BLACK)
    ax2.text(0.97, 0.34, f"Concordant (n = {mw['n2']:,}): mean {mw['con_mean']:.2f}, IQR {mw['q1_2']:.0f}–{mw['q3_2']:.0f}",
             transform=ax2.transAxes, ha='right', va='top', fontsize=7.2, color=C_BLACK)
    ax2.text(0.97, 0.23, f"Mann–Whitney {sci_math(mw['P'], 2, with_p=True)}",
             transform=ax2.transAxes, ha='right', va='top', fontsize=7.2, color=C_BLACK)
    ax2.text(0.97, 0.12, f"rank-biserial r = {mw['rank_biserial']:.3f} ({mw['rb_ci_lo']:.3f} to {mw['rb_ci_hi']:.3f})",
             transform=ax2.transAxes, ha='right', va='top', fontsize=7.1, color=C_BLACK)
    ax2.set_xlim(0, xmax_ecdf)
    ax2.set_xticks([0, 30, 60, 90, 120])
    ax2.set_ylim(0, 1.04)
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_xlabel('Distinct GWAS anchors bridged per signal', fontsize=8.3)
    ax2.set_ylabel('Cumulative proportion of signals', fontsize=8.3)
    panel_label(ax2, 'b', x=-0.18, y=1.06)

    # Panel c: cumulative concentration of reverse pairs
    ax3 = fig.add_axes(_rect(0.62, 0.10, 0.35, 0.33))
    clean_ax(ax3, grid_axis='both')
    ex_all = pd.read_csv(tables_dir / 'esm_exon_intervals_all_419.csv')
    enst_s = pd.read_csv(tables_dir / 'plot_enst_sorted_opp.csv')
    ex_sorted = ex_all.sort_values(['opp', 'n'], ascending=[False, False], kind='mergesort')['opp'].to_numpy(dtype=float)
    tx_sorted = enst_s['opp'].to_numpy(dtype=float)
    kmax = 60
    ks = np.arange(1, kmax + 1)
    ex_cum = 100.0 * np.cumsum(ex_sorted[:kmax]) / ex_sorted.sum()
    tx_cum = 100.0 * np.cumsum(tx_sorted[:kmax]) / tx_sorted.sum()
    ax3.plot(ks, ex_cum, color=C_ACCENT, lw=1.5, ls='-', marker='o', ms=2.6, markevery=3, zorder=3)
    ax3.plot(ks, tx_cum, color=C_PRIMARY, lw=1.5, ls='--', marker='s', ms=2.4, mfc='white', markevery=3, zorder=3)
    ax3.axvline(5, color=C_GREY, lw=0.8, ls=':', zorder=1)
    ex5 = stats['intrinsic_polarity']['exon']['top5_opp_share_pct']
    tx5 = stats['intrinsic_polarity']['tx']['top5_opp_share_pct']
    ax3.scatter([5, 5], [ex5, tx5], s=30, color=[C_ACCENT, C_PRIMARY], zorder=6)
    ax3.annotate(f'exon top 5: {ex5:.2f}%', xy=(5, ex5), xytext=(1.08, 101.0), fontsize=7.2, fontweight='bold',
                 color=C_BLACK, va='center', arrowprops=dict(arrowstyle='->', color=C_BLACK, lw=0.7))
    ax3.annotate(f'tx top 5: {tx5:.2f}%', xy=(5, tx5), xytext=(8.5, 50.0), fontsize=7.4, fontweight='bold',
                 color=C_BLACK, va='center', arrowprops=dict(arrowstyle='->', color=C_BLACK, lw=0.7))
    ax3.set_xscale('log')
    ax3.set_xlim(1, kmax)
    ax3.set_xticks([1, 2, 5, 10, 20, 50])
    ax3.set_xticklabels(['1', '2', '5', '10', '20', '50'])
    ax3.set_ylim(0, 108)
    ax3.set_yticks([0, 20, 40, 60, 80, 100])
    ax3.set_xlabel('Top-k entities ranked by reverse pairs (log scale)', fontsize=8.3)
    ax3.set_ylabel('Cumulative share of reverse pairs (%)', fontsize=8.3)
    panel_label(ax3, 'c', x=-0.18, y=1.06)
    return save_figure(fig, fig_dir, 'Fig2')


# =============================================================================
# Fig. 3: intrinsic polarity conservation
# =============================================================================
def fig3(stats: dict, tables_dir: Path, fig_dir: Path) -> tuple[Path, Path]:
    apply_rcparams()
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 178 / 25.4))
    enst_df = pd.read_csv(tables_dir / 'esm_table_s5_enst_entities.csv')
    ex_all = pd.read_csv(tables_dir / 'esm_exon_intervals_all_419.csv')
    rng = np.random.default_rng(20261228)

    # Panel a: ENST intrinsic polarity strip
    ax1 = fig.add_axes(_rect(0.06, 0.74, 0.92, 0.17))
    clean_ax(ax1, grid_axis='x')
    ax1.spines['left'].set_visible(False)
    ax1.set_yticks([])
    pct_e = enst_df['pct_opp'].to_numpy()
    yjit = rng.uniform(-0.16, 0.16, size=len(pct_e))
    ax1.axvspan(0.8, 99.2, color=C_GREY_LIGHT, alpha=0.6, zorder=0)
    ax1.scatter(pct_e, 1.05 + yjit, marker='|', s=80, color=C_PRIMARY, lw=1.2, zorder=3)
    stx = stats['intrinsic_polarity']['tx']
    ax1.text(1.5, 1.68, f"Pure concordant: {stx['pure_concordant']} ENSTs at 0%", ha='left', va='center', fontsize=8.3, fontweight='bold', color=C_BLACK)
    ax1.text(98.5, 1.68, f"Pure opposite: {stx['pure_opposite']} ENSTs at 100%", ha='right', va='center', fontsize=8.3, fontweight='bold', color=C_BLACK)
    ax1.text(50, 0.52, f"{stx['mixed']} of {stx['total_enst']} ENSTs contain mixed-polarity pairings",
             ha='center', va='center', fontsize=9.0, fontweight='bold', color=C_BLACK)
    ax1.set_xlim(-3, 103)
    ax1.set_ylim(0.05, 2.0)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.set_xlabel('Reverse-direction pairings per transcript isoform ENST (%)', fontsize=8.6)
    panel_label(ax1, 'a', x=-0.045, y=1.20)

    # Panel b: exon interval intrinsic polarity strip
    ax2 = fig.add_axes(_rect(0.06, 0.46, 0.92, 0.17))
    clean_ax(ax2, grid_axis='x')
    ax2.spines['left'].set_visible(False)
    ax2.set_yticks([])
    pct_x = ex_all['pct_opp'].to_numpy()
    yjit2 = rng.uniform(-0.14, 0.14, size=len(pct_x))
    mid2 = (pct_x > 0) & (pct_x < 100)
    ax2.axvspan(0.8, 99.2, color=C_GREY_LIGHT, alpha=0.6, zorder=0)
    ax2.scatter(pct_x[~mid2], 1.12 + yjit2[~mid2], marker='|', s=65, color=C_PRIMARY, lw=1.0, zorder=3)
    ax2.scatter(pct_x[mid2], 1.12 + yjit2[mid2], marker='D', s=32, facecolor=C_ACCENT, edgecolor=C_BLACK, lw=0.5, zorder=5)
    sx = stats['intrinsic_polarity']['exon']
    ax2.text(1.5, 1.74, f"Pure concordant: {sx['pure_concordant']}", ha='left', va='center', fontsize=8.2, fontweight='bold', color=C_BLACK)
    ax2.text(98.5, 1.74, f"Pure opposite: {sx['pure_opposite']}", ha='right', va='center', fontsize=8.2, fontweight='bold', color=C_BLACK)
    ax2.text(50, 0.42, f"{sx['mixed']} of {sx['total_intervals']} exon intervals contain mixed-polarity pairings (diamonds)",
             ha='center', va='center', fontsize=8.4, fontweight='bold', color=C_BLACK)
    ax2.set_xlim(-3, 103)
    ax2.set_ylim(0.05, 2.0)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_xlabel('Reverse-direction pairings per exon interval (%)', fontsize=8.6)
    panel_label(ax2, 'b', x=-0.045, y=1.20)

    # Panel c: dual-polarity gene scatter
    ax3 = fig.add_axes(_rect(0.11, 0.09, 0.33, 0.24))
    clean_ax(ax3, grid_axis='both')
    g_sum = enst_df.groupby('geneId')[['all_con', 'all_opp']].sum().reset_index()
    jx = rng.uniform(-0.17, 0.17, size=len(g_sum))
    jy = rng.uniform(-0.17, 0.17, size=len(g_sum))
    both_mask = (g_sum['all_con'] > 0) & (g_sum['all_opp'] > 0)
    ax3.scatter(g_sum.loc[~both_mask, 'all_con'] + jx[~both_mask], g_sum.loc[~both_mask, 'all_opp'] + jy[~both_mask],
                marker='o', s=26, facecolor='white', edgecolor=C_PRIMARY, lw=0.9, zorder=3)
    ax3.scatter(g_sum.loc[both_mask, 'all_con'] + jx[both_mask], g_sum.loc[both_mask, 'all_opp'] + jy[both_mask],
                marker='D', s=28, facecolor=C_ACCENT, edgecolor=C_BLACK, lw=0.5, zorder=4)
    xmax_g = int(g_sum['all_con'].max()) + 1
    ymax_g = int(g_sum['all_opp'].max()) + 1
    ax3.set_xlim(-0.7, xmax_g + 0.4)
    ax3.set_ylim(-0.7, ymax_g + 0.4)
    ax3.set_xticks(range(0, xmax_g + 1))
    ax3.set_yticks(range(0, ymax_g + 1, max(1, (ymax_g + 2) // 7)))
    ax3.axvline(0.5, color=C_GREY, ls=':', lw=0.8)
    ax3.axhline(0.5, color=C_GREY, ls=':', lw=0.8)
    ax3.text(0.97, 0.97, f"Dual-polarity (diamonds):\n{stx['n_genes_both_polarities']} genes ({stx['pct_genes_both_polarities']:.2f}%)",
             transform=ax3.transAxes, ha='right', va='top', fontsize=7.6, fontweight='bold', color=C_BLACK)
    ax3.text(0.97, 0.77, f"Single-polarity (circles):\n{stx['n_genes_with_tx'] - stx['n_genes_both_polarities']} genes",
             transform=ax3.transAxes, ha='right', va='top', fontsize=7.2, color=C_BLACK)
    ax3.set_xlabel('Pure-concordant (0%) ENSTs per gene', fontsize=8.2)
    ax3.set_ylabel('Pure-opposite (100%) ENSTs per gene', fontsize=8.2)
    panel_label(ax3, 'c', x=-0.20, y=1.07)

    # Panel d: exemplar dual-polarity genes
    ax4 = fig.add_axes(_rect(0.62, 0.09, 0.31, 0.24))
    clean_ax(ax4, grid_axis='x')
    dual_csv = pd.read_csv(tables_dir / 'esm_dual_polarity_genes_34.csv')
    dual_csv['total_pure'] = dual_csv['n_pure_con_enst'] + dual_csv['n_pure_opp_enst']
    top_dual = dual_csv.sort_values(['total_pure', 'n_pure_opp_enst', 'symbol'], ascending=[False, False, True]).head(6).reset_index(drop=True)
    ypos = np.arange(len(top_dual))[::-1]
    for y, (_, r) in zip(ypos, top_dual.iterrows()):
        ax4.plot([0, 100], [y, y], color=C_GREY_LIGHT, lw=2.0, zorder=1)
        ax4.scatter([0], [y], marker='o', s=44, facecolor=C_PRIMARY, edgecolor=C_BLACK, lw=0.5, zorder=4)
        ax4.scatter([100], [y], marker='s', s=42, facecolor=C_ACCENT, edgecolor=C_BLACK, lw=0.5, zorder=4)
        ax4.text(6.0, y, f"{int(r['n_pure_con_enst'])}", va='center', fontsize=8.0, fontweight='bold', color=C_BLACK)
        ax4.text(94.0, y, f"{int(r['n_pure_opp_enst'])}", va='center', ha='right', fontsize=8.0, fontweight='bold', color=C_BLACK)
    ax4.text(0, len(top_dual) - 0.42, '0% ENSTs', ha='center', fontsize=7.3, fontweight='bold', color=C_BLACK)
    ax4.text(100, len(top_dual) - 0.42, '100% ENSTs', ha='center', fontsize=7.3, fontweight='bold', color=C_BLACK)
    ax4.set_yticks(ypos)
    ax4.set_yticklabels(top_dual['symbol'], fontsize=8.0)
    for t in ax4.get_yticklabels():
        t.set_fontstyle('italic')
    ax4.set_xlim(-16, 116)
    ax4.set_xticks([0, 25, 50, 75, 100])
    ax4.set_ylim(-0.65, len(top_dual) - 0.05)
    ax4.set_xlabel('Representative dual-polarity genes (ENST counts)', fontsize=8.0)
    panel_label(ax4, 'd', x=-0.22, y=1.07)
    return save_figure(fig, fig_dir, 'Fig3')


# =============================================================================
# Fig. 4: translation fate governs polarity
# =============================================================================
def fig4(stats: dict, tables_dir: Path, fig_dir: Path) -> tuple[Path, Path]:
    apply_rcparams()
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 152 / 25.4))

    # Panel a: 6 cluster-robust OR forest rows (ENST entity family and symmetric tx-signal family, both m = 3)
    ra = _rect(0.28, 0.52, 0.30, 0.35)
    ax1 = fig.add_axes(ra)
    clean_ax(ax1, grid_axis='x')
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
    ypos = [6.3, 5.2, 4.1, 2.4, 1.3, 0.2]
    ax1.axvline(1.0, color=C_BLACK, lw=0.9, ls='--', zorder=1)
    for y, (lab, f, grp) in zip(ypos, rows):
        ax1.plot([f['ci_lo_cluster'], f['ci_hi_cluster']], [y, y], color=C_BLACK, lw=1.2, zorder=2)
        ax1.scatter(f['OR_cluster'], y, marker='o' if grp == 'enst' else 's', s=36,
                    facecolor=C_ACCENT if grp == 'enst' else 'white',
                    edgecolor=C_ACCENT if grp == 'enst' else C_PRIMARY, lw=1.0, zorder=4)
        _col(ax1, ra, 0.61, y, f"{f['OR_cluster']:.2f} ({f['ci_lo_cluster']:.2f}–{f['ci_hi_cluster']:.2f})", size=7.6)
        _col(ax1, ra, 0.85, y, f"{f['q_cluster_BH']:.3f}", size=7.8)
    _col(ax1, ra, 0.61, 7.6, 'OR (95% CI)', bold=True, size=8.0)
    _col(ax1, ra, 0.85, 7.6, 'BH q', bold=True, size=8.0)
    ax1.plot([0.5, 38], [3.25, 3.25], color=C_GREY, lw=0.8, ls='-', zorder=1)
    ax1.text(1.15, 7.05, 'ENST entity level (m = 3)', fontsize=7.8, fontweight='bold', color=C_BLACK, va='center')
    ax1.text(1.15, 3.62, 'Tx-signal sensitivity (m = 3)', fontsize=7.8, fontweight='bold', color=C_BLACK, va='center')
    ax1.set_xscale('log')
    ax1.set_xlim(0.5, 60)
    ax1.set_xticks([0.5, 1, 2, 5, 10, 20, 50])
    ax1.set_xticklabels(['0.5', '1', '2', '5', '10', '20', '50'])
    ax1.set_yticks(ypos)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=7.6)
    ax1.set_ylim(-0.4, 8.05)
    ax1.set_xlabel('Gene-cluster robust odds ratio (log scale, 95% CI)', fontsize=8.4)
    panel_label(ax1, 'a', x=-0.40, y=1.09)

    # Panel b: horizontal prot_ratio scatter with boxplot IQR box and median line
    ax2 = fig.add_axes(_rect(0.21, 0.09, 0.46, 0.26))
    clean_ax(ax2, grid_axis='x')
    enst_df = pd.read_csv(tables_dir / 'esm_table_s5_enst_entities.csv')
    pc = enst_df[enst_df['biotype'] == 'protein_coding']
    opp_vals = 100.0 * pc.loc[pc['all_opp'] == 1, 'prot_ratio'].to_numpy()
    con_vals = 100.0 * pc.loc[pc['all_opp'] == 0, 'prot_ratio'].to_numpy()
    bp = ax2.boxplot([con_vals, opp_vals], positions=[0.0, 1.0], vert=False, widths=0.52,
                     patch_artist=True, showfliers=False, showcaps=True, manage_ticks=False)
    for patch in bp['boxes']:
        patch.set_facecolor('#F4F5F7')
        patch.set_edgecolor(C_BLACK)
        patch.set_linewidth(0.9)
        patch.set_alpha(0.85)
        patch.set_zorder(2)
    for whisker in bp['whiskers']:
        whisker.set_color(C_BLACK)
        whisker.set_linewidth(0.8)
        whisker.set_zorder(2)
    for cap in bp['caps']:
        cap.set_color(C_BLACK)
        cap.set_linewidth(0.8)
        cap.set_zorder(2)
    for med in bp['medians']:
        med.set_color(C_BLACK)
        med.set_linewidth(1.8)
        med.set_zorder(4)
    rng = np.random.default_rng(20261230)
    for y0, vals, is_opp in [(1.0, opp_vals, True), (0.0, con_vals, False)]:
        jy = rng.uniform(-0.21, 0.21, size=len(vals))
        ax2.scatter(vals, np.full(len(vals), y0) + jy, marker='o', s=22,
                    facecolor=C_ACCENT if is_opp else 'white', edgecolor=C_ACCENT if is_opp else C_PRIMARY,
                    lw=0.8, alpha=0.92, zorder=5)
    ax2.axvline(80.0, color=C_GREY, ls='--', lw=1.0, zorder=1)
    ax2.text(81.5, 1.52, '80% truncation\nthreshold', fontsize=7.3, color=C_BLACK, ha='left', va='center')
    for y0, vals in [(1.0, opp_vals), (0.0, con_vals)]:
        ax2.text(1.0, y0 + 0.35, f"Median {np.median(vals):.1f}% (IQR {np.percentile(vals, 25):.1f}–{np.percentile(vals, 75):.1f}%)",
                 fontsize=7.4, fontweight='bold', color=C_BLACK, va='bottom', ha='left')
    mw = stats['translation_fate']['pc_prot_ratio_continuous']
    for txt, fy in [
        (f"MW P = {mw['P']:.4f}", 0.32),
        (f"Median diff: {100 * mw['median_diff']:.1f} pp", 0.255),
        (f"95% CI: {100 * mw['median_diff_ci_lo']:.1f} to {100 * mw['median_diff_ci_hi']:.1f}", 0.19),
        (f"rank-biserial r = {mw['rank_biserial']:.3f}", 0.125),
    ]:
        fig.text(0.71, fy, txt, fontsize=7.5, fontweight='bold' if fy == 0.32 else 'normal', color=C_BLACK)
    ax2.set_xlim(0, 118)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels([f"Concordant at 0%\n(n = {len(con_vals)})", f"Opposite at 100%\n(n = {len(opp_vals)})"], fontsize=8.2)
    ax2.set_ylim(-0.58, 1.68)
    ax2.set_xlabel('Relative protein length (% of longest protein-coding reference)', fontsize=8.5)
    panel_label(ax2, 'b', x=-0.20, y=1.10)
    return save_figure(fig, fig_dir, 'Fig4')


# =============================================================================
# Fig. 5: FOLR3 mechanistic case study (2 x 2)
# =============================================================================
def fig5(stats: dict, tables_dir: Path, fig_dir: Path, data_dir: Path) -> tuple[Path, Path]:
    apply_rcparams()
    f = stats['folr3']
    w = f['window']
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 174 / 25.4))

    # Panels a and b: locus association scatter
    ge_cc = pd.read_parquet(data_dir / 'folr3' / 'QTD000356_FOLR3_cc.parquet')
    tx_cc = pd.read_parquet(data_dir / 'folr3' / 'QTD000358_FOLR3_ENST00000612844_cc.parquet')
    for lab, rect, d, lines, mk_col in [
        ('a', _rect(0.09, 0.58, 0.38, 0.32), ge_cc,
         ['Gene expression QTD000356', 'GTEx whole blood (N = 853)', f"{w['n_win_ge']:,} variants; r = +1"], C_PRIMARY),
        ('b', _rect(0.60, 0.58, 0.38, 0.32), tx_cc,
         ['NMD isoform ENST00000612844', 'GTEx whole blood (N = 853)', f"{w['n_win_tx']:,} variants; r = −1"], C_ACCENT),
    ]:
        ax = fig.add_axes(rect)
        clean_ax(ax, grid_axis='y')
        pos = d['position'].astype(int).to_numpy()
        pv = np.clip(d['pvalue'].astype(float).to_numpy(), 1e-300, 1.0)
        nlp = -np.log10(pv)
        m = (pos >= w['w_lo']) & (pos <= w['w_hi'])
        ax.scatter(pos[m] / 1e6, nlp[m], s=5.5, color=mk_col, alpha=0.80, edgecolors='none', zorder=3)
        lead_y = -np.log10(max(w['lead_ge_p'] if lab == 'a' else w['lead_tx_p'], 1e-300))
        ax.scatter([w['lead_pos'] / 1e6], [lead_y], s=46, facecolor='none', edgecolor=C_BLACK, lw=1.2, zorder=8)
        thr_y = -np.log10(5e-8)
        ax.axhline(thr_y, color=C_GREY, ls='--', lw=0.8, zorder=1)
        ax.text(w['w_lo'] / 1e6 + 0.003, thr_y + 2.0, r'$P = 5 \times 10^{-8}$', fontsize=7.0, color=C_BLACK)
        ax.axvline(w['lead_pos'] / 1e6, color=C_GREY, ls=':', lw=0.8, zorder=1)
        ax.set_xlim(w['w_lo'] / 1e6, w['w_hi'] / 1e6)
        ax.set_ylim(0, lead_y * 1.28)
        ax.set_yticks([0, 30, 60, 90, 120] if lab == 'a' else [0, 20, 40, 60, 80])
        for k, ln_txt in enumerate(lines):
            ax.text(0.03, 0.965 - k * 0.095, ln_txt, transform=ax.transAxes, va='top',
                    fontsize=7.3 if k == 0 else 6.8, fontweight='bold' if k == 0 else 'normal', color=C_BLACK)
        ax.annotate(f"β = {w['lead_ge_beta'] if lab == 'a' else w['lead_tx_beta']:+.2f}", xy=(w['lead_pos'] / 1e6, lead_y),
                    xytext=(w['lead_pos'] / 1e6 + 0.032, lead_y * 0.80), fontsize=7.5, fontweight='bold', color=C_BLACK,
                    arrowprops=dict(arrowstyle='->', color=C_BLACK, lw=0.8))
        ax.set_xlabel('Chromosome 11 position (GRCh38, Mb)', fontsize=8.0)
        ax.set_ylabel(r'$-\log_{10}(P)$', fontsize=8.4)
        panel_label(ax, lab, x=-0.15, y=1.07)

    # Panel c: lead beta forest (upper sub-axes) + summary block below its x-label
    rc = _rect(0.16, 0.245, 0.30, 0.17)
    ax3 = fig.add_axes(rc)
    clean_ax(ax3, grid_axis='x')
    ax3.axvline(0.0, color=C_BLACK, lw=1.1, zorder=2)
    for y, beta, lo, hi, col, mk in [
        (1.0, w['lead_ge_beta'], w['lead_ge_ci'][0], w['lead_ge_ci'][1], C_PRIMARY, 'o'),
        (0.3, w['lead_tx_beta'], w['lead_tx_ci'][0], w['lead_tx_ci'][1], C_ACCENT, 's'),
    ]:
        ax3.plot([lo, hi], [y, y], color=C_BLACK, lw=1.8, zorder=3)
        ax3.scatter(beta, y, s=50, marker=mk, facecolor=col, edgecolor=C_BLACK, lw=0.8, zorder=6)
    ax3.text(w['lead_ge_beta'], 1.26, f"{w['lead_ge_beta']:+.2f} ({w['lead_ge_ci'][0]:+.2f} to {w['lead_ge_ci'][1]:+.2f})",
             ha='center', va='bottom', fontsize=7.0, fontweight='bold', color=C_BLACK)
    ax3.text(w['lead_tx_beta'], 0.56, f"{w['lead_tx_beta']:+.2f} ({w['lead_tx_ci'][0]:+.2f} to {w['lead_tx_ci'][1]:+.2f})",
             ha='center', va='bottom', fontsize=7.0, fontweight='bold', color=C_BLACK)
    alt_iv = f['leafcutter_interval_summary'][0]
    can_iv = f['leafcutter_interval_summary'][1]
    lc_txt = (
        f"Shared variants ({w['n_shared']:,}): {w['n_shared_opp']:,} ({w['pct_shared_opp']:.2f}%) opp.\n"
        f"Both significant: {w['n_sig_both_opp']}/{w['n_sig_both']} opposite\n"
        f"Alt. intron {alt_iv['start_end']}: {alt_iv['n_neg']}/{alt_iv['n_studies']} r = −1\n"
        f"Canon. intron {can_iv['start_end']}: {can_iv['n_pos']}/{can_iv['n_studies']} r = +1"
    )
    fig.text(0.13, 0.145, lc_txt, ha='left', va='top', fontsize=6.8, color=C_BLACK, linespacing=1.35)
    ax3.set_yticks([1.0, 0.3])
    ax3.set_yticklabels(['Expression\n(QTD000356)', 'NMD isoform\n(QTD000358)'], fontsize=7.5)
    ax3.set_xlim(-2.25, 2.05)
    ax3.set_xticks([-1.0, 0.0, 1.0])
    ax3.set_xticklabels(['−1.0', '0.0', '1.0'])
    ax3.set_ylim(-0.1, 1.85)
    ax3.set_xlabel(f"{w['lead_ge_rsid']} (CTA) β (95% CI)", fontsize=7.8, labelpad=2)
    panel_label(ax3, 'c', x=-0.28, y=1.14)

    # Panel d: biologically aligned exon structure (real bp-scaled exons, introns compressed)
    ax4 = fig.add_axes(_rect(0.56, 0.09, 0.42, 0.32))
    clean_ax(ax4)
    ax4.spines['left'].set_visible(False)
    ax4.spines['bottom'].set_visible(False)
    ax4.set_yticks([])
    ax4.set_xticks([])

    scale = 1.0 / 110.0
    w_ex1 = 44 * scale
    intr1_w = 0.26
    w_ex2 = 174 * scale
    intr2_w = 0.50
    x_ex1 = 0.0
    x_ex2 = x_ex1 + w_ex1 + intr1_w
    x_ex2_end = x_ex2 + w_ex2
    # Exon 3 end, exon 4 and exon 5 positions are identical between canonical and NMD isoforms
    w_ex3_can = 189 * scale
    w_ex3_nmd = 317 * scale
    x_ex3_nmd_start = x_ex2_end + intr2_w
    x_ex3_end = x_ex3_nmd_start + w_ex3_nmd
    x_ex3_can_start = x_ex3_end - w_ex3_can
    x_ex4 = x_ex3_end + 0.26
    w_ex4 = 136 * scale
    x_ex4_end = x_ex4 + w_ex4
    x_ex5 = x_ex4_end + 0.26
    w_ex5 = 306 * scale
    x_end = x_ex5 + w_ex5

    def draw_exon_band(y0, boxes):
        for x0, x1, col in boxes:
            ax4.add_patch(plt.Rectangle((x0, y0), x1 - x0, 0.34, facecolor=col, edgecolor=C_BLACK, lw=0.6, zorder=4))
        # connect intron lines
        for (a0, a1, _), (b0, b1, _) in zip(boxes[:-1], boxes[1:]):
            ax4.plot([a1, b0], [y0 + 0.17, y0 + 0.17], color=C_BLACK, lw=0.8, zorder=2)
            # intron compression break marks on intron 2
            if (a1 - x_ex1) > (x_ex2 - 0.01) and a1 < x_ex3_nmd_start - 0.05 and (b0 - a1) > 0.4:
                xm = (a1 + b0) / 2
                ax4.plot([xm - 0.08, xm], [y0 + 0.09, y0 + 0.25], color=C_BLACK, lw=0.8, zorder=5)
                ax4.plot([xm, xm + 0.08], [y0 + 0.09, y0 + 0.25], color=C_BLACK, lw=0.8, zorder=5)

    y_can, y_nmd = 2.55, 1.15
    draw_exon_band(y_can, [
        (x_ex1, x_ex1 + w_ex1, C_PRIMARY), (x_ex2, x_ex2_end, C_PRIMARY),
        (x_ex3_can_start, x_ex3_end, C_PRIMARY), (x_ex4, x_ex4_end, C_PRIMARY), (x_ex5, x_end, C_PRIMARY),
    ])
    draw_exon_band(y_nmd, [
        (x_ex1, x_ex1 + w_ex1, C_PRIMARY), (x_ex2, x_ex2_end, C_PRIMARY),
        (x_ex3_nmd_start, x_ex3_can_start, C_ACCENT), (x_ex3_can_start, x_ex3_end, C_PRIMARY),
        (x_ex4, x_ex4_end, C_PRIMARY), (x_ex5, x_end, C_PRIMARY),
    ])

    # PTC position inside exon 4 (72,139,380)
    cds_ann = f['cds_annotation']
    ptc_pos = cds_ann['ptc_position_nmd']
    x_ptc = x_ex4 + (ptc_pos - 72139347) * scale
    ax4.plot([x_ptc, x_ptc], [y_nmd - 0.14, y_nmd + 0.42], color=C_ACCENT, lw=1.6, zorder=7)

    ax4.text(x_ex1 - 0.22, y_can + 0.17, 'ENST00000611028\n(canonical)', ha='right', va='center', fontsize=6.8, fontweight='bold', color=C_BLACK)
    ax4.text(x_ex1 - 0.22, y_nmd + 0.17, 'ENST00000612844\n(NMD)', ha='right', va='center', fontsize=6.8, fontweight='bold', color=C_BLACK)

    # 5' splice switch connector and +128 nt label in the clear inter-track space
    ax4.annotate('', xy=(x_ex3_nmd_start, y_nmd + 0.40), xytext=(x_ex3_can_start, y_can - 0.05),
                 arrowprops=dict(arrowstyle='->', color=C_BLACK, lw=1.0, ls='--'))
    ax4.text(x_ex3_nmd_start - 0.12, (y_can + y_nmd) / 2 + 0.08, f"+{f['extra_5p_exon3_nt']} nt\n(mod 3 = {f['extra_5p_mod3']})",
             fontsize=6.8, fontweight='bold', color=C_BLACK, va='center', ha='right')

    # Right-aligned isoform protein labels
    ax4.text(x_end, y_can + 0.42, f"{cds_ann['cds_length_nt_canonical']} nt CDS / 245 aa", ha='right', va='bottom', fontsize=6.9, fontweight='bold', color=C_BLACK)
    ax4.text(x_end, y_nmd + 0.42, f"{cds_ann['cds_length_nt_nmd']} nt CDS / 172 aa", ha='right', va='bottom', fontsize=6.9, fontweight='bold', color=C_BLACK)

    # PTC callout below exon 4, horizontally centred on x_ptc (inside axes limits)
    ax4.annotate(f"PTC in exon 4\n{f['ptc_to_last_junction_nt']} nt before last junction",
                 xy=(x_ptc, y_nmd - 0.12), xytext=(x_ptc, y_nmd - 1.05),
                 fontsize=6.8, fontweight='bold', color=C_BLACK, ha='center', va='center',
                 arrowprops=dict(arrowstyle='->', color=C_BLACK, lw=0.8))

    # Genomic positions of alternative 5' exon 3 starts (below-left, clear of PTC callout)
    ax4.text((x_ex3_nmd_start + x_ex3_can_start) / 2, y_nmd - 0.26, 'Exon 3 starts:\n72,138,833 vs 72,138,961',
             fontsize=6.5, color=C_BLACK, ha='center', va='top')

    ax4.set_xlim(x_ex1 - 2.85, x_end + 0.25)
    ax4.set_ylim(y_nmd - 1.62, 3.35)
    ax4.set_xlabel('Exons drawn to scale (bp); introns compressed; strand +1', fontsize=7.4, labelpad=3)
    panel_label(ax4, 'd', x=-0.07, y=1.07)
    return save_figure(fig, fig_dir, 'Fig5')


# =============================================================================
# Fig. 6: gene-level purification and genuine cross-biosample candidates
# =============================================================================
def fig6(stats: dict, tables_dir: Path, fig_dir: Path) -> tuple[Path, Path]:
    apply_rcparams()
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 158 / 25.4))

    # Panel a: 9 study-signal-validated genes dumbbells (study-level signals, full 0-100% axis)
    ra = _rect(0.12, 0.54, 0.45, 0.33)
    ax1 = fig.add_axes(ra)
    clean_ax(ax1, grid_axis='x')
    t3 = pd.read_csv(tables_dir / 'main_table3_hotspot_purification.csv').iloc[::-1].reset_index(drop=True)
    y = np.arange(len(t3))
    ax1.axvline(0.0, color=C_GREY, lw=0.8, ls='--', zorder=1)
    for yi, r in zip(y, t3.itertuples()):
        ax1.plot([r.pct_ge_sig, r.pct_ng_sig], [yi, yi], color=C_GREY, lw=1.3, zorder=2)
        ax1.scatter(r.pct_ng_sig, yi, marker='o', s=32, facecolor='white', edgecolor=C_PRIMARY, lw=1.0, zorder=4, clip_on=False)
        ax1.scatter(r.pct_ge_sig, yi, marker='s', s=32, facecolor=C_ACCENT, edgecolor=C_ACCENT, lw=0.8, zorder=7, clip_on=False)
        _col(ax1, ra, 0.61, yi, f"{r.pct_ng_sig:.1f}% → {r.pct_ge_sig:.2f}%", size=7.8)
        _col(ax1, ra, 0.81, yi, f"{int(r.opp_ng_sig)}/{int(r.n_ng_sig)} vs {int(r.opp_ge_sig)}/{int(r.n_ge_sig)}", size=7.6)
    _col(ax1, ra, 0.61, 9.0, 'non-ge → pure ge', bold=True, size=8.0)
    _col(ax1, ra, 0.81, 9.0, 'Signals opp/n (ng/ge)', bold=True, size=7.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(t3['symbol'], fontsize=8.2)
    for t in ax1.get_yticklabels():
        t.set_fontstyle('italic')
    ax1.set_xlim(0, 105)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylim(-0.8, 9.5)
    ax1.set_xlabel('Opposite-direction study-level signals (%)', fontsize=8.5)
    panel_label(ax1, 'a', x=-0.11, y=1.10)

    # Panel b: 9 genuine candidates
    rb = _rect(0.12, 0.09, 0.36, 0.32)
    ax2 = fig.add_axes(rb)
    clean_ax(ax2, grid_axis='x')
    t4 = pd.read_csv(tables_dir / 'main_table4_genuine_candidates.csv').iloc[::-1].reset_index(drop=True)
    y = np.arange(len(t4))
    ge_mean_pct = [x for x in stats['pair_level']['strata'] if x['key'] == 'gene_level_ge'][0]['pct']
    ax2.axvline(ge_mean_pct, color=C_GREY, ls='--', lw=0.9, zorder=1)
    for yi, r in zip(y, t4.itertuples()):
        ax2.plot([r.ci_lo, r.ci_hi], [yi, yi], color=C_BLACK, lw=1.0, zorder=2)
        single_dir = r.polarity_pos_neg == 0 or r.polarity_neg_pos == 0
        sz = 30 + 45 * np.sqrt(r.opp_ge / t4['opp_ge'].max())
        ax2.scatter(r.pct_opp_ge, yi, marker='D' if single_dir else 'o', s=sz,
                    facecolor=C_ACCENT if single_dir else 'white', edgecolor=C_ACCENT if single_dir else C_PRIMARY,
                    lw=1.0, zorder=5, clip_on=False)
        _col(ax2, rb, 0.52, yi, f"{r.opp_ge}/{r.n_ge} ({r.pct_opp_ge:.1f}%)", size=7.8)
        _col(ax2, rb, 0.71, yi, f"{r.n_biosamples_opp}/{r.n_biosamples_tested}", size=8.0)
        _col(ax2, rb, 0.81, yi, r.polarity_split, size=8.0)
    _col(ax2, rb, 0.52, 9.0, 'Opp/n (%)', bold=True, size=7.8)
    _col(ax2, rb, 0.71, 9.0, 'BS R/T', bold=True, size=7.8)
    _col(ax2, rb, 0.81, 9.0, 'Split', bold=True, size=7.8)
    ax2.set_yticks(y)
    ax2.set_yticklabels(t4['symbol'], fontsize=8.2)
    for t in ax2.get_yticklabels():
        t.set_fontstyle('italic')
    ax2.set_xlim(0, 105)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylim(-0.8, 9.5)
    ax2.set_xlabel('Pure-ge opposite-direction pairs (%, Wilson 95% CI)', fontsize=8.5)
    panel_label(ax2, 'b', x=-0.11, y=1.10)
    return save_figure(fig, fig_dir, 'Fig6')


# =============================================================================
# Supplementary figures
# =============================================================================
def fig_s1(stats: dict, tables_dir: Path, fig_dir: Path) -> tuple[Path, Path]:
    apply_rcparams()
    fig = plt.figure(figsize=(FULL_WIDTH_IN * 0.88, 106 / 25.4))
    rect = _rect(0.11, 0.18, 0.62, 0.74)
    ax = fig.add_axes(rect)
    clean_ax(ax, grid_axis='y')
    rows = pd.DataFrame(stats['signal_level']['clpp_sensitivity'])
    thrs = [0.3, 0.5, 0.7, 0.9]
    styles = {
        'gene_level_ge': ('s', C_ACCENT, '-', 'Pure ge'),
        'eqtl_other': ('D', C_GREY, ':', 'Array probe'),
        'exon': ('^', C_PRIMARY, '--', 'Exon interval'),
        'tx_isoform': ('o', C_PRIMARY, '-.', 'Transcript isoform'),
    }
    x = np.arange(len(thrs))
    label_y_override = {'gene_level_ge': 13.5, 'eqtl_other': 2.0}
    for mc, (mk, col, ls, lab) in styles.items():
        sub = rows[rows['mol_class'] == mc].set_index('clpp_threshold').loc[thrs]
        yv = sub['pct'].to_numpy()
        lo = yv - sub['ci_lo'].to_numpy()
        hi = sub['ci_hi'].to_numpy() - yv
        ax.errorbar(x, yv, yerr=[lo, hi], fmt=mk, color=col, markerfacecolor=col if mc == 'gene_level_ge' else 'white',
                    markeredgecolor=col, markersize=6.5, lw=1.3, ls=ls, capsize=3, zorder=3)
        ly = label_y_override.get(mc, float(yv[-1]))
        if mc in label_y_override:
            ax.plot([3.04, 3.16], [float(yv[-1]), ly], color=col, lw=0.7, zorder=2, clip_on=False)
        ax.text(3.22, ly, f"{lab} ({yv[-1]:.2f}%)", va='center', ha='left', fontsize=8.0,
                fontweight='bold' if mc in ('gene_level_ge', 'tx_isoform') else 'normal', color=C_BLACK)
    ax.set_xlim(-0.3, 3.35)
    ax.set_xticks(x)
    ax.set_xticklabels(['clpp ≥ 0.3\n(baseline)', 'clpp ≥ 0.5', 'clpp ≥ 0.7', 'clpp ≥ 0.9'], fontsize=8.4)
    ax.set_ylim(0, 85)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylabel('Opposite-direction signals (%, Wilson 95% CI)', fontsize=8.6)
    ax.set_xlabel('CLPP threshold applied to pairings before signal deduplication', fontsize=8.4)
    return save_figure(fig, fig_dir, 'FigS1')


def fig_s2(stats: dict, tables_dir: Path, fig_dir: Path) -> tuple[Path, Path]:
    apply_rcparams()
    fig = plt.figure(figsize=(FULL_WIDTH_IN * 0.94, 110 / 25.4))
    L, R = 0.21, 0.47
    rect = _rect(L, 0.19, R - L, 0.64)
    ax = fig.add_axes(rect)
    clean_ax(ax, grid_axis='x')
    gx = stats['blood_and_internal_controls']['gtex_cross_biosample_matrix']
    order = ['pure_ge_vs_ge', 'ge_vs_exon', 'exon_vs_exon', 'naive_eqtl_pool', 'tx_vs_tx', 'ge_vs_tx']
    label_map = {
        'pure_ge_vs_ge': 'Pure ge vs pure ge', 'ge_vs_exon': 'Pure ge vs exon',
        'exon_vs_exon': 'Exon vs exon', 'naive_eqtl_pool': 'Naive eQTL pool',
        'tx_vs_tx': 'Transcript vs transcript', 'ge_vs_tx': 'Pure ge vs transcript',
    }
    gmap = {x['category']: x for x in gx}
    y = np.arange(len(order))
    for yi, key in zip(y, order):
        r = gmap[key]
        is_ref = key == 'pure_ge_vs_ge'
        ax.plot(r['pair_frac_opp'] * 100, yi, marker='s' if is_ref else 'o', markersize=6.5,
                color=C_ACCENT if is_ref else C_PRIMARY, zorder=8, clip_on=False)
        ax.plot(r['gene_equal_weight_frac'] * 100, yi, marker='D', markersize=5.5,
                markerfacecolor='white', markeredgecolor=C_BLACK, markeredgewidth=1.0, ls='none', zorder=8, clip_on=False)
        _col(ax, rect, 0.49, yi, f"{int(r['n_opp']):,}/{int(r['n_pairs']):,}", size=7.3)
        _col(ax, rect, 0.665, yi, f"{100 * r['pair_frac_opp']:.2f}%", size=7.3)
        _col(ax, rect, 0.735, yi, f"{100 * r['gene_equal_weight_frac']:.2f}% ({100 * r['gene_boot95_lo']:.1f}–{100 * r['gene_boot95_hi']:.1f}%)", size=7.3)
    _col(ax, rect, 0.49, 5.75, 'Opp / total', bold=True, size=7.5)
    _col(ax, rect, 0.665, 5.75, 'Pair %', bold=True, size=7.5)
    _col(ax, rect, 0.735, 5.75, 'Gene-equal % (95% CI)', bold=True, size=7.5)
    ax.set_yticks(y)
    ax.set_yticklabels([label_map[k] for k in order], fontsize=8.1)
    ax.set_xlim(0, 50)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_ylim(-0.6, 6.25)
    ax.set_xlabel('Opposite-direction QTL–QTL pairs in GTEx cross-biosample matrix (%)', fontsize=8.4)
    fig.text(0.21, 0.045, 'Filled circles/squares: pair-weighted; open diamonds: gene-equal-weight mean', fontsize=7.3, color=C_BLACK)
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
