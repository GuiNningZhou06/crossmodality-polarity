"""Ground-truth and internal-consistency assertions for the QMC polarity analysis.

Every constant below was cross-checked against independent queries, manual 2x2 cell counts,
statsmodels BH adjustment and direct Open Targets recomputation. run_all.py executes these
checks before comparing against expected_snapshot.json, so a broken pipeline cannot silently
re-freeze a wrong result as the new reference.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .stats_utils import fisher_2x2


def _close(got, expected: float, label: str, rel: float = 1e-9, abs_tol: float = 1e-11) -> int:
    if got is None or isinstance(got, (bool, np.bool_)) or not math.isfinite(float(got)):
        raise AssertionError(f'{label}: expected finite {expected}, got {got!r}')
    if not math.isclose(float(got), float(expected), rel_tol=rel, abs_tol=abs_tol):
        raise AssertionError(f'{label}: expected {expected}, got {got}')
    return 1


def _eq(got, expected, label: str) -> int:
    if isinstance(got, (np.integer,)):
        got = int(got)
    if got != expected:
        raise AssertionError(f'{label}: expected {expected!r}, got {got!r}')
    return 1


def _by_key(rows: list[dict], key_field: str) -> dict:
    return {r[key_field]: r for r in rows}


def verify_ground_truth(stats: dict, tables_dir: Path | str | None = None) -> dict:
    """Assert all core numeric identities and statistical conventions. Return summary of check count."""
    n_checks = 0
    ck = 0

    # 1. Molecular label audit (3,972,254 Open Targets study records)
    la = stats['label_audit']
    ck += _eq(la['n_studies_total'], 3972254, 'label_audit.n_studies_total')
    exp_st = {'eqtl': 1712542, 'sqtl': 1244965, 'tuqtl': 554762, 'sceqtl': 288065,
              'gwas': 168166, 'pqtl': 3754}
    for k, v in exp_st.items():
        ck += _eq(la['study_type_counts'][k], v, f'label_audit.study_type_counts.{k}')
    ck += _eq(sum(la['study_type_counts'].values()), la['n_studies_total'], 'study_type sum')
    ck += _eq(la['eqtl_total'], 1712542, 'label_audit.eqtl_total')
    ck += _eq(la['n_base_coloc_lead_rows'], 1597289, 'label_audit.n_base_coloc_lead_rows')
    eq_map = _by_key(la['eqtl_classes'], 'mol_class')
    exp_eq = {
        'gene_level_ge': (622233, 36.33388261426581),
        'exon': (571565, 33.37574279468416),
        'tx_isoform': (469186, 27.395861948410396),
        'eqtl_other': (49558, 2.89451264263964),
    }
    # Verify exact counts and Wilson CI containment; pct derived from exact count
    for k, (cnt, _) in exp_eq.items():
        ck += _eq(eq_map[k]['n_studies'], cnt, f'eqtl class count {k}')
        ck += _close(eq_map[k]['pct'], 100.0 * cnt / 1712542, f'eqtl class pct {k}', rel=1e-11)
        if not (0.0 <= eq_map[k]['ci_lo'] <= eq_map[k]['pct'] <= eq_map[k]['ci_hi'] <= 100.0):
            raise AssertionError(f'Wilson CI ordering violated for {k}')
        ck += 1
    ck += _eq(sum(v[0] for v in exp_eq.values()), 1712542, 'eqtl four classes sum')
    ck += _eq(la['eqtl_other_prefixes'][0]['probe_prefix'], 'ILMN', 'eqtl_other probe prefix')
    ck += _eq(la['eqtl_other_prefixes'][0]['n_studies'], 49558, 'eqtl_other ILMN count')
    ck += _close(la['eqtl_other_prefixes'][0]['pct_of_eqtl_other'], 100.0, 'eqtl_other ILMN pct')

    # 2. Pair-level descriptive landscape (68,340 non-independent pairs)
    pl = stats['pair_level']
    ck += _eq(pl['total_pairs'], 68340, 'pair total')
    ck += _eq(pl['total_opp'], 24076, 'pair total opp')
    ck += _close(pl['naive_pct'], 100 * 24076 / 68340, 'pair naive pct', rel=1e-11)
    ck += _close(pl['naive_pct'], 35.229733684518585, 'pair naive pct value')
    for lo_hi, val in zip((34.872432748023584, 35.58869503016269), pl['naive_ci']):
        ck += _close(val, lo_hi, 'pair naive Wilson CI')
    ck += _eq(pl['n_genes'], 249, 'pair n_genes')
    ck += _eq(pl['n_qtl_studies'], 4464, 'pair n_qtl_studies')
    ck += _eq(pl['n_gwas_anchors'], 3901, 'pair n_gwas_anchors')
    ck += _eq(pl['n_biosamples'], 77, 'pair n_biosamples')
    pstr = _by_key(pl['strata'], 'key')
    exp_pstr = {
        'naive': (68340, 24076),
        'non_ge': (46506, 23510),
        'gene_level_ge': (21834, 566),
        'eqtl_other': (2269, 120),
        'exon': (23416, 8787),
        'tx_isoform': (20821, 14603),
    }
    for k, (nn, oo) in exp_pstr.items():
        ck += _eq(pstr[k]['n'], nn, f'pair strata {k}.n')
        ck += _eq(pstr[k]['opp'], oo, f'pair strata {k}.opp')
        ck += _close(pstr[k]['pct'], 100.0 * oo / nn, f'pair strata {k}.pct', rel=1e-11)
    ck += _eq(pstr['non_ge']['n'] + pstr['gene_level_ge']['n'], 68340, 'mutually exclusive pair sum')
    ck += _eq(pstr['exon']['opp'] + pstr['tx_isoform']['opp'] + pstr['eqtl_other']['opp'],
              pstr['non_ge']['opp'], 'non_ge opp sum')
    ck += _close(pl['rel_reduction_naive_to_ge']['rel_reduction_pct'], 92.64176311516235, 'pair rel red naive')
    ck += _close(pl['rel_reduction_non_ge_to_ge']['rel_reduction_pct'], 94.8721007554508, 'pair rel red non-ge')
    ck += _close(pl['rel_reduction_non_ge_to_ge']['RR_lo'], 0.047251160602235595, 'pair RR non-ge lo')
    ck += _close(pl['rel_reduction_non_ge_to_ge']['RR_hi'], 0.055650168857448244, 'pair RR non-ge hi')
    ck += _eq(pl['non_ge_unique_studies'], 2669, 'non_ge unique studies')

    # 3. Signal-level primary inference (4,464 independent QTL signals; one vote per studyId)
    sl = stats['signal_level']
    ck += _eq(sl['n_signals'], 4464, 'signal n_signals')
    ck += _eq(sl['n_unique_study_ids'], 4464, 'signal unique studyIds')
    ck += _eq(sl['opp_signals'], 1075, 'signal opp_signals')
    ck += _close(sl['naive_pct'], 24.081541218637994, 'signal naive pct')
    sstr = _by_key(sl['strata'], 'key')
    exp_sstr = {
        'naive': (4464, 1075),
        'non_ge': (2669, 1001),
        'gene_level_ge': (1795, 74),
        'eqtl_other': (198, 16),
        'exon': (1440, 313),
        'tx_isoform': (1031, 672),
    }
    for k, (nn, oo) in exp_sstr.items():
        ck += _eq(sstr[k]['n'], nn, f'signal strata {k}.n')
        ck += _eq(sstr[k]['opp'], oo, f'signal strata {k}.opp')
        ck += _close(sstr[k]['pct'], 100.0 * oo / nn, f'signal strata {k}.pct', rel=1e-11)
    ck += _eq(sstr['non_ge']['n'] + sstr['gene_level_ge']['n'], 4464, 'mutually exclusive signal sum')
    ck += _close(sl['mean_pair_expansions_overall'], 68340 / 4464, 'mean pair expansions', rel=1e-11)

    sfish = _by_key(sl['fisher_vs_ge'], 'key')
    # Check non_ge exact OR and CI; other classes check counts, ordering and BH family m=4
    a, b, c, d = 1001, 1668, 74, 1721
    row_ng = sfish['non_ge_vs_ge']
    ck += _eq((row_ng['a'], row_ng['b'], row_ng['c'], row_ng['d']), (a, b, c, d), 'signal non_ge 2x2 cells')
    ck += _close(row_ng['OR'], a * d / (b * c), 'signal non_ge OR = ad/bc', rel=1e-11)
    ck += _close(row_ng['OR'], 13.956842634000909, 'signal non_ge OR value')
    ck += _close(row_ng['lo'], 10.918309459201744, 'signal non_ge OR lo')
    ck += _close(row_ng['hi'], 17.84099058907853, 'signal non_ge OR hi')
    ck += _close(row_ng['P'], 4.801087580401598e-171, 'signal non_ge Fisher P', rel=1e-9, abs_tol=1e-185)
    ck += _close(row_ng['q_BH'], 9.602175160803196e-171, 'signal non_ge BH q', rel=1e-9, abs_tol=1e-184)
    for r in sl['fisher_vs_ge']:
        ck += _eq(r['BH_family_size'], 4, 'signal Fisher BH family size m=4')
        ck += _eq(r['c'] + r['d'], 1795, 'signal Fisher reference n always pure ge 1795')
    tx_f = sfish['tx_isoform_vs_ge']
    ck += _eq((tx_f['a'], tx_f['b']), (672, 359), 'signal tx vs ge cells')
    ck += _close(tx_f['OR'], 672 * 1721 / (359 * 74), 'signal tx OR = ad/bc', rel=1e-11)
    ck += _eq(tx_f['zero_cell_corrected'], False, 'non-zero cell tables not HA corrected')
    ck += _close(sl['rel_reduction_naive_to_ge']['rel_reduction_pct'], 82.88081881194532, 'signal rel red naive')
    ck += _close(sl['rel_reduction_non_ge_to_ge']['rel_reduction_pct'], 89.00787235049073, 'signal rel red non-ge')

    # clpp threshold sensitivity: 16 rows (4 thresholds x 4 classes)
    clpp = sl['clpp_sensitivity']
    ck += _eq(len(clpp), 16, 'clpp sensitivity rows')
    cmap = {(float(r['clpp_threshold']), r['mol_class']): (int(r['n_signals']), int(r['opp_signals'])) for r in clpp}
    exp_clpp = {
        0.3: {'gene_level_ge': (1795, 74), 'eqtl_other': (198, 16), 'exon': (1440, 313), 'tx_isoform': (1031, 672)},
        0.5: {'gene_level_ge': (1382, 57), 'eqtl_other': (118, 4), 'exon': None, 'tx_isoform': None},
        0.7: {'gene_level_ge': (1105, 55), 'eqtl_other': (100, 2), 'exon': None, 'tx_isoform': None},
        0.9: {'gene_level_ge': (949, 49), 'eqtl_other': (83, 2), 'exon': None, 'tx_isoform': None},
    }
    for thr, dmap in exp_clpp.items():
        for mc, no in dmap.items():
            if no is not None:
                ck += _eq(cmap[(thr, mc)], no, f'clpp ({thr}, {mc})')

    # 4. Anchor multiplication (Mann-Whitney with rank-biserial effect and bootstrap CI)
    am = stats['anchor_multiplication']
    ck += _eq((am['n1'], am['n2']), (1075, 3389), 'anchor n1, n2')
    ck += _close(am['U'], 1970488.0, 'anchor MW U')
    ck += _close(am['P'], 4.6461455456330834e-5, 'anchor MW P')
    ck += _close(am['rank_biserial'], 0.0817421617133407, 'anchor rank-biserial')
    ck += _close(am['rb_ci_lo'], 0.03854268598132116, 'anchor rb CI lo')
    ck += _close(am['rb_ci_hi'], 0.1258747726914025, 'anchor rb CI hi')
    ck += _close(am['opp_mean'], 22.39627906976744, 'anchor opposite mean')
    ck += _close(am['con_mean'], 13.061079964591325, 'anchor concordant mean')
    ck += _eq(am['q1_1'], 2.0, 'anchor opp Q1')
    ck += _eq(am['q3_1'], 43.0, 'anchor opp Q3')
    ck += _eq(am['q1_2'], 2.0, 'anchor con Q1')
    ck += _eq(am['q3_2'], 13.0, 'anchor con Q3')
    ck += _eq(am['median_diff'], 0.0, 'anchor median diff reported honestly as 0')

    # 5. Intrinsic polarity conservation
    ip = stats['intrinsic_polarity']
    ck += _eq((ip['signals']['n_pure_concordant'], ip['signals']['n_pure_opposite'], ip['signals']['n_mixed']),
              (3389, 1075, 0), 'signal pure concordant / opposite / mixed')
    ck += _eq(ip['signals']['pairs_generated_by_pure_concordant_signals'], 44264, 'pairs from pure con signals')
    ck += _eq(ip['signals']['pairs_generated_by_pure_opposite_signals'], 24076, 'pairs from pure opp signals')
    ck += _eq((ip['signals']['pairs_generated_by_pure_concordant_signals'] +
               ip['signals']['pairs_generated_by_pure_opposite_signals']), 68340, 'pair partition sum')
    ex = ip['exon']
    ck += _eq((ex['total_intervals'], ex['pure_concordant'], ex['pure_opposite'], ex['mixed']),
              (419, 358, 55, 6), 'exon interval polarity counts')
    ck += _eq(ex['pure_concordant'] + ex['pure_opposite'] + ex['mixed'], 419, 'exon polarity sum')
    ck += _close(ex['pct_pure'], 100.0 * 413 / 419, 'exon pct pure', rel=1e-11)
    ck += _eq((ex['top5_opp_sum'], ex['total_opp_pairs']), (8246, 8787), 'exon top5 concentration counts')
    ck += _close(ex['top5_opp_share_pct'], 93.84317742119039, 'exon top5 share')
    ck += _eq(len(ex['mixed_intervals']), 6, 'mixed intervals detail length')
    tx = ip['tx']
    ck += _eq((tx['total_enst'], tx['pure_concordant'], tx['pure_opposite'], tx['mixed']),
              (162, 64, 98, 0), 'ENST polarity counts (64 pure 0%, 98 pure 100%, 0 mixed)')
    ck += _eq((tx['n_genes_with_tx'], tx['n_genes_with_concordant_enst'], tx['n_genes_with_opposite_enst'],
               tx['n_genes_both_polarities']), (94, 57, 71, 34), 'gene-level polarity overlap')
    ck += _close(tx['pct_genes_both_polarities'], 100.0 * 34 / 94, 'pct dual-polarity genes', rel=1e-11)
    ck += _eq((tx['top5_opp_sum'], tx['total_opp_pairs']), (11166, 14603), 'ENST top5 concentration counts')
    ck += _close(tx['top5_opp_share_pct'], 76.46374032733, 'ENST top5 share')

    # 6. Translation fate: ENST family m=3 and signal family m=3 kept separate
    tf = stats['translation_fate']
    ck += _eq(len(tf['enst_tests']), 3, 'ENST tests count')
    ck += _eq(len(tf['signal_tests']), 3, 'signal tests count')
    for r in tf['enst_tests']:
        ck += _eq(r['BH_family_size'], 3, 'ENST family m=3')
    for r in tf['signal_tests']:
        ck += _eq(r['BH_family_size'], 3, 'signal family m=3')
    et = _by_key(tf['enst_tests'], 'key')
    st = _by_key(tf['signal_tests'], 'key')
    exp_tf_cells = {
        'enst_non_pc_vs_pc': (39, 11, 59, 53),
        'enst_noncanon_vs_canon_pc': (48, 30, 11, 23),
        'enst_trunc08_vs_ge08_pc': (36, 21, 23, 32),
    }
    for key, cells in exp_tf_cells.items():
        r = et[key]
        ck += _eq((r['a'], r['b'], r['c'], r['d']), cells, f'{key} 2x2 cells')
        ck += _close(r['OR'], cells[0] * cells[3] / (cells[1] * cells[2]), f'{key} OR=ad/bc', rel=1e-11)
    ck += _close(et['enst_non_pc_vs_pc']['OR'], 3.1848998459167954, 'ENST nonPC vs PC OR')
    ck += _close(et['enst_non_pc_vs_pc']['P'], 0.0029231807083999837, 'ENST nonPC vs PC P')
    ck += _close(et['enst_non_pc_vs_pc']['q_BH'], 0.008769542125199951, 'ENST nonPC vs PC BH q')
    ck += _eq((et['enst_noncanon_vs_canon_pc']['n1'], et['enst_noncanon_vs_canon_pc']['n2']), (78, 34), 'PC canon split n')
    ck += _eq((et['enst_trunc08_vs_ge08_pc']['n1'], et['enst_trunc08_vs_ge08_pc']['n2']), (57, 55), 'PC truncation n=57+55=112')
    for r in st.values():
        ck += _close(r['OR'], r['a'] * r['d'] / (r['b'] * r['c']), f"{r['key']} signal OR=ad/bc", rel=1e-11)
    sig_cells = [(r['a'], r['b'], r['c'], r['d']) for r in tf['signal_tests']]
    ck += _eq(sig_cells[0], (170, 26, 502, 333), 'signal nonPC vs PC cells 170/196 vs 502/835')
    ck += _eq(sig_cells[1], (362, 125, 140, 208), 'signal noncanon vs canon cells 362/487 vs 140/348')
    ck += _eq(sig_cells[2], (35, 4, 502, 333), 'signal NMD vs PC cells 35/39 vs 502/835')
    ck += _close(st['sig_non_pc_vs_pc']['OR'], 4.337266319338032, 'signal nonPC OR')
    ck += _close(st['sig_non_pc_vs_pc']['P'], 1.5303168826075516e-13, 'signal nonPC P')
    pc_cont = tf['pc_prot_ratio_continuous']
    ck += _eq((pc_cont['n1'], pc_cont['n2']), (59, 53), 'PC continuous n1, n2')
    ck += _close(pc_cont['med1'], 0.6855895196506551, 'PC opp median prot_ratio')
    ck += _close(pc_cont['med2'], 0.9333333333333333, 'PC con median prot_ratio')
    ck += _close(pc_cont['median_diff'], -0.24774381368267828, 'PC median diff')
    ck += _close(pc_cont['median_diff_ci_lo'], -0.32527905165700444, 'PC median diff CI lo')
    ck += _close(pc_cont['median_diff_ci_hi'], -0.021576333405312065, 'PC median diff CI hi')
    ck += _close(pc_cont['rank_biserial'], -0.2833386632555165, 'PC rank-biserial')
    ck += _close(pc_cont['P'], 0.009674695902074268, 'PC MW P')

    # 7. Blood and internal QTL-QTL controls
    bc = stats['blood_and_internal_controls']
    bstr = _by_key(bc['gtex_blood_strata'], 'key')
    ck += _eq((bstr['gene_level_ge']['n'], bstr['gene_level_ge']['opp']), (336, 0), 'GTEx blood pure ge 0/336')
    ck += _close(bstr['gene_level_ge']['ci_hi'], 1.1303679174473356, 'GTEx blood ge Wilson upper')
    ck += _eq((bstr['exon']['n'], bstr['exon']['opp']), (773, 337), 'GTEx blood exon 337/773')
    ck += _eq((bstr['tx_isoform']['n'], bstr['tx_isoform']['opp']), (322, 298), 'GTEx blood tx 298/322')
    ck += _eq(len(bc['internal_qtl_qtl']), 8, 'internal QTL-QTL controls 8 rows')
    ck += _close(bc['ratio_naive_cross_vs_pure_ge_cross_pct'], 15.539470703091478, 'cross-biosample 15.54-fold ratio')
    gxm = _by_key(bc['gtex_cross_biosample_matrix'], 'category')
    ck += _eq((gxm['naive_eqtl_pool']['n_pairs'], gxm['naive_eqtl_pool']['n_opp']), (13019269, 1593584), 'GTEx matrix naive')
    ck += _eq((gxm['pure_ge_vs_ge']['n_pairs'], gxm['pure_ge_vs_ge']['n_opp']), (1897401, 5958), 'GTEx matrix pure ge vs ge')
    ck += _eq((gxm['ge_vs_tx']['n_pairs'], gxm['ge_vs_tx']['n_opp']), (1689111, 473545), 'GTEx matrix ge vs tx')

    # 8. 249-gene purification (family m=141; 26 significant = 24 non-ge higher + 2 ge higher)
    gp = stats['gene_purification']
    for k, v in [
        ('n_genes_total', 249), ('n_genes_with_ge', 188), ('n_genes_without_ge', 61),
        ('n_with_ge_and_ge_zero', 161), ('n_ge_zero_including_no_ge', 222),
        ('n_blind_hotspots', 55), ('n_hotspots_with_ge', 38), ('n_hotspots_ge_zero', 23),
        ('n_hotspots_ge_zero_and_fdr_sig', 22), ('n_tested_genes_mutual_family', 141),
        ('n_mutual_fdr_sig', 26), ('n_mutual_fdr_sig_non_ge_higher', 24), ('n_mutual_fdr_sig_ge_higher', 2),
    ]:
        ck += _eq(gp[k], v, f'gene_purification.{k}')
    ck += _eq(sorted(gp['ge_higher_symbols']), ['RWDD1', 'TK1'], 'ge-higher genes RWDD1 and TK1')
    ck += _eq(gp['table3_symbols'], ['CD33', 'M6PR', 'RPA2', 'NQO2', 'TNFSF13', 'MGMT', 'PRKAB1', 'NFU1', 'CTSH', 'PDCD5'],
              'Table 3 hotspot symbols order')
    for r in gp['table3_rows']:
        ck += _eq(r['opp_ge'], 0, f"Table 3 {r['symbol']} pure ge opp = 0")
        ck += _eq(r['n_naive'], r['n_ge'] + r['n_ng'], f"Table 3 {r['symbol']} naive = ge + non-ge")
        ck += _eq(r['opp_naive'], r['opp_ge'] + r['opp_ng'], f"Table 3 {r['symbol']} opp_naive = opp_ng")
        f_direct = fisher_2x2(r['opp_ng'], r['n_ng'] - r['opp_ng'], r['opp_ge'], r['n_ge'] - r['opp_ge'])
        ck += _close(r['OR_mutual_report'], f_direct['OR_report'], f"Table 3 {r['symbol']} OR_mutual_report HA", rel=1e-11)
        ck += _close(r['lo_mutual_report'], f_direct['lo_report'], f"Table 3 {r['symbol']} lo_mutual_report", rel=1e-11)
        ck += _close(r['hi_mutual_report'], f_direct['hi_report'], f"Table 3 {r['symbol']} hi_mutual_report", rel=1e-11)
        ck += _eq(r['mutual_zero_cell_corrected'], True, f"Table 3 {r['symbol']} flagged zero-cell HA")

    # 9. Genuine candidates: 9 cross-biosample, 3 unidirectional
    gc = stats['genuine_candidates']
    ck += _eq((gc['n_cross_biosample'], gc['n_single_biosample_only']), (9, 5), 'candidate counts 9 + 5')
    exp_gc = {
        'ADH4': (70, 70, '54:16'), 'IGFBP3': (27, 27, '16:11'), 'MRI1': (15, 15, '15:0'),
        'HBZ': (11, 10, '0:10'), 'RWDD1': (57, 51, '51:0'), 'TK1': (296, 222, '138:84'),
        'CTSD': (15, 10, '4:6'), 'FGF2': (45, 10, '4:6'), 'CXCL16': (51, 7, '4:3'),
    }
    gc_map = _by_key(gc['cross_biosample'], 'symbol')
    for sym, (nn, oo, sp) in exp_gc.items():
        ck += _eq((gc_map[sym]['n_ge'], gc_map[sym]['opp_ge'], gc_map[sym]['polarity_split']),
                  (nn, oo, sp), f'candidate {sym}')

    # 10. FOLR3 mechanistic closure and zero-cell Fisher HA correction
    f = stats['folr3']
    ck += _eq((f['total_n'], f['total_opp']), (768, 24), 'FOLR3 total 24/768')
    ck += _eq((f['ge_n'], f['ge_opp']), (312, 0), 'FOLR3 ge 0/312')
    ck += _eq((f['ex_n'], f['ex_opp']), (256, 0), 'FOLR3 exon 0/256')
    ck += _eq((f['probe_n'], f['probe_opp']), (112, 0), 'FOLR3 probe 0/112')
    ck += _eq((f['tx_n'], f['tx_opp']), (88, 24), 'FOLR3 tx 24/88')
    ck += _eq((f['ng_n'], f['ng_opp']), (456, 24), 'FOLR3 non-ge 24/456')
    ck += _close(f['bh_q_in_249_family'], 4.051553245935916e-05, 'FOLR3 BH q in 249 family')
    fm = f['fisher_mutual']
    ck += _close(fm['P'], 4.884851431270253e-6, 'FOLR3 mutual Fisher P')
    ck += _eq(fm['zero_cell_corrected'], True, 'FOLR3 zero cell flagged')
    # Independent recomputation from stats_utils.fisher_2x2 directly
    direct = fisher_2x2(24, 432, 0, 312)
    ck += _close(fm['OR_report'], direct['OR_report'], 'FOLR3 OR_report matches direct fisher_2x2')
    ck += _close(fm['OR_report'], 35.40462427745664, 'FOLR3 HA OR_report')
    ck += _close(fm['lo_report'], 2.1449477297971953, 'FOLR3 HA OR lo')
    ck += _close(fm['hi_report'], 584.3906603478816, 'FOLR3 HA OR hi')
    ck += _eq(math.isnan(fm['OR']), True, 'uncorrected OR kept NaN for zero cell (not silently imputed)')
    ck += _eq((f['anchor_tx_total'], f['anchor_tx_concordant_n'], f['anchor_tx_reverse_n']), (11, 8, 3),
              'FOLR3 folate GWAS anchor tx 8 concordant + 3 reverse')
    ck += _close(f['short_isoform_prot_ratio'], 0.2868217054263566, 'FOLR3 74aa short isoform ratio vs 258aa longest PC')
    ck += _eq(f['short_isoform_prot_len'], 74, 'FOLR3 short isoform 74 aa')
    lc = _by_key(f['leafcutter_interval_summary'], 'interval_coord')
    ck += _eq((lc['11:72136120:72138833']['n_studies'], lc['11:72136120:72138833']['n_neg']), (2, 2), 'LC alt interval 2/2 neg')
    ck += _eq((lc['11:72136120:72138961']['n_studies'], lc['11:72136120:72138961']['n_pos'],
               lc['11:72136120:72138961']['n_biosamples']), (7, 7, 4), 'LC canon interval 7/7 pos in 4 biosamples')
    w = f['window']
    ck += _eq((w['lead_pos'], w['w_lo'], w['w_hi']), (72139110, 71889110, 72389110), 'FOLR3 window coordinates')
    ck += _eq((w['n_win_ge'], w['n_win_tx']), (1442, 1397), 'FOLR3 window variant counts')
    ck += _close(w['lead_ge_beta'], -1.2995, 'FOLR3 lead ge beta')
    ck += _close(w['lead_tx_beta'], 1.49866, 'FOLR3 lead tx beta')
    ck += _close(w['lead_ge_p'], 1.85953e-117, 'FOLR3 lead ge P')
    ck += _close(w['lead_tx_p'], 1.78652e-71, 'FOLR3 lead tx P')
    ck += _eq((w['n_shared'], w['n_shared_opp']), (4098, 3097), 'FOLR3 shared variants 3097/4098')
    ck += _close(w['pct_shared_opp'], 100.0 * 3097 / 4098, 'FOLR3 shared pct = 75.57345% (not 75.58%)', rel=1e-11)
    ck += _eq((w['n_sig_both'], w['n_sig_both_opp']), (111, 111), 'FOLR3 111/111 significant variants opposite')
    ck += _eq((f['extra_5p_exon3_nt'], f['extra_5p_mod3'], f['ptc_to_last_junction_nt']), (128, 2, 102), 'FOLR3 exon3 shift 128nt mod3=2, PTC 102nt')
    ck += _eq((f['cds_annotation']['protein_len_aa_canonical'], f['cds_annotation']['protein_len_aa_nmd']), (245, 172), 'FOLR3 protein lengths 245/172 aa')

    # 11. Optional cross-check of tabulated CSV outputs vs stats dictionary
    if tables_dir is not None:
        tdir = Path(tables_dir)
        gdf = pd.read_csv(tdir / 'esm_table_s8_gene249_purification.csv')
        ck += _eq(len(gdf), 249, 'CSV Table S8 has 249 rows')
        # Recompute BH mask AFTER sorting to guard against the historical index-alignment bug
        g_sorted = gdf.sort_values('geneId').reset_index(drop=True)
        from statsmodels.stats.multitest import multipletests
        pvals = g_sorted['P_mutual'].astype(float).values
        mask = np.isfinite(pvals)
        qvals = np.full(len(g_sorted), np.nan)
        qvals[mask] = multipletests(pvals[mask], method='fdr_bh')[1]
        ck += _eq(int(np.sum(qvals < 0.05)), 26, 'statsmodels BH q<0.05 recount on Table S8 = 26')
        sig_rows = g_sorted.loc[qvals < 0.05]
        ck += _eq(sorted(sig_rows.loc[sig_rows['opp_ge'] / sig_rows['n_ge'] >
                                      sig_rows['opp_ng'] / sig_rows['n_ng'], 'symbol'].tolist()),
                  ['RWDD1', 'TK1'], 'statsmodels recount confirms RWDD1 and TK1 are the 2 ge-higher genes')
        t3df = pd.read_csv(tdir / 'main_table3_hotspot_purification.csv')
        ck += _eq(len(t3df), 9, 'CSV Table 3 has 9 study-signal validated genes')
        ck += _eq(sorted(t3df['symbol'].tolist()),
                  ['CTSH', 'IDUA', 'LSP1', 'M6PR', 'NQO2', 'PRKAB1', 'RPA2', 'TIMM10', 'USP28'],
                  'CSV Table 3 symbol set matches study-signal BH q<0.05 set')
        ck += _eq(int((t3df['q_sig'] < 0.05).all()), 1, 'All 9 Table 3 rows pass study-signal BH q<0.05')
        s10a = pd.read_csv(tdir / 'esm_table_s10a_study_signal_gene_tests.csv')
        ck += _eq(len(s10a), 249, 'CSV Table S10a has 249 gene rows')
        ck += _eq(int(s10a['P_sig'].notna().sum()), 141, 'CSV Table S10a has 141 study-signal testable genes')
        enstdf = pd.read_csv(tdir / 'esm_table_s5_enst_entities.csv')
        ck += _eq(len(enstdf), 162, 'CSV Table S5 has 162 ENST entities')
        s9d = pd.read_csv(tdir / 'esm_table_s9_candidate_biosample_details.csv')
        ck += _eq(int(s9d['symbol'].nunique()), 14, 'Table S9 per-biosample detail covers all 14 opp_ge>=5 candidate genes')
        ck += _eq(len(s9d[s9d['symbol'] == 'LSP1']), 15, 'LSP1 has 15 biosample detail rows in Table S9')
        ck += _eq(len(s9d[s9d['symbol'] == 'NHERF2']), 1, 'NHERF2 has only 1 biosample row in Table S9 (measured in one biosample only)')
        ck += _eq(sorted(s9d['candidate_group'].unique().tolist()), ['cross_biosample', 'single_biosample_reverse_restricted'], 'Table S9 candidate_group labels exact')

    # 12. Design diagnostics, cluster-robust sensitivity and study-signal per-gene ground truth
    sn = stats['sensitivity']
    dsn = sn['design']
    ck += _eq((dsn['n_signals'], dsn['n_unique_study_ids'], dsn['n_unique_qtl_lead_cs']),
              (4464, 4464, 4464), 'studyId, leadLocusId and (studyId,leadLocusId) 1:1 over 4,464 signals')
    ck += _eq(dsn['n_gwas_lead_cs_anchors'], 3901, '3,901 distinct GWAS lead credible sets (leftLocusId)')
    ck += _eq((dsn['signals_with_one_pqtl_study'], dsn['signals_with_two_pqtl_studies']),
              (4414, 50), '4,414 signals in 1 pQTL study and 50 in 2')
    ck += _eq(dsn['signals_other_pqtl_counts'], 0, 'No signal spans >2 pQTL studies')
    ck += _close(dsn['pct_signals_one_pqtl_study'], 100.0 * 4414 / 4464, 'pct signals with single pQTL study = 98.8799%')
    ck += _eq((dsn['enst_with_one_pqtl_study'], dsn['enst_with_two_pqtl_studies']), (155, 7),
              '155/162 ENSTs tested in 1 pQTL study and 7 in 2')
    ck += _eq((dsn['signals_with_multiple_qtl_r_values'], dsn['signals_with_multiple_pqtl_r_values']),
              (2208, 2208), 'qtl_r and pqtl_r vary across anchors in 2,208 signals while is_opp is invariant')
    ck += _eq(dsn['pair_count_equals_distinct_left_cs_for_all_signals'], True, 'pairs per signal equal distinct GWAS anchors')
    ck += _eq(dsn['n_pqtl_projects'], 2, 'Paired data derive from exactly 2 pQTL projects')
    ppj = {r['pqtl_projectId']: (r['n_pqtl_studies'], r['n_pairs']) for r in dsn['pqtl_project_summary']}
    ck += _eq(ppj, {'UKB_PPP_EUR': (175, 48155), 'Sun_2018': (85, 20185)},
              'UKB-PPP (175 studies, 48,155 pairs) and Sun 2018 (85 studies, 20,185 pairs) only')
    ck += _eq(dsn['n_distinct_pqtl_studies_total'], 260, '260 distinct pQTL studies in paired dataset')

    pc_rows = {r['cluster_col']: r for r in sn['primary_cluster']}
    ck += _eq(set(pc_rows.keys()), {'projectId', 'biosampleId', 'geneId'}, '3 cluster specifications reported')
    ck += _eq((pc_rows['projectId']['n_clusters'], pc_rows['biosampleId']['n_clusters'], pc_rows['geneId']['n_clusters']),
              (42, 77, 249), 'cluster counts 42 projects, 77 biosamples, 249 genes')
    for ck_key in ('projectId', 'biosampleId', 'geneId'):
        ck += _close(pc_rows[ck_key]['OR'], 13.956842634001033, f'cluster OR invariant ({ck_key})')
        ck += _close(pc_rows[ck_key]['n'], 4464, f'cluster n = 4,464 ({ck_key})')
    ck += _close(pc_rows['geneId']['ci_lo'], 6.633064214538057, 'gene-cluster 95% CI lower = 6.633')
    ck += _close(pc_rows['geneId']['ci_hi'], 29.36703912549636, 'gene-cluster 95% CI upper = 29.367')
    ck += _close(pc_rows['geneId']['P'], 3.78461986364812e-12, 'gene-cluster P = 3.78e-12', rel=1e-4)
    ck += _close(pc_rows['projectId']['P'], 5.5723707492191436e-120, 'project-cluster P = 5.57e-120', rel=1e-4)
    ck += _close(pc_rows['biosampleId']['P'], 6.134846580561842e-54, 'biosample-cluster P = 6.13e-54', rel=1e-4)

    gfam = sn['study_signal_gene_family']
    ck += _eq(gfam['m_family'], 141, 'per-gene study-signal family size m=141')
    ck += _eq(gfam['m_family_pair_descriptive'], 141, 'per-gene pair-level descriptive family size m=141')
    ck += _eq((gfam['n_sig_q05'], gfam['n_sig_ge_zero'], gfam['n_sig_non_ge_higher'], gfam['n_sig_ge_higher']),
              (9, 8, 9, 0), '9 significant at study-signal level: 8 with zero pure-ge reversal, 0 with pure-ge higher')
    ck += _eq(gfam['all_sig_also_sig_pair_descriptive'], True, 'all 9 study-signal significant genes also pass pair-level BH q<0.05')
    ck += _eq(gfam['sig_symbols_by_q'],
              ['NQO2', 'RPA2', 'PRKAB1', 'M6PR', 'CTSH', 'IDUA', 'LSP1', 'TIMM10', 'USP28'],
              'ordered symbols of 9 study-signal validated genes')
    ck += _eq(set(gfam['pair_top10_symbols']) - set(gfam['sig_symbols_by_q']),
              {'CD33', 'TNFSF13', 'MGMT', 'NFU1', 'PDCD5'},
              '5 pair-count-ranked hotspots (CD33, TNFSF13, MGMT, NFU1, PDCD5) do not survive study-signal adjustment')
    by_sym = {r['symbol']: r for r in gfam['sig_rows']}
    ck += _eq((by_sym['LSP1']['opp_ge_sig'], by_sym['LSP1']['n_ge_sig'], by_sym['LSP1']['opp_ng_sig'], by_sym['LSP1']['n_ng_sig']),
              (1, 48, 5, 7), 'LSP1 signal counts 1/48 vs 5/7')
    ck += _close(by_sym['LSP1']['q_sig'], 0.0007052510937083634, 'LSP1 study-signal BH q = 7.05e-4', rel=1e-4)
    ck += _eq((by_sym['NQO2']['opp_ng_sig'], by_sym['NQO2']['n_ng_sig']), (72, 105), 'NQO2 non-ge signals 72/105')
    ck += _close(by_sym['NQO2']['q_sig'], 3.394178237298889e-22, 'NQO2 study-signal BH q = 3.39e-22', rel=1e-4)
    ck += _close(by_sym['USP28']['q_sig'], 0.012173012173012174, 'USP28 study-signal BH q = 0.01217', rel=1e-4)
    lsp = gfam['lsp1_detail']
    ck += _eq((lsp['opp_ge_pair'], lsp['n_ge_pair'], lsp['opp_ge_sig'], lsp['n_biosamples_opp'], lsp['n_biosamples_tested']),
              (40, 1916, 1, 1, 15), 'LSP1 40 pair-level pure-ge reverse pairs all belong to 1 signal in 1 of 15 tested biosamples')
    for sym_nm, key_l in (('RWDD1', 'rwdd1'), ('TK1', 'tk1'), ('FOLR3', 'folr3')):
        ck += _eq(gfam[key_l]['q_sig'] < 0.05, False, f'{sym_nm} is not significant in study-signal family m=141')
    ck += _close(gfam['rwdd1']['q_sig'], 0.23001038816256206, 'RWDD1 study-signal q', rel=1e-4)
    ck += _eq((gfam['tk1']['opp_ge_sig'], gfam['tk1']['n_ge_sig'], gfam['tk1']['opp_ng_sig'], gfam['tk1']['n_ng_sig']),
              (6, 8, 3, 5), 'TK1 study-signal counts 6/8 vs 3/5')

    tfc = sn['translation_fate_cluster']
    ck += _eq((tfc['n_enst_sig_q05'], tfc['n_signal_sig_q05']), (3, 2),
              'cluster-robust BH q<0.05: 3/3 at ENST entity level, 2/3 in tx-signal sensitivity')
    for idx, q_exp in enumerate((0.0218482614476717, 0.03640221600605273, 0.03640221600605273)):
        ck += _close(tfc['enst_tests'][idx]['q_cluster_BH'], q_exp, f'ENST entity cluster BH q[{idx}]', rel=1e-4)
        ck += _eq(tfc['enst_tests'][idx]['q_cluster_BH'] < 0.05, True, f'ENST entity cluster BH q[{idx}] < 0.05')
    ck += _close(tfc['enst_tests'][0]['ci_lo_cluster'], 1.366672866615896, 'ENST non-PC cluster CI lower 1.3667', rel=1e-8)
    ck += _close(tfc['enst_tests'][0]['ci_hi_cluster'], 7.422103179389844, 'ENST non-PC cluster CI upper 7.4221', rel=1e-8)
    ck += _close(tfc['enst_tests'][1]['ci_lo_cluster'], 1.1670150372786154, 'ENST non-canonical cluster CI lower 1.1670', rel=1e-8)
    ck += _close(tfc['enst_tests'][1]['ci_hi_cluster'], 9.590335821030283, 'ENST non-canonical cluster CI upper 9.5903', rel=1e-8)
    ck += _close(tfc['enst_tests'][2]['ci_lo_cluster'], 1.0565614667929133, 'ENST truncated cluster CI lower 1.0566', rel=1e-8)
    ck += _close(tfc['enst_tests'][2]['ci_hi_cluster'], 5.3841348538721165, 'ENST truncated cluster CI upper 5.3841', rel=1e-8)
    sig_tr = tfc['signal_tests'][2]
    ck += _close(sig_tr['OR_cluster'], 8.405502166949296, 'tx-signal truncated cluster OR = 8.4055', rel=1e-6)
    ck += _close(sig_tr['q_cluster_BH'], 0.029120385925754194, 'tx-signal truncated cluster BH q = 0.0291', rel=1e-3)
    ck += _close(tfc['signal_tests'][0]['q_cluster_BH'], 0.040831, 'tx-signal non-PC cluster BH q = 0.0408', rel=1e-4)
    ck += _eq(tfc['signal_tests'][1]['q_cluster_BH'] < 0.05, False, 'tx-signal non-canonical cluster BH q = 0.1305 (not <0.05)')
    ck += _close(tfc['mean_signals_per_enst'], 1031.0 / 162.0, 'mean 6.364 tx signals per ENST (1031/162)')

    fssc = f['study_signal_contrast']
    ck += _eq((fssc['ge_opp'], fssc['ge_n'], fssc['ng_opp'], fssc['ng_n']), (0, 39, 3, 57), 'FOLR3 study-signal 3/57 vs 0/39')
    ck += _close(fssc['P'], 0.26875, 'FOLR3 study-signal Fisher P = 0.26875')
    ck += _close(fssc['q_BH_m141'], 1.0, 'FOLR3 study-signal BH q = 1.0')
    am = f['anchor_study_metadata']
    ck += _eq((am['accession_id'], am['disease_trait'], am['discovery_sample_size'], am['pubmed_id']),
              ('GCST90727316', 'Serum folate levels', 19380, '41896352'),
              'FOLR3 anchor GCST90727316 verified via GWAS Catalog v2 as serum folate levels (19,380 South Asian)')

    # --- Cross-study polarity purity (Poisson-binomial) and dual-polarity permutation (Table S11) ---
    cs = stats['cross_study_polarity']
    s_c = cs['summary']
    ck += _eq(cs['null_model']['mc_replicates'], 20000, 'CS MC replicates')
    ck += _eq(cs['null_model']['seed'], 20261229, 'CS seed')
    ck += _eq(cs['null_model']['bh_family_m'], 7, 'CS BH family m = 7')
    ck += _eq(s_c['n_enst_total'], 162, 'CS summary n_enst_total')
    ck += _eq(s_c['n_exon_intervals_total'], 419, 'CS summary n_exon_intervals_total')
    ck += _eq(s_c['enst_total_study_units'], 1031, 'CS summary enst_total_study_units')
    ck += _eq(s_c['exon_total_study_units'], 1440, 'CS summary exon_total_study_units')
    ck += _eq(s_c['n_tx_study_units_opp'], 672, 'CS summary n_tx_study_units_opp')
    ck += _eq(s_c['n_ex_study_units_opp'], 313, 'CS summary n_ex_study_units_opp')
    ck += _eq(s_c['enst_study_count_max'], 107, 'CS summary enst_study_count_max')
    ck += _eq(s_c['enst_single_study_n'], 81, 'CS summary enst_single_study_n')
    ck += _eq(s_c['enst_ge2_study_n'], 81, 'CS summary enst_ge2_study_n')
    ck += _eq(s_c['exon_study_count_max'], 92, 'CS summary exon_study_count_max')
    ck += _eq(s_c['exon_single_study_n'], 247, 'CS summary exon_single_study_n')
    ck += _eq(s_c['exon_ge2_study_n'], 172, 'CS summary exon_ge2_study_n')
    ck += _eq(s_c['enst_ge2_study_pure_con_n'], 36, 'CS summary enst_ge2_study_pure_con_n')
    ck += _eq(s_c['enst_ge2_study_pure_opp_n'], 45, 'CS summary enst_ge2_study_pure_opp_n')
    ck += _eq(s_c['enst_k_ge2_spanning_ge2_biosamples_n'], 74, 'CS summary enst_k_ge2_spanning_ge2_biosamples_n')
    ck += _eq(s_c['enst_k_ge2_spanning_ge2_projects_n'], 63, 'CS summary enst_k_ge2_spanning_ge2_projects_n')
    ck += _eq(s_c['enst_within_project_mixed_units'], 0, 'CS summary enst_within_project_mixed_units')
    ck += _eq(s_c['enst_within_biosample_mixed_units'], 0, 'CS summary enst_within_biosample_mixed_units')
    ck += _eq(s_c['n_tx_project_units'], 377, 'CS summary n_tx_project_units')
    ck += _eq(s_c['n_tx_biosample_units'], 824, 'CS summary n_tx_biosample_units')
    ck += _eq(s_c['exon_mixed_intervals_all_419'], 6, 'CS summary exon_mixed_intervals_all_419')
    ck += _eq(s_c['exon_mixed_intervals_in_k_ge2'], 6, 'CS summary exon_mixed_intervals_in_k_ge2')
    ck += _close(s_c['p_pool_tx_study_opp_rate'], 0.6517943743937924, 'CS summary p_pool_tx_study_opp_rate', rel=1e-11, abs_tol=0.0)
    ck += _close(s_c['p_pool_ex_study_opp_rate'], 0.21736111111111112, 'CS summary p_pool_ex_study_opp_rate', rel=1e-11, abs_tol=0.0)
    ck += _close(s_c['p_pool_tx_project_opp_rate'], 0.5862068965517241, 'CS summary p_pool_tx_project_opp_rate', rel=1e-11, abs_tol=0.0)
    ck += _close(s_c['enst_study_count_median'], 1.5, 'CS summary enst_study_count_median', rel=1e-11, abs_tol=0.0)
    ck += _close(s_c['enst_study_count_q1'], 1.0, 'CS summary enst_study_count_q1', rel=1e-11, abs_tol=0.0)
    ck += _close(s_c['enst_study_count_q3'], 4.0, 'CS summary enst_study_count_q3', rel=1e-11, abs_tol=0.0)
    ck += _close(s_c['exon_study_count_median'], 1.0, 'CS summary exon_study_count_median', rel=1e-11, abs_tol=0.0)
    ck += _close(s_c['enst_study_count_q1'], 1.0, 'CS summary enst_study_count_q1', rel=1e-11, abs_tol=0.0)
    ck += _close(s_c['exon_study_count_q1'], 1.0, 'CS summary exon_study_count_q1', rel=1e-11, abs_tol=0.0)
    ck += _close(s_c['exon_study_count_q3'], 2.0, 'CS summary exon_study_count_q3', rel=1e-11, abs_tol=0.0)
    layer_by_key = {L['key']: L for L in cs['layers']}
    ck += _eq(len(layer_by_key), 9, 'CS layer count')
    bh_layers = [L for L in cs['layers'] if L['in_bh_family']]
    ck += _eq(len(bh_layers), 7, 'CS primary BH family has exactly 7 layers')
    ck += _eq(sum(1 for L in cs['layers'] if not L['in_bh_family']), 2, 'CS context strata count = 2')
    lk = layer_by_key['enst_k_ge2_study']
    ck += _eq((lk['n_entities'], lk['n_pure'], lk['n_mixed']), (81, 81, 0), 'CS layer enst_k_ge2_study (n, pure, mixed)')
    ck += _eq(lk['in_bh_family'], True, 'CS layer enst_k_ge2_study in_bh_family')
    ck += _close(lk['P_exact'], 4.079818804385647e-174, 'CS layer enst_k_ge2_study exact P', rel=1e-9, abs_tol=0.0)
    ck += _close(lk['log10_P_exact'], -173.38935912465593, 'CS layer enst_k_ge2_study log10(P)', rel=1e-9, abs_tol=1e-9)
    ck += _close(lk['expected_pure_count'], 16.77623133756981, 'CS layer enst_k_ge2_study expected pure count', rel=1e-11, abs_tol=0.0)
    ck += _eq((lk['null_pure_count_pi2_5'], lk['null_pure_count_pi97_5']), (11, 23), 'CS layer enst_k_ge2_study MC 95% PI')
    ck += _eq(lk['n_mc_pure_ge_obs'], 0, 'CS layer enst_k_ge2_study MC exceedance count')
    ck += _close(lk['q_BH_m7'], 2.8558731630699532e-173, 'CS layer enst_k_ge2_study BH q', rel=1e-9, abs_tol=0.0)
    ck += _eq(lk['pure_ci_lo_pct'] <= lk['pure_pct'] <= lk['pure_ci_hi_pct'], True, 'CS layer enst_k_ge2_study Wilson CI ordering')
    lk = layer_by_key['enst_k_eq2_study']
    ck += _eq((lk['n_entities'], lk['n_pure'], lk['n_mixed']), (18, 18, 0), 'CS layer enst_k_eq2_study (n, pure, mixed)')
    ck += _eq(lk['in_bh_family'], True, 'CS layer enst_k_eq2_study in_bh_family')
    ck += _close(lk['P_exact'], 1.864905121264323e-05, 'CS layer enst_k_eq2_study exact P', rel=1e-9, abs_tol=0.0)
    ck += _close(lk['log10_P_exact'], -4.729343258418036, 'CS layer enst_k_eq2_study log10(P)', rel=1e-9, abs_tol=1e-9)
    ck += _close(lk['expected_pure_count'], 9.8294951555137, 'CS layer enst_k_eq2_study expected pure count', rel=1e-11, abs_tol=0.0)
    ck += _eq((lk['null_pure_count_pi2_5'], lk['null_pure_count_pi97_5']), (6, 14), 'CS layer enst_k_eq2_study MC 95% PI')
    ck += _eq(lk['n_mc_pure_ge_obs'], 0, 'CS layer enst_k_eq2_study MC exceedance count')
    ck += _close(lk['q_BH_m7'], 1.864905121264323e-05, 'CS layer enst_k_eq2_study BH q', rel=1e-9, abs_tol=0.0)
    ck += _eq(lk['pure_ci_lo_pct'] <= lk['pure_pct'] <= lk['pure_ci_hi_pct'], True, 'CS layer enst_k_eq2_study Wilson CI ordering')
    lk = layer_by_key['enst_k_ge3_study']
    ck += _eq((lk['n_entities'], lk['n_pure'], lk['n_mixed']), (63, 63, 0), 'CS layer enst_k_ge3_study (n, pure, mixed)')
    ck += _eq(lk['in_bh_family'], True, 'CS layer enst_k_ge3_study in_bh_family')
    ck += _close(lk['P_exact'], 2.1876816991203392e-169, 'CS layer enst_k_ge3_study exact P', rel=1e-9, abs_tol=0.0)
    ck += _close(lk['log10_P_exact'], -168.66001586623787, 'CS layer enst_k_ge3_study log10(P)', rel=1e-9, abs_tol=1e-9)
    ck += _close(lk['expected_pure_count'], 6.946736182056113, 'CS layer enst_k_ge3_study expected pure count', rel=1e-11, abs_tol=0.0)
    ck += _eq((lk['null_pure_count_pi2_5'], lk['null_pure_count_pi97_5']), (3, 12), 'CS layer enst_k_ge3_study MC 95% PI')
    ck += _eq(lk['n_mc_pure_ge_obs'], 0, 'CS layer enst_k_ge3_study MC exceedance count')
    ck += _close(lk['q_BH_m7'], 7.656885946921187e-169, 'CS layer enst_k_ge3_study BH q', rel=1e-9, abs_tol=0.0)
    ck += _eq(lk['pure_ci_lo_pct'] <= lk['pure_pct'] <= lk['pure_ci_hi_pct'], True, 'CS layer enst_k_ge3_study Wilson CI ordering')
    lk = layer_by_key['enst_k_ge2_project']
    ck += _eq((lk['n_entities'], lk['n_pure'], lk['n_mixed']), (63, 63, 0), 'CS layer enst_k_ge2_project (n, pure, mixed)')
    ck += _eq(lk['in_bh_family'], True, 'CS layer enst_k_ge2_project in_bh_family')
    ck += _close(lk['P_exact'], 7.027416458745097e-58, 'CS layer enst_k_ge2_project exact P', rel=1e-9, abs_tol=0.0)
    ck += _close(lk['log10_P_exact'], -57.153204308541106, 'CS layer enst_k_ge2_project log10(P)', rel=1e-9, abs_tol=1e-9)
    ck += _close(lk['expected_pure_count'], 17.790967412400065, 'CS layer enst_k_ge2_project expected pure count', rel=1e-11, abs_tol=0.0)
    ck += _eq((lk['null_pure_count_pi2_5'], lk['null_pure_count_pi97_5']), (12, 24), 'CS layer enst_k_ge2_project MC 95% PI')
    ck += _eq(lk['n_mc_pure_ge_obs'], 0, 'CS layer enst_k_ge2_project MC exceedance count')
    ck += _close(lk['q_BH_m7'], 9.838383042243135e-58, 'CS layer enst_k_ge2_project BH q', rel=1e-9, abs_tol=0.0)
    ck += _eq(lk['pure_ci_lo_pct'] <= lk['pure_pct'] <= lk['pure_ci_hi_pct'], True, 'CS layer enst_k_ge2_project Wilson CI ordering')
    lk = layer_by_key['exon_k_ge2_study']
    ck += _eq((lk['n_entities'], lk['n_pure'], lk['n_mixed']), (172, 166, 6), 'CS layer exon_k_ge2_study (n, pure, mixed)')
    ck += _eq(lk['in_bh_family'], True, 'CS layer exon_k_ge2_study in_bh_family')
    ck += _close(lk['P_exact'], 1.3718880134698923e-87, 'CS layer exon_k_ge2_study exact P', rel=1e-9, abs_tol=0.0)
    ck += _close(lk['log10_P_exact'], -86.86268133842303, 'CS layer exon_k_ge2_study log10(P)', rel=1e-9, abs_tol=1e-9)
    ck += _close(lk['expected_pure_count'], 73.79174442063734, 'CS layer exon_k_ge2_study expected pure count', rel=1e-11, abs_tol=0.0)
    ck += _eq((lk['null_pure_count_pi2_5'], lk['null_pure_count_pi97_5']), (63, 85), 'CS layer exon_k_ge2_study MC 95% PI')
    ck += _eq(lk['n_mc_pure_ge_obs'], 0, 'CS layer exon_k_ge2_study MC exceedance count')
    ck += _close(lk['q_BH_m7'], 2.4008040235723116e-87, 'CS layer exon_k_ge2_study BH q', rel=1e-9, abs_tol=0.0)
    ck += _eq(lk['pure_ci_lo_pct'] <= lk['pure_pct'] <= lk['pure_ci_hi_pct'], True, 'CS layer exon_k_ge2_study Wilson CI ordering')
    lk = layer_by_key['exon_k_eq2_study']
    ck += _eq((lk['n_entities'], lk['n_pure'], lk['n_mixed']), (69, 64, 5), 'CS layer exon_k_eq2_study (n, pure, mixed)')
    ck += _eq(lk['in_bh_family'], True, 'CS layer exon_k_eq2_study in_bh_family')
    ck += _close(lk['P_exact'], 1.6528590635178987e-07, 'CS layer exon_k_eq2_study exact P', rel=1e-9, abs_tol=0.0)
    ck += _close(lk['log10_P_exact'], -6.781764176401903, 'CS layer exon_k_eq2_study log10(P)', rel=1e-9, abs_tol=1e-9)
    ck += _close(lk['expected_pure_count'], 45.52409432870369, 'CS layer exon_k_eq2_study expected pure count', rel=1e-11, abs_tol=0.0)
    ck += _eq((lk['null_pure_count_pi2_5'], lk['null_pure_count_pi97_5']), (38, 53), 'CS layer exon_k_eq2_study MC 95% PI')
    ck += _eq(lk['n_mc_pure_ge_obs'], 0, 'CS layer exon_k_eq2_study MC exceedance count')
    ck += _close(lk['q_BH_m7'], 1.928335574104215e-07, 'CS layer exon_k_eq2_study BH q', rel=1e-9, abs_tol=0.0)
    ck += _eq(lk['pure_ci_lo_pct'] <= lk['pure_pct'] <= lk['pure_ci_hi_pct'], True, 'CS layer exon_k_eq2_study Wilson CI ordering')
    lk = layer_by_key['exon_k_ge3_study']
    ck += _eq((lk['n_entities'], lk['n_pure'], lk['n_mixed']), (103, 102, 1), 'CS layer exon_k_ge3_study (n, pure, mixed)')
    ck += _eq(lk['in_bh_family'], True, 'CS layer exon_k_ge3_study in_bh_family')
    ck += _close(lk['P_exact'], 7.2962430908791e-103, 'CS layer exon_k_ge3_study exact P', rel=1e-9, abs_tol=0.0)
    ck += _close(lk['log10_P_exact'], -102.13690070493338, 'CS layer exon_k_ge3_study log10(P)', rel=1e-9, abs_tol=1e-9)
    ck += _close(lk['expected_pure_count'], 28.267650091933653, 'CS layer exon_k_ge3_study expected pure count', rel=1e-11, abs_tol=0.0)
    ck += _eq((lk['null_pure_count_pi2_5'], lk['null_pure_count_pi97_5']), (20, 36), 'CS layer exon_k_ge3_study MC 95% PI')
    ck += _eq(lk['n_mc_pure_ge_obs'], 0, 'CS layer exon_k_ge3_study MC exceedance count')
    ck += _close(lk['q_BH_m7'], 1.7024567212051233e-102, 'CS layer exon_k_ge3_study BH q', rel=1e-9, abs_tol=0.0)
    ck += _eq(lk['pure_ci_lo_pct'] <= lk['pure_pct'] <= lk['pure_ci_hi_pct'], True, 'CS layer exon_k_ge3_study Wilson CI ordering')
    lk = layer_by_key['enst_ge2_biosamples_context']
    ck += _eq((lk['n_entities'], lk['n_pure'], lk['n_mixed']), (74, 74, 0), 'CS layer enst_ge2_biosamples_context (n, pure, mixed)')
    ck += _eq(lk['in_bh_family'], False, 'CS layer enst_ge2_biosamples_context in_bh_family')
    ck += _close(lk['P_exact'], 1.8065671232875644e-170, 'CS layer enst_ge2_biosamples_context exact P', rel=1e-9, abs_tol=0.0)
    ck += _close(lk['log10_P_exact'], -169.74314589751592, 'CS layer enst_ge2_biosamples_context log10(P)', rel=1e-9, abs_tol=1e-9)
    ck += _close(lk['expected_pure_count'], 14.46025675450693, 'CS layer enst_ge2_biosamples_context expected pure count', rel=1e-11, abs_tol=0.0)
    ck += _eq((lk['null_pure_count_pi2_5'], lk['null_pure_count_pi97_5']), (9, 20), 'CS layer enst_ge2_biosamples_context MC 95% PI')
    ck += _eq(lk['n_mc_pure_ge_obs'], 0, 'CS layer enst_ge2_biosamples_context MC exceedance count')
    ck += _eq(lk['q_BH_m7'] is None, True, 'CS context layer enst_ge2_biosamples_context outside BH family (q is None)')
    ck += _eq(lk['pure_ci_lo_pct'] <= lk['pure_pct'] <= lk['pure_ci_hi_pct'], True, 'CS layer enst_ge2_biosamples_context Wilson CI ordering')
    lk = layer_by_key['exon_ge2_biosamples_context']
    ck += _eq((lk['n_entities'], lk['n_pure'], lk['n_mixed']), (142, 136, 6), 'CS layer exon_ge2_biosamples_context (n, pure, mixed)')
    ck += _eq(lk['in_bh_family'], False, 'CS layer exon_ge2_biosamples_context in_bh_family')
    ck += _close(lk['P_exact'], 1.8855036307295795e-80, 'CS layer exon_ge2_biosamples_context exact P', rel=1e-9, abs_tol=0.0)
    ck += _close(lk['log10_P_exact'], -79.72457262697922, 'CS layer exon_ge2_biosamples_context log10(P)', rel=1e-9, abs_tol=1e-9)
    ck += _close(lk['expected_pure_count'], 56.03300313467992, 'CS layer exon_ge2_biosamples_context expected pure count', rel=1e-11, abs_tol=0.0)
    ck += _eq((lk['null_pure_count_pi2_5'], lk['null_pure_count_pi97_5']), (46, 66), 'CS layer exon_ge2_biosamples_context MC 95% PI')
    ck += _eq(lk['n_mc_pure_ge_obs'], 0, 'CS layer exon_ge2_biosamples_context MC exceedance count')
    ck += _eq(lk['q_BH_m7'] is None, True, 'CS context layer exon_ge2_biosamples_context outside BH family (q is None)')
    ck += _eq(lk['pure_ci_lo_pct'] <= lk['pure_pct'] <= lk['pure_ci_hi_pct'], True, 'CS layer exon_ge2_biosamples_context Wilson CI ordering')
    dp_cs = cs['dual_polarity']
    ck += _eq(dp_cs['n_genes_total'], 94, 'CS dual n_genes_total')
    ck += _eq(dp_cs['n_genes_ge2_enst'], 42, 'CS dual n_genes_ge2_enst')
    ck += _eq(dp_cs['n_genes_single_enst'], 52, 'CS dual n_genes_single_enst')
    ck += _eq(dp_cs['n_label_concordant'], 64, 'CS dual n_label_concordant')
    ck += _eq(dp_cs['n_label_opposite'], 98, 'CS dual n_label_opposite')
    ck += _eq(dp_cs['n_label_mixed'], 0, 'CS dual n_label_mixed')
    ck += _eq(dp_cs['n_perm'], 20000, 'CS dual n_perm')
    ck += _eq(dp_cs['seed'], 20261229, 'CS dual seed')
    ck += _eq(dp_cs['obs_dual_ge2'], 34, 'CS dual obs_dual_ge2')
    ck += _eq(dp_cs['obs_dual_all'], 34, 'CS dual obs_dual_all')
    ck += _eq(dp_cs['n_perm_dual_ge_obs'], 32, 'CS dual n_perm_dual_ge_obs')
    ck += _eq(dp_cs['enst_per_gene_distribution'], {"1": 52, "2": 26, "3": 10, "4": 2, "5": 4}, 'CS ENST-per-gene distribution')
    ck += _close(dp_cs['obs_dual_pct_ge2'], 80.95238095238095, 'CS dual obs_dual_pct_ge2', rel=1e-11, abs_tol=0.0)
    ck += _close(dp_cs['obs_dual_ci_lo_pct_ge2'], 66.6992259899613, 'CS dual obs_dual_ci_lo_pct_ge2', rel=1e-11, abs_tol=0.0)
    ck += _close(dp_cs['obs_dual_ci_hi_pct_ge2'], 90.01799171835226, 'CS dual obs_dual_ci_hi_pct_ge2', rel=1e-11, abs_tol=0.0)
    ck += _close(dp_cs['obs_dual_pct_all'], 36.170212765957444, 'CS dual obs_dual_pct_all', rel=1e-11, abs_tol=0.0)
    ck += _close(dp_cs['obs_dual_ci_lo_pct_all'], 27.176918645474224, 'CS dual obs_dual_ci_lo_pct_all', rel=1e-11, abs_tol=0.0)
    ck += _close(dp_cs['obs_dual_ci_hi_pct_all'], 46.249479209398295, 'CS dual obs_dual_ci_hi_pct_all', rel=1e-11, abs_tol=0.0)
    ck += _close(dp_cs['null_expected_dual_count'], 25.04475, 'CS dual null_expected_dual_count', rel=1e-11, abs_tol=0.0)
    ck += _close(dp_cs['null_dual_count_sd'], 2.937274045171955, 'CS dual null_dual_count_sd', rel=1e-11, abs_tol=0.0)
    ck += _close(dp_cs['excess_dual_pp_ge2_over_null'], 21.32202380952381, 'CS dual excess_dual_pp_ge2_over_null', rel=1e-11, abs_tol=0.0)
    ck += _close(dp_cs['fold_enrichment_dual_count'], 1.357569949789876, 'CS dual fold_enrichment_dual_count', rel=1e-11, abs_tol=0.0)
    ck += _close(dp_cs['P_perm_phispson_smyth'], 0.0016499175041247937, 'CS dual P_perm_phispson_smyth', rel=1e-11, abs_tol=0.0)
    ck += _close(dp_cs['P_perm_mc_ci_lo'], 0.00109464826191461, 'CS dual P_perm_mc_ci_lo', rel=1e-11, abs_tol=0.0)
    ck += _close(dp_cs['P_perm_mc_ci_hi'], 0.002257978548854005, 'CS dual P_perm_mc_ci_hi', rel=1e-11, abs_tol=0.0)
    ck += _eq((dp_cs['null_dual_count_pi2_5'], dp_cs['null_dual_count_pi97_5']), (19, 31), 'CS dual null 95% PI')
    if tables_dir is not None:
        tdir_cs = Path(tables_dir)
        t11a = pd.read_csv(tdir_cs / 'esm_table_s11a_cross_study_tests.csv')
        ck += _eq(len(t11a), 9, 'CSV S11a row count')
        t11b = pd.read_csv(tdir_cs / 'esm_table_s11b_dual_enrichment_summary.csv')
        ck += _eq(len(t11b), 15, 'CSV S11b row count')
        t11c = pd.read_csv(tdir_cs / 'esm_table_s11c_dual_gene_status_94.csv')
        ck += _eq((len(t11c), int(t11c['in_ge2_enst_denominator'].sum()), int(t11c['is_dual_polarity'].sum())), (94, 42, 34), 'CSV S11c 94/42/34 integrity')
        t11d = pd.read_csv(tdir_cs / 'esm_table_s11d_entity_study_purity_581.csv')
        ck += _eq((len(t11d), int((t11d['entity_type'] == 'ENST').sum()), int((t11d['entity_type'] == 'exon_interval').sum())), (581, 162, 419), 'CSV S11d 581 entities')
        ck += _eq(bool((t11d.loc[t11d['n_qtl_studies'] >= 2, 'study_pure'] == t11d.loc[t11d['n_qtl_studies'] >= 2, 'pair_pure']).all()), True, 'S11d study_pure == pair_pure')
    w_fol = f['window']
    ck += _eq((w_fol['lead_ge_ref'], w_fol['lead_ge_alt'], w_fol['lead_tx_ref'], w_fol['lead_tx_alt']), ('CTA', 'C', 'CTA', 'C'), 'FOLR3 rs1278032834 REF=CTA ALT=C coding in ge and tx')
    ck += _eq(w_fol['lead_ge_variant'], 'chr11_72139110_CTA_C', 'FOLR3 lead variant ID chr11_72139110_CTA_C')

    # Route A robustness benchmarks: cross-platform concordance, locus independence, non-parametric checks and ICC
    cr = stats['cross_study_robustness']
    cp = cr['cross_platform']
    ck += _eq((cr['meta']['seed'], cr['meta']['n_perm'], cr['meta']['null_platform_consistency']), (20261229, 20000, 0.5), 'CR meta seed/perm/null baseline')
    ck += _eq((cp['n_dual_pqtl_study_signals'], cp['n_dual_platform_signals'], cp['n_agree']), (50, 50, 50), 'CR cross-platform 50/50 denominators')
    ck += _close(cp['agree_pct'], 100.0, 'CR cross-platform agree_pct', rel=0.0, abs_tol=1e-12)
    ck += _close(cp['ci_lo_pct'], 92.86524008666413, 'CR cross-platform Wilson CI lo pct', rel=1e-12, abs_tol=1e-12)
    ck += _close(cp['ci_hi_pct'], 100.0, 'CR cross-platform Wilson CI hi pct', rel=0.0, abs_tol=1e-12)
    ck += _eq((cp['n_both_concordant'], cp['n_both_opposite']), (44, 6), 'CR cross-platform both-con / both-opp counts')
    ck += _close(cp['P_exact_binomial_vs_half'], 8.881784197001252e-16, 'CR cross-platform exact binomial P vs 0.5', rel=1e-12, abs_tol=0.0)
    bcls = {d['mol_class']: d for d in cp['by_class']}
    ck += _eq([(d['mol_class'], d['n_agree'], d['n']) for d in cp['by_class']], [
        ('gene_level_ge', 16, 16), ('tx_isoform', 20, 20), ('exon', 13, 13), ('eqtl_other', 1, 1)
    ], 'CR cross-platform by_class (16, 20, 13, 1)')
    ck += _close(bcls['gene_level_ge']['ci_lo_pct'], 80.63923194655638, 'CR cross-platform ge CI lo', rel=1e-11, abs_tol=1e-11)
    ck += _close(bcls['tx_isoform']['ci_lo_pct'], 83.88748419471806, 'CR cross-platform tx CI lo', rel=1e-11, abs_tol=1e-11)
    ck += _close(bcls['exon']['ci_lo_pct'], 77.19046276458001, 'CR cross-platform exon CI lo', rel=1e-11, abs_tol=1e-11)
    ck += _close(bcls['eqtl_other']['ci_lo_pct'], 20.65493143773445, 'CR cross-platform other CI lo', rel=1e-11, abs_tol=1e-11)

    li = cr['locus_independence']
    ck += _eq(tuple(li['cross_study_ensts'][k] for k in ('n_entities', 'n_distinct_geneIds', 'leadLocusId_clusters', 'gwas_anchor_clusters', 'union_graph_clusters')), (81, 53, 81, 53, 53), 'CR locus clusters cross-study ENSTs')
    ck += _eq(tuple(li['multi_enst_genes'][k] for k in ('n_entities', 'n_distinct_geneIds', 'leadLocusId_clusters', 'gwas_anchor_clusters', 'union_graph_clusters')), (42, 42, 42, 42, 42), 'CR locus clusters multi-ENST genes')
    ck += _eq(tuple(li['dual_genes'][k] for k in ('n_entities', 'n_distinct_geneIds', 'leadLocusId_clusters', 'gwas_anchor_clusters', 'union_graph_clusters')), (34, 34, 34, 34, 34), 'CR locus clusters dual genes')
    ck += _eq((li['multi_enst_genes']['leadLocusId_clusters'] == li['multi_enst_genes']['n_entities']), True, 'CR multi-ENST genes fully independent loci')

    cn = cr['cross_study_nonparam']
    ck += _eq((cn['n_slots_tx_study'], cn['n_opp_slots'], cn['k2_n_ensts']), (1031, 672, 81), 'CR nonparam slots/opp/k2 totals')
    ck += _close(cn['pool_opp_rate'], 672 / 1031, 'CR nonparam pool opp rate', rel=1e-12, abs_tol=1e-15)
    ck += _eq(cn['obs_pure_k2'], 81, 'CR nonparam obs pure k2')
    ck += _close(cn['sim_expected_pure_k2'], 16.7804, 'CR nonparam simulated expected pure count', rel=1e-11, abs_tol=1e-9)
    ck += _eq((cn['sim_pi2_5_pure_k2'], cn['sim_pi97_5_pure_k2']), (11.0, 23.0), 'CR nonparam simulated pure PI')
    ck += _eq(cn['n_perm_pure_ge_obs'], 0, 'CR nonparam pure exceedances = 0')
    ck += _close(cn['P_perm_pure_ps'], 1 / 20001, 'CR nonparam Phipson-Smyth pure P', rel=1e-12, abs_tol=1e-15)
    ck += _eq((cn['obs_conc_pairs'], cn['tot_study_pairs_k2']), (16389, 16389), 'CR observed concordant study pairs 16389/16389')
    ck += _close(cn['obs_conc_pair_rate'], 1.0, 'CR observed concordant pair rate', rel=0.0, abs_tol=1e-15)
    ck += _close(cn['obs_conc_pair_ci_lo_pct'], 99.97656624185416, 'CR pairwise concordance Wilson lo pct', rel=1e-12, abs_tol=1e-11)
    ck += _close(cn['obs_conc_pair_ci_hi_pct'], 100.0, 'CR pairwise concordance Wilson hi pct', rel=0.0, abs_tol=1e-12)
    ck += _close(cn['null_expected_conc_pair_pct'], 54.60830641952056, 'CR null expected concordant pair pct', rel=1e-12, abs_tol=1e-11)
    ck += _close(cn['excess_conc_pair_pp'], 45.39169358047944, 'CR excess concordant pair pp', rel=1e-12, abs_tol=1e-11)
    ck += _close(cn['sim_mean_conc_pair_rate'], 0.5457032796387822, 'CR perm mean concordant pair rate', rel=1e-11, abs_tol=1e-12)
    ck += _close(cn['sim_pi2_5_conc_pair_rate'], 0.5296235279760815, 'CR perm concordance PI2.5', rel=1e-11, abs_tol=1e-12)
    ck += _close(cn['sim_pi97_5_conc_pair_rate'], 0.566904631155043, 'CR perm concordance PI97.5', rel=1e-11, abs_tol=1e-12)
    ck += _eq((cn['n_perm_conc_ge_obs'], cn['P_perm_conc_ps']), (0, 1 / 20001), 'CR nonparam concordance 0 exceedances and PS P')

    bb = cr['beta_binomial_icc']
    ck += _eq((bb['n_ensts'], bb['n_pure_concordant_ensts'], bb['n_pure_opposite_ensts']), (162, 64, 98), 'CR beta-binomial ENST counts')
    ck += _close(bb['mle_mean_pi'], 98 / 162, 'CR beta-binomial boundary mean pi', rel=1e-12, abs_tol=1e-15)
    ck += _close(bb['mle_icc_rho'], 1.0, 'CR beta-binomial MLE ICC rho', rel=0.0, abs_tol=1e-12)
    ck += _close(bb['profile_lr_ci_lo'], 0.978922, 'CR beta-binomial profile-LR CI lo (rounded 6 dp)', rel=0.0, abs_tol=1e-12)
    ck += _close(bb['profile_lr_ci_hi'], 1.0, 'CR beta-binomial profile-LR CI hi', rel=0.0, abs_tol=1e-12)
    ck += _close(bb['neg_log_lik_at_mle'], 108.69527606291118, 'CR beta-binomial boundary negative log-likelihood', rel=1e-12, abs_tol=1e-9)
    if tables_dir is not None:
        tdir_cr = Path(tables_dir)
        t12a = pd.read_csv(tdir_cr / 'esm_table_s12a_cross_platform_concordance.csv')
        t12b = pd.read_csv(tdir_cr / 'esm_table_s12b_locus_independence.csv')
        t12c = pd.read_csv(tdir_cr / 'esm_table_s12c_cross_study_robustness_effect_sizes.csv')
        ck += _eq((len(t12a), int(t12a.loc[0, 'n_agree']), int(t12a.loc[0, 'n_paired'])), (5, 50, 50), 'CSV S12a shape and overall 50/50')
        ck += _eq(int(t12a['n_paired'].iloc[1:].sum()), 50, 'CSV S12a subclass denominator sum')
        ck += _eq((len(t12b), t12b['union_graph_clusters'].tolist()), (3, [53, 42, 34]), 'CSV S12b union-graph clusters')
        ck += _eq(len(t12c), 4, 'CSV S12c row count')

    return {'status': 'passed', 'n_checks_passed': ck, 'n_assertion_groups': n_checks + 11}
