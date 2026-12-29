"""Single-source statistical analysis engine.

All numbers reported in the manuscript text, main tables, figures and ESM are computed here
(or formatted directly from the outputs of this module) so that text, tables and figures
are numerically identical by construction.

Inference units, clustering and multiplicity policy
--------------------------------------------------
- Each pair links an eQTL and a plasma pQTL that were each colocalised with the same GWAS lead
  credible set (GWAS-anchored co-localisation); direct eQTL-pQTL colocalisation is not recomputed.
- Pair-level summaries are descriptive because one QTL signal is expanded across multiple GWAS anchors.
- Signal-level tests use one vote per (studyId, leadLocusId); in this snapshot studyId and leadLocusId
  are in one-to-one correspondence across the 4,464 signals. Cluster-robust logistic sensitivity models
  (clusters: project, biosample, gene) are integrated in src/sensitivity.py.
- Translation-fate comparisons at ENST-entity and study-level tx-signal levels use identical three-way
  definitions: non-PC vs PC, non-canonical vs canonical within PC, and truncated <80% vs >=80% within PC.
  Study-level tx signals reuse the same 162 ENSTs and are labelled as sensitivity analyses, not replication.
- BH FDR families are explicit and disjoint (never mixed across statistical units):
    * Signal-level 4-class/aggregate tests vs pure ge: family m = 4.
    * ENST-entity-level translation-fate tests: family m = 3 (Fisher and cluster-robust P within family).
    * Study-level tx-signal translation-fate sensitivity tests: family m = 3.
    * GTEx whole-blood single-biosample comparisons vs pure ge: family m = 3.
    * Per-gene study-signal non-ge vs pure-ge tests (genes non-empty in both layers): family m = 141.
    * Cross-study polarity purity Poisson-binomial tests (7 pre-specified strata): family m = 7;
      cross-isoform dual-polarity permutation enrichment is one single test (no family).
      Pair-level per-gene tests are reported separately and labelled descriptive only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cross_study import compute_cross_study_polarity, compute_cross_study_robustness
from .sensitivity import compute_sensitivity
from .stats_utils import Z_975, bh_adjust, fisher_2x2, mann_whitney_with_effect, relative_reduction_ci, wilson_ci

REPO_ROOT = Path(__file__).resolve().parents[1]

# Retired in Ensembl release 106 (verified against Ensembl REST archive and cached gene models):
# transcript ENST00000639222 on TNFRSF11A (ENSG00000141655) has peptide = null and non-PC status.
RETIRED_TRANSCRIPT_ANNOTATIONS = {
    ('ENSG00000141655', 'ENST00000639222'): {
        'biotype': 'retired_noncoding_no_peptide',
        'is_canonical': 0.0,
        'prot_len': float('nan'),
        'prot_ratio': float('nan'),
    }
}

# FOLR3 CDS genomic coordinates on GRCh38 (Ensembl canonical & NMD isoform annotation)
FOLR3_ENSG = 'ENSG00000110203'
FOLR3_CANONICAL_ENST = 'ENST00000611028'
FOLR3_NMD_ENST = 'ENST00000612844'
FOLR3_SHORT_ENST = 'ENST00000546166'
FOLR3_LEAD_POS = 72139110
FOLR3_WINDOW_HALF = 250000
FOLR3_CDS_ANNOTATION = {
    'cds_start_genomic_canon_ex2': 72135953,
    'cds_length_nt_canonical': 738,
    'cds_length_nt_nmd': 519,
    'protein_len_aa_canonical': 245,
    'protein_len_aa_nmd': 172,
    'stop_position_canonical': 72139831,
    'ptc_position_nmd': 72139380,
}


def _prop_entry(key: str, label: str, k: int, n: int) -> dict:
    lo, hi = wilson_ci(k, n)
    return {
        'key': key, 'label': label, 'n': int(n), 'opp': int(k),
        'pct': 100.0 * k / n if n else float('nan'),
        'ci_lo': 100.0 * lo, 'ci_hi': 100.0 * hi,
    }


def build_transcript_map(data_dir: Path) -> dict:
    """Build (geneId, enst) -> biotype/canonical/protein-length ratio map from cached Ensembl gene models."""
    cache = json.loads((data_dir / 'ensembl_gene_models.json').read_text(encoding='utf-8'))
    tx_map: dict = {}
    for gid, info in cache.items():
        txs = info['txs']
        canon = [t for t in txs if t['is_canonical'] == 1]
        canon_prot = canon[0]['prot_len'] if canon else None
        pc_prots = [t['prot_len'] for t in txs if t['biotype'] == 'protein_coding' and t['prot_len']]
        max_pc_prot = max(pc_prots) if pc_prots else None
        for t in txs:
            ref_p = max_pc_prot or canon_prot
            ratio = (t['prot_len'] / ref_p) if (t['prot_len'] and ref_p) else None
            tx_map[(gid, t['id'])] = {
                'biotype': t['biotype'],
                'is_canonical': float(t['is_canonical']),
                'prot_len': float(t['prot_len']) if t['prot_len'] else float('nan'),
                'prot_ratio': float(ratio) if ratio is not None else float('nan'),
            }
    for k, v in RETIRED_TRANSCRIPT_ANNOTATIONS.items():
        tx_map[k] = dict(v)
    return tx_map


def annotate_tx_pairs(pairs: pd.DataFrame, tx_map: dict) -> pd.DataFrame:
    """Attach transcript biotype, canonical status and protein-length ratio to tx_isoform pairs."""
    txp = pairs[pairs['mol_class'] == 'tx_isoform'].copy()
    txp['enst'] = txp['traitFromSource'].astype(str)
    anns = [tx_map.get((g, e), {}) for g, e in zip(txp['geneId'], txp['enst'])]
    for col in ['biotype', 'is_canonical', 'prot_len', 'prot_ratio']:
        txp[col] = [a.get(col, np.nan) for a in anns]
    if txp['biotype'].isna().any():
        raise AssertionError(f"Unmapped ENST biotypes found: {txp.loc[txp['biotype'].isna(), 'enst'].unique()[:10]}")
    return txp


def build_independent_signals(pairs: pd.DataFrame) -> pd.DataFrame:
    """Collapse pairs to one vote per study-level QTL signal (studyId, leadLocusId).

    Assertions verify that polarity, molecular class and molecular trait identifier do not vary
    within a signal across different GWAS anchors (intrinsic polarity invariant).
    """
    keys = ['studyId', 'leadLocusId']
    for col in ['is_opp', 'mol_class', 'geneId', 'traitFromSource', 'biosampleId']:
        nun = pairs.groupby(keys)[col].nunique()
        if (nun != 1).any():
            raise AssertionError(f"Column {col} varies within (studyId, leadLocusId) signal!")
    sig = pairs.groupby(keys, sort=True).agg(
        mol_class=('mol_class', 'first'),
        geneId=('geneId', 'first'),
        traitFromSource=('traitFromSource', 'first'),
        projectId=('projectId', 'first'),
        biosampleId=('biosampleId', 'first'),
        is_opp=('is_opp', 'first'),
        n_gwas_anchors=('leftLocusId', 'nunique'),
        n_pairs=('leftLocusId', 'size'),
        best_clpp=('clpp', 'max'),
    ).reset_index()
    return sig


def run_all_analysis(
    pairs: pd.DataFrame,
    label_audit: dict,
    data_dir: Path | str | None = None,
    out_dir: Path | str | None = None,
) -> dict:
    """Run every analysis and write machine-readable result tables; return full stats dictionary."""
    ddir = Path(data_dir) if data_dir is not None else REPO_ROOT / 'data'
    tdir = (Path(out_dir) if out_dir is not None else REPO_ROOT / 'results') / 'tables'
    tdir.mkdir(parents=True, exist_ok=True)

    syms = json.loads((ddir / 'hgnc_symbols.json').read_text(encoding='utf-8'))
    blabels = json.loads((ddir / 'biosample_labels.json').read_text(encoding='utf-8'))

    def sym_of(g: str) -> str:
        return syms.get(g, g)

    # ---------------- A. Label audit ----------------
    by_tc: pd.DataFrame = label_audit['label_by_type_class'].copy()
    eq4: pd.DataFrame = label_audit['eqtl_four_class'].copy()
    pref: pd.DataFrame = label_audit['eqtl_other_probe_prefixes'].copy()
    st_totals = by_tc.groupby('studyType')['n_studies'].sum().to_dict()
    eq_classes = []
    for r in eq4.itertuples():
        e = _prop_entry(r.mol_class, r.mol_class, int(r.n_studies), int(eq4['n_studies'].sum()))
        eq_classes.append({
            'mol_class': r.mol_class, 'n_studies': int(r.n_studies),
            'pct': e['pct'], 'ci_lo': e['ci_lo'], 'ci_hi': e['ci_hi'],
        })
    label_res = {
        'n_studies_total': int(label_audit['n_studies_total']),
        'study_type_counts': {k: int(v) for k, v in sorted(st_totals.items())},
        'eqtl_total': int(eq4['n_studies'].sum()),
        'eqtl_classes': eq_classes,
        'eqtl_other_prefixes': pref.to_dict('records'),
        'n_base_coloc_lead_rows': int(label_audit['n_base_coloc_lead_rows']),
    }
    pd.DataFrame(eq_classes).to_csv(tdir / 'esm_table_s1a_eqtl_label_audit.csv', index=False)

    # ---------------- B. Pair-level descriptive landscape ----------------
    n_pairs = len(pairs)
    n_opp = int(pairs['is_opp'].sum())
    ge_mask = pairs['mol_class'] == 'gene_level_ge'
    ng_mask = ~ge_mask
    pair_strata = [
        _prop_entry('naive', 'Naive pooled eQTL', n_opp, n_pairs),
        _prop_entry('non_ge', 'Mutually exclusive non-ge (exon + isoform + other)', int(pairs.loc[ng_mask, 'is_opp'].sum()), int(ng_mask.sum())),
    ]
    for mc, label in [
        ('gene_level_ge', 'Pure gene-level expression (ge)'),
        ('exon', 'Exon-interval eQTL (exon)'),
        ('tx_isoform', 'Transcript-isoform eQTL (tx)'),
        ('eqtl_other', 'Array-probe/other eQTL (probe)'),
    ]:
        sub = pairs[pairs['mol_class'] == mc]
        pair_strata.append(_prop_entry(mc, label, int(sub['is_opp'].sum()), len(sub)))

    ge_opp, ge_n = int(pairs.loc[ge_mask, 'is_opp'].sum()), int(ge_mask.sum())
    pair_fisher_items = []
    for key, label, mask in [
        ('non_ge_vs_ge', 'Mutually exclusive non-ge vs pure ge', ng_mask),
        ('tx_isoform_vs_ge', 'tx_isoform vs pure ge', pairs['mol_class'] == 'tx_isoform'),
        ('exon_vs_ge', 'exon vs pure ge', pairs['mol_class'] == 'exon'),
        ('eqtl_other_vs_ge', 'eqtl_other (probe) vs pure ge', pairs['mol_class'] == 'eqtl_other'),
    ]:
        a = int(pairs.loc[mask, 'is_opp'].sum())
        b = int(mask.sum()) - a
        c = ge_opp
        d = ge_n - ge_opp
        r = fisher_2x2(a, b, c, d)
        r.update({'key': key, 'label': label})
        pair_fisher_items.append(r)
    pair_qs = bh_adjust([x['P'] for x in pair_fisher_items])
    for x, q in zip(pair_fisher_items, pair_qs):
        x['q_BH'] = q
        x['note'] = 'Descriptive only: pair observations are non-independent across shared signals and anchors.'

    pair_res = {
        'total_pairs': int(n_pairs),
        'total_opp': int(n_opp),
        'naive_pct': 100.0 * n_opp / n_pairs,
        'naive_ci': [x * 100 for x in wilson_ci(n_opp, n_pairs)],
        'n_genes': int(pairs['geneId'].nunique()),
        'n_qtl_studies': int(pairs['studyId'].nunique()),
        'n_gwas_anchors': int(pairs['leftLocusId'].nunique()),
        'n_biosamples': int(pairs['biosampleId'].nunique()),
        'strata': pair_strata,
        'fisher_vs_ge_descriptive': pair_fisher_items,
        'rel_reduction_naive_to_ge': relative_reduction_ci(ge_opp, ge_n, n_opp, n_pairs),
        'rel_reduction_non_ge_to_ge': relative_reduction_ci(ge_opp, ge_n, int(pairs.loc[ng_mask, 'is_opp'].sum()), int(ng_mask.sum())),
        'non_ge_unique_studies': int(pairs.loc[ng_mask, 'studyId'].nunique()),
        'non_ge_unique_genes': int(pairs.loc[ng_mask, 'geneId'].nunique()),
    }

    # ---------------- C. Independent signal layer & clpp sensitivity ----------------
    sig = build_independent_signals(pairs)
    n_sig = len(sig)
    sig_opp = int(sig['is_opp'].sum())
    sig_ge_mask = sig['mol_class'] == 'gene_level_ge'
    sig_ng_mask = ~sig_ge_mask

    sig_strata = []
    for key, label, mask in [
        ('naive', 'All independent signals (naive pool)', pd.Series(True, index=sig.index)),
        ('non_ge', 'Mutually exclusive non-ge signals', sig_ng_mask),
        ('gene_level_ge', 'Pure ge signals', sig['mol_class'] == 'gene_level_ge'),
        ('exon', 'exon signals', sig['mol_class'] == 'exon'),
        ('tx_isoform', 'tx_isoform signals', sig['mol_class'] == 'tx_isoform'),
        ('eqtl_other', 'eqtl_other (probe) signals', sig['mol_class'] == 'eqtl_other'),
    ]:
        sub = sig[mask]
        e = _prop_entry(key, label, int(sub['is_opp'].sum()), len(sub))
        e.update({
            'mean_anchors': float(sub['n_gwas_anchors'].mean()),
            'median_anchors': float(sub['n_gwas_anchors'].median()),
            'anchor_q1': float(sub['n_gwas_anchors'].quantile(0.25)),
            'anchor_q3': float(sub['n_gwas_anchors'].quantile(0.75)),
            'mean_pairs_per_signal': float(sub['n_pairs'].mean()),
            'total_pairs': int(sub['n_pairs'].sum()),
        })
        sig_strata.append(e)

    # Explicit four comparisons vs pure ge for family m = 4
    ge_sig = sig[sig['mol_class'] == 'gene_level_ge']
    sig_comps = []
    for key, label, sub in [
        ('non_ge_vs_ge', 'Mutually exclusive non-ge vs pure ge', sig[sig['mol_class'] != 'gene_level_ge']),
        ('tx_isoform_vs_ge', 'tx_isoform vs pure ge', sig[sig['mol_class'] == 'tx_isoform']),
        ('exon_vs_ge', 'exon vs pure ge', sig[sig['mol_class'] == 'exon']),
        ('eqtl_other_vs_ge', 'eqtl_other (probe) vs pure ge', sig[sig['mol_class'] == 'eqtl_other']),
    ]:
        a = int(sub['is_opp'].sum())
        b = len(sub) - a
        c = int(ge_sig['is_opp'].sum())
        d = len(ge_sig) - c
        r = fisher_2x2(a, b, c, d)
        r.update({'key': key, 'label': label})
        sig_comps.append(r)
    for x, q in zip(sig_comps, bh_adjust([x['P'] for x in sig_comps])):
        x['q_BH'] = q
        x['BH_family_size'] = 4
        x['BH_family'] = 'Independent signal-level comparisons vs pure ge (m=4)'

    clpp_rows = []
    for thr in [0.3, 0.5, 0.7, 0.9]:
        sub_p = pairs[pairs['clpp'] >= thr]
        sub_s = sub_p.groupby(['studyId', 'leadLocusId']).agg(
            mol_class=('mol_class', 'first'), is_opp=('is_opp', 'first')
        ).reset_index()
        assert sub_s['is_opp'].notna().all()
        for mc in ['gene_level_ge', 'exon', 'tx_isoform', 'eqtl_other']:
            s_mc = sub_s[sub_s['mol_class'] == mc]
            k, n = int(s_mc['is_opp'].sum()), len(s_mc)
            lo, hi = wilson_ci(k, n)
            clpp_rows.append({
                'clpp_threshold': thr, 'mol_class': mc, 'n_signals': n, 'opp_signals': k,
                'pct': 100.0 * k / n if n else float('nan'), 'ci_lo': 100.0 * lo, 'ci_hi': 100.0 * hi,
            })
    pd.DataFrame(clpp_rows).to_csv(tdir / 'esm_clpp_threshold_sensitivity.csv', index=False)

    signal_res = {
        'n_signals': int(n_sig),
        'opp_signals': int(sig_opp),
        'naive_pct': 100.0 * sig_opp / n_sig,
        'naive_ci': [x * 100 for x in wilson_ci(sig_opp, n_sig)],
        'n_unique_study_ids': int(sig['studyId'].nunique()),
        'strata': sig_strata,
        'fisher_vs_ge': sig_comps,
        'rel_reduction_naive_to_ge': relative_reduction_ci(
            int(ge_sig['is_opp'].sum()), len(ge_sig), sig_opp, n_sig
        ),
        'rel_reduction_non_ge_to_ge': relative_reduction_ci(
            int(ge_sig['is_opp'].sum()), len(ge_sig),
            int(sig.loc[sig_ng_mask, 'is_opp'].sum()), int(sig_ng_mask.sum())
        ),
        'clpp_sensitivity': clpp_rows,
        'mean_pair_expansions_overall': float(n_pairs / n_sig),
    }

    # ---------------- D. Anchor multiplication & intrinsic polarity ----------------
    opp_sig = sig[sig['is_opp'] == 1]
    con_sig = sig[sig['is_opp'] == 0]
    mw_anchors = mann_whitney_with_effect(
        opp_sig['n_gwas_anchors'].to_numpy(), con_sig['n_gwas_anchors'].to_numpy(),
        seed=20261228, n_boot=10000,
    )
    mw_anchors['opp_mean'] = float(opp_sig['n_gwas_anchors'].mean())
    mw_anchors['con_mean'] = float(con_sig['n_gwas_anchors'].mean())

    # Confirm at pair level that every signal is either 0% or 100% opposite across its pairs
    sig_pair_frac = pairs.groupby(['studyId', 'leadLocusId'])['is_opp'].mean()
    n_sig_pure_con_pairs = int((sig_pair_frac == 0.0).sum())
    n_sig_pure_opp_pairs = int((sig_pair_frac == 1.0).sum())
    n_sig_mixed_pairs = int(((sig_pair_frac > 0.0) & (sig_pair_frac < 1.0)).sum())
    assert n_sig_pure_con_pairs + n_sig_pure_opp_pairs + n_sig_mixed_pairs == n_sig

    # ENST entity level
    tx_map = build_transcript_map(ddir)
    txp = annotate_tx_pairs(pairs, tx_map)
    enst_rows = []
    for enst, d in txp.groupby('enst'):
        g = str(d['geneId'].iloc[0])
        assert d['geneId'].nunique() == 1
        n_e, o_e = len(d), int(d['is_opp'].sum())
        b = str(d['biotype'].iloc[0])
        ic_val = float(d['is_canonical'].iloc[0])
        pr = float(d['prot_ratio'].iloc[0]) if pd.notna(d['prot_ratio'].iloc[0]) else float('nan')
        enst_rows.append({
            'enst': enst, 'geneId': g, 'symbol': sym_of(g), 'biotype': b,
            'is_canonical': ic_val, 'prot_ratio': pr,
            'n': n_e, 'opp': o_e, 'pct_opp': 100.0 * o_e / n_e,
            'all_opp': int(o_e == n_e), 'all_con': int(o_e == 0),
        })
    enst_df = pd.DataFrame(enst_rows).sort_values(['biotype', 'symbol', 'enst']).reset_index(drop=True)
    enst_df.to_csv(tdir / 'esm_table_s5_enst_entities.csv', index=False)

    n_enst = len(enst_df)
    n_enst_pure_con = int(enst_df['all_con'].sum())
    n_enst_pure_opp = int(enst_df['all_opp'].sum())
    n_enst_mixed = int(n_enst - n_enst_pure_con - n_enst_pure_opp)

    g_tx_groups = enst_df.groupby('geneId')
    n_tx_genes = int(g_tx_groups.ngroups)
    genes_with_con = {g for g, d in g_tx_groups if (d['all_con'] == 1).any()}
    genes_with_opp = {g for g, d in g_tx_groups if (d['all_opp'] == 1).any()}
    dual_genes_set = genes_with_con & genes_with_opp
    dual_rows = []
    for g in sorted(dual_genes_set, key=lambda x: sym_of(x)):
        d = g_tx_groups.get_group(g)
        cons = d.loc[d['all_con'] == 1, 'enst'].tolist()
        opps = d.loc[d['all_opp'] == 1, 'enst'].tolist()
        dual_rows.append({
            'geneId': g, 'symbol': sym_of(g), 'n_pure_con_enst': len(cons), 'n_pure_opp_enst': len(opps),
            'concordant_ensts': ', '.join(cons), 'opposite_ensts': ', '.join(opps),
        })
    pd.DataFrame(dual_rows).to_csv(tdir / 'esm_dual_polarity_genes_34.csv', index=False)

    # Exon interval level
    exp = pairs[pairs['mol_class'] == 'exon'].copy()
    exp['interval_id'] = exp['traitFromSource'].astype(str)
    ex_rows = []
    for iid, d in exp.groupby('interval_id'):
        assert d['geneId'].nunique() == 1
        g = str(d['geneId'].iloc[0])
        parts = iid.split('_')
        ex_s, ex_e = int(parts[-2]), int(parts[-1])
        n_e, o_e = len(d), int(d['is_opp'].sum())
        ex_rows.append({
            'interval_id': iid, 'geneId': g, 'symbol': sym_of(g),
            'ex_start': ex_s, 'ex_end': ex_e, 'ex_width_bp': ex_e - ex_s,
            'n': n_e, 'opp': o_e, 'pct_opp': 100.0 * o_e / n_e,
            'n_gwas_anchors': int(d['leftLocusId'].nunique()),
            'n_qtl_studies': int(d['studyId'].nunique()),
            'n_biosamples': int(d['biosampleId'].nunique()),
            'all_opp': int(o_e == n_e), 'all_con': int(o_e == 0),
        })
    ex_df = pd.DataFrame(ex_rows)
    n_ex = len(ex_df)
    n_ex_con = int(ex_df['all_con'].sum())
    n_ex_opp = int(ex_df['all_opp'].sum())
    n_ex_mixed = int(n_ex - n_ex_con - n_ex_opp)
    ex_mixed_df = ex_df[(ex_df['pct_opp'] > 0) & (ex_df['pct_opp'] < 100)].sort_values(['pct_opp', 'symbol']).reset_index(drop=True)

    top5_ex = ex_df.sort_values(['opp', 'n'], ascending=[False, False], kind='mergesort').head(5)
    top5_enst = enst_df.sort_values(['opp', 'n'], ascending=[False, False], kind='mergesort').head(5)
    ex_top5_sum = int(top5_ex['opp'].sum())
    tx_top5_sum = int(top5_enst['opp'].sum())
    total_ex_opp = int(ex_df['opp'].sum())
    total_tx_opp = int(enst_df['opp'].sum())
    top5_ex.to_csv(tdir / 'top5_exon_amplification.csv', index=False)
    top5_enst.to_csv(tdir / 'top5_tx_amplification.csv', index=False)
    ex_mixed_df.to_csv(tdir / 'esm_mixed_exon_intervals.csv', index=False)

    polarity_res = {
        'signals': {
            'n_total': int(n_sig), 'n_pure_concordant': n_sig_pure_con_pairs,
            'n_pure_opposite': n_sig_pure_opp_pairs, 'n_mixed': n_sig_mixed_pairs,
            'pct_pure': 100.0 * (n_sig_pure_con_pairs + n_sig_pure_opp_pairs) / n_sig,
            'pairs_generated_by_pure_concordant_signals': 0,
            'pairs_generated_by_pure_opposite_signals': 0,
        },
        'exon': {
            'total_intervals': n_ex, 'pure_concordant': n_ex_con, 'pure_opposite': n_ex_opp,
            'mixed': n_ex_mixed, 'n_pure_total': n_ex_con + n_ex_opp,
            'pct_pure': 100.0 * (n_ex_con + n_ex_opp) / n_ex,
            'top5_opp_sum': ex_top5_sum, 'total_opp_pairs': total_ex_opp,
            'top5_opp_share_pct': 100.0 * ex_top5_sum / total_ex_opp,
            'top5_intervals': top5_ex.to_dict('records'),
            'mixed_intervals': ex_mixed_df.to_dict('records'),
        },
        'tx': {
            'total_enst': n_enst, 'pure_concordant': n_enst_pure_con, 'pure_opposite': n_enst_pure_opp,
            'mixed': n_enst_mixed, 'pct_pure': 100.0 * (n_enst_pure_con + n_enst_pure_opp) / n_enst,
            'n_genes_with_tx': n_tx_genes,
            'n_genes_with_concordant_enst': len(genes_with_con),
            'n_genes_with_opposite_enst': len(genes_with_opp),
            'n_genes_both_polarities': len(dual_genes_set),
            'pct_genes_both_polarities': 100.0 * len(dual_genes_set) / n_tx_genes,
            'top5_opp_sum': tx_top5_sum, 'total_opp_pairs': total_tx_opp,
            'top5_opp_share_pct': 100.0 * tx_top5_sum / total_tx_opp,
            'top5_ensts': top5_enst[['enst', 'geneId', 'symbol', 'biotype', 'n', 'opp', 'pct_opp']].to_dict('records'),
        },
    }
    # Clean signal pair-expansion counts directly from group means (exact, non-ambiguous)
    grp_pair_sum = pairs.groupby(['studyId', 'leadLocusId'])['is_opp'].agg(['size', 'sum', 'mean'])
    pure_con_keys = grp_pair_sum[grp_pair_sum['mean'] == 0.0].index
    pairs_mask_con = pd.MultiIndex.from_frame(pairs[['studyId', 'leadLocusId']]).isin(pure_con_keys)
    polarity_res['signals']['pairs_generated_by_pure_concordant_signals'] = int(pairs_mask_con.sum())
    polarity_res['signals']['pairs_generated_by_pure_opposite_signals'] = int(len(pairs) - pairs_mask_con.sum())

    # ---------------- E. Translation fate (ENST entity level + signal level validation) ----------------
    pc_en = enst_df[enst_df['biotype'] == 'protein_coding'].copy()
    assert pc_en['prot_ratio'].notna().all()

    def _test_from_sub(df_in: pd.DataFrame, flag_arr, label: str, key: str) -> dict:
        f = pd.Series(np.asarray(flag_arr, dtype=float), index=df_in.index)
        a = int(((f == 1) & (df_in['is_opp'] == 1)).sum())
        b = int(((f == 1) & (df_in['is_opp'] == 0)).sum())
        c = int(((f == 0) & (df_in['is_opp'] == 1)).sum())
        d = int(((f == 0) & (df_in['is_opp'] == 0)).sum())
        r = fisher_2x2(a, b, c, d)
        r.update({'key': key, 'label': label})
        return r

    enst_df_out = enst_df.copy()
    enst_df_out['is_opp'] = enst_df_out['all_opp']
    t_enst = [
        _test_from_sub(enst_df_out, (enst_df_out['biotype'] != 'protein_coding').astype(int),
                       'Non-protein-coding biotype vs protein-coding (all ENSTs)', 'enst_non_pc_vs_pc'),
        _test_from_sub(pc_en.assign(is_opp=pc_en['all_opp']), (pc_en['is_canonical'] == 0).astype(int),
                       'Non-canonical vs canonical (within protein-coding ENSTs)', 'enst_noncanon_vs_canon_pc'),
        _test_from_sub(pc_en.assign(is_opp=pc_en['all_opp']), (pc_en['prot_ratio'] < 0.8).astype(int),
                       'Truncated (<80% reference protein length) vs >=80% (within protein-coding ENSTs)', 'enst_trunc08_vs_ge08_pc'),
    ]
    for x, q in zip(t_enst, bh_adjust([x['P'] for x in t_enst])):
        x['q_BH'] = q
        x['BH_family_size'] = 3
        x['BH_family'] = 'ENST entity-level translation-fate tests (m=3)'

    pc_en_out = pc_en.copy()
    pc_en_out['is_opp'] = pc_en_out['all_opp']
    pc_opp_pr = pc_en_out.loc[pc_en_out['all_opp'] == 1, 'prot_ratio'].to_numpy()
    pc_con_pr = pc_en_out.loc[pc_en_out['all_opp'] == 0, 'prot_ratio'].to_numpy()
    mw_pr = mann_whitney_with_effect(pc_opp_pr, pc_con_pr, seed=20261229, n_boot=10000)
    noncanon_pr_med = float(pc_en.loc[pc_en['is_canonical'] == 0, 'prot_ratio'].median())
    canon_pr_med = float(pc_en.loc[pc_en['is_canonical'] == 1, 'prot_ratio'].median())

    # Independent tx signal level validation (m = 3)
    sig_tx = sig[sig['mol_class'] == 'tx_isoform'].copy()
    tx_map_for_sig = [tx_map.get((g, e), {}) for g, e in zip(sig_tx['geneId'], sig_tx['traitFromSource'])]
    sig_tx['biotype'] = [a.get('biotype') for a in tx_map_for_sig]
    sig_tx['is_canonical'] = [a.get('is_canonical', np.nan) for a in tx_map_for_sig]
    sig_tx['prot_ratio'] = [a.get('prot_ratio', np.nan) for a in tx_map_for_sig]
    assert sig_tx['biotype'].notna().all()

    pc_sig_mask = sig_tx['biotype'] == 'protein_coding'
    pc_sig_df = sig_tx[pc_sig_mask]
    nmd_pc_sig_mask = sig_tx['biotype'].isin(['nonsense_mediated_decay', 'protein_coding'])
    sig_nmd_pc_df = sig_tx[nmd_pc_sig_mask]
    t_sig = [
        _test_from_sub(sig_tx, (~pc_sig_mask).astype(int),
                       'Non-protein-coding biotype vs protein-coding (independent tx signals)', 'sig_non_pc_vs_pc'),
        _test_from_sub(pc_sig_df, (pc_sig_df['is_canonical'] == 0).astype(int),
                       'Non-canonical vs canonical (protein-coding tx signals)', 'sig_noncanon_vs_canon_pc'),
        _test_from_sub(sig_nmd_pc_df, (sig_nmd_pc_df['biotype'] == 'nonsense_mediated_decay').astype(int),
                       'NMD vs protein-coding biotype (independent tx signals, non-PC non-NMD biotypes excluded)', 'sig_nmd_vs_pc'),
    ]
    for x, q in zip(t_sig, bh_adjust([x['P'] for x in t_sig])):
        x['q_BH'] = q
        x['BH_family_size'] = 3
        x['BH_family'] = 'Independent tx-signal-level validation tests (m=3)'

    # Pair-level NMD vs PC descriptive
    txp_nmd_pc = txp[txp['biotype'].isin(['nonsense_mediated_decay', 'protein_coding'])]
    f_pair_nmd = fisher_2x2(
        int(((txp_nmd_pc['biotype'] == 'nonsense_mediated_decay') & (txp_nmd_pc['is_opp'] == 1)).sum()),
        int(((txp_nmd_pc['biotype'] == 'nonsense_mediated_decay') & (txp_nmd_pc['is_opp'] == 0)).sum()),
        int(((txp_nmd_pc['biotype'] == 'protein_coding') & (txp_nmd_pc['is_opp'] == 1)).sum()),
        int(((txp_nmd_pc['biotype'] == 'protein_coding') & (txp_nmd_pc['is_opp'] == 0)).sum()),
    )

    biotype_summary = []
    for b_name, d in enst_df.groupby('biotype'):
        biotype_summary.append({
            'biotype': b_name, 'n_enst': int(len(d)), 'n_all_opp': int(d['all_opp'].sum()),
            'pct_all_opp': 100.0 * float(d['all_opp'].mean()),
        })

    fate_res = {
        'enst_biotype_summary': biotype_summary,
        'enst_tests': t_enst,
        'signal_tests': t_sig,
        'pc_prot_ratio_continuous': mw_pr,
        'noncanon_prot_ratio_median': noncanon_pr_med,
        'canon_prot_ratio_median': canon_pr_med,
        'n_pc_enst': int(len(pc_en)),
        'n_non_pc_enst': int(n_enst - len(pc_en)),
        'pair_nmd_vs_pc_descriptive': f_pair_nmd,
    }

    # ---------------- F. GTEx whole-blood strict single-biosample & internal QTL-QTL ----------------
    blood = pairs[(pairs['projectId'] == 'GTEx_v10') & (pairs['biosampleId'] == 'UBERON_0000178')]
    b_ge = blood[blood['mol_class'] == 'gene_level_ge']
    b_ng = blood[blood['mol_class'] != 'gene_level_ge']
    b_ge_opp, b_ge_n = int(b_ge['is_opp'].sum()), len(b_ge)
    blood_strata = [
        _prop_entry('gene_level_ge', 'Pure ge (GTEx v10 whole blood)', b_ge_opp, b_ge_n),
        _prop_entry('exon', 'exon (GTEx v10 whole blood)', int(blood.loc[blood['mol_class'] == 'exon', 'is_opp'].sum()), int((blood['mol_class'] == 'exon').sum())),
        _prop_entry('tx_isoform', 'tx_isoform (GTEx v10 whole blood)', int(blood.loc[blood['mol_class'] == 'tx_isoform', 'is_opp'].sum()), int((blood['mol_class'] == 'tx_isoform').sum())),
        _prop_entry('non_ge', 'Mutually exclusive non-ge (GTEx v10 whole blood)', int(b_ng['is_opp'].sum()), len(b_ng)),
    ]
    b_comps = []
    for key, label, sub in [
        ('non_ge_vs_ge', 'Mutually exclusive non-ge vs pure ge', b_ng),
        ('exon_vs_ge', 'exon vs pure ge', blood[blood['mol_class'] == 'exon']),
        ('tx_isoform_vs_ge', 'tx_isoform vs pure ge', blood[blood['mol_class'] == 'tx_isoform']),
    ]:
        r = fisher_2x2(int(sub['is_opp'].sum()), len(sub) - int(sub['is_opp'].sum()), b_ge_opp, b_ge_n - b_ge_opp)
        r.update({'key': key, 'label': label})
        b_comps.append(r)
    for x, q in zip(b_comps, bh_adjust([x['P'] for x in b_comps])):
        x['q_BH'] = q
        x['BH_family_size'] = 3
        x['BH_family'] = 'GTEx whole-blood single-biosample comparisons vs pure ge (m=3)'

    ic_df = pd.read_csv(ddir / 'internal_qtl_qtl_controls.csv')
    gx_df = pd.read_csv(ddir / 'gtex_cross_biosample.csv')
    ic_records = []
    for r in ic_df.to_dict('records'):
        ic_records.append({
            'label': r['label'], 'n_pairs': int(r['n_pairs']), 'n_opp': int(r['n_opp']),
            'n_genes': int(r['n_genes']), 'n_loci': int(r['n_loci']),
            'pct': 100.0 * float(r['frac_opp']), 'ci_lo': 100.0 * float(r['wilson95_lo']), 'ci_hi': 100.0 * float(r['wilson95_hi']),
        })
    ic_lookup = {x['label']: x for x in ic_records}
    ratio_naive_cross_to_pure_ge_cross = (
        ic_lookup['Naive_OT_studyType_eqtl_CROSS_biosample']['pct']
        / ic_lookup['Pure_ge_CROSS_biosample_allprojects']['pct']
    )
    blood_res = {
        'gtex_blood_strata': blood_strata,
        'gtex_blood_fisher': b_comps,
        'gtex_blood_ge_n_genes': int(b_ge['geneId'].nunique()),
        'gtex_blood_ge_n_studies': int(b_ge['studyId'].nunique()),
        'gtex_blood_ge_n_anchors': int(b_ge['leftLocusId'].nunique()),
        'internal_qtl_qtl': ic_records,
        'ratio_naive_cross_vs_pure_ge_cross_pct': ratio_naive_cross_to_pure_ge_cross,
        'gtex_cross_biosample_matrix': gx_df.to_dict('records'),
    }

    # ---------------- G. Gene-level purification (249 genes) ----------------
    g_rows = []
    for g, d in pairs.groupby('geneId'):
        ge_d = d[d['mol_class'] == 'gene_level_ge']
        ng_d = d[d['mol_class'] != 'gene_level_ge']
        n_g, o_g = len(d), int(d['is_opp'].sum())
        n_ge_g, o_ge_g = len(ge_d), int(ge_d['is_opp'].sum())
        n_ng_g, o_ng_g = len(ng_d), int(ng_d['is_opp'].sum())
        r = {
            'geneId': g, 'symbol': sym_of(g),
            'n_naive': n_g, 'opp_naive': o_g,
            'n_ge': n_ge_g, 'opp_ge': o_ge_g,
            'n_ng': n_ng_g, 'opp_ng': o_ng_g,
            'n_ex': int((d['mol_class'] == 'exon').sum()), 'opp_ex': int(d.loc[d['mol_class'] == 'exon', 'is_opp'].sum()),
            'n_tx': int((d['mol_class'] == 'tx_isoform').sum()), 'opp_tx': int(d.loc[d['mol_class'] == 'tx_isoform', 'is_opp'].sum()),
            'n_probe': int((d['mol_class'] == 'eqtl_other').sum()), 'opp_probe': int(d.loc[d['mol_class'] == 'eqtl_other', 'is_opp'].sum()),
        }
        for pref_k, k_v, n_v in [('naive', o_g, n_g), ('ge', o_ge_g, n_ge_g), ('ng', o_ng_g, n_ng_g)]:
            lo, hi = wilson_ci(k_v, n_v)
            r[f'pct_{pref_k}'] = 100.0 * k_v / n_v if n_v else float('nan')
            r[f'ci_lo_{pref_k}'] = 100.0 * lo
            r[f'ci_hi_{pref_k}'] = 100.0 * hi
        if n_ge_g > 0 and n_ng_g > 0:
            f = fisher_2x2(o_ng_g, n_ng_g - o_ng_g, o_ge_g, n_ge_g - o_ge_g)
            r['P_mutual'] = f['P']
            r['OR_mutual'] = f['OR']
            r['OR_mutual_report'] = f['OR_report']
            r['lo_mutual_report'] = f['lo_report']
            r['hi_mutual_report'] = f['hi_report']
            r['mutual_zero_cell_corrected'] = f['zero_cell_corrected']
            r['mutual_or_note'] = f['or_ci_note']
        else:
            r['P_mutual'] = float('nan')
            r['OR_mutual'] = float('nan')
            r['OR_mutual_report'] = float('nan')
            r['lo_mutual_report'] = float('nan')
            r['hi_mutual_report'] = float('nan')
            r['mutual_zero_cell_corrected'] = False
            r['mutual_or_note'] = 'Not tested'
        g_rows.append(r)
    gdf = pd.DataFrame(g_rows)
    is_testable_now = gdf['P_mutual'].notna()
    gdf['q_mutual'] = float('nan')
    gdf.loc[is_testable_now, 'q_mutual'] = bh_adjust(gdf.loc[is_testable_now, 'P_mutual'].tolist())
    gdf['sig_mutual_q05'] = (gdf['q_mutual'] < 0.05).astype(int)
    gdf['mutual_higher_layer'] = np.where(
        ~is_testable_now, 'not_tested',
        np.where(gdf['pct_ng'] > gdf['pct_ge'], 'non_ge_higher', np.where(gdf['pct_ge'] > gdf['pct_ng'], 'ge_higher', 'equal')),
    )
    gdf = gdf.sort_values(['opp_naive', 'symbol'], ascending=[False, True], kind='mergesort').reset_index(drop=True)
    gdf.to_csv(tdir / 'esm_table_s8_gene249_purification.csv', index=False)

    # Recompute mask AFTER sorting and index reset (never reuse pre-sort boolean Series)
    tested_g = gdf[gdf['P_mutual'].notna()]
    sig_g = tested_g[tested_g['sig_mutual_q05'] == 1]
    higher_ng = sig_g[sig_g['mutual_higher_layer'] == 'non_ge_higher']
    higher_ge = sig_g[sig_g['mutual_higher_layer'] == 'ge_higher']

    hot10_pool = gdf[(gdf['n_ge'] > 0) & (gdf['q_mutual'] < 0.05) & (gdf['opp_ge'] == 0)].copy()
    hot10 = hot10_pool.sort_values(['opp_naive', 'n_naive'], ascending=[False, False], kind='mergesort').head(10).reset_index(drop=True)
    hot10.to_csv(tdir / 'pair_level_hotspot_top10_internal.csv', index=False)

    hot_naive = gdf[gdf['opp_naive'] >= 10]
    hot_naive_with_ge = hot_naive[hot_naive['n_ge'] > 0]

    purif_res = {
        'n_genes_total': int(len(gdf)),
        'n_genes_with_ge': int((gdf['n_ge'] > 0).sum()),
        'n_genes_without_ge': int((gdf['n_ge'] == 0).sum()),
        'n_with_ge_and_ge_zero': int(((gdf['n_ge'] > 0) & (gdf['opp_ge'] == 0)).sum()),
        'pct_with_ge_and_ge_zero': 100.0 * int(((gdf['n_ge'] > 0) & (gdf['opp_ge'] == 0)).sum()) / int((gdf['n_ge'] > 0).sum()),
        'n_ge_zero_including_no_ge': int((gdf['opp_ge'] == 0).sum()),
        'pct_ge_zero_including_no_ge': 100.0 * int((gdf['opp_ge'] == 0).sum()) / int(len(gdf)),
        'hotspot_min_opp': 10,
        'n_blind_hotspots': int(len(hot_naive)),
        'n_hotspots_with_ge': int(len(hot_naive_with_ge)),
        'n_hotspots_ge_zero': int((hot_naive_with_ge['opp_ge'] == 0).sum()),
        'pct_hotspots_ge_zero': 100.0 * int((hot_naive_with_ge['opp_ge'] == 0).sum()) / int(len(hot_naive_with_ge)),
        'n_hotspots_ge_zero_and_fdr_sig': int(((hot_naive_with_ge['opp_ge'] == 0) & (hot_naive_with_ge['q_mutual'] < 0.05)).sum()),
        'n_tested_genes_mutual_family': int(gdf['P_mutual'].notna().sum()),
        'n_mutual_fdr_sig': int(len(sig_g)),
        'n_mutual_fdr_sig_non_ge_higher': int(len(higher_ng)),
        'n_mutual_fdr_sig_ge_higher': int(len(higher_ge)),
        'ge_higher_symbols': sorted(higher_ge['symbol'].tolist()),
        'table3_symbols': hot10['symbol'].tolist(),
        'table3_rows': hot10.to_dict('records'),
        'table3_source_note': 'Main Table 3 reports the study-signal BH q<0.05 genes stored in sensitivity.study_signal_gene_family.sig_rows; gene_purification.table3_rows retains the legacy pair-count-ranked top 10 (descriptive only).',
        'folr3_row': gdf[gdf['geneId'] == FOLR3_ENSG].iloc[0].to_dict(),
    }

    # ---------------- H. Cross-biosample pure-ge candidates (>=5 opp in >=2 biosamples) ----------------
    ge_pairs = pairs[pairs['mol_class'] == 'gene_level_ge']
    cand_rows = []
    per_bs_rows = []
    for g, d in ge_pairs.groupby('geneId'):
        opp_d = d[d['is_opp'] == 1]
        o_g, n_g = len(opp_d), len(d)
        if o_g < 5:
            continue
        bs_with_opp = opp_d['biosampleId'].nunique()
        pos_neg = int(((opp_d['qtl_r'] > 0) & (opp_d['pqtl_r'] < 0)).sum())
        neg_pos = int(((opp_d['qtl_r'] < 0) & (opp_d['pqtl_r'] > 0)).sum())
        lo, hi = wilson_ci(o_g, n_g)
        cand_rows.append({
            'geneId': g, 'symbol': sym_of(g), 'n_ge': n_g, 'opp_ge': o_g,
            'pct_opp_ge': 100.0 * o_g / n_g, 'ci_lo': 100.0 * lo, 'ci_hi': 100.0 * hi,
            'n_biosamples_tested': int(d['biosampleId'].nunique()),
            'n_biosamples_opp': int(bs_with_opp),
            'median_clpp': float(d['clpp'].median()),
            'polarity_pos_neg': pos_neg, 'polarity_neg_pos': neg_pos,
            'polarity_split': f'{pos_neg}:{neg_pos}',
        })
        group_label = 'cross_biosample' if bs_with_opp >= 2 else 'single_biosample_reverse_restricted'
        for bs, bd in d.groupby('biosampleId'):
            per_bs_rows.append({
                'geneId': g, 'symbol': sym_of(g), 'candidate_group': group_label,
                'biosampleId': bs, 'biosample_label': blabels.get(bs, bs),
                'projectId': bd['projectId'].iloc[0],
                'n_ge': len(bd), 'opp_ge': int(bd['is_opp'].sum()),
                'pct_ge': 100.0 * bd['is_opp'].mean(), 'median_clpp': float(bd['clpp'].median()),
            })
    cdf = pd.DataFrame(cand_rows)
    cross_c = cdf[cdf['n_biosamples_opp'] >= 2].sort_values(['pct_opp_ge', 'opp_ge'], ascending=[False, False], kind='mergesort').reset_index(drop=True)
    single_c = cdf[cdf['n_biosamples_opp'] == 1].sort_values(['opp_ge'], ascending=[False], kind='mergesort').reset_index(drop=True)
    cross_c.to_csv(tdir / 'main_table4_genuine_candidates.csv', index=False)
    pd.concat([cross_c.assign(candidate_group='cross_biosample'), single_c.assign(candidate_group='single_biosample_reverse_restricted')]).to_csv(
        tdir / 'esm_all_ge_opp5_candidates.csv', index=False
    )
    pd.DataFrame(per_bs_rows).to_csv(tdir / 'esm_table_s9_candidate_biosample_details.csv', index=False)

    cand_res = {
        'rule_min_opp_ge': 5, 'rule_min_biosamples': 2,
        'n_cross_biosample': int(len(cross_c)),
        'cross_biosample': cross_c.to_dict('records'),
        'n_single_biosample_only': int(len(single_c)),
        'single_biosample_only': single_c.to_dict('records'),
    }

    # ---------------- I. FOLR3 mechanistic case study ----------------
    fp = pairs[pairs['geneId'] == FOLR3_ENSG]
    f_ge = fp[fp['mol_class'] == 'gene_level_ge']
    f_ng = fp[fp['mol_class'] != 'gene_level_ge']
    f_ng_f = fisher_2x2(int(f_ng['is_opp'].sum()), len(f_ng) - int(f_ng['is_opp'].sum()), int(f_ge['is_opp'].sum()), len(f_ge) - int(f_ge['is_opp'].sum()))
    anchor_all = pd.read_csv(ddir / 'folr3' / 'folr3_anchor_all_qtl_rows.csv')
    eq_anc = anchor_all[anchor_all['rightStudyType'] == 'eqtl'].copy()
    anc_strata = []
    for mc in ['gene_level_ge', 'exon', 'eqtl_other', 'tx_isoform']:
        s = eq_anc[eq_anc['mol_class'] == mc]
        anc_strata.append({
            'mol_class': mc, 'n': int(len(s)), 'n_r_plus': int((s['r'] > 0).sum()), 'n_r_minus': int((s['r'] < 0).sum()),
            'min_h4': float(s['h4'].min()), 'min_clpp': float(s['clpp'].min()),
        })
    tx_anc = eq_anc[eq_anc['mol_class'] == 'tx_isoform'].copy()
    tx_anc_neg = tx_anc[tx_anc['r'] < 0].copy()
    tx_anc_neg['prot_ratio'] = [tx_map.get((r.geneId, r.traitFromSource), {}).get('prot_ratio') for r in tx_anc_neg.itertuples()]
    tx_anc_neg['biotype'] = [tx_map.get((r.geneId, r.traitFromSource), {}).get('biotype') for r in tx_anc_neg.itertuples()]

    lcut = pd.read_csv(ddir / 'folr3' / 'folr3_leafcutter_junction_rows.csv')
    jcol = 'traitFromSource' if 'traitFromSource' in lcut.columns else lcut.columns[0]
    lcut_groups = []
    for jid, jd in lcut.groupby(jcol):
        lcut_groups.append({
            'junction': str(jid), 'n_studies': int(len(jd)), 'n_neg': int((jd['r'] < 0).sum()), 'n_pos': int((jd['r'] > 0).sum()),
            'min_h4': float(jd['h4'].min()), 'min_clpp': float(jd['clpp'].min()),
        })
    lcut_groups.sort(key=lambda x: x['junction'])
    lcut['interval_coord'] = lcut['traitFromSource'].astype(str).apply(lambda s: ':'.join(s.split(':')[:3]))
    lcut_interval_summary = []
    for icoord, idf in lcut.groupby('interval_coord'):
        lcut_interval_summary.append({
            'interval_coord': str(icoord),
            'start_end': str(icoord).split(':')[1] + '-' + str(icoord).split(':')[2],
            'n_studies': int(idf['studyId'].nunique()),
            'n_rows': int(len(idf)),
            'n_biosamples': int(idf['biosampleId'].nunique()),
            'n_neg': int((idf['r'] < 0).sum()),
            'n_pos': int((idf['r'] > 0).sum()),
            'min_h4': float(idf['h4'].min()),
            'min_clpp': float(idf['clpp'].min()),
        })
    lcut_interval_summary.sort(key=lambda x: x['n_neg'], reverse=True)

    ge_cc = pd.read_parquet(ddir / 'folr3' / 'QTD000356_FOLR3_cc.parquet')
    tx_cc = pd.read_parquet(ddir / 'folr3' / 'QTD000358_FOLR3_ENST00000612844_cc.parquet')
    for d in (ge_cc, tx_cc):
        d['pos_int'] = d['position'].astype(int)
        d['pv'] = d['pvalue'].astype(float).clip(lower=1e-300)
        d['bv'] = d['beta'].astype(float)
        d['sef'] = d['se'].astype(float)
    w_lo, w_hi = FOLR3_LEAD_POS - FOLR3_WINDOW_HALF, FOLR3_LEAD_POS + FOLR3_WINDOW_HALF
    n_win_ge = int(((ge_cc['pos_int'] >= w_lo) & (ge_cc['pos_int'] <= w_hi)).sum())
    n_win_tx = int(((tx_cc['pos_int'] >= w_lo) & (tx_cc['pos_int'] <= w_hi)).sum())
    merged_cc = ge_cc.merge(tx_cc, on='pos_int', suffixes=('_g', '_t'))
    n_shared = len(merged_cc)
    sig_both = merged_cc[(merged_cc['pv_g'] < 5e-8) & (merged_cc['pv_t'] < 5e-8)]
    n_sig_both = len(sig_both)
    n_sig_both_opp = int((sig_both['bv_g'] * sig_both['bv_t'] < 0).sum())
    n_shared_opp = int((merged_cc['bv_g'] * merged_cc['bv_t'] < 0).sum())

    lead_g = ge_cc[ge_cc['pos_int'] == FOLR3_LEAD_POS].iloc[0]
    lead_t = tx_cc[tx_cc['pos_int'] == FOLR3_LEAD_POS].iloc[0]
    # eQTL Catalogue summary statistics encode beta relative to ALT allele (REF = ref, ALT = alt);
    # variant string is chr11_72139110_CTA_C (REF = CTA, ALT = C). Assert both files share allele coding.
    assert str(lead_g['ref']) == str(lead_t['ref']) and str(lead_g['alt']) == str(lead_t['alt'])
    assert str(lead_g['ref']) == 'CTA' and str(lead_g['alt']) == 'C'
    lead_g_ci = (float(lead_g['bv'] - Z_975 * lead_g['sef']), float(lead_g['bv'] + Z_975 * lead_g['sef']))
    lead_t_ci = (float(lead_t['bv'] - Z_975 * lead_t['sef']), float(lead_t['bv'] + Z_975 * lead_t['sef']))

    gs_json = json.loads((ddir / 'folr3' / 'FOLR3_gene_structure.json').read_text(encoding='utf-8'))
    exon_map = {}
    for t in gs_json['transcripts']:
        if t['id'] in (FOLR3_CANONICAL_ENST, FOLR3_NMD_ENST, FOLR3_SHORT_ENST):
            exon_map[t['id']] = {
                'biotype': t['biotype'], 'is_canonical': int(t['is_canonical']),
                'exons': [(int(e['start']), int(e['end'])) for e in t['exons']],
            }
    can_ex3_start = exon_map[FOLR3_CANONICAL_ENST]['exons'][2][0]
    nmd_ex3_start = exon_map[FOLR3_NMD_ENST]['exons'][2][0]
    extra_5p_nt = can_ex3_start - nmd_ex3_start
    ex4_end = exon_map[FOLR3_NMD_ENST]['exons'][3][1]
    ptc_to_junction_nt = ex4_end - FOLR3_CDS_ANNOTATION['ptc_position_nmd']

    short_prot_ratio = tx_map.get((FOLR3_ENSG, FOLR3_SHORT_ENST), {}).get('prot_ratio', float('nan'))

    folr3_res = {
        'geneId': FOLR3_ENSG,
        'total_n': len(fp), 'total_opp': int(fp['is_opp'].sum()),
        'ge_n': len(f_ge), 'ge_opp': int(f_ge['is_opp'].sum()),
        'ex_n': int((fp['mol_class'] == 'exon').sum()), 'ex_opp': int(fp.loc[fp['mol_class'] == 'exon', 'is_opp'].sum()),
        'probe_n': int((fp['mol_class'] == 'eqtl_other').sum()), 'probe_opp': int(fp.loc[fp['mol_class'] == 'eqtl_other', 'is_opp'].sum()),
        'tx_n': int((fp['mol_class'] == 'tx_isoform').sum()), 'tx_opp': int(fp.loc[fp['mol_class'] == 'tx_isoform', 'is_opp'].sum()),
        'ng_n': len(f_ng), 'ng_opp': int(f_ng['is_opp'].sum()),
        'fisher_mutual': f_ng_f,
        'bh_q_in_249_family': float(purif_res['folr3_row']['q_mutual']),
        'anchor_eqtl_strata': anc_strata,
        'anchor_tx_total': int(len(tx_anc)),
        'anchor_tx_concordant_n': int((tx_anc['r'] > 0).sum()),
        'anchor_tx_reverse_n': int(len(tx_anc_neg)),
        'anchor_tx_reverse_details': tx_anc_neg[['studyId', 'traitFromSource', 'biosampleId', 'projectId', 'qtl_nSamples', 'h4', 'clpp', 'r', 'prot_ratio', 'biotype']].to_dict('records'),
        'short_isoform_prot_ratio': short_prot_ratio,
        'short_isoform_prot_len': int(tx_map[(FOLR3_ENSG, FOLR3_SHORT_ENST)]['prot_len']),
        'leafcutter_junctions': lcut_groups,
        'leafcutter_interval_summary': lcut_interval_summary,
        'leafcutter_total_rows': int(len(lcut)),
        'window': {
            'lead_pos': FOLR3_LEAD_POS, 'w_lo': w_lo, 'w_hi': w_hi,
            'n_win_ge': n_win_ge, 'n_win_tx': n_win_tx,
            'lead_ge_beta': float(lead_g['bv']), 'lead_ge_se': float(lead_g['sef']), 'lead_ge_p': float(lead_g['pv']),
            'lead_ge_ci': lead_g_ci, 'lead_ge_rsid': str(lead_g['rsid']), 'lead_ge_variant': str(lead_g['variant']),
            'lead_ge_ref': str(lead_g['ref']), 'lead_ge_alt': str(lead_g['alt']),
            'lead_tx_ref': str(lead_t['ref']), 'lead_tx_alt': str(lead_t['alt']),
            'lead_tx_beta': float(lead_t['bv']), 'lead_tx_se': float(lead_t['sef']), 'lead_tx_p': float(lead_t['pv']),
            'lead_tx_ci': lead_t_ci,
            'n_shared': n_shared, 'n_sig_both': n_sig_both, 'n_sig_both_opp': n_sig_both_opp,
            'n_shared_opp': n_shared_opp, 'pct_shared_opp': 100.0 * n_shared_opp / n_shared,
            'shared_pos_min': int(merged_cc['pos_int'].min()), 'shared_pos_max': int(merged_cc['pos_int'].max()),
        },
        'exon_structure': exon_map,
        'cds_annotation': FOLR3_CDS_ANNOTATION,
        'extra_5p_exon3_nt': int(extra_5p_nt),
        'extra_5p_mod3': int(extra_5p_nt % 3),
        'ptc_to_last_junction_nt': int(ptc_to_junction_nt),
        'protein_ratio_nmd': 172 / 245,
        'canonical_prot_len_tx_map': tx_map[(FOLR3_ENSG, FOLR3_CANONICAL_ENST)]['prot_len'],
        'nmd_prot_len_tx_map': tx_map[(FOLR3_ENSG, FOLR3_NMD_ENST)]['prot_len'],
        'anchor_study_metadata': {
            'accession_id': 'GCST90727316',
            'disease_trait': 'Serum folate levels',
            'discovery_sample_size': 19380,
            'discovery_ancestry': 'South Asian (U.K.) (British Bangladeshi or British Pakistani)',
            'replication_sample_size': 11863,
            'genotyping_technologies': 'Exome-wide sequencing',
            'pubmed_id': '41896352',
            'source_url': 'https://www.ebi.ac.uk/gwas/rest/api/v2/studies?accession_id=GCST90727316',
            'pqtl_study_at_anchor': 'UKB_PPP_EUR_FOLR3_P41439_OID21485_v1',
            'pqtl_project_at_anchor': 'UKB_PPP_EUR',
            'pqtl_nSamples_at_anchor': 33760,
            'pqtl_r_at_anchor': 1.0,
        },
    }

    stats = {
        'label_audit': label_res,
        'pair_level': pair_res,
        'signal_level': signal_res,
        'anchor_multiplication': mw_anchors,
        'intrinsic_polarity': polarity_res,
        'translation_fate': fate_res,
        'blood_and_internal_controls': blood_res,
        'gene_purification': purif_res,
        'genuine_candidates': cand_res,
        'folr3': folr3_res,
    }
    syms_map = json.loads((ddir / 'hgnc_symbols.json').read_text(encoding='utf-8'))
    sens = compute_sensitivity(pairs, tx_map, syms_map, tdir)
    stats['sensitivity'] = sens
    folr3_row_s = sens['study_signal_gene_family']['folr3']
    fsig_ge_n = folr3_row_s['n_ge_sig']
    fsig_ge_o = folr3_row_s['opp_ge_sig']
    fsig_ng_n = folr3_row_s['n_ng_sig']
    fsig_ng_o = folr3_row_s['opp_ng_sig']
    stats['folr3']['study_signal_contrast'] = {
        'ge_opp': fsig_ge_o, 'ge_n': fsig_ge_n,
        'ng_opp': fsig_ng_o, 'ng_n': fsig_ng_n,
        'P': folr3_row_s['P_sig'], 'q_BH_m141': folr3_row_s['q_sig'],
        'OR_report': folr3_row_s['OR_sig'], 'lo_report': folr3_row_s['lo_sig'], 'hi_report': folr3_row_s['hi_sig'],
    }
    # Export lightweight plotting source tables so figures can be regenerated independently
    sig.to_csv(tdir / 'plot_independent_signals.csv', index=False)
    ex_df.sort_values(['opp', 'n'], ascending=[False, False], kind='mergesort').to_csv(
        tdir / 'esm_exon_intervals_all_419.csv', index=False
    )
    enst_df[['enst', 'opp']].sort_values(['opp', 'enst'], ascending=[False, True], kind='mergesort').to_csv(
        tdir / 'plot_enst_sorted_opp.csv', index=False
    )

    # Cross-study purity null tests (Poisson-binomial) and dual-polarity permutation enrichment
    stats['cross_study_polarity'] = compute_cross_study_polarity(
        pairs, txp, syms_map, tdir, n_mc=20000, seed=20261229
    )
    stats['cross_study_robustness'] = compute_cross_study_robustness(
        pairs, txp, tdir, n_perm=20000, seed=20261229
    )

    return stats

