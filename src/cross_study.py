"""Cross-study polarity purity and cross-isoform dual-polarity enrichment tests.

Two inference layers address whether within-entity polarity uniformity reflects shared
reference-frame algebra or reproducible cross-entity structure:

1. Cross-study polarity purity (exact Poisson-binomial null model).
   For a molecular entity (ENST isoform or exon coordinate interval), let k_i be the
   number of distinct QTL study identifiers (studyId; one-to-one with leadLocusId in
   this snapshot) or distinct source projects (projectId) observing that entity.
   Within a studyId, is_opp is invariant across all expanded GWAS-anchor pairs, so the
   entity's direction in study s is well defined. An entity is cross-study pure iff its
   is_opp value is identical across all k_i studies. Under the null hypothesis that study
   directions are independently drawn with marginal opposite probability p_pool (the
   empirical study-level opposite rate in the corresponding molecular class, not an
   arbitrary 0.5 assumption), entity i remains pure with probability
       r_i = p_pool^{k_i} + (1 - p_pool)^{k_i}.
   The number of pure entities Y is therefore Poisson-binomial, computed exactly by
   polynomial convolution in the log-safe pure-probability domain (avoiding 1 - q
   catastrophic cancellation). We test the pre-specified upper tail P(Y >= y_obs), which
   is algebraically identical to the lower tail on mixed counts P(X <= x_obs). Entities
   with k_i = 1 are structurally pure and are EXCLUDED from all cross-study test
   denominators. Seven pre-specified strata form one BH family (m = 7); two cross-biosample
   context strata are descriptive and outside the BH family. Parametric Monte Carlo
   replication with Phipson-Smyth correction independently cross-checks every exact P.

2. Cross-isoform dual-polarity enrichment (label permutation null model).
   A gene is dual-polarity iff it harbours at least one purely concordant (all_opp = 0)
   and at least one purely opposite (all_opp = 1) ENST. Genes with only one ENST cannot
   structurally be dual-polarity and are excluded from the primary proportion denominator
   (n = 42 multi-ENST genes) while retained in the full-gene denominator (n = 94).
   Because no ENST is mixed (n_con + n_opp = 162 exhausts all ENSTs), permuting the 64
   concordant and 98 opposite labels across fixed per-gene ENST slots induces the exact
   random null on dual-polarity gene counts D in BOTH denominator conventions (single-ENST
   genes never contribute to D in either observed or simulated data). P values use the
   Phipson-Smyth correction (1 + #{D_sim >= D_obs}) / (N_perm + 1) for enrichment.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from statsmodels.stats.proportion import proportion_confint

from .stats_utils import bh_adjust, wilson_ci

DEFAULT_SEED = 20261229
DEFAULT_N_MC = 20000
DEFAULT_N_PERM = 20000


def poisson_binomial_pure_pmf(r_pure: np.ndarray) -> np.ndarray:
    """Exact PMF of Y = sum Bernoulli(r_pure_i) for pure-entity probabilities r_pure_i in (0, 1].

    Computed directly from r_pure (never from q = 1 - r and back again), preserving full
    float64 precision on the all-pure tail even when r_pure_i is as small as 1e-50.
    """
    r = np.asarray(r_pure, dtype=np.float64)
    if r.size == 0:
        return np.array([1.0], dtype=np.float64)
    if np.any((r < 0.0) | (r > 1.0)):
        raise ValueError('r_pure values must lie in [0, 1]')
    pmf = np.zeros(r.size + 1, dtype=np.float64)
    pmf[0] = 1.0
    cur_n = 0
    for ri in r:
        nxt = np.zeros(cur_n + 2, dtype=np.float64)
        nxt[:cur_n + 1] += pmf[:cur_n + 1] * (1.0 - ri)
        nxt[1:cur_n + 2] += pmf[:cur_n + 1] * ri
        pmf = nxt
        cur_n += 1
    return pmf


def run_poisson_binomial_layer(
    *,
    key: str,
    label: str,
    entity_type: str,
    unit_type: str,
    unit_filter: str,
    in_bh_family: bool,
    unit_k: np.ndarray,
    pure_flag: np.ndarray,
    pool_opp_rate: float,
    n_mc: int = DEFAULT_N_MC,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Exact Poisson-binomial test of observed pure count vs independent direction null."""
    k_arr = np.asarray(unit_k, dtype=np.int64)
    p_arr = np.asarray(pure_flag, dtype=np.int64)
    if k_arr.size == 0 or k_arr.size != p_arr.size:
        raise ValueError(f'{key}: empty or mismatched arrays')
    if np.any(k_arr < 2):
        raise ValueError(f'{key}: k < 2 entities are structurally pure and must be excluded')
    if not np.all((p_arr == 0) | (p_arr == 1)):
        raise ValueError(f'{key}: pure_flag must be binary')
    if not (0.0 < pool_opp_rate < 1.0):
        raise ValueError(f'{key}: pool_opp_rate must be strictly between 0 and 1')

    n_ent = int(k_arr.size)
    y_obs = int(p_arr.sum())
    x_obs = n_ent - y_obs
    r_k = np.exp(np.logaddexp(k_arr * math.log(pool_opp_rate),
                             k_arr * math.log1p(-pool_opp_rate)))
    pmf_y = poisson_binomial_pure_pmf(r_k)
    log_pmf_y = np.log(np.maximum(pmf_y, 1e-300))
    # Upper tail on pure count Y >= y_obs == lower tail on mixed count X <= x_obs
    log_p_exact = float(logsumexp(log_pmf_y[y_obs:]))
    p_exact = float(math.exp(log_p_exact))

    exp_pure = float(np.sum(r_k))
    exp_mixed = n_ent - exp_pure
    var_pure = float(np.sum(r_k * (1.0 - r_k)))
    z_pure = (y_obs - exp_pure) / math.sqrt(var_pure) if var_pure > 0 else 0.0

    # Parametric Monte Carlo cross-check: draw uniforms and count how many fall below r_k
    rng = np.random.default_rng(seed)
    y_sim = (rng.random((n_mc, n_ent)) < r_k[None, :]).sum(axis=1)
    n_sim_ge = int((y_sim >= y_obs).sum())
    p_mc = (1.0 + n_sim_ge) / (n_mc + 1.0)
    pi_pure_lo_cnt = float(np.percentile(y_sim, 2.5))
    pi_pure_hi_cnt = float(np.percentile(y_sim, 97.5))

    w_pure = wilson_ci(y_obs, n_ent)
    w_mix = wilson_ci(x_obs, n_ent)
    return {
        'key': key,
        'label': label,
        'entity_type': entity_type,
        'unit_type': unit_type,
        'unit_filter': unit_filter,
        'in_bh_family': bool(in_bh_family),
        'n_entities': n_ent,
        'n_pure': y_obs,
        'n_mixed': x_obs,
        'pure_pct': 100.0 * y_obs / n_ent,
        'pure_ci_lo_pct': 100.0 * w_pure[0],
        'pure_ci_hi_pct': 100.0 * w_pure[1],
        'mixed_pct': 100.0 * x_obs / n_ent,
        'mixed_ci_lo_pct': 100.0 * w_mix[0],
        'mixed_ci_hi_pct': 100.0 * w_mix[1],
        'pool_opp_rate': float(pool_opp_rate),
        'expected_pure_count': exp_pure,
        'expected_pure_pct': 100.0 * exp_pure / n_ent,
        'expected_mixed_count': exp_mixed,
        'expected_mixed_pct': 100.0 * exp_mixed / n_ent,
        'null_pure_count_pi2_5': pi_pure_lo_cnt,
        'null_pure_count_pi97_5': pi_pure_hi_cnt,
        'null_pure_pct_pi2_5': 100.0 * pi_pure_lo_cnt / n_ent,
        'null_pure_pct_pi97_5': 100.0 * pi_pure_hi_cnt / n_ent,
        'excess_pure_pp_over_null': 100.0 * (y_obs - exp_pure) / n_ent,
        'z_score_pure': float(z_pure),
        'P_exact': p_exact,
        'log10_P_exact': float(log_p_exact / math.log(10.0)),
        'n_mc_pure_ge_obs': n_sim_ge,
        'P_mc_parametric': float(p_mc),
        'n_mc': int(n_mc),
        'q_BH_m7': None,  # populated below for the 7 pre-specified family layers
    }


def compute_cross_study_polarity(
    pairs: pd.DataFrame,
    txp: pd.DataFrame,
    syms_map: dict,
    tdir: Path,
    n_mc: int = DEFAULT_N_MC,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Compute cross-study purity tests and dual-polarity enrichment, export S11 tables."""
    tdir = Path(tdir)
    tdir.mkdir(parents=True, exist_ok=True)

    # --- Structural integrity checks on grouping keys ---
    assert int(pairs.groupby('studyId')['is_opp'].nunique().max()) == 1, 'is_opp not invariant within studyId'
    assert int(txp.groupby('studyId')['enst'].nunique().max()) == 1, 'studyId maps to >1 ENST in tx_isoform'
    assert int(txp.groupby(['enst', 'studyId'])['projectId'].nunique().max()) == 1, 'studyId maps to >1 projectId'

    def sym_of(g: str) -> str:
        return str(syms_map.get(g, g))

    # --- ENST entity-level cross-study table ---
    tx_st = txp.groupby(['enst', 'studyId'], as_index=False).agg(
        is_opp=('is_opp', 'first'), geneId=('geneId', 'first'), projectId=('projectId', 'first')
    )
    p_pool_tx_study = float(txp.groupby('studyId')['is_opp'].first().mean())

    enst_g = tx_st.groupby('enst').agg(k_study=('studyId', 'count'), sum_opp=('is_opp', 'sum'))
    enst_meta = txp.groupby('enst').agg(
        geneId=('geneId', 'first'),
        k_project=('projectId', 'nunique'),
        k_biosample=('biosampleId', 'nunique'),
        k_pqtl_study=('pqtl_studyId', 'nunique'),
        n_pairs=('is_opp', 'count'),
        sum_opp_pairs=('is_opp', 'sum'),
    )
    enst_g = enst_g.join(enst_meta)
    enst_g['study_pure'] = ((enst_g['sum_opp'] == 0) | (enst_g['sum_opp'] == enst_g['k_study'])).astype(int)
    enst_g['pair_pure'] = ((enst_g['sum_opp_pairs'] == 0) | (enst_g['sum_opp_pairs'] == enst_g['n_pairs'])).astype(int)
    enst_g['project_pure'] = enst_g['pair_pure']  # pure across all projects iff pure across all pairs
    assert bool((enst_g['study_pure'] == enst_g['pair_pure']).all()), 'ENST study-pure != pair-pure'

    # Project-unit pool: (enst, projectId) units are internally direction-invariant (verified)
    proj_units = txp.groupby(['enst', 'projectId'])['is_opp'].agg(['nunique', 'mean']).reset_index()
    n_proj_units_mixed = int((proj_units['nunique'] > 1).sum())
    assert n_proj_units_mixed == 0, 'Unexpected direction mixing within (ENST, projectId) units'
    p_pool_tx_project = float(proj_units['mean'].mean())

    bs_units = txp.groupby(['enst', 'biosampleId'])['is_opp'].nunique()
    n_bs_units_mixed = int((bs_units > 1).sum())
    assert n_bs_units_mixed == 0, 'Unexpected direction mixing within (ENST, biosampleId) units'

    # --- Exon interval cross-study table (same interval_id = traitFromSource as analysis.py) ---
    exp = pairs[pairs['mol_class'] == 'exon'].copy()
    exp['interval_id'] = exp['traitFromSource'].astype(str)
    ex_st = exp.groupby(['interval_id', 'studyId'], as_index=False).agg(is_opp=('is_opp', 'first'))
    p_pool_ex_study = float(exp.groupby('studyId')['is_opp'].first().mean())
    ex_g = ex_st.groupby('interval_id').agg(k_study=('studyId', 'count'), sum_opp=('is_opp', 'sum'))
    ex_meta = exp.groupby('interval_id').agg(
        geneId=('geneId', 'first'),
        k_project=('projectId', 'nunique'),
        k_biosample=('biosampleId', 'nunique'),
        n_pairs=('is_opp', 'count'),
        sum_opp_pairs=('is_opp', 'sum'),
    )
    ex_g = ex_g.join(ex_meta)
    ex_g['study_pure'] = ((ex_g['sum_opp'] == 0) | (ex_g['sum_opp'] == ex_g['k_study'])).astype(int)
    ex_g['pair_pure'] = ((ex_g['sum_opp_pairs'] == 0) | (ex_g['sum_opp_pairs'] == ex_g['n_pairs'])).astype(int)
    assert bool((ex_g['study_pure'] == ex_g['pair_pure']).all()), 'Exon study-pure != pair-pure'

    # --- Seven pre-specified strata forming one m = 7 BH family ---
    primary_specs = [
        ('enst_k_ge2_study', 'ENST isoforms across >=2 distinct QTL studies (primary)', 'ENST', 'qtl_studyId',
         'k_study >= 2', enst_g.loc[enst_g['k_study'] >= 2, 'k_study'], enst_g.loc[enst_g['k_study'] >= 2, 'study_pure'],
         p_pool_tx_study),
        ('enst_k_eq2_study', 'ENST isoforms in exactly 2 QTL studies', 'ENST', 'qtl_studyId',
         'k_study == 2', enst_g.loc[enst_g['k_study'] == 2, 'k_study'], enst_g.loc[enst_g['k_study'] == 2, 'study_pure'],
         p_pool_tx_study),
        ('enst_k_ge3_study', 'ENST isoforms across >=3 distinct QTL studies', 'ENST', 'qtl_studyId',
         'k_study >= 3', enst_g.loc[enst_g['k_study'] >= 3, 'k_study'], enst_g.loc[enst_g['k_study'] >= 3, 'study_pure'],
         p_pool_tx_study),
        ('enst_k_ge2_project', 'ENST isoforms across >=2 distinct source projects', 'ENST', 'projectId',
         'k_project >= 2', enst_g.loc[enst_g['k_project'] >= 2, 'k_project'], enst_g.loc[enst_g['k_project'] >= 2, 'project_pure'],
         p_pool_tx_project),
        ('exon_k_ge2_study', 'Exon intervals across >=2 distinct QTL studies', 'exon_interval', 'qtl_studyId',
         'k_study >= 2', ex_g.loc[ex_g['k_study'] >= 2, 'k_study'], ex_g.loc[ex_g['k_study'] >= 2, 'study_pure'],
         p_pool_ex_study),
        ('exon_k_eq2_study', 'Exon intervals in exactly 2 QTL studies', 'exon_interval', 'qtl_studyId',
         'k_study == 2', ex_g.loc[ex_g['k_study'] == 2, 'k_study'], ex_g.loc[ex_g['k_study'] == 2, 'study_pure'],
         p_pool_ex_study),
        ('exon_k_ge3_study', 'Exon intervals across >=3 distinct QTL studies', 'exon_interval', 'qtl_studyId',
         'k_study >= 3', ex_g.loc[ex_g['k_study'] >= 3, 'k_study'], ex_g.loc[ex_g['k_study'] >= 3, 'study_pure'],
         p_pool_ex_study),
    ]
    primary_layers = [
        run_poisson_binomial_layer(
            key=k, label=lbl, entity_type=et, unit_type=ut, unit_filter=uf, in_bh_family=True,
            unit_k=uk.to_numpy(), pure_flag=pf.to_numpy(), pool_opp_rate=pp, n_mc=n_mc, seed=seed,
        )
        for (k, lbl, et, ut, uf, uk, pf, pp) in primary_specs
    ]
    qs = bh_adjust([row['P_exact'] for row in primary_layers])
    for row, qv in zip(primary_layers, qs):
        row['q_BH_m7'] = float(qv)

    # --- Two descriptive cross-biosample context strata outside the BH family ---
    context_specs = [
        ('enst_ge2_biosamples_context', 'ENST isoforms observed in >=2 distinct biosample sources (context)',
         'ENST', enst_g.loc[enst_g['k_biosample'] >= 2, 'k_study'], enst_g.loc[enst_g['k_biosample'] >= 2, 'study_pure'],
         p_pool_tx_study),
        ('exon_ge2_biosamples_context', 'Exon intervals observed in >=2 distinct biosample sources (context)',
         'exon_interval', ex_g.loc[ex_g['k_biosample'] >= 2, 'k_study'], ex_g.loc[ex_g['k_biosample'] >= 2, 'study_pure'],
         p_pool_ex_study),
    ]
    context_layers = [
        run_poisson_binomial_layer(
            key=k, label=lbl, entity_type=et, unit_type='qtl_studyId (among entities spanning >=2 biosamples)',
            unit_filter='k_biosample >= 2', in_bh_family=False, unit_k=uk.to_numpy(), pure_flag=pf.to_numpy(),
            pool_opp_rate=pp, n_mc=n_mc, seed=seed,
        )
        for (k, lbl, et, uk, pf, pp) in context_specs
    ]
    all_layers = primary_layers + context_layers

    # --- Summary descriptors ---
    ks_enst = enst_g['k_study']
    ks_ex = ex_g['k_study']
    enst_ge2 = enst_g[enst_g['k_study'] >= 2]
    summary = {
        'n_enst_total': int(len(enst_g)),
        'n_exon_intervals_total': int(len(ex_g)),
        'enst_total_study_units': int(enst_g['k_study'].sum()),
        'exon_total_study_units': int(ex_g['k_study'].sum()),
        'p_pool_tx_study_opp_rate': p_pool_tx_study,
        'p_pool_ex_study_opp_rate': p_pool_ex_study,
        'p_pool_tx_project_opp_rate': p_pool_tx_project,
        'n_tx_study_units_opp': int(round(p_pool_tx_study * enst_g['k_study'].sum())),
        'n_ex_study_units_opp': int(round(p_pool_ex_study * ex_g['k_study'].sum())),
        'enst_study_count_median': float(ks_enst.median()),
        'enst_study_count_q1': float(ks_enst.quantile(0.25)),
        'enst_study_count_q3': float(ks_enst.quantile(0.75)),
        'enst_study_count_mean': float(ks_enst.mean()),
        'enst_study_count_max': int(ks_enst.max()),
        'enst_single_study_n': int((ks_enst == 1).sum()),
        'enst_ge2_study_n': int((ks_enst >= 2).sum()),
        'enst_single_study_pct': 100.0 * float((ks_enst == 1).mean()),
        'enst_ge2_study_pct': 100.0 * float((ks_enst >= 2).mean()),
        'exon_study_count_median': float(ks_ex.median()),
        'exon_study_count_q1': float(ks_ex.quantile(0.25)),
        'exon_study_count_q3': float(ks_ex.quantile(0.75)),
        'exon_study_count_mean': float(ks_ex.mean()),
        'exon_study_count_max': int(ks_ex.max()),
        'exon_single_study_n': int((ks_ex == 1).sum()),
        'exon_ge2_study_n': int((ks_ex >= 2).sum()),
        'exon_single_study_pct': 100.0 * float((ks_ex == 1).mean()),
        'exon_ge2_study_pct': 100.0 * float((ks_ex >= 2).mean()),
        'enst_ge2_study_pure_con_n': int((enst_ge2['sum_opp'] == 0).sum()),
        'enst_ge2_study_pure_opp_n': int((enst_ge2['sum_opp'] == enst_ge2['k_study']).sum()),
        'enst_k_ge2_spanning_ge2_biosamples_n': int((enst_ge2['k_biosample'] >= 2).sum()),
        'enst_k_ge2_spanning_ge2_projects_n': int((enst_ge2['k_project'] >= 2).sum()),
        'enst_k_ge2_median_projects': float(enst_ge2['k_project'].median()),
        'enst_k_ge2_median_biosamples': float(enst_ge2['k_biosample'].median()),
        'enst_within_project_mixed_units': n_proj_units_mixed,
        'enst_within_biosample_mixed_units': n_bs_units_mixed,
        'n_tx_project_units': int(len(proj_units)),
        'n_tx_biosample_units': int(len(bs_units)),
        'exon_mixed_intervals_all_419': int((1 - ex_g['pair_pure']).sum()),
        'exon_mixed_intervals_in_k_ge2': int((1 - ex_g.loc[ex_g['k_study'] >= 2, 'study_pure']).sum()),
    }

    # --- B2: Cross-isoform dual-polarity permutation enrichment ---
    enst_rows = []
    for enst, d in txp.groupby('enst'):
        o = int(d['is_opp'].sum())
        n = len(d)
        enst_rows.append({
            'enst': str(enst), 'geneId': str(d['geneId'].iloc[0]),
            'symbol': sym_of(str(d['geneId'].iloc[0])),
            'all_opp': int(o == n), 'all_con': int(o == 0), 'mixed': int(0 < o < n),
        })
    edf = pd.DataFrame(enst_rows)
    n_label_con = int(edf['all_con'].sum())
    n_label_opp = int(edf['all_opp'].sum())
    n_label_mixed = int(edf['mixed'].sum())
    assert n_label_con + n_label_opp + n_label_mixed == len(edf)
    assert n_label_mixed == 0, 'Dual-polarity permutation assumes zero mixed ENST labels'

    gene_records = []
    for g, d in sorted(edf.groupby('geneId'), key=lambda kv: str(kv[1]['symbol'].iloc[0])):
        n_e = int(len(d))
        nc = int(d['all_con'].sum())
        no = int(d['all_opp'].sum())
        nm = int(d['mixed'].sum())
        is_dual = int(nc > 0 and no > 0)
        gene_records.append({
            'geneId': g, 'symbol': str(d['symbol'].iloc[0]), 'n_enst': n_e,
            'n_pure_con_enst': nc, 'n_pure_opp_enst': no, 'n_mixed_enst': nm,
            'is_dual_polarity': is_dual, 'in_ge2_enst_denominator': int(n_e >= 2),
        })
    gdf = pd.DataFrame(gene_records).sort_values(['n_enst', 'symbol'], ascending=[False, True], kind='mergesort').reset_index(drop=True)
    gene_sizes = gdf['n_enst'].to_numpy(dtype=np.int64)
    is_ge2_mask = gene_sizes >= 2
    n_genes_total = int(len(gene_sizes))
    n_genes_ge2 = int(is_ge2_mask.sum())
    n_genes_single = n_genes_total - n_genes_ge2

    # Pool of binary pure-opposite labels (1 = pure opposite, 0 = pure concordant; mixed asserted 0)
    pool_labels = np.array([1] * n_label_opp + [0] * n_label_con, dtype=np.int64)
    assert len(pool_labels) == len(edf)
    offsets = np.cumsum(np.concatenate([[0], gene_sizes[:-1]]))
    obs_dual_ge2 = int(gdf.loc[gdf['in_ge2_enst_denominator'] == 1, 'is_dual_polarity'].sum())
    obs_dual_all = int(gdf['is_dual_polarity'].sum())

    rng = np.random.default_rng(seed)
    n_perm = DEFAULT_N_PERM
    sim_dual = np.empty(n_perm, dtype=np.int64)
    for b in range(n_perm):
        perm = rng.permutation(pool_labels)
        sums = np.add.reduceat(perm, offsets)
        con_counts = gene_sizes - sums
        dual_flags = ((sums > 0) & (con_counts > 0)).astype(np.int64)
        sim_dual[b] = int(dual_flags[is_ge2_mask].sum())

    n_perm_ge_obs = int((sim_dual >= obs_dual_ge2).sum())
    p_perm = (1.0 + n_perm_ge_obs) / (n_perm + 1.0)
    mc_lo, mc_hi = proportion_confint(n_perm_ge_obs, n_perm, alpha=0.05, method='beta')
    null_mean = float(sim_dual.mean())
    null_sd = float(sim_dual.std(ddof=1))
    pi_lo_cnt = float(np.percentile(sim_dual, 2.5))
    pi_hi_cnt = float(np.percentile(sim_dual, 97.5))
    w_ge2 = wilson_ci(obs_dual_ge2, n_genes_ge2)
    w_all = wilson_ci(obs_dual_all, n_genes_total)
    enst_dist = {str(k): int(v) for k, v in gdf['n_enst'].value_counts().sort_index().items()}

    dual_res = {
        'n_genes_total': n_genes_total,
        'n_genes_ge2_enst': n_genes_ge2,
        'n_genes_single_enst': n_genes_single,
        'enst_per_gene_distribution': enst_dist,
        'n_label_concordant': n_label_con,
        'n_label_opposite': n_label_opp,
        'n_label_mixed': n_label_mixed,
        'n_perm': int(n_perm),
        'seed': int(seed),
        'obs_dual_ge2': obs_dual_ge2,
        'obs_dual_all': obs_dual_all,
        'obs_dual_pct_ge2': 100.0 * obs_dual_ge2 / n_genes_ge2,
        'obs_dual_ci_lo_pct_ge2': 100.0 * w_ge2[0],
        'obs_dual_ci_hi_pct_ge2': 100.0 * w_ge2[1],
        'obs_dual_pct_all': 100.0 * obs_dual_all / n_genes_total,
        'obs_dual_ci_lo_pct_all': 100.0 * w_all[0],
        'obs_dual_ci_hi_pct_all': 100.0 * w_all[1],
        'null_expected_dual_count': null_mean,
        'null_dual_count_sd': null_sd,
        'null_dual_count_pi2_5': pi_lo_cnt,
        'null_dual_count_pi97_5': pi_hi_cnt,
        'null_expected_dual_pct_ge2': 100.0 * null_mean / n_genes_ge2,
        'null_dual_pct_pi2_5_ge2': 100.0 * pi_lo_cnt / n_genes_ge2,
        'null_dual_pct_pi97_5_ge2': 100.0 * pi_hi_cnt / n_genes_ge2,
        'null_expected_dual_pct_all': 100.0 * null_mean / n_genes_total,
        'excess_dual_count_over_null': obs_dual_ge2 - null_mean,
        'excess_dual_pp_ge2_over_null': 100.0 * (obs_dual_ge2 - null_mean) / n_genes_ge2,
        'fold_enrichment_dual_count': obs_dual_ge2 / null_mean,
        'n_perm_dual_ge_obs': n_perm_ge_obs,
        'P_perm_phispson_smyth': float(p_perm),
        'P_perm_mc_ci_lo': float(mc_lo),
        'P_perm_mc_ci_hi': float(mc_hi),
    }

    # --- Export S11 CSV tables (new filenames only; no legacy CSV schema changed) ---
    layers_rows = []
    for r in all_layers:
        row = {k: ('' if v is None else v) for k, v in r.items()}
        layers_rows.append(row)
    pd.DataFrame(layers_rows).to_csv(tdir / 'esm_table_s11a_cross_study_tests.csv', index=False)

    dual_summary_rows = [
        {'metric': 'genes_total_with_tx', 'value': n_genes_total, 'ci_or_null_low': '', 'ci_or_null_high': '', 'interval_type': 'count'},
        {'metric': 'genes_ge2_enst_denominator', 'value': n_genes_ge2, 'ci_or_null_low': '', 'ci_or_null_high': '', 'interval_type': 'count'},
        {'metric': 'genes_single_enst_structural_exclusion_from_ge2', 'value': n_genes_single, 'ci_or_null_low': '', 'ci_or_null_high': '', 'interval_type': 'count'},
        {'metric': 'obs_dual_count_ge2', 'value': obs_dual_ge2, 'ci_or_null_low': '', 'ci_or_null_high': '', 'interval_type': 'count'},
        {'metric': 'obs_dual_pct_ge2', 'value': dual_res['obs_dual_pct_ge2'], 'ci_or_null_low': dual_res['obs_dual_ci_lo_pct_ge2'], 'ci_or_null_high': dual_res['obs_dual_ci_hi_pct_ge2'], 'interval_type': 'Wilson 95% CI (%)'},
        {'metric': 'obs_dual_count_all94', 'value': obs_dual_all, 'ci_or_null_low': '', 'ci_or_null_high': '', 'interval_type': 'count'},
        {'metric': 'obs_dual_pct_all94', 'value': dual_res['obs_dual_pct_all'], 'ci_or_null_low': dual_res['obs_dual_ci_lo_pct_all'], 'ci_or_null_high': dual_res['obs_dual_ci_hi_pct_all'], 'interval_type': 'Wilson 95% CI (%)'},
        {'metric': 'null_expected_dual_count', 'value': null_mean, 'ci_or_null_low': pi_lo_cnt, 'ci_or_null_high': pi_hi_cnt, 'interval_type': 'Permutation null mean and 95% central prediction interval (counts)'},
        {'metric': 'null_dual_count_sd', 'value': null_sd, 'ci_or_null_low': '', 'ci_or_null_high': '', 'interval_type': 'SD'},
        {'metric': 'null_expected_dual_pct_ge2', 'value': dual_res['null_expected_dual_pct_ge2'], 'ci_or_null_low': dual_res['null_dual_pct_pi2_5_ge2'], 'ci_or_null_high': dual_res['null_dual_pct_pi97_5_ge2'], 'interval_type': 'Expected dual % of 42 genes and 95% central prediction interval (%)'},
        {'metric': 'fold_enrichment_dual_count', 'value': dual_res['fold_enrichment_dual_count'], 'ci_or_null_low': '', 'ci_or_null_high': '', 'interval_type': 'Observed / expected dual count'},
        {'metric': 'excess_dual_pp_ge2_over_null', 'value': dual_res['excess_dual_pp_ge2_over_null'], 'ci_or_null_low': '', 'ci_or_null_high': '', 'interval_type': 'Observed minus null-expected dual rate (percentage points)'},
        {'metric': 'n_perm_replicates', 'value': n_perm, 'ci_or_null_low': '', 'ci_or_null_high': '', 'interval_type': 'Permutation count'},
        {'metric': 'n_perm_dual_ge_observed', 'value': n_perm_ge_obs, 'ci_or_null_low': '', 'ci_or_null_high': '', 'interval_type': 'Upper-tail exceedance count'},
        {'metric': 'P_perm_phispson_smyth', 'value': p_perm, 'ci_or_null_low': float(mc_lo), 'ci_or_null_high': float(mc_hi), 'interval_type': 'One-sided Phipson-Smyth P; Clopper-Pearson 95% CI of exceedance probability'},
    ]
    pd.DataFrame(dual_summary_rows).to_csv(tdir / 'esm_table_s11b_dual_enrichment_summary.csv', index=False)
    gdf_out = gdf.sort_values('symbol', kind='mergesort').reset_index(drop=True)
    gdf_out.to_csv(tdir / 'esm_table_s11c_dual_gene_status_94.csv', index=False)

    ent_rows = []
    for enst, r in enst_g.iterrows():
        ent_rows.append({
            'entity_type': 'ENST', 'entity_id': enst, 'geneId': str(r['geneId']), 'symbol': sym_of(str(r['geneId'])),
            'n_qtl_studies': int(r['k_study']), 'n_projects': int(r['k_project']), 'n_biosamples': int(r['k_biosample']),
            'n_pairs': int(r['n_pairs']), 'pair_pure': int(r['pair_pure']), 'study_pure': int(r['study_pure']),
            'pure_concordant': int(r['sum_opp'] == 0), 'pure_opposite': int(r['sum_opp'] == r['k_study']),
        })
    for iid, r in ex_g.iterrows():
        ent_rows.append({
            'entity_type': 'exon_interval', 'entity_id': iid, 'geneId': str(r['geneId']), 'symbol': sym_of(str(r['geneId'])),
            'n_qtl_studies': int(r['k_study']), 'n_projects': int(r['k_project']), 'n_biosamples': int(r['k_biosample']),
            'n_pairs': int(r['n_pairs']), 'pair_pure': int(r['pair_pure']), 'study_pure': int(r['study_pure']),
            'pure_concordant': int(r['sum_opp'] == 0), 'pure_opposite': int(r['sum_opp'] == r['k_study']),
        })
    pd.DataFrame(ent_rows).to_csv(tdir / 'esm_table_s11d_entity_study_purity_581.csv', index=False)

    return {
        'null_model': {
            'mc_replicates': int(n_mc),
            'seed': int(seed),
            'bh_family_m': 7,
            'exact_method': 'Exact Poisson-binomial convolution on pure-count probabilities r_k = p_pool^k + (1 - p_pool)^k (upper tail P(Y >= y_obs))',
            'mc_method': 'Parametric Monte Carlo simulation from the same Poisson-binomial null with Phipson-Smyth correction (1 + #{Y_sim >= y_obs}) / (N_mc + 1)',
        },
        'summary': summary,
        'layers': all_layers,
        'dual_polarity': dual_res,
    }


def _connected_component_count(entities: list, items_fn) -> int:
    """Count connected components under shared-item union (deterministic union-find)."""
    parent = {e: e for e in entities}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    item_owner = {}
    for e in entities:
        for s in sorted(items_fn(e)):
            if s in item_owner:
                ra, rb = find(e), find(item_owner[s])
                if ra != rb:
                    parent[rb] = ra
            else:
                item_owner[s] = e
    roots = {find(e) for e in entities}
    return len(roots)


def compute_cross_study_robustness(
    pairs: pd.DataFrame,
    txp: pd.DataFrame,
    tdir: Path,
    n_perm: int = DEFAULT_N_PERM,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Cross-platform Olink-SomaScan concordance, locus independence, and robustness benchmarks.

    Exports Table S12 source CSVs:
      - esm_table_s12a_cross_platform_concordance.csv (5 rows)
      - esm_table_s12b_locus_independence.csv (3 rows)
      - esm_table_s12c_cross_study_robustness_effect_sizes.csv (4 rows)
    """
    from scipy import optimize, special, stats as scipy_stats

    tdir = Path(tdir)
    tdir.mkdir(parents=True, exist_ok=True)

    # ---- 1. Cross-platform pQTL directional concordance ----
    per_sp = pairs.groupby(['studyId', 'pqtl_projectId'], as_index=False).agg(
        is_opp=('is_opp', 'first'),
        n_opp_vals=('is_opp', 'nunique'),
        mol_class=('mol_class', 'first'),
        pqtl_studyId=('pqtl_studyId', 'first'),
    )
    assert int(per_sp['n_opp_vals'].max()) == 1, 'is_opp varies within (studyId, pqtl_projectId)'
    piv = per_sp.pivot(index='studyId', columns='pqtl_projectId', values='is_opp')
    both = piv[['UKB_PPP_EUR', 'Sun_2018']].dropna()
    cls_map = per_sp.drop_duplicates('studyId').set_index('studyId')['mol_class']
    n_dual_pqtl = int((pairs.groupby('studyId')['pqtl_studyId'].nunique() > 1).sum())

    agree_mask = both['UKB_PPP_EUR'] == both['Sun_2018']
    n_agree = int(agree_mask.sum())
    n_tot = int(len(both))
    lo_c, hi_c = wilson_ci(n_agree, n_tot)
    p_binom = float(scipy_stats.binomtest(n_agree, n_tot, p=0.5, alternative='greater').pvalue)
    n_both_con = int(((both['UKB_PPP_EUR'] == 0) & (both['Sun_2018'] == 0)).sum())
    n_both_opp = int(((both['UKB_PPP_EUR'] == 1) & (both['Sun_2018'] == 1)).sum())

    s12a_rows = [{
        'stratum': 'All dual-platform signals',
        'n_agree': n_agree, 'n_paired': n_tot,
        'pct': 100.0 * n_agree / n_tot,
        'wilson_ci_lo_pct': 100.0 * lo_c, 'wilson_ci_hi_pct': 100.0 * hi_c,
        'P_exact_binomial_p0_5': p_binom,
        'note': 'Single pre-specified cross-platform test (m = 1, outside BH families)',
    }]
    by_class = []
    for cls in ['gene_level_ge', 'tx_isoform', 'exon', 'eqtl_other']:
        idx = cls_map.loc[both.index]
        sub = both[idx == cls]
        n_c = int(len(sub))
        n_a = int((sub['UKB_PPP_EUR'] == sub['Sun_2018']).sum())
        l_c, h_c = wilson_ci(n_a, n_c)
        s12a_rows.append({
            'stratum': cls,
            'n_agree': n_a, 'n_paired': n_c,
            'pct': 100.0 * n_a / n_c if n_c else None,
            'wilson_ci_lo_pct': 100.0 * l_c if n_c else None,
            'wilson_ci_hi_pct': 100.0 * h_c if n_c else None,
            'P_exact_binomial_p0_5': None,
            'note': 'Descriptive stratum breakdown of the single overall test',
        })
        by_class.append({
            'mol_class': cls, 'n_agree': n_a, 'n': n_c,
            'pct': 100.0 * n_a / n_c if n_c else None,
            'ci_lo_pct': 100.0 * l_c if n_c else None,
            'ci_hi_pct': 100.0 * h_c if n_c else None,
        })
    pd.DataFrame(s12a_rows).to_csv(tdir / 'esm_table_s12a_cross_platform_concordance.csv', index=False)

    # ---- 2. Locus independence via connected components ----
    enst_leads = txp.groupby('enst')['leadLocusId'].apply(set).to_dict()
    enst_gwas = txp.groupby('enst')['leftLocusId'].apply(set).to_dict()
    tx_st = txp.groupby(['enst', 'studyId'], as_index=False).agg(is_opp=('is_opp', 'first'))
    enst_k = tx_st.groupby('enst')['studyId'].count()
    k2_ensts = sorted(enst_k[enst_k >= 2].index.tolist())

    enst_gene = txp.groupby('enst')['geneId'].first().to_dict()
    enst_dir = tx_st.groupby('enst')['is_opp'].first().to_dict()
    gene_ensts: dict[str, list[str]] = {}
    for e in sorted(enst_gene):
        gene_ensts.setdefault(str(enst_gene[e]), []).append(str(e))

    m42 = sorted([g for g, es in gene_ensts.items() if len(es) >= 2])
    dual34 = sorted([g for g in m42 if len({int(enst_dir[e]) for e in gene_ensts[g]}) == 2])
    g_leads = {g: set().union(*[enst_leads[e] for e in gene_ensts[g]]) for g in m42}
    g_gwas = {g: set(txp.loc[txp['geneId'] == g, 'leftLocusId'].astype(str)) for g in m42}
    enst_leads_s = {e: set(v) for e, v in enst_leads.items()}
    enst_gwas_s = {e: set(v) for e, v in enst_gwas.items()}

    s12b_rows = []
    li_out = {}
    configs = [
        ('cross_study_ensts', 'Cross-study ENSTs (k_study >= 2)', k2_ensts,
         lambda e: enst_leads_s[e], lambda e: enst_gwas_s[e], len(k2_ensts), len(k2_ensts)),
        ('multi_enst_genes', 'Multi-ENST genes (B2 primary denominator)', m42,
         lambda g: g_leads[g], lambda g: g_gwas[g], len(m42), len(m42)),
        ('dual_genes', 'Dual-polarity genes (B2 observed dual)', dual34,
         lambda g: g_leads[g], lambda g: g_gwas[g], len(dual34), len(dual34)),
    ]
    for key, label, ents, lf, gf, exp_ll, exp_gw in configs:
        ents = list(ents)
        n_e = len(ents)
        ll_n = _connected_component_count(ents, lf)
        gw_n = _connected_component_count(ents, gf)
        un_n = _connected_component_count(ents, lambda x: lf(x) | gf(x))
        if key == 'cross_study_ensts':
            n_genes_val = int(len({enst_gene[e] for e in ents}))
        else:
            n_genes_val = int(n_e)
        s12b_rows.append({
            'stratum': label, 'n_entities': n_e, 'n_distinct_geneIds': n_genes_val,
            'leadLocusId_clusters': ll_n, 'gwas_anchor_clusters': gw_n, 'union_graph_clusters': un_n,
        })
        li_out[key] = {
            'label': label, 'n_entities': n_e, 'n_distinct_geneIds': n_genes_val,
            'leadLocusId_clusters': ll_n, 'gwas_anchor_clusters': gw_n, 'union_graph_clusters': un_n,
        }
    pd.DataFrame(s12b_rows).to_csv(tdir / 'esm_table_s12b_locus_independence.csv', index=False)

    # ---- 3. Non-parametric label permutation on ENST study slots ----
    enst_st = tx_st.groupby('enst')['is_opp'].apply(lambda s: np.array(sorted(s), dtype=int)).to_dict()
    ensts_sorted = sorted(enst_st)
    ks = np.array([len(enst_st[e]) for e in ensts_sorted], dtype=int)
    labels_flat = np.concatenate([enst_st[e] for e in ensts_sorted])
    offsets = np.concatenate([[0], np.cumsum(ks)[:-1]])
    k2_mask = ks >= 2

    obs_sum = np.add.reduceat(labels_flat, offsets)
    obs_pure_k2 = int(np.sum((obs_sum[k2_mask] == 0) | (obs_sum[k2_mask] == ks[k2_mask])))
    obs_conc_pairs = 0
    obs_tot_pairs = 0
    for e in k2_ensts:
        v = enst_st[e]
        k = len(v)
        c1 = int(v.sum())
        obs_conc_pairs += (c1 * (c1 - 1) // 2) + ((k - c1) * (k - c1 - 1) // 2)
        obs_tot_pairs += k * (k - 1) // 2

    rng = np.random.default_rng(seed)
    pure_k2_sim = np.empty(n_perm, dtype=int)
    conc_pairs_sim = np.empty(n_perm, dtype=float)
    for b in range(n_perm):
        perm = rng.permutation(labels_flat)
        s = np.add.reduceat(perm, offsets)
        pure_mask = (s == 0) | (s == ks)
        pure_k2_sim[b] = pure_mask[k2_mask].sum()
        c_part = (s[k2_mask] * (s[k2_mask] - 1) // 2) + (
            (ks[k2_mask] - s[k2_mask]) * (ks[k2_mask] - s[k2_mask] - 1) // 2
        )
        conc_pairs_sim[b] = c_part.sum() / obs_tot_pairs

    n_exc_pure = int(np.sum(pure_k2_sim >= obs_pure_k2))
    p_perm_pure = (1.0 + n_exc_pure) / (n_perm + 1.0)
    obs_conc_rate = obs_conc_pairs / obs_tot_pairs
    p_pool = float(labels_flat.sum() / len(labels_flat))
    exp_conc_rate = p_pool ** 2 + (1.0 - p_pool) ** 2
    n_exc_conc = int(np.sum(conc_pairs_sim >= obs_conc_rate - 1e-15))
    p_perm_conc = (1.0 + n_exc_conc) / (n_perm + 1.0)
    c_lo, c_hi = wilson_ci(obs_conc_pairs, obs_tot_pairs)
    pi_pure = [float(x) for x in np.percentile(pure_k2_sim, [2.5, 97.5])]
    pi_conc = [float(x) for x in np.percentile(conc_pairs_sim, [2.5, 97.5])]

    # ---- 4. Beta-binomial ICC (effect-size model for intracluster correlation) ----
    # All ENSTs are pure (x_j = 0 or k_j), so the boundary rho -> 1 limit is exact:
    # P(x=0) = 1 - pi, P(x=k) = pi with no mixed outcomes; MLE pi = n_opp_enst / n_enst, rho = 1.
    x_arr = np.array([int(enst_st[e].sum()) for e in ensts_sorted], dtype=float)
    k_arr = np.array([len(enst_st[e]) for e in ensts_sorted], dtype=float)
    n_enst_tot = int(len(k_arr))
    assert bool(np.all((x_arr == 0) | (x_arr == k_arr))), 'Mixed ENST encountered in beta-binomial limit MLE'
    n_opp_enst = int(np.sum(x_arr == k_arr))
    n_con_enst = int(np.sum(x_arr == 0))
    p_bound = n_opp_enst / n_enst_tot
    ll_rho1 = n_con_enst * math.log(1.0 - p_bound) + n_opp_enst * math.log(p_bound)
    nll_star = -ll_rho1
    comb_log = special.gammaln(k_arr + 1) - special.gammaln(x_arr + 1) - special.gammaln(k_arr - x_arr + 1)

    def neg_ll_given_rho_mean(rho: float, p_m: float) -> float:
        if rho >= 1.0 - 1e-12:
            return nll_star + 0.0 if abs(p_m - p_bound) < 1e-12 else -(
                float(np.sum(np.where(x_arr == 0, np.log(1.0 - p_m), 0.0)))
                + float(np.sum(np.where(x_arr == k_arr, np.log(p_m), 0.0)))
            )
        m0 = 1.0 / rho - 1.0
        a0, b0 = m0 * p_m, m0 * (1.0 - p_m)
        return -float(np.sum(comb_log + special.betaln(x_arr + a0, k_arr - x_arr + b0) - special.betaln(a0, b0)))

    def prof_nll(rho: float) -> float:
        if rho >= 1.0 - 1e-12:
            return nll_star
        r = optimize.minimize_scalar(
            lambda lm: neg_ll_given_rho_mean(rho, 1.0 / (1.0 + math.exp(-lm))),
            bounds=(-4.0, 4.0), method='bounded', options={'xatol': 1e-13},
        )
        return float(r.fun)

    thresh = nll_star + 0.5 * float(scipy_stats.chi2.ppf(0.95, 1))
    root_lo = float(optimize.brentq(lambda r: prof_nll(r) - thresh, 0.5, 0.999999, xtol=1e-12))

    s12c_rows = [
        {
            'benchmark': 'Non-parametric label permutation: pure ENSTs (k_study >= 2)',
            'observed': f'{obs_pure_k2}/{len(k2_ensts)} pure',
            'null_reference': f'{float(pure_k2_sim.mean()):.2f} expected (95% PI {int(pi_pure[0])}-{int(pi_pure[1])})',
            'effect_size': f'{(obs_pure_k2 - float(pure_k2_sim.mean())) / len(k2_ensts) * 100.0:+.2f} pp over simulated mean',
            'P_value': p_perm_pure,
            'method': f'Permuting {len(labels_flat)} study-level labels across fixed ENST slots, {n_perm} permutations, Phipson-Smyth (seed {seed})',
        },
        {
            'benchmark': 'Pairwise cross-study directional agreement (k_study >= 2 ENSTs)',
            'observed': f'{obs_conc_pairs}/{obs_tot_pairs} ({100.0 * obs_conc_rate:.2f}%)',
            'null_reference': f'{100.0 * exp_conc_rate:.2f}% under independent pool p = {p_pool:.4f}',
            'effect_size': f'{(obs_conc_rate - exp_conc_rate) * 100.0:+.2f} pp',
            'P_value': p_perm_conc,
            'method': f'Same non-parametric label permutation; Wilson 95% CI {100.0 * c_lo:.2f}-{100.0 * c_hi:.2f}% (descriptive)',
        },
        {
            'benchmark': 'Beta-binomial intraclass correlation (ICC rho, all ENSTs)',
            'observed': '1.000 (boundary MLE)',
            'null_reference': f'Cross-ENST equal-weight marginal opposite fraction pi = {p_bound:.4f} ({n_opp_enst}/{n_enst_tot})',
            'effect_size': f'ICC rho = 1.000 (profile-LR 95% CI {round(root_lo, 4):.3f}-1.000)',
            'P_value': None,
            'method': 'Profile likelihood-ratio 95% CI (chi-square df=1 threshold); descriptive effect-size model, not a null test of label exchangeability',
        },
        {
            'benchmark': 'Cross-platform Olink-SomaScan concordance (50 dual-platform signals)',
            'observed': f'{n_agree}/{n_tot} ({100.0 * n_agree / n_tot:.2f}%)',
            'null_reference': '50.00% random agreement baseline',
            'effect_size': f'Observed proportion {100.0 * n_agree / n_tot:.2f}% (Wilson 95% CI {100.0 * lo_c:.2f}-{100.0 * hi_c:.2f}%)',
            'P_value': p_binom,
            'method': 'One-sided exact binomial test H0: concordance <= 0.5; single pre-specified test (m = 1, outside BH families)',
        },
    ]
    pd.DataFrame(s12c_rows).to_csv(tdir / 'esm_table_s12c_cross_study_robustness_effect_sizes.csv', index=False)

    return {
        'meta': {
            'seed': int(seed),
            'n_perm': int(n_perm),
            'olink_project': 'UKB_PPP_EUR',
            'soma_project': 'Sun_2018',
            'null_platform_consistency': 0.5,
            'bh_note': 'Cross-platform exact binomial test is a single pre-specified test (m = 1) outside existing BH families.',
        },
        'cross_platform': {
            'n_dual_pqtl_study_signals': n_dual_pqtl,
            'n_dual_platform_signals': n_tot,
            'n_agree': n_agree,
            'agree_pct': 100.0 * n_agree / n_tot,
            'ci_lo_pct': 100.0 * lo_c,
            'ci_hi_pct': 100.0 * hi_c,
            'n_both_concordant': n_both_con,
            'n_both_opposite': n_both_opp,
            'P_exact_binomial_vs_half': p_binom,
            'by_class': by_class,
        },
        'locus_independence': li_out,
        'cross_study_nonparam': {
            'n_slots_tx_study': int(len(labels_flat)),
            'n_opp_slots': int(labels_flat.sum()),
            'pool_opp_rate': p_pool,
            'k2_n_ensts': int(k2_mask.sum()),
            'obs_pure_k2': obs_pure_k2,
            'sim_expected_pure_k2': float(pure_k2_sim.mean()),
            'sim_pi2_5_pure_k2': pi_pure[0],
            'sim_pi97_5_pure_k2': pi_pure[1],
            'n_perm_pure_ge_obs': n_exc_pure,
            'P_perm_pure_ps': p_perm_pure,
            'obs_conc_pairs': int(obs_conc_pairs),
            'tot_study_pairs_k2': int(obs_tot_pairs),
            'obs_conc_pair_rate': obs_conc_rate,
            'obs_conc_pair_ci_lo_pct': 100.0 * c_lo,
            'obs_conc_pair_ci_hi_pct': 100.0 * c_hi,
            'null_expected_conc_pair_rate': exp_conc_rate,
            'null_expected_conc_pair_pct': 100.0 * exp_conc_rate,
            'excess_conc_pair_pp': (obs_conc_rate - exp_conc_rate) * 100.0,
            'sim_mean_conc_pair_rate': float(conc_pairs_sim.mean()),
            'sim_pi2_5_conc_pair_rate': pi_conc[0],
            'sim_pi97_5_conc_pair_rate': pi_conc[1],
            'n_perm_conc_ge_obs': n_exc_conc,
            'P_perm_conc_ps': p_perm_conc,
        },
        'beta_binomial_icc': {
            'n_ensts': n_enst_tot,
            'n_pure_concordant_ensts': n_con_enst,
            'n_pure_opposite_ensts': n_opp_enst,
            'mle_mean_pi': p_bound,
            'mle_icc_rho': 1.0,
            'profile_lr_ci_lo': round(root_lo, 6),
            'profile_lr_ci_hi': 1.0,
            'neg_log_lik_at_mle': nll_star,
            'ci_method': 'Profile likelihood-ratio 95% CI with boundary limit likelihood at rho = 1 (exact for all-pure ENSTs); rounded to 6 decimals for deterministic cross-platform serialization',
            'role': 'Effect-size estimate of intraclass directional correlation across studies, not a null test against label exchangeability',
        },
    }
