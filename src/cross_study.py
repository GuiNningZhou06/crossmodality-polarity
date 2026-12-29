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
