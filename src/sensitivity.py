"""Study-signal-level and cluster-robust sensitivity analyses (integrated into run_all.py).

All functions here are pure, deterministic and parameterised (no absolute local paths).
They compute:
1. Pair-design and sign-metric diagnostics (pQTL project counts, pQTL studies per signal/ENST,
   anchor-relative sign cancellation across GWAS credible sets).
2. Cluster-robust logistic models (clusters: project, biosample or gene) for the primary
   non-ge versus pure gene-level comparison.
3. Study-signal-level per-gene mutually exclusive tests (family m = 141), alongside the
   descriptive pair-level per-gene tests so both units are explicitly separated.
4. Symmetric translation-fate comparisons at ENST-entity and study-level tx-signal levels
   (non-PC vs PC; non-canonical vs canonical within PC; truncated <80% vs >=80% within PC),
   with gene-clustered robust variance and BH adjustment within each m = 3 family, plus an
   explicitly labelled supplementary NMD-biotype contrast.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .stats_utils import bh_adjust, fisher_2x2


def cluster_logit(df: pd.DataFrame, ycol: str, group_col: str, cluster_col: str) -> dict:
    """Fit a binomial GLM with sandwich cluster-robust variance (z-based 95% Wald CI)."""
    X = sm.add_constant(df[group_col].astype(float))
    y = df[ycol].astype(float)
    model = sm.GLM(y, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": df[cluster_col]}
    )
    b = float(model.params.iloc[1])
    lo, hi = float(model.conf_int().iloc[1, 0]), float(model.conf_int().iloc[1, 1])
    return {
        "OR": math.exp(b),
        "ci_lo": math.exp(lo),
        "ci_hi": math.exp(hi),
        "P": float(model.pvalues.iloc[1]),
        "n": int(len(df)),
        "n_clusters": int(df[cluster_col].nunique()),
        "cluster_col": str(cluster_col),
    }


def collapse_study_signals(pairs: pd.DataFrame) -> pd.DataFrame:
    """Collapse to one row per (studyId, leadLocusId) with uniqueness assertions."""
    keys = ["studyId", "leadLocusId"]
    for col in ["is_opp", "mol_class", "geneId", "projectId", "biosampleId"]:
        nun = pairs.groupby(keys)[col].nunique()
        if (nun != 1).any():
            raise AssertionError(f"Column {col} is not invariant within study signal {keys}")
    return (
        pairs.groupby(keys, sort=True)
        .agg(
            geneId=("geneId", "first"),
            projectId=("projectId", "first"),
            biosampleId=("biosampleId", "first"),
            mol_class=("mol_class", "first"),
            is_opp=("is_opp", "first"),
        )
        .reset_index()
    )


def _tf_comparison(df: pd.DataFrame, group_col: str, label: str, key: str, cluster_col: str = "geneId") -> dict:
    sub = df[[group_col, "is_opp", cluster_col]].copy()
    g1 = sub[sub[group_col] == 1]
    g0 = sub[sub[group_col] == 0]
    a, b = int(g1["is_opp"].sum()), int(len(g1) - g1["is_opp"].sum())
    c, d = int(g0["is_opp"].sum()), int(len(g0) - g0["is_opp"].sum())
    f = fisher_2x2(a, b, c, d)
    cl = cluster_logit(sub, "is_opp", group_col, cluster_col)
    return {
        "label": label,
        "key": key,
        "a": f["a"], "b": f["b"], "c": f["c"], "d": f["d"],
        "n1": f["n1"], "n2": f["n2"], "pct1": f["pct1"], "pct2": f["pct2"],
        "OR_fisher": f["OR_report"], "lo_fisher": f["lo_report"], "hi_fisher": f["hi_report"],
        "zero_cell_corrected": f["zero_cell_corrected"],
        "P_fisher": f["P"],
        "OR_cluster": cl["OR"], "ci_lo_cluster": cl["ci_lo"], "ci_hi_cluster": cl["ci_hi"],
        "P_cluster": cl["P"], "n_clusters": cl["n_clusters"],
    }


def _add_bh_family(rows: list[dict]) -> None:
    qf = bh_adjust([r["P_fisher"] for r in rows])
    qc = bh_adjust([r["P_cluster"] for r in rows])
    for r, fq, cq in zip(rows, qf, qc):
        r["q_fisher_BH"] = float(fq)
        r["q_cluster_BH"] = float(cq)
        r["BH_family_size"] = len(rows)


def compute_sensitivity(pairs: pd.DataFrame, tx_map: dict, syms: dict, tdir) -> dict:
    """Run all study-signal and cluster-robust analyses and write Table S10 CSVs and Table 3 CSVs."""
    from pathlib import Path

    tdir = Path(tdir)
    tdir.mkdir(parents=True, exist_ok=True)
    sig = collapse_study_signals(pairs)

    # ---------- 1. Design and sign-metric diagnostics ----------
    n_signals = int(len(sig))
    n_unique_study = int(pairs["studyId"].nunique())
    n_unique_qtl_cs = int(pairs["leadLocusId"].nunique())
    assert n_signals == n_unique_study == n_unique_qtl_cs

    pqtl_per_sig = pairs.groupby(["studyId", "leadLocusId"])["pqtl_studyId"].nunique()
    sig_anch = pairs.groupby(["studyId", "leadLocusId"]).agg(
        n_pairs=("is_opp", "size"),
        n_left_cs=("leftLocusId", "nunique"),
        n_qtl_r=("qtl_r", "nunique"),
        n_pqtl_r=("pqtl_r", "nunique"),
        opp_any=("is_opp", "sum"),
    )
    assert (sig_anch["n_pairs"] == sig_anch["n_left_cs"]).all()
    is_opp_nun = pairs.groupby(["studyId", "leadLocusId"])["is_opp"].nunique()
    assert int(is_opp_nun.max()) == 1

    tx_pairs = pairs[pairs["mol_class"] == "tx_isoform"].copy()
    pqtl_per_enst = tx_pairs.groupby(["geneId", "traitFromSource"])["pqtl_studyId"].nunique()

    proj_grp = pairs.groupby("pqtl_projectId")
    pqtl_proj_summary = [
        {
            "pqtl_projectId": str(k),
            "n_pqtl_studies": int(d["pqtl_studyId"].nunique()),
            "n_pairs": int(len(d)),
            "pct_pairs": float(100.0 * len(d) / len(pairs)),
        }
        for k, d in proj_grp
    ]
    pqtl_proj_summary.sort(key=lambda r: -r["n_pairs"])

    design = {
        "n_signals": n_signals,
        "n_unique_study_ids": n_unique_study,
        "n_unique_qtl_lead_cs": n_unique_qtl_cs,
        "n_gwas_lead_cs_anchors": int(pairs["leftLocusId"].nunique()),
        "signals_with_one_pqtl_study": int((pqtl_per_sig == 1).sum()),
        "signals_with_two_pqtl_studies": int((pqtl_per_sig == 2).sum()),
        "signals_other_pqtl_counts": int(((pqtl_per_sig != 1) & (pqtl_per_sig != 2)).sum()),
        "pct_signals_one_pqtl_study": float(100.0 * (pqtl_per_sig == 1).sum() / n_signals),
        "enst_with_one_pqtl_study": int((pqtl_per_enst == 1).sum()),
        "enst_with_two_pqtl_studies": int((pqtl_per_enst == 2).sum()),
        "signals_with_multiple_qtl_r_values": int((sig_anch["n_qtl_r"] > 1).sum()),
        "signals_with_multiple_pqtl_r_values": int((sig_anch["n_pqtl_r"] > 1).sum()),
        "max_pairs_or_gwas_anchors_per_signal": int(sig_anch["n_pairs"].max()),
        "pair_count_equals_distinct_left_cs_for_all_signals": True,
        "is_opp_invariant_within_all_signals": True,
        "n_pqtl_projects": int(len(pqtl_proj_summary)),
        "pqtl_project_summary": pqtl_proj_summary,
        "n_distinct_pqtl_studies_total": int(pairs["pqtl_studyId"].nunique()),
    }

    # ---------- 2. Primary comparison under cluster-robust variance ----------
    primary = sig.copy()
    primary["group_non_ge"] = (primary["mol_class"] != "gene_level_ge").astype(int)
    primary_cluster = []
    for cl_col, label in [("projectId", "project"), ("biosampleId", "biosample"), ("geneId", "gene")]:
        r = cluster_logit(primary, "is_opp", "group_non_ge", cl_col)
        r["cluster_label"] = label
        primary_cluster.append(r)
    a = int(primary.loc[primary["group_non_ge"] == 1, "is_opp"].sum())
    b = int((primary["group_non_ge"] == 1).sum()) - a
    c = int(primary.loc[primary["group_non_ge"] == 0, "is_opp"].sum())
    d = int((primary["group_non_ge"] == 0).sum()) - c
    f_prim = fisher_2x2(a, b, c, d)
    primary_unclustered = {
        "OR": f_prim["OR_report"], "ci_lo": f_prim["lo_report"], "ci_hi": f_prim["hi_report"], "P": f_prim["P"]
    }

    # ---------- 3. Per-gene tests: study-signal level (inferential family m=141) vs pair-level (descriptive) ----------
    prow = {}
    for g, sub in pairs.groupby("geneId"):
        ge = sub[sub["mol_class"] == "gene_level_ge"]
        ng = sub[sub["mol_class"] != "gene_level_ge"]
        prow[g] = {
            "n_naive": int(len(sub)), "opp_naive": int(sub["is_opp"].sum()),
            "n_ge": int(len(ge)), "opp_ge": int(ge["is_opp"].sum()),
            "n_ng": int(len(ng)), "opp_ng": int(ng["is_opp"].sum()),
        }

    gene_rows = []
    for g, sub in sig.groupby("geneId"):
        ge = sub[sub["mol_class"] == "gene_level_ge"]
        ng = sub[sub["mol_class"] != "gene_level_ge"]
        n_ge_s, opp_ge_s = int(len(ge)), int(ge["is_opp"].sum())
        n_ng_s, opp_ng_s = int(len(ng)), int(ng["is_opp"].sum())
        pr = prow[g]
        row = {
            "geneId": str(g), "symbol": str(syms.get(g, g)),
            "n_ge_sig": n_ge_s, "opp_ge_sig": opp_ge_s,
            "pct_ge_sig": (100.0 * opp_ge_s / n_ge_s) if n_ge_s else float("nan"),
            "n_ng_sig": n_ng_s, "opp_ng_sig": opp_ng_s,
            "pct_ng_sig": (100.0 * opp_ng_s / n_ng_s) if n_ng_s else float("nan"),
        }
        if n_ge_s and n_ng_s:
            fs = fisher_2x2(opp_ng_s, n_ng_s - opp_ng_s, opp_ge_s, n_ge_s - opp_ge_s)
            row["OR_sig"] = fs["OR_report"]
            row["lo_sig"] = fs["lo_report"]
            row["hi_sig"] = fs["hi_report"]
            row["zero_cell_sig"] = fs["zero_cell_corrected"]
            row["P_sig"] = fs["P"]
            row["sig_higher_layer"] = (
                "non_ge_higher" if (opp_ng_s / n_ng_s) > (opp_ge_s / n_ge_s) else
                ("ge_higher" if (opp_ge_s / n_ge_s) > (opp_ng_s / n_ng_s) else "equal")
            )
        else:
            row["OR_sig"] = row["lo_sig"] = row["hi_sig"] = row["P_sig"] = float("nan")
            row["zero_cell_sig"] = False
            row["sig_higher_layer"] = "not_testable"
        row.update({
            "n_ge_pair": pr["n_ge"], "opp_ge_pair": pr["opp_ge"],
            "n_ng_pair": pr["n_ng"], "opp_ng_pair": pr["opp_ng"],
            "n_naive_pair": pr["n_naive"], "opp_naive_pair": pr["opp_naive"],
        })
        if pr["n_ge"] and pr["n_ng"]:
            fp = fisher_2x2(pr["opp_ng"], pr["n_ng"] - pr["opp_ng"], pr["opp_ge"], pr["n_ge"] - pr["opp_ge"])
            row["P_pair"] = fp["P"]
        else:
            row["P_pair"] = float("nan")
        gene_rows.append(row)

    gdf = pd.DataFrame(gene_rows)
    testable_sig = gdf["P_sig"].notna()
    testable_pair = gdf["P_pair"].notna()
    m_sig = int(testable_sig.sum())
    m_pair = int(testable_pair.sum())
    gdf["q_sig"] = np.nan
    gdf.loc[testable_sig, "q_sig"] = bh_adjust(gdf.loc[testable_sig, "P_sig"].tolist())
    gdf["q_pair"] = np.nan
    gdf.loc[testable_pair, "q_pair"] = bh_adjust(gdf.loc[testable_pair, "P_pair"].tolist())
    gdf = gdf.sort_values(["q_sig", "P_sig", "symbol"], na_position="last", kind="mergesort").reset_index(drop=True)
    gdf.to_csv(tdir / "esm_table_s10a_study_signal_gene_tests.csv", index=False)

    sig_genes = gdf[gdf["q_sig"] < 0.05].copy().sort_values(["q_sig", "P_sig", "symbol"], kind="mergesort")
    sig_rows = sig_genes.to_dict("records")
    sig_ge_zero = [r for r in sig_rows if r["opp_ge_sig"] == 0]
    sig_non_ge_higher = [r for r in sig_rows if r["sig_higher_layer"] == "non_ge_higher"]
    sig_ge_higher = [r for r in sig_rows if r["sig_higher_layer"] == "ge_higher"]

    def _one_row_dict(symbol: str) -> dict:
        return gdf[gdf["symbol"] == symbol].iloc[0].to_dict()

    # Pair-level descriptive top ten by old rule (for ESM transparency only)
    pair_top10_df = gdf[
        (gdf["n_ge_pair"] > 0) & (gdf["q_pair"] < 0.05) & (gdf["opp_ge_pair"] == 0)
    ].sort_values(["opp_naive_pair", "opp_ng_pair"], ascending=[False, False], kind="mergesort").head(10).copy()
    pair_top10_df.to_csv(tdir / "esm_table3_pair_descriptive_hotspots.csv", index=False)
    pair_top10_qsig = {str(r["symbol"]): float(r["q_sig"]) for r in pair_top10_df.to_dict("records")}

    # LSP1 decomposition: all 40 pair-level pure-ge reverse pairs belong to 1 single ge signal
    lsp1_pairs = pairs[pairs["geneId"] == gdf[gdf["symbol"] == "LSP1"].iloc[0]["geneId"]]
    lsp1_ge = lsp1_pairs[lsp1_pairs["mol_class"] == "gene_level_ge"]
    lsp1_ge_sig_rev = lsp1_ge.groupby(["studyId", "leadLocusId"])["is_opp"].sum()
    lsp1_detail = {
        "opp_ge_pair": int(lsp1_ge["is_opp"].sum()),
        "n_ge_pair": int(len(lsp1_ge)),
        "opp_ge_sig": int(len(lsp1_ge_sig_rev[lsp1_ge_sig_rev > 0])),
        "n_ge_sig": int(len(lsp1_ge_sig_rev)),
        "n_biosamples_opp": int(lsp1_ge.loc[lsp1_ge["is_opp"] == 1, "biosampleId"].nunique()),
        "n_biosamples_tested": int(lsp1_ge["biosampleId"].nunique()),
    }

    # New Table 3 CSV: the 9 study-signal-validated genes (primary per-gene inferential family m=141)
    t3_cols = [
        "symbol", "geneId", "opp_ge_sig", "n_ge_sig", "pct_ge_sig",
        "opp_ng_sig", "n_ng_sig", "pct_ng_sig",
        "OR_sig", "lo_sig", "hi_sig", "zero_cell_sig", "P_sig", "q_sig",
        "opp_naive_pair", "n_naive_pair", "opp_ge_pair", "n_ge_pair", "opp_ng_pair", "n_ng_pair", "q_pair",
    ]
    t3_df = pd.DataFrame(sig_rows)[t3_cols].copy()
    # Add display-compatible columns used by downstream scripts
    t3_df["pct_ge"] = t3_df["pct_ge_sig"]
    t3_df["pct_ng"] = t3_df["pct_ng_sig"]
    t3_df["n_ge"] = t3_df["n_ge_sig"]
    t3_df["opp_ge"] = t3_df["opp_ge_sig"]
    t3_df.to_csv(tdir / "main_table3_hotspot_purification.csv", index=False)

    study_gene_family = {
        "m_family": m_sig,
        "m_family_pair_descriptive": m_pair,
        "n_sig_q05": int(len(sig_rows)),
        "n_sig_ge_zero": int(len(sig_ge_zero)),
        "n_sig_non_ge_higher": int(len(sig_non_ge_higher)),
        "n_sig_ge_higher": int(len(sig_ge_higher)),
        "all_sig_also_sig_pair_descriptive": bool((sig_genes["q_pair"] < 0.05).all()),
        "sig_symbols_by_q": [str(r["symbol"]) for r in sig_rows],
        "sig_symbols_ge_zero_by_q": [str(r["symbol"]) for r in sig_ge_zero],
        "sig_rows": sig_rows,
        "pair_top10_symbols": [str(r["symbol"]) for r in pair_top10_df.to_dict("records")],
        "pair_top10_q_signal": pair_top10_qsig,
        "rwdd1": _one_row_dict("RWDD1"),
        "tk1": _one_row_dict("TK1"),
        "folr3": _one_row_dict("FOLR3"),
        "lsp1_detail": lsp1_detail,
    }

    # ---------- 4. Symmetric translation-fate tests with gene-clustered variance ----------
    enst_df = pd.read_csv(tdir / "esm_table_s5_enst_entities.csv")
    ent = enst_df.copy()
    ent["is_opp"] = ent["all_opp"].astype(int)
    # Verify all ENSTs are pure (no mixed) so all_opp equals polarity class; check against mixed==0
    assert int((enst_df["opp"].gt(0) & enst_df["opp"].lt(enst_df["n"])).sum()) == 0
    ent["non_pc"] = (ent["biotype"] != "protein_coding").astype(int)
    ent_pc = ent[ent["biotype"] == "protein_coding"].copy()
    ent_pc["non_canon"] = (ent_pc["is_canonical"] == 0).astype(int)
    ent_pc["trunc"] = (ent_pc["prot_ratio"] < 0.8).astype(int)

    tct = tx_pairs.copy()
    tct["enst"] = tct["traitFromSource"].astype(str)
    anns = [tx_map.get((g, e), {}) for g, e in zip(tct["geneId"], tct["enst"])]
    for col in ["biotype", "is_canonical", "prot_ratio"]:
        tct[col] = [a_.get(col, np.nan) for a_ in anns]
    tsig = (
        tct.groupby(["studyId", "leadLocusId"], sort=True)
        .agg(
            geneId=("geneId", "first"), enst=("enst", "first"), is_opp=("is_opp", "first"),
            biotype=("biotype", "first"), is_canonical=("is_canonical", "first"), prot_ratio=("prot_ratio", "first"),
        )
        .reset_index()
    )
    assert tsig["biotype"].notna().all()
    assert int(tsig["geneId"].nunique()) == 94
    tsig["non_pc"] = (tsig["biotype"] != "protein_coding").astype(int)
    tsig_pc = tsig[tsig["biotype"] == "protein_coding"].copy()
    tsig_pc["non_canon"] = (tsig_pc["is_canonical"] == 0).astype(int)
    tsig_pc["trunc"] = (tsig_pc["prot_ratio"] < 0.8).astype(int)

    enst_cluster_tests = [
        _tf_comparison(ent, "non_pc", "Non-PC vs PC biotype", "non_pc"),
        _tf_comparison(ent_pc, "non_canon", "Non-canonical vs canonical (PC only)", "non_canon"),
        _tf_comparison(ent_pc, "trunc", "Truncated <80% vs ≥80% (PC only)", "trunc"),
    ]
    _add_bh_family(enst_cluster_tests)

    signal_cluster_tests = [
        _tf_comparison(tsig, "non_pc", "Non-PC vs PC biotype", "non_pc"),
        _tf_comparison(tsig_pc, "non_canon", "Non-canonical vs canonical (PC signals)", "non_canon"),
        _tf_comparison(tsig_pc, "trunc", "Truncated <80% vs ≥80% (PC signals)", "trunc"),
    ]
    _add_bh_family(signal_cluster_tests)

    # Supplementary NMD-specific contrast (not part of the primary m=3 families; reported explicitly)
    ent_nmd_sub = ent[ent["biotype"].isin(["nonsense_mediated_decay", "protein_coding"])].copy()
    ent_nmd_sub["nmd_flag"] = (ent_nmd_sub["biotype"] == "nonsense_mediated_decay").astype(int)
    sig_nmd_sub = tsig[tsig["biotype"].isin(["nonsense_mediated_decay", "protein_coding"])].copy()
    sig_nmd_sub["nmd_flag"] = (sig_nmd_sub["biotype"] == "nonsense_mediated_decay").astype(int)
    nmd_supp_enst = _tf_comparison(ent_nmd_sub, "nmd_flag", "NMD vs PC biotype (supplementary)", "nmd")
    nmd_supp_sig = _tf_comparison(sig_nmd_sub, "nmd_flag", "NMD vs PC biotype (supplementary)", "nmd")

    # Write Table S10b and S10c CSVs
    pb_df = pd.DataFrame(primary_cluster + [
        {"cluster_label": "unclustered Fisher (reference)", **primary_unclustered,
         "n": n_signals, "n_clusters": np.nan}
    ])
    pb_df.to_csv(tdir / "esm_table_s10b_cluster_primary.csv", index=False)

    tc_rows = []
    for level_name, fam in [("ENST entity (cluster-robust, m=3)", enst_cluster_tests),
                            ("Study-level tx signal (sensitivity, cluster-robust, m=3)", signal_cluster_tests)]:
        for r in fam:
            tc_rows.append({"level": level_name, **r})
    tc_rows.append({"level": "Supplementary NMD-specific (not in m=3 family), ENST entity", **nmd_supp_enst})
    tc_rows.append({"level": "Supplementary NMD-specific (not in m=3 family), study-level tx signal", **nmd_supp_sig})
    pd.DataFrame(tc_rows).to_csv(tdir / "esm_table_s10c_cluster_translation_fate.csv", index=False)

    translation_fate_cluster = {
        "enst_tests": enst_cluster_tests,
        "signal_tests": signal_cluster_tests,
        "n_enst_sig_q05": int(sum(1 for r in enst_cluster_tests if r["q_cluster_BH"] < 0.05)),
        "n_signal_sig_q05": int(sum(1 for r in signal_cluster_tests if r["q_cluster_BH"] < 0.05)),
        "supplementary_nmd_enst": nmd_supp_enst,
        "supplementary_nmd_signal": nmd_supp_sig,
        "study_level_tx_signal_unique_ensts": int(tsig["enst"].nunique()),
        "mean_signals_per_enst": float(len(tsig) / tsig["enst"].nunique()),
    }

    return {
        "design": design,
        "primary_unclustered_fisher": primary_unclustered,
        "primary_cluster": primary_cluster,
        "study_signal_gene_family": study_gene_family,
        "translation_fate_cluster": translation_fate_cluster,
    }
