"""Pair extraction: load bundled cross-checked pairs or rebuild end-to-end from Open Targets Parquet."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import duckdb
import pandas as pd

from .ot_mol_class import classify_vectorized

REPO_ROOT = Path(__file__).resolve().parents[1]
PAIRED_COLUMNS = [
    'leftLocusId', 'geneId', 'studyId', 'projectId', 'biosampleId', 'traitFromSource', 'mol_class',
    'h4', 'clpp', 'qtl_r', 'leadLocusId',
    'pqtl_studyId', 'pqtl_projectId', 'pqtl_h4', 'pqtl_clpp', 'pqtl_r', 'is_opp',
]
CLASSES = ['gene_level_ge', 'exon', 'tx_isoform', 'eqtl_other']


def load_pairs_from_repo(data_dir: Path | str | None = None) -> pd.DataFrame:
    """Load the bundled matched pair table (68,340 rows)."""
    ddir = Path(data_dir) if data_dir is not None else REPO_ROOT / 'data'
    df = pd.read_parquet(ddir / 'matched_pairs.parquet')
    df = df[PAIRED_COLUMNS].sort_values(['mol_class', 'studyId', 'leftLocusId']).reset_index(drop=True)
    return df


def extract_from_opentargets(
    ot_dir: Path | str,
    h4_min: float = 0.8,
    clpp_min: float = 0.3,
    biosample_id: str = 'UBERON_0001969',
    memory_limit: str = '3GB',
    threads: int = 6,
) -> tuple[pd.DataFrame, dict]:
    """End-to-end extraction from local Open Targets Parquet directories (study, credible_set, colocalisation).

    Each non-GWAS study contributes its single highest-logBayesFactor credible set as its lead signal.
    Returns (matched_pairs_df, base_and_label_audit_info).
    """
    ot = Path(ot_dir)
    study_glob = str((ot / 'study').resolve() / '*.parquet')
    cs_glob = str((ot / 'credible_set').resolve() / '*.parquet')
    coloc_glob = str((ot / 'colocalisation').resolve() / '*.parquet')
    sql_dir = REPO_ROOT / 'sql'

    q1 = (sql_dir / '01_colocalised_lead_cs_base.sql').read_text(encoding='utf-8')
    for k, v in [
        ('__CS_GLOB__', cs_glob), ('__STUDY_GLOB__', study_glob), ('__COLOC_GLOB__', coloc_glob),
        ('__H4_MIN__', repr(float(h4_min))), ('__CLPP_MIN__', repr(float(clpp_min))),
    ]:
        q1 = q1.replace(k, v)

    q2 = (sql_dir / '02_pair_eqtl_pqtl.sql').read_text(encoding='utf-8')
    q2 = q2.replace('__BASE_TABLE__', 'base_tbl').replace('__BIOSAMPLE__', biosample_id)

    with tempfile.TemporaryDirectory(prefix='ot_duckdb_tmp_') as tmp_dir:
        con = duckdb.connect()
        con.execute(f"SET memory_limit='{memory_limit}'; SET threads={int(threads)}; SET preserve_insertion_order=false;")
        con.execute(f"SET temp_directory='{tmp_dir}';")
        try:
            # Label audit directly from study table (fast column scan)
            st_df = con.execute(
                f"SELECT studyId, studyType, traitFromSource FROM read_parquet('{study_glob}')"
            ).fetchdf()
            st_df['mol_class'] = classify_vectorized(st_df['studyType'], st_df['traitFromSource'])
            label_by_type_class = (
                st_df.groupby(['studyType', 'mol_class']).size().reset_index(name='n_studies')
                .sort_values(['studyType', 'mol_class']).reset_index(drop=True)
            )
            eq = st_df[st_df['studyType'] == 'eqtl']
            eq4 = eq['mol_class'].value_counts().reindex(CLASSES).reset_index()
            eq4.columns = ['mol_class', 'n_studies']
            eq4['pct'] = 100.0 * eq4['n_studies'] / len(eq)
            other = eq[eq['mol_class'] == 'eqtl_other']
            pref = other['traitFromSource'].astype(str).str.split('_').str[0].value_counts().reset_index()
            pref.columns = ['probe_prefix', 'n_studies']
            pref['pct_of_eqtl_other'] = 100.0 * pref['n_studies'] / max(1, len(other))
            del st_df, eq, other

            base = con.execute(q1).fetchdf()
            n_base_total = len(base)
            assert base.groupby(['studyId', 'leftLocusId', 'rightStudyType'])['studyId'].transform('size').min() >= 1
            base['mol_class'] = classify_vectorized(base['rightStudyType'], base['traitFromSource'])
            con.register('base_tbl', base)
            pairs = con.execute(q2).fetchdf()
            con.unregister('base_tbl')
        finally:
            con.close()

    pairs['is_opp'] = pairs['is_opp'].astype(int)
    pairs = pairs[PAIRED_COLUMNS].sort_values(['mol_class', 'studyId', 'leftLocusId']).reset_index(drop=True)
    audit = {
        'n_studies_total': int(label_by_type_class['n_studies'].sum()),
        'label_by_type_class': label_by_type_class,
        'eqtl_four_class': eq4,
        'eqtl_other_probe_prefixes': pref,
        'n_base_coloc_lead_rows': int(n_base_total),
    }
    return pairs, audit


def load_label_audit_from_repo(data_dir: Path | str | None = None) -> dict:
    """Load pre-aggregated label-audit tables (identical to live study-table aggregation)."""
    ddir = Path(data_dir) if data_dir is not None else REPO_ROOT / 'data'
    by_tc = pd.read_csv(ddir / 'label_audit_by_type_class.csv')
    eq4 = pd.read_csv(ddir / 'eqtl_four_class_summary.csv')
    pref = pd.read_csv(ddir / 'eqtl_other_probe_prefixes.csv')
    meta = json.loads((ddir / 'base_table_metadata.json').read_text(encoding='utf-8'))
    return {
        'n_studies_total': int(by_tc['n_studies'].sum()),
        'label_by_type_class': by_tc,
        'eqtl_four_class': eq4,
        'eqtl_other_probe_prefixes': pref,
        'n_base_coloc_lead_rows': int(meta['n_base_coloc_lead_rows']),
    }
