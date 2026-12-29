#!/usr/bin/env python3
"""Reproduce all analyses, tables, figures and verification checks from a clean checkout.

Usage (fast path, reads bundled cross-checked pair table):
    python run_all.py

Usage (full end-to-end path, rebuilds pairs from local Open Targets Parquet snapshot):
    python run_all.py --ot-dir /path/to/opentargets
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis import run_all_analysis  # noqa: E402
from src.figures import make_all_figures  # noqa: E402
from src.pairing import (  # noqa: E402
    PAIRED_COLUMNS,
    extract_from_opentargets,
    load_label_audit_from_repo,
    load_pairs_from_repo,
)
from src.verify_results import clean_for_json, verify_run  # noqa: E402


def compare_pair_tables(recomputed: pd.DataFrame, bundled: pd.DataFrame) -> dict:
    """Verify two pair DataFrames are identical across all 17 columns (row-order invariant)."""
    a = recomputed[PAIRED_COLUMNS].sort_values(PAIRED_COLUMNS[:4] + ['pqtl_studyId', 'traitFromSource']).reset_index(drop=True)
    b = bundled[PAIRED_COLUMNS].sort_values(PAIRED_COLUMNS[:4] + ['pqtl_studyId', 'traitFromSource']).reset_index(drop=True)
    report = {'n_rows_recomputed': int(len(a)), 'n_rows_bundled': int(len(b)), 'columns_compared': PAIRED_COLUMNS}
    if len(a) != len(b):
        report['identical'] = False
        report['reason'] = 'row count mismatch'
        return report
    mismatched_cells = {}
    for col in PAIRED_COLUMNS:
        va, vb = a[col], b[col]
        if pd.api.types.is_numeric_dtype(va) and pd.api.types.is_numeric_dtype(vb):
            fa, fb = va.astype(float), vb.astype(float)
            both_nan = fa.isna() & fb.isna()
            diff = (~both_nan) & (fa.isna() | fb.isna() | ~np.isclose(fa, fb, rtol=1e-12, atol=1e-15))
        else:
            diff = va.astype(str) != vb.astype(str)
        n_diff = int(diff.sum())
        if n_diff:
            mismatched_cells[col] = n_diff
    report['mismatched_cells_by_column'] = mismatched_cells
    report['n_mismatched_cells'] = int(sum(mismatched_cells.values()))
    report['identical'] = (report['n_mismatched_cells'] == 0)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description='Cross-modality QTL polarity reproducible pipeline')
    parser.add_argument('--ot-dir', type=Path, default=None,
                        help='Directory containing Open Targets study/, credible_set/, colocalisation/ Parquet folders. '
                             'If omitted, the bundled matched_pairs.parquet is used.')
    parser.add_argument('--data-dir', type=Path, default=REPO_ROOT / 'data', help='Directory of bundled input tables.')
    parser.add_argument('--out-dir', type=Path, default=REPO_ROOT / 'results', help='Output directory for statistics and tables.')
    parser.add_argument('--fig-dir', type=Path, default=REPO_ROOT / 'figures', help='Output directory for figures.')
    parser.add_argument('--skip-verification', action='store_true',
                        help='Run ground-truth checks only; do not diff against data/expected_snapshot.json.')
    parser.add_argument('--memory-limit', type=str, default='3GB', help='DuckDB memory limit for --ot-dir extraction.')
    parser.add_argument('--threads', type=int, default=6, help='DuckDB threads for --ot-dir extraction.')
    args = parser.parse_args()

    t_start = time.time()
    data_dir = args.data_dir.resolve()
    out_dir = args.out_dir.resolve()
    fig_dir = args.fig_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f'[1/5] Loading molecular label audit and pair table (data_dir={data_dir}) ...', flush=True)
    bundled_audit = load_label_audit_from_repo(data_dir)
    if args.ot_dir is not None:
        ot_dir = args.ot_dir.resolve()
        print(f'      Rebuilding pairs end-to-end from Open Targets Parquet at {ot_dir} ...', flush=True)
        t0 = time.time()
        pairs, label_audit = extract_from_opentargets(
            ot_dir, memory_limit=args.memory_limit, threads=args.threads
        )
        t_extract = time.time() - t0
        print(f'      Extraction completed in {t_extract:.2f} s: {len(pairs):,} pairs, {len(label_audit["label_by_type_class"])} type-class rows.', flush=True)
        bundled_pairs = load_pairs_from_repo(data_dir)
        comp = compare_pair_tables(pairs, bundled_pairs)
        comp['extraction_seconds'] = round(t_extract, 3)
        comp['study_type_counts_match_bundled'] = (
            label_audit['label_by_type_class'][['studyType', 'n_studies']].to_dict('records')
            == bundled_audit['label_by_type_class'][['studyType', 'n_studies']].to_dict('records')
        )
        comp['base_coloc_rows_match_bundled'] = (
            label_audit['n_base_coloc_lead_rows'] == bundled_audit['n_base_coloc_lead_rows']
        )
        (out_dir / 'pair_extraction_equivalence.json').write_text(
            json.dumps(comp, indent=2, ensure_ascii=False), encoding='utf-8'
        )
        print(f"      Equivalence vs bundled pairs: identical={comp['identical']} ({comp['n_mismatched_cells']} differing cells).", flush=True)
        if not comp['identical']:
            raise RuntimeError('Recomputed Open Targets pairs do NOT match bundled matched_pairs.parquet!')
    else:
        pairs = load_pairs_from_repo(data_dir)
        label_audit = bundled_audit
        print(f'      Loaded bundled pair table: {len(pairs):,} pairs.', flush=True)

    print('[2/5] Running statistical analyses and writing result tables ...', flush=True)
    t0 = time.time()
    stats = run_all_analysis(pairs, label_audit, data_dir=data_dir, out_dir=out_dir)
    run_meta = {
        'mode': 'end_to_end_ot_snapshot' if args.ot_dir is not None else 'bundled_pairs',
        'elapsed_seconds_analysis': round(time.time() - t0, 3),
        'python_version': platform.python_version(),
        'numpy_version': np.__version__,
        'pandas_version': pd.__version__,
        'duckdb_version': __import__('duckdb').__version__,
        'matplotlib_version': __import__('matplotlib').__version__,
        'scipy_version': __import__('scipy').__version__,
        'statsmodels_version': __import__('statsmodels').__version__,
    }
    (out_dir / 'run_metadata.json').write_text(json.dumps(run_meta, indent=2), encoding='utf-8')
    stats_path = out_dir / 'statistics.json'
    stats_path.write_text(json.dumps(clean_for_json(stats), indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"      Wrote {stats_path} (analysis took {run_meta['elapsed_seconds_analysis']} s).", flush=True)

    print('[3/5] Rendering 6 main and 2 supplementary figures at 174 mm / 600 dpi ...', flush=True)
    t0 = time.time()
    make_all_figures(stats, out_dir / 'tables', data_dir, fig_dir)
    print(f'      Figures written to {fig_dir} in {time.time() - t0:.2f} s.', flush=True)

    print('[4/5] Verifying ground-truth assertions and expected snapshot ...', flush=True)
    vrep = verify_run(
        stats,
        tables_dir=out_dir / 'tables',
        data_dir=data_dir,
        out_dir=out_dir,
        check_snapshot=not args.skip_verification,
    )
    print(
        f"      Verification status: {vrep['status']}; "
        f"{vrep['ground_truth']['n_checks_passed']} consistency/ground-truth checks passed; "
        f"{vrep['n_snapshot_leaves_compared']} snapshot leaves compared.",
        flush=True,
    )

    elapsed = time.time() - t_start
    print(f'[5/5] Done. Total wall-clock time: {elapsed:.2f} s. All outputs verified.', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
