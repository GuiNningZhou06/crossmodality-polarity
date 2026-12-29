#!/usr/bin/env python3
"""Rebuild matched_pairs.parquet and label-audit CSVs from local Open Targets Parquet files.

Download Open Targets datasets first (Parquet format, Genome Assembly GRCh38):
    https://platform.opentargets.org/downloads
Required subdirectories under --ot-dir: study/, credible_set/, colocalisation/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pairing import extract_from_opentargets  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description='Extract matched eQTL-pQTL pairs from Open Targets Parquet.')
    p.add_argument('--ot-dir', type=Path, required=True, help='Directory with study/, credible_set/, colocalisation/.')
    p.add_argument('--out-dir', type=Path, default=REPO_ROOT / 'data' / 'rebuilt', help='Output directory.')
    p.add_argument('--memory-limit', type=str, default='3GB')
    p.add_argument('--threads', type=int, default=6)
    args = p.parse_args()

    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pairs, audit = extract_from_opentargets(
        args.ot_dir, memory_limit=args.memory_limit, threads=args.threads
    )
    pairs.to_parquet(out / 'matched_pairs.parquet', index=False)
    audit['label_by_type_class'].to_csv(out / 'label_audit_by_type_class.csv', index=False)
    audit['eqtl_four_class'].to_csv(out / 'eqtl_four_class_summary.csv', index=False)
    audit['eqtl_other_probe_prefixes'].to_csv(out / 'eqtl_other_probe_prefixes.csv', index=False)
    meta = {
        'n_base_coloc_lead_rows': int(audit['n_base_coloc_lead_rows']),
        'description': 'Row count of the lead-credible-set colocalisation base table produced by sql/01_colocalised_lead_cs_base.sql.',
        'h4_min': 0.8,
        'clpp_min': 0.3,
        'biosample_id': 'UBERON_0001969',
    }
    (out / 'base_table_metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f'Wrote {len(pairs):,} pairs and label-audit tables to {out}')


if __name__ == '__main__':
    main()
