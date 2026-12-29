#!/usr/bin/env python3
"""Fetch Ensembl transcript/exon/protein annotations for genes present in matched_pairs.parquet.

Uses Ensembl REST (https://rest.ensembl.org) with exponential backoff and disk caching.
Only Python standard library + pandas are required.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]


def fetch_gene(gid: str, retries: int = 4, timeout: int = 40) -> dict | None:
    url = f'https://rest.ensembl.org/lookup/id/{gid}?expand=1;content-type=application/json'
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'crossmodality-polarity/2.0'})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                d = json.loads(resp.read().decode('utf-8'))
            slim_tx = []
            for t in d.get('Transcript', []):
                tr = t.get('Translation') or {}
                slim_tx.append({
                    'id': t['id'],
                    'version': t.get('version'),
                    'biotype': t.get('biotype'),
                    'is_canonical': int(t.get('is_canonical', 0)),
                    'display_name': t.get('display_name'),
                    'cdna_length': t.get('length'),
                    'prot_len': tr.get('length'),
                    'cds_start': tr.get('start'),
                    'cds_end': tr.get('end'),
                    'start': t.get('start'),
                    'end': t.get('end'),
                    'strand': t.get('strand'),
                    'exons': [(e['start'], e['end']) for e in t.get('Exon', [])],
                })
            return {'canonical_tx': d.get('canonical_transcript'), 'txs': slim_tx}
        except (urllib.error.URLError, TimeoutError, ValueError):
            time.sleep(1.5 * (attempt + 1))
    return None


def main() -> None:
    p = argparse.ArgumentParser(description='Fetch Ensembl gene models for matched-pair genes.')
    p.add_argument('--pairs', type=Path, default=REPO_ROOT / 'data' / 'matched_pairs.parquet')
    p.add_argument('--out', type=Path, default=REPO_ROOT / 'data' / 'ensembl_gene_models.json')
    p.add_argument('--workers', type=int, default=4, help='Number of concurrent Ensembl REST worker threads.')
    args = p.parse_args()

    pairs = pd.read_parquet(args.pairs, columns=['geneId'])
    genes = sorted(pairs['geneId'].dropna().unique().tolist())
    cache = json.loads(args.out.read_text(encoding='utf-8')) if args.out.exists() else {}
    missing = [g for g in genes if g not in cache]
    print(f'Genes in pairs: {len(genes)}; cached: {len(genes) - len(missing)}; to fetch: {len(missing)}', flush=True)
    completed = 0
    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        futures = {pool.submit(fetch_gene, gid): gid for gid in missing}
        for fut in as_completed(futures):
            gid = futures[fut]
            res = fut.result()
            if res is not None:
                cache[gid] = res
            else:
                print(f'  WARNING: failed to retrieve {gid} after retries', flush=True)
            completed += 1
            if completed % 20 == 0 or completed == len(missing):
                args.out.write_text(json.dumps(cache, indent=2), encoding='utf-8')
                print(f'  Fetched {completed}/{len(missing)} (cache size {len(cache)})', flush=True)
    args.out.write_text(json.dumps(cache, indent=2), encoding='utf-8')
    print(f'Saved Ensembl gene models to {args.out}', flush=True)


if __name__ == '__main__':
    main()
