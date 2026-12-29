#!/usr/bin/env python3
"""Fetch FOLR3 locus summary statistics from eQTL Catalogue QTS000015 via HTTP Range + TBI index.

Pure standard-library HTTP Range retrieval (no tabix or pysam binary dependency required).
Reference locus: FOLR3 on chromosome 11 (GRCh38), window 71,500,000-72,500,000.
Phenotypes: QTD000356 (FOLR3 gene expression), QTD000358 (FOLR3 NMD transcript ENST00000612844).
"""
from __future__ import annotations

import argparse
import gzip
import struct
import time
import urllib.request
import zlib
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_TEMPLATE = 'https://ftp.ebi.ac.uk/pub/databases/spot/eQTL/sumstats/QTS000015/{qtd}/{qtd}.cc.tsv.gz'


def http_get(url: str, rng: tuple[int, int] | None = None, retries: int = 6, timeout: int = 60) -> bytes:
    headers = {'User-Agent': 'crossmodality-polarity/2.0', 'Connection': 'close'}
    if rng is not None:
        headers['Range'] = f'bytes={rng[0]}-{rng[1]}'
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                buf = r.read()
            if rng is None or len(buf) == rng[1] - rng[0] + 1:
                return buf
        except Exception as exc:  # noqa: BLE001
            print(f'  HTTP retry {attempt + 1} ({rng}): {exc}', flush=True)
            time.sleep(min(10.0, 2.0 + 2.0 * attempt))
    raise RuntimeError(f'HTTP request failed: {url} range={rng}')


def decompress_bgz(raw: bytes) -> str:
    out = bytearray()
    p, n = 0, len(raw)
    while p + 18 <= n:
        if raw[p:p + 4] != b'\x1f\x8b\x08\x04':
            nxt = raw.find(b'\x1f\x8b\x08\x04', p + 1)
            if nxt < 0:
                break
            p = nxt
            continue
        xlen = struct.unpack_from('<H', raw, p + 10)[0]
        q = p + 12
        bsize = None
        while q < p + 12 + xlen and q + 6 <= n:
            slen = struct.unpack_from('<H', raw, q + 2)[0]
            if raw[q:q + 2] == b'BC':
                bsize = struct.unpack_from('<H', raw, q + 4)[0] + 1
                break
            q += 6 + slen
        if bsize is None or p + bsize > n:
            break
        d = zlib.decompressobj(31)
        try:
            out.extend(d.decompress(raw[p:p + bsize]))
        except zlib.error:
            break
        p += bsize
    return bytes(out).decode('utf-8', errors='replace')


def parse_tbi(tb: bytes) -> dict:
    d = gzip.decompress(tb) if tb[:2] == b'\x1f\x8b' else tb
    if d[:4] != b'TBI\x01':
        raise ValueError('Not a valid TBI index')
    pos = 4
    n_ref, _fmt, _cs, _cb, _ce, _meta, _skip, l_text = struct.unpack_from('<8i', d, pos)
    pos += 32 + l_text
    refs = {}
    for r in range(n_ref):
        n_bin = struct.unpack_from('<i', d, pos)[0]
        pos += 4
        bins = {}
        for _ in range(n_bin):
            b_id, n_ch = struct.unpack_from('<Ii', d, pos)
            pos += 8
            chs = []
            for _ in range(n_ch):
                c0, c1 = struct.unpack_from('<QQ', d, pos)
                pos += 16
                chs.append((c0, c1))
            bins[b_id] = chs
        n_intv = struct.unpack_from('<i', d, pos)[0]
        pos += 4
        ivs = list(struct.unpack_from(f'<{n_intv}Q', d, pos))
        pos += 8 * n_intv
        refs[r] = (bins, ivs)
    return refs


def reg2bins(beg: int, end: int) -> list[int]:
    end -= 1
    lst = []
    for start, shift in [(1, 26), (9, 23), (73, 20), (585, 17), (4681, 14)]:
        for k in range(start + (beg >> shift), start + (end >> shift) + 1):
            lst.append(k)
    return lst


def get_chunks_for_region(refs: dict, rid: int, beg: int, end: int) -> list[tuple[int, int]]:
    bins, intvs = refs[rid]
    idx0 = min(len(intvs) - 1, beg >> 14)
    while idx0 >= 0 and intvs[idx0] == 0:
        idx0 -= 1
    lo = intvs[idx0] if idx0 >= 0 else 0
    chs = []
    for b in reg2bins(beg, end):
        chs.extend(bins.get(b, []))
    chs.sort()
    merged: list[tuple[int, int]] = []
    for c0, c1 in chs:
        if c1 <= lo:
            continue
        c0 = max(c0, lo)
        if merged and (c0 >> 16) <= (merged[-1][1] >> 16) + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], c1))
        else:
            merged.append((c0, c1))
    return [(c[0] >> 16, (c[1] >> 16) + 65536) for c in merged]


def fetch_region(base_url: str, pheno_prefix: str, chrom: str, beg: int, end: int) -> pd.DataFrame:
    tbi_b = http_get(base_url + '.tbi')
    refs = parse_tbi(tbi_b)
    # Determine reference index id for the requested chromosome by probing standard reference indices
    rid_found = None
    candidates = [2, 10] if chrom == '11' else list(range(min(len(refs), 32)))
    for cand in candidates:
        if cand not in refs:
            continue
        segs = get_chunks_for_region(refs, cand, beg, end)
        if not segs:
            continue
        s, e = segs[0]
        txt = decompress_bgz(http_get(base_url, (s, min(e - 1, s + 262143))))
        if any(len(l.split('\t')) > 3 and l.split('\t')[1] == chrom for l in txt.splitlines() if l and not l.startswith('#')):
            rid_found = cand
            break
    if rid_found is None:
        raise RuntimeError(f'Cannot locate chromosome {chrom} in tabix index for {base_url}')

    segs = get_chunks_for_region(refs, rid_found, beg, end)
    rows: list[list[str]] = []
    header = None
    for s, e in segs:
        cur = s
        while cur < e:
            nxt = min(e, cur + 524288)
            txt = decompress_bgz(http_get(base_url, (cur, nxt - 1)))
            for line in txt.splitlines():
                if not line.strip():
                    continue
                if line.startswith('#') or line.startswith('molecular_trait_id'):
                    if header is None:
                        header = line.lstrip('#').split('\t')
                    continue
                parts = line.split('\t')
                if len(parts) < 4 or parts[1] != chrom or not parts[0].startswith(pheno_prefix):
                    continue
                try:
                    pos = int(parts[2])
                except ValueError:
                    continue
                if beg <= pos < end:
                    rows.append(parts)
            cur = nxt
    if header is None:
        for line in decompress_bgz(http_get(base_url, (0, 65535))).splitlines():
            if line.strip():
                header = line.lstrip('#').split('\t')
                break
    if not rows:
        return pd.DataFrame(columns=header or [])
    rows = [r for r in rows if len(r) == len(header)]
    df = pd.DataFrame(rows, columns=header)
    return df.drop_duplicates(subset=[c for c in ['molecular_trait_id', 'position', 'ref', 'alt'] if c in df.columns])


def main() -> None:
    p = argparse.ArgumentParser(description='Fetch FOLR3 locus eQTL summary statistics from eQTL Catalogue.')
    p.add_argument('--out-dir', type=Path, default=REPO_ROOT / 'data' / 'folr3' / 'rebuilt')
    p.add_argument('--beg', type=int, default=71500000)
    p.add_argument('--end', type=int, default=72500000)
    args = p.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for qtd, pheno in [('QTD000356', 'ENSG00000110203'), ('QTD000358', 'ENST00000612844')]:
        url = BASE_TEMPLATE.format(qtd=qtd)
        print(f'Fetching {qtd} ({pheno}) for chr11:{args.beg}-{args.end} ...', flush=True)
        df = fetch_region(url, pheno, '11', args.beg, args.end)
        dest = out / f'{qtd}_FOLR3_cc.parquet'
        df.to_parquet(dest, index=False)
        print(f'Saved {dest}: {len(df):,} rows', flush=True)


if __name__ == '__main__':
    main()
