"""Result verification: ground-truth assertions plus tolerance diff against expected_snapshot.json."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .known_ground_truth import verify_ground_truth

SNAPSHOT_NAME = 'expected_snapshot.json'


def clean_for_json(obj):
    """Recursively convert numpy scalars and non-finite floats to standard JSON-compatible types."""
    if isinstance(obj, dict):
        return {str(k): clean_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_for_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def canonical_sha256(obj) -> str:
    payload = json.dumps(clean_for_json(obj), sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def deep_diff(a, b, path: str = '', rtol: float = 1e-12, atol: float = 1e-15) -> tuple[list[str], int]:
    """Compare two cleaned JSON structures; return (mismatch_messages, n_leaf_values_compared)."""
    mismatches: list[str] = []
    n_leaves = 0
    if type(a) is not type(b) and not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        return [f'{path}: type mismatch {type(a).__name__} vs {type(b).__name__}'], 1
    if isinstance(a, dict):
        keys = set(a) | set(b)
        for k in sorted(keys):
            sub = f'{path}.{k}' if path else str(k)
            if k not in a:
                mismatches.append(f'{sub}: missing in computed result')
                continue
            if k not in b:
                mismatches.append(f'{sub}: unexpected key in computed result')
                continue
            m, n = deep_diff(a[k], b[k], sub, rtol=rtol, atol=atol)
            mismatches.extend(m)
            n_leaves += n
        return mismatches, n_leaves
    if isinstance(a, list):
        if len(a) != len(b):
            return [f'{path}: list length {len(a)} != expected {len(b)}'], 1
        for i, (x, y) in enumerate(zip(a, b)):
            m, n = deep_diff(x, y, f'{path}[{i}]', rtol=rtol, atol=atol)
            mismatches.extend(m)
            n_leaves += n
        return mismatches, n_leaves
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str):
        if a != b:
            mismatches.append(f'{path}: {a!r} != expected {b!r}')
        return mismatches, 1
    # numeric
    if not math.isclose(float(a), float(b), rel_tol=rtol, abs_tol=atol):
        mismatches.append(f'{path}: {a!r} != expected {b!r}')
    return mismatches, 1


def verify_run(
    stats: dict,
    tables_dir: Path | str,
    data_dir: Path | str,
    out_dir: Path | str,
    check_snapshot: bool = True,
) -> dict:
    """Run ground-truth checks and optional snapshot comparison; write verification_report.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tdir = Path(tables_dir)
    ddir = Path(data_dir)

    gt = verify_ground_truth(stats, tdir)
    cleaned = clean_for_json(stats)
    computed_hash = canonical_sha256(cleaned)
    snapshot_path = ddir / SNAPSHOT_NAME
    report = {
        'ground_truth': gt,
        'computed_canonical_sha256': computed_hash,
        'snapshot_path': str(snapshot_path),
        'snapshot_checked': False,
        'n_snapshot_leaves_compared': 0,
        'n_mismatches': 0,
        'mismatches': [],
    }

    if check_snapshot:
        if not snapshot_path.exists():
            raise FileNotFoundError(
                f'Expected snapshot {snapshot_path} not found. Pass --skip-verification only when intentionally regenerating it.'
            )
        expected = json.loads(snapshot_path.read_text(encoding='utf-8'))
        expected_cleaned = clean_for_json(expected)
        mismatches, n_leaves = deep_diff(cleaned, expected_cleaned, rtol=1e-12, atol=1e-15)
        report['snapshot_checked'] = True
        report['n_snapshot_leaves_compared'] = int(n_leaves)
        report['n_mismatches'] = len(mismatches)
        report['mismatches'] = mismatches[:100]
        report['expected_canonical_sha256'] = canonical_sha256(expected_cleaned)
        report['sha256_match'] = (report['computed_canonical_sha256'] == report['expected_canonical_sha256'])
        report['status'] = 'passed' if not mismatches else 'failed'
    else:
        report['status'] = 'passed_ground_truth_only'

    (out / 'verification_report.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    if report['n_mismatches'] > 0:
        raise RuntimeError(
            f'Snapshot verification failed with {report["n_mismatches"]} mismatches. '
            f'See {out / "verification_report.json"}'
        )
    return report
