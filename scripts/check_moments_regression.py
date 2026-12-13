"""Fail (exit 1) if moment-search metrics break a gate.

    # did the current pipeline get worse than the committed baseline? (runs in CI)
    python scripts/check_moments_regression.py --metrics docs/moment-search.json
    # may the candidate encoder in the metrics' "compare" section replace the reference?
    python scripts/check_moments_regression.py --metrics docs/moment-search.json --gate promotion
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / 'src'))

from suturing_pipeline.moments.gate import check  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--metrics', required=True)
    ap.add_argument('--baseline', default='docs/moment-search-baseline.json')
    ap.add_argument('--rules', default='configs/moments_gate.json')
    ap.add_argument('--gate', default='regression', choices=['regression', 'promotion'])
    args = ap.parse_args()
    rules = json.loads(Path(args.rules).read_text())[args.gate]
    failures = check(json.loads(Path(args.metrics).read_text()), json.loads(Path(args.baseline).read_text()), rules)
    for f in failures:
        print('FAIL', f)
    print(f'{args.gate} gate: {len(rules) - len(failures)}/{len(rules)} checks passed')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
