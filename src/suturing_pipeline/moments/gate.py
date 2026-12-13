"""Regression gate: compare a fresh metrics file with a committed baseline.

Rules (``configs/moments_gate.json``) are a list of checks on dotted paths into the metrics JSON:

* ``{"path": "...", "max_drop": 0.02}``  fail if the value fell more than 0.02 below the baseline
* ``{"path": "...", "min": 0.95}``       fail if the value is below an absolute floor
* ``{"path": "...", "max": 0.02}``       fail if the value is above an absolute ceiling

A rule whose path is missing from the new metrics fails too: a metric that silently disappears is a
regression in the evaluation itself.
"""
from __future__ import annotations

from typing import Any


def get_path(d: dict, path: str) -> Any:
    cur: Any = d
    for part in path.split('.'):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(path)
        cur = cur[part]
    return cur


def check(metrics: dict, baseline: dict, rules: list[dict]) -> list[str]:
    failures = []
    for rule in rules:
        path = rule['path']
        try:
            value = float(get_path(metrics, path))
        except KeyError:
            failures.append(f'{path}: missing from metrics')
            continue
        if 'max_drop' in rule:
            try:
                base = float(get_path(baseline, path))
            except KeyError:
                failures.append(f'{path}: missing from baseline')
                continue
            if value < base - rule['max_drop']:
                failures.append(f'{path}: {value:.4f} dropped more than {rule["max_drop"]} below baseline {base:.4f}')
        if 'min' in rule and value < rule['min']:
            failures.append(f'{path}: {value:.4f} below floor {rule["min"]}')
        if 'max' in rule and value > rule['max']:
            failures.append(f'{path}: {value:.4f} above ceiling {rule["max"]}')
    return failures
