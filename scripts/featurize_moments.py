"""Featurize every sampled Suturing frame into versioned Parquet shards (skips shards that are already current).

    python scripts/featurize_moments.py --root data/jigsaws/Suturing --store data/moments --embedder clip
    python scripts/featurize_moments.py --embedder onnx-int8:artifacts/clip_visual_int8.onnx
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / 'src'))

from suturing_pipeline.moments.embedders import make_embedder  # noqa: E402
from suturing_pipeline.moments.frames import list_trials  # noqa: E402
from suturing_pipeline.moments.store import FeatureStore  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='data/jigsaws/Suturing')
    ap.add_argument('--store', default='data/moments')
    ap.add_argument('--embedder', default='clip', help='clip | hash | onnx-fp32:<path> | onnx-int8:<path>')
    ap.add_argument('--stride', type=int, default=10, help='keep every Nth frame (30 Hz video; 10 -> 3 fps)')
    ap.add_argument('--capture', default='capture1')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--dtype', default='float16', choices=['float16', 'float32'])
    ap.add_argument('--trials', default='', help='comma-separated subset, e.g. B001,C002')
    ap.add_argument('--report', default='', help='optional JSON path for the run summary')
    args = ap.parse_args()

    embedder = make_embedder(args.embedder)
    store = FeatureStore(args.store)
    trials = list_trials(args.root)
    if args.trials:
        keep = set(args.trials.split(','))
        trials = [t for t in trials if t.name in keep]
    print(f'{len(trials)} trials, embedder {embedder.id}, stride {args.stride}, {args.dtype}')

    t0 = time.perf_counter()
    results = []
    for t in trials:
        r = store.build_trial(args.root, t, embedder, capture=args.capture, stride=args.stride,
                              batch_size=args.batch, dtype=args.dtype)
        results.append(r)
        extra = f'{r.frames} frames, decode {r.seconds_decode:.1f}s, embed {r.seconds_embed:.1f}s' if r.status == 'built' else ''
        print(f'  {t.name}: {r.status} {extra}', flush=True)
    wall = time.perf_counter() - t0

    built = [r for r in results if r.status == 'built']
    frames = sum(r.frames for r in built)
    summary = {
        'embedder': embedder.id, 'stride': args.stride, 'capture': args.capture, 'dtype': args.dtype,
        'trials': len(results), 'built': len(built), 'skipped': len(results) - len(built),
        'frames_built': frames, 'wall_seconds': round(wall, 1),
        'seconds_decode': round(sum(r.seconds_decode for r in built), 1),
        'seconds_embed': round(sum(r.seconds_embed for r in built), 1),
        'frames_per_second_end_to_end': round(frames / wall, 2) if frames else None,
        'bytes_on_disk': store.bytes_on_disk(embedder.id),
    }
    print(json.dumps(summary, indent=1))
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
