"""Search featurized Suturing frames and save the results as a contact sheet.

    # moments that look and move like frame 1200 of trial B001, from other surgeons only
    python scripts/search_moments.py --like B001:1200 --out docs/images/moments-like-B001-1200.jpg
    # free-text search over image vectors
    python scripts/search_moments.py --text "a surgical robot pushing the needle through the tissue"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / 'src'))

from suturing_pipeline.moments.frames import read_frame  # noqa: E402
from suturing_pipeline.moments.kinfeat import l2_normalize, standardize  # noqa: E402
from suturing_pipeline.moments.retrieval import fuse  # noqa: E402
from suturing_pipeline.moments.store import FeatureStore, column_matrix  # noqa: E402

DEFAULT_ID = 'clip-ViT-B-32-laion2b_s34b_b79k-torch-fp32-p1'


def contact_sheet(root, rows, title_rows, out, thumb=(240, 180)):
    tiles = []
    for (trial, frame), caption in zip(rows, title_rows):
        img = cv2.resize(read_frame(root, trial, frame), thumb)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.rectangle(img, (0, 0), (thumb[0], 22), (0, 0, 0), -1)
        cv2.putText(img, caption, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='data/jigsaws/Suturing')
    ap.add_argument('--store', default='data/moments')
    ap.add_argument('--embedder-id', default=DEFAULT_ID)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--like', help='TRIAL:FRAME, e.g. B001:1200 (nearest sampled frame is used)')
    group.add_argument('--text')
    ap.add_argument('--features', default='fused_full', choices=['fused_full', 'fused', 'image', 'kin_motion', 'kin_full'])
    ap.add_argument('--k', type=int, default=7)
    ap.add_argument('--per-trial', type=int, default=2,
                    help='at most this many results per trial (neighbouring frames are near-duplicates)')
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    df = FeatureStore(args.store).load(args.embedder_id)
    image = l2_normalize(column_matrix(df, 'embedding'))
    kin = standardize(column_matrix(df, 'kin_motion'))
    kin_full = standardize(column_matrix(df, 'kin_full'))
    x = {'fused_full': fuse(image, kin_full), 'fused': fuse(image, kin), 'image': image, 'kin_motion': kin,
         'kin_full': kin_full}[args.features]

    if args.like:
        trial, frame = args.like.split(':')
        rows = np.flatnonzero(df['trial'].to_numpy() == trial)
        if not len(rows):
            raise SystemExit(f'trial {trial} not in store')
        q = rows[np.argmin(np.abs(df['frame_index'].to_numpy()[rows] - int(frame)))]
        scores = x @ x[q]
        scores[df['subject'].to_numpy() == df.at[q, 'subject']] = -np.inf          # other surgeons only
        header = [(df.at[q, 'trial'], int(df.at[q, 'frame_index']))]
        captions = [f'QUERY {df.at[q, "trial"]} f{df.at[q, "frame_index"]} {df.at[q, "gesture"]}']
    else:
        from suturing_pipeline.moments.embedders import ClipTorchEmbedder

        if args.features != 'image':  # text has no kinematics
            print('text search uses image vectors only')
        scores = image @ ClipTorchEmbedder().embed_texts([args.text])[0]
        header, captions = [], []

    top, per_trial = [], {}
    for r in np.argsort(-scores):
        if not np.isfinite(scores[r]) or len(top) == args.k:
            break
        t = df.at[r, 'trial']
        if per_trial.get(t, 0) < args.per_trial:
            per_trial[t] = per_trial.get(t, 0) + 1
            top.append(r)
    for r in top:
        print(f'{df.at[r, "trial"]}  frame {df.at[r, "frame_index"]:5d}  {df.at[r, "gesture"]:4s}  score {scores[r]:.3f}')
    if args.out:
        rows_out = header + [(df.at[r, 'trial'], int(df.at[r, 'frame_index'])) for r in top]
        captions += [f'{df.at[r, "trial"]} f{df.at[r, "frame_index"]} {df.at[r, "gesture"]} {scores[r]:.2f}' for r in top]
        contact_sheet(args.root, rows_out, captions, args.out)
        print('saved', args.out)


if __name__ == '__main__':
    main()
