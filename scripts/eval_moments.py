"""Evaluate moment search on featurized frames (leave-one-surgeon-out) and write one metrics JSON.

    python scripts/eval_moments.py --embedder-id clip-ViT-B-32-laion2b_s34b_b79k-torch-fp32-p1 \
        --compare-id clip-ViT-B-32-laion2b_s34b_b79k-onnx-int8-<hash>-p1 --zero-shot --out docs/moment-search.json

What it measures
* retrieval  precision@1/@10 for image vectors, kinematics descriptors, and both fused, against chance
* knn        gesture labels from the 10 nearest frames of other surgeons (accuracy, macro-F1)
* zero_shot  CLIP text prompts for each gesture, no training (optional, loads the text encoder)
* tiered     kinematics shortlist first, image + kinematics re-rank second: precision vs image-feature cost
* ann        HNSW recall@10 against exact search, and per-query latency
* int8       the same retrieval metrics on vectors from the INT8 ONNX encoder, and their gap to fp32
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / 'src'))

from suturing_pipeline.moments.frames import GESTURES  # noqa: E402
from suturing_pipeline.moments.kinfeat import l2_normalize, standardize  # noqa: E402
from suturing_pipeline.moments.retrieval import (ann_report, fuse, knn_classification,  # noqa: E402
                                                 linear_probe, retrieval_precision, sample_queries,
                                                 tiered_precision, zero_shot)
from suturing_pipeline.moments.store import FeatureStore, column_matrix  # noqa: E402

SHORTLISTS = (50, 100, 250, 500, 1000)


def feature_sets(df) -> dict[str, np.ndarray]:
    image = l2_normalize(column_matrix(df, 'embedding'))
    kin_motion = standardize(column_matrix(df, 'kin_motion'))
    kin_full = standardize(column_matrix(df, 'kin_full'))
    return {'image': image, 'kin_motion': kin_motion, 'kin_full': kin_full,
            'fused': fuse(image, kin_motion), 'fused_full': fuse(image, kin_full)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--store', default='data/moments')
    ap.add_argument('--embedder-id', required=True)
    ap.add_argument('--compare-id', default='', help='second embedder (e.g. INT8 ONNX) to check against the first')
    ap.add_argument('--zero-shot', action='store_true')
    ap.add_argument('--per-gesture', type=int, default=60)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    store = FeatureStore(args.store)
    df = store.load(args.embedder_id)
    gestures, subjects = df['gesture'].to_numpy(), df['subject'].to_numpy()
    feats = feature_sets(df)
    q = sample_queries(gestures, per_gesture=args.per_gesture, seed=args.seed)

    metrics: dict = {
        'embedder': args.embedder_id,
        'dataset': {'frames': int(len(df)), 'trials': int(df['trial'].nunique()),
                    'surgeons': int(df['subject'].nunique()),
                    'gesture_frames': dict(sorted(Counter(gestures).items(), key=lambda kv: int(kv[0][1:]))),
                    'queries': int(len(q)), 'query_gestures': sorted(set(gestures[q]), key=lambda g: int(g[1:])),
                    'bytes_on_disk': store.bytes_on_disk(args.embedder_id),
                    'bytes_per_frame': round(store.bytes_on_disk(args.embedder_id) / len(df), 1)},
        'features': {},
    }
    for name, x in feats.items():
        print(f'evaluating {name} ({x.shape[1]} dims)', flush=True)
        metrics['features'][name] = {'dims': int(x.shape[1]),
                                     'retrieval': retrieval_precision(x, gestures, subjects, q),
                                     'knn': knn_classification(x, gestures, subjects),
                                     'linear_probe': linear_probe(x, gestures, subjects)}

    print('tiered search', flush=True)
    metrics['tiered'] = {
        'cheap': 'kin_motion', 'rich': 'fused', 'corpus_frames': int(len(df)),
        'full_search_precision_at_10_macro': metrics['features']['fused']['retrieval']['precision_at_10_macro'],
        'shortlists': [tiered_precision(feats['kin_motion'], feats['fused'], gestures, subjects, q, m) for m in SHORTLISTS],
    }

    print('ann', flush=True)
    metrics['ann'] = ann_report(feats['image'], feats['image'][q], k=10)

    if args.zero_shot:
        from suturing_pipeline.moments.embedders import ClipTorchEmbedder

        print('zero-shot', flush=True)
        clip = ClipTorchEmbedder()
        labels = [g for g in GESTURES if g in set(gestures[q])]
        texts = clip.embed_texts([f'a surgical robot {GESTURES[g]}' for g in labels])
        metrics['zero_shot'] = {'prompt': 'a surgical robot <gesture description>', 'gestures': labels,
                                **zero_shot(feats['image'], texts, gestures, labels)}

    if args.compare_id:
        print(f'comparing with {args.compare_id}', flush=True)
        # The second encoder may cover only some trials (e.g. one per surgeon). Both encoders are scored on
        # exactly the same frames and queries, so the gap measures the encoder, not the sample.
        other = store.load(args.compare_id)
        key = ['trial', 'frame_index']
        merged = df[key].reset_index().merge(other[key].reset_index(), on=key, suffixes=('', '_o'))
        if merged.empty:
            raise SystemExit('no frames in common with the compare store')
        ref_sub = df.iloc[merged['index'].to_numpy()].reset_index(drop=True)
        cmp_sub = other.iloc[merged['index_o'].to_numpy()].reset_index(drop=True)
        r_feats, o_feats = feature_sets(ref_sub), feature_sets(cmp_sub)
        g_sub, s_sub = ref_sub['gesture'].to_numpy(), ref_sub['subject'].to_numpy()
        q_sub = sample_queries(g_sub, per_gesture=args.per_gesture, seed=args.seed, min_count=10)
        cos = np.sum(r_feats['image'] * o_feats['image'], axis=1)
        cmp = {'embedder': args.compare_id, 'frames': int(len(merged)),
               'trials': sorted(ref_sub['trial'].unique().tolist()), 'queries': int(len(q_sub)),
               'cosine_mean': round(float(cos.mean()), 5), 'cosine_min': round(float(cos.min()), 5)}
        for name in ('image', 'fused'):
            base = retrieval_precision(r_feats[name], g_sub, s_sub, q_sub)['precision_at_10_macro']
            p = retrieval_precision(o_feats[name], g_sub, s_sub, q_sub)['precision_at_10_macro']
            cmp[f'{name}_reference_precision_at_10_macro'] = base
            cmp[f'{name}_precision_at_10_macro'] = p
            cmp[f'{name}_gap_vs_reference'] = round(base - p, 4)
        metrics['compare'] = cmp

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(metrics, indent=1))
    print(json.dumps({k: metrics['features'][k]['retrieval']['precision_at_10_macro'] for k in feats}, indent=1))
    print('chance', metrics['features']['image']['retrieval']['chance_macro'])


if __name__ == '__main__':
    main()
