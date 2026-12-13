"""Moment search: frame alignment, versioned artifacts, leakage-safe evaluation, tiers and the regression gate.

Runs on a tiny synthetic JIGSAWS-shaped dataset written to a temp folder, with the hash embedder, so it needs
no real data and no model download.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from suturing_pipeline.moments import gate
from suturing_pipeline.moments.embedders import HashEmbedder, preprocess
from suturing_pipeline.moments.frames import gesture_per_frame, iter_frames, list_trials
from suturing_pipeline.moments.kinfeat import l2_normalize, window_features
from suturing_pipeline.moments.retrieval import (fuse, knn_classification, retrieval_precision, sample_queries,
                                                 tiered_precision)
from suturing_pipeline.moments.store import FeatureStore, column_matrix

N_FRAMES = 60
SEGMENTS = [(1, 20, 'G1'), (21, 40, 'G3'), (41, 55, 'G6')]          # 1-based inclusive; 56-60 unlabeled
COLORS = {'G1': (200, 40, 40), 'G3': (40, 200, 40), 'G6': (40, 40, 200), None: (128, 128, 128)}


def _write_trial(root: Path, trial: str):
    labels = gesture_per_frame_from_segments()
    writer = cv2.VideoWriter(str(root / 'video' / f'Suturing_{trial}_capture1.avi'),
                             cv2.VideoWriter_fourcc(*'MJPG'), 30, (64, 48))
    rng = np.random.default_rng(ord(trial[0]))
    for i in range(N_FRAMES):
        img = np.full((48, 64, 3), COLORS[labels[i]], np.uint8)
        img = np.clip(img + rng.integers(-10, 10, img.shape), 0, 255).astype(np.uint8)
        writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    writer.release()
    kin = rng.normal(0, 0.01, (N_FRAMES, 76)).astype(np.float32)
    kin[:, 0] = np.arange(N_FRAMES)                                   # row id, to check alignment
    speed = {'G1': 1.0, 'G3': -1.0, 'G6': 0.0, None: 0.5}
    for i, g in enumerate(labels):
        kin[i, 38 + 12] = speed[g]                                     # slave-left translational velocity x
    np.savetxt(root / 'kinematics' / 'AllGestures' / f'Suturing_{trial}.txt', kin, fmt='%.6f')
    (root / 'transcriptions' / f'Suturing_{trial}.txt').write_text(
        '\n'.join(f'{s} {e} {g}' for s, e, g in SEGMENTS) + '\n')


def gesture_per_frame_from_segments():
    labels = [None] * N_FRAMES
    for s, e, g in SEGMENTS:
        for i in range(s - 1, e):
            labels[i] = g
    return labels


@pytest.fixture()
def data_root(tmp_path):
    root = tmp_path / 'Suturing'
    for sub in ('video', 'kinematics/AllGestures', 'transcriptions'):
        (root / sub).mkdir(parents=True)
    trials = ['B001', 'C001', 'D001']
    for t in trials:
        _write_trial(root, t)
    (root / 'meta_file_Suturing.txt').write_text(
        ''.join(f'Suturing_{t}\t\tN\t13\t\t3\t2\t1\t2\t2\t3\n' for t in trials))
    return root


def test_transcription_is_converted_to_zero_based(tmp_path):
    p = tmp_path / 't.txt'
    p.write_text('2 3 G1\n5 5 G3\n')
    assert gesture_per_frame(p, 6) == [None, 'G1', 'G1', None, 'G3', None]


def test_frames_are_sampled_aligned_and_labeled(data_root):
    trial = list_trials(data_root)[0]
    frames = list(iter_frames(data_root, trial, stride=10))
    assert [f.frame_index for f in frames] == [0, 10, 20, 30, 40, 50]      # frame 50 is labeled G6 (row 51)
    assert all(int(f.kin_row[0]) == f.frame_index for f in frames)
    assert [f.gesture for f in frames] == ['G1', 'G1', 'G3', 'G3', 'G6', 'G6']
    everything = list(iter_frames(data_root, trial, stride=1, labeled_only=False))
    assert len(everything) == N_FRAMES and everything[-1].gesture is None


def test_store_builds_once_then_skips_and_rebuilds_only_what_changed(data_root, tmp_path):
    store, emb = FeatureStore(tmp_path / 'store'), HashEmbedder()
    trials = list_trials(data_root)
    assert {store.build_trial(data_root, t, emb, stride=5).status for t in trials} == {'built'}
    assert {store.build_trial(data_root, t, emb, stride=5).status for t in trials} == {'skipped'}

    # editing one transcription invalidates that trial only
    tr = data_root / 'transcriptions' / 'Suturing_C001.txt'
    tr.write_text(tr.read_text().replace('41 55 G6', '41 56 G6'))
    assert [store.build_trial(data_root, t, emb, stride=5).status for t in trials] == ['skipped', 'built', 'skipped']

    # a different sampling rate or encoder never reuses old vectors
    assert store.build_trial(data_root, trials[0], emb, stride=10).status == 'built'
    other = HashEmbedder(seed=1)
    assert store.build_trial(data_root, trials[0], other, stride=5).status == 'built'
    assert store.shard(other.id, 'B001', 'capture1')[0].parent != store.shard(emb.id, 'B001', 'capture1')[0].parent


def test_interrupted_write_is_rebuilt(data_root, tmp_path):
    store, emb = FeatureStore(tmp_path / 'store'), HashEmbedder()
    trial = list_trials(data_root)[0]
    store.build_trial(data_root, trial, emb, stride=5)
    store.shard(emb.id, trial.name, 'capture1')[1].unlink()            # manifest is written last
    assert store.build_trial(data_root, trial, emb, stride=5).status == 'built'


def test_loaded_table_has_vectors_and_descriptors(data_root, tmp_path):
    store, emb = FeatureStore(tmp_path / 'store'), HashEmbedder()
    for t in list_trials(data_root):
        store.build_trial(data_root, t, emb, stride=5, dtype='float16')
    df = store.load(emb.id)
    assert len(df) == 3 * 11                                             # frames 0..50 step 5, all labeled
    x = column_matrix(df, 'embedding')
    assert x.shape == (33, emb.dim)
    assert np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-2)        # float16 storage keeps unit norm
    assert column_matrix(df, 'kin_full').shape[1] == 52
    assert column_matrix(df, 'kin_motion').shape[1] == 28


def test_window_features_shape_and_kind():
    kin = np.random.default_rng(0).normal(size=(100, 76)).astype(np.float32)
    assert window_features(kin, 0, kind='full').shape == (52,)
    assert window_features(kin, 99, kind='motion').shape == (28,)
    with pytest.raises(ValueError):
        window_features(kin, 0, kind='pose')


def test_preprocess_is_clip_shaped():
    out = preprocess([np.zeros((480, 640, 3), np.uint8)])
    assert out.shape == (1, 3, 224, 224) and out.dtype == np.float32


def test_retrieval_never_returns_the_same_surgeon():
    # Surgeon A's frames are perfect matches for each other but carry the wrong label for surgeon B's queries.
    x = l2_normalize(np.array([[1, 0], [1, 0.01], [0, 1], [0.01, 1]], np.float32))
    gestures = np.array(['G1', 'G1', 'G3', 'G1'])
    subjects = np.array(['A', 'A', 'B', 'B'])
    res = retrieval_precision(x, gestures, subjects, np.array([0]), ks=(1,))
    assert res['precision_at_1_micro'] == 1.0          # nearest allowed frame is row 3 (surgeon B, G1), not row 1
    res = retrieval_precision(x, gestures, subjects, np.array([2]), ks=(1,))
    assert res['precision_at_1_micro'] == 0.0          # row 3 (same surgeon) is excluded


def _clusters(seed=0, per=30):
    rng = np.random.default_rng(seed)
    centers = np.eye(3, 8)
    x, g, s = [], [], []
    for subj in 'BCD':
        for c, name in enumerate(['G1', 'G3', 'G6']):
            x.append(centers[c] + rng.normal(0, 0.1, (per, 8)))
            g += [name] * per
            s += [subj] * per
    return l2_normalize(np.concatenate(x)), np.array(g), np.array(s)


def test_knn_classification_and_chance():
    x, g, s = _clusters()
    rep = knn_classification(x, g, s, k=5)
    assert rep['accuracy'] > 0.95 and rep['macro_f1'] > 0.95
    q = sample_queries(g, per_gesture=10)
    res = retrieval_precision(x, g, s, q)
    assert res['precision_at_10_macro'] > 0.95 and abs(res['chance_macro'] - 1 / 3) < 0.01


def test_tiered_search_with_full_shortlist_matches_full_search():
    x, g, s = _clusters()
    noise = l2_normalize(np.random.default_rng(1).normal(size=x.shape).astype(np.float32))
    q = sample_queries(g, per_gesture=10)
    full = retrieval_precision(x, g, s, q)['precision_at_10_macro']
    tiered = tiered_precision(noise, x, g, s, q, shortlist=len(x))
    assert tiered['precision_at_10_macro'] == pytest.approx(full)
    small = tiered_precision(noise, x, g, s, q, shortlist=12)
    assert small['image_features_per_query'] == 12 and small['share_of_corpus_needing_image_features'] <= 1


def test_fuse_is_mean_of_cosines():
    a = l2_normalize(np.random.default_rng(2).normal(size=(4, 5)).astype(np.float32))
    b = l2_normalize(np.random.default_rng(3).normal(size=(4, 3)).astype(np.float32))
    f = fuse(a, b)
    assert np.allclose(f @ f.T, ((a @ a.T) + (b @ b.T)) / 2, atol=1e-5)


def test_ann_recall_on_small_corpus():
    pytest.importorskip('faiss')
    from suturing_pipeline.moments.retrieval import ann_report

    x = l2_normalize(np.random.default_rng(4).normal(size=(500, 16)).astype(np.float32))
    rep = ann_report(x, x[:20], k=5)
    assert rep['recall_at_k'] >= 0.9


def test_gate_flags_drops_floors_and_missing_metrics():
    rules = [{'path': 'clip.p10', 'max_drop': 0.02}, {'path': 'ann.recall', 'min': 0.95},
             {'path': 'int8.gap', 'max': 0.02}]
    base = {'clip': {'p10': 0.60}, 'ann': {'recall': 0.99}, 'int8': {'gap': 0.0}}
    assert gate.check({'clip': {'p10': 0.59}, 'ann': {'recall': 0.97}, 'int8': {'gap': 0.01}}, base, rules) == []
    fails = gate.check({'clip': {'p10': 0.55}, 'ann': {'recall': 0.90}, 'int8': {'gap': 0.05}}, base, rules)
    assert len(fails) == 3
    assert gate.check({'clip': {}, 'ann': {'recall': 1}, 'int8': {'gap': 0}}, base, rules) == ['clip.p10: missing from metrics']


def test_gate_config_paths_exist_in_committed_metrics():
    """Every rule must point at a metric the evaluation actually writes, and the baseline passes its own
    regression gate."""
    repo = Path(__file__).resolve().parents[1]
    cfg, base = repo / 'configs' / 'moments_gate.json', repo / 'docs' / 'moment-search-baseline.json'
    if not (cfg.exists() and base.exists()):
        pytest.skip('gate config or baseline not committed yet')
    gates, metrics = json.loads(cfg.read_text()), json.loads(base.read_text())
    assert gate.check(metrics, metrics, gates['regression']) == []
    assert not [f for f in gate.check(metrics, metrics, gates['promotion']) if 'missing' in f]


def test_linear_probe_holds_out_each_surgeon():
    pytest.importorskip('sklearn')
    from suturing_pipeline.moments.retrieval import linear_probe

    x, g, s = _clusters()
    rep = linear_probe(x, g, s)
    assert rep['frames'] == len(x) and rep['accuracy'] > 0.95
