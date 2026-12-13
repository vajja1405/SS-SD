"""Search and evaluation over featurized frames.

Leakage control
---------------
Neighbouring frames of the same trial look almost identical, so a naive nearest-neighbour test would score
near 100% by matching a frame to the frame next to it. Every evaluation here is **leave-one-surgeon-out**:
a query from surgeon B may only retrieve frames from surgeons C-I. Labels (gestures) are used only to
score results, never to build features.

Chance level is reported next to every precision: for a query of gesture g it is the share of g among the
frames the query is allowed to retrieve.
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np

from .kinfeat import l2_normalize


# ---------------------------------------------------------------- indexes

def build_index(x: np.ndarray, kind: str = 'flat', *, hnsw_m: int = 32, ef_search: int = 64):
    """Inner-product index over L2-normalized rows (so scores are cosine similarities)."""
    import faiss

    x = np.ascontiguousarray(x, dtype=np.float32)
    if kind == 'flat':
        index = faiss.IndexFlatIP(x.shape[1])
    elif kind == 'hnsw':
        index = faiss.IndexHNSWFlat(x.shape[1], hnsw_m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 2 * hnsw_m
        index.hnsw.efSearch = ef_search
    else:
        raise ValueError(f'unknown index kind {kind!r}')
    index.add(x)
    return index


def ann_report(x: np.ndarray, queries: np.ndarray, k: int = 10, *, hnsw_m: int = 32, ef_search: int = 64) -> dict:
    """Recall of HNSW against exact search, plus per-query latency for both (single-query calls)."""
    flat, hnsw = build_index(x, 'flat'), None
    t0 = time.perf_counter()
    hnsw = build_index(x, 'hnsw', hnsw_m=hnsw_m, ef_search=ef_search)
    build_s = time.perf_counter() - t0
    q = np.ascontiguousarray(queries, dtype=np.float32)
    _, exact = flat.search(q, k)
    _, approx = hnsw.search(q, k)
    recall = float(np.mean([len(set(a) & set(e)) / k for a, e in zip(approx, exact)]))

    def latency(index):
        times = []
        for row in q:
            t = time.perf_counter()
            index.search(row[None], k)
            times.append((time.perf_counter() - t) * 1000)
        return {'p50_ms': round(float(np.percentile(times, 50)), 4), 'p95_ms': round(float(np.percentile(times, 95)), 4)}

    return {'vectors': int(len(x)), 'dim': int(x.shape[1]), 'k': k, 'hnsw_m': hnsw_m, 'ef_search': ef_search,
            'recall_at_k': round(recall, 4), 'hnsw_build_s': round(build_s, 3),
            'flat': latency(flat), 'hnsw': latency(hnsw)}


# ---------------------------------------------------------------- query sampling

def sample_queries(gestures: np.ndarray, per_gesture: int = 60, seed: int = 0,
                   min_count: int = 20) -> np.ndarray:
    """Up to ``per_gesture`` query rows for each gesture with at least ``min_count`` frames (balanced)."""
    rng = np.random.default_rng(seed)
    picks = []
    for g, n in sorted(Counter(gestures).items()):
        if n < min_count:
            continue
        rows = np.flatnonzero(gestures == g)
        picks.append(rng.choice(rows, size=min(per_gesture, n), replace=False))
    return np.sort(np.concatenate(picks))


# ---------------------------------------------------------------- evaluation

def _masked_scores(x: np.ndarray, q_rows: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    scores = x[q_rows] @ x.T
    scores[subjects[q_rows][:, None] == subjects[None, :]] = -np.inf
    return scores


def retrieval_precision(x: np.ndarray, gestures: np.ndarray, subjects: np.ndarray, q_rows: np.ndarray,
                        ks: tuple[int, ...] = (1, 10)) -> dict:
    """Leave-one-surgeon-out precision@k: share of the top-k frames (other surgeons only) with the query's gesture."""
    scores = _masked_scores(x, q_rows, subjects)
    kmax = max(ks)
    top = np.argpartition(-scores, kmax, axis=1)[:, :kmax]
    order = np.take_along_axis(scores, top, axis=1).argsort(axis=1)[:, ::-1]
    top = np.take_along_axis(top, order, axis=1)
    hits = gestures[top] == gestures[q_rows][:, None]
    q_g = gestures[q_rows]
    out = {'queries': int(len(q_rows))}
    for k in ks:
        per_query = hits[:, :k].mean(axis=1)
        out[f'precision_at_{k}_macro'] = round(_macro(per_query, q_g), 4)
        out[f'precision_at_{k}_micro'] = round(float(per_query.mean()), 4)
    out['chance_macro'] = round(_macro(_chance(gestures, subjects, q_rows), q_g), 4)
    out['per_gesture_p_at_10'] = {g: round(float(hits[q_g == g, :10].mean()), 4) for g in sorted(set(q_g))}
    return out


def _chance(gestures, subjects, q_rows):
    chance = np.empty(len(q_rows))
    for i, r in enumerate(q_rows):
        allowed = subjects != subjects[r]
        chance[i] = np.mean(gestures[allowed] == gestures[r])
    return chance


def _macro(values: np.ndarray, groups: np.ndarray) -> float:
    return float(np.mean([values[groups == g].mean() for g in sorted(set(groups))]))


def knn_classification(x: np.ndarray, gestures: np.ndarray, subjects: np.ndarray, k: int = 10,
                       chunk: int = 1024) -> dict:
    """Label every frame by a similarity-weighted vote of its k nearest frames from other surgeons."""
    classes = np.array(sorted(set(gestures)))
    cls_idx = {c: i for i, c in enumerate(classes)}
    y = np.array([cls_idx[g] for g in gestures])
    pred = np.empty(len(x), dtype=int)
    for s in range(0, len(x), chunk):
        rows = np.arange(s, min(s + chunk, len(x)))
        scores = _masked_scores(x, rows, subjects)
        top = np.argpartition(-scores, k, axis=1)[:, :k]
        w = np.take_along_axis(scores, top, axis=1)
        votes = np.zeros((len(rows), len(classes)))
        np.add.at(votes, (np.repeat(np.arange(len(rows)), k), y[top].ravel()), np.maximum(w, 0).ravel() + 1e-6)
        pred[rows] = votes.argmax(axis=1)
    return _classification_report(y, pred, classes)


def _classification_report(y: np.ndarray, pred: np.ndarray, classes: np.ndarray) -> dict:
    f1s = []
    for c in range(len(classes)):
        tp = np.sum((pred == c) & (y == c))
        fp = np.sum((pred == c) & (y != c))
        fn = np.sum((pred != c) & (y == c))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    majority = Counter(y).most_common(1)[0][1] / len(y)
    return {'frames': int(len(y)), 'accuracy': round(float(np.mean(pred == y)), 4),
            'macro_f1': round(float(np.mean(f1s)), 4), 'majority_class_accuracy': round(float(majority), 4)}


def linear_probe(x: np.ndarray, gestures: np.ndarray, subjects: np.ndarray, c: float = 1.0) -> dict:
    """Leave-one-surgeon-out logistic regression on frozen features: train on 7 surgeons, test on the 8th.

    Classes are re-weighted by frequency, because G3 alone is a third of the frames and an unweighted
    model would mostly learn to say G3.
    """
    from sklearn.linear_model import LogisticRegression

    classes = np.array(sorted(set(gestures)))
    y = np.searchsorted(classes, gestures)
    pred = np.empty_like(y)
    for s in sorted(set(subjects)):
        test = subjects == s
        clf = LogisticRegression(C=c, max_iter=2000, class_weight='balanced')
        clf.fit(x[~test], y[~test])
        pred[test] = clf.predict(x[test])
    return _classification_report(y, pred, classes)


def zero_shot(image_x: np.ndarray, text_x: np.ndarray, gestures: np.ndarray, labels: list[str], k: int = 10) -> dict:
    """Classify frames by their closest gesture description, and retrieve frames for each description."""
    classes = np.array(labels)
    keep = np.isin(gestures, classes)
    y = np.array([labels.index(g) for g in gestures[keep]])
    sims = image_x[keep] @ text_x.T
    report = _classification_report(y, sims.argmax(axis=1), classes)
    sub_g = gestures[keep]
    per_text = {}
    for j, g in enumerate(labels):
        top = np.argsort(-sims[:, j])[:k]
        per_text[g] = round(float(np.mean(sub_g[top] == g)), 4)
    report['text_query_precision_at_10'] = per_text
    report['text_query_precision_at_10_mean'] = round(float(np.mean(list(per_text.values()))), 4)
    return report


def fuse(*blocks: np.ndarray) -> np.ndarray:
    """Equal-weight fusion: concatenate unit vectors so the inner product is the mean of per-block cosines."""
    return l2_normalize(np.concatenate([l2_normalize(b) for b in blocks], axis=1))


def tiered_precision(cheap: np.ndarray, rich: np.ndarray, gestures: np.ndarray, subjects: np.ndarray,
                     q_rows: np.ndarray, shortlist: int, k: int = 10) -> dict:
    """Tier 1 ranks all allowed frames by the cheap (kinematics) score and keeps ``shortlist`` of them; tier 2
    re-ranks only those with the rich (image + kinematics) score. Image features are needed only for the
    shortlisted frames, so ``image_features_per_query`` is the cost of tier 2."""
    s1 = _masked_scores(cheap, q_rows, subjects)
    m = min(shortlist, s1.shape[1] - 1)
    cand = np.argpartition(-s1, m, axis=1)[:, :m]
    rich_q = rich[q_rows]
    hits = np.empty(len(q_rows))
    touched = set()
    for i, r in enumerate(q_rows):
        c = cand[i][np.isfinite(s1[i, cand[i]])]
        touched.update(c.tolist())
        s2 = rich[c] @ rich_q[i]
        top = c[np.argsort(-s2)[:k]]
        hits[i] = np.mean(gestures[top] == gestures[r])
    return {'shortlist': int(m), 'precision_at_10_macro': round(_macro(hits, gestures[q_rows]), 4),
            'image_features_per_query': int(m),
            'share_of_corpus_needing_image_features': round(len(touched) / len(cheap), 4)}
