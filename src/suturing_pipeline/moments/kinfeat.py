"""Motion descriptors from robot kinematics: the cheap tier.

Kinematics are recorded for every frame anyway, so describing a moment by its motion costs no image model.
Only the two patient-side ("slave") arms are used; the master arms mirror the surgeon's hands and repeat
the same motion.

Per arm (19 raw columns: tip xyz, rotation R (9), translational velocity (3), rotational velocity (3),
gripper angle (1)) the descriptor holds

* ``pose``   tip xyz + R at the frame                                  (12)
* ``motion`` mean and std over a +/- ``half_window`` frame window of
             translational velocity, rotational velocity and gripper   (14)

``kind='motion'`` drops the pose part: absolute positions depend on how each surgeon's session was set up,
so they can help within one surgeon and hurt across surgeons. The evaluation reports both.
"""
from __future__ import annotations

import numpy as np

SLAVE_BLOCKS = (38, 57)          # 0-based start of slave-left and slave-right blocks in the 76 columns
POSE = slice(0, 12)
DYNAMIC = slice(12, 19)


def window_features(kin: np.ndarray, index: int, *, half_window: int = 15, kind: str = 'full') -> np.ndarray:
    if kind not in ('full', 'motion'):
        raise ValueError(f'unknown kind {kind!r}')
    lo, hi = max(0, index - half_window), min(len(kin), index + half_window + 1)
    parts = []
    for start in SLAVE_BLOCKS:
        block = kin[:, start:start + 19]
        if kind == 'full':
            parts.append(block[index, POSE])
        window = block[lo:hi, DYNAMIC]
        parts.append(window.mean(axis=0))
        parts.append(window.std(axis=0))
    return np.concatenate(parts).astype(np.float32)


def standardize(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Z-score each column over the corpus, then L2-normalize rows so inner product = cosine similarity."""
    z = (x - x.mean(axis=0)) / (x.std(axis=0) + eps)
    return l2_normalize(z)


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + eps)
