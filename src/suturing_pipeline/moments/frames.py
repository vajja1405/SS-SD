"""Sampled Suturing frames paired with kinematics and gesture labels.

Video and kinematics are both 30 Hz in JIGSAWS, so video frame ``i`` (0-based) matches kinematics row ``i``.
Transcription files give inclusive 1-based ``start end gesture`` ranges; they are converted to 0-based here.
Frames outside every labeled range keep ``gesture=None`` (the idle start and end of a trial).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from ..data.jigsaws_metafile_layout import read_metafile_rows

# Gesture vocabulary for Suturing, from the JIGSAWS release (Gao et al., 2014).
GESTURES = {
    'G1': 'reaching for the needle with the right hand',
    'G2': 'positioning the needle',
    'G3': 'pushing the needle through the tissue',
    'G4': 'transferring the needle from the left hand to the right hand',
    'G5': 'moving to the center with the needle in grip',
    'G6': 'pulling the suture with the left hand',
    'G8': 'orienting the needle',
    'G9': 'using the right hand to help tighten the suture',
    'G10': 'loosening more suture',
    'G11': 'dropping the suture and moving to the end points',
}


@dataclass(frozen=True)
class Trial:
    name: str          # e.g. 'B001'
    subject: str       # surgeon id, e.g. 'B'
    skill: str         # self-reported N / I / E
    grs: int | None    # global rating score


@dataclass(frozen=True)
class Frame:
    trial: str
    subject: str
    skill: str
    frame_index: int
    rgb: np.ndarray            # H x W x 3, uint8
    kin_row: np.ndarray        # 76 floats
    gesture: str | None


def list_trials(root: str | Path) -> list[Trial]:
    """Trials listed in ``meta_file_Suturing.txt`` that also have video, kinematics and a transcription."""
    root = Path(root)
    trials = []
    for row in read_metafile_rows(root / 'meta_file_Suturing.txt'):
        name = row.trial_name.replace('Suturing_', '')
        if not name:
            continue
        paths = trial_paths(root, name)
        if not all(p.exists() for p in paths.values()):
            continue
        grs = row.skill_grs.strip()
        trials.append(Trial(name=name, subject=name[0], skill=row.skill_self_proclaimed_letter,
                            grs=int(grs) if grs.isdigit() else None))
    return trials


def trial_paths(root: str | Path, trial: str, capture: str = 'capture1') -> dict[str, Path]:
    root = Path(root)
    return {
        'video': root / 'video' / f'Suturing_{trial}_{capture}.avi',
        'kinematics': root / 'kinematics' / 'AllGestures' / f'Suturing_{trial}.txt',
        'transcription': root / 'transcriptions' / f'Suturing_{trial}.txt',
    }


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def gesture_per_frame(transcription: str | Path, n_frames: int) -> list[str | None]:
    """0-based per-frame gesture labels from an inclusive, 1-based transcription file."""
    labels: list[str | None] = [None] * n_frames
    for line in Path(transcription).read_text().splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        start, end, gesture = int(parts[0]) - 1, int(parts[1]) - 1, parts[2]
        for i in range(max(start, 0), min(end, n_frames - 1) + 1):
            labels[i] = gesture
    return labels


def iter_frames(root: str | Path, trial: Trial, *, capture: str = 'capture1', stride: int = 10,
                labeled_only: bool = True) -> Iterator[Frame]:
    """Decode the trial's video once, front to back, and yield every ``stride``-th frame.

    Sequential reads are used instead of seeking because seeking in AVI files is slow and can land on the
    wrong frame with some codecs.
    """
    if stride < 1:
        raise ValueError('stride must be >= 1')
    paths = trial_paths(root, trial.name, capture)
    kin = np.loadtxt(paths['kinematics'], dtype=np.float32)
    if kin.ndim == 1:
        kin = kin.reshape(1, -1)
    labels = gesture_per_frame(paths['transcription'], len(kin))
    cap = cv2.VideoCapture(str(paths['video']))
    if not cap.isOpened():
        raise FileNotFoundError(f'cannot open video {paths["video"]}')
    try:
        idx = 0
        while idx < len(kin):
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            if idx % stride == 0 and (labels[idx] is not None or not labeled_only):
                yield Frame(trial=trial.name, subject=trial.subject, skill=trial.skill, frame_index=idx,
                            rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), kin_row=kin[idx], gesture=labels[idx])
            idx += 1
    finally:
        cap.release()


def read_frame(root: str | Path, trial: str, frame_index: int, capture: str = 'capture1') -> np.ndarray:
    """One RGB frame, for showing search results."""
    cap = cv2.VideoCapture(str(trial_paths(root, trial, capture)['video']))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            raise ValueError(f'cannot read frame {frame_index} of {trial}')
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
