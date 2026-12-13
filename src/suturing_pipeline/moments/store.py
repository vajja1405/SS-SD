"""Versioned feature artifacts: one Parquet shard + one JSON manifest per (trial, capture, embedder).

The manifest records an artifact key: a hash of the input files (video, kinematics, transcription), the
embedder id, the sampling stride, and the descriptor settings. ``is_current`` compares keys, so

* re-running the pipeline skips shards whose inputs and settings have not changed;
* changing the model, its runtime or precision, or the stride produces new shards rather than mixing
  vectors from two encoders into one index;
* editing a transcription invalidates only that trial.

The manifest is written after the Parquet file, so an interrupted run leaves a shard without a manifest,
which is treated as not current and rebuilt.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .embedders import Embedder
from .frames import Trial, file_sha256, iter_frames, trial_paths
from .kinfeat import window_features

SCHEMA_VERSION = 1
KIN_HALF_WINDOW = 15


def artifact_key(input_hashes: dict[str, str], embedder_id: str, stride: int, capture: str, dtype: str) -> str:
    payload = json.dumps({'schema': SCHEMA_VERSION, 'inputs': input_hashes, 'embedder': embedder_id,
                          'stride': stride, 'capture': capture, 'dtype': dtype,
                          'kin_half_window': KIN_HALF_WINDOW}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass
class BuildResult:
    trial: str
    status: str            # 'built' | 'skipped'
    frames: int = 0
    seconds_decode: float = 0.0
    seconds_embed: float = 0.0
    bytes_written: int = 0


class FeatureStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _dir(self, embedder_id: str) -> Path:
        return self.root / embedder_id

    def shard(self, embedder_id: str, trial: str, capture: str) -> tuple[Path, Path]:
        d = self._dir(embedder_id)
        return d / f'{trial}_{capture}.parquet', d / f'{trial}_{capture}.json'

    def is_current(self, embedder_id: str, trial: str, capture: str, key: str) -> bool:
        parquet, manifest = self.shard(embedder_id, trial, capture)
        if not (parquet.exists() and manifest.exists()):
            return False
        try:
            return json.loads(manifest.read_text()).get('key') == key
        except json.JSONDecodeError:
            return False

    def build_trial(self, data_root: str | Path, trial: Trial, embedder: Embedder, *, capture: str = 'capture1',
                    stride: int = 10, batch_size: int = 32, dtype: str = 'float16') -> BuildResult:
        if dtype not in ('float16', 'float32'):
            raise ValueError('dtype must be float16 or float32')
        paths = trial_paths(data_root, trial.name, capture)
        hashes = {k: file_sha256(p) for k, p in paths.items()}
        key = artifact_key(hashes, embedder.id, stride, capture, dtype)
        if self.is_current(embedder.id, trial.name, capture, key):
            return BuildResult(trial.name, 'skipped')

        kin_all = np.loadtxt(paths['kinematics'], dtype=np.float32)
        rows, batch = [], []
        t_decode = t_embed = 0.0

        def flush():
            nonlocal t_embed
            t0 = time.perf_counter()
            vecs = embedder.embed_images([f.rgb for f in batch])
            t_embed += time.perf_counter() - t0
            for f, v in zip(batch, vecs):
                rows.append({
                    'trial': f.trial, 'subject': f.subject, 'skill': f.skill, 'capture': capture,
                    'frame_index': f.frame_index, 'gesture': f.gesture,
                    'embedding': v.astype(dtype),
                    'kin_full': window_features(kin_all, f.frame_index, half_window=KIN_HALF_WINDOW, kind='full'),
                    'kin_motion': window_features(kin_all, f.frame_index, half_window=KIN_HALF_WINDOW, kind='motion'),
                })
            batch.clear()

        t0 = time.perf_counter()
        for frame in iter_frames(data_root, trial, capture=capture, stride=stride):
            batch.append(frame)
            if len(batch) == batch_size:
                t_decode += time.perf_counter() - t0
                flush()
                t0 = time.perf_counter()
        t_decode += time.perf_counter() - t0
        if batch:
            flush()

        parquet, manifest = self.shard(embedder.id, trial.name, capture)
        parquet.parent.mkdir(parents=True, exist_ok=True)
        table = _to_table(rows, embedder.dim, dtype)
        tmp = parquet.with_suffix('.parquet.tmp')
        pq.write_table(table, tmp, compression='zstd')
        tmp.replace(parquet)
        manifest.write_text(json.dumps({
            'key': key, 'schema': SCHEMA_VERSION, 'trial': trial.name, 'capture': capture,
            'embedder': embedder.id, 'stride': stride, 'dtype': dtype, 'frames': len(rows),
            'inputs': hashes, 'seconds_decode': round(t_decode, 3), 'seconds_embed': round(t_embed, 3),
        }, indent=1))
        return BuildResult(trial.name, 'built', len(rows), t_decode, t_embed, parquet.stat().st_size)

    def load(self, embedder_id: str, capture: str = 'capture1') -> pd.DataFrame:
        """All current shards for one embedder, as one frame-level table (embeddings as float32 arrays)."""
        d = self._dir(embedder_id)
        shards = sorted(p for p in d.glob(f'*_{capture}.parquet') if p.with_suffix('.json').exists())
        if not shards:
            raise FileNotFoundError(f'no feature shards for {embedder_id} in {d}')
        df = pd.concat([pq.read_table(p).to_pandas() for p in shards], ignore_index=True)
        return df.sort_values(['trial', 'frame_index'], ignore_index=True)

    def bytes_on_disk(self, embedder_id: str) -> int:
        return sum(p.stat().st_size for p in self._dir(embedder_id).glob('*.parquet'))


def _to_table(rows: list[dict], dim: int, dtype: str) -> pa.Table:
    vec_type = pa.float16() if dtype == 'float16' else pa.float32()

    def fixed(col, width, typ):
        flat = np.concatenate([r[col] for r in rows]) if rows else np.zeros(0)
        return pa.FixedSizeListArray.from_arrays(pa.array(flat, type=typ), width)

    n_full = len(rows[0]['kin_full']) if rows else 52
    n_motion = len(rows[0]['kin_motion']) if rows else 28
    return pa.table({
        'trial': pa.array([r['trial'] for r in rows], pa.string()),
        'subject': pa.array([r['subject'] for r in rows], pa.string()),
        'skill': pa.array([r['skill'] for r in rows], pa.string()),
        'capture': pa.array([r['capture'] for r in rows], pa.string()),
        'frame_index': pa.array([r['frame_index'] for r in rows], pa.int32()),
        'gesture': pa.array([r['gesture'] for r in rows], pa.string()),
        'embedding': fixed('embedding', dim, vec_type),
        'kin_full': fixed('kin_full', n_full, pa.float32()),
        'kin_motion': fixed('kin_motion', n_motion, pa.float32()),
    })


def column_matrix(df: pd.DataFrame, column: str) -> np.ndarray:
    """Stack a fixed-size-list column into an (N, d) float32 matrix."""
    return np.stack(df[column].to_numpy()).astype(np.float32)
