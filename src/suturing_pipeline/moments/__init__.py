"""Moment search: featurize every sampled Suturing frame once, then search, evaluate and gate on it.

Pipeline
--------
1. ``frames``     walk a trial's video and pair each sampled frame with its kinematics row and gesture label.
2. ``kinfeat``    turn the robot kinematics around a frame into a motion descriptor (no image model needed).
3. ``embedders``  image encoders behind one interface: CLIP in PyTorch, the same CLIP in ONNX Runtime
                  (fp32 or INT8), and a deterministic hash embedder for tests.
4. ``store``      versioned Parquet artifacts keyed by input-file hashes + embedder id + sampling, so a
                  re-run skips work that is already done and a model change never mixes with old vectors.
5. ``retrieval``  exact and approximate (HNSW) indexes, leave-one-surgeon-out evaluation, and a two-tier
                  search that uses the free kinematics signal before paying for image features.
6. ``gate``       compares a metrics file with a committed baseline and fails on regressions.

Heavy dependencies (torch, open_clip, onnxruntime, faiss) are imported lazily so the unit tests and the
gate run on a plain NumPy/pandas install.
"""
