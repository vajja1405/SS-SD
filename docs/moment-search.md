# Moment search: featurize, search, evaluate, gate

Find moments in the JIGSAWS Suturing videos that look and move like a given moment, from other surgeons,
and measure how often the results show the same surgical gesture.

The design does the cheap, reusable work once (decode, embed, describe the robot motion, store), then
answers many questions from those stored features, and only pays for image features where they change
the answer. Every number below was measured on the full Suturing set and is reproducible with the
commands at the end.

![Moments like B001 frame 800 (pushing the needle through tissue), from other surgeons only](images/moments-like-B001-f800.jpg)

*Query: trial B001, frame 800 (G3, pushing the needle through the tissue). Results come from surgeons
C, D and E only, at most 2 per trial. 6 of 7 are the same gesture.*

## Pipeline

| Stage | Code | What it does |
|---|---|---|
| Frames | `moments/frames.py` | Decodes each video once, front to back, keeps every 10th frame (3 fps), pairs it with its kinematics row and gesture label (transcriptions are 1-based and inclusive; converted to 0-based). |
| Motion descriptor | `moments/kinfeat.py` | From the two patient-side arms: tool pose at the frame, plus mean and std of translational velocity, rotational velocity and gripper angle over a 1 second window. No image model needed. |
| Image encoders | `moments/embedders.py` | CLIP ViT-B/32 (LAION-2B) in PyTorch, the same tower in ONNX Runtime (fp32 or INT8), and a hash embedder for tests. All share one preprocessing function, so differences come from the runtime, not the resize. |
| Versioned store | `moments/store.py` | One zstd Parquet shard and one manifest per trial and encoder. The key hashes the video, kinematics and transcription files plus encoder id, stride and settings. Re-runs skip current shards; a changed transcription rebuilds only that trial; a new encoder never mixes with old vectors; a run killed mid-write is rebuilt. |
| Search and evaluation | `moments/retrieval.py` | Exact and HNSW (FAISS) indexes, leave-one-surgeon-out retrieval, kNN and linear-probe gesture classification, zero-shot text search, and a two-tier search. |
| Gates | `moments/gate.py`, `configs/moments_gate.json` | A regression gate (CI) and a promotion gate for candidate encoders. |

## Evaluation protocol

* 39 trials, 8 surgeons, 12,922 labeled frames, 10 gestures.
* **Leave one surgeon out.** A query from surgeon B may only retrieve frames from surgeons C to I, and the
  classifiers are trained on 7 surgeons and tested on the 8th. Without this, neighbouring frames of the same
  trial make any method look nearly perfect.
* 600 queries, 60 per gesture, so rare gestures count as much as common ones (macro average).
* Chance level for top-10 precision is **9.7%** (share of the query's gesture among allowed frames).
* Gesture labels are used only to score results, never to build the search features.

## Results

| Features | Dims | Top-10 precision | Top-1 precision | kNN macro-F1 | Linear probe macro-F1 |
|---|---:|---:|---:|---:|---:|
| CLIP image only | 512 | 24.1% | 27.0% | 0.285 | 0.332 |
| Robot motion | 28 | 41.0% | 42.7% | 0.469 | 0.475 |
| Robot motion + tool pose | 52 | 48.1% | 51.8% | 0.526 | 0.531 |
| Image + motion | 540 | 44.9% | 46.7% | 0.496 | 0.573 |
| **Image + motion + pose** | 564 | **49.0%** | **53.2%** | **0.538** | **0.580** |

Chance: 9.7% top-10 precision. Majority-class accuracy: 34.0%.

What this says:

* **General-purpose CLIP is weak on surgical video on its own** (24.1%, 2.5x chance). Its training data has
  little of this domain.
* **The robot's own motion carries most of the signal** and costs nothing to compute: it is recorded anyway.
* **Fusing image and motion beats either alone** for search and classification. A linear probe on the fused
  features (trained per held-out surgeon, class-weighted) reaches 0.580 macro-F1.
* **Zero-shot text search does not work here.** Prompting CLIP with the gesture descriptions labels 1.7% of
  frames correctly (below the 34% majority baseline), and text queries average 14% top-10 precision.
  Text search over this domain needs a fine-tuned encoder; that is future work, not a feature.
* Per gesture (fused, top-10): pushing the needle (G3) 90%, transferring the needle (G4) 73%, pulling the
  suture (G6) 75%. Rare gestures are hard: loosening suture (G10, 145 frames) 0.2%, tightening (G9) 9%.

### Two-tier search

Tier 1 ranks every allowed frame by the motion descriptor and keeps a shortlist; tier 2 re-ranks only the
shortlist with image + motion features.

| Shortlist | Top-10 precision | Image features per query |
|---:|---:|---:|
| all 12,922 frames | 44.9% | 12,922 |
| 50 | 44.7% | 50 |
| 100 | 44.8% | 100 |
| 250 | 44.9% | 250 |

A 50-frame shortlist keeps 99.6% of the precision while computing image features for 0.4% of the corpus
per query. Across all 600 queries, though, the shortlists together touched 76% of the frames, so for a broad
query load the saving is per query (latency, cost of a heavier tier-2 model), not in total featurization.

### Index

HNSW (M=32, efSearch=64) over the 12,922 image vectors: **recall@10 = 99.95%** against exact search, median
query **0.23 ms vs 4.9 ms** exact, built in 0.7 s. At this size exact search is still fine; the point is
that the approximate index loses almost nothing, which matters once the corpus grows to millions of frames.

### Throughput and storage

Full run (PyTorch fp32, 10-core Snapdragon X laptop, batch 32): 12,366 new frames in 980 s, **12.6 frames/s
end to end**. Image encoding was 94% of the time, video decoding 4%. The store is **19.7 MB, about 1.5 KB
per frame** (float16 vectors plus motion descriptors, zstd Parquet). Re-running the command skipped every
finished trial.

## Inference optimization: measured, then not shipped

`scripts/optimize_clip.py` exports the CLIP image tower to ONNX and quantizes it to INT8 (the same approach
as `scripts/optimize_encoder.py` for the KinematicEncoder). Benchmark on 256 real frames, batch 32
([`clip-optimization.json`](clip-optimization.json)):

| Runtime | Images/s | 1 image (ms) | Model size | Cosine to PyTorch (mean / min) |
|---|---:|---:|---:|---:|
| PyTorch fp32 | **15.1** | 123 | | 1.000 / 1.000 |
| ONNX Runtime fp32 | 11.5 | 262 | 352 MB | 1.000 / 1.000 |
| ONNX Runtime INT8 (per-tensor) | 6.7 | 447 | 89 MB | 0.959 / 0.869 |
| ONNX Runtime INT8 (per-channel, MatMul only) | 7.0 | 383 | 96 MB | 0.603 / 0.518 |

On this machine the "optimized" runtimes were slower. The Python build is x64 running under emulation on an
ARM CPU, and INT8 kernels suffer most from emulation. The per-channel INT8 variant broke the encoder outright
(cosine 0.60); the fidelity check caught it before any of its vectors reached an index.

The per-tensor INT8 encoder was then run end to end on one trial per surgeon (3,636 frames) and scored on
the same frames and queries as the reference:

| | PyTorch fp32 | INT8 | Change |
|---|---:|---:|---:|
| Image-only top-10 precision | 18.6% | 15.9% | -2.7 pts |
| Image + motion top-10 precision | 36.9% | 37.1% | +0.2 pts |
| Cosine to fp32 (mean / min) | | 0.946 / 0.817 | |

The promotion gate rejected it ([`int8-promotion-gate.txt`](int8-promotion-gate.txt)): image-only search
lost more than the 2-point limit and the vectors drifted below the 0.98 cosine floor. Fused search was
unaffected, because the motion descriptor carries most of the signal. The reference encoder stays PyTorch
fp32 here; the INT8 model is 75% smaller and worth re-measuring on a native ARM64 runtime or an NPU.

## Gates

`configs/moments_gate.json` holds two rule sets, checked by `scripts/check_moments_regression.py`:

* **regression** (runs in CI on every push): top-10 precision for image, motion and fused features, fused
  kNN and linear-probe macro-F1 may not drop more than 2 points below
  [`moment-search-baseline.json`](moment-search-baseline.json); HNSW recall must stay at or above 0.95.
* **promotion** (run before switching encoders): the candidate's vectors must keep cosine 0.98 or more to the
  reference, and lose no more than 2 points of top-10 precision, image-only or fused.

A rule whose metric disappears from the metrics file fails, so a broken evaluation cannot pass silently.

## Reproduce

```bash
# data: JIGSAWS Suturing (video, kinematics/AllGestures, transcriptions, meta file) under data/jigsaws/Suturing
python scripts/featurize_moments.py --embedder clip                         # ~16 min on a laptop CPU
python scripts/optimize_clip.py --report docs/clip-optimization.json        # export, quantize, benchmark
python scripts/featurize_moments.py --embedder onnx-int8:artifacts/clip_visual_int8.onnx \
    --trials B001,C001,D001,E001,F001,G001,H001,I001
python scripts/eval_moments.py --embedder-id clip-ViT-B-32-laion2b_s34b_b79k-torch-fp32-p1 \
    --compare-id clip-ViT-B-32-laion2b_s34b_b79k-onnx-int8-dbbb565a-p1 --zero-shot --out docs/moment-search.json
python scripts/check_moments_regression.py --metrics docs/moment-search.json                    # regression
python scripts/check_moments_regression.py --metrics docs/moment-search.json --gate promotion   # INT8
python scripts/search_moments.py --like B001:800 --out docs/images/moments-like-B001-f800.jpg
pytest tests/test_moments.py
```

The unit tests build a tiny JIGSAWS-shaped dataset in a temp folder and use the hash embedder, so they need
no real data and no model download.

JIGSAWS is released by Johns Hopkins University for research use and is not redistributed here.
