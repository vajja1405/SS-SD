"""Image encoders behind one interface, so the pipeline does not care which runtime produced a vector.

Every embedder has an ``id`` that names the model, weights, runtime and precision. The id is part of the
artifact key in ``store``, so vectors from different encoders never end up in the same index.

All CLIP variants share ``preprocess`` (NumPy/OpenCV), so when PyTorch and ONNX Runtime outputs differ, the
difference comes from the runtime and quantization, not from image preprocessing.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol, Sequence

import cv2
import numpy as np

from .kinfeat import l2_normalize

PREPROCESS_VERSION = 'p1'                      # bump when preprocess() changes
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


class Embedder(Protocol):
    id: str
    dim: int

    def embed_images(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """RGB uint8 images -> (N, dim) float32, L2-normalized."""


def preprocess(images: Sequence[np.ndarray], size: int = 224) -> np.ndarray:
    """CLIP preprocessing: resize the short side to ``size`` (bicubic), center-crop, normalize. Returns NCHW."""
    out = np.empty((len(images), 3, size, size), dtype=np.float32)
    for i, img in enumerate(images):
        h, w = img.shape[:2]
        scale = size / min(h, w)
        nh, nw = max(size, round(h * scale)), max(size, round(w * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_CUBIC)
        top, left = (nh - size) // 2, (nw - size) // 2
        crop = resized[top:top + size, left:left + size].astype(np.float32) / 255.0
        out[i] = ((crop - CLIP_MEAN) / CLIP_STD).transpose(2, 0, 1)
    return out


class ClipTorchEmbedder:
    """open_clip ViT-B/32 (LAION-2B weights) in PyTorch, fp32 on CPU."""

    def __init__(self, model: str = 'ViT-B-32', pretrained: str = 'laion2b_s34b_b79k', threads: int | None = None):
        import open_clip
        import torch

        torch.set_num_threads(threads or os.cpu_count() or 1)
        self._torch = torch
        self.model, _, _ = open_clip.create_model_and_transforms(model, pretrained=pretrained)
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model)
        self.model_name, self.pretrained = model, pretrained
        self.dim = int(self.model.visual.output_dim)
        self.id = f'clip-{model}-{pretrained}-torch-fp32-{PREPROCESS_VERSION}'

    def embed_images(self, images: Sequence[np.ndarray]) -> np.ndarray:
        with self._torch.inference_mode():
            x = self._torch.from_numpy(preprocess(images))
            return l2_normalize(self.model.encode_image(x).float().numpy())

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        with self._torch.inference_mode():
            return l2_normalize(self.model.encode_text(self.tokenizer(list(texts))).float().numpy())


class ClipOnnxEmbedder:
    """The CLIP image tower exported to ONNX (see ``optimize.export_clip_visual``), run by ONNX Runtime."""

    def __init__(self, onnx_path: str | Path, precision: str, threads: int | None = None):
        import onnxruntime as ort

        from .frames import file_sha256

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads or os.cpu_count() or 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), opts, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.dim = int(self.session.get_outputs()[0].shape[-1])
        self.id = f'clip-ViT-B-32-laion2b_s34b_b79k-onnx-{precision}-{file_sha256(onnx_path)[:8]}-{PREPROCESS_VERSION}'

    def embed_images(self, images: Sequence[np.ndarray]) -> np.ndarray:
        (out,) = self.session.run(None, {self.input_name: preprocess(images)})
        return l2_normalize(out)


class HashEmbedder:
    """Deterministic stand-in for tests: a fixed random projection of a 6x8 thumbnail.

    Similar images get similar vectors, which is all the store, index and evaluation code needs.
    """

    def __init__(self, dim: int = 32, seed: int = 0):
        self.dim = dim
        self.id = f'hash-{dim}-{seed}'
        self._proj = np.random.default_rng(seed).standard_normal((6 * 8 * 3, dim)).astype(np.float32)

    def embed_images(self, images: Sequence[np.ndarray]) -> np.ndarray:
        thumbs = np.stack([cv2.resize(img, (8, 6), interpolation=cv2.INTER_AREA).reshape(-1) for img in images])
        return l2_normalize((thumbs.astype(np.float32) / 255.0 - 0.5) @ self._proj)


def make_embedder(spec: str) -> Embedder:
    """``clip`` | ``onnx-fp32:<path>`` | ``onnx-int8:<path>`` | ``onnx-int8pc:<path>`` | ``hash``."""
    if spec == 'clip':
        return ClipTorchEmbedder()
    if spec == 'hash':
        return HashEmbedder()
    if spec.startswith(('onnx-fp32:', 'onnx-int8:', 'onnx-int8pc:')):
        kind, path = spec.split(':', 1)
        return ClipOnnxEmbedder(path, precision=kind.split('-')[1])
    raise ValueError(f'unknown embedder spec {spec!r}')
