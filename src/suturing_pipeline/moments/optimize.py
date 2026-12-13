"""Export the CLIP image tower to ONNX, quantize it to INT8, and benchmark the runtimes on real frames.

Quantization is only worth it if the vectors it produces still retrieve the same moments, so the benchmark
reports fidelity (cosine similarity to the PyTorch fp32 vectors on the same frames) next to speed, and the
evaluation script re-runs the full retrieval metrics on INT8 vectors.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Sequence

import numpy as np


def export_clip_visual(out_path: str | Path, model: str = 'ViT-B-32', pretrained: str = 'laion2b_s34b_b79k',
                       opset: int = 17) -> Path:
    import open_clip
    import torch

    clip, _, _ = open_clip.create_model_and_transforms(model, pretrained=pretrained)
    clip.eval()

    class Visual(torch.nn.Module):
        def __init__(self, visual):
            super().__init__()
            self.visual = visual

        def forward(self, pixels):
            return self.visual(pixels)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(2, 3, 224, 224)
    with torch.inference_mode():
        torch.onnx.export(Visual(clip.visual), (dummy,), str(out_path), input_names=['pixels'],
                          output_names=['embedding'], opset_version=opset, dynamo=False,
                          dynamic_axes={'pixels': {0: 'batch'}, 'embedding': {0: 'batch'}})
    return out_path


def quantize_int8(fp32_path: str | Path, int8_path: str | Path, *, per_channel: bool = False,
                  matmul_only: bool = False) -> Path:
    """Dynamic INT8 quantization: weights stored as int8, activations quantized on the fly per batch.

    ``per_channel`` gives every output channel its own scale instead of one scale per weight tensor;
    ``matmul_only`` leaves the patch-embedding convolution in fp32 and quantizes only the attention and MLP
    matrix multiplies, where nearly all of the compute is.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8, per_channel=per_channel,
                     op_types_to_quantize=['MatMul', 'Gemm'] if matmul_only else None)
    return Path(int8_path)


def benchmark(embedders: dict, images: Sequence[np.ndarray], reference: str, *, batch: int = 32,
              repeats: int = 2, single_calls: int = 20) -> dict:
    """Throughput (images/s at ``batch``), single-image latency, and fidelity against ``reference``."""
    vectors, report = {}, {}
    for name, emb in embedders.items():
        emb.embed_images(images[:batch])                                   # warm-up
        best = np.inf
        for _ in range(repeats):
            t0 = time.perf_counter()
            out = [emb.embed_images(images[i:i + batch]) for i in range(0, len(images), batch)]
            best = min(best, time.perf_counter() - t0)
        vectors[name] = np.concatenate(out)
        lat = []
        for img in images[:single_calls]:
            t0 = time.perf_counter()
            emb.embed_images([img])
            lat.append((time.perf_counter() - t0) * 1000)
        report[name] = {'embedder_id': emb.id, 'images': len(images), 'batch': batch,
                        'images_per_s': round(len(images) / best, 2),
                        'single_image_ms_p50': round(float(np.median(lat)), 2)}
    ref = vectors[reference]
    for name, vec in vectors.items():
        cos = np.sum(vec * ref, axis=1)
        report[name]['cosine_to_reference_mean'] = round(float(cos.mean()), 5)
        report[name]['cosine_to_reference_min'] = round(float(cos.min()), 5)
    return report
