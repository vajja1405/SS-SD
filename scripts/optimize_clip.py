"""Export the CLIP image encoder to ONNX, quantize it to INT8, and benchmark PyTorch vs ONNX Runtime on real frames.

    python scripts/optimize_clip.py --root data/jigsaws/Suturing --out-dir artifacts --report docs/clip-optimization.json
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import sysconfig
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / 'src'))

from suturing_pipeline.moments.embedders import ClipOnnxEmbedder, ClipTorchEmbedder  # noqa: E402
from suturing_pipeline.moments.frames import iter_frames, list_trials  # noqa: E402
from suturing_pipeline.moments.optimize import benchmark, export_clip_visual, quantize_int8  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='data/jigsaws/Suturing')
    ap.add_argument('--out-dir', default='artifacts')
    ap.add_argument('--images', type=int, default=256)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--report', required=True)
    args = ap.parse_args()

    out = Path(args.out_dir)
    fp32 = out / 'clip_visual_fp32.onnx'
    int8 = out / 'clip_visual_int8.onnx'                      # per-tensor scales, all supported ops
    int8_pc = out / 'clip_visual_int8_perchannel.onnx'        # per-channel scales, MatMul/Gemm only
    if not fp32.exists():
        print('exporting ONNX', flush=True)
        export_clip_visual(fp32)
    if not int8.exists():
        print('quantizing INT8 (per-tensor)', flush=True)
        quantize_int8(fp32, int8)
    if not int8_pc.exists():
        print('quantizing INT8 (per-channel, MatMul only)', flush=True)
        quantize_int8(fp32, int8_pc, per_channel=True, matmul_only=True)

    # Frames from several surgeons, so the benchmark sees the real image distribution.
    images = []
    trials = list_trials(args.root)
    per_trial = max(1, args.images // len(trials) + 1)
    for t in trials:
        for i, f in enumerate(iter_frames(args.root, t, stride=97)):
            if i >= per_trial:
                break
            images.append(f.rgb)
    images = images[:args.images]

    embedders = {'torch_fp32': ClipTorchEmbedder(), 'onnx_fp32': ClipOnnxEmbedder(fp32, 'fp32'),
                 'onnx_int8': ClipOnnxEmbedder(int8, 'int8'),
                 'onnx_int8_perchannel': ClipOnnxEmbedder(int8_pc, 'int8pc')}
    report = {'machine': {'processor': platform.processor(), 'python': platform.python_version(),
                          # sysconfig, not platform.machine(): an x64 Python emulated on ARM reports ARM64 there
                          'python_platform': sysconfig.get_platform()},
              'model_bytes': {'onnx_fp32': fp32.stat().st_size, 'onnx_int8': int8.stat().st_size,
                              'onnx_int8_perchannel': int8_pc.stat().st_size},
              'runtimes': benchmark(embedders, images, reference='torch_fp32', batch=args.batch)}
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
