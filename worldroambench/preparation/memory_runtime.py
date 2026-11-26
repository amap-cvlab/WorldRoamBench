"""Validate the complete Memory preparation runtime."""
from pathlib import Path


def require_memory_runtime():
    import torch
    if torch.version.hip or torch.version.cuda != '12.4' or not torch.__version__.startswith('2.6.'):
        raise RuntimeError('Full Memory preparation requires the PTv3 CUDA 12.4 / PyTorch 2.6 runtime; ROCm is not supported.')
    import spconv.pytorch
    import flash_attn
    import torch_scatter
    import open3d
    if not torch.cuda.is_available():
        raise RuntimeError('The Memory runtime requires an accessible CUDA GPU.')


def load_memory_descriptor(checkpoint):
    require_memory_runtime()
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError('Missing PTv3 checkpoint: ' + str(checkpoint))
    from ..eval_pipelines import _memory_geometry_baseline as base
    from ..eval_pipelines.ptv3 import load_descriptor_model
    model = load_descriptor_model(str(checkpoint))
    base._PTV3_MODEL = model
    return model


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    args = parser.parse_args()
    load_memory_descriptor(args.checkpoint)
