# Runtime and weights

[Installation](#installation) · [Deployment](quickstart.md)

## Environments

| Environment | Purpose |
| --- | --- |
| `core` | Catalog checks, orchestration, numerical scoring |
| `models` | Visual, LPIPS, SAM2, SegFormer, scene processing |
| `megasam` | MegaSAM + DAv3 pose preparation |
| `vipe` | ViPE default pose and depth preparation |
| `ptv3` | Memory preparation, separate CUDA ABI |

## Installation

Use Python 3.10 or 3.11 and run from the repository root. Install the GPU driver, matching CUDA/ROCm development tools, and a C++ compiler before building pose extensions. The installer does not install drivers.

```bash
# NVIDIA: requires the CUDA 12.4 toolkit for the Memory worker.
bash scripts/setup.sh --platform cuda --python python3.10 --profile all

# AMD: scoring, MegaSAM, and ViPE; excludes PTv3.
bash scripts/setup.sh --platform rocm --python python3.10 --profile all

# Reuse an existing GPU PyTorch interpreter.
bash scripts/setup.sh --platform existing --python /your/path/gpu/python --profile all

source .envs/models/bin/activate
bash scripts/setup.sh --profile all --check-only
```

CUDA and ROCm setup install PyTorch 2.8.0 and torchvision 0.23.0 from the `cu128` and `rocm6.4` indexes, respectively. Existing mode preserves the supplied PyTorch installation.

Full installation creates separate scoring, MegaSAM, ViPE, and Memory environments. Memory uses CUDA 12.4 / PyTorch 2.6 for PTv3. Configure `runtimes.memory` and `weights.ptv3` in the deployment JSON; the worker is checked before any preparation starts. Cross-environment package injection is not supported.

CUDA `--profile all` requires a CUDA 12.4 development toolkit. ROCm `--profile all` installs scoring, MegaSAM and ViPE, excluding PTv3. Full Memory preparation still requires a supported PTv3 runtime; prepared Memory artifacts can be scored with `evaluate-only`.

## Required weights

Use the [pinned download manifest](../examples/assets-all-dims.json) and [asset instructions](asset-downloads.md), then set paths in [deployment.json](../examples/deployment.json). The guide includes the separate ViPE HF cache step. Newer model variants are not interchangeable with the selected protocol.

| Component | Asset | Upstream |
| --- | --- | --- |
| MUSIQ | `musiq_spaq_ckpt-358bb6af.pth` | [IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch) |
| CLIP | `ViT-L-14.pt` | [CLIP](https://github.com/openai/CLIP) |
| Aesthetics | `sa_0_4_vit_l_14_linear.pth` | [Aesthetic predictor](https://github.com/LAION-AI/aesthetic-predictor) |
| MegaSAM | `megasam_final.pth` | [MegaSAM checkpoints](https://github.com/mega-sam/mega-sam/tree/main/checkpoints) |
| Depth Anything 3 | Complete `DA3-GIANT` model directory | [DA3-GIANT](https://huggingface.co/depth-anything/DA3-GIANT) |
| ViPE | HF and Torch caches for the default pipeline | [Cache downloads](asset-downloads.md#vipe-default-cache) |
| SegFormer | B2 ADE `config.json`, `preprocessor_config.json`, `pytorch_model.bin` | [SegFormer B2 ADE](https://huggingface.co/nvidia/segformer-b2-finetuned-ade-512-512) |
| SAM2 | `sam2.1_hiera_large.pt` | [SAM2](https://github.com/facebookresearch/sam2) |
| LPIPS | AlexNet `alexnet-owt-7be5be79.pth` under `TORCH_HOME/hub/checkpoints/` | [Torchvision weights](https://download.pytorch.org/models/alexnet-owt-7be5be79.pth) |
| PTv3 | ScanNet `pt-v3m1-0-base` checkpoint | [Bundled PTv3 notes](../third_party/point-transformer-v3/README.md) |

Place the three visual weight files directly in `assets.visual_weights`. `weights.torch_home` names the root containing `hub/checkpoints`, not the checkpoint file. `weights.hf_cache` and `weights.torch_cache` provide ViPE's existing caches; preparation creates an owned cache view and reads pretrained weights without modifying the originals.

## Platform requirements

- ROCm disables SAM2's CUDA mask post-processing extension with `SAM2_BUILD_CUDA=0`.
- Memory preparation requires the dedicated PTv3 environment and checkpoint. During registration, descriptor failures can fall back to FPFH, and coarse-registration failures can fall back to ICP. Missing dependencies are reported as errors. Prepared point clouds can be scored without repeating registration.

- Open3D may need to load before OpenCV/torchvision on managed cluster images; environment checks include an ABI probe.

## Source versions

[Backend manifests](../third_party/manifest.json) and [patch records](../third_party/patches/manifest.json) identify the bundled source snapshots. The DAv3 snapshot is identified by retained-file hashes. Installation uses this repository's copies, leaving original research repositories untouched.


## Installation checks

The individual setup scripts check the interpreter passed with `--python`; `--venv` alone does not select the interpreter for `--check-only`.

```bash
bash scripts/setup_env.sh --python .envs/models/bin/python --profile models --check-only
bash scripts/setup_pose_env.sh --python .envs/vipe/bin/python --backend vipe --check-only
bash scripts/setup_ptv3_env.sh --python .envs/memory/bin/python --check-only
python scripts/check_third_party.py
```

If Hugging Face is unreachable, set `HF_ENDPOINT` to a reachable mirror before downloading. The SAM2 installer tries the pinned `codeload.github.com` archive if Git cloning fails.

ViPE is pinned to `16b53a20` with bundled CUDA/ROCm compatibility patches. Backend sources are included; no additional clone is needed. Verify them with `bash scripts/setup_third_party.sh` rather than reapplying patches. Upstream documentation and license notices remain in the component directories.

## Docker

Docker support is **to be released**.
