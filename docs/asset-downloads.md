# Model assets

[Environment](environment.md) · [Download manifest](../examples/assets-all-dims.json)

## File weights

Run from the repository root with a fresh destination. The manifest contains fixed URLs and full SHA-256 checksums; the downloader verifies every complete file before accepting it. It includes ViPE's Torch cache files, but not the HF snapshots below or the benchmark dataset. DA3-GIANT alone is about 5.4 GB.

```bash
python scripts/fetch_assets.py --manifest examples/assets-all-dims.json --output-dir /your/path/data/wrb-assets
```

| Asset | Download | Relative destination |
| --- | --- | --- |
| MUSIQ SPAQ | [file](https://huggingface.co/chaofengc/IQA-PyTorch/resolve/0df2df423c65f6a64209309695f3845727431027/musiq_spaq_ckpt-358bb6af.pth) | `visual/musiq_spaq_ckpt-358bb6af.pth` |
| CLIP ViT-L/14 | [file](https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt) | `visual/ViT-L-14.pt` |
| LAION Aesthetics V1, Linear(768, 1) | [file](https://raw.githubusercontent.com/LAION-AI/aesthetic-predictor/6d122adad522ab246644d9dc1c6d7a3810ee255f/sa_0_4_vit_l_14_linear.pth) | `visual/sa_0_4_vit_l_14_linear.pth` |
| MegaSAM | [file](https://raw.githubusercontent.com/mega-sam/mega-sam/a27b4e633c5cc0828a62ed943ef9f6505705fd3f/checkpoints/megasam_final.pth) | `megasam/megasam_final.pth` |
| SAM2.1 Hiera Large | [file](https://huggingface.co/facebook/sam2.1-hiera-large/resolve/665f8e2ad61cf5f53d65644ff27c8ee525124610/sam2.1_hiera_large.pt) | `sam2/sam2.1_hiera_large.pt` |
| LPIPS AlexNet backbone | [file](https://download.pytorch.org/models/alexnet-owt-7be5be79.pth) | `torch/hub/checkpoints/alexnet-owt-7be5be79.pth` |
| PTv3 ScanNet base | [file](https://huggingface.co/Pointcept/PointTransformerV3/resolve/5e25cfaf759289b03db1f90f143b3dc5172929d3/scannet-semseg-pt-v3m1-0-base/model/model_best.pth) | `ptv3/model_best.pth` |
| DA3-GIANT config | [file](https://huggingface.co/depth-anything/DA3-GIANT/resolve/7cd62ae9315b9dff094d2d300e4ad012640607dd/config.json) | `dav3/config.json` |
| DA3-GIANT weights | [file](https://huggingface.co/depth-anything/DA3-GIANT/resolve/7cd62ae9315b9dff094d2d300e4ad012640607dd/model.safetensors) | `dav3/model.safetensors` |
| SegFormer B2 config | [file](https://huggingface.co/nvidia/segformer-b2-finetuned-ade-512-512/resolve/de01bae28967510f9ddd496c60a969357195400c/config.json) | `segformer/config.json` |
| SegFormer B2 processor | [file](https://huggingface.co/nvidia/segformer-b2-finetuned-ade-512-512/resolve/de01bae28967510f9ddd496c60a969357195400c/preprocessor_config.json) | `segformer/preprocessor_config.json` |
| SegFormer B2 weights | [file](https://huggingface.co/nvidia/segformer-b2-finetuned-ade-512-512/resolve/de01bae28967510f9ddd496c60a969357195400c/pytorch_model.bin) | `segformer/pytorch_model.bin` |

The aesthetic checkpoint is the **single linear layer** from LAION-Aesthetics V1. The MLP weights from improved-aesthetic-predictor are incompatible. LPIPS's learned linear weights are bundled with the pinned `lpips` Python package; the manifest supplies its AlexNet backbone.

## ViPE default cache

These assets match the fixed `16b53a20` default pipeline. Do not substitute newer model variants.

The file downloader above creates these paths under `/your/path/data/wrb-assets/torch`:

| Component | Download | Path under Torch cache |
| --- | --- | --- |
| GeoCalib pinhole | [file](https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-pinhole.tar) | `hub/geocalib/pinhole.tar` |
| SAM ViT-B (not SAM2) | [file](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth) | `hub/sam/sam_vit_b_01ec64.pth` |
| DROID-SLAM | [file](https://huggingface.co/vslamlab/droidslam/resolve/f2a572c097c81bfb60cec48a0876fc12f7bc1b28/droid.pth) | `hub/droid_slam/droid.pth` |
| DeAOT R50 | [file](https://huggingface.co/RaphaelLiu/EvalCrafter-Models/resolve/a37c2e7e372fe99c94fd6b94098328091a5ba515/ckpt/R50_DeAOTL_PRE_YTB_DAV.pth) | `hub/aot/R50_DeAOTL_PRE_YTB_DAV.pth` |
| GroundingDINO Swin-T | [file](https://huggingface.co/ShilongLiu/GroundingDINO/resolve/a94c9b567a2a374598f05c584e96798a170c56fb/groundingdino_swint_ogc.pth) | `hub/checkpoints/groundingdino_swint_ogc.pth` |
| Video-Depth-Anything Small | [file](https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/256875362cff76724b920335dfb4b29dd611f66e/video_depth_anything_vits.pth) | `hub/checkpoints/video_depth_anything_vits.pth` |

DROID-SLAM and DeAOT use third-party mirrors whose SHA-256 values match the reference checkpoints. The manifest retains their authors' Google Drive links in `upstream`. The other entries use author-maintained distribution endpoints. Checksums come from model-store metadata or hashed reference files; full-file verification remains mandatory.

Prepare the two HF snapshots using the models environment. Keep the `hub/` level and the pinned `refs/main` references for offline loading:

```bash
export WRB_ASSETS=/your/path/data/wrb-assets
.envs/models/bin/python - <<'PYCODE'
import os
from pathlib import Path
from huggingface_hub import snapshot_download

cache = Path(os.environ['WRB_ASSETS']) / 'huggingface/hub'
models = [
    ('lpiccinelli/unidepth-v2-vitl14', '52b349b514bd8b47642f67ac78cb7b5dc5c51dd9',
     ['config.json', 'model.safetensors']),
    ('bert-base-uncased', '86b5e0934494bd15c9632b12f734a8a67f723594',
     ['config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json', 'vocab.txt']),
]
for repo, revision, files in models:
    snapshot = Path(snapshot_download(repo_id=repo, revision=revision,
                                     allow_patterns=files, cache_dir=str(cache)))
    reference = snapshot.parent.parent / 'refs/main'
    reference.parent.mkdir(parents=True, exist_ok=True)
    reference.write_text(revision)
PYCODE
```

Sources: [UniDepth V2 ViT-L](https://huggingface.co/lpiccinelli/unidepth-v2-vitl14/tree/52b349b514bd8b47642f67ac78cb7b5dc5c51dd9) · [BERT base uncased](https://huggingface.co/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594).

## Deployment paths

Use these paths in your existing deployment configuration; keep the dataset, interpreter and VLM settings separately.

```json
{
  "assets": {"visual_weights": "/your/path/data/wrb-assets/visual"},
  "weights": {
    "megasam": "/your/path/data/wrb-assets/megasam/megasam_final.pth",
    "dav3": "/your/path/data/wrb-assets/dav3",
    "sam2": "/your/path/data/wrb-assets/sam2/sam2.1_hiera_large.pt",
    "segformer": "/your/path/data/wrb-assets/segformer",
    "ptv3": "/your/path/data/wrb-assets/ptv3/model_best.pth",
    "torch_home": "/your/path/data/wrb-assets/torch",
    "torch_cache": "/your/path/data/wrb-assets/torch",
    "hf_cache": "/your/path/data/wrb-assets/huggingface"
  }
}
```

Download the [WorldRoamBench test suite](https://amap-cvlab.oss-cn-zhangjiakou.aliyuncs.com/worldroambench/worldroam.zip) and prepare its matching Metainfo. Model weights are separate from the benchmark data.
