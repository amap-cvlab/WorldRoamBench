<div align="center" style="text-align: center;">
  <img src="assets/readme/abot-panel.png" width="240" alt="ABot">
  <h1 align="center" style="text-align: center;">WorldRoamBench: An Open-World Benchmark<br>for Long-Horizon Stability of Interactive World Models</h1>
</div>

<p align="center" style="text-align: center;">
  <strong>Ting-Bing Xu</strong><sup><img src="assets/readme/amap.webp" height="14" alt="AMAP">*</sup>, &nbsp; <strong>Jiacheng Sui</strong><sup><img src="assets/readme/amap.webp" height="14" alt="AMAP">*</sup>, &nbsp; <strong>Zhe Gao</strong><sup><img src="assets/readme/nju.png" height="14" alt="NJU">*</sup>, &nbsp; <strong>Kewei Shi</strong><sup><img src="assets/readme/nju.png" height="14" alt="NJU">*</sup>, &nbsp; Wenjin Yang<sup><img src="assets/readme/amap.webp" height="14" alt="AMAP"></sup>,<br>
  Zhicheng Liu<sup><img src="assets/readme/amap.webp" height="14" alt="AMAP">†</sup>, &nbsp; Zhaoxu Sun<sup><img src="assets/readme/amap.webp" height="14" alt="AMAP"></sup>, &nbsp; Mingchao Sun<sup><img src="assets/readme/amap.webp" height="14" alt="AMAP"></sup>, &nbsp; Hongyu Pan<sup><img src="assets/readme/amap.webp" height="14" alt="AMAP"></sup>, &nbsp; Fan Jiang<sup><img src="assets/readme/amap.webp" height="14" alt="AMAP"></sup>,<br>
  Mu Xu<sup><img src="assets/readme/amap.webp" height="14" alt="AMAP">‡</sup>, &nbsp; Qi Fan<sup><img src="assets/readme/nju.png" height="14" alt="NJU">§</sup>, &nbsp; Yang Gao<sup><img src="assets/readme/nju.png" height="14" alt="NJU"></sup>, &nbsp; Yong Li<sup><img src="assets/readme/thu.png" height="14" alt="THU"></sup>, &nbsp; Baoquan Chen<sup><img src="assets/readme/pku.png" height="14" alt="PKU"></sup>
</p>

<p align="center" style="text-align: center;">
  <img src="assets/readme/amap.webp" height="18" alt="AMAP"> AMAP CV Lab, Alibaba Group &nbsp;·&nbsp; <img src="assets/readme/nju.png" height="18" alt="NJU"> Nanjing University<br>
  <img src="assets/readme/thu.png" height="18" alt="THU"> Tsinghua University &nbsp;·&nbsp; <img src="assets/readme/pku.png" height="18" alt="PKU"> Peking University
</p>

<p align="center" style="text-align: center;"><sub>* Equal contribution &nbsp;·&nbsp; † Project Leader &nbsp;·&nbsp; ‡ Project Sponsor<br>§ Corresponding author: <a href="mailto:fanqi@nju.edu.cn">Qi Fan</a></sub></p>

<p align="center" style="text-align: center;">
  <a href="https://arxiv.org/abs/2606.31672"><img src="https://img.shields.io/badge/arXiv-2606.31672-B31B1B?style=for-the-badge&amp;logo=arxiv&amp;logoColor=white" alt="arXiv"></a>
  <a href="https://worldroam.amap.com/"><img src="https://img.shields.io/badge/Homepage-2563EB?style=for-the-badge&amp;logo=googlechrome&amp;logoColor=white" alt="Project homepage"></a>
  <a href="https://worldroam.amap.com/#leaderboard"><img src="https://img.shields.io/badge/Leaderboard-D97706?style=for-the-badge" alt="Leaderboard"></a><br>
  <a href="https://amap-cvlab.oss-cn-zhangjiakou.aliyuncs.com/worldroambench/worldroam.zip"><img src="https://img.shields.io/badge/Download-16A34A?style=for-the-badge" alt="Download test suite"></a>
  <a href="assets/readme/wechat.png"><img src="https://img.shields.io/badge/WeChat_Group-07C160?style=for-the-badge&amp;logo=wechat&amp;logoColor=white" alt="WeChat Group"></a>
  <a href="https://worldroam.amap.com/#gallery"><img src="https://img.shields.io/badge/Test_Suite_Gallery-7C3AED?style=for-the-badge" alt="Test suite gallery"></a>
</p>

<p align="center" style="text-align: center;"><a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a></p>

<p align="center" style="text-align: center;"><b>How stable is an interactive world over sustained exploration?</b></p>

<p align="center" style="text-align: center;">
  <a href="assets/readme/worldroam-teaser.pdf"><img src="assets/readme/worldroam-teaser.png" width="100%" alt="WorldRoamBench overview: Action, Visual Quality, Physics, and Memory"></a>
</p>

<p align="center" style="text-align: center;"><b>1,000+ cases · 4 dimensions · First- & third-person views · 10–60 s interaction</b></p>

WorldRoamBench evaluates the long-horizon stability of interactive world models across **Action, Visual Quality, Physics, and Memory**. This repository provides the staged evaluation toolkit: prepare intermediate artifacts, run scoring, and inspect results with explicit input and protocol provenance.

## ✨ Contributions

- **An open-world test suite.** Over 1,000 cases span Indoor, Urban, and Nature scenes, first- and third-person views, and 10–60 seconds of continuous interaction across open- and closed-source world models.
- **Action following at each step.** Keystroke-level evaluation reduces sensitivity to cross-model motion-scale differences and exposes failures that trajectory alignment alone can hide.
- **Visual stability over time.** Sliding-window drift measures capture intermediate deterioration and recovery in imaging and aesthetic quality, beyond averages or first-to-last-frame comparisons.
- **Interaction physics.** A unified evaluation covers mechanics, optics, and 3D consistency, with motion and tracking checks to establish usable evidence.
- **Trajectory-aware memory.** Scene-level 3D reconstruction and subject-level tracking with VLM reasoning assess revisits while reducing confounding from imperfect action following.

## 🏆 Leaderboard

Explore the **[WorldRoamBench leaderboard](https://worldroam.amap.com/#leaderboard)** for first- and third-person results, dimension breakdowns, and comparisons across interaction horizons. Browse the **[test suite gallery](https://worldroam.amap.com/#gallery)** for evaluation cases.

---

## 📊 Evaluation dimensions

| Dimension | What is evaluated | Evaluation method |
| --- | --- | --- |
| Action | Agreement between requested actions and recovered motion | CompassReward + TrajScore |
| Visual Quality | Imaging and aesthetic quality over time | MUSIQ / CLIP aesthetic head; driftw, 3 s window / 1 s stride |
| Physics | Mechanics, optics, and 3D consistency | FPV mechanics; paper-aligned FPV optics; TPV single-run agent; initial-frame validation + calibrated 3D consistency |
| Memory | Scene and subject consistency on revisits | ViPE default; frame skip 3; within split 5000 |

FPV and TPV mean first-person and third-person view. See [result interpretation](docs/usage.md#results) for validity gates and aggregation rules.

## 🚀 Quick start

### ⚙️ Environment

Use Python 3.10 or 3.11. NVIDIA CUDA and AMD ROCm installations require compatible host drivers. Run from the repository root:

> **Memory evaluation requires an NVIDIA GPU environment (CUDA 12.4 / PyTorch 2.6). Its PTv3 dependencies do not support AMD/ROCm.**

```bash
conda create -n wrb-bootstrap python=3.10 -y
conda activate wrb-bootstrap
# NVIDIA full setup; requires the CUDA 12.4 development toolkit
bash scripts/setup.sh --platform cuda --python python3.10 --profile all
bash scripts/setup.sh --profile all --check-only
source .envs/models/bin/activate
```

[Docker containers](docs/environment.md#docker): **to be released**.

To reuse a working GPU PyTorch installation:

```bash
bash scripts/setup.sh --platform existing --python /your/path/gpu/python --profile all
```

NVIDIA installation includes CUDA ViPE sources and MegaSAM support for H20/H100 (sm_90).

ViPE is fixed to `16b53a20` with bundled platform compatibility patches. Source versions cannot be selected in user configuration. Rebuild the ViPE environment after upgrading from an earlier release.

The installer creates separate scoring, MegaSAM, ViPE, and PTv3 Memory environments. See [environment setup](docs/environment.md) for compilers, platform requirements, and checks.

Install AMD scoring, MegaSAM, and ViPE with `bash scripts/setup.sh --platform rocm --profile all`. PTv3 is excluded on AMD; full Memory preparation requires a separate supported PTv3 runtime.

### 📦 Assets

- **Dataset:** download the [WorldRoamBench test suite](https://amap-cvlab.oss-cn-zhangjiakou.aliyuncs.com/worldroambench/worldroam.zip). The base bank contains initial frames and actions; matching Metainfo contains case mappings, annotations, and reference assets.
- **Weights:** prepare the visual, MegaSAM/DA3, ViPE, SegFormer, SAM2, and LPIPS assets required by the selected cases. See the [weight inventory](docs/environment.md).
- **Backend sources:** pinned snapshots are bundled. Run `bash scripts/setup_third_party.sh` to verify them; no additional clone is needed.

Prepare the base bank and matching Metainfo described in the [asset guide](docs/asset-downloads.md). Download model weights with the pinned manifest below, then prepare the ViPE HF cache using the [asset guide](docs/asset-downloads.md):

```bash
python scripts/fetch_assets.py --manifest examples/assets-all-dims.json --output-dir /your/path/data/wrb-assets
wrb validate-bank --base /your/path/data/base-bank --metainfo /your/path/data/metainfo
```

See [asset preparation](docs/quickstart.md) for the manifest format. Copy the [deployment template](examples/deployment.json) and set dataset, weight, interpreter, and VLM endpoint paths. Supply live credentials through `WRB_VLM_API_KEY`.

### 🎬 Generate videos

Place one video directly under each numbered directory. Filenames are unrestricted; the complete catalog uses `0000`–`1005`. Partial evaluation requires only the selected videos.

```text
submission/
├── 0000/
│   └── video.mp4
├── 0001/
│   └── generated.mp4
└── 1005/
    └── video.mp4
```

Use the [inference template](examples/infer_submission.py) and [submission guide](docs/usage.md#generate-videos) for model inputs, duration, and export logic. Only generated videos belong in the submission; WRB reads other inputs from the dataset.

### ▶️ Evaluate

```bash
wrb evaluate --config /your/path/config/deployment.json \
  --submission-dir /your/path/data/submission --output-dir /your/path/runs/my-model
```

The default end-to-end mode prepares all intermediate artifacts before scoring. Case IDs select the protocol; stride, thresholds, and other protocol parameters are fixed in the framework. Deployment paths belong in configuration, and the command selects the output directory. See [all arguments and configuration](docs/quickstart.md).

## 🛠️ Advanced usage

- **Sampled end-to-end run:** add `--cases 0000 0351` to select cases.
- **Inspect a plan:** add `--plan-only` to write jobs and preparation recipes without running inference.
- **Prepare individual artifacts:** run `wrb prepare --config /your/path/runs/my-model/recipes/0000/pose.json`. See [preparation](docs/usage.md#preparation-recipes) for pose, control-rate, and other artifact dependencies.
- **Reuse intermediate artifacts:** set deployment `cache_index` to an earlier `cache-index.json` and add `--mode evaluate-only`. Preparation never runs in this mode; scoring itself may still require GPU models or VLM requests.
- **Select individual metrics:** use `wrb run --config /your/path/config/run.json --submission-dir /your/path/data/submission` with an explicit job list. See the [JSON contracts](docs/usage.md).

Scoring caches are reused only when input, protocol, and implementation identities match. Prepare incompatible artifacts in a new output directory.

## 🧾 Results and coverage

Runs write `run_manifest.json`, `summary.json`, scoring caches, and preparation logs under the configured output directory. Evaluator evidence locations are configured separately.

| Status | Meaning |
| --- | --- |
| `scored` | A valid score, included in the metric denominator. |
| `invalid` | Excluded by the selected protocol; neither an execution failure nor a zero score. |
| `failed` | Execution failed. |
| `missing` | Required input or expected result is absent. |

CLI exit codes are **0** for a completed request, **2** for partial completion, and **1** for configuration or entry-point errors. A completed request may contain protocol-invalid cases. Coverage always refers to the requested cases. TPV composite scores require an explicitly declared control cohort and denominator.

## 🗂️ Repository guide

| Location | Contents |
| --- | --- |
| [worldroambench/](worldroambench) | Runtime package, data contracts, and reporting |
| [launch/](worldroambench/launch) | CLI, stage ordering, cache, and failure isolation |
| [preparation/](worldroambench/preparation) | Pose, masks, point clouds, and case context |
| [eval_pipelines/](worldroambench/eval_pipelines) | Evaluation metric implementations |
| [docs/](docs/README.md) | Installation, assets, and evaluation guides |
| [env/](env) | Dependency profiles and installation |
| [scripts/](scripts) | Environment setup and diagnostic utilities |
| [third_party/](third_party) | Backend snapshots and compatibility patches |

## 📄 License and third-party software

- **Evaluation code:** The original WorldRoamBench evaluation toolkit (`worldroambench/`, `scripts/`, `examples/`, and `docs/`) is licensed under the [Apache License 2.0](LICENSE).
- **Benchmark dataset:** The WorldRoamBench test suite (`worldroam.zip`) is released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for academic research and non-commercial evaluation. For commercial licensing or custom evaluation partnerships, please contact the project maintainers.
- **Third-party software and pretrained weights:** Bundled backend snapshots under `third_party/` and external model checkpoints retain their respective upstream documentation and license terms (some of which restrict commercial use). Source hashes and local compatibility changes are indexed in the [backend source records](docs/environment.md#source-versions). Please review and comply with the relevant upstream licenses before redistribution or commercial use.

## 📖 Citation

```bibtex
@misc{xu2026worldroambenchopenworldbenchmarklonghorizon,
      title={WorldRoamBench: An Open-World Benchmark for Long-Horizon Stability of Interactive World Models},
      author={Ting-Bing Xu and Jiacheng Sui and Zhe Gao and Kewei Shi and Wenjin Yang and Zhicheng Liu and Zhaoxu Sun and Mingchao Sun and Hongyu Pan and Fan Jiang and Mu Xu and Qi Fan and Yang Gao and Yong Li and Baoquan Chen},
      year={2026},
      eprint={2606.31672},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2606.31672},
}
```
