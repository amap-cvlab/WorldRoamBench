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

<p align="center" style="text-align: center;"><sub>* 同等贡献 &nbsp;·&nbsp; † 项目负责人 &nbsp;·&nbsp; ‡ 项目支持人<br>§ 通讯作者：<a href="mailto:fanqi@nju.edu.cn">Qi Fan</a></sub></p>

<p align="center" style="text-align: center;">
  <a href="https://arxiv.org/abs/2606.31672"><img src="https://img.shields.io/badge/arXiv-2606.31672-B31B1B?style=for-the-badge&amp;logo=arxiv&amp;logoColor=white" alt="arXiv"></a>
  <a href="https://worldroam.amap.com/"><img src="https://img.shields.io/badge/Homepage-2563EB?style=for-the-badge&amp;logo=googlechrome&amp;logoColor=white" alt="Project homepage"></a>
  <a href="https://worldroam.amap.com/#leaderboard"><img src="https://img.shields.io/badge/Leaderboard-D97706?style=for-the-badge" alt="Leaderboard"></a><br>
  <a href="https://amap-cvlab.oss-cn-zhangjiakou.aliyuncs.com/worldroambench/worldroam.zip"><img src="https://img.shields.io/badge/Download-16A34A?style=for-the-badge" alt="Download test suite"></a>
  <a href="assets/readme/wechat.png"><img src="https://img.shields.io/badge/WeChat_Group-07C160?style=for-the-badge&amp;logo=wechat&amp;logoColor=white" alt="WeChat Group"></a>
  <a href="https://worldroam.amap.com/#gallery"><img src="https://img.shields.io/badge/Test_Suite_Gallery-7C3AED?style=for-the-badge" alt="Test suite gallery"></a>
</p>

<p align="center" style="text-align: center;"><a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a></p>

<p align="center" style="text-align: center;"><b>当交互持续进行，世界模型还能保持稳定吗？</b></p>

<p align="center" style="text-align: center;">
  <a href="assets/readme/worldroam-teaser.pdf"><img src="assets/readme/worldroam-teaser.png" width="100%" alt="WorldRoamBench overview: Action, Visual Quality, Physics, and Memory"></a>
</p>

<p align="center" style="text-align: center;"><b>1,000+ 评测题目 · 4 评测维度 · 第一人称 & 第三人称 · 10–60 s 持续交互</b></p>

WorldRoamBench 从 **Action（动作）、Visual Quality（视觉质量）、Physics（物理）和 Memory（记忆）** 四个维度评估交互式世界模型的长时稳定性。本仓库提供阶段式评测工具：准备中间产物、执行评分，并记录输入与协议来源，支持结果复用和覆盖范围检查。

## ✨ 核心贡献

- **开放世界测试题库。** 1,000 余道题覆盖室内、城市与自然场景，包含第一人称和第三人称视角，以及 10–60 秒持续交互，用于评估开源与闭源世界模型。
- **逐帧动作跟随。** 按键级动作评价降低不同模型运动尺度差异的干扰，揭示仅看轨迹对齐时容易遗漏的动作执行错误。
- **长时视觉稳定性。** 滑动窗口漂移指标捕捉成像与美学质量在序列中途的退化和恢复，补充平均分与首尾帧比较的不足。
- **交互物理一致性。** 统一评估力学、光学与三维一致性，通过运动和主体跟踪检查确认视频具备可评分的证据。
- **轨迹感知记忆评价。** 结合场景级三维重建、主体跟踪及 VLM 推理评估重访一致性，降低动作执行偏差对记忆评价的干扰。

## 🏆 排行榜

访问 **[WorldRoamBench Leaderboard](https://worldroam.amap.com/#leaderboard)**，查看第一人称与第三人称结果、各维度表现及不同交互时长的对比。评测题目可在 **[Test Suite Gallery](https://worldroam.amap.com/#gallery)** 浏览。

---

## 📊 评测维度

| 维度 | 评估内容 | 评测方式 |
| --- | --- | --- |
| Action | 指令动作与恢复运动的一致性 | CompassReward + TrajScore |
| Visual Quality | 随时间变化的成像与美学质量 | MUSIQ / CLIP 美学头；driftw，3 秒窗口 / 1 秒步长 |
| Physics | 力学、光学与三维一致性 | FPV 力学；FPV 光学按论文协议评测；TPV 单次 agent；首帧有效性校验与三维一致性评分 |
| Memory | 重访场景与主体的一致性 | ViPE default；frame skip 3；within split 5000 |

FPV / TPV 分别指第一人称 / 第三人称视角。有效性门槛与组合公式见[结果说明](docs/usage.md#results)。

## 🚀 快速开始

### ⚙️ 环境配置

使用 Python 3.10 或 3.11。支持 NVIDIA CUDA 和 AMD ROCm，驱动由宿主机提供。在仓库根目录执行：

> **Memory 评测需要 NVIDIA GPU 环境（CUDA 12.4 / PyTorch 2.6），其 PTv3 依赖不支持 AMD/ROCm。**

```bash
conda create -n wrb-bootstrap python=3.10 -y
conda activate wrb-bootstrap
# NVIDIA 完整安装；需 CUDA 12.4 开发工具链
bash scripts/setup.sh --platform cuda --python python3.10 --profile all
bash scripts/setup.sh --profile all --check-only
source .envs/models/bin/activate
```

[Docker 容器](docs/environment.md#docker)：**to be released（待发布）**。

集群已有可用的 PyTorch 时，直接复用对应解释器：

```bash
bash scripts/setup.sh --platform existing --python /your/path/gpu/python --profile all
```

NVIDIA 安装包含 ViPE CUDA 源码和 MegaSAM 的 H20/H100（sm_90）支持。

ViPE 固定为 `16b53a20`，附带框架的平台兼容补丁；用户配置不提供版本选择。由此前版本升级时，需要重新安装 ViPE 环境。

安装器分别创建评分、MegaSAM、ViPE 和 PTv3 Memory 环境。平台依赖、编译工具及检查命令见[环境配置](docs/environment.md)。

AMD 评分、MegaSAM 和 ViPE 一键安装：`bash scripts/setup.sh --platform rocm --profile all`。AMD 跳过 PTv3；完整 Memory 准备仍需独立的受支持 PTv3 环境。

### 📦 准备工作

- **题库**：下载 [WorldRoamBench 测试题库](https://amap-cvlab.oss-cn-zhangjiakou.aliyuncs.com/worldroambench/worldroam.zip)。基础题库提供首帧和动作；Metainfo 提供题号映射、标注及参考资产，两者必须使用匹配版本。
- **权重**：视觉评分、MegaSAM/DA3、ViPE、SegFormer、SAM2 和 LPIPS 所需资产见[下载与权重清单](docs/environment.md)。只准备本次评测所需的资产。
- **第三方源码**：仓库已附带固定版本，无需重复 clone；`bash scripts/setup_third_party.sh` 校验源码及兼容性补丁。

按[资产指南](docs/asset-downloads.md)准备基础题库与配套 Metainfo。下方固定清单可下载并校验模型权重，再按[资产指南](docs/asset-downloads.md)准备 ViPE HF 缓存：

```bash
python scripts/fetch_assets.py --manifest examples/assets-all-dims.json --output-dir /your/path/data/wrb-assets
wrb validate-bank --base /your/path/data/base-bank --metainfo /your/path/data/metainfo
```

清单格式见[资产准备](docs/quickstart.md)。将[部署配置模板](examples/deployment.json)复制到自己的配置目录，填写题库、权重、解释器和 VLM 服务地址。在线凭据通过环境变量 `WRB_VLM_API_KEY` 提供。

### 🎬 视频推理

每个题号目录中放一个视频，文件名不限；完整题库题号为 `0000`–`1005`。局部评测只需提供选中题目的视频。

```text
submission/
├── 0000/
│   └── video.mp4
├── 0001/
│   └── generated.mp4
└── 1005/
    └── video.mp4
```

模型输入、时长与导出逻辑可参考[推理伪代码](examples/infer_submission.py)和[提交格式](docs/usage.md#generate-videos)。提交目录只需包含视频，框架从题库读取其他输入。

### ▶️ 启动评测

```bash
wrb evaluate --config /your/path/config/deployment.json \
  --submission-dir /your/path/data/submission --output-dir /your/path/runs/my-model
```

默认端到端执行：先准备全部中间产物，再评分。题号决定使用的协议，frame stride、阈值等协议参数固定在框架中。权重和运行时路径写在配置中；输出路径由命令指定。所有入口参数及配置说明见[快速使用指南](docs/quickstart.md)。

## 🛠️ 进阶用法

- **抽样端到端**：追加 `--cases 0000 0351`，只评测指定题号。
- **查看执行计划**：追加 `--plan-only`，生成任务及准备配方，不启动推理。
- **仅准备中间产物**：对生成的配方执行 `wrb prepare --config /your/path/runs/my-model/recipes/0000/pose.json`；位姿、control rate 等产物及依赖见[准备阶段](docs/usage.md#preparation-recipes)。
- **复用中间产物**：在部署配置中设置 `cache_index` 指向此前生成的 `cache-index.json`，再追加 `--mode evaluate-only`。此模式不启动准备任务；评分器本身仍可能需要 GPU 或 VLM。
- **自定义部分指标**：使用 `wrb run --config /your/path/config/run.json --submission-dir /your/path/data/submission`，显式列出所需任务；JSON 合约见[使用指南](docs/usage.md)。

输入、协议或实现发生变化时，不兼容的评分缓存不会复用。请用新的输出目录重新准备不兼容的中间产物。

## 🧾 结果与覆盖率

每次运行在指定输出目录生成 `run_manifest.json`、`summary.json`、评分缓存和准备日志；评分证据目录另行配置。

| 状态 | 含义 |
| --- | --- |
| `scored` | 得到有效分数，计入该指标的评分分母。 |
| `invalid` | 协议判定不可评分；不等于执行失败或零分。 |
| `failed` | 执行失败。 |
| `missing` | 缺少必需输入或预期结果。 |

CLI 退出码 **0** 表示请求范围内完成，**2** 表示部分完成，**1** 表示配置或入口错误。完成的请求仍可能包含协议 invalid 题目。覆盖率始终针对本次请求范围；TPV 综合分需要显式声明控制集合与分母。

## 🗂️ 仓库导航

| 位置 | 内容 |
| --- | --- |
| [worldroambench/](worldroambench) | 运行包、数据契约与汇总 |
| [launch/](worldroambench/launch) | CLI、阶段顺序、缓存与失败隔离 |
| [preparation/](worldroambench/preparation) | 位姿、掩码、点云与题目上下文 |
| [eval_pipelines/](worldroambench/eval_pipelines) | 评测指标实现 |
| [docs/](docs/README.zh-CN.md) | 安装、资产下载与评测指南 |
| [env/](env) | 依赖配置与安装说明 |
| [scripts/](scripts) | 环境安装与检查工具 |
| [third_party/](third_party) | 后端快照与兼容补丁 |

## 📄 许可证与第三方软件

- **评测代码**：WorldRoamBench 自研评测框架代码（`worldroambench/`、`scripts/`、`examples/` 与 `docs/`）基于 [Apache License 2.0](LICENSE) 开源。
- **评测题库数据**：WorldRoamBench 测试题库（`worldroam.zip`）基于 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 协议发布，仅限学术研究与非商业评测使用；如需商业授权或定制评测合作，请联系项目维护者。
- **第三方软件与模型权重**：`third_party/` 下的后端快照及外部下载的预训练模型权重均保留其各自上游文档与许可证声明（部分组件仅限非商业使用），来源哈希和本地兼容修改见[后端来源说明](docs/environment.md#source-versions)。在再分发或商业使用前，请查阅并遵守对应上游组件的许可条款。

## 📖 引用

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
