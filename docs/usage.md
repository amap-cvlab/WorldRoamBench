# Usage and input formats

## Submission directory

```bash
wrb run --config /your/path/config/evaluation.json \
  --submission-dir /your/path/data/my-model-videos \
  --output-dir /your/path/data/evaluation
```

The submission root contains four-digit case directories (`0000`–`1005`), each with one directly contained video of any filename. No group/view/scene layers or annotations are required. See the [inference template](../examples/infer_submission.py).

The run plan retains canonical case IDs and determines requested scope. Videos are bound by the final four-digit ID; per-job video paths may be omitted. Missing requested videos, invalid directories, and multiple candidates fail before execution. Valid unrequested IDs do not expand the evaluation scope.

End-to-end preparation entries declare canonical `case_id` and use `PYTHON -m worldroambench prepare --config RECIPE`. The framework passes the submission identity and records the video/recipe as cache inputs without editing the recipe file. Recipe video paths may be omitted. Arbitrary preparation commands are rejected in submission mode; evaluate-only does not open or execute preparation recipes.

CLI directory arguments resolve against the current shell directory. Paths inside configuration files remain relative to those files. The output override affects run reports/logs/caches, not recipe artifacts or evaluator evidence paths. Use fresh artifact destinations for a new model submission, or reuse identity-matching artifacts. Prepared Visual scores must identify the submitted video with `video_sha256`.

## Generate videos

Implement `generate_video()` in the [inference template](../examples/infer_submission.py) with your model and MP4 export code. It receives the official initial frame and ordered actions with durations in seconds. The template has no bundled generator.

```bash
python examples/infer_submission.py --base-bank /your/path/data/base-bank \
  --metainfo /your/path/data/metainfo --submission-dir /your/path/data/my-model-videos
```

```text
my-model-videos/
├── 0000/
│   └── video.mp4
├── 0001/
│   └── video.mp4
└── 1005/
    └── video.mp4
```

Use the final component of each catalog `case_id`; do not assign IDs by iteration order. Supported video extensions are MP4, MOV, MKV, AVI, WEBM, and M4V, case-insensitive. Preserve the requested action order and duration, write accurate FPS metadata, and use a fresh destination for each model.

## Run configuration

The following plan scores prepared artifacts. Relative paths resolve against the configuration file directory.

~~~json
{
  "schema_version": 1,
  "mode": "evaluate-only",
  "output_dir": "./evaluation",
  "jobs": [{
    "case_id": "action_vision/1st_data/Indoor/0000",
    "metric": "action",
    "inputs": {
      "geometry": "/your/path/work/artifacts/case0/dense_geometry",
      "actions": "/your/path/work/artifacts/case0/context/actions.json",
      "video": "/your/path/data/submissions/case0/video_pred.mp4"
    },
    "config": {"pose_source": "megasam_dav3", "perspective": "first_person"}
  }]
}
~~~

For end-to-end execution, set `mode` to `end-to-end` and add entries to `preparations`:

~~~json
{
  "name": "case0-prepare",
  "case_id": "action_vision/1st_data/Indoor/0000",
  "argv": ["/your/path/pose/python", "-m", "worldroambench", "prepare",
           "--config", "/your/path/config/case0.prepare.json"],
  "inputs": {
    "recipe": "/your/path/config/case0.prepare.json",
    "video": "/your/path/data/submissions/case0/video_pred.mp4",
    "weights": "/your/path/weights/megasam_final.pth"
  },
  "outputs": ["/your/path/work/artifacts/case0/pose"],
  "timeout_seconds": 900
}
~~~

Preparations run in list order, with dependencies first. Scoring starts after preparation completes. Each entry may use a separate Python environment. `argv` runs as supplied; use absolute paths and declare inputs and outputs for validation and resuming.

## Preparation recipes

~~~json
{
  "schema_version": 1,
  "kind": "geometry.align_megasam",
  "inputs": {"source": "/your/path/cache/native.npz", "video": "/your/path/data/video_pred.mp4"},
  "output": "/your/path/work/dense_geometry",
  "config": {"pose_source": "megasam_dav3"}
}
~~~

| kind | Required inputs | Config |
| --- | --- | --- |
| geometry.align_megasam | source, video | pose_source |
| pose.megasam_dav3 | video, source_tree, megasam_checkpoint, dav3_weights | device; optional inputs.dav3_source |
| pose.vipe | video, source_tree, hf_cache, torch_cache, runtime_cache | save_visualization, default false |
| case.context | base_bank, metainfo | case_id, metric; when required:  n_steps, alignment |
| visual.scores | video, weights | device, batch_size |
| memory.turning_point | pose, actions; optional video | none |
| memory.scene_masks | pose, turning_point, video, subject_mask, checkpoint | device |
| memory.scene | vipe_directory, video, turning_point, segformer_weights, ptv3_checkpoint; TPV also requires  subject_mask, subject_masks_directory | scene_type, perspective, device |
| memory.subject_crops | video, subject_mask, checkpoint | device |
| memory.control | video, subject_mask, checkpoint | device |
| physics.control | video, subject_mask, checkpoint | case_id, device |
| physics.fpv_review | video | none |

`case.context` validates case IDs and hashes against the base bank and Metainfo. FPV mechanics reads frame-level ground truth and A/B/C parameters from Metainfo; `n_steps` is the native pose count. Action and Memory accept frame-level `inputs.actions`. Converting second-based actions requires explicit `duration_round_v1` alignment and `n_steps`.

The dataset scene `Nature` maps to the Memory preset `Landscape`. `scene_type` accepts `Indoor`, `Urban`, or `Landscape`. Scene mapping, frame skip (3), and within-split size (5000) are fixed by the framework.

## Evaluators

| metric | Inputs |
| --- | --- |
| action | geometry, actions, video |
| visual | scores: imaging/aesthetic arrays and fps |
| visual.video | video, weights; runs scoring models |
| physics.fpv | video, geometry, context; geometry PASS requires review_frames and VLM |
| physics.tpv | video, context, control; config.evidence_dir |
| physics.optics | video, context, case_assets; TPV also requires  control |
| physics.3d | video, gt_bank, weights; framework supplies  first_frame, musiq_weights; config.evidence_dir |
| memory | video, scene; TPV also requires  control, plus subject or subject_crops |

For Memory, `subject` is a video-bound SCS artifact; `subject_crops` invokes the VLM during scoring. Cases that fail the control gate are marked `invalid`.

## VLM

VLM execution supports `live` and `replay`; FPV optics also supports `prepared`. Live mode requires `config.base_url` and the `WRB_VLM_API_KEY` environment variable. Replay requires `inputs.cassette` with matching input identities and never falls back to a live request.

Replay checks request handling, evidence selection, parsing, and scoring without contacting the service.

## Aggregation

~~~bash
python -m worldroambench aggregate \
  --summary /your/path/runs/model/summary.json \
  --manifest /your/path/config/report-manifest.json \
  --output /your/path/runs/model/benchmark.json
~~~

Each report-manifest case declares `case_id`, `metric`, and `perspective`. TPV aggregation also requires a named control cohort with `controls.expected_case_ids` and `controls.values` (case ID to 0/1). The declared cohort determines the denominator.

Reports distinguish the requested scope from `scored`, `invalid`, `failed`, and `missing` outcomes.

## Artifact formats

- MegaSAM: an explicit `cam_c2w` NPZ; densification is a separate preparation step.
- ViPE: `data`/`inds` pose NPZ, intrinsics, and depth ZIP/cache sharing one filename stem.
- Geometry: `schema_version=1`, `camera_to_world`, explicit `frame_indices`, and video/configuration hashes.
- Memory scene: filtered, deduplicated, aligned `forward` and `backward_aligned` point clouds.
- Inputs must declare coordinate axes, units, and layout. Scoring does not reconstruct poses or point clouds.

## FPV optics

`physics.optics` selects the FPV or TPV workflow from the case perspective. Runtime configuration does not accept `protocol_version`.

Reuse optics evidence only when it matches the video, case, and reference assets. Generate artifacts and a cache index through the end-to-end entry point, then use `evaluate-only` to rescore without repeating pose, SAM2, or VLM inference.

Scoring configuration:

```json
{
  "case_id": "physics/1st_data/Indoor/example",
  "metric": "physics.optics",
  "inputs": {
    "video": "video.mp4",
    "context": "context.json",
    "case_assets": "case-assets",
    "optics_evidence": "optics-evidence.json"
  },
  "config": {"execution_mode": "prepared"}
}
```

Add preparation commands to `preparations` in an `end-to-end` plan, or use prepared artifacts with `evaluate-only`. Score caches are keyed by protocol, configuration, inputs, and implementation identity.

Use `live` when no evidence is available. The workflow performs optics assessment and fixed quality-review steps. The end-to-end planner reads optics groups from Metainfo; use `wrb evaluate --plan-only` to inspect the generated case configuration.

Replay uses recorded VLM responses for the complete workflow. Parsed quality judgments can be reused as prepared evidence. `wrb run` and `wrb aggregate` use the same optics group-rounding rules.

## Public configuration

The public entry points accept only the fields listed below. Unknown fields, typos, and protocol overrides are errors. Run configuration is checked before preparation or score-cache reuse. Protocol overrides are rejected even when their values match the fixed protocol.

| metric | Allowed config |
| --- | --- |
| action | pose_source, perspective |
| visual | none |
| visual.video | device, batch_size |
| physics.fpv | execution_mode, base_url |
| physics.tpv | execution_mode, base_url, evidence_dir |
| physics.optics | execution_mode, base_url, optics_segment |
| physics.3d | evidence_dir |
| memory | perspective, device, execution_mode, base_url |

Preparation recipes accept only the config fields in the preparation table above. Source, perspective, scene, and segment fields describe input identity; `n_steps` and `alignment` describe legacy action alignment. They are not tuning controls, and missing identity is not guessed.

The public Visual Python interface rejects window/stride overrides and frame limits: it uses 3-second windows, a 1-second stride, and the entire video. Internal protocol selections are versioned with the implementation. Device and batch size remain execution controls; reduced sampling is not a public evaluation mode.

## 3D deployment assets

Users supply `--config`, `--submission-dir`, and an optional output override to `wrb run`. Reference assets are configured once in the run plan:

```json
{
  "assets": {
    "base_bank": "/your/path/data/base-bank",
    "metainfo": "/your/path/data/metainfo",
    "visual_weights": "/your/path/weights/visual"
  }
}
```

The submission command and directory format are unchanged. Deployment assets provide the official base bank, Metainfo, and existing Visual weights once per run plan. The framework validates the bank identity and binds each reference frame by canonical case ID. End-to-end plans may reuse an existing case-context recipe and a unique Visual weights location; evaluate-only never opens preparation recipes. Low-level tasks can bind `first_frame` and `musiq_weights` explicitly. Missing assets remain missing outcomes; ambiguous weight locations are rejected.

3D applies the fixed initial-frame validity check before ROI scoring: whole-frame MUSIQ ≥ 49.5 and central-quarter MAE > 14.25 produces `invalid`. Other cases proceed to ROI matching and perceptual-distance scoring. Thresholds are internal and cannot be overridden. See [result interpretation](usage.md#results).

Action inputs use frame-level labels. Discrete action accuracy evaluates transitions (at most N−1), while trajectory scoring retains the complete frame-label horizon (at most N). Deployment interpreter paths preserve virtual-environment symlinks so each worker uses its configured dependencies.

When labels end before the video, action decoding retains the full pose sequence for its final fixed-size block.

<a id="results"></a>

## Results

`scored` indicates a completed score; `invalid` indicates a case excluded by the metric's validity rules. `failed` and `missing` indicate execution errors and missing inputs, respectively; neither is a zero score. Reports retain valid-case counts and requested coverage.

Action averages three components for FPV and two for TPV. Physics averages valid cases within each domain, then equally weights available domains. The four dimensions each have weight 0.25; TPV overall scores additionally use the declared control cohort's pass rate. A missing control denominator prevents a complete TPV overall score. See the [paper](https://arxiv.org/abs/2606.31672) and [aggregation implementation](../worldroambench/reporting.py).

For the initial-frame check, the reference frame is resized to the video frame resolution and the central half of each axis is compared. Cases with whole-frame MUSIQ >= 49.5 and central-region MAE > 14.25 are `invalid` with reason `initial_frame_mismatch`. Quality, MAE, and input hashes are saved in `initial_frame.json`.
