# Deployment and one-command evaluation

[Home](../README.md) · [Detailed contracts](usage.md)

## CLI

```bash
wrb evaluate --config /your/path/config/deployment.json \
  --submission-dir /your/path/data/submission --output-dir /your/path/runs/model
```

| Argument | Required | Meaning |
| --- | --- | --- |
| `--config` | Yes | Deployment JSON |
| `--submission-dir` | Yes | Numbered video directories |
| `--output-dir` | Yes | Plan, artifacts, results |
| `--mode` | No | `end-to-end` (default) or `evaluate-only` |
| `--cases` | No | Space-separated four-digit IDs; otherwise all submitted IDs |
| `--plan-only` | No | Write a plan without executing it |
| `--help` | No | Show help |

Omitted cases are outside this run's coverage, not implicitly scored as zero. Use the complete submission for full-catalog evaluation. A new output directory is required if generated recipes or the selected scope change.

## Deployment JSON

Copy [deployment.json](../examples/deployment.json). Paths are absolute or relative to that JSON file; interpreter paths must identify executables. Remove unneeded weight entries only when the selected cases do not use them.

| Field | Purpose |
| --- | --- |
| `schema_version` | `1` |
| `platform` | `cuda` or `rocm`; selects the bundled MegaSAM backend |
| `assets.base_bank`, `assets.metainfo` | Matching dataset releases |
| `assets.visual_weights` | MUSIQ, CLIP, aesthetic weights |
| `weights` | Weight/cache locations used by preparation and scoring |
| `runtimes.models`, `.megasam`, `.vipe`, `.memory` | Worker interpreters; Memory preparation requires an explicit `.memory` runtime |
| `vlm.base_url` | OpenAI-compatible service endpoint |
| `cache_index` | Existing job/artifact index for evaluate-only |
| `artifacts_dir` | Alternative reuse location with the planner's standard layout |

Set `WRB_VLM_API_KEY` in the process environment. Do not place credentials in JSON or source files. Frame sampling, action thresholds, aggregation weights, and validity gates are internal protocol constants.

## Reuse

After an end-to-end run, add `"cache_index": "/your/path/runs/model/cache-index.json"` to a copy of the deployment configuration, then run:

```bash
wrb evaluate --config /your/path/config/reuse.json --mode evaluate-only \
  --submission-dir /your/path/data/submission --output-dir /your/path/runs/model-rescore
```

This evaluates existing artifacts without preparing them. Video-bound artifacts reject another video's hash. Missing artifacts remain missing; this mode never falls back to inference. Legacy measurements must be converted to versioned, provenance-bearing artifacts before reuse; final leaderboard scores are not intermediate inputs.

## Assets

Model weights: use the [ready-to-run manifest](../examples/assets-all-dims.json) and [asset guide](asset-downloads.md), including the separate ViPE HF cache step.

```bash
python scripts/fetch_assets.py --manifest examples/assets-all-dims.json --output-dir /your/path/data/wrb-assets
```

The example below is for a custom dataset release.

Obtain trusted release locations and SHA-256 hashes from maintainers. The downloader accepts HTTP(S) URLs or local files. Example manifest structure (replace every placeholder):

```json
{
  "schema_version": 1,
  "assets": [
    {
      "source": "/your/path/downloads/metainfo.tar.gz",
      "sha256": "<64-character release SHA-256>",
      "destination": "metainfo-release",
      "extract": "tar"
    }
  ]
}
```

```bash
python scripts/fetch_assets.py --manifest /your/path/config/assets.json --output-dir /your/path/data/assets
```

`extract` may be `tar` or `zip`; omit it for an individual weight file. Archive directory structure is preserved. Symlinks, special files, path traversal, checksum mismatches, and existing destinations are rejected. Point the deployment configuration at the extracted dataset root, which may be nested inside the release directory.
