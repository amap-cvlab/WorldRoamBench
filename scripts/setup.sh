#!/usr/bin/env bash
set -euo pipefail
WRB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WRB_PLATFORM=existing
WRB_PYTHON="${WRB_PYTHON:-python3}"
WRB_PREFIX="$WRB_ROOT/.envs"
WRB_PROFILE=all
WRB_CHECK=0
WRB_BASE_PYTHON="$WRB_PYTHON"
while (($#)); do
  case "$1" in
    --platform) WRB_PLATFORM="$2"; shift 2;;
    --python) WRB_PYTHON="$2"; shift 2;;
    --prefix) WRB_PREFIX="$2"; shift 2;;
    --profile) WRB_PROFILE="$2"; shift 2;;
    --check-only) WRB_CHECK=1; shift;;
    -h|--help) echo 'setup.sh --platform existing|cuda|rocm [--python PYTHON] [--prefix DIR] [--profile core|models|all] [--check-only]'; exit 0;;
    *) echo "Unknown option: $1" >&2; exit 2;;
  esac
done
case "$WRB_PLATFORM" in existing|cuda|rocm) ;; *) echo 'Unsupported platform' >&2; exit 2;; esac
case "$WRB_PROFILE" in core|models|all) ;; *) echo 'Unsupported profile' >&2; exit 2;; esac
"$WRB_PYTHON" -c 'import sys; assert (3,10)<=sys.version_info[:2]<(3,12), "Python 3.10 or 3.11 required"'
WRB_PREFIX="$("$WRB_PYTHON" -c 'import pathlib,sys;print(pathlib.Path(sys.argv[1]).resolve())' "$WRB_PREFIX")"
WRB_BASE_PYTHON="$WRB_PYTHON"
if [[ -n "${WRB_EXTRA_SITE_PACKAGES:-}" ]]; then
  echo 'Unset WRB_EXTRA_SITE_PACKAGES; setup requires explicit environments.' >&2; exit 2
fi
WRB_IS_ROCM=0
WRB_PROBE_PYTHON="$WRB_PYTHON"
if ((WRB_CHECK)) && [[ -x "$WRB_PREFIX/models/bin/python" ]]; then
  WRB_PROBE_PYTHON="$WRB_PREFIX/models/bin/python"
fi
if [[ "$WRB_PLATFORM" == rocm ]] || { [[ "$WRB_PLATFORM" == existing ]] && "$WRB_PROBE_PYTHON" -c 'import torch;raise SystemExit(0 if torch.version.hip else 1)'; }; then
  WRB_IS_ROCM=1
fi
if [[ "$WRB_PROFILE" == all ]] && ((!WRB_IS_ROCM && !WRB_CHECK)); then
  command -v nvcc >/dev/null && nvcc --version | grep -q 'release 12.4' || {
    echo 'CUDA full installation requires a CUDA 12.4 development toolkit for PTv3.' >&2; exit 2;
  }
fi
if ((WRB_CHECK)); then
  "$WRB_PREFIX/${WRB_PROFILE/all/models}/bin/python" "$WRB_ROOT/scripts/check_environment.py" --profile "${WRB_PROFILE/all/models}"
  if [[ "$WRB_PROFILE" == all ]]; then
    for WRB_BACKEND in models megasam vipe; do
      "$WRB_PREFIX/$WRB_BACKEND/bin/python" -m pip check
    done
    for WRB_BACKEND in megasam vipe; do
      bash "$WRB_ROOT/scripts/setup_pose_env.sh" --backend "$WRB_BACKEND" --python "$WRB_PREFIX/$WRB_BACKEND/bin/python" --check-only
    done
    if ((!WRB_IS_ROCM)); then
      bash "$WRB_ROOT/scripts/setup_ptv3_env.sh" --python "$WRB_PREFIX/memory/bin/python" --check-only
    else
      echo "ROCm: PTv3 Memory runtime is not installed."
    fi
  fi
  exit 0
fi
if [[ "$WRB_PROFILE" == core ]]; then
  exec bash "$WRB_ROOT/scripts/setup_env.sh" --python "$WRB_PYTHON" --venv "$WRB_PREFIX/core" --profile core
fi
if [[ "$WRB_PLATFORM" != existing ]]; then
  if [[ -e "$WRB_PREFIX/torch" ]]; then echo 'Torch environment already exists; use a new prefix or --platform existing' >&2; exit 2; fi
  "$WRB_PYTHON" -m venv "$WRB_PREFIX/torch"
  WRB_PYTHON="$WRB_PREFIX/torch/bin/python"
  # Resolve shared dependencies through the configured package index.
  "$WRB_PYTHON" -m pip install "typing-extensions>=4.12" "numpy==1.26.4" "Pillow==12.0.0" \
    filelock "sympy>=1.13.3" networkx jinja2 fsspec
  WRB_WHEEL=cu128
  if [[ "$WRB_PLATFORM" == rocm ]]; then WRB_WHEEL=rocm6.4; fi
  "$WRB_PYTHON" -m pip install torch==2.8.0 torchvision==0.23.0 --index-url "https://download.pytorch.org/whl/$WRB_WHEEL"
fi
"$WRB_PYTHON" -c 'import torch,torchvision; assert torch.version.cuda or torch.version.hip, "A GPU PyTorch build is required"'
if "$WRB_PYTHON" -c 'import torch;raise SystemExit(0 if torch.version.hip else 1)'; then export SAM2_BUILD_CUDA=0; fi
bash "$WRB_ROOT/scripts/setup_third_party.sh" --python "$WRB_PYTHON"
bash "$WRB_ROOT/scripts/setup_env.sh" --python "$WRB_PYTHON" --profile models --venv "$WRB_PREFIX/models"
if [[ "$WRB_PROFILE" == all ]]; then
  if ((!WRB_IS_ROCM)); then
    "$WRB_BASE_PYTHON" -m venv "$WRB_PREFIX/memory-torch"
    "$WRB_PREFIX/memory-torch/bin/python" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
    bash "$WRB_ROOT/scripts/setup_ptv3_env.sh" --python "$WRB_PREFIX/memory-torch/bin/python" --venv "$WRB_PREFIX/memory"
  fi
  for WRB_BACKEND in megasam vipe; do
    bash "$WRB_ROOT/scripts/setup_pose_env.sh" --python "$WRB_PYTHON" --backend "$WRB_BACKEND" --venv "$WRB_PREFIX/$WRB_BACKEND"
  done
  if ((!WRB_IS_ROCM)); then
    bash "$WRB_ROOT/scripts/setup_ptv3_env.sh" --python "$WRB_PREFIX/memory/bin/python" --check-only
  fi
  "$WRB_PREFIX/models/bin/python" - "$WRB_PREFIX" "$WRB_IS_ROCM" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
names=['models','megasam','vipe']
if sys.argv[2]=='0':names.append('memory')
(p/'runtimes.json').write_text(json.dumps({k:str(p/k/'bin/python') for k in names},indent=2))
PY
  if ((WRB_IS_ROCM)); then echo "ROCm scoring, MegaSAM and ViPE installed. PTv3 is excluded; full Memory preparation requires a separate supported runtime."; fi
  echo "Requested runtime dependencies installed; configure model weights before evaluation. Runtimes: $WRB_PREFIX/runtimes.json"
else
  echo 'Scoring dependencies installed; pose and Memory preparation are not included.'
fi
echo "Activate: source $WRB_PREFIX/models/bin/activate"
