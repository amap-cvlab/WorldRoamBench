#!/usr/bin/env bash
set -euo pipefail
WRB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WRB_PYTHON="${WRB_PYTHON:-python3}"
WRB_VENV="${WRB_VENV:-$WRB_ROOT/.venv}"
WRB_PROFILE=core
WRB_CHECK_ONLY=0
while (($#)); do
  case "$1" in
    --python) WRB_PYTHON="$2"; shift 2 ;;
    --venv) WRB_VENV="$2"; shift 2 ;;
    --profile) WRB_PROFILE="$2"; shift 2 ;;
    --check-only) WRB_CHECK_ONLY=1; shift ;;
    -h|--help)
      echo "setup_env.sh [--python python3] [--venv PATH] [--profile core|models] [--check-only]"
      echo "models reuses a working torch/torchvision installation; it never selects a CUDA/ROCm build."
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
case "$WRB_PROFILE" in core|models) ;; *) echo "Unsupported profile" >&2; exit 2 ;; esac
"$WRB_PYTHON" -c 'import sys; assert (3,10)<=sys.version_info[:2]<(3,12), "Python 3.10/3.11 required"'
if ((WRB_CHECK_ONLY)); then
  PYTHONPATH="$WRB_ROOT${PYTHONPATH:+:$PYTHONPATH}" "$WRB_PYTHON" "$WRB_ROOT/scripts/check_environment.py" --profile "$WRB_PROFILE"
  exit $?
fi
if [[ "$WRB_PROFILE" == models ]]; then
  "$WRB_PYTHON" -c 'import torch,torchvision; print("Reusing PyTorch",torch.__version__,"torchvision",torchvision.__version__)'
  "$WRB_PYTHON" -m venv --system-site-packages "$WRB_VENV"
else
  "$WRB_PYTHON" -m venv "$WRB_VENV"
fi
WRB_ENV_PYTHON="$WRB_VENV/bin/python"
if [[ "$WRB_PROFILE" == models ]]; then
WRB_PARENT_SITE="$("$WRB_PYTHON" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')"
"$WRB_ENV_PYTHON" -c 'import pathlib,sys,sysconfig; pathlib.Path(sysconfig.get_path("purelib"),"wrb_parent_runtime.pth").write_text(sys.argv[1]+"\n")' "$WRB_PARENT_SITE"
fi
"$WRB_ENV_PYTHON" -m pip install -r "$WRB_ROOT/env/requirements-$WRB_PROFILE.txt"
if [[ "$WRB_PROFILE" == models ]]; then
  if ! "$WRB_ENV_PYTHON" -m pip install --no-build-isolation --no-deps -r "$WRB_ROOT/env/requirements-sam2.txt"; then
    # git+https clones can fail on restricted networks; fetch the same pinned
    # revision as a codeload tarball instead.
    WRB_SAM2_REV=2b90b9f5ceec907a1c18123530e92e794ad901a4
    WRB_SAM2_TMP="$(mktemp -d -t wrb-sam2-src.XXXXXX)"
    echo "git clone failed; falling back to codeload tarball for sam2@$WRB_SAM2_REV" >&2
    curl -sfL "https://codeload.github.com/facebookresearch/sam2/tar.gz/$WRB_SAM2_REV" -o "$WRB_SAM2_TMP/sam2.tar.gz"
    tar -xzf "$WRB_SAM2_TMP/sam2.tar.gz" -C "$WRB_SAM2_TMP"
    "$WRB_ENV_PYTHON" -m pip install --no-deps --no-build-isolation "$WRB_SAM2_TMP/sam2-$WRB_SAM2_REV"
  fi
fi
"$WRB_ENV_PYTHON" -m pip install --no-deps -e "$WRB_ROOT"
"$WRB_ENV_PYTHON" -m pip check
"$WRB_ENV_PYTHON" "$WRB_ROOT/scripts/check_environment.py" --profile "$WRB_PROFILE"
echo "Ready: $WRB_VENV/bin/wrb"
