#!/usr/bin/env bash
set -euo pipefail
WRB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WRB_PYTHON="${WRB_PYTHON:-python3}"
WRB_BACKEND=""
WRB_VENV=""
WRB_CHECK_ONLY=0
while (($#)); do
  case "$1" in
    --backend) WRB_BACKEND="$2"; shift 2 ;;
    --python) WRB_PYTHON="$2"; shift 2 ;;
    --venv) WRB_VENV="$2"; shift 2 ;;
    --check-only) WRB_CHECK_ONLY=1; shift ;;
    -h|--help) echo "setup_pose_env.sh --backend vipe|megasam [--python GPU_PYTHON] [--venv PATH] [--check-only]"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
case "$WRB_BACKEND" in vipe|megasam) ;; *) echo "Select --backend vipe or megasam" >&2; exit 2 ;; esac
WRB_PLATFORM="$("$WRB_PYTHON" -c 'import torch; print("rocm" if torch.version.hip else ("cuda" if torch.version.cuda else "cpu"))')"
if [[ "$WRB_PLATFORM" == cpu ]]; then echo "A compatible CUDA/ROCm PyTorch base is required" >&2; exit 2; fi
if [[ "$WRB_BACKEND" == vipe ]]; then
  WRB_SOURCE="$WRB_ROOT/third_party/vipe"
  WRB_REQUIREMENTS="$WRB_ROOT/env/requirements-vipe.txt"
else
  WRB_SOURCE="$WRB_ROOT/third_party/mega-sam"
  if [[ "$WRB_PLATFORM" == rocm ]]; then WRB_SOURCE="$WRB_ROOT/third_party/mega-sam-rocm"; fi
  WRB_REQUIREMENTS="$WRB_ROOT/env/requirements-models.txt"
fi
if ((WRB_CHECK_ONLY)); then
  WRB_NATIVE_SOURCE="$WRB_SOURCE" PYTHONPATH="$WRB_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
    "$WRB_PYTHON" "$WRB_ROOT/scripts/check_pose_environment.py" --backend "$WRB_BACKEND"
  exit $?
fi
WRB_VENV="${WRB_VENV:-$WRB_ROOT/.venv-$WRB_BACKEND}"
"$WRB_PYTHON" -m venv --system-site-packages "$WRB_VENV"
WRB_ENV_PYTHON="$WRB_VENV/bin/python"
WRB_PARENT_SITE="$("$WRB_PYTHON" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')"
"$WRB_ENV_PYTHON" -c 'import pathlib,sys,sysconfig; pathlib.Path(sysconfig.get_path("purelib"),"wrb_parent_runtime.pth").write_text(sys.argv[1]+"\n")' "$WRB_PARENT_SITE"
"$WRB_ENV_PYTHON" -m pip install "setuptools>=77" wheel ninja
"$WRB_ENV_PYTHON" -m pip install -r "$WRB_REQUIREMENTS"
"$WRB_ENV_PYTHON" -m pip install --no-build-isolation --no-deps -e "$WRB_ROOT"
"$WRB_ENV_PYTHON" -m pip check
export MAX_JOBS="${MAX_JOBS:-4}"
WRB_BUILD_DIR="$(mktemp -d -t wrb-native-build.XXXXXX)"
if [[ "$WRB_BACKEND" == vipe ]]; then
  PYTHONPATH="$WRB_ROOT${PYTHONPATH:+:$PYTHONPATH}" "$WRB_ENV_PYTHON" -c 'from worldroambench.preparation.vipe_runtime import verify_source; verify_source()'
  (cd "$WRB_SOURCE" && "$WRB_ENV_PYTHON" setup.py build_ext --inplace --force --build-temp "$WRB_BUILD_DIR")
  PYTHONPATH="$WRB_ROOT${PYTHONPATH:+:$PYTHONPATH}" "$WRB_ENV_PYTHON" -c 'from worldroambench.preparation.vipe_runtime import record_build; record_build()'
else
  (cd "$WRB_SOURCE/base" && "$WRB_ENV_PYTHON" setup.py build_ext --inplace --build-temp "$WRB_BUILD_DIR")
  "$WRB_ENV_PYTHON" -m pip install --no-deps "$WRB_ROOT/third_party/depth-anything-3"
fi
WRB_NATIVE_SOURCE="$WRB_SOURCE" "$WRB_ENV_PYTHON" "$WRB_ROOT/scripts/check_pose_environment.py" --backend "$WRB_BACKEND"
echo "Pose environment ready: $WRB_VENV"
echo "Build intermediates retained for diagnosis: $WRB_BUILD_DIR"
