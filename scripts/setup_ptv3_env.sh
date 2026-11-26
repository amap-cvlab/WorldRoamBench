#!/usr/bin/env bash
set -euo pipefail
WRB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WRB_PYTHON="${WRB_PYTHON:-python3}"
WRB_VENV="$WRB_ROOT/.venv-ptv3"
WRB_CHECK_ONLY=0
while (($#)); do
  case "$1" in
    --python) WRB_PYTHON="$2"; shift 2 ;;
    --venv) WRB_VENV="$2"; shift 2 ;;
    --check-only) WRB_CHECK_ONLY=1; shift ;;
    -h|--help)
      echo "setup_ptv3_env.sh --python CUDA_12_4_TORCH_2_6_PYTHON [--venv PATH] [--check-only]"
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

"$WRB_PYTHON" - <<'PY'
import torch
if torch.version.hip or torch.version.cuda!='12.4' or not torch.__version__.startswith('2.6.'):
    raise SystemExit('PTv3 requires CUDA 12.4 / PyTorch 2.6; the current ROCm profile is not supported.')
PY
if ((WRB_CHECK_ONLY)); then
  PYTHONPATH="$WRB_ROOT${PYTHONPATH:+:$PYTHONPATH}" "$WRB_PYTHON" -c 'from worldroambench.preparation.memory_runtime import require_memory_runtime; require_memory_runtime(); print("Memory runtime checks passed")'
  exit $?
fi
"$WRB_PYTHON" -m venv --system-site-packages "$WRB_VENV"
WRB_ENV_PYTHON="$WRB_VENV/bin/python"
WRB_PARENT_SITE="$("$WRB_PYTHON" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')"
"$WRB_ENV_PYTHON" -c 'import pathlib,sys,sysconfig; pathlib.Path(sysconfig.get_path("purelib"),"wrb_parent_runtime.pth").write_text(sys.argv[1]+"\n")' "$WRB_PARENT_SITE"
"$WRB_ENV_PYTHON" -m pip install 'setuptools>=77' wheel ninja packaging
printf 'torch==2.6.0\ntorchvision==0.21.0\n' > "$WRB_VENV/runtime-constraints.txt"
"$WRB_ENV_PYTHON" -m pip install -c "$WRB_VENV/runtime-constraints.txt" -r "$WRB_ROOT/env/requirements-models.txt"
"$WRB_ENV_PYTHON" -m pip install --no-build-isolation -c "$WRB_VENV/runtime-constraints.txt" -r "$WRB_ROOT/env/requirements-ptv3.txt"
"$WRB_ENV_PYTHON" -m pip install 'torch-scatter==2.1.2+pt26cu124' \
  -f 'https://data.pyg.org/whl/torch-2.6.0+cu124.html'
"$WRB_ENV_PYTHON" -m pip install --no-deps -e "$WRB_ROOT"
"$WRB_ENV_PYTHON" -c 'import spconv.pytorch,flash_attn,torch_scatter; print("PTv3 dependencies ready")'
echo "Configure runtimes.memory=$WRB_VENV/bin/python and weights.ptv3 in the deployment JSON."
