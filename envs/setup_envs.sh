#!/bin/bash
# Create the three uv virtual envs (one per repo, their dependency pins conflict):
#   envs/dmmv     <- lock-dmmv.txt     (dmmv/requirements.txt + ptflops)
#   envs/timevlm  <- lock-timevlm.txt  (ICML25-TimeVLM/requirements.txt + pytorch_wavelets, nltk)
#   envs/timellm  <- lock-timellm.txt  (Time-LLM/requirements.txt, deepspeed 0.19.0)
# All use Python 3.10 and torch 2.11.0+cu128 (works on Ampere/Hopper/Ada/Blackwell, driver >= 570).
#
# Usage:  bash envs/setup_envs.sh              # all envs
#         ENVS="timellm" bash envs/setup_envs.sh
# Re-running is safe: `uv pip sync` makes each env match its lock file exactly.
#
# The lock files were produced with:
#   uv pip compile torch-cu128.txt requirements-<env>.txt --override overrides.txt \
#     --python-version 3.10 --python-platform x86_64-manylinux_2_28 \
#     --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match \
#     -o lock-<env>.txt
set -euo pipefail
ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENVS="${ENVS:-dmmv timevlm timellm}"
PY_VERSION="${PY_VERSION:-3.10}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
LOG="$ENV_DIR/setup_envs_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "[setup] $(date '+%F %T') host=$(hostname) log=$LOG"

if ! command -v uv >/dev/null 2>&1; then
  echo "[setup] uv not found -> installing to ~/.local/bin"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
echo "[setup] $(uv --version)"

for e in $ENVS; do
  lock="$ENV_DIR/lock-$e.txt"
  [ -f "$lock" ] || { echo "[setup] missing $lock" >&2; exit 1; }
  echo "[setup] ===== $e ====="
  [ -x "$ENV_DIR/$e/bin/python" ] || uv venv "$ENV_DIR/$e" --python "$PY_VERSION"
  uv pip sync "$lock" --python "$ENV_DIR/$e/bin/python" \
    --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match
done

echo "[setup] ===== sanity checks (CPU-only imports + CUDA visibility) ====="
check() {  # check <env> <python statements>
  echo "--- $1"
  "$ENV_DIR/$1/bin/python" - <<EOF
import sys, torch
print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda,
      "| available", torch.cuda.is_available(), "| arch", torch.cuda.get_arch_list()[-2:])
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  gpu{i}: {p.name} sm_{p.major}{p.minor} {p.total_memory / 2**30:.0f}GB")
$2
print("imports OK")
EOF
}
for e in $ENVS; do
  case $e in
    dmmv)    check dmmv "import timm, torchvision, einops, pandas, sklearn, matplotlib, ptflops, requests, tqdm" ;;
    timevlm) check timevlm "import test, transformers, timm, pytorch_wavelets, reformer_pytorch, sktime, umap, seaborn, nltk, patoolib, scipy, sympy; print('transformers', transformers.__version__)" ;;
    timellm) check timellm "import transformers, accelerate, deepspeed, sentencepiece; print('transformers', transformers.__version__, '| accelerate', accelerate.__version__, '| deepspeed', deepspeed.__version__)" ;;
  esac
done
echo "[setup] done $(date '+%F %T')"
