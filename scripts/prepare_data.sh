#!/bin/bash
# Link the datasets into every repo and download the pretrained weights.
#
# Usage:
#   DATA_DIR=/path/to/dataset bash scripts/prepare_data.sh
#       DATA_DIR = Time-Series-Library layout:
#         ETT-small/{ETTh1,ETTh2,ETTm1,ETTm2}.csv  weather/weather.csv
#         electricity/electricity.csv              traffic/traffic.csv
#   bash scripts/prepare_data.sh            # no DATA_DIR -> download it from HF
#                                           # (thuml/Time-Series-Library) into ./data/tslib
# Env vars:
#   SKIP_WEIGHTS=1   only (re)link data
#   TIMELLM_LLM      LLAMA (default, authors' setting: huggyllama/llama-7b, ~13GB) | GPT2 | BERT
#   HF_HOME          where HF weights go (default ~/.cache/huggingface)
#
# Result:
#   dmmv/dataset                -> $DATA_DIR                    (scripts use ./dataset/<dir>/<file>)
#   Time-LLM/dataset/<dir>      -> $DATA_DIR/<dir>              (keeps Time-LLM/dataset/prompt_bank)
#   ICML25-TimeVLM/dataset/<Name>.csv -> $DATA_DIR/<dir>/<file> (flat names used by its scripts)
#   dmmv/checkpoints/mae_visualize_vit_base.pth
#   HF cache: openai/clip-vit-base-patch32, huggyllama/llama-7b (or gpt2 / bert)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${ENV_DIR:-$ROOT/envs}"
TIMELLM_LLM="${TIMELLM_LLM:-LLAMA}"
LOG="$ROOT/logs/prepare_data_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$ROOT/logs"
exec > >(tee -a "$LOG") 2>&1
echo "[prep] $(date '+%F %T') host=$(hostname) log=$LOG"

# huggingface CLI from one of our envs (installed by envs/setup_envs.sh)
HF=""
for c in "$ENV_DIR/timellm/bin/hf" "$ENV_DIR/timevlm/bin/hf" "$(command -v hf || true)"; do
  [ -n "$c" ] && [ -x "$c" ] && { HF="$c"; break; }
done
[ -n "$HF" ] || { echo "[prep] no 'hf' CLI found: run envs/setup_envs.sh first" >&2; exit 1; }

# ------------------------------------------------------------------ data
DIRS="ETT-small weather electricity traffic"
FILES="ETT-small/ETTh1.csv ETT-small/ETTh2.csv ETT-small/ETTm1.csv ETT-small/ETTm2.csv
       weather/weather.csv electricity/electricity.csv traffic/traffic.csv"
if [ -z "${DATA_DIR:-}" ]; then
  DATA_DIR="$ROOT/data/tslib"
  echo "[prep] DATA_DIR not set -> downloading thuml/Time-Series-Library into $DATA_DIR"
  "$HF" download thuml/Time-Series-Library --repo-type dataset --local-dir "$DATA_DIR" \
    --include "ETT-small/*" "weather/*" "electricity/*" "traffic/*"
fi
DATA_DIR="$(cd "$DATA_DIR" && pwd)"
for f in $FILES; do
  [ -s "$DATA_DIR/$f" ] || { echo "[prep] missing $DATA_DIR/$f" >&2; exit 1; }
done
echo "[prep] data OK in $DATA_DIR"

ln -sfn "$DATA_DIR" "$ROOT/dmmv/dataset"
for d in $DIRS; do ln -sfn "$DATA_DIR/$d" "$ROOT/Time-LLM/dataset/$d"; done
TV="$ROOT/ICML25-TimeVLM/dataset"
for n in ETTh1 ETTh2 ETTm1 ETTm2; do ln -sfn "$DATA_DIR/ETT-small/$n.csv" "$TV/$n.csv"; done
ln -sfn "$DATA_DIR/weather/weather.csv"         "$TV/Weather.csv"
ln -sfn "$DATA_DIR/electricity/electricity.csv" "$TV/Electricity.csv"
ln -sfn "$DATA_DIR/traffic/traffic.csv"         "$TV/Traffic.csv"
echo "[prep] linked data into dmmv/, Time-LLM/, ICML25-TimeVLM/"

[ "${SKIP_WEIGHTS:-0}" = "1" ] && { echo "[prep] SKIP_WEIGHTS=1, done"; exit 0; }

# ------------------------------------------------------------------ weights
mkdir -p "$ROOT/dmmv/checkpoints"
MAE="$ROOT/dmmv/checkpoints/mae_visualize_vit_base.pth"
if [ ! -s "$MAE" ]; then
  echo "[prep] downloading MAE ViT-Base (dmmv)"
  curl -fL --retry 5 -o "$MAE.part" https://dl.fbaipublicfiles.com/mae/visualize/mae_visualize_vit_base.pth
  mv "$MAE.part" "$MAE"
fi
echo "[prep] MAE: $(du -h "$MAE" | cut -f1)"

echo "[prep] downloading CLIP ViT-B/32 (Time-VLM, vlm_type=clip)"
"$HF" download openai/clip-vit-base-patch32 \
  --include "*.json" "*.txt" "pytorch_model.bin" "model.safetensors"

case "$TIMELLM_LLM" in
  LLAMA) echo "[prep] downloading huggyllama/llama-7b (Time-LLM, ~13GB)"
         "$HF" download huggyllama/llama-7b --include "*.json" "tokenizer.model" "*.safetensors" ;;
  GPT2)  "$HF" download openai-community/gpt2 --include "*.json" "*.txt" "model.safetensors" ;;
  BERT)  "$HF" download google-bert/bert-base-uncased --include "*.json" "*.txt" "model.safetensors" ;;
esac
echo "[prep] done $(date '+%F %T')"
