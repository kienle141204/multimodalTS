#!/bin/bash
# Start the whole benchmark in the background (survives logout), after a preflight check.
#
#   bash scripts/launch_nohup.sh                       # all models, GPU 0
#   GPUS=0,1,2,3,4,5,6,7 bash scripts/launch_nohup.sh  # Time-LLM then uses 8 processes like upstream
#   MODELS="dmmv_A dmmv_S" DATASETS="ETTh1 ETTh2" bash scripts/launch_nohup.sh
#   RUN_DIR=logs/run_20270101_120000 bash scripts/launch_nohup.sh   # resume a run (skips OK runs)
#   FORCE=1 ...   start even if the preflight finds problems
#
# All env vars of run_all_seq336.sh are passed through (GPUS MODELS DATASETS PRED_LENS RUN_DIR
# RESUME TIMELLM_LLM TIMELLM_NUM_PROCESS ENV_DIR).
#
# Files in RUN_DIR:
#   main.log      progress of the whole run (START/END/status/metrics per run)
#   pid           PID of the background job       ->  kill -- -$(cat RUN_DIR/pid) to stop all
#   preflight.txt host, GPUs, driver, package versions, git commits, config verification
#   commands.txt / status.tsv / summary.tsv / <model>/<dataset>_336_<pred>.log  (see run_all_seq336.sh)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ENV_DIR="${ENV_DIR:-$ROOT/envs}"
export GPUS="${GPUS:-0}"
export MODELS="${MODELS:-dmmv_A dmmv_S timevlm timellm}"
export DATASETS="${DATASETS:-ETTh1 ETTh2 ETTm1 ETTm2 Weather Electricity Traffic}"
export PRED_LENS="${PRED_LENS:-96 192 336 720}"
export TIMELLM_LLM="${TIMELLM_LLM:-LLAMA}"
RUN_DIR="${RUN_DIR:-$ROOT/logs/run_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$RUN_DIR"; RUN_DIR="$(cd "$RUN_DIR" && pwd)"; export RUN_DIR
PRE="$RUN_DIR/preflight.txt"

if [ -f "$RUN_DIR/pid" ] && kill -0 "$(cat "$RUN_DIR/pid")" 2>/dev/null; then
  echo "A run is already active in $RUN_DIR (pid $(cat "$RUN_DIR/pid"))"; exit 1
fi

problems=0
fail() { echo "  [X] $*"; problems=$((problems + 1)); }
ok()   { echo "  [ok] $*"; }
has()  { [[ " $MODELS " == *" $1 "* ]]; }

{
echo "==== preflight $(date '+%F %T') host=$(hostname)"
echo "GPUS=$GPUS MODELS=[$MODELS] DATASETS=[$DATASETS] PRED_LENS=[$PRED_LENS] TIMELLM_LLM=$TIMELLM_LLM"

echo "---- GPUs"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=index,name,driver_version,memory.used,memory.total,utilization.gpu --format=csv
  for g in ${GPUS//,/ }; do
    used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
    [ -z "$used" ] && fail "GPU $g not found"
    [ -n "$used" ] && [ "$used" -gt 2000 ] && echo "  [!] GPU $g already uses ${used}MiB (other jobs running?)"
  done
else
  fail "nvidia-smi not found"
fi

echo "---- uv envs"
declare -A ENVPY=([dmmv_A]=dmmv [dmmv_S]=dmmv [timevlm]=timevlm [timellm]=timellm)
for m in $MODELS; do
  e=${ENVPY[$m]:-}; py="$ENV_DIR/$e/bin/python"
  [ -x "$py" ] || { fail "$m: env $ENV_DIR/$e missing (run envs/setup_envs.sh)"; continue; }
  ok "$m: $("$py" -c 'import sys,torch;print(f"python {sys.version.split()[0]} torch {torch.__version__} cuda_ok={torch.cuda.is_available()} gpus={torch.cuda.device_count()}")' 2>&1 | tail -1)"
done

echo "---- data"
p0=$problems
declare -A F=([ETTh1]=ETT-small/ETTh1.csv [ETTh2]=ETT-small/ETTh2.csv [ETTm1]=ETT-small/ETTm1.csv
              [ETTm2]=ETT-small/ETTm2.csv [Weather]=weather/weather.csv
              [Electricity]=electricity/electricity.csv [Traffic]=traffic/traffic.csv)
for ds in $DATASETS; do
  f=${F[$ds]}
  (has dmmv_A || has dmmv_S) && { [ -s "$ROOT/dmmv/dataset/$f" ] || fail "dmmv/dataset/$f"; }
  has timellm && { [ -s "$ROOT/Time-LLM/dataset/$f" ] || fail "Time-LLM/dataset/$f"; }
  has timevlm && { [ -s "$ROOT/ICML25-TimeVLM/dataset/$ds.csv" ] || fail "ICML25-TimeVLM/dataset/$ds.csv"; }
done
[ $problems -eq $p0 ] && ok "all dataset files present"

echo "---- weights"
HFH="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
hf_has() { ls "$HFH/models--${1//\//--}/snapshots/"*/$2 >/dev/null 2>&1; }
if has dmmv_A || has dmmv_S; then
  [ -s "$ROOT/dmmv/checkpoints/mae_visualize_vit_base.pth" ] && ok "MAE ViT-Base" || fail "dmmv/checkpoints/mae_visualize_vit_base.pth"
fi
if has timevlm; then
  hf_has openai/clip-vit-base-patch32 preprocessor_config.json && ok "CLIP ViT-B/32" || fail "CLIP not in $HFH (run scripts/prepare_data.sh)"
fi
if has timellm; then
  case $TIMELLM_LLM in
    LLAMA) hf_has huggyllama/llama-7b tokenizer.model && ok "LLaMA-7B" || fail "huggyllama/llama-7b not in $HFH" ;;
    GPT2)  hf_has openai-community/gpt2 config.json && ok "GPT-2" || fail "gpt2 not in $HFH" ;;
    BERT)  hf_has google-bert/bert-base-uncased config.json && ok "BERT" || fail "bert not in $HFH" ;;
  esac
fi

echo "---- disk"
df -h "$ROOT" | tail -1

echo "---- config check vs official scripts"
bash "$ROOT/scripts/verify_configs.sh" || fail "verify_configs.sh reported differences"

echo "---- code"
echo "vendored: dmmv@cbccc8f (D2I-Group/dmmv), ICML25-TimeVLM@796e6ec (CityMind-Lab), Time-LLM@b13e881 (KimMeen)"
echo "this repo: $(git -C "$ROOT" log -1 --format='%h %cs %s' 2>/dev/null || echo 'not a git checkout')" \
     "$(git -C "$ROOT" status --porcelain 2>/dev/null | grep -v '^??' | wc -l) modified file(s)"

echo "---- packages"
for e in dmmv timevlm timellm; do
  [ -x "$ENV_DIR/$e/bin/python" ] || continue
  echo "[$e]"; (command -v uv >/dev/null && uv pip freeze --python "$ENV_DIR/$e/bin/python" \
    || "$ENV_DIR/$e/bin/python" -m pip freeze) 2>/dev/null | sed 's/^/  /'
done
echo "==== preflight problems: $problems"
} 2>&1 | tee "$PRE"

problems=$(tail -1 "$PRE" | grep -oE '[0-9]+$')
if [ "${problems:-1}" -ne 0 ] && [ "${FORCE:-0}" != "1" ]; then
  echo; echo "Preflight found $problems problem(s) -> not started. Fix them or use FORCE=1. Details: $PRE"
  exit 1
fi

# setsid: own process group, so `kill -- -PID` stops the runner and all its children
nohup setsid bash "$ROOT/scripts/run_all_seq336.sh" >> "$RUN_DIR/main.log" 2>&1 < /dev/null &
echo $! > "$RUN_DIR/pid"
echo
echo "Started (pid $(cat "$RUN_DIR/pid")). Run folder: $RUN_DIR"
echo "  progress : tail -f $RUN_DIR/main.log"
echo "  current  : ls -t $RUN_DIR/*/*.log | head -1 | xargs tail -f"
echo "  status   : column -t -s \$'\\t' $RUN_DIR/status.tsv"
echo "  results  : column -t -s \$'\\t' $RUN_DIR/summary.tsv"
echo "  stop     : kill -- -\$(cat $RUN_DIR/pid)"
