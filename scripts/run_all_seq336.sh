#!/bin/bash
# DMMV-A, DMMV-S, Time-VLM and Time-LLM with seq_len=336, pred_len in {96,192,336,720}
# on ETTh1/ETTh2/ETTm1/ETTm2/Weather/Electricity/Traffic.
#
# Every hyper-parameter is the authors' own (dmmv/scripts/DMMV-*/*.sh,
# ICML25-TimeVLM/scripts/TimeVLM_long_1.0p.sh, Time-LLM/scripts/TimeLLM_*.sh); the only change
# is the input length (seq_len / history_len = 336). `bash scripts/verify_configs.sh` checks this
# argument by argument against the official scripts.
#
# Normally started through scripts/launch_nohup.sh. Direct use:
#   bash scripts/run_all_seq336.sh
#   GPUS=0,1 MODELS="timellm" DATASETS="ETTh1" PRED_LENS="96 720" bash scripts/run_all_seq336.sh
#   DRY_RUN=1 bash scripts/run_all_seq336.sh            # print the commands only
#
# Env vars:
#   GPUS        GPUs to use (CUDA_VISIBLE_DEVICES)                      default 0
#   MODELS      subset of: dmmv_A dmmv_S timevlm timellm                default all
#   DATASETS    subset of: ETTh1 ETTh2 ETTm1 ETTm2 Weather Electricity Traffic
#   PRED_LENS   default "96 192 336 720"
#   RUN_DIR     output folder (re-use one to resume)        default logs/run_<timestamp>
#   RESUME      1 = skip runs already marked OK in $RUN_DIR/status.tsv  default 1
#   TIMELLM_NUM_PROCESS  accelerate processes for Time-LLM  default = #GPUs in GPUS
#                        (authors: 8 GPUs x batch 24; with fewer GPUs the global batch is smaller)
#   TIMELLM_LLM LLAMA (authors' setting) | GPT2 | BERT                  default LLAMA
#   ENV_DIR     folder holding the uv envs dmmv/ timevlm/ timellm/     default envs/
#
# Output in $RUN_DIR:
#   <model>/<dataset>_336_<pred_len>.log   full stdout+stderr of each run, with header/footer
#   status.tsv    model dataset pred_len status exit_code seconds start end log
#   summary.tsv   model dataset seq_len pred_len mse mae   (test set, normalised data)
#   commands.txt  exact command of every run

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${ENV_DIR:-$ROOT/envs}"
GPUS="${GPUS:-0}"
MODELS="${MODELS:-dmmv_A dmmv_S timevlm timellm}"
DATASETS="${DATASETS:-ETTh1 ETTh2 ETTm1 ETTm2 Weather Electricity Traffic}"
PRED_LENS="${PRED_LENS:-96 192 336 720}"
RUN_DIR="${RUN_DIR:-$ROOT/logs/run_$(date +%Y%m%d_%H%M%S)}"
RESUME="${RESUME:-1}"
DRY_RUN="${DRY_RUN:-0}"
TIMELLM_LLM="${TIMELLM_LLM:-LLAMA}"
SEQ_LEN=336

PY_DMMV="${PY_DMMV:-$ENV_DIR/dmmv/bin/python}"
PY_TIMEVLM="${PY_TIMEVLM:-$ENV_DIR/timevlm/bin/python}"
ACCEL_TIMELLM="${ACCEL_TIMELLM:-$ENV_DIR/timellm/bin/accelerate}"

NGPU=$(awk -F, '{print NF}' <<< "$GPUS")
TIMELLM_NUM_PROCESS="${TIMELLM_NUM_PROCESS:-$NGPU}"
case "$TIMELLM_LLM" in            # llm_dim per Time-LLM/run_main.py; layers: authors use 32 (LLaMA)
  LLAMA)     LLM_DIM=4096; LLM_LAYERS="${LLM_LAYERS:-32}" ;;
  GPT2|BERT) LLM_DIM=768;  LLM_LAYERS="${LLM_LAYERS:-12}" ;;
  *) echo "Unknown TIMELLM_LLM=$TIMELLM_LLM" >&2; exit 1 ;;
esac

export CUDA_VISIBLE_DEVICES="$GPUS"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
STATUS="$RUN_DIR/status.tsv"; SUMMARY="$RUN_DIR/summary.tsv"; CMDS="$RUN_DIR/commands.txt"
if [ "$DRY_RUN" != "1" ]; then
  mkdir -p "$RUN_DIR"/{dmmv_A,dmmv_S,timevlm,timellm}
  [ -f "$STATUS" ]  || printf "model\tdataset\tpred_len\tstatus\texit_code\tseconds\tstart\tend\tlog\n" > "$STATUS"
  [ -f "$SUMMARY" ] || printf "model\tdataset\tseq_len\tpred_len\tmse\tmae\n" > "$SUMMARY"
fi

log() { echo "[$(date '+%F %T')] $*"; }

# ---------------------------------------------------------------------------
# Dataset metadata: tslib_dir  csv_file  data_flag(dmmv/TimeVLM)  n_vars  period
ds_info() {
  case "$1" in
    ETTh1)       echo "ETT-small   ETTh1.csv       ETTh1  7   24"  ;;
    ETTh2)       echo "ETT-small   ETTh2.csv       ETTh2  7   24"  ;;
    ETTm1)       echo "ETT-small   ETTm1.csv       ETTm1  7   96"  ;;
    ETTm2)       echo "ETT-small   ETTm2.csv       ETTm2  7   96"  ;;
    Weather)     echo "weather     weather.csv     custom 21  144" ;;
    Electricity) echo "electricity electricity.csv custom 321 24"  ;;
    Traffic)     echo "traffic     traffic.csv     custom 862 24"  ;;
    *) echo "Unknown dataset $1" >&2; return 1 ;;
  esac
}

# ---------------------------------------------------------------------------
# dmmv: dmmv/scripts/DMMV-{A,S}/<dataset>.sh (already history_len=336 upstream).
# Only batch_size and period differ per dataset; everything else is identical in all scripts.
dmmv_cmd() {  # <DMMV_A|DMMV_S> <dataset> <pred_len>
  local model=$1 ds=$2 pl=$3 dir file flag nvars period
  read -r dir file flag nvars period <<< "$(ds_info "$ds")"
  local bs=64; [ "$flag" = "custom" ] && bs=8
  CMD_WD="$ROOT/dmmv"
  CMD=("$PY_DMMV" -u run.py
    --exp_info "${model}_${file%.csv}_${pl}_AdamW_lr0.01"
    --model "$model" --random_seed 2021 --is_training 1
    --optimizer AdamW --train_epochs 50 --patience 10
    --batch_size "$bs" --learning_rate 0.01 --devices_ids 0
    --root_path "./dataset/$dir" --data_path "$file" --data "$flag"
    --period "$period" --features M --c_in "$nvars"
    --history_len "$SEQ_LEN" --pred_len "$pl"
    --individual 1 --norm_const 0.4 --align_const 0.4
    --vm_arch mae_base --ft_type none
    --trained_MAE_ckpt ./checkpoints/mae_visualize_vit_base.pth)
}

# ---------------------------------------------------------------------------
# Time-VLM: ICML25-TimeVLM/scripts/TimeVLM_long_1.0p.sh (upstream seq_len=512).
# run_experiment args: data n_vars d_model use_mem_gate periodicity dropout
timevlm_hp() {
  case "$1_$2" in
    ETTh1_96)  echo "ETTh1 7 32 False 24 0.1";;    ETTh1_192) echo "ETTh1 7 32 False 24 0.1";;
    ETTh1_336) echo "ETTh1 7 64 True 24 0.1";;     ETTh1_720) echo "ETTh1 7 256 True 24 0.3";;
    ETTh2_96)  echo "ETTh2 7 64 False 24 0.2";;    ETTh2_192) echo "ETTh2 7 64 False 24 0.3";;
    ETTh2_336) echo "ETTh2 7 128 False 24 0.3";;   ETTh2_720) echo "ETTh2 7 32 False 24 0.3";;
    ETTm1_96)  echo "ETTm1 7 64 True 96 0.2";;     ETTm1_192) echo "ETTm1 7 32 True 96 0.2";;
    ETTm1_336) echo "ETTm1 7 128 True 96 0.3";;    ETTm1_720) echo "ETTm1 7 32 True 96 0.2";;
    ETTm2_96)  echo "ETTm2 7 32 True 96 0.2";;     ETTm2_192) echo "ETTm2 7 32 True 96 0.2";;
    ETTm2_336) echo "ETTm2 7 32 True 96 0.2";;     ETTm2_720) echo "ETTm2 7 32 True 96 0.2";;
    Electricity_96)  echo "custom 321 128 True 24 0.1";;  Electricity_192) echo "custom 321 128 True 24 0.1";;
    Electricity_336) echo "custom 321 256 True 24 0.1";;  Electricity_720) echo "custom 321 64 True 24 0.1";;
    Traffic_96)  echo "custom 862 128 True 24 0.1";;  Traffic_192) echo "custom 862 128 True 24 0.1";;
    Traffic_336) echo "custom 862 256 True 24 0.1";;  Traffic_720) echo "custom 862 512 True 24 0.1";;
    Weather_96)  echo "custom 21 64 True 144 0.1";;   Weather_192) echo "custom 21 64 True 144 0.1";;
    Weather_336) echo "custom 21 128 True 144 0.1";;  Weather_720) echo "custom 21 64 True 144 0.1";;
  esac
}
timevlm_cmd() {  # <dataset> <pred_len>
  local ds=$1 pl=$2 data nvars d_model mem_gate periodicity dropout
  read -r data nvars d_model mem_gate periodicity dropout <<< "$(timevlm_hp "$ds" "$pl")"
  CMD_WD="$ROOT/ICML25-TimeVLM"
  # upstream globals: vlm_type=clip image_size=56 norm_const=0.4 three_channel_image=True
  # finetune_vlm=False batch_size=32 num_workers=32 learning_rate=0.001 percent=1 train_epochs=15
  # (gpu=1 upstream = a device index; here the device is chosen through CUDA_VISIBLE_DEVICES)
  CMD=("$PY_TIMEVLM" -u run.py
    --task_name long_term_forecast --is_training 1
    --root_path ./dataset/ --data_path "${ds}.csv"
    --model_id "${ds}_${SEQ_LEN}_${pl}" --model TimeVLM --data "$data"
    --features M --seq_len "$SEQ_LEN" --label_len 48 --pred_len "$pl"
    --d_model "$d_model" --e_layers 2 --d_layers 1 --factor 3
    --enc_in "$nvars" --dec_in "$nvars" --c_out "$nvars"
    --des Exp --itr 1 --gpu 0 --use_amp --train_epochs 15
    --image_size 56 --norm_const 0.4 --periodicity "$periodicity"
    --three_channel_image True --finetune_vlm False
    --batch_size 32 --learning_rate 0.001 --num_workers 32
    --vlm_type clip --use_mem_gate "$mem_gate" --dropout "$dropout" --percent 1)
}

# ---------------------------------------------------------------------------
# Time-LLM: Time-LLM/scripts/TimeLLM_<ds>.sh (upstream seq_len=512, 8 GPUs, LLaMA-7B 32 layers).
# Each entry lists exactly the extra arguments of that upstream block (ECL/Traffic do not pass
# d_model/d_ff/e_layers..., so run_main.py defaults apply, as upstream).
# Traffic: upstream has no pred_len=720 block; its 4th block has label_len/pred_len swapped
# ("--label_len 720 --pred_len 96", every other block uses label_len 48). We run that 4th block
# as intended: label_len 48, pred_len 720 (batch_size 24, lr 0.01, 10 epochs).
timellm_hp() {
  local L="--llm_layers $LLM_LAYERS"
  case "$1_$2" in
    ETTh1_96)  echo "ETTh1 7 --d_model 32 --d_ff 128 --batch_size 24 --learning_rate 0.01 $L --train_epochs 100";;
    ETTh1_192) echo "ETTh1 7 --d_model 32 --d_ff 128 --batch_size 24 --learning_rate 0.02 $L --train_epochs 100";;
    ETTh1_336) echo "ETTh1 7 --d_model 32 --d_ff 128 --batch_size 24 --lradj COS --learning_rate 0.001 $L --train_epochs 100";;
    ETTh1_720) echo "ETTh1 7 --d_model 32 --d_ff 128 --batch_size 24 --learning_rate 0.01 $L --train_epochs 100";;
    ETTh2_96)  echo "ETTh2 7 --d_model 32 --d_ff 128 --batch_size 24 --learning_rate 0.01 $L --train_epochs 10";;
    ETTh2_192) echo "ETTh2 7 --d_model 32 --d_ff 128 --batch_size 24 --lradj TST --learning_rate 0.002 $L --train_epochs 10";;
    ETTh2_336) echo "ETTh2 7 --d_model 32 --d_ff 128 --batch_size 24 --lradj TST --learning_rate 0.005 $L --train_epochs 10";;
    ETTh2_720) echo "ETTh2 7 --d_model 16 --d_ff 128 --batch_size 24 --lradj TST --learning_rate 0.005 $L --train_epochs 20 --patience 10";;
    ETTm1_96)  echo "ETTm1 7 --d_model 32 --d_ff 128 --batch_size 24 --lradj TST --learning_rate 0.001 $L --train_epochs 100";;
    ETTm1_192|ETTm1_336|ETTm1_720)
               echo "ETTm1 7 --d_model 32 --d_ff 128 --batch_size 24 --lradj TST --patience 20 --learning_rate 0.001 $L --train_epochs 100";;
    ETTm2_96)  echo "ETTm2 7 --d_model 32 --d_ff 128 --batch_size 16 --learning_rate 0.01 $L --train_epochs 10";;
    ETTm2_192|ETTm2_336|ETTm2_720)
               echo "ETTm2 7 --d_model 32 --d_ff 128 --batch_size 24 --lradj TST --learning_rate 0.002 $L --train_epochs 10";;
    Weather_96|Weather_192)
               echo "Weather 21 --e_layers 2 --d_layers 1 --d_model 32 --d_ff 32 --batch_size 24 --learning_rate 0.01 $L --train_epochs 10";;
    Weather_336)
               echo "Weather 21 --e_layers 2 --d_layers 1 --d_model 32 --d_ff 128 --batch_size 24 --learning_rate 0.01 $L --train_epochs 10";;
    Weather_720)
               echo "Weather 21 --e_layers 2 --d_layers 1 --d_model 32 --d_ff 128 --batch_size 24 --learning_rate 0.01 $L --train_epochs 15";;
    Electricity_*)
               echo "ECL 321 --e_layers 2 --d_layers 1 --batch_size 24 --learning_rate 0.01 $L --train_epochs 10";;
    Traffic_336)
               echo "Traffic 862 --e_layers 2 --d_layers 1 --batch_size 1 --learning_rate 0.01 $L --train_epochs 10";;
    Traffic_*) echo "Traffic 862 --e_layers 2 --d_layers 1 --batch_size 24 --learning_rate 0.01 $L --train_epochs 10";;
  esac
}
timellm_cmd() {  # <dataset> <pred_len>
  local ds=$1 pl=$2 dir file flag nvars period data n extra
  read -r dir file flag nvars period <<< "$(ds_info "$ds")"
  read -r data n extra <<< "$(timellm_hp "$ds" "$pl")"
  local des=Exp                                      # upstream: 'Exp' for ETT, 'test' otherwise
  case "$ds" in Weather|Electricity|Traffic) des=test;; esac
  local launch=(launch --mixed_precision bf16 --num_processes "$TIMELLM_NUM_PROCESS"
                --main_process_port $((29500 + RANDOM % 1000)))
  [ "$TIMELLM_NUM_PROCESS" -gt 1 ] && launch=(launch --multi_gpu "${launch[@]:1}")
  CMD_WD="$ROOT/Time-LLM"
  # shellcheck disable=SC2206
  CMD=("$ACCEL_TIMELLM" "${launch[@]}" run_main.py
    --task_name long_term_forecast --is_training 1
    --root_path "./dataset/$dir/" --data_path "$file"
    --model_id "${data}_${SEQ_LEN}_${pl}" --model TimeLLM --data "$data"
    --features M --seq_len "$SEQ_LEN" --label_len 48 --pred_len "$pl"
    --factor 3 --enc_in "$n" --dec_in "$n" --c_out "$n" --des "$des" --itr 1
    $extra --llm_model "$TIMELLM_LLM" --llm_dim "$LLM_DIM"
    --model_comment "TimeLLM-${data}")
}

# ---------------------------------------------------------------------------
collect_metrics() {  # <model> <dataset> <pred_len> <log>  -> "mse mae" or ""
  local model=$1 ds=$2 pl=$3 logf=$4 file
  case "$model" in
    dmmv_A|dmmv_S)
      # dmmv logs test metrics only to TensorBoard -> recompute from the saved test arrays
      read -r _ file _ <<< "$(ds_info "$ds")"
      local res="$ROOT/dmmv/results/DMMV_${model#dmmv_}_${file%.csv}_${pl}_AdamW_lr0.01"
      [ -f "$res/pred.npy" ] && "$PY_DMMV" -c "
import numpy as np, sys
p = np.load(sys.argv[1] + '/pred.npy'); t = np.load(sys.argv[1] + '/true.npy')
print(f'{np.mean((p - t) ** 2):.4f} {np.mean(np.abs(p - t)):.4f}')" "$res" ;;
    timevlm)
      grep -oE "mse: ?[0-9.e+-]+, mae: ?[0-9.e+-]+" "$logf" | tail -1 \
        | sed -E 's/mse: ?([^,]+), mae: ?(.*)/\1 \2/' | awk '{printf "%.4f %.4f", $1, $2}' ;;
    timellm)
      # Time-LLM has no final test step: it prints test MSE/MAE every epoch and keeps the
      # checkpoint with the best vali loss -> report the test metrics of that epoch.
      grep -oE "Vali Loss: [0-9.]+ Test Loss: [0-9.]+ MAE Loss: [0-9.]+" "$logf" \
        | awk '{print $3, $6, $9}' | sort -g -k1,1 | head -1 | awk '{printf "%.4f %.4f", $2, $3}' ;;
  esac
}

run_one() {  # <model> <dataset> <pred_len>
  local model=$1 ds=$2 pl=$3
  case "$model" in
    dmmv_A)  dmmv_cmd DMMV_A "$ds" "$pl" ;;
    dmmv_S)  dmmv_cmd DMMV_S "$ds" "$pl" ;;
    timevlm) timevlm_cmd "$ds" "$pl" ;;
    timellm) timellm_cmd "$ds" "$pl" ;;
    *) echo "Unknown model $model" >&2; return 1 ;;
  esac
  local logf="$RUN_DIR/$model/${ds}_${SEQ_LEN}_${pl}.log"
  local pretty; pretty="$(printf '%q ' "${CMD[@]}")"
  if [ "$DRY_RUN" = "1" ]; then echo "(cd ${CMD_WD#$ROOT/} && $pretty)"; return 0; fi
  if [ "$RESUME" = "1" ] && awk -F'\t' -v m="$model" -v d="$ds" -v p="$pl" \
       '$1==m && $2==d && $3==p && $4=="OK" {f=1} END {exit !f}' "$STATUS"; then
    log "SKIP $model $ds $pl (already OK in status.tsv)"; return 0
  fi
  echo "[$model $ds $pl] cd ${CMD_WD#$ROOT/} && $pretty" >> "$CMDS"
  local start end rc t0=$SECONDS
  start=$(date '+%F %T')
  log "START $model $ds seq=$SEQ_LEN pred=$pl -> ${logf#$ROOT/}"
  {
    echo "################################################################"
    echo "# model=$model dataset=$ds seq_len=$SEQ_LEN pred_len=$pl"
    echo "# start=$start host=$(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    echo "# cwd=$CMD_WD"
    echo "# cmd=$pretty"
    echo "################################################################"
  } > "$logf"
  (cd "$CMD_WD" && "${CMD[@]}") >> "$logf" 2>&1
  rc=$?
  end=$(date '+%F %T')
  local secs=$((SECONDS - t0)) status=OK
  [ $rc -ne 0 ] && status=FAILED
  local metrics=""
  if [ $rc -eq 0 ]; then
    metrics="$(collect_metrics "$model" "$ds" "$pl" "$logf")"
    if [ -n "$metrics" ]; then
      read -r mse mae <<< "$metrics"
      printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$model" "$ds" "$SEQ_LEN" "$pl" "$mse" "$mae" >> "$SUMMARY"
    else
      status=NO_METRICS
    fi
  fi
  { echo "################################################################"
    echo "# end=$end exit_code=$rc seconds=$secs status=$status metrics(mse mae)=${metrics:-NA}"; } >> "$logf"
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$model" "$ds" "$pl" "$status" "$rc" "$secs" \
    "$start" "$end" "${logf#$RUN_DIR/}" >> "$STATUS"
  log "END   $model $ds pred=$pl status=$status rc=$rc ${secs}s mse/mae=${metrics:-NA}"
}

# ---------------------------------------------------------------------------
log "RUN_DIR=$RUN_DIR GPUS=$GPUS MODELS=[$MODELS] DATASETS=[$DATASETS] PRED_LENS=[$PRED_LENS]"
log "Time-LLM: llm=$TIMELLM_LLM llm_layers=$LLM_LAYERS num_process=$TIMELLM_NUM_PROCESS"
[ "$DRY_RUN" != "1" ] && [ "$TIMELLM_NUM_PROCESS" != "8" ] && [[ " $MODELS " == *" timellm "* ]] && \
  log "NOTE: Time-LLM authors used 8 processes x batch_size; with $TIMELLM_NUM_PROCESS the global batch differs"
for model in $MODELS; do
  for ds in $DATASETS; do
    for pl in $PRED_LENS; do
      run_one "$model" "$ds" "$pl"
    done
  done
done
if [ "$DRY_RUN" != "1" ]; then
  log "ALL DONE. status: $STATUS"
  log "summary: $SUMMARY"
  column -t -s $'\t' "$SUMMARY" 2>/dev/null || cat "$SUMMARY"
fi
