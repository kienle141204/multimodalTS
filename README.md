# multimodalTS: DMMV / Time-VLM / Time-LLM, seq_len = 336

Benchmark DMMV-A, DMMV-S, Time-VLM, Time-LLM trên ETTh1, ETTh2, ETTm1, ETTm2, Weather, Electricity, Traffic.
- seq_len = 336, pred_len ∈ {96, 192, 336, 720}, tổng cộng 112 lần chạy.
- Mọi siêu tham số giữ đúng script gốc của tác giả, **chỉ đổi seq_len thành 336**. Lệnh `scripts/verify_configs.sh` kiểm tra điều này cho từng tham số.

Code của 3 repo được copy nguyên vào đây, không sửa file code nào. File duy nhất bị đổi là `ICML25-TimeVLM/.gitignore`, để giữ lại `dataset/prompt_bank/`.

| Thư mục | Repo gốc | Commit |
|---|---|---|
| `dmmv/` | https://github.com/D2I-Group/dmmv | `cbccc8f` |
| `ICML25-TimeVLM/` | https://github.com/CityMind-Lab/ICML25-TimeVLM | `796e6ec` |
| `Time-LLM/` | https://github.com/KimMeen/Time-LLM | `b13e881` |

Không commit data, weight, venv hay log (xem `.gitignore`). Trên máy mới, các bước bên dưới sẽ tạo lại chúng.

## Chạy trên máy mới

```bash
git clone <repo của bạn> && cd multimodalTS

# 1. Môi trường uv: tạo 3 venv envs/{dmmv,timevlm,timellm} theo các lock-*.txt, kèm torch 2.11 cu128
bash envs/setup_envs.sh

# 2. Data + weight
DATA_DIR=/path/to/dataset bash scripts/prepare_data.sh   # data sẵn theo cấu trúc Time-Series-Library
# hoặc: bash scripts/prepare_data.sh                     # tự tải thuml/Time-Series-Library từ HF
#   tải thêm: MAE ViT-B (dmmv), CLIP ViT-B/32 (Time-VLM), LLaMA-7B (Time-LLM, ~13GB)

# 3. Chạy nền với nohup (có preflight; nếu thiếu gì thì không chạy)
bash scripts/launch_nohup.sh                        # 1 GPU (GPU 0)
GPUS=0,1,2,3,4,5,6,7 bash scripts/launch_nohup.sh   # 8 GPU: Time-LLM chạy y như bản gốc
```

Một số biến tuỳ chọn: `MODELS="dmmv_A dmmv_S timevlm timellm"`, `DATASETS="ETTh1 ..."`, `PRED_LENS="96 192 336 720"`.
- Chạy tiếp một lần chạy bị dừng: `RUN_DIR=logs/run_<timestamp> bash scripts/launch_nohup.sh` (bỏ qua các run đã `OK`).
- Chỉ in lệnh, không chạy: `DRY_RUN=1 bash scripts/run_all_seq336.sh`.

## Log và kết quả (`logs/run_<timestamp>/`)

| File | Nội dung |
|---|---|
| `main.log` | tiến độ: START/END, trạng thái, thời gian, mse/mae của từng run |
| `preflight.txt` | máy, GPU, driver, version package, commit repo, kết quả kiểm tra config |
| `<model>/<dataset>_336_<pred>.log` | toàn bộ stdout/stderr của run, có header (lệnh, thời gian bắt đầu) và footer (exit code, thời gian chạy) |
| `status.tsv` | model, dataset, pred_len, OK/FAILED/NO_METRICS, exit code, số giây |
| `summary.tsv` | model, dataset, seq_len, pred_len, **mse, mae** (tập test, data đã chuẩn hoá) |
| `commands.txt` | lệnh chính xác đã chạy |

Theo dõi: `tail -f logs/run_*/main.log`. Dừng: `kill -- -$(cat logs/run_<ts>/pid)`.

## Khác biệt so với bản gốc (không có khác biệt về siêu tham số)

- **torch 2.11.0+cu128** thay cho torch 2.2.2 mà các repo pin, vì bản cũ không chạy được trên GPU Blackwell (RTX 50xx/B200).
  - Thêm các package bị thiếu trong requirements gốc: `ptflops` (dmmv), `pytorch_wavelets` và `nltk` (Time-VLM).
  - Time-LLM dùng `deepspeed 0.19.0` (gốc pin 0.14.0, ra đời trước torch 2.11).
- **Time-LLM** gốc chạy 8 GPU × batch 24. Số process bằng số GPU trong `GPUS`, nên chạy ít hơn 8 GPU thì batch tổng nhỏ hơn bản gốc.
- **Time-LLM Traffic 720**: script gốc không có run này. Block thứ 4 bị đảo `--label_len 720 --pred_len 96`, nên được chạy đúng ý tác giả là label_len 48, pred_len 720.
- **Time-LLM** không có bước test cuối. Mỗi epoch nó in MSE/MAE trên tập test, và `summary.tsv` lấy kết quả của epoch có vali loss thấp nhất, tức checkpoint mà early stopping giữ lại.
- **dmmv** chỉ ghi metric vào TensorBoard, nên MSE/MAE được tính lại từ `dmmv/results/<exp>/pred.npy` và `true.npy`.
- `--gpu 1` của Time-VLM là chỉ số GPU. Ở đây GPU được chọn qua `CUDA_VISIBLE_DEVICES` (biến `GPUS`).
