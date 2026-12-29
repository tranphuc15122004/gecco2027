# GECCO 2027 (`MO-EvoTeam`) — B200 Plan-B (`FP16` / `BF16`) MPS Deployment

Gói này chạy trực tiếp từ bản giải nén GitHub `gecco2027-main.zip` (tại `/workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main`), **không cần `.git/`**, **không cần `pip install` bất kỳ gói nào vào `diffu_venv`** (đã đóng gói sẵn 50 đề GSM8K `dev` + 50 đề `confirmatory` tại `src/pilots/idea_d/data/gsm8k_splits.json`, trùng khớp bit-exact với máy T4).

## 1. Cập nhật code mới nhất từ GitHub (`.zip` + `unzip -o`)

```bash
cd /workspace/storage-shared/nlp/users/phuctd8/temp
wget -O gecco2027-main.zip https://github.com/tranphuc15122004/gecco2027/archive/refs/heads/main.zip
unzip -o gecco2027-main.zip
cd /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main
chmod +x scripts/run_b200_gecco_mps.sh
```

*(Nếu tải zip thủ công lên server, chỉ cần chạy `unzip -o /path/to/gecco2027-main.zip -d /workspace/storage-shared/nlp/users/phuctd8/temp`.)*

## 2. Kiểm tra GPU trống trước khi chạy

```bash
nvidia-smi --query-gpu=index,name,memory.used,memory.free,memory.total --format=csv
```

> **Lưu ý an toàn:** Script tự đọc VRAM trống của `GPU_ID` (mặc định `0`), dành riêng **`26 GiB`/worker + `16 GiB` headroom** để không bao giờ làm OOM các dịch vụ `textsum_book` đang chạy chung.

## 3. Khởi chạy trong `tmux` (100% offline từ `/workspace/storage-shared/nlp/users/phuctd8/models/`)

Script tự động nhận diện `LLaDA-8B-Instruct` và `Dream-v0-Instruct-7B` trong `MODELS_DIR` (mặc định `/workspace/storage-shared/nlp/users/phuctd8/models`), **không cần internet/proxy/HF token**.

```bash
tmux new -s gecco_b200
source <duong_dan>/diffu_venv/bin/activate
cd /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main
DTYPE=fp16 MAX_WORKERS=6 BATCH_SIZE=32 GPU_ID=0 bash scripts/run_b200_gecco_mps.sh
```

*(Tách màn hình: nhấn `Ctrl+B` rồi `D`; quay lại: `tmux attach -t gecco_b200`.)*

### Các bước script tự chạy
1. **Stage 0:** Kiểm tra `torch`, `CUDA`, `transformers`, offline GSM8K splits (`0%` overlap), và tự cap `MAX_WORKERS` theo VRAM trống.
2. **Stage 1 (Pre-Flight Safety Gate):**
   - Tải trước 2 model (`LLaDA-8B-Instruct`, `Dream-v0-Instruct-7B`) tuần tự để tránh race condition HF Hub.
   - Chạy `--r2-cal-only` ở `DTYPE=fp16` kiểm tra `nan_count == 0`, `default_extract_rate > 0`, peak VRAM.
   - Kiểm tra parity `bs=1` vs `bs=16`.
   - **Quan trọng:** Nếu `LLaDA-8B` hoặc `Dream-7B` sinh `NaN` ở `FP16` gốc (tràn ngưỡng `65504`), script **tự dừng an toàn ngay lập tức** trước khi chạy 12 job và báo lệnh chuyển sang `BF16` gốc (`DTYPE=bf16 bash scripts/run_b200_gecco_mps.sh`) — không bao giờ âm thầm đổi precision.
3. **Stage 2–3:** Bật **NVIDIA MPS** (tự fallback về multi-process GPU thường nếu container không cho phép) và chạy song song **12 job độc lập** (ưu tiên `gsm8k` chạy trước để cân bằng tải):
   - 6 job Dev `M=48` + `OSE-Tuned` / `ReMDM-K4` / `EB-Sampler-K4` (`N=50`/domain)
   - 6 job Untouched Confirmatory (`N=50`/domain, `0%` overlap, `bank_mode=extended48`)
4. **Stage 4:** Tự chạy `eval_mo_evoteam_v3` (`M=24`, `M=48`, `Confirmatory`, và **bảng đối chiếu `FP16 vs 4-bit NF4`** tự động dùng thư mục `output/paper_d2/banks/` có sẵn từ repo GitHub) rồi đóng gói kết quả gọn nhẹ (~5–10 MB) thành:
   `b200_fp16_results.tar.gz` (hoặc `b200_bf16_results.tar.gz`).

## 4. Theo dõi & lấy kết quả về máy local

```bash
cd /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main
# Theo dõi tiến độ tổng quan
tail -f output/paper_d2/logs_fp16/pipeline_fp16.log
# Theo dõi riêng 1 job
tail -f output/paper_d2/logs_fp16/job_llada_gsm8k_dev.log
```

Khi thấy dòng `[SUCCESS] Plan-B FP16 Complete!`, tải duy nhất file **`b200_fp16_results.tar.gz`** (~5–10 MB) về `/home/tuantb/gecco2027/output/paper_d2/` và giải nén để chốt hình, điền số vào `paper/main.tex` và chạy phản biện mù Round 2.

## Biến môi trường tùy chọn
| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `DTYPE` | `fp16` | `fp16` hoặc `bf16` |
| `VENV_PATH` | *(trống)* | Đường dẫn `diffu_venv` nếu chưa `source activate` |
| `GPU_ID` | `0` | Chỉ số GPU B200 muốn dùng |
| `MAX_WORKERS` | `4` | Số worker song song tối đa (khuyên dùng `6` trên B200 180 GB trống; tự cap theo VRAM trống) |
| `BATCH_SIZE` | `16` | Batch size mỗi worker (khuyên dùng `32` trên B200) |
| `USE_MPS` | `1` | `1` = dùng NVIDIA MPS; `0` = tắt MPS |
| `MPS_THREAD_PCT` | `100` | `100` = chia SM động & chạy hết công suất ở các job cuối |
| `MODELS_DIR` | `/workspace/storage-shared/nlp/users/phuctd8/models` | Thư mục chứa model local (`LLaDA-8B-Instruct`, `Dream-v0-Instruct-7B`) |
| `LLADA_MODEL` / `DREAM_MODEL` | *(tự động)* | Ghi đè đường dẫn model cụ thể nếu cần |
| `CONF_BANK_MODE` | `extended48` | `extended48` (hoặc `factorial24` nếu muốn nhanh hơn ~2× phần confirmatory) |
| `EVAL_WORKERS` | `8` | Số CPU core cho `eval_mo_evoteam_v3` |
