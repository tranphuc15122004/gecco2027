# Hướng dẫn triển khai song song trên B200 (`Twin-QD` + `Alibi-GP`)

Gói này chạy trực tiếp từ bản giải nén GitHub `gecco2027-main.zip` (tại `/workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main`), **không cần `.git/`**.

- **Track 1 (`Alibi-GP` Gate 1 `k=3,6` unquantized FP16):** dùng thẳng `diffu_venv` có sẵn, **0 `pip install`**, **100% offline** từ `/workspace/storage-shared/nlp/users/phuctd8/models/` và splits đã đóng gói sẵn trong `src/alibi_gp/data/splits/`.
- **Track 2 (`Twin-QD` `Push-T` `pilot_v3` 5 worker song song):** tạo venv riêng `jepa_b200_venv` kế thừa `torch` từ `diffu_venv` (`--system-site-packages`), **không sửa `diffu_venv`**.

---

## Bước 1 — Tải code mới nhất về server B200 (`zip` + `unzip -o`)

```bash
cd /workspace/storage-shared/nlp/users/phuctd8/temp
wget -O gecco2027-main.zip https://github.com/tranphuc15122004/gecco2027/archive/refs/heads/main.zip
unzip -o gecco2027-main.zip
cd /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main
chmod +x scripts/run_b200_alibi_mech_mps.sh scripts/setup_b200_twin_qd_env.sh scripts/run_b200_twin_qd_mps.sh
```

Kiểm tra GPU trống trước khi chạy:
```bash
nvidia-smi --query-gpu=index,name,memory.used,memory.free,memory.total --format=csv
```

---

## Bước 2 — Track 1: Chạy `Alibi-GP` Mechanism Check (`k=3` & `k=6`, `LLaDA-8B` + `Dream-7B`, FP16 offline)

Chạy kiểm chứng dứt điểm cả giả thuyết `k=3+3` lẫn `k=6+6` + `countdown4` đã sửa (`answer_tail_len=0`), song song **6 worker/lượt** qua NVIDIA MPS (**~20–35 phút** trên 1× B200):

```bash
tmux new -s alibi_b200
source /workspace/storage-shared/nlp/users/phuctd8/temp/diffu_venv/bin/activate
cd /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main
DTYPE=fp16 MAX_WORKERS=6 BATCH_SIZE=32 N_PER_DOMAIN=25 K_LIST="3 6" GPU_ID=0 \
  bash scripts/run_b200_alibi_mech_mps.sh
```

*(Nếu chỉ muốn kiểm chứng nhanh `LLaDA` + `Dream` với `k=6`, truyền `K_LIST="6"`. Nếu FP16 có NaN, đổi `DTYPE=bf16`.)*

Kết quả tự đóng gói tại:
```text
/workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/b200_alibi_mech_results.tar.gz
```

---

## Bước 3 — Track 2: Cài môi trường riêng & chạy `Twin-QD` `Push-T` `pilot_v3` (5 worker song song)

> **Lưu ý:** Không chạy đồng thời Track 1 và Track 2 nếu Track 1 đang chiếm hết VRAM của `GPU 0` (`6 × ~24 GiB ≈ 144 GiB`). Nếu chạy nối tiếp trên cùng 1 GPU B200, chạy Track 2 ngay sau Track 1 (hoặc chạy `setup_b200_twin_qd_env.sh` trước trong lúc Track 1 chạy vì setup chủ yếu dùng CPU + mạng!).

### 3.1. Setup 1 lần duy nhất (`jepa_b200_venv`, không đụng `diffu_venv`)

- **Nếu server B200 không truy cập trực tiếp được GitHub/OSF (offline):**
  Upload file `dist/twin_qd_pusht_offline_assets.tar.gz` (~400 MB, gồm sẵn `third_party/dino_wm`, `pusht/model_latest.pth`, và `dinov2_vits14` hub cache) từ máy local lên `/workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/`, giải nén rồi chạy setup 100% offline:
  ```bash
  cd /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main
  tar -xzf twin_qd_pusht_offline_assets.tar.gz -C .
  bash scripts/setup_b200_twin_qd_env.sh
  ```
- **Nếu server có proxy ra mạng:** bật `HTTP_PROXY`/`HTTPS_PROXY` trước khi chạy `setup_b200_twin_qd_env.sh` (có thể truyền thêm `OUTPUTS_ZIP=/duong_dan/outputs.zip` nếu đã tải sẵn từ OSF `bmw48`).

### 3.2. Chạy song song 5 worker (`4` thuật toán discovery + `Set A` train/eval `R_twin`)

Chạy **~35–50 phút** (thay vì `~3.5–4h` tuần tự trên T4), **tuyệt đối khóa chặt `Set C`**:

```bash
tmux new -s twinqd_b200
cd /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main
JEPA_VENV=/workspace/storage-shared/nlp/users/phuctd8/temp/jepa_b200_venv \
INTERACTIONS=3200 SET_A_BUDGET=2000 N_ANCHORS=4 SETB_EPS=40 M_REP=20 N_P=4 GPU_ID=0 \
  bash scripts/run_b200_twin_qd_mps.sh
```

Kết quả tự đóng gói tại:
```text
/workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/b200_twin_qd_results.tar.gz
```

---

## Bước 4 — Tải kết quả về máy local

Chỉ cần tải 2 file nén nhẹ về `/home/tuantb/gecco2027/` rồi giải nén:
- `b200_alibi_mech_results.tar.gz`
- `b200_twin_qd_results.tar.gz`

```bash
tar -xzf b200_alibi_mech_results.tar.gz -C /home/tuantb/gecco2027/
tar -xzf b200_twin_qd_results.tar.gz -C /home/tuantb/gecco2027/
```

Sau đó báo lại để phân tích số liệu Go/No-Go dứt điểm và chốt hướng viết bài!
