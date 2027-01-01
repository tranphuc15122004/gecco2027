# Hướng dẫn triển khai LNDI Prob Phase trên server 4× B200 (đã sửa sau audit Codex Astra 6.3)

Tất cả **24 lỗi P0** và các nút thắt `P1`/`P2` chính đã được khắc phục trong bản này.

## 1. Upload 2 gói tách biệt (kèm mã kiểm tra SHA-256)

Từ thư mục `dist/` của repo trên máy nguồn, tải **cả 2 gói** lên thư mục đích trên server 4× B200 (ví dụ `/workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/`):
1. `dist/lndi_b200_offline_assets.tar.gz` (+ `.sha256`): `third_party/dino_wm` (bỏ `.git`), checkpoints `pusht`, `wall_single`, `point_maze`, `wall_single/{actions,states}.pth`, `dinov2_vits14` hub cache.
2. `dist/lndi_b200_source_bundle.tar.gz` (+ `.sha256`): toàn bộ `src/lndi_diag/`, `tests/test_lndi_diag.py`, `scripts/*lndi*`, và `docs/papers/paper2_lndi_diagnostic/`.

```bash
cd /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main
sha256sum -c lndi_b200_offline_assets.tar.gz.sha256
sha256sum -c lndi_b200_source_bundle.tar.gz.sha256
tar -xzf lndi_b200_offline_assets.tar.gz -C .
tar -xzf lndi_b200_source_bundle.tar.gz -C .
chmod +x scripts/setup_b200_lndi_env.sh scripts/pack_b200_lndi_*.sh scripts/run_b200_lndi_4gpu.sh
```

## 2. Setup môi trường riêng (KHÔNG đụng `diffu_venv`)

```bash
bash scripts/setup_b200_lndi_env.sh
# Nếu server 100% offline: truyền thêm WHEELHOUSE=/duong_dan/wheelhouse
```

Script tự động:
- Kiểm tra `JEPA_VENV != DIFFU_VENV`, tạo bridge read-only `.pth` kế thừa Blackwell `torch` từ `diffu_venv`.
- Cài đủ gói (bao gồm `accelerate`, `opencv-python-headless`, `scikit-image`, `matplotlib`, `psutil`).
- Chạy test GPU forward/backward trên **mọi card** trong `GPU_IDS` và chạy toàn bộ `pytest tests/test_lndi_diag.py`.

## 3. Chạy Step 0 + Benchmark 50 cặp (mặc định an toàn `STOP_AFTER=step1_bench`, `USE_MPS=0`)

```bash
tmux new -s lndi_4b200
cd /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main
GPU_IDS="0,1,2,3" USE_MPS=0 STOP_AFTER="step1_bench" bash scripts/run_b200_lndi_4gpu.sh
```

## 4. Quét concurrency tối ưu trên 4× B200 rồi mở toàn bộ Prob Phase

Sau khi kiểm tra `step0_report.json` (xem VRAM đo thực tế ở `B=32/64/130`, `H=5`, `8-restart Adam`) và `step1_bench50_{pusht,wall}.json`, chạy sweep khuyến nghị (`1, 2, 4` worker/GPU với `USE_MPS=0` và `USE_MPS=1` qua UUID) rồi mở toàn bộ chuỗi có cổng tự động dừng:

```bash
GPU_IDS="0,1,2,3" WORKERS_PER_GPU=4 USE_MPS=0 STOP_AFTER="step3" \
  bash scripts/run_b200_lndi_4gpu.sh
```

*(Ghi chú số liệu: tốc độ vật lý đo thực tế trên CPU local `teslaT4` — `Push-T` snapshot `3.89 ms/nhánh`, 6-block replay `9.99 ms/nhánh`; `Wall` snapshot `5.02 ms/nhánh`, replay `15.16 ms/nhánh`. Ước tính sơ bộ của Codex cho toàn bộ pipeline đã sửa trên 4× B200: ~12–36 giờ tổng cộng nếu cả Gate 1 và Gate 2 đều PASS; luôn chốt theo số đo `step1_bench50` thực tế.)*
