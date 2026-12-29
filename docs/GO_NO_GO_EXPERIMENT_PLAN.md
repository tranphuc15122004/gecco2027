# Kế hoạch Thực nghiệm Go/No-Go & Lộ trình Nước rút GECCO 2027

**Ngày lập:** 27/12/2026 · **Cổng quyết định Go/No-Go:** **31/12/2026** · **Hạn Abstract:** **18/01/2027** · **Hạn Full Paper + Code:** **25/01/2027**  
**Phương pháp luận:** Áp dụng chặt chẽ quy chuẩn **Experiment Cards (`R0`)** và **Thang kiểm chứng theo tầng (`R0 → R7`)** — *các bước kiểm tra rẻ chặn trước các job GPU đắt; khóa trước metric chính & ngưỡng quyết định trước khi chạy bất kỳ thí nghiệm nào.*

---

## Phần 1. Kiến trúc Phân bổ Đa máy (27–31/12/2026 — Bake-Off Song song)

Tận dụng đồng thời **Local `T4`** và **Workstation `RTX 3090 + A4000`** để chạy xong toàn bộ **R1–R5 Pilot** cho cả 4 ý tưởng trong đúng **4 ngày (27–31/12/2026)**; giữ sạch **Server `B200`** cho **R6 Full Study (10 seeds)** của đề tài thắng cuộc từ 01/01/2027!

| Nút máy | Precision gốc | Phân công Pilot (R1–R5, 27–31/12) | Ước tính thời gian | Vai trò sau 31/12 (R6) |
|---|---|---|---|---|
| **Local `Tesla T4`** (15 GB, 20 CPU, 125 GB RAM) | FP16 / 4-bit NF4 *(không BF16)* | • **Idea B (`CertReject-ME`)**: R1–R5 đầy đủ (`Qwen2.5-VL-3B` FP16 + MiniGrid + CPU controller panel)<br>• Toàn bộ vòng lặp **CPU** (GP/EMO/Synthetic/Subset EA) cho **A, B, C, D2** | ~10–12h GPU T4 + ~3–4h CPU | Đo latency T4 đa phần cứng + chạy kiểm chứng tái lập độc lập |
| **Workstation `RTX 3090`** (24 GB) | **BF16 native** | • **Slot 1 (27–28/12):** **Idea A (`CF-ParetoVision`)** R1–R5 (`Qwen2.5-VL-3B` full BF16 trên 200 `PanoEnv` + 200 `HR-Bench 4K`, 4 hành động × độ sâu 2)<br>• **Slot 2 (28/12 đêm – 29/12):** trích xuất **Oracle cache `Qwen2.5-VL-7B` BF16** cho **Idea C (D2)**<br>• **Slot 3 (29–30/12):** **Idea D (`dLLM-Evo`)** R1–R5 (`LLaDA-8B-Instruct` full BF16 — D1 *Two-Parent Rescue* + D2 *Order-Team bank*) | • A: ~5–8h GPU<br>• C oracle: ~2h GPU<br>• D: ~6–8h GPU | Đo latency `3090` đa phần cứng + chạy song song nhánh phụ/transfer |
| **Workstation `RTX A4000`** (16 GB) | **BF16 native** *(nhỏ hơn 7B weights 15.45 GiB!)* | • **Idea C (`BCS-ME`)**: R1–R3 Synthetic (CPU) + R4–R5 Real VLM (`Qwen2.5-VL-3B` BF16 draft, ghép với oracle `7B` BF16 cache trích xuất từ 3090) | ~6–10h GPU A4000 + ~2h CPU | Đo latency `A4000` đa phần cứng (đặc biệt cho Idea A/B) |
| **Server `B200`** (192 GB HBM3e) | **BF16 native** | *Không bắt buộc cho Pilot* — chỉ dùng (<1h) để đẩy nhanh trích xuất cache A/C/D nếu workstation bận | 0–1h (tùy chọn) | **Chạy trọn R6 Full Study (10 seeds BF16 + RL/GRPO baseline / cross-model transfer)** từ 01/01 → 10/01 |

> **Lưu ý triển khai trên Server B200:** Code được đồng bộ qua `.zip` + `unzip -o` (không có `.git/`). Mọi script dùng chung trong `src/pilots/common/` phải bọc `git rev-parse` bằng `stderr=subprocess.DEVNULL` và fallback về `"unknown"`.

---

## Phần 2. Bốn Experiment Cards Chính thức (`R0` — Khóa trước khi chạy)

> **Quy tắc bất biến:** Không sửa `Primary metric` hoặc `Success criterion` sau khi đã xem kết quả R5. Mọi biến thể thêm thắt chỉ được ghi vào mục `Exploratory-only`.

### Card A — [`CF-ParetoVision`](ideas/IDEA_A_CF_PARETO_VISION.md) *(RTX 3090 BF16 + CPU)*

```text
Question:         Trên active embodied/high-res visual perception, Shared-Tree Population
                  Allocation + Counterfactual WM + STGP có vượt trội tĩnh/Vanilla NSGA-II
                  ở cùng ngân sách truy vấn VLM thật không?
Hypothesis:       (H1) Bằng chứng nằm ngoài khung hình đầu tạo Oracle 2-step headroom lớn.
                  (H2) WM dự đoán phân phối bước kế giúp STGP thắng chính sách thu nhận tĩnh.
                  (H3) Chia sẻ cây quan sát cấp quần thể giảm mạnh truy vấn trùng so với NSGA-II.
Baseline:         (1) Static fixed-order acquisition (matched cost)
                  (2) Vanilla NSGA-II (independent policy eval, no shared tree)
                  (3) Model-Free STGP (loại bỏ Counterfactual WM terminals)
                  (4) Thumbnail-only / Full-scan / Greedy entropy heuristic
Variant:          STGP + Counterfactual Belief-Transition WM Ensemble (E=5) + Shared
                  Counterfactual Observation Tree Allocation (chỉ reveal cache khi được chọn)
Primary metric:   Normalized Hypervolume (HV) trên (Acc, -Tokens, -Latency) ở cùng ngân sách
                  truy vấn VLM thật + Adaptive-vs-Static Accuracy gap (matched token cost)
Success (4 cổng): (G1) Oracle 2-step headroom >= +10 pp so với Thumbnail trên PanoEnv & HR-Bench
                  (G2) Adaptive policy thắng Static matched-cost >= +3 pp
                  (G3) Shared-Tree Allocation đạt HV cao hơn Vanilla NSGA-II >= 15% (cùng budget)
                  (G4) Bỏ Counterfactual WM làm sụt HV rõ rệt (>= 5% hoặc ngoài noise 3 seeds)
Guardrails:       Live replay sai số so với cache == 0 (Markovian prompt/image check);
                  tuyệt đối không NaN trên BF16; latency thực tế <= 3 s/call trên 3090
Data / split:     200 PanoEnv (scene-disjoint) + 200 HR-Bench 4K (120 train / 40 val / 40 test)
                  4 hành động × độ sâu 2 (17 trạng thái/câu × 400 = 6.800 states; riêng lẻ
                  mỗi domain 3.400 states). Leakage check: chia theo scene_id/image_id;
                  test split khóa cứng, chỉ chấm 1 lần cuối; nút chưa reveal bị che kín.
Seeds:            3 paired seeds (R5 Pilot) -> 10 paired seeds (R6 Full)
Budget:           5–8h RTX 3090 BF16 (tạo cache 1 lần) + ~2h CPU (3 seeds × 5 baselines)
Start rung:       R1 (schema & Markovian cache verification)
Exploratory-only: Cross-VLM transfer 3B->7B, HR-Bench 8K, so sánh GRPO/RL (để dành R6 B200)
```

---

### Card B — [`CertReject-ME`](ideas/IDEA_B_CERT_REJECT_ME.md) *(Local Tesla T4 FP16 + CPU)*

```text
Question:         Cận trên khớp nối chặt fitness-descriptor U_c(x) có cắt giảm đáng kể số
                  lượt gọi VLM thật so với Scalar Upper-Bound Racing mạnh nhất (cùng thứ tự
                  đánh giá) mà vẫn bảo toàn 100% quỹ đạo archive MAP-Elites không?
Hypothesis:       Do các ô hành vi khác nhau có trần lỗi toán học khác nhau, U_c(x) bác bỏ
                  nhiều ứng viên mà cận vô hướng toàn cục bị kẹt, và hoàn toàn miễn nhiễm
                  với surrogate bị thiên lệch đối kháng.
Baseline:         (1) Exhaustive MAP-Elites (tham chiếu chính xác)
                  (2) Scalar Upper-Bound Racing over reachable cells (ĐỐI THỦ CHÍNH — cùng order)
                  (3) Joint Certificate + Random order / Adversarial biased order
Variant:          Joint Cell-Conditioned Certificate U_c(x) + Lightweight Ordering Surrogate
                  + Dynamic Candidate Batching (GPU batch=8)
Primary metric:   % lượt gọi VLM tiết kiệm so với Scalar Upper-Bound Racing (cùng thứ tự)
                  + Exact Archive Equality Rate sau mỗi lần chèn
Success (4 cổng): (G1) Exact Archive Equality == 100.0% (0 mismatch trên unit test + pilot)
                  (G2) Tiết kiệm THÊM >= 15% (tối thiểu cứng >= 10%) so với Scalar Racing mạnh
                  (G3) Qwen2.5-VL-3B không sụp đổ hằng số (clean acc > 55%, pos-rate trong [0.15, 0.85])
                  (G4) Lợi ích wall-clock thật vẫn dương rõ rệt (>= 15%) sau dynamic batching
Guardrails:       Zero NaN trên FP16 T4; mọi phép biến đổi trình bày phải bảo toàn ngữ nghĩa
                  (kiểm tra thủ công >= 20 ảnh mẫu); bias immunity (adversarial order vẫn 100% exact)
Data / split:     (a) MiniGrid DoorKey + LavaGap (K=32, 16/nhóm cân bằng 8+/8-, 4x4 grid, 512 cands)
                  (b) Synthetic Correlated Judge (CPU, quét 4x4/6x6/8x8, K=16/32/64)
                  (c) Miền CPU độc lập (binary classifier / finite-panel controller)
                  Leakage check: ordering surrogate chỉ fit từ cặp (genome, verdict) ĐÃ reveal.
Seeds:            3 paired seeds (R5 Pilot) -> 10 paired seeds (R6 Full)
Budget:           ~10–12h Tesla T4 FP16 (hoặc rút còn ~3h nếu san sẻ sang 3090) + <1h CPU
Start rung:       R1 (chứng minh + unit test vét cạn cận U_c trên >= 100k ca nhị phân)
Exploratory-only: Cross-judge sang Qwen2.5-VL-7B & KeyCorridor+MultiRoom đầy đủ (để dành R6)
```

---

### Card C — [`BCS-ME`](ideas/IDEA_C_BCS_ME.md) *(RTX A4000 + Oracle 7B BF16 từ 3090 + CPU)*

```text
Question:         Trong MAP-Elites đa độ trung thực với judge bị sai lệch tất định có cấu trúc,
                  mô hình hóa PHẦN DƯ BIAS b_hat(x) = f_tilde(x) - f(x) kết hợp Interleaved
                  Speculative Verification có đánh bại Multi-Fidelity GP (trên fitness) và
                  Extract-QD-style resampling ở cùng ngân sách oracle không?
Hypothesis:       Resampling không giảm được per-cell winner's curse (Prop. 1), còn bias residual
                  thường mượt hơn fitness nên BCS-ME đẩy mạnh Verified QD-Score và ép giảm IER.
Baseline:         (1) Judge-Only & Oracle-Only MAP-Elites (cùng ngân sách oracle)
                  (2) Resampling / Extract-QD-style (kiểm chứng thực nghiệm Prop. 1)
                  (3) Multi-Fidelity GP / Co-Kriging over FITNESS (ĐỐI THỦ CHÍNH)
                  (4) Random Interleaved & Clustered End-of-Run Verification
Variant:          BCS-ME: Residual Bias GP + Bias-Corrected LCB + Interleaved Speculative
                  Illusion-Triggered Verification
Primary metric:   Verified QD-Score & Illusory Elite Rate (IER) tại ngân sách oracle 15%–20%
Success (4 cổng): (G1) D1 Synthetic xác nhận Prop. 1 (IER của Resampling tăng đơn điệu theo K)
                  (G2) D2 Real VLM (3B draft vs 7B BF16 oracle) tồn tại bias tự nhiên rõ (r_fp/fn)
                  (G3) BCS-ME nâng Verified QD-Score >= +10% (hoặc giảm IER >= 10 pp tuyệt đối)
                       so với CẢ Resampling lẫn Multi-Fidelity GP over fitness
                  (G4) Báo cáo trung thực điểm gãy khi bias nhiễu trắng không mượt (D1 failure case)
Guardrails:       Không tự tiêm bias nhân tạo trên D2; không rò rỉ nhãn oracle của điểm chưa chọn
                  vào mô hình GP; oracle 7B phải chạy BF16 sạch trên 3090/B200 (không 4-bit)
Data / split:     D1 Synthetic (CPU) + D2 Visual Scenario / MiniGrid (3B FP16/BF16 draft vs
                  7B BF16 multi-frame oracle, ~500–800 ứng viên được cache cho R5)
Seeds:            3 paired seeds (R5 Pilot) -> 10 paired seeds (R6 Full)
Budget:           ~6–10h RTX A4000 + ~2h RTX 3090 (oracle 7B BF16 cache) + ~2h CPU
Start rung:       R1 (D1 Synthetic Prop. 1 & 2 verification trên CPU trong 30 phút)
Exploratory-only: D3 cross-judge (World Model vs multi-episode RL rollout) để dành R6
```

---

### Card D — [`dLLM-Evo`: `MaskCross-dLLM` (D1) & `EvoTeam-dLLM` (D2)](ideas/IDEA_D_DLLM_EVO.md) *(RTX 3090 BF16 + CPU)*

```text
Question:         (D1) Phép lai 2 cha mẹ bằng partial-remasking & k bước khử nhiễu hai chiều có
                  cứu được 2 cha mẹ sai (Two-Parent Rescue) vượt đột biến 1 cha mẹ & OSE cùng NFE?
                  (D2) Đội hình K=4 thứ tự unmasking bù trừ tiến hóa trên CPU có đạt Pass@K /
                  Majority Vote tiệm cận 8–16 quỹ đạo i.i.d. OSE trên tập test mới không?
Hypothesis:       (D1) Các bài toán cấu trúc vị trí (Sudoku/Countdown) giữ được building blocks
                  từ cả cha lẫn mẹ, giúp tỷ lệ Rescue cao hơn mutation cùng mask ratio & cùng k.
                  (D2) Subset EA giảm tương quan lỗi cặp giữa các thứ tự unmasking mà vẫn bảo
                  toàn phân bố biên đồng nhất.
Baseline:         (D1) Matched-NFE Best-of-N / OSE + Single-Parent Remasking Mutation (cùng
                  mask ratio & cùng k) + Random Span Masking
                  (D2) Random K-subset (i.i.d. OSE) + Antithetic Order + Greedy Diversity (DPP)
Variant:          (D1) MaskCross-dLLM (consensus + confidence-guided partial remasking, k=8,16)
                  (D2) EvoTeam-dLLM (marginal-preserving subset evolution trên M=32..64 orders)
Primary metric:   (D1) Two-Parent Rescue Rate & Dual-Parent Building-Block Inheritance
                  (D2) Held-out Pass@4 / Majority-Vote Accuracy (và tỷ lệ "effective independent N")
Success gates:    D1 PASS nếu: Rescue Rate của MaskCross vượt CẢ Single-Parent Mutation lẫn
                    matched-NFE OSE >= +5 pp trên >= 2/3 benchmark cấu trúc, VÀ Dual-Parent
                    Inheritance > 30% trên ca cứu thành công (chứng minh không chỉ là mutation).
                  D2 PASS nếu: K=4 EvoTeam trên test mới (seed nhiễu mới) đạt ít nhất tương
                    đương K=8 i.i.d. OSE (hoặc thắng K=4 i.i.d. >= +5 pp) qua 3 seeds.
                  (Chốt D1 nếu D1 PASS; nếu chỉ D2 PASS thì chốt D2 làm hướng chính.)
Guardrails:       Bắt buộc chạy FULL NATIVE BF16 trên RTX 3090 (KHÔNG dùng số liệu 4-bit T4 để
                  chốt Go/No-Go); không NaN; GSM8K dùng selection verifier-free
Data / split:     4x4 Sudoku (100 puzzles), Countdown/24-Game (100 puzzles), GSM8K-50 (đã cache)
                  Leakage check (D2): chia 50/50 train/test puzzles + kiểm tra bộ order bank độc lập
Seeds:            3 seeds (R5 Pilot) -> 10 seeds (R6 Full, gồm cả Dream-v0-Instruct-7B BF16)
Budget:           ~6–8h RTX 3090 BF16 (~4h D1 + ~3–4h D2 order bank) + <1h CPU
Start rung:       R1 (kiểm chứng LLaDA-8B BF16 load & verifier tự động cho Sudoku/Countdown)
Exploratory-only: 6x6 Sudoku, Grid Path, Dream-7B cross-model transfer, MAP-Elites (để dành R6)
```

---

## Phần 3. Thang Kiểm chứng Theo Tầng (`R0 → R5`) & Cổng Dừng (Stop Gates)

> **Quy tắc STOP bắt buộc:** *Không bao giờ chạy rung sau nếu proof artifact của rung trước chưa xanh.* Phát hiện lỗi ở `R2` tốn 2 phút; phát hiện lỗi ở `R5` tốn 10 giờ GPU!

| Rung | Mục tiêu kiểm tra | Proof Artifact bắt buộc (để mở khóa rung kế) | Chi phí |
|---|---|---|---|
| **R0** | Hoàn thiện Experiment Card (Metric chính khóa cứng, ngưỡng Go/No-Go rõ) | **Đã xong** — 4 Cards ở Phần 2 tài liệu này | 0 |
| **R1** | Code import sạch, parse config YAML/CLI, cố định RNG seed, git-safe metadata, unit test hàm lõi | `pytest` xanh 100% (đặc biệt: test cận $U_c$ vét cạn cho B; verifier Sudoku/Countdown cho D; scene-split anti-leakage cho A; synthetic Prop.1 cho C) | Phút (CPU) |
| **R2** | 1-batch forward trên GPU thật (đúng dtype `FP16`/`BF16`, VRAM, không NaN/Inf, latency đo thật, output phân bố hợp lý) | Log `r2_sanity.json` có: `device`, `dtype`, `peak_vram_gib`, `ms_per_eval`, `nan_count == 0`, kiểm tra không sụp đổ hằng số | 2–5 phút/idea |
| **R3** | Sanity trên tập siêu nhỏ (10–20 mẫu): kiểm chứng logic end-to-end không bug ẩn (e.g., cache hit/miss, archive không rò rỉ dữ liệu chưa reveal) | `r3_tiny.json` xanh: (A) live replay khớp cache; (B) exact archive match = 100% trên 20 ứng viên; (C) GP fit giảm residual error trên tập nhỏ; (D) `MaskCross` chạy ra cú pháp hợp lệ + `k` repair nhanh hơn full gen | 5–15 phút/idea |
| **R4** | Smoke run qua **đúng launcher thật** (có checkpoint, ghi cache, resume sau khi kill giữa chừng) trên ngân sách mini (1 seed, 20–30 câu/ứng viên) | Launcher thoát mã `0`, sinh `cache` + `summary.json`, test `resume` chạy lại đúng phần còn thiếu | 15–30 phút/idea |
| **R5** | **Go/No-Go Pilot (3 seeds)** so trực diện với đối thủ mạnh nhất trên cấu hình ở Phần 2 | `output/pilots/idea_<x>/summary.json` + bảng so sánh điền vào Decision Memo 31/12 | 5–12h/idea (chạy song song 3 GPU) |
| **R6** | **Full Study (10 seeds)** trên đề tài chiến thắng (**Server B200** + đo đa phần cứng `3090/A4000/T4`) + toàn bộ ablations + transfer | Đủ 10/10 seeds sạch, kiểm định Wilcoxon/Mann-Whitney U + Holm, hình vector 300 DPI | 1–6 ngày (01–10/01) |
| **R7** | Result Review & Hoàn thiện bản thảo 8 trang ACM + gói mã nguồn ẩn danh | Bản thảo đã rà 100% citation + test chạy lại sạch repo ẩn danh | 11–25/01 |

---

## Phần 4. Hợp đồng Kỹ thuật, Caching & Tái lập Ẩn danh (Standard Contract)

Để cả 4 pilot dùng chung hạ tầng, dễ so sánh và **sẵn sàng nộp mã nguồn ẩn danh GECCO 2027**:

1. **Cấu trúc module:** `src/pilots/common/` chứa:
   - `repro.py`: `set_all_seeds(seed)`, `get_git_sha()` *(bọc `stderr=subprocess.DEVNULL`, fallback `"nogit"` cho server B200)*, `collect_env_info()` (GPU, CUDA, torch, transformers, precision).
   - `cache.py`: `EvalCache` (SQLite hoặc JSONL append-only, khóa bằng SHA-256 của `(model_id, precision, prompt_hash, input_hash, decode_cfg)`) hỗ trợ **chế độ Strict Reveal (`reveal_key`)** — đảm bảo thuật toán tìm kiếm **không bao giờ đọc được mục cache chưa được phép trả tiền mở!**
   - `stats.py`: Wilson 95% score CI, paired bootstrap CI, Wilcoxon signed-rank, Mann-Whitney U, Holm-Bonferroni correction.
   - `timing.py`: CUDA synchronized wall-clock timer (warmup tách riêng).
2. **Định dạng đầu ra thống nhất (`output/pilots/idea_<x>/summary.json`):**
   - `idea_id`, `highest_green_rung` (`R0..R5`), `hardware`, `dtype`, `seeds`, `wall_clock_hours`, `primary_metrics` (mean, std, CI95), `baseline_metrics`, `gate_results` (`G1..G4`: `PASS`/`FAIL` + giá trị đo), `failure_notes`, `recommendation`.
3. **Sẵn sàng ẩn danh từ Ngày 1:** Không hardcode username/đường dẫn tuyệt đối (`/home/tuantb/...`) trong logic lõi — luôn dùng biến môi trường hoặc tham số CLI (`--hf-cache`, `--data-dir`, `--out-dir`).

---

## Phần 5. Lịch Tác chiến Chi tiết (27/12/2026 → 25/01/2027)

| Giai đoạn | Ngày | Mốc chính |
|---|---|---|
| **1. Dựng hạ tầng & R1–R3** | **27–28/12** | Tạo `src/pilots/common/`, cài thư viện còn thiếu (`minigrid`, `pymoo`/`cma` nếu cần trong env riêng), qua **R1–R3** cho cả 4 ý tưởng; khởi chạy **B** trên T4 & **A** trên RTX 3090 |
| **2. Chạy R4–R5 song song** | **28–30/12** | • T4: hoàn tất **B (R5)**<br>• RTX 3090: hoàn tất **A (R5)** → trích oracle `7B` BF16 cho **C** → chạy **D1+D2 (R5)**<br>• RTX A4000: hoàn tất **C (R5)** |
| **3. CỔNG GO/NO-GO** | **31/12** | Điền Decision Memo (mẫu ở Phần 6), chấm theo thang 100 điểm ở [00_RESEARCH_OVERVIEW_AND_DECISION_MATRIX.md](00_RESEARCH_OVERVIEW_AND_DECISION_MATRIX.md), **chốt DUY NHẤT 1 đề tài (hoặc nhánh)** |
| **4. R6 Full Study (B200)** | **01–07/01** | Đóng gói `.zip` + `unzip -o` lên **B200**; chạy đủ **10 seeds** + baseline mạnh nhất (gồm GRPO/7B/Dream-7B transfer tùy đề tài thắng); song song đo latency đa phần cứng trên `3090/A4000/T4` |
| **5. Ablations & Figures** | **08–12/01** | Chạy trọn bộ ablation, kiểm định thống kê (Holm correction), kiểm tra failure cases, xuất toàn bộ biểu đồ vector 300 DPI |
| **6. Khóa số liệu & Abstract** | **13–18/01** | Tạo entry bài nộp (mở **11/01**); hoàn thiện bản nháp khung 8 trang & **nộp Abstract ≤ 200 từ trước 18/01/2027** (hạn cứng!) |
| **7. Viết bài & Tái lập ẩn danh** | **19–25/01** | Hoàn tất **8 trang ACM**, kiểm tra thủ công 100% trích dẫn + mục AI disclosure, ẩn danh hóa repo + kèm verdict cache, chạy thử clean reproduction trên môi trường sạch, **nộp Full Paper + Code trước 25/01/2027** |

---

## Phần 6. Mẫu Biên bản Quyết định Ngày 31/12/2026 (Decision Memo Template)

*(Điền trực tiếp từ `output/pilots/idea_<x>/summary.json` sau khi R5 hoàn tất — không ước lượng bằng cảm tính.)*

| Idea | Rung cao nhất | Gates (G1–G4) | Primary Metric vs. Strongest Baseline (3 seeds) | Biên độ (40%) | EC Novelty (25%) | Synthesis/Story (20%) | R6/Repro (15%) | **Tổng /100** | Kết luận |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| **A (`CF-ParetoVision`)** | `[ ]` | `[ ] [ ] [ ] [ ]` | `HV: ... vs ... (+...%)` / `Adapt-Static: ... pp` | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[GO / KILL]` |
| **B (`CertReject-ME`)** | `[ ]` | `[ ] [ ] [ ] [ ]` | `Exact: ...%` / `vs Scalar Racing: -...% evals` | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[GO / KILL]` |
| **C (`BCS-ME`)** | `[ ]` | `[ ] [ ] [ ] [ ]` | `QD-Score: ... vs MF-GP ...` / `IER: ...%` | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[GO / KILL]` |
| **D1 (`MaskCross-dLLM`)** | `[ ]` | `[ ] [ ]` | `Rescue: ... vs Mut ...` / `Dual-Inh: ...%` | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[GO / KILL]` |
| **D2 (`EvoTeam-dLLM`)** | `[ ]` | `[ ] [ ]` | `Pass@4: ... vs OSE-8 ...` | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[GO / KILL]` |

- **Đề tài chiến thắng (đẩy lên B200 từ 01/01/2027):** `[CHƯA CHỐT]`
- **Track GECCO nộp:** `[EML / L4EC / GP / EMO]`
- **Rủi ro chính còn lại cần khóa trong R6:** `[...]`
- **Phê duyệt & ngày ký:** `[YYYY-MM-DD]`
