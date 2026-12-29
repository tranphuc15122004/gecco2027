# GECCO 2027 Research Workspace

Kho lưu trữ tài liệu nghiên cứu, đặc tả ý tưởng, kế hoạch thực nghiệm Go/No-Go và mã nguồn tái lập ẩn danh phục vụ bài báo **Full Paper** nộp **GECCO 2027** (Kraków, Poland, **12–16/07/2027**).

---

## Các mốc thời gian cứng (đã xác minh từ `sigevo.org`)

| Mốc | Ngày (2027) | Ghi chú |
|---|---|---|
| Mở cổng nộp bài | **11/01/2027** | Submission site opens |
| Hạn Abstract bắt buộc (Full Paper) | **18/01/2027** | Tối đa **200 từ**, không gia hạn (còn 22 ngày kể từ 27/12/2026) |
| Hạn Full Paper + Poster-Only | **25/01/2027** | **8 trang + tài liệu tham khảo**; nộp kèm **mã nguồn ẩn danh tái lập được** (chính sách 2027) |
| Thông báo kết quả | **19/03/2027** | Acceptance / Rejection notification |
| Camera-ready | **09/04/2027** | — |
| Đăng ký bắt buộc diễn giả | **10/05/2027** | — |
| Hội thảo GECCO 2027 | **12–16/07/2027** | Kraków, Poland |

> **Chính sách Liêm chính & Tái lập 2027:** GECCO 2027 kỳ vọng nộp kèm mã nguồn ẩn danh có thể chạy lại được và bắt buộc khai báo trung thực việc sử dụng AI hỗ trợ thiết kế/thực thi nghiên cứu (xem [AI_ASSISTANCE_LOG.md](docs/AI_ASSISTANCE_LOG.md)).

---

## Hạ tầng tính toán (Compute Fleet)

| Nút máy | Cấu hình chính | Độ chính xác gốc | Vai trò trong giai đoạn 27/12 – 25/01 |
|---|---|---|---|
| **Local Dev (`T4`)** | 1× NVIDIA Tesla T4 (15 GB VRAM), 20 CPU threads, 125 GB RAM | **FP16** (không có BF16 native) / 4-bit NF4 | Phát triển code, chạy Pilot **Idea B**, chạy vòng lặp CPU/EMO/Synthetic cho cả 4 hướng |
| **Workstation (`3090 + A4000`)** | RTX 3090 (24 GB VRAM) + RTX A4000 (16 GB VRAM) | **BF16 native** (cả hai GPU) | `3090`: chạy Pilot **Idea A** (`Qwen2.5-VL-3B/7B` BF16) & **Idea D** (`LLaDA-8B` BF16); `A4000`: chạy Pilot **Idea C** & đo latency đa phần cứng |
| **Server (`B200`)** | NVIDIA B200 (192 GB HBM3e) | **BF16 native** | Chạy toàn bộ **R6 Full Study (10 seeds)** + baseline RL/GRPO cho 1 đề tài chiến thắng sau cổng 31/12 |

> **Lưu ý triển khai trên server B200:** Code trên B200 được cập nhật qua archive `.zip` + `unzip -o` (không có thư mục `.git/`). Mọi script, runner và harness trong `src/` phải chịu được việc chạy ngoài Git repository (bọc `git rev-parse` bằng `stderr=subprocess.DEVNULL` và fallback an toàn).

---

## Mục lục tài liệu

### Tài liệu điều phối & đánh giá tổng thể
- [docs/00_RESEARCH_OVERVIEW_AND_DECISION_MATRIX.md](docs/00_RESEARCH_OVERVIEW_AND_DECISION_MATRIX.md) — Bối cảnh, kiểm toán phần cứng/HF cache, bảng so sánh 4 ý tưởng shortlist (A–D), hồ sơ các hướng đã loại (Graveyard Audit) và khung chấm điểm chốt đề tài ngày 31/12/2026.
- [docs/GO_NO_GO_EXPERIMENT_PLAN.md](docs/GO_NO_GO_EXPERIMENT_PLAN.md) — Kế hoạch thực nghiệm Go/No-Go đa máy (T4 + 3090 + A4000, dự phòng B200), 4 Experiment Cards (R0), thang kiểm chứng R0–R7, hợp đồng caching/reproducibility và lịch nước rút 27/12 → 25/01.
- [docs/AI_ASSISTANCE_LOG.md](docs/AI_ASSISTANCE_LOG.md) — Nhật ký sử dụng công cụ AI phục vụ khai báo minh bạch theo quy định GECCO 2027.
- [docs/Speed Run Gecco.pdf](docs/Speed%20Run%20Gecco.pdf) — Tài liệu trao đổi định hướng sơ bộ ban đầu.

### Đặc tả chi tiết 4 ý tưởng Shortlist
1. [docs/ideas/IDEA_A_CF_PARETO_VISION.md](docs/ideas/IDEA_A_CF_PARETO_VISION.md) — **`CF-ParetoVision`**: *Counterfactual World-Model Pareto Evolution for Active Embodied & Visual Perception* (`EML` / `GP` / `EMO`)
2. [docs/ideas/IDEA_B_CERT_REJECT_ME.md](docs/ideas/IDEA_B_CERT_REJECT_ME.md) — **`CertReject-ME`**: *Certified Early Rejection in MAP-Elites with Partially Observed Fitness and Behavior Descriptors* (`L4EC` / `EML`)
3. [docs/ideas/IDEA_C_BCS_ME.md](docs/ideas/IDEA_C_BCS_ME.md) — **`BCS-ME`**: *Bias-Calibrated Speculative MAP-Elites: Defeating Systematic VLM & World-Model Judge Hacking* (`EML` / `CS`)
4. [docs/ideas/IDEA_D_DLLM_EVO.md](docs/ideas/IDEA_D_DLLM_EVO.md) — **`dLLM-Evo`**: *Native Evolutionary Operators for Masked Diffusion Language Models (`MaskCross-dLLM` & `EvoTeam-dLLM`)* (`EML` / `GA` / `EMO`)

---

## Cấu trúc thư mục dự kiến

```text
gecco2027/
├── README.md
├── .gitignore
├── docs/
│   ├── 00_RESEARCH_OVERVIEW_AND_DECISION_MATRIX.md
│   ├── GO_NO_GO_EXPERIMENT_PLAN.md
│   ├── AI_ASSISTANCE_LOG.md
│   ├── Speed Run Gecco.pdf
│   └── ideas/
│       ├── IDEA_A_CF_PARETO_VISION.md
│       ├── IDEA_B_CERT_REJECT_ME.md
│       ├── IDEA_C_BCS_ME.md
│       └── IDEA_D_DLLM_EVO.md
├── src/
│   └── pilots/
│       ├── common/       # seeding, cache sqlite/jsonl, stats, git-safe metadata
│       ├── idea_a/       # CF-ParetoVision pilot
│       ├── idea_b/       # CertReject-ME pilot
│       ├── idea_c/       # BCS-ME pilot
│       └── idea_d/       # dLLM-Evo (D1 MaskCross + D2 EvoTeam) pilot
├── test/                 # unit tests (e.g., exact bound proofs, anti-leakage checks)
└── output/
    ├── pilots/           # summary.json, metrics, figures (small tracked outputs)
    ├── cache/            # git-ignored judge/VLM/dLLM evaluation caches
    └── checkpoints/      # git-ignored intermediate checkpoints
```
