# Tổng quan Nghiên cứu & Ma trận Quyết định — GECCO 2027

**Ngày cập nhật:** 27/12/2026  
**Mục tiêu:** Chạy loạt thực nghiệm **Go/No-Go** (27–31/12/2026) trên **Tesla T4** và **RTX 3090 + A4000** cho 4 ý tưởng dẫn đầu (**A, B, C, D**), chọn ra **đúng 1 đề tài mạnh nhất** để chạy **R6 Full Study (10 seeds)** trên **server B200** và đạt **Clear Accept** tại **GECCO 2027**.

---

## 1. Bối cảnh, Ràng buộc Chính thức & Kiểm toán Tài nguyên

### 1.1. Mốc thời gian & Quy định GECCO 2027 (đã xác minh từ `sigevo.org`)

| Hạng mục | Quy định / Thời điểm | Ý nghĩa tác chiến |
|---|---|---|
| Mở cổng nộp bài | **11/01/2027** | Khởi tạo entry nộp bài sớm |
| **Abstract bắt buộc (Full Paper)** | **18/01/2027** (còn **22 ngày**) | Tối đa **200 từ**, **không gia hạn** — phải chốt số liệu chính trước 15/01 |
| **Full Paper (8 trang + refs)** | **25/01/2027** (còn **29 ngày**) | Định dạng ACM; bắt buộc kiểm tra 100% trích dẫn thủ công |
| **Mã nguồn ẩn danh tái lập** | **25/01/2027** (chính sách mới 2027) | GECCO kỳ vọng nộp kèm source code ẩn danh chạy lại được; nên kèm **verdict/evaluation cache** để reviewer tái lập trên CPU |
| **Poster-Only (cửa thoát dự phòng)** | **25/01/2027** | 4 trang gồm refs, không cần Abstract trước |
| Hội thảo | **12–16/07/2027** | Kraków, Poland |

**Phân biệt track bắt buộc (tránh desk reject / chuyển track sai):**
- **`EML` (Evolutionary Machine Learning):** Dùng tiến hóa (EC/EMO/QD/GP) để giải bài toán ML/AI (chính sách active vision, sửa lỗi judge, toán tử cho dLLM, v.v.).
- **`L4EC` (Learning for Evolutionary Computation):** Dùng ML/surrogate/LLM để cải thiện thuật toán tiến hóa (tăng tốc đánh giá MAP-Elites, surrogate-assisted EC, multi-fidelity EC).
- **`GP` (Genetic Programming) / `EMO` (Evolutionary Multiobjective Optimization) / `CS` (Complex Systems):** Dùng khi đóng góp lõi nhấn mạnh trực tiếp vào cấu trúc cây chương trình, mặt biên Pareto, hoặc động lực tiến hóa/hệ phức tạp.

> **Chính sách liêm chính:** Theo *Conference Integrity and Reproducibility: Guidance for Authors* của GECCO 2027, phải khai báo minh bạch việc dùng AI hỗ trợ thiết kế/thực thi nghiên cứu (xem [AI_ASSISTANCE_LOG.md](AI_ASSISTANCE_LOG.md)).

### 1.2. Đội hình Phần cứng (Compute Fleet) & Ràng buộc Precision

| Máy | GPU & RAM | Precision hỗ trợ | Lưu ý kỹ thuật sống còn |
|---|---|---|---|
| **Local Dev** | 1× **Tesla T4** (15 GB VRAM), 20 CPU threads, 125 GB RAM | **FP16** / 4-bit NF4 *(không có BF16 native, không FlashAttention-2)* | Kiểm tra NaN khi chạy FP16; dùng SDPA/eager attention; các model 7B–8B bắt buộc 4-bit NF4 mới vừa VRAM |
| **Workstation** | **RTX 3090** (24 GB VRAM) + **RTX A4000** (16 GB VRAM) | **BF16 native** trên cả 2 GPU | `Qwen2.5-VL-7B` nặng **15.45 GiB** trọng số thuần → **chạy full BF16 tốt trên RTX 3090**, nhưng **không vừa A4000 (16 GB)** khi cộng activations nếu không lượng tử hóa; `3090` chạy tốt cả `LLaDA-8B` / `Dream-7B` full BF16 |
| **Server** | **NVIDIA B200** (192 GB HBM3e) | **BF16 native** | Dành cho **R6 Full Study** của đề tài thắng cuộc; triển khai bằng `.zip` + `unzip -o` (không có `.git/`) |

### 1.3. Tài nguyên HF Cache đã xác minh trên máy Local T4

- **Ổ đĩa khả dụng:** `/home/tuantb` còn trống **752 GB** (tổng 2.3 TB, đang dùng 67%).
- **Thư viện Python hiện có:** `torch 2.6.0+cu124`, `torchvision 0.21.0+cu124`, `transformers 4.57.6`, `bitsandbytes 0.49.2`, `accelerate 1.13.0`, `scipy 1.16.3`, `scikit-learn 1.8.0`, `optuna 4.6.0`, `einops 0.8.2`, `triton 3.2.0`. *(Chưa cài sẵn: `gymnasium`, `minigrid`, `jax`, `cma`, `pymoo`, `ribs`, `vllm`, `sglang`, `flash_attn`.)*
- **Model đã tải sẵn cục bộ (trọng số / dung lượng cache):**
  - **VLMs:** `Qwen2.5-VL-3B-Instruct` (**6.99 GiB** weights / 7.1 GB cache), `Qwen2.5-VL-7B-Instruct` (**15.45 GiB** weights / 16 GB cache), `Qwen2-VL-7B-Instruct`, `MSD-Qwen2VL-7B-Instruct` (1.5 GB).
  - **Masked Diffusion LLMs:** `GSAI-ML/LLaDA-8B-Instruct` (15 GB), `Dream-org/Dream-v0-Instruct-7B` (15 GB).
  - **LLMs/SLMs:** `Qwen3-4B` (7.6 GB), `Qwen3.5-4B`, `Qwen2.5-{0.5B,1.5B,3B,7B}-Instruct`, `Llama-3.2-1B-Instruct`, `Llama-3.1-8B-Instruct`, `opt-125m`, `vicuna-7b`, `vicuna-68m`.
- **Dataset đã tải sẵn cục bộ:** `openai/gsm8k`, `MathArena/aime_2025`, `yimingzhang/novelty-bench`, `akariasai/PopQA`, `lmms-lab/VideoDetailCaption`, `EdinburghNLP/xsum`, `abisee/cnn_dailymail`, `launch/gov_report`.

### 1.4. Số đo Microbenchmark thực tế trên đúng GPU Tesla T4 cục bộ (27/12/2026)

| Mô hình | Cấu hình | Peak VRAM | Tốc độ đo thực tế |
|---|---|---|---|
| `Qwen2.5-VL-3B-Instruct` | FP16 + SDPA, ảnh synthetic 224×224, forced binary logit (`logits_to_keep=1`, `use_cache=False`) | **7.22 GiB** | **9.72 img/s** (`batch=1`) · **13.55 img/s** (`batch=8`) |
| `LLaDA-8B-Instruct` | 4-bit NF4 (`bitsandbytes`, compute FP16, double quant), tải mất **11.0 s** | **6.63 GiB** | `L=128`: **3.4 seq-NFE/s** (`b=1`), **5.9** (`b=4`), **6.1** (`b=8`) · `L=256`: **2.3** (`b=1`), **3.0** (`b=4`), **3.2** (`b=8`) |

> **Lưu ý:** Thông lượng trên là đo nhanh với đầu vào synthetic để ước lượng ngân sách GPU. Tốc độ thật trên ảnh `PanoEnv` / `HR-Bench` / `MiniGrid` và độ chính xác của mô hình sẽ được kiểm chứng lại ngay ở rung **R2** trong [GO_NO_GO_EXPERIMENT_PLAN.md](GO_NO_GO_EXPERIMENT_PLAN.md).

---

## 2. Bảng tổng hợp 4 Ý tưởng Shortlist (A, B, C, D)

Bốn ý tưởng dưới đây được chọn sau vòng phản biện chéo giữa 3 góc nhìn độc lập (khảo sát trực tiếp + **GPT-6.3 Astra** + **Claude Opus 5.5**) vì **không bị scoop trực diện**, **có lõi thuật toán EC sâu sắc** và **kiểm chứng Go/No-Go được trong 4 ngày (27–31/12/2026)** trên T4 + 3090 + A4000.

| Mã | Tên đề tài | Trụ cột AI tổng hòa | Đóng góp EC lõi | Track GECCO | Rủi ro Scoop | Máy chạy Pilot | Ngân sách Pilot (R5) | Đánh giá Clear Accept (trước / sau khi đậu Pilot) |
|---|---|---|---|---|---|---|---|---|
| **[A](ideas/IDEA_A_CF_PARETO_VISION.md)** | **`CF-ParetoVision`** — *Counterfactual World-Model Pareto Evolution for Active Embodied & Visual Perception* | VLM đóng băng + Embodied 3D (`PanoEnv`) & High-Res (`HR-Bench`) + Counterfactual World Model + Agentic MDP + EMO/GP | **Strongly-Typed GP** + **Shared Counterfactual Observation Tree** (phân bổ truy vấn VLM cấp quần thể) + MAP-Elites side archive | `EML` *(chính)* / `GP` / `EMO` | **Thấp–Trung bình** *(phân biệt rõ với `2605.01345`, `2611.40816`, `2612.03306`, `2612.05322`)* | **RTX 3090** (BF16) + CPU T4 | ~5–8h GPU 3090 + ~2h CPU | 35–45% → **60–70%** nếu qua cả 4 cổng |
| **[B](ideas/IDEA_B_CERT_REJECT_ME.md)** | **`CertReject-ME`** — *Certified Early Rejection in MAP-Elites with Partially Observed Fitness & Behavior Descriptors* | Speculative Verification + VLM Judge Stress-Testing (`GridWM-Judge`) + QD Search + CPU Controller Panel | Cận trên **khớp nối chặt fitness–descriptor** $U_c(x)$ + 3 định lý (*Soundness, Archive Equivalence, Bias Immunity*) + batched speculative ordering | `L4EC` *(chính)* / `EML` | **Rất thấp** *(công thức chặt đã kiểm chứng trên 114.687 ca nhị phân)* | **Local T4** (FP16) + CPU | ~10–12h GPU T4 + <1h CPU | **50–65%** *(cao nhất về độ an toàn toán học)* |
| **[C](ideas/IDEA_C_BCS_ME.md)** | **`BCS-ME`** — *Bias-Calibrated Speculative MAP-Elites vs. Systematic VLM/WM Judge Hacking* | Multi-Fidelity VLM/WM Judges (`3B` draft vs `7B` BF16 oracle) + Systematic Bias Theory + Speculative QD | **Proposition 1** (Per-cell Winner's Curse $\Omega(\sigma_b\sqrt{2\ln K})$) + **Bias-Residual GP** $\hat{b}(x)$ + Interleaved Speculative Grounding | `EML` *(chính)* / `CS` | **Trung bình** *(phải thắng rõ `Multi-Fidelity GP / Co-Kriging`)* | **RTX A4000** + cache `7B` BF16 từ 3090 | ~6–10h GPU A4000 (+ ~2h 3090) + ~2h CPU | 40–50% → **55–65%** nếu thắng MF-GP |
| **[D](ideas/IDEA_D_DLLM_EVO.md)** | **`dLLM-Evo`** — *`MaskCross-dLLM` (D1) & `EvoTeam-dLLM` (D2)* | Masked Diffusion LLMs (`LLaDA-8B` & `Dream-7B`) + Test-Time Scaling + Native Genetic Operators | **D1:** Two-Parent Token Crossover qua partial remasking + repair · **D2:** Evolving marginal-preserving complementary unmasking teams | `EML` / `GA` (D1) · `EML` / `EMO` (D2) | **Rất thấp** *(khác hẳn `2608.00605` & `2602.22871`)* | **RTX 3090** (BF16) + CPU T4 | ~6–8h GPU 3090 + <1h CPU | D1: 30–40% (**60%+** nếu *Rescue* thắng!) · D2: **45–55%** |

### Nhận xét chiến lược nhanh giữa 4 hướng
- **Muốn câu chuyện "tổng hòa AI xu hướng" lớn nhất & tận dụng tối đa dàn B200 + 3090:** **Idea A (`CF-ParetoVision`)** đứng #1 nếu qua được cổng *Oracle headroom & Adaptive gain* trên `PanoEnv` + `HR-Bench`.
- **Muốn độ kín kẽ toán học & xác suất Clear Accept cao nhất, chạy gọn nhất:** **Idea B (`CertReject-ME`)** có 3 định lý chặt và không phụ thuộc việc VLM "giỏi hay yếu", miễn là chứng minh tiết kiệm đáng kể so với *Scalar Racing* mạnh.
- **Muốn bám sát trào lưu "Judge Hacking / Illusory Elites" & nối mạch GECCO 2026 Best Paper EML (`QDHUAC`):** **Idea C (`BCS-ME`)** cực hấp dẫn nếu cặp đa độ trung thực thật sự (`3B` draft vs. `7B` BF16 oracle) có bias có cấu trúc rõ rệt.
- **Muốn một toán tử EC gốc rễ độc đáo chưa từng tồn tại trên AR LLM:** **Idea D (`dLLM-Evo`)** có **D1 (`MaskCross-dLLM`)** là canh bạc trần Best Paper (rất dễ thử trong 1 buổi trên 3090) và **D2 (`EvoTeam-dLLM`)** là nhánh an toàn tốc độ cao ("4 trajectories = 16 trajectories").

---

## 3. Hồ sơ các Hướng đã Loại (Graveyard Audit)

Mục này lưu lại lý do định lượng & bằng chứng arXiv đến **27/12/2026** khiến các hướng khác trong [Speed Run Gecco.pdf](Speed%20Run%20Gecco.pdf) và vòng brainstorm bị loại, tránh mất thời gian quay lại đường cụt:

| Hướng bị loại | Lý do loại (bằng chứng đã kiểm chứng) | Đánh giá cũ |
|---|---|---|
| **Dir 1 — EMO cho Agent Harness / Context** | **Bị phủ rất dày (Extreme Scoop Risk):** `Harmony Harness` (`arXiv:2610.15150`, Google/CMU/DeepMind — MOEA/D cho agent harness), `MO-GEPA` (`arXiv:2612.41428`, 12/2026), `MO-CAPO` (`arXiv:2605.18869`), `ParetoSaddler` (`arXiv:2611.02079`), `HarnessWorld` (`arXiv:2612.15249`). Ghép 4 bài dễ bị xem là incremental engineering; tốn API lớn & khó tái lập ẩn danh 10 seeds. | 15–25% |
| **Dir 2B — Surrogate nâng cấp `COvolve`** | `COvolve` (`arXiv:2603.28386`, GECCO 2026 EML) thực tế **đã báo cáo seed thứ 2 ở Appendix D.3** (không thể chỉ trích chung chung là 1-seed); bài toán active payoff matrix / Nash sampling đã có nhiều tiền lệ (`arXiv:2310.16236`, `RWPS` 09/2026, `ASRO` 01/2026); khó chứng minh đồng thời cân bằng Nash, rollout efficiency và tổng quát hóa trong 22 ngày. | 25–40% |
| **Dir 3 — VLM Tree / EMO Model Merging** | Bị phủ bởi `EvoGM` (ICML 2026), `MergeVLA` (CVPR 2026), `CASS-Merging` (`arXiv:2609.34184`). Ma trận đánh giá đa model × đa benchmark × nhiều seed rất nặng và dễ bị soi là "áp CMA-ES/NSGA-II cho CV" thay vì đóng góp EC mới. | 10–20% |
| **Dir 4 — Bilevel LLM-EC & Thoát *Principle-Level Local Optima*** | **Bị đụng hàng trực tiếp ở phần giải pháp:** `LLaMEA-HPO` (`arXiv:2410.16309` của van Stein & Bäck — lõi cộng đồng GECCO), `TIDE` (`arXiv:2601.21239`), `QDEvo` (`arXiv:2607.11916`), và một audit decision-trace (`cie2026.science/abstract/54`). *Chỉ giữ làm phương án dự phòng khẩn cấp nếu thiết kế lại xoay quanh "Adaptive Behavioral Discrimination bất biến theo tham số".* | 35–45% |
| **N2 — VLM Speculative Decoding Policy (Trace Replay)** | **Scoop trực diện từ 3 bài tháng 10–12/2026:** `Uni-LaSpec` (`arXiv:2611.01617`), `SP²ec` (`arXiv:2610.18735`), `Throughput Oracle` (`arXiv:2612.18604`). Ngoài ra `MMFlash` (`arXiv:2611.18482`) đo trên tứ phân vị phụ thuộc ảnh nên cần chứng minh pruning giúp được nhóm token thị giác cao; thuật ngữ "exact replay" bị gãy khi pruning thay đổi token đề xuất. | 25–35% |
| **N3 — GP Write-Gating cho Test-Time Training** | Bài gốc `arXiv:2610.05076` dùng kiến trúc `TTT-E2E-125M` (khác hẳn `opt-125m` cache sẵn); rất dễ trượt về nghiệm tầm thường "không ghi gì" và tầm vóc hơi hẹp (workshop-flavored). | 35–45% |
| **S4 — 2D `DreamGAME` (WM + VLM + RL Co-Evo)** | **Lỗi cấu trúc khoa học ("keyword glue"):** Trên MiniGrid/Highway-Env, simulator vật lý CPU quá nhanh → World Model không tiết kiệm chi phí thật, VLM descriptor thừa vì đọc được trạng thái thật miễn phí. Vòng lặp 6 module rất dễ vỡ trong 22 ngày; chồng lấn với `GAME` (`arXiv:2505.06617`), `Q-DEG` (`arXiv:2610.14415`), `DreamTest` (`arXiv:2610.04494`), `DSAGE` (`arXiv:2206.04199`). | 10–15% |

> **Lưu ý chỉnh sửa trích dẫn quan trọng cho [Idea B](ideas/IDEA_B_CERT_REJECT_ME.md) và [Idea C](ideas/IDEA_C_BCS_ME.md):** Không mô tả sai `Extract-QD` (`arXiv:2502.06585`) hay `QDHUAC` (`arXiv:2604.20381`, GECCO 2026 Best Paper EML). `Extract-QD` là khung tổng quát cho QD bất định dựa trên tái đánh giá/trích xuất (khử nhiễu ngẫu nhiên trung bình không $\varepsilon$, nhưng không khử được sai lệch tất định phụ thuộc ứng viên $b(x)$); `QDHUAC` là phương pháp distributional actor-critic cho QD bền vững.

---

## 4. Khung chấm điểm & Luật chốt 1 Đề tài duy nhất (31/12/2026)

Sau khi cả 4 thí nghiệm Pilot R5 hoàn tất (dự kiến tối **30/12 – sáng 31/12/2026**), chấm từng ý tưởng **đạt đủ điều kiện Go** theo thang 100 điểm dựa hoàn toàn vào bằng chứng thực nghiệm:

| Tiêu chí | Trọng số | Cách chấm định lượng |
|---|---|---|
| **1. Biên độ vượt cổng Go/No-Go trên R5** | **40%** | 0 điểm nếu trượt bất kỳ cổng cứng nào; 20 nếu sát ngưỡng; 35–40 nếu vượt ngưỡng rõ rệt qua cả 3 seeds với khoảng tin cậy không chồng lấn |
| **2. Tính mới EC & Miễn nhiễm Scoop** | **25%** | Có định lý/toán tử/cơ chế EC độc đáo rõ ràng không? Đã đối chiếu baseline mạnh nhất (`Scalar Racing`, `MF-GP`, `Weighted-Sum GA`, `Single-Parent Mutation`) chưa? |
| **3. Sức hút Tổng hòa AI & Câu chuyện Bài báo** | **20%** | Mức độ gắn kết thực sự giữa các trụ cột (không "keyword glue"), tính nhớ lâu của thông điệp chính và khả năng thuyết phục Area Chair `EML`/`L4EC` |
| **4. Độ khả thi R6 & Tái lập ẩn danh trước 18/01 – 25/01** | **15%** | Chi phí chạy 10 seeds + ablations trên B200/3090/T4 có xong trước **10/01** không? Đóng gói anonymous code + cache có sạch và dễ chạy lại không? |

### Luật quyết định & Phá vỡ thế hòa (Tie-Breaking Rule)
1. **Cổng loại cứng:** Bất kỳ ý tưởng nào **FAIL** một tiêu chí Go/No-Go bắt buộc (xem [GO_NO_GO_EXPERIMENT_PLAN.md](GO_NO_GO_EXPERIMENT_PLAN.md)) sẽ bị **loại ngay khỏi cuộc đua Full Paper**, không cố cứu bằng cách sửa tiêu chí sau khi xem số.
2. **Nếu chỉ 1 ý tưởng PASS:** Chốt ngay ý tưởng đó và đẩy toàn lực lên **B200** từ sáng **01/01/2027**.
3. **Nếu $\ge 2$ ý tưởng PASS và chênh lệch tổng điểm $< 5$ điểm:**
   - Ưu tiên **Idea A (`CF-ParetoVision`)** nếu A PASS **trọn vẹn cả 4 cổng** (tầm vóc tổng hòa lớn nhất, tận dụng trọn dàn B200 + 3090 + A4000).
   - Nếu không, ưu tiên **Idea B (`CertReject-ME`)** vì có nền tảng chứng minh toán học chặt nhất và rủi ro phản biện thấp nhất.
4. **Nếu cả 4 ý tưởng đều FAIL:** Lập tức đóng băng mục tiêu Full Paper cho hướng lỗi và chuyển hướng sang **Phương án dự phòng**: (i) cứu nhanh biến thể đơn giản nhất có tín hiệu mạnh nhất cho **Poster-Only (25/01/2027, 4 trang)**, hoặc (ii) kích hoạt **Dir 4 tái thiết kế** (*Parameter-Invariant Adaptive Behavioral Discrimination*, CPU-only) để chạy gấp rút cho Full Paper/Workshop.
