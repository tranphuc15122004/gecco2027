# Đặc tả Định vị Nghiên cứu, Phương pháp & Phạm vi Thực nghiệm — `MO-EvoTeam` (Idea D2, GECCO 2027)

- **Trạng thái:** `LOCKED SCOPE` — Sẵn sàng triển khai `MO-EvoTeam` (`NSGA-II`) + Ngân hàng chính sách yếu tố hóa `M = 24` + Thực nghiệm xác nhận 3 miền × 2 kiến trúc dLLM.
- **Cập nhật:** `2026-12-28`
- **Tài liệu liên kết:**
  - Bản thảo Related Work (ACM `sigconf`): [paper/sections/related_work.tex](file:///home/tuantb/gecco2027/paper/sections/related_work.tex)
  - BibTeX đã kiểm toán (`36/36`, `69.4%` peer-reviewed): [paper/references.bib](file:///home/tuantb/gecco2027/paper/references.bib)
  - Khảo sát & playbook phản biện: [docs/RELATED_WORK_SURVEY_D2.md](file:///home/tuantb/gecco2027/docs/RELATED_WORK_SURVEY_D2.md)
  - Dữ liệu pilot đã xác thực: [idea_d_dream_sweetspot/summary.json](file:///home/tuantb/gecco2027/output/pilots/idea_d_dream_sweetspot/summary.json) · [idea_d_llada_sweetspot/summary.json](file:///home/tuantb/gecco2027/output/pilots/idea_d_llada_sweetspot/summary.json) · [idea_d_cross_model_transfer.json](file:///home/tuantb/gecco2027/output/pilots/idea_d_cross_model_transfer.json)

---

## 1. Định danh Bài báo, Định vị Khoa học & Đóng góp Cốt lõi

### 1.1. Thông tin nộp bài
- **Tên đề xuất (English):** *MO-EvoTeam: Evolving Transferable Complementary Unmasking Order Teams for Test-Time Scaling in Masked Diffusion Language Models*
- **Tên tiếng Việt:** *Tiến hóa Đa mục tiêu Đội hình Thứ tự Mở mặt nạ Bù trừ và Chuyển giao Xuyên Kiến trúc cho Mô hình Ngôn ngữ Khuếch tán có Mặt nạ*
- **Hội nghị & Track mục tiêu:** **GECCO 2027** (Kraków, Poland, 2027-07-12–16)
  - **Track chính:** **`EMO`** (*Evolutionary Multiobjective Optimization*) — tối ưu mặt Pareto `(Pass@K, Vote@K, Complementarity)` trên không gian tập con cố định lực lượng $|S| = K$.
  - **Track phụ / Liên ngành:** **`EML`** (*Evolutionary Machine Learning*) — ứng dụng tiến hóa tổ hợp cho suy luận LLM thế hệ mới (*Test-Time Scaling of dLLMs*).
- **Định dạng:** 8 trang **ACM `sigconf`** + tài liệu tham khảo (không giới hạn) + mã nguồn ẩn danh & SQLite trajectory cache tái lập 100%.

### 1.2. Tuyên ngôn Định vị (*Positioning Statement*)
> Toàn bộ các công trình giải mã và điều khiển dLLM hiện có (`ReMDM`, `EB-Sampler`, `Fast-dLLM/++`, `P2`, `LogicDiff`, `Frequency-Aware Remasking`, `Learning Unmasking Policies`, `ReMaRL`) đều tối ưu **một chính sách duy nhất cho một checkpoint cố định**. Ở hướng mở rộng compute lúc suy luận (*test-time scaling*), `OSE` (ICLR 2027) lấy mẫu **i.i.d.** quanh heuristic confidence mặc định, `QuasiMoTTo` (2026) chỉ áp dụng QMC ở mức token cho **AR LLM**, `Evolutionary Decoding` (2026) đột biến logit **trong một chuỗi giải đơn**, còn `UnMaskFork` (ICML 2026) và `Reward-Guided Stitching` (NeurIPS 2026) cần quản lý cây MCTS hoặc PRM ngoài.
>
> **`MO-EvoTeam` chiếm lĩnh khoảng trống duy nhất chưa có lời giải:** tiến hóa ngoại tuyến đa mục tiêu (`NSGA-II`) một **đội hình tương quan $K$ chính sách thứ tự unmasking yếu tố hóa** ($\text{scoring rule} \times \text{positional prior} \times \text{order noise}$) từ một ngân hàng dLLM đóng băng — **không cần huấn luyện RL, không cần PRM ngoài, song song tuyệt đối với đúng $K$ forward passes**, cân bằng đồng thời **độ phủ (`Pass@K`)** lẫn **đồng thuận không cần verifier (`Vote@K`)**, và **chuyển giao zero-shot xuyên kiến trúc (`LLaDA-8B` $\leftrightarrow$ `Dream-7B`)**.

### 1.3. Bốn Đóng góp Chính (C1–C4)
- **C1 (Empirical Discovery):** Phát hiện và định lượng biên độ phân hóa **~7×** giữa các chính sách thứ tự unmasking trên cùng một dLLM đóng băng (`Dream-7B`: `6.2% → 43.8%` tổng, `0.0% → 70.8%` trên `sudoku_hard`) và **tính gần như trực giao xuyên kiến trúc** (Spearman **`ρ = 0.231, p = 0.470`** tổng; **`ρ = 0.070, p = 0.828`** trên `sudoku_hard` giữa `LLaDA-8B` và `Dream-7B`). Hệ quả: chọn `Top-K` theo độ chính xác đơn lẻ bị sập tới **`-10.83pp`** dưới random khi chuyển `LLaDA → Dream`.
- **C2 (Algorithm — `MO-EvoTeam`):** Thiết kế framework tiến hóa đa mục tiêu **3 mục tiêu (`Pass@K`, `Vote@K`, `Complementarity Regularizer`)** bằng `NSGA-II` trên ngân hàng chính sách yếu tố hóa đầy đủ (`M = 24`, `4 × 3 × 2`), tách rời hoàn toàn **giai đoạn GPU (chạy 1 lần, lưu SQLite cache)** khỏi **giai đoạn CPU (tiến hóa hàng chục seed trong vài giây)**, kèm quy tắc chọn điểm triển khai hoàn toàn không rò rỉ nhãn test (`Knee`, `Cov`, `Vote`).
- **C3 (Empirical & Transfer Proof):** Chứng minh trên **3 miền suy luận có kiểm chứng (`Sudoku-Hard`, `Countdown-3`, `GSM8K`) × 2 kiến trúc dLLM khác họ (`LLaDA-8B`, `Dream-7B`)** rằng `MO-EvoTeam` thống trị biên Pareto `(Pass@K, Vote@K)` (Hypervolume vượt trội), nâng hiệu quả sử dụng compute (*Effective Compute Multiplier* `K=4` ngang/vượt `OSE-K=8`–`12`), và chuyển giao zero-shot vượt trội `Top-K`, `GreedyDiv` (vốn làm sập `Vote@K`), và `Antithetic`.
- **C4 (Mechanistic Negative Result):** Đưa bằng chứng kiểm soát chặt chẽ trên **`115` cặp cha mẹ đều sai** (`57` `LLaDA-8B` + `58` `Dream-7B`) giải thích tại sao **lai ghép token hai cha mẹ (`MaskCross`, D1)** thất bại trước `Mutation` và `OSE` ở cùng ngân sách NFE dù đã cân bằng kế thừa kép (`dual_inheritance = 0.57–0.68`), qua đó khẳng định **tiến hóa ở không gian đội hình thứ tự (D2)** là thiết kế vượt trội cho dLLM đóng băng.

### 1.4. Ranh giới Phạm vi (*In-Scope vs. Out-of-Scope*)

| Trong phạm vi (`IN-SCOPE`) | Ngoài phạm vi (`OUT-OF-SCOPE`) |
|---|---|
| Trọng số dLLM **đóng băng 100%** (training-free, zero fine-tuning/RL) | Huấn luyện lại dLLM, SFT, DPO/VRPO, hay RL controller (`GRPO`/MDP) |
| **Không dùng PRM / reward model ngoài** lúc suy luận (`Vote@K` hoàn toàn verifier-free; `Pass@K` chỉ dùng đo độ phủ ở chế độ verifier-assisted) | Dùng LLM lớn hơn làm judge hoặc bộ chấm điểm trung gian |
| Đối chiếu **nghiêm ngặt cùng ngân sách NFE** ($K$ quỹ đạo × $T$ bước) và $2K$–$3K$ để đo Effective Compute Multiplier | So sánh không công bằng khác độ dài sinh $L$ hoặc khác số bước khử nhiễu $T$ |
| **2 kiến trúc dLLM khác họ:** `LLaDA-8B-Instruct` (train từ đầu) & `Dream-v0-Instruct-7B` (khởi tạo từ AR Qwen2) | Mô hình proprietary closed-source hoặc 100B MoE (chỉ nhắc trong Discussion/Future Work) |
| **Phase A (Dev/Stats):** 4-bit NF4 trên Local T4 + Colab T4 để khóa thuật toán & kiểm định 10 splits; **Phase B (Camera-Ready):** xác nhận native BF16 trên RTX 3090 / B200 | Báo cáo số liệu NF4 mà không ghi rõ nhãn lượng tử hóa hoặc không đối chiếu BF16 khi có GPU BF16 |

---

## 2. Đặc tả Kỹ thuật Phương pháp (`MO-EvoTeam`)

### 2.1. Ngân hàng Chính sách Thứ tự Unmasking Yếu tố hóa Đầy đủ ($\Pi$)
Ở mỗi bước khử nhiễu $t$, với phân bố xác suất dự đoán $p_i^{(t)}$ tại mọi vị trí còn đang mang `[MASK]` ($i \in \mathcal{M}_t$, với logit của `[MASK]` bị triệt tiêu về $-\infty$ trước `softmax` để tránh tự giữ mask), chính sách $\pi_j \in \Pi$ gán điểm ưu tiên mở mặt nạ:
$$s_j^{(t)}(i) = \phi_{\text{mode}_j}\!\left(p_i^{(t)}\right) + b_{\text{prior}_j}(i) + \tau_j \cdot g_i^{(t)}, \qquad g_i^{(t)} \stackrel{\text{i.i.d.}}{\sim} \mathrm{Gumbel}(0, 1)$$
và mở $k_t$ vị trí có điểm $s_j^{(t)}(i)$ cao nhất.

**Thiết kế Yếu tố hóa Đầy đủ (`M = 24 = 4 × 3 × 2` lõi; tùy chọn mở rộng `M = 30 = 5 × 3 × 2`):**

| Trục (Factor) | Số mức | Giá trị cụ thể | Vai trò khoa học |
|---|---:|---|---|
| **Tiêu chí độ chắc chắn (`score_mode`, $\phi$)** | 3 | `confidence` ($\max_v p_{i,v}$), `margin` ($p_{i,(1)} - p_{i,(2)}$), `neg_entropy` ($1 + \frac{\sum_v p_{i,v} \log p_{i,v}}{\log V}$) | Tách riêng hiệu ứng từng luật chọn token (pilot cho thấy `neg_entropy` sập `0/24` trên `sudoku_hard` của `Dream-7B` còn `margin` thống trị `countdown3`!) |
| **Thiên hướng vị trí (`positional_prior`, $b$)** | 4 *(hoặc 5)* | `uniform` ($0$), `ltr` ($+0.18 \to -0.18$), `center_out` (giữa ra biên), `second_half` (nửa sau trước) *(mở rộng: thêm `rtl`)* | Giải quyết nhiễu trộn (*confounding*) giữa `bias × score_mode × temp` ở pilot `M=12`, cho phép phân tích main-effect / ANOVA sạch |
| **Nhiễu thứ tự (`order_temp`, $\tau$)** | 2 | `0.0` (tất định hoàn toàn), `0.25` (nhiễu Plackett–Luce có `policy_seed` cố định theo $j$) | Kiểm chứng tương tác giữa thiên hướng cấu trúc và độ ngẫu nhiên thứ tự trong vùng giữ mạch lạc |

*Lưu ý triển khai:* Các chính sách trên cùng một prompt có độ dài $p_{\text{len}} + L$ giống hệt nhau nên được **batch song song với zero padding** (đã xác nhận `batch_parity_exact_token_match_frac = 1.0` trên cả `LLaDA-8B` và `Dream-7B`!).

### 2.2. Trích xuất Đáp án Chuẩn hóa & `Vote@K` Verifier-Free Thật
Ở pilot trước, `majority_acc` dùng proxy `mean(correct) > 0.5`. Trong bản chính thức, ta triển khai **trích xuất đáp án chuẩn hóa $\hat{y}_{i,j} = \mathrm{Extract}(\text{text}_{i,j})$** để đo **`Vote@K` hoàn toàn không cần verifier**:
- **`Sudoku-Hard`:** Chuỗi 16 chữ số chuẩn hóa từ khối lưới `4×4` (bỏ khoảng trắng/preamble; chuỗi thiếu `<16` chữ số gán ký hiệu `INVALID` không được bỏ phiếu hoặc phiếu riêng không trùng nhau).
- **`Countdown-3`:** Chuẩn hóa biểu thức sau khi kiểm tra **số lần xuất hiện của bộ số hợp lệ** (safe-AST) và kết quả giá trị số nguyên tính được (`(expr, int_val)`) — chỉ chọn **đáp án xuất hiện nhiều nhất** trong $K$ thành viên đội hình (`plurality vote`; hòa phiếu xử lý tất định bằng tổng confidence cao nhất hoặc thứ tự cố định trong đội hình và báo cáo rõ tỷ lệ hòa!).
- **`GSM8K`:** Chuẩn hóa chuỗi số cuối cùng sau dấu `####` (bỏ dấu phẩy/chấm thừa, chuyển về số thập phân tối giản; bỏ phiếu theo giá trị số cuối).

### 2.3. Thuật toán Tiến hóa Đa mục tiêu `MO-EvoTeam` (`NSGA-II`)
- **Kiểu gen (*Genotype*):** Tập con cố định lực lượng $S \subset \{1, \dots, M\}$, $|S| = K$ (chính: $K = 4$; ablation đường cong scale: $K \in \{2, 4, 8\}$).
- **Ba hàm mục tiêu đánh giá trên tập `train` $(C_{\text{tr}}, \hat{Y}_{\text{tr}})$:**
  1. **Độ phủ bài toán ($f_1$, maximize):**
     $$f_1(S) = \mathrm{Pass}@K(S) = \frac{1}{|I_{\text{tr}}|} \sum_{i \in I_{\text{tr}}} \mathbb{I}\!\left[\exists j \in S:\; C_{i,j} = 1\right]$$
  2. **Đồng thuận không cần verifier ($f_2$, maximize):**
     $$f_2(S) = \mathrm{Vote}@K(S) = \frac{1}{|I_{\text{tr}}|} \sum_{i \in I_{\text{tr}}} \mathbb{I}\!\left[\mathrm{Verify}\!\left(i, \mathrm{MajVote}(\{\hat{y}_{i,j}\}_{j \in S})\right) = 1\right]$$
  3. **Bù trừ & Cân bằng Tầng Biên ($f_3$, maximize — Regularizer chống overfit):**
     $$f_3(S) = \lambda_{\text{div}} \cdot \underbrace{\frac{1}{\binom{K}{2}} \sum_{\{a,b\} \subset S} \frac{1}{|I_{\text{tr}}|} \sum_{i \in I_{\text{tr}}} \mathbb{I}[C_{i,a} \neq C_{i,b}]}_{\text{Pairwise Error Disagreement}} + (1 - \lambda_{\text{div}}) \cdot \underbrace{\left(1 - \frac{1}{2K}\sum_{s=1}^{G} \left|c_s(S) - \frac{K}{G}\right|\right)}_{\text{Marginal Stratum Balance}}$$
     với $\lambda_{\text{div}} = 0.5$ mặc định (ablation $\lambda_{\text{div}} \in \{0, 0.5, 1\}$ và có/không $f_3$), phân tầng $G = 3$ theo `score_mode` (hoặc $G = 4$ theo `positional_prior`).
- **Toán tử tiến hóa (bảo toàn $|S| = K$, không trùng lặp phần tử):**
  - *Crossover (`p_c = 0.7`):* Giữ toàn bộ phần giao $S_1 \cap S_2$, lấy phần còn lại $K - |S_1 \cap S_2|$ từ hiệu đối xứng $S_1 \triangle S_2$ (ưu tiên theo độ cân bằng tầng).
  - *Mutation (`p_m = 0.8`):* Thay thế ngẫu nhiên 1 hoặc 2 thành viên bằng chính sách ngoài $S$ (50% ngẫu nhiên đều, 50% ưu tiên tầng còn thiếu).
  - *Selection:* **`NSGA-II`** (non-dominated sorting + crowding distance), `pop_size = 64`, `generations = 100` (chạy `< 1 giây/split` trên CPU!).
- **Quy tắc chọn điểm triển khai KHÔNG rò rỉ dữ liệu test:** Toàn bộ biên Pareto $\mathcal{F}_1^{\text{tr}}$ chỉ dùng `train`:
  - **`MO-EvoTeam-Knee` (Mặc định):** Điểm gần điểm lý tưởng $(f_1^*, f_2^*)$ nhất (sau chuẩn hóa min-max trên $\mathcal{F}_1^{\text{tr}}$).
  - **`MO-EvoTeam-Cov`:** Điểm tối đa hóa $f_1$ trên $\mathcal{F}_1^{\text{tr}}$ (hòa lấy $f_2$ cao nhất).
  - **`MO-EvoTeam-Vote`:** Điểm tối đa hóa $f_2$ trên $\mathcal{F}_1^{\text{tr}}$ (hòa lấy $f_1$ cao nhất).
  - Đồng thời báo cáo **2D Test Hypervolume (`HV`)** của toàn bộ front $\mathcal{F}_1^{\text{tr}}$ chiếu lên $(f_1^{\text{te}}, f_2^{\text{te}})$ với điểm tham chiếu cố định $(0, 0)$.

### 2.4. Kiến trúc Thực thi 2 Giai đoạn (*GPU-Once, CPU-Evolution*)

```text
Stage 1 (GPU, chạy 1 lần / model, lưu SQLite WAL):
  For each task i in 1..N (3 domains):
    Batch-decode M=24 policies on identical prompt (zero padding) -> store (text, token_ids, conf)
    Build exact correctness matrix C[N, M] and canonical answer matrix Y[N, M]

Stage 2 (CPU, chạy 10 splits × 10 seeds trong vài giây):
  For each stratified split s in 1..10:
    Split (C, Y) into 50% Train / 50% Test (stratified by domain)
    Run NSGA-II on (C_tr, Y_tr) optimizing (Pass@K, Vote@K, f_3)
    Select Knee / Cov / Vote strictly from F1_train
    Evaluate on (C_te, Y_te) -> In-Model Metrics + Zero-Shot Cross-Model Transfer (LLaDA <-> Dream)
```

---

## 3. Ma trận Đối thủ & Baselines (10 Nhóm So sánh Đầy đủ)

| # | Baseline | Nguồn / Cơ chế | Mục tiêu Kiểm chứng (Khóa phản biện nào?) |
|---|---|---|---|
| 1 | **`Greedy-Default (K=1)`** | `uniform + confidence + temp=0.0` | Điểm tham chiếu giải mã mặc định của dLLM |
| 2 | **`Mean-Single / Best-Single-Oracle (K=1)`** | Trung bình & policy tốt nhất trên ngân hàng $\Pi$ | Chứng minh biên độ phân hóa & headroom của ngân hàng $\Pi$ |
| 3 | **`OSE-K` & `OSE-2K/3K`** | ICLR 2027 (`hashemzadeh2027ose`): i.i.d. Plackett–Luce quanh `confidence` | **Đối thủ chính trực tiếp.** Đo *Effective Compute Multiplier* (`MO-EvoTeam-K4` vs `OSE-K8/K12`) |
| 4 | **`Random-Bank-K` & `Random-Bank-2K`** | Chọn ngẫu nhiên đều $K$ policy từ cùng ngân hàng $\Pi$ | **Tách riêng đóng góp của tiến hóa** khỏi đóng góp của việc thiết kế ngân hàng $\Pi$ |
| 5 | **`Top-K Indiv`** | Top-$K$ chính sách có độ chính xác `train` cao nhất | Chứng minh **bù trừ (`MO-EvoTeam`) thắng chọn giỏi đơn lẻ**, đặc biệt ở transfer xuyên kiến trúc |
| 6 | **`Greedy-Submodular (Set Cover)`** | `nemhauser1978submodular`: tham lam tối đa `Pass@K` trên `train` | Baseline mạnh nhất về độ phủ; chứng minh `GreedyDiv` làm sập `Vote@K` còn `MO-EvoTeam` giữ cả hai |
| 7 | **`DPP-K`** | `kulesza2012dpp`: $k$-DPP trên ma trận tương đồng lỗi `C_tr` | Baseline đa dạng hóa kernel cổ điển |
| 8 | **`Antithetic / QMC-Stratified-K`** | Chọn đều các phân tầng `score_mode × prior` không dùng nhãn (`li2026quasimotto`-inspired) | Baseline **label-free** cực mạnh (từng thắng `LLaDA-8B` single-model ở pilot!) |
| 9 | **`SO-EvoTeam` & `w/o f_3` (Ablations)** | EA đơn mục tiêu cộng trọng số cứng & `NSGA-II` bỏ mục tiêu bổ trợ $f_3$ | Chứng minh lợi ích riêng của (i) tiến hóa đa mục tiêu Pareto và (ii) regularizer chống overfit $f_3$ |
| 10 | **`MaskCross` (D1) vs `Mutation` vs `OSE`** | Đã đo trên `115` cặp cha mẹ đều sai (`LLaDA-8B` + `Dream-7B`) | **Negative-result ablation:** giải thích tại sao tiến hóa không gian thứ tự vượt trội lai ghép token 2 cha mẹ |

---

## 4. Tập Dữ liệu Mục tiêu & Mô hình Nền

### 4.1. Hai Kiến trúc dLLM Khác họ (Đóng băng)
| Model ID | Họ / Cách huấn luyện | `mask_token_id` | Đặc điểm kỹ thuật |
|---|---|---:|---|
| **`GSAI-ML/LLaDA-8B-Instruct`** | MDM thuần túy train từ đầu (`nie2025llada`, NeurIPS 2025) | `126336` | Đã vá `meta`-init trong [dllm_backend.py](file:///home/tuantb/gecco2027/src/pilots/idea_d/dllm_backend.py); chạy tốt trên cả T4 4-bit NF4 (`6.61 GiB`) lẫn RTX 3090/B200 BF16 |
| **`Dream-org/Dream-v0-Instruct-7B`** | MDM khởi tạo từ AR Qwen2 (`ye2025dream`, 2025) | `151666` | Shifted logits; chạy gốc `meta`-init trên T4 4-bit NF4 (`6.59 GiB`) và RTX 3090/B200 BF16 |

### 4.2. Ba Miền Bài toán Có Kiểm chứng (`N = 60` bài/miền × `3` = **`180` bài/model**)
| Miền (Benchmark) | Loại suy luận | `gen_len / steps` | Verifier | Bằng chứng pilot (Sweet Spot 20%–75%) |
|---|---|---:|---|---|
| **`Sudoku-Hard (4×4, 9 blanks)`** | Thỏa mãn ràng buộc không gian hai chiều | `64 / 20` | Exact row/col/2×2-box + clue match | `Dream-7B`: mean `35.1%`, oracle `91.7%`; `LLaDA-8B`: mean `39.9%`, oracle `87.5%` |
| **`Countdown-3`** | Tổ hợp số học & thứ tự dấu ngoặc | `64 / 20` | Safe-AST (`ast.parse`, **0 `eval()`**) + exact multiset | `Dream-7B`: mean `15.3%`, oracle `58.3%`; `LLaDA-8B`: mean `28.5%`, oracle `54.2%` |
| **`GSM8K` (`openai/gsm8k`)** | Toán lời văn tự do nhiều bước (ngôn ngữ tự nhiên) | `128 / 32` | Regex trích số cuối sau `####` *(có sẵn trong local HF cache!)* | *Sẽ chạy R2 calibration 4 bài trước khi chạy full 60 bài để khóa `gen_len`/`steps`* |

*(Ngoài ra giữ bộ dữ liệu pilot `Countdown-4` & `Sudoku-4x4 (6 blanks)` trong phụ lục để cho thấy phạm vi độ khó.)*

---

## 5. Target Metrics, Câu hỏi Nghiên cứu (RQ1–RQ5) & Chuẩn Kiểm định Thống kê

### 5.1. Chỉ số Đánh giá Chính (*Target Metrics*)
1. **`Pass@K`:** Độ phủ giải đúng ít nhất 1/K (chế độ có verifier ở cuối).
2. **`Vote@K` *(Verifier-Free)*:** Độ chính xác của đáp án thắng đa số phiếu (chế độ thực tế không có verifier!).
3. **`2D Test Hypervolume (HV)`:** Thể tích vùng bị thống trị của biên Pareto `(Pass@K, Vote@K)` trên `test` (điểm tham chiếu `(0, 0)`).
4. **`Effective Compute Multiplier (ECM@K)`:** Tỷ số $K_{\text{OSE}} / K$ nhỏ nhất để `OSE` i.i.d. đạt cùng `Pass@K` (hoặc `Vote@K`) với `MO-EvoTeam-K` (mục tiêu: **`1.5× – 2.5×`**).
5. **`Cross-Architecture Transfer Retention`:** Hiệu suất zero-shot của đội hình học trên mô hình nguồn $A$ khi triển khai sang mô hình đích $B$ (`LLaDA → Dream` và `Dream → LLaDA`), kèm **`Spearman ρ`** thứ hạng chính sách giữa hai mô hình.
6. **`Pairwise Error Disagreement` & `Marginal Balance`:** Định lượng độ bù trừ lỗi cặp và độ phủ phân tầng của đội hình.
7. **`NFE` & `Wall-Clock Latency`:** Xác nhận chi phí suy luận test-time khớp 100% với `OSE-K` (`bs=4` zero-padding).

### 5.2. Chuẩn Kiểm định Thống kê Nghiêm ngặt
- **Số lần lặp:** **`10` stratified 50/50 train/test splits × `10` EA seeds** (= `100` lần đánh giá/cấu hình trên CPU, `< 60s`!).
- **Khoảng tin cậy:** **Wilson 95% score CI** cho các tỷ lệ cấp bài toán (`Pass@K`, `Vote@K`).
- **Kiểm định giả thuyết bắt cặp:**
  - **Wilcoxon signed-rank test** (cấp split, hai phía) cho `HV`, `Pass@K`, `Vote@K`.
  - **McNemar's exact paired test** (cấp bài toán) giữa `MO-EvoTeam-Knee` và `OSE-K` / `Top-K` / `GreedyDiv`.
  - Hiệu chỉnh đa kiểm định **Holm–Bonferroni** ($\alpha = 0.05$).
- **Mức độ ảnh hưởng (*Effect Size*):** Báo cáo chênh lệch phần trăm điểm (`pp`), `mean ± std`, và `median [IQR]`.

### 5.3. Bản đồ Câu hỏi Nghiên cứu (`RQ1`–`RQ5`)

| RQ | Câu hỏi | Thực nghiệm & Bảng/Hình dự kiến | Tiêu chí Xác nhận (`PASS`) |
|---|---|---|---|
| **RQ1** | Chính sách thứ tự unmasking phân hóa mạnh tới đâu và có trực giao xuyên kiến trúc? | Factor main-effects / ANOVA trên bank `M=24` (`3` domains × `2` models) + Heatmap & Spearman $\rho$ *(Fig. 2, Tab. 1)* | Spread $\ge 20\text{pp}$ giữa best/worst policy; $\rho < 0.5$ trên ít nhất 1 miền |
| **RQ2** | `MO-EvoTeam` có thống trị biên Pareto `(Pass@K, Vote@K)` so với các baseline cùng $K=4$ không? | `MO-EvoTeam` vs `OSE-K4`, `Random-Bank-K4`, `Top-K`, `Greedy-Submodular`, `DPP`, `Antithetic`, `SO-EvoTeam` *(Fig. 3 Pareto front, Tab. 2)* | `HV` của `MO-EvoTeam` cao hơn `SO-EvoTeam`, `OSE-K4`, `Random-Bank-K4` ($p_{\text{Holm}} < 0.05$) |
| **RQ3** | $K$ quỹ đạo bù trừ tiết kiệm được bao nhiêu compute so với `OSE` i.i.d.? | Đường cong scaling $K \in \{2, 4, 8\}$ vs `OSE` $K_{\text{OSE}} \in \{2, 4, 8, 12, 16\}$ *(Fig. 4)* | `MO-EvoTeam-K4` đạt `Pass@4` và/hoặc `Vote@4` ngang/vượt `OSE-K8` (`ECM ≥ 2.0×`) |
| **RQ4** | Đội hình tiến hóa có chuyển giao zero-shot tốt sang kiến trúc dLLM khác (`LLaDA ↔ Dream`)? | Train trên `src`, test 100% trên `tgt` (và cross-domain leave-one-domain-out!) *(Tab. 3)* | `MO-EvoTeam` thắng `Top-K` $\ge 5\text{pp}$ về `Pass@4` và thắng `GreedyDiv` $\ge 5\text{pp}$ về `Vote@4` ở ít nhất cả 2 chiều |
| **RQ5** | Thành phần nào tạo ra sức mạnh? Và vì sao không tiến hóa ở mức token (`MaskCross`)? | Ablation `w/o f_3`, $\lambda_{\text{div}}$, `score_mode` only vs `prior` only, cộng bảng Negative Result D1 (`115` cặp sai) *(Tab. 4–5)* | `f_3` cải thiện generalization/transfer rõ rệt; D1 khẳng định không thắng `Mutation`/`OSE` |

---

## 6. Kế hoạch Tính toán & Lịch trình về đích GECCO 2027

### 6.1. Ngân sách Phần cứng (Tận dụng tối đa nguồn lực sẵn có)
- **Phase A — Hoàn thiện & Xác nhận Đầy đủ ngay bây giờ (`Local T4` + `Colab T4`):**
  - *Chi phí GPU:* Local Tesla T4 = **`0 CU`** (`125 GiB` RAM); Colab T4 (`17.01 CU` còn lại, ~`1.32 CU/hr`) dự kiến tiêu thụ **`~4–6 CU`** cho `M=24 × 3 domains × 60 tasks` (`~10–12 CU` vẫn còn dự phòng!).
  - *Phân công song song:*
    - **Local T4 (`0 CU`):** Chạy `GSAI-ML/LLaDA-8B-Instruct` NF4 (`M=24`, `Sudoku-Hard` 60 + `Countdown-3` 60 + `GSM8K` 60).
    - **Colab T4 (`~4–5 CU`):** Chạy `Dream-org/Dream-v0-Instruct-7B` NF4 (`M=24`, `Sudoku-Hard` 60 + `Countdown-3` 60 + `GSM8K` 60) + chạy `OSE-K=16` baseline thật trên cả 2 model!
  - *(Chú ý quan trọng: chạy thêm `OSE` i.i.d. `16` mẫu thật cho mỗi bài — tức `uniform + confidence + temp=0.35`, `16` seed khác nhau — để `OSE-K=2,4,8,12,16` là **đường cong `OSE` đúng nghĩa theo `hashemzadeh2027ose`**, không phải chọn ngẫu nhiên từ ngân hàng $\Pi$!)*
- **Phase B — Xác nhận Camera-Ready Native BF16 (Khi có RTX 3090 / B200):**
  - Chạy lại y hệt config đã khóa với `--dtype bf16` (không cần sửa code!) — ước tính ~15–25 phút/model trên RTX 3090 hoặc ~5–10 phút/model trên B200 — nhằm kiểm chứng độ bền của kết luận giữa NF4 và BF16 và lấy số liệu chính thức cho bài báo!

### 6.2. Mốc thời gian GECCO 2027 (Hiện tại: `2026-12-28`)
- **`2026-12-28 → 2026-12-30`:** Nâng cấp code `MO-EvoTeam` (`NSGA-II`, `Vote@K` thật, bank yếu tố hóa `M=24`, `OSE` i.i.d. bank riêng `16` draws, `DPP`, `GSM8K` R2 calibration) + kiểm thử `pytest`.
- **`2026-12-30 → 2027-01-03`:** Chạy Phase A (Local T4 + Colab T4) thu đủ SQLite cache cho `LLaDA-8B` & `Dream-7B` × 3 miền + chạy Phase B BF16 ngay khi có 3090/B200.
- **`2027-01-04 → 2027-01-10`:** Audit thống kê (Wilson CI, Wilcoxon, McNemar, Holm–Bonferroni), vẽ toàn bộ hình vector/PDF chuẩn ACM (`matplotlib` PEP 723), và hoàn thiện nháp đầu đủ 8 trang.
- **`2027-01-11`:** Cổng nộp bài mở — hoàn thiện phản biện nội bộ & ẩn danh code + SQLite cache.
- **`2027-01-18`:** **Hạn chót nộp Abstract bắt buộc ($\le 200$ từ).**
- **`2027-01-25`:** **Hạn chót nộp Full Paper (8 trang + refs) & Anonymous Supplementary Code.**

---

## 7. Rủi ro Phản biện (*Threats to Validity*) & Biện pháp Phòng thủ Trước

| Rủi ro | Mức độ | Biện pháp phòng thủ kỹ thuật & thực nghiệm |
|---|---|---|
| **1. Nhiễu lượng tử hóa 4-bit NF4 vs. BF16** | Cao | Tách rõ nhãn `nf4` (Phase A) vs `bf16` (Phase B trên RTX 3090/B200); báo cáo bảng tương quan nhất quán thứ hạng giữa NF4 và BF16 |
| **2. Chênh lệch không công bằng giữa `MO-EvoTeam` trên bank $\Pi$ và `OSE`** | Rất cao | Bổ sung **cả hai** đối thủ: (a) **`OSE` i.i.d. thuần túy** (`uniform + confidence + temp=0.35`, 16 seeds) và (b) **`Random-Bank-K`** (lấy mẫu đều từ chính $\Pi$) để cô lập 100% lợi ích của tiến hóa |
| **3. Overfit tập `train` / Rò rỉ test khi chọn đội hình** | Cao | Mọi mục tiêu, bước chọn điểm `Knee/Cov/Vote` và chuẩn hóa biên Pareto **chỉ dùng `train`**; đánh giá trên **10 stratified splits** + **leave-one-domain-out** + **cross-model zero-shot transfer** |
| **4. `Vote@K` bị thiên vị hòa phiếu hoặc proxy oracle** | Trung bình | Trích xuất đáp án chuẩn hóa $\hat{y}_{i,j}$ (không dùng `correct_mat` khi bỏ phiếu!), tie-break tất định và công bố tỷ lệ hòa phiếu trên từng phương pháp |
| **5. Phản biện: *"Tại sao chỉ tìm trên ngân hàng rời rạc `M=24` thay vì không gian liên tục?"*** | Trung bình | Giải trình rõ thiết kế **yếu tố hóa `4×3×2` (32+ tùy chọn mở rộng)** đảm bảo (i) tính diễn giải khoa học (ANOVA main effects), (ii) tái sử dụng GPU-once, và (iii) khả năng chuyển giao zero-shot xuyên kiến trúc không bị overfit tham số liên tục |
