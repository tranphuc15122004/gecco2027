# Idea A — `CF-ParetoVision`: Counterfactual World-Model Pareto Evolution for Active Embodied & Visual Perception

- **Tên đầy đủ đề xuất:** *Counterfactual World-Model Pareto Evolution for Active Embodied and Visual Perception*
- **Track GECCO 2027:** **`EML`** *(chính — Evolutionary Machine Learning)* · phụ hợp `GP` / `EMO`
- **Từ khóa hội tụ:** VLM (*Active Perception / "Thinking with Images"*) · Embodied 3D (`PanoEnv`) · High-Res Visual Reasoning (`HR-Bench` / `V*Bench`) · Counterfactual Observation World Model · Strongly-Typed Genetic Programming · Shared-Tree Multi-Objective Allocation · MAP-Elites
- **Phần cứng Pilot (R1–R5):** **RTX 3090 (24 GB BF16)** + CPU trên T4
- **Phần cứng Full Study (R6):** **Server B200 (192 GB BF16)** (sinh cache BF16 đầy đủ + RL/GRPO baseline) + **RTX 3090 / A4000 / T4** (đo latency đa phần cứng)

---

## 1. Động lực & Bài toán (Problem Formulation)

Các mô hình ngôn ngữ–thị giác (VLMs) hiện đại xử lý ảnh độ phân giải cực cao (4K–8K) hoặc không gian 3D toàn cảnh theo cách thụ động tốn hàng nghìn visual token — hoặc bỏ lỡ chi tiết nằm ngoài khung nhìn ban đầu. Trào lưu **Active Embodied & Visual Perception** ("Looking Around / Thinking with Images") biến bài toán này thành một **Budgeted Active Perception MDP**:

- Với mỗi câu hỏi $q$ và môi trường/ảnh gốc $I$, trạng thái quan sát ở bước $t$ là $s_t$ (tối ưu là *Markovian belief/view state*: khung hình gốc thu nhỏ + góc nhìn/crop hiện tại hoặc tóm tắt lịch sử gọn để đảm bảo khả năng tái sử dụng cache chính xác).
- Không gian hành động rời rạc $\mathcal{A}(s_t) = \{a_1, \dots, a_m, \texttt{STOP}\}$:
  - **Miền 1 — Embodied 3D Panoramic (`PanoEnv`):** xoay góc nhìn camera (trái / phải / lên / xuống / zoom vào vùng ứng viên) trong không gian 360° có hình học thật — **bằng chứng trả lời nằm ngoài khung nhìn đầu tiên**!
  - **Miền 2 — High-Res 2D Visual Reasoning (`HR-Bench 4K/8K`, `V*Bench`):** chọn vùng cắt/phóng to theo lưới phân cấp (`2×2`, `4×4`, hoặc cây độ sâu 2).
- Tại mỗi bước $t < H_{\max}$ (ví dụ $H_{\max}=2$), chính sách $\pi_\theta(s_t)$ quyết định: **(1) dừng ngay (`STOP`)** và trả về đáp án từ phân phối logit hiện tại của VLM đóng băng $P_{\text{VLM}}(y \mid q, s_t)$, hoặc **(2) chọn hành động $a_t$** và trả chi phí prefill thực tế $c(s_t, a_t)$ (visual tokens & GPU wall-clock ms).

**Bài toán tối ưu hóa đa mục tiêu:** Tìm tập chính sách không bị trội (Pareto set) $\Pi^*$ cho:

$$\max_{\pi \in \Pi_{\text{GP}}} \Big(\, \mathrm{Acc}_{\text{val}}(\pi),\; -\mathrm{Tok}(\pi),\; -\mathrm{Lat}_{\text{HW}}(\pi),\; -\mathrm{Size}(\pi) \,\Big)$$

trong đó $\mathrm{Acc}$ là độ chính xác trả lời, $\mathrm{Tok}$ là số visual token trung bình tiêu thụ, $\mathrm{Lat}_{\text{HW}}$ là độ trễ GPU wall-clock đo thật trên từng phần cứng (T4 / A4000 / 3090 / B200), và $\mathrm{Size}$ là kích thước cây GP (tùy chọn kiểm soát bloat hoặc dùng double tournament).

---

## 2. Năm trụ cột KHÔNG THỂ THAY THẾ (chống lỗi "keyword glue")

Mỗi trụ cột đều là mắt xích cấu trúc có thể **ablate bật/tắt trực tiếp** trong bảng thực nghiệm:

| # | Trụ cột | Vai trò cấu trúc duy nhất | Hậu quả khi ablate bỏ trụ cột này |
|---|---|---|---|
| **1** | **Frozen Open VLM (`Qwen2.5-VL-3B` / `7B` BF16)** | Bộ cảm biến ngữ nghĩa và sinh phân phối đáp án (zero weight updates) | Không có năng lực trả lời đa phương thức & tín hiệu entropy/margin |
| **2** | **Embodied 3D (`PanoEnv`) + High-Res (`HR-Bench` / `V*Bench`)** | Môi trường mà *bằng chứng bị che khuất/rất nhỏ*, buộc agent phải thực hiện hành động tuần tự mới trả lời đúng | Tránh bẫy bài `2612.05322` (trên ảnh 2D dễ, thumbnail tĩnh đôi khi đã đủ!) |
| **3** | **Counterfactual Belief-Transition World Model $W_\psi$** | Mô hình ensemble nhẹ dùng **patch embeddings đã trả phí ở bước $t$** để dự đoán *phân phối đáp án kế tiếp và độ bất định* cho mọi hành động $a$ **trước khi trả chi phí gọi VLM** (nhìn trước phản thực 2 bước) | Agent vẫn biết *có nên nhìn thêm* (qua entropy hiện tại) nhưng **mù *nên quay/zoom hướng nào*** → sụt mạnh hiệu năng trên `PanoEnv` & `HR-Bench` |
| **4** | **Strongly-Typed Genetic Programming (GP)** | Biểu diễn chính sách dạng cây chương trình đọc hiểu được thay vì vector 3–6 ngưỡng (ngăn phản biện "grid search / BO là đủ") | Nếu rút về chính sách tuyến tính / ngưỡng cố định → mất khả năng diễn đạt luật `if-then-else` phi tuyến phụ thuộc đồng thời uncertainty + chi phí + dự đoán WM |
| **5** | **Shared Counterfactual Observation Tree + Population-Level Allocation** | Khi quần thể $\Pi$ chia sẻ chung các tiền tố $(q, s_t, a)$, thuật toán chỉ trả tiền cho **một lần gọi VLM trên nhánh làm giảm bất định chọn lọc Pareto của cả quần thể lớn nhất trên một đơn vị chi phí** | Quay về Vanilla NSGA-II / Racing rời rạc → lãng phí lớn ngân sách gọi VLM vì đánh giá lặp và không khai thác cấu trúc cây dùng chung |

> **Archive phụ (MAP-Elites Side Archive):** Lưu giữ các chiến lược đa dạng theo 2 trục hành vi `(mean_zoom_or_turn_depth, early_stop_rate)` để giải thích cơ chế chiến lược (ví dụ: chiến lược *skeptical-explorer* vs. *fast-stopper*) mà không làm rối bài toán Pareto chính.

---

## 3. Đặc tả Kỹ thuật Đóng góp EC Lõi

### 3.1. Mô hình Thế giới Chuyển trạng thái Niềm tin Phản thực (Counterfactual Belief-Transition World Model)

Thay vì chỉ làm bộ hồi quy vô hướng đoán "entropy giảm bao nhiêu" (dễ bị chê là surrogate tiện ích đơn giản), $W_\psi$ là một **ensemble $E$ mô hình nhẹ** ($E=5$ MLP / GBDT hoặc head nhỏ trên feature đông lạnh):

$$W_\psi\big(\phi(s_t),\, \mathbf{p}_t,\, a\big) \;\longmapsto\; \Big(\hat{\mathbf{p}}^{(e)}(y \mid q, s_{t+1}^{(a)}),\; \hat{g}^{(e)}_{t+1}\Big)_{e=1}^E$$

trong đó:
- $\phi(s_t)$ là pooled patch embeddings (từ bước nhìn hiện tại **đã trả phí rồi** — đặc biệt với lưới crop trên `HR-Bench` hoặc bản đồ góc nhìn lân cận trên `PanoEnv`),
- $\mathbf{p}_t = P_{\text{VLM}}(y \mid q, s_t)$ là phân phối xác suất các lựa chọn (A/B/C/D) hiện tại,
- Từ output ensemble, ta suy ra trực tiếp **3 tín hiệu phản thực giàu thông tin cho từng hành động $a$**:
  1. `wm_flip_prob(a)`: xác suất $\arg\max_y \hat{\mathbf{p}}(y\mid s_{t+1}^{(a)}) \neq \arg\max_y \mathbf{p}_t$,
  2. `wm_info_gain(a)`: kỳ vọng giảm entropy $H(\mathbf{p}_t) - \mathbb{E}_e[H(\hat{\mathbf{p}}^{(e)}_{t+1})]$,
  3. `wm_epistemic(a)`: độ bất đồng giữa các thành viên ensemble (Jensen-Shannon divergence).
- **Nhìn trước 2 bước (2-step imagined rollout):** với $H_{\max}=2$, có thể xấp xỉ giá trị kỳ vọng của chuỗi $(a_1, a_2)$ trước khi gọi VLM thật.

### 3.2. Văn phạm Strongly-Typed Genetic Programming (STGP)

| Kiểu (Type) | Tập Terminals | Tập Functions |
|---|---|---|
| `Scalar` | `entropy_now`, `top2_margin`, `max_prob`, `step_t`, `tokens_ratio`, `budget_rem`, `cost_next`, hằng số thực tiến hóa | `+`, `-`, `*`, `pdiv` (chia an toàn), `log1p`, `max`, `min`, `if_scalar(Bool, Scalar, Scalar)` |
| `ActionVec` | `wm_flip_prob`, `wm_info_gain`, `wm_epistemic`, `spatial_prior` (độ gần vùng attention/trung tâm), `unvisited_mask` | `vec_add`, `vec_sub`, `vec_scale(Scalar, ActionVec)`, `vec_mul`, `vec_div`, `vec_mask_visited` |
| `Bool` | `can_step` ($t < H_{\max}$), `has_budget` | `lt`, `gt`, `and`, `or`, `not` |
| `Action` *(root)* | `STOP` | `if_action(Bool_stop, STOP, argmax_valid(ActionVec))` |

*Kiểm soát độ phức tạp (Bloat Control):* Giới hạn chiều sâu cây $\le 6$, hoặc thêm `-Size(π)` làm mục tiêu phụ / *double tournament*.

### 3.3. Thuật toán Cốt lõi: Shared Counterfactual Observation Tree & Population-Level Allocation

Ý tưởng đột phá về EC: Trong đánh giá chính sách tuần tự trên VLM, **chi phí truy vấn không độc lập theo từng cá thể**! Hàng trăm chương trình GP trong quần thể sẽ đi qua cùng trạng thái $(q, s_0)$ và thường hỏi chung một vài hành động $(q, s_t, a)$ tiềm năng nhất.

```text
Input: Quần thể P chương trình GP, tập train Q, ngân sách truy vấn VLM thật B, World Model W_psi
Khởi tạo: Cây quan sát dùng chung T = {(q, s_0): cached_root(q) for q in Q}
Lặp khi tổng chi phí truy vấn thật < B:
  1. Với mỗi cá thể pi in P và câu hỏi q in Q:
       Mô phỏng pi trên cây T:
         - Nếu đường đi gặp nút ĐÃ MỞ trong T: đi tiếp miễn phí.
         - Nếu đường đi gặp nút CHƯA MỞ (q, s_t, a): dừng lại tại "nút biên" v = (q, s_t, a),
           ghi nhận pi in Dependents(v), và dùng W_psi gán phân phối hậu nghiệm
           cho (Acc(pi, q), Tok(pi, q), Lat(pi, q)).
  2. Xây dựng tập biên V = {v : Dependents(v) != empty}.
  3. Với mỗi nút biên v in V, ước lượng điểm phân bổ cấp quần thể:
       Score(v) = E[ Delta_ParetoUncertainty(P | observe(v)) ] / Cost(v)
     (cụ thể: giảm tổng entropy quan hệ trội cặp (pi, pi') trong P đối với
      các cá thể thuộc Dependents(v), xấp xỉ qua M mẫu Monte Carlo từ W_psi
      hoặc xác suất đổi trạng thái không bị trội trên mặt biên hiện tại).
  4. Chọn lô nút v* có Score(v*) cao nhất -> Gọi VLM thật -> Mở rộng T & ghi log chi phí.
  5. Cập nhật định kỳ W_psi bằng các chuyển trạng thái mới quan sát được (online calibration).
  6. Sau mỗi chu kỳ ngân sách: chạy chọn lọc NSGA-II (tôn trọng ràng buộc chỉ đưa
     các cá thể ĐÃ XÁC MINH trên đường đi thật vào Verified Pareto Archive) + lai ghép/đột biến STGP.
Output: Verified Pareto Front A* + MAP-Elites Strategy Archive.
```

> **Cam kết chống gian lận đánh giá (Anti-Leakage):** Dù trong thử nghiệm mô phỏng nhanh trên CPU ta dùng *full cache* đã thu thập trước để chạy được 10–20 seeds công bằng, **mọi nút chưa được bước 4 chọn mở đều bị che kín tuyệt đối khỏi thuật toán và khỏi quá trình fit $W_\psi$**. Ngoài ra, tập `test` hoàn toàn tách rời khỏi tập `train` và chỉ chấm **1 lần duy nhất** trên mặt biên cuối.

---

## 4. Đối chiếu Related Work (đã kiểm chứng đến 27/12/2026)

| Công trình | Năm / Venue / ID | Đóng góp chính | Khoảng trống mà `CF-ParetoVision` giải quyết |
|---|---|---|---|
| **PanoEnv** | `arXiv:2602.21992` (HF: `7zkk/PanoEnv`, GH: `7zk1014/PanoEnv`) | Benchmark 14.8K câu hỏi 3D toàn cảnh tương tác, train RL | RL đơn mục tiêu, phải train trọng số VLM, không có GP/Pareto & không có cây quan sát dùng chung |
| **FOVEA / S-BOED** | ICML 2026 (`arXiv:2605.01345`) | Active visual reasoning training-free theo Bayesian Optimal Experimental Design | Heuristic tuần tự 1 bước xấp xỉ, không tiến hóa chính sách, không mặt biên Accuracy–Token–Latency |
| **CropVLM / ZoomEarth** | CVPR 2026 | RL/GRPO học phóng to cho ảnh chi tiết / viễn thám | Tốn multi-GPU fine-tuning, 1 điểm trade-off cố định, hộp đen |
| **ZoomLynx** | 11/2026 (`arXiv:2611.40816`) | Học quyết định inspect–zoom–stop | Chính sách học có giám sát/RL, không đa mục tiêu GP giải thích được |
| **Rethinking Active Perception with Passive VLMs** | 12/2026 (`arXiv:2612.03306`) | Dùng VLM đóng băng tự dự đoán hệ quả hành động để khám phá và dừng | Prompting trực tiếp tốn chi phí VLM cho từng bước lập kế hoạch, không có WM nhẹ hay tiến hóa Pareto |
| **Look Again, Then Trust** | 12/2026 (`arXiv:2612.05322`) | Zoom theo câu hỏi không cần train trên đúng `Qwen2.5-VL-3B` & `7B` | Phát hiện **cổng dừng thích nghi của họ mang lại rất ít lợi ích** → tạo động lực trực tiếp cho cổng Go/No-Go của ta! |
| **MOAE** | 09/2026 (`arXiv:2609.05992`) | Tiến hóa agent bảo toàn Pareto không tham số | Không nhắm active embodied perception, không có counterfactual WM hay shared observation tree |
| **Multi-Objective Racing** | `arXiv:1406.4973` | Đua tranh thống kê đa mục tiêu | Cấp phát theo *từng cá thể độc lập*, không tận dụng **cây quan sát phản thực dùng chung** giữa các cá thể |

---

## 5. Bộ Benchmark, Baselines, Ablations & Kiểm định Thống kê

### 5.1. Dữ liệu & Mô hình
- **Miền 1 (Chính — Embodied 3D):** Subset phân tầng của `7zkk/PanoEnv` (Pilot: 200 câu; Full R6 trên B200: 1.000 câu, chia cố định 60% train / 20% val / 20% test theo scene ID để **không rò rỉ ảnh/cảnh**).
- **Miền 2 (Phụ — High-Res 2D):** `DreamMr/HR-Bench` 4K (Pilot: 200 câu; Full R6: 800–1.600 câu, + zero-shot transfer sang **HR-Bench 8K** & `craigwu/vstar_bench`!).
- **Mô hình:** `Qwen2.5-VL-3B-Instruct` **BF16** (mặc định trên 3090/B200) + **zero-shot transfer `3B -> 7B` BF16** (tuyệt đối không tiến hóa lại trên 7B).

### 5.2. Baselines bắt buộc
- **Nhóm VLM/ML:** Thumbnail/Single-View only · Full-Scan/All-Views · `ViCrop` (attention crop) · `FOVEA / S-BOED`-style greedy entropy/info-gain · `Look Again, Then Trust`-style heuristic gate · **Single-Objective GRPO/RL baseline** (chạy trên B200 ở R6 để chứng minh GP-EMO cho cả mặt biên Pareto không cần fine-tune).
- **Nhóm EC chuẩn GECCO:** Random Search · Weighted-Sum GA · CMA-ES trên chính sách tuyến tính · **Vanilla NSGA-II (no shared allocation)** · **Multi-Objective Racing (`1406.4973`)** · Model-Free GP (bỏ World Model).

### 5.3. Ablations bắt buộc
1. Bỏ *Counterfactual World Model* (chỉ giữ `entropy_now`, `top2_margin`).
2. Thay *2-step imagined rollout* bằng *1-step myopic*.
3. Bỏ *Shared-Tree Population Allocation* (chuyển về chọn ngẫu nhiên hoặc từng cá thể độc lập).
4. Thay *STGP* bằng vector 6 ngưỡng tối ưu bằng NSGA-II (chứng minh giá trị cấu trúc chương trình).
5. **Đa phần cứng (`T4` vs `A4000` vs `RTX 3090` vs `B200`):** Chứng minh mặt biên Accuracy–Latency thay đổi thực sự theo kiến trúc GPU khi dùng latency đo thật.

### 5.4. Chỉ số & Thống kê
- **Normalized Hypervolume (HV)** theo ngân sách truy vấn VLM thật (đường cong chính) và **Verified Test HV / IGD+**.
- **Wilson 95% CIs** cho độ chính xác tại các điểm ngân sách cố định.
- **10 paired seeds** (Full R6) + kiểm định **Wilcoxon signed-rank** & **Mann-Whitney U** với **Holm correction**, kèm báo cáo **paired question-level bootstrap CI**.
- **Oracle-vs-Reality calibration** của $W_\psi$ (AUROC flip, Brier score / ECE, sai số dự đoán entropy).

---

## 6. Top 4 Phản biện Khó nhất của Reviewer & Cách Khóa trước

1. ***"Active zooming ở `2612.05322` cho thấy cổng thích nghi chẳng hơn tĩnh bao nhiêu!"***
   - **Phòng thủ:** Đưa hẳn **`PanoEnv` (3D toàn cảnh)** làm miền chính nơi bằng chứng *vật lý không nằm trong khung nhìn đầu*, cộng thêm **cổng Go/No-Go R5** kiểm tra trực tiếp chênh lệch *Adaptive vs. Static matched-cost $\ge +3$ điểm* trên `HR-Bench` & `PanoEnv` trước khi cam kết.
2. ***"World Model của bạn chỉ là bộ hồi quy đoán entropy, không phải World Model thật."***
   - **Phòng thủ:** $W_\psi$ dự đoán **phân phối đáp án kế tiếp $\hat{P}(y\mid s_{t+1}^{(a)})$ + độ bất định ensemble** phục vụ *2-step counterfactual lookahead*, không chỉ 1 số vô hướng; thêm bảng ablation trực tiếp so sánh *distribution transition model* vs. *scalar entropy-drop regressor* vs. *model-free*.
3. ***"Sao không dùng grid search / CMA-ES trên vài ngưỡng cho nhanh?"***
   - **Phòng thủ:** Chạy bắt buộc **Weighted-Sum GA** và **CMA-ES trên chính sách tuyến tính**, chứng minh STGP khám phá ra các cấu trúc rẽ nhánh phi tuyến (in ra cây chương trình đọc hiểu được tốt nhất ngay trong paper!) có HV vượt trội.
4. ***"Cache chỉ đúng nếu trạng thái là Markovian — còn agent thật thì phụ thuộc lịch sử."***
   - **Phòng thủ:** Ghi rõ giả định **Markovian view-state representation** (thumbnail gốc + view hiện tại + tóm tắt niềm tin rời rạc) ngay trong phần *Methods* và chạy kiểm chứng **Live Replay** trực tiếp trên GPU cho các cá thể Pareto cuối cùng để xác nhận sai số thực thi $\approx 0$.

---

## 7. Cấu trúc dự kiến Bản thảo 8 trang ACM (GECCO 2027)

- **Trang 1:** Giới thiệu, Hình 1 minh họa sự khác biệt *Single-Point RL vs. Passive Full-Scan vs. `CF-ParetoVision` Shared-Tree Pareto Front* và đóng góp chính.
- **Trang 2:** Related Work & bảng phân biệt với `PanoEnv`, `FOVEA`, `Look Again Then Trust`, `ZoomLynx`, `MO-Racing`.
- **Trang 3–4:** Formulations (Budgeted Active Perception MDP, Counterfactual Belief-Transition World Model, STGP Grammar) & Thuật toán **Shared Counterfactual Observation Tree Allocation** (pseudocode + phân tích phức tạp).
- **Trang 5–6:** Thực nghiệm chính trên `PanoEnv` & `HR-Bench 4K` (đường cong HV theo query budget, mặt biên Accuracy–Tokens–Latency, bảng so sánh với RL/GRPO & VLM baselines, 10 seeds).
- **Trang 7:** Ablation toàn diện (5 trụ cột), **Cross-VLM (`3B→7B`) & `HR-Bench 8K` Zero-Shot Transfer**, **Multi-Hardware Latency Shift (`T4 / A4000 / 3090 / B200`)** và giải mã cây GP/MAP-Elites archive.
- **Trang 8:** Phân tích thất bại, giới hạn (Markovian state, chi phí thu thập ban đầu), Reproducibility & đường dẫn mã nguồn ẩn danh + AI disclosure.
