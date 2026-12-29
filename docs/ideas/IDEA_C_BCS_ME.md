# Idea C — `BCS-ME`: Bias-Calibrated Speculative MAP-Elites vs. Systematic VLM & World-Model Judge Hacking

- **Tên đầy đủ đề xuất:** *Bias-Calibrated Speculative MAP-Elites: Defeating Systematic Illusory Elites under VLM and World-Model Judges*
- **Track GECCO 2027:** **`EML`** *(chính — nối tiếp trực tiếp mạch Robust QD của Best Paper EML GECCO 2026 `QDHUAC`)* · phụ hợp `CS`
- **Từ khóa hội tụ:** Quality-Diversity (*MAP-Elites*) · Systematic Judge Hacking · Illusory Elites · Multi-Fidelity VLM / World-Model Judges · Residual Bias GP Calibration · Interleaved Grounding
- **Phần cứng Pilot (R1–R5):** **RTX A4000 (16 GB)** (chạy `Qwen2.5-VL-3B` draft & Synthetic/GP) + **cache Oracle `Qwen2.5-VL-7B` BF16** trích xuất từ **RTX 3090** (~2h)
- **Phần cứng Full Study (R6):** **Server B200 (192 GB BF16)** + **RTX 3090 / A4000** (chạy đầy đủ 10 seeds trên cả 3 miền, không lượng tử hóa oracle 7B)

---

## 1. Động lực & Điểm yếu cấu trúc được Khắc phục

Hàng loạt nghiên cứu cuối 2026 phơi bày một **cơn khủng hoảng của bộ chấm tự động (automated judges)**:
- **`GigaWorld-1` (`arXiv:2607.02642`):** trên 324.000 rollout thế giới robot, các chỉ số ổn định tĩnh như *Background Consistency* ($r=-0.45$) và *Interaction Quality* ($r=-0.11$) tương quan **âm** với hiệu quả chính sách thật.
- **`TwinTrial` (`arXiv:2612.26425`):** World Model phán sai 46.1% lượt thử thật bằng các *"clean false failures"* mà VLM judge lại tự tin nhất khi chấm sai.
- **`GridWM-Judge` (`arXiv:2611.13596`, NeurIPS 2026):** VLM judge vi phạm *State-Conditional Invariance (SCI)* ngay trên môi trường 2D MiniGrid.
- **`Self-Generated Feedback Destabilizes TTT` (`arXiv:2610.05076`):** nhịp xen kẽ dữ liệu thật (*interleaved grounding*) so với dồn cục (*clustered*) quyết định độ ổn định khi cập nhật vòng kín.

**Tại sao MAP-Elites đặc biệt nguy hiểm trước lỗi này?** Khác với nhiễu ngẫu nhiên trung bình không $\varepsilon$, sai lệch của VLM/World-Model judge có thành phần **tất định phụ thuộc ứng viên $b(x)$**:
$$\tilde{f}(x) = f(x) + b(x) + \varepsilon, \qquad \lim_{n \to \infty} \overline{\tilde{f}}_n(x) = f(x) + b(x) \neq f(x)$$

> **Khắc phục triệt để lỗ hổng "ngược độ trung thực" nhờ dàn RTX 3090 / B200:** Ở bản phác thảo ban đầu trong PDF, dùng VLM (đắt) để chấm MiniGrid (miễn phí) là ngược vai trò. Với **RTX 3090 / B200**, Idea C dùng **cặp đa độ trung thực THẬT SỰ**: draft judge rẻ (`Qwen2.5-VL-3B` 1-frame / World Model nhẹ) vs. oracle đắt (`Qwen2.5-VL-7B` full BF16 đa khung hình hoặc multi-episode stochastic rollout)!

---

## 2. Cơ sở Lý thuyết & Thuật toán `BCS-ME`

### 2.1. Hai Định đề Hình thức

- **Định đề 1 (Per-Cell Winner's Curse — Systematic Illusion Amplification):**
  Trong một ô hành vi $c$ của MAP-Elites nhận $K$ ứng viên có bias tất định độc lập xấp xỉ $b(x) \sim \mathcal{N}(0, \sigma_b^2)$ (hoặc phân bố sub-Gaussian phương sai $\sigma_b^2$) tách biệt khỏi fitness thật $f(x)$, quy tắc giữ $\arg\max$ theo $\tilde{f}(x)$ khiến kỳ vọng sai lệch của cá thể ưu tú (*elite bias*) tăng đơn điệu theo số lần đánh giá:
  $$\mathbb{E}\big[b(x_c^*)\big] = \Omega\big(\sigma_b \sqrt{2 \ln K}\big).$$
  Các phương pháp tái lấy mẫu cho nhiễu ngẫu nhiên (như cơ chế re-evaluation trong `Extract-QD`, `arXiv:2502.06585`) chỉ triệt tiêu được $\varepsilon$, **để nguyên hoàn toàn thành phần $\Omega(\sigma_b\sqrt{2\ln K})$**.

- **Định đề 2 (Illusory Elite Rate Bound under Bias-Residual GP):**
  Giả sử $b(x)$ là $L$-Lipschitz trong không gian liên hợp $(d(x), z(x))$ (behavior descriptor + đặc trưng độ tự tin của judge), với khoảng cách phủ (covering radius) $h$ từ tập điểm đã xác minh dưới ngân sách oracle $B$. Nếu `BCS-ME` chỉ chấp nhận elite bằng ngưỡng cận dưới đã hiệu chuẩn bias (LCB), thì tỷ lệ ô ưu tú ảo (*Illusory Elite Rate*)
  $$\mathrm{IER}(\mathcal{A}) = \frac{1}{|\mathcal{A}|} \sum_{c \in \mathcal{A}} \mathbf{1}\big[\tilde{f}(x_c) - f^*(x_c) \ge \tau\big]$$
  bị chặn trên bởi $O\big(L \cdot h + \sigma_{\mathrm{GP}}(B)\big)$ với xác suất cao. *(Sẽ chỉ rõ điều kiện regularity và kiểm chứng cả trường hợp vi phạm smoothness!)*

### 2.2. Kiến trúc Thuật toán `BCS-ME` (Bias-Calibrated Speculative MAP-Elites)

Dựa trên ẩn dụ *draft-then-verify* của speculative decoding (**draft** = fast biased judge, **verifier** = expensive oracle):

1. **Mô hình hóa Phần dư Bias ($\hat{b}_\psi$ — KHÔNG mô hình hóa trực tiếp $f$!):**
   Trên tập các điểm đã được oracle xác minh $\mathcal{D}_V = \{(x_j, \tilde{f}_j, f_j, z_j)\}$, fit một Gaussian Process (hoặc ensemble nhỏ) cho **phần dư sai lệch**:
   $$r_j = \tilde{f}(x_j) - f(x_j) \approx \hat{b}(d(x_j), z(x_j)) \pm \hat{\sigma}_b(d(x_j), z(x_j)).$$
   *(Điểm khác biệt cốt lõi với Multi-Fidelity GP / Co-Kriging chuẩn: $f$ có thể rất gồ ghề/rời rạc, nhưng bias của judge thường mượt hơn theo đặc trưng trình bày/hành vi/confidence $z$!)*
2. **Quy tắc Chấp nhận Đã hiệu chuẩn (Bias-Corrected LCB Admission):**
   Ứng viên $x$ (mới qua draft judge $\tilde{f}(x)$) được gán điểm thận trọng:
   $$f_{\mathrm{LCB}}(x) = \tilde{f}(x) - \hat{b}(x) - \beta \cdot \hat{\sigma}_b(x).$$
   Chỉ tạm đưa vào ô $c$ nếu vượt incumbent hiện tại theo tiêu chuẩn hiệu chuẩn.
3. **Phân bổ Ngân sách Kiểm chứng Suy đoán Xen kẽ (Interleaved Speculative Verification):**
   Thay vì kiểm chứng dồn cục cuối kỳ (*clustered*), sau mỗi chu kỳ $m$ ứng viên draft, cấp $v$ lượt oracle cho các ứng viên có **xác suất ô ảo** cao nhất:
   $$P\big(\text{illusion}(x) \mid \tilde{f}, \mathcal{A}\big) = \Phi\!\left(\frac{\tilde{f}(x) - f^*(A_c) - \tau}{\max(\hat{\sigma}_b(x), \epsilon)}\right)$$
   kết hợp cập nhật xen kẽ $\hat{b}_\psi$ và thanh lọc ngay lập tức mọi ô ưu tú ảo bị phát hiện (tránh sinh con lệch lạc!).

---

## 3. Đối chiếu Related Work (chính xác)

| Công trình | ID / Venue | Mối liên hệ & khác biệt |
|---|---|---|
| **Extract-QD** | `arXiv:2502.06585` | Khung tổng quát xử lý bất định QD bằng extraction/re-evaluation; khử nhiễu ngẫu nhiên $\varepsilon$ nhưng không mô hình hóa sai lệch tất định $b(x)$ phụ thuộc ứng viên. |
| **QDHUAC** | `arXiv:2604.20381` (GECCO 2026 Best Paper EML) | Distributional actor-critic cho Robust QD (value estimation không target network) — không giải quyết VLM/WM judge bias. |
| **GridWM-Judge / TwinTrial / GigaWorld-1** | `2611.13596` / `2612.26425` / `2607.02642` | Cung cấp bằng chứng thực nghiệm về lỗi hệ thống có cấu trúc của VLM/WM judges. |
| **Q-DIG / DreamTest** | `2603.12510` / `2610.04494` | Dùng QD + VLM hoặc RSSM World Model để red-team robot/DRL; `Q-DIG` chỉ rõ nút thắt surrogate/chi phí rollout. |
| **Self-Generated Feedback Destabilizes TTT** | `arXiv:2610.05076` (ICLR 2027) | Động lực trực tiếp cho cơ chế **interleaved vs. clustered grounding** trong cập nhật vòng kín. |

---

## 4. Ba Miền Benchmark (Không ngược Fidelity!)

| Miền | Draft Judge (rẻ) | Oracle Verifier (đắt) | Vai trò khoa học |
|---|---|---|---|
| **D1 — Synthetic Controlled Bias** *(CPU)* | $f(x) + b(x) + \varepsilon$ (quét biên độ $\sigma_b$, độ mượt $\ell$ và cả **ca lỗi bias nhiễu trắng không mượt!**) | $f(x)$ chính xác | Kiểm chứng trực tiếp Định đề 1 & 2, phát hiện biên giới thất bại trung thực của `BCS-ME` |
| **D2 — Real VLM Multi-Fidelity** *(3090/A4000)* | **`Qwen2.5-VL-3B-Instruct`** 1-frame / ảnh thu nhỏ (FP16) | **`Qwen2.5-VL-7B-Instruct` full BF16** đa khung hình *(trích xuất cache trên 3090/B200!)* hoặc consensus đa góc nhìn | Cặp đa độ trung thực **thật** trên kịch bản MiniGrid/Visual Scenario QD, không bị lỗi "đắt giả vờ rẻ" |
| **D3 — Cross-Judge / World-Model Generalization** *(R6)* | World Model nhẹ / VLM thứ 2 dự đoán kết cục | Multi-episode stochastic RL rollout oracle tốn kém | Chứng minh `BCS-ME` tổng quát hóa sang họ judge thứ hai |

---

## 5. Baselines, Ablations & Top 3 Phản biện

### Baselines bắt buộc
1. **Judge-Only MAP-Elites** *(phơi bày sụp đổ do illusory elites)*.
2. **Oracle-Only MAP-Elites** *(đồng ngân sách oracle — đi được rất ít thế hệ)*.
3. **Resampling / `Extract-QD`-style** *(chứng minh thực nghiệm Định đề 1: resampling không khử được bias tất định!)*.
4. **Multi-Fidelity GP / Co-Kriging over FITNESS** *(ĐỐI THỦ NGUY HIỂM NHẤT — phải chứng minh học residual bias $\hat{b}$ vượt học trực tiếp $f$!)*.
5. **Random Interleaved Verification** & **Clustered End-of-Run Verification** *(cùng ngân sách oracle)*.

### Ablations bắt buộc
- Bỏ Bias Model (chỉ giữ LCB ngẫu nhiên).
- Thay Speculative Verification bằng Uniform Verification.
- Bỏ tương quan trong không gian hành vi (chỉ học bias toàn cục = hằng số).
- Quét ngân sách oracle ($5\%, 10\%, 20\%, 30\%$) và độ mượt/biên độ bias (D1).
- **Ca thất bại trung thực (Failure Case):** khi $b(x)$ là nhiễu trắng không mượt theo descriptor, chứng minh `BCS-ME` suy biến êm về xấp xỉ Random Verification thay vì làm hỏng archive.

### Chỉ số & Thống kê
- **Verified QD-Score**, **Illusory Elite Rate ($\mathrm{IER}$)**, **Verified Coverage**, **Oracle Calls to Target**.
- **10 seeds** (R5 pilot: **3 seeds**), Wilson 95% CIs, Mann-Whitney U + Holm correction, biểu đồ **bản đồ nhiệt bias thực nghiệm (Empirical False-Positive Map)** của `Qwen2.5-VL-3B` vs `7B` ngay trên Hình 1/2!

### Top 3 Phản biện Khó nhất & Cách Phòng thủ
1. ***"Đây chỉ là Multi-Fidelity GP / Surrogate QD đổi tên."*** → Chạy trực tiếp baseline *Multi-Fidelity GP over fitness*; nhấn mạnh **Định đề 1** là chế độ lỗi mới và giải thích khi nào $\hat{b}$ mượt hơn $f$ (làm rõ trong Hình 1).
2. ***"Gridworld với VLM là bài toán đồ chơi."*** → Ground-truth kiểm chứng toàn diện là điều kiện cần để đo chính xác $\mathrm{IER}$; đo **bias thật phát sinh tự nhiên** giữa `3B` và `7B` BF16 (tuyệt đối không tự tiêm bias trên D2!) + thêm miền D3 cross-judge.
3. ***"Mô hình bias GP bị khép kín / tự biên tự diễn."*** → Quét toàn bộ dải correlation length $\ell$ và báo cáo trung thực điểm gãy khi bias mất tính mượt.

---

## 6. Cấu trúc dự kiến Bản thảo 8 trang ACM (GECCO 2027)

- **Trang 1–2:** Vấn nạn *Systematic Illusory Elites* trong VLM/WM Judges; Hình 1 minh họa Định đề 1 (*Resampling bất lực, Elite Bias tăng theo $\sqrt{2\ln K}$*); định vị chuẩn xác với `Extract-QD`, `QDHUAC`, `GridWM-Judge`, `TwinTrial`.
- **Trang 3–4:** Lý thuyết (*Proposition 1 & 2*), thuật toán `BCS-ME` (Residual Bias GP + LCB Admission + Interleaved Speculative Verification).
- **Trang 5–6:** Thực nghiệm **D1 (Synthetic)** xác nhận lý thuyết + **D2 (Real VLM `3B` vs `7B` BF16)** + bản đồ nhiệt lỗi thực nghiệm + đường cong Verified QD-Score & IER theo ngân sách oracle.
- **Trang 7:** **D3 (Cross-Judge)** + toàn bộ Ablation (gồm Clustered vs. Interleaved, MF-GP comparison & non-smooth failure case).
- **Trang 8:** Giới hạn, chi phí tái lập, gói mã nguồn ẩn danh + judge verdict cache, AI disclosure.
