# Idea D — `dLLM-Evo`: Native Evolutionary Operators for Masked Diffusion Language Models (`MaskCross-dLLM` & `EvoTeam-dLLM`)

- **Tên đầy đủ đề xuất:**
  - **Nhánh D1 (`MaskCross-dLLM`):** *Native Semantic Crossover via Partial Remasking and Bidirectional Repair in Masked Diffusion Language Models*
  - **Nhánh D2 (`EvoTeam-dLLM`):** *Evolving Marginal-Preserving Complementary Unmasking Teams for Masked Diffusion Language Models*
- **Track GECCO 2027:** **`EML` / `GA`** *(Nhánh D1)* · **`EML` / `EMO`** *(Nhánh D2)*
- **Từ khóa hội tụ:** Masked Diffusion LLMs (`LLaDA-8B`, `Dream-7B`) · Test-Time Scaling · Native Token-Level Genetic Crossover · Order-Space Diversity · Complementary Team Evolution
- **Phần cứng Pilot (R1–R5):** **RTX 3090 (24 GB native BF16)** *(ưu tiên — không bị sai số 4-bit và không rủi ro tràn FP16!)* + CPU T4 *(chạy tiến hóa subset D2 cực nhanh)*
- **Phần cứng Full Study (R6):** **Server B200 (192 GB BF16)** (chạy trọn vẹn cả `LLaDA-8B-Instruct` lẫn `Dream-v0-Instruct-7B` full BF16 với tốc độ cao!)

> **Cập nhật quan trọng từ dàn phần cứng:** Trên Tesla T4 (15 GB, không BF16), `LLaDA-8B-Instruct` phải chạy **4-bit NF4** (`6.63 GiB`, `6.1 seq-NFE/s` ở `L=128 b=8`, `3.2 seq-NFE/s` ở `L=256 b=8`), dễ gây nhiễu hiệu chuẩn xác suất token. Trên **RTX 3090 (24 GB)** và **B200 (192 GB)**, cả hai mô hình chạy **full native BF16** — loại bỏ hoàn toàn biến nhiễu lượng tử hóa!

---

## 1. Tại sao Masked Diffusion LLMs lại "sinh ra" cho Thuật toán Tiến hóa?

Với LLM tự hồi quy (Autoregressive, AR) sinh từ trái sang phải, **phép lai ghép (Crossover)** hai lời giải luôn là chắp vá nhân tạo (buộc phải prompt LLM viết lại — thực chất chỉ là đột biến bằng prompt). Ngược lại, **Masked Diffusion Language Models (dLLMs)** như `LLaDA-8B-Instruct` và `Dream-v0-Instruct-7B` (đều đã tải sẵn cục bộ!) sở hữu cơ chế **attention hai chiều + lặp unmasking/remasking**, mở ra **2 cơ chế EC gốc rễ** hoàn toàn bất khả thi trên AR LLM:

1. **Nhánh D1 (`MaskCross-dLLM`):** dLLM **tự nhiên là một toán tử lai ghép và vá lỗi cấp token** (*building-block-preserving crossover*)! Con sinh ra từ 2 cha mẹ chỉ tốn $k \in \{8, 16\}$ bước khử nhiễu thay vì $64\text{--}128$ bước sinh mới hoàn toàn.
2. **Nhánh D2 (`EvoTeam-dLLM`):** Thứ tự mở mặt nạ (*unmasking order*) là không gian đa dạng rời rạc khổng lồ — tiến hóa **đội hình $K$ thứ tự tương quan bù trừ bảo toàn phân bố biên** ("liệu 4 quỹ đạo bù trừ có mạnh ngang 16 quỹ đạo độc lập?").

---

## 2. Đặc tả Kỹ thuật 2 Nhánh

### 2.1. Nhánh D1 — `MaskCross-dLLM` (Trần Best Paper, Rủi ro Cao hơn)

**Cơ chế toán tử Lai ghép (Partial-Remasking Bidirectional Crossover):**
Cho hai lời giải cha mẹ $x^{(a)}, x^{(b)}$ có chiều dài/khối được căn chỉnh:
1. **Giữ lại khối đồng thuận (Consensus Building Blocks):** Tại các vị trí $i$ mà $x^{(a)}_i = x^{(b)}_i$ (trên bài toán cấu trúc vị trí) hoặc khớp qua *LCS / ranh giới mệnh đề* (trên CoT toán học), giữ nguyên token đồng thuận.
2. **Lai chọn lọc vùng bất đồng có độ tin cậy cao (Optional Confidence-Guided Inheritance):** Giữ thêm một tỷ lệ $\rho$ token/span không giao nhau từ cha mẹ $a$ hoặc $b$ (xen kẽ theo block có cấu trúc) có log-prob cao nhất.
3. **Partial Remasking:** Thay toàn bộ các vị trí xung đột/bất đồng/độ tin cậy thấp còn lại bằng `[MASK]`.
4. **Bidirectional Denoising Repair:** Chạy đúng $k \in \{8, 16\}$ bước khử nhiễu hai chiều bằng dLLM đóng băng để tự động vá liền mạch cá thể con $x^{(\text{child})}$ — **không cần prompt LLM viết lại và không cần PRM rời!**

**Giả thuyết sát thủ (*Two-Parent Rescue Hypothesis*):**
> Với cặp **hai cha mẹ ĐỀU SAI** $(x^{(a)}, x^{(b)})$, `MaskCross-dLLM` sinh ra cá thể con **ĐÚNG** với tỷ lệ cao hơn có ý nghĩa thống kê so với:
> 1. Lấy mẫu độc lập (Best-of-N / `OSE`) ở **cùng ngân sách NFE** ($k$ bước/ứng viên),
> 2. **Single-Parent Remasking Mutation** (chỉ che mặt nạ ngẫu nhiên/độ tin cậy thấp của 1 cha mẹ rồi vá $k$ bước — cùng tỷ lệ mask và cùng $k$!),
> đồng thời chứng minh định lượng **kế thừa kép (Dual-Parent Inheritance)**: phần lớn các khối đúng của con lấy thực sự từ **cả cha lẫn mẹ** (chứ không phải sinh lại từ đầu!).

**Phòng thủ bẫy căn chỉnh & fitness:**
- **Miền chính (căn chỉnh vị trí tự nhiên + chấm tự động tuyệt đối):** `4×4 & 6×6 Sudoku`, `Countdown / 24-Game`, và `Grid Path / Graph Constraint` — mỗi vị trí token là một "gen" ngữ nghĩa thật sự!
- **Miền phụ (tự do ngôn ngữ):** `GSM8K` (căn chỉnh LCS/bước tính + chọn lọc verifier-free bằng majority vote / self-confidence ở test time để tránh bị phản biện *"gian lận bằng oracle"*).

### 2.2. Nhánh D2 — `EvoTeam-dLLM` (Cân bằng Tuyệt vời, Tốc độ Cao)

Kết hợp trực tiếp **`OSE` (`arXiv:2612.30508`, 12/2026)** và **`QuasiMoTTo` (`arXiv:2607.01179`, 07/2026)**:

- **Câu hỏi nghiên cứu:** *"Thuật toán tiến hóa có thể chọn/tạo ra một đội hình $K$ thứ tự unmasking bù trừ nhau khiến **4 quỹ đạo dLLM tương quan đạt hiệu quả ngang 16 quỹ đạo độc lập** không?"*
- **Cơ chế EC 2 giai đoạn cực nhanh:**
  1. **Giai đoạn GPU (1 lần duy nhất):** Dùng **RTX 3090 / B200** (BF16) sinh ngân hàng $M$ (ví dụ $M=64$) quỹ đạo ứng với $M$ mẫu nhiễu thứ tự (*Plackett-Luce / Gumbel order perturbations* $\omega_1, \dots, \omega_M$) trên tập câu hỏi train/val cho `LLaDA-8B-Instruct` & `Dream-v0-Instruct-7B`.
  2. **Giai đoạn CPU (vài phút cho 20 seeds!):** Dùng EMO / QD / Subset EA trên 20 CPU threads để tiến hóa đội hình con $S \subset \{1, \dots, M\}, |S|=K$ tối đa hóa **Pass@$K$ & Majority-Vote Accuracy** (giảm tương quan lỗi cặp giữa các thành viên), **bảo toàn phân bố biên đồng nhất (marginal-preserving)** bằng phép hoán vị ngẫu nhiên / ràng buộc độ phủ đối xứng trên từng vị trí thứ tự.
  3. **Kiểm chứng tổng quát (Out-of-Sample & Cross-Model):** Đánh giá các tham số/chiến lược tạo đội hình tiến hóa được trên **tập test mới, hạt giống nhiễu mới**, và chuyển giao chéo **`LLaDA-8B` $\leftrightarrow$ `Dream-7B`**.

---

## 3. Đối chiếu Related Work & Chứng minh Không bị Scoop (27/12/2026)

| Công trình | ID / Venue | Đóng góp chính | Khoảng trống mà `dLLM-Evo` chiếm lĩnh |
|---|---|---|---|
| **Escaping Confidence Trap (Evolutionary Decoding)** | `arXiv:2608.00605` (08/2026) | Step-wise selection + block-wise logit perturbation cho LLaDA 2.0 | **Không có phép lai 2 cha mẹ** (chỉ đột biến/nhiễu logit từng block đơn lẻ) |
| **Reward-Guided Stitching** | `arXiv:2602.22871` (02/2026) | Lấy mẫu nhiều chuỗi rồi dùng PRM rời chấm điểm, ghép văn bản thô & gọi bộ giải riêng | Không dùng cơ chế **partial-remasking bidirectional denoising nội tại**, phụ thuộc PRM ngoài |
| **OSE: Sample the Order, Not the Token** | `arXiv:2612.30508` (12/2026, Mila/MSR) | Lấy mẫu độc lập thứ tự unmasking để scale test-time | Không có lai ghép (D1) và không có **đội hình tương quan bù trừ** (D2) |
| **QuasiMoTTo** | `arXiv:2607.01179` (07/2026, Stanford) | Quasi-Monte Carlo test-time scaling cho AR LLM | Chưa áp dụng cho không gian **thứ tự unmasking của dLLM** & tiến hóa đội hình |
| **UnMaskFork** | ICML 2026 | MCTS trên nhánh unmasking tất định | Tìm kiếm cây từ đơn gốc, không lai ghép quần thể 2 cha mẹ |
| **ReMaRL / Frequency-Aware Remasking / Unmasking Policy** | `2611.22576` / `2611.10486` / `2610.31576` | RL học controller, tần suất remask, phân tích biên NFE-Acc | Không phải lai ghép token (D1) hay đội hình thứ tự bù trừ (D2) |

*(Ghi chú: không theo đuổi hướng `N1-a` GP evolving symbolic unmasking rules làm hướng chính vì `2611.22576` và `2610.31576` đã áp sát — chỉ xem như baseline tham khảo).*

---

## 4. Baselines, Ablations & Lưu ý Kỹ thuật

### Baselines
- **D1 (`MaskCross-dLLM`):** Matched-NFE Independent Resampling (Best-of-N) · Matched-NFE `OSE` · **Single-Parent Remasking Mutation** (cùng mask ratio & $k$ repair steps) · Random Span Masking Crossover · Naive Text Concatenation.
- **D2 (`EvoTeam-dLLM`):** Random $K$-subset (i.i.d. OSE) · Antithetic Order Sampling · Greedy Diversity / Determinantal Selection (DPP/submodular) · Full $M$-sample reference.

### Ablations bắt buộc
- Tỷ lệ mask & số bước sửa $k \in \{4, 8, 16, 32\}$.
- Consensus-only vs. Confidence-guided hybrid inheritance (chặn nghi vấn "consensus-only thực chất chỉ là mutation").
- Thống kê **Dual-Parent Inheritance** (phần % token đúng kế thừa riêng từ cha, riêng từ mẹ, và do repair sinh mới).
- Chuyển giao chéo `LLaDA-8B` $\leftrightarrow$ `Dream-7B` (kiểm tra lỗi NaN/precision trên BF16 vs. 4-bit!).
- Giữ **MAP-Elites** làm tùy chọn phụ *chỉ sau khi* phép lai D1 chứng minh thắng rõ ở *Two-Parent Rescue*.

---

## 5. Top 3 Phản biện Khó nhất & Cách Phòng thủ

1. ***"Consensus-only crossover thực chất chỉ là đột biến 1 cha mẹ (tắt vùng xung đột rồi lấy mẫu lại)!"*** → **Bắt buộc đo:** (a) tỷ lệ *Two-Parent Rescue* cao hơn *Single-Parent Mutation* cùng mask ratio & cùng $k$, (b) **Dual-Parent Inheritance** chứng minh con lấy khối đúng từ **cả hai** cha mẹ (vượt xác suất ngẫu nhiên), và (c) so sánh *structured block crossover* vs *consensus-only*.
2. ***"Trên bài toán tự do như GSM8K, hai cha mẹ lệch vị trí token nên crossover vô nghĩa."*** → Định vị rõ bài toán cấu trúc (`Sudoku`, `Countdown`, `Grid Path`) làm lõi chứng minh; trên `GSM8K` dùng căn chỉnh LCS/mệnh đề + chọn lọc không cần oracle (majority vote / self-confidence).
3. ***"Đo trên 4-bit làm méo calibration xác suất token!"*** → **Khóa hẳn trên `RTX 3090` / `B200` full native BF16** cho mọi số liệu báo cáo chính! Số đo 4-bit T4 chỉ dùng để kiểm tra code/debugging.

---

## 6. Cấu trúc dự kiến Bản thảo 8 trang ACM (GECCO 2027)

- **Trang 1–2:** Tại sao AR LLM thất bại ở genetic crossover còn dLLM mở ra toán tử gốc (Hình 1: minh họa `MaskCross` hoặc `EvoTeam` *"4 = 16"*); đối chiếu `2608.00605`, `2602.22871`, `2612.30508`, `2607.01179`.
- **Trang 3–4:** Định nghĩa hình thức toán tử (`MaskCross` + Dual-Parent Inheritance metric; hoặc `EvoTeam` + Marginal-Preserving Subset Evolution).
- **Trang 5–6:** Kết quả chính (10 seeds BF16) trên `Sudoku`, `Countdown`, `Grid Path` & `GSM8K` (cả `LLaDA-8B` và `Dream-7B`); đường cong *Two-Parent Rescue* / *Pass@$K$ vs. NFE*.
- **Trang 7:** Ablation toàn diện, phân tích kế thừa building-block & chuyển giao chéo model.
- **Trang 8:** Giới hạn, chi phí GPU BF16 thật, mã nguồn ẩn danh + trajectory cache, AI disclosure.
