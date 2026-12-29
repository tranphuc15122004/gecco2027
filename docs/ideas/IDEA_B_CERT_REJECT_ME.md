# Idea B — `CertReject-ME`: Certified Early Rejection in MAP-Elites with Partially Observed Fitness and Behavior Descriptors

- **Tên đầy đủ đề xuất:** *Certified Early Rejection in MAP-Elites with Partially Observed Fitness and Behavior Descriptors* *(Ứng dụng: Evolutionary Stress Testing of Vision-Language Judges & Finite-Panel Controllers)*
- **Track GECCO 2027:** **`L4EC`** *(chính — Learning for Evolutionary Computation: surrogate-assisted & multi-fidelity EC)* · phụ hợp `EML`
- **Từ khóa hội tụ:** Quality-Diversity (*MAP-Elites*) · Speculative Verification · VLM Judge Stress-Testing (`GridWM-Judge`) · Exact Archive Equivalence · Tight Cell-Conditioned Upper Bounds · Surrogate-Guided Evaluation Ordering
- **Phần cứng Pilot (R1–R5):** **Local Tesla T4 (15 GB FP16)** + CPU *(chạy 100% cục bộ, $0 API)*
- **Phần cứng Full Study (R6):** **Local Tesla T4** (~40–43h GPU đã tính từ microbenchmark thật) hoặc tăng tốc **~5–10×** trên **RTX 3090 / B200** để mở rộng sang judge thứ 2 (`Qwen2.5-VL-7B` BF16)

---

## 1. Ý tưởng Đột phá & Sự đảo ngược Vai trò Fidelity "Đúng bản chất"

Khi stress-test các **VLM Judges** trên môi trường mô phỏng như `MiniGrid` (`GridWM-Judge`, `arXiv:2611.13596`), một sai lầm phổ biến là dùng VLM (rất đắt) làm surrogate cho 1 lượt rollout simulator (rất rẻ — hàng nghìn bước/giây trên CPU). **`CertReject-ME` đảo ngược lại đúng thực tế vật lý**:

- **Simulator ground-truth là MIỄN PHÍ** (cung cấp nhãn nhị phân $y_i \in \{0,1\}$ cho $K$ quỹ đạo đã định sẵn).
- **VLM Judge $J$ mới chính là đối tượng kiểm thử ĐẮT ĐỎ** (cần phát hiện các phép biến đổi trình bày bảo toàn ngữ nghĩa làm VLM chấm sai — vi phạm *State-Conditional Invariance*).
- **Tích hợp tư duy *Speculative Decoding*:** Dùng một **mô hình dự đoán rẻ và *có thể bị sai lệch tùy ý*** (*ordering surrogate*) để quyết định **thứ tự đánh giá** các mẫu $i \in \{1,\dots,K\}$, nhưng để một **chứng chỉ toán học tất định** quyết định **bác bỏ sớm và cập nhật kho lưu trữ MAP-Elites**.

> **Slogan khoa học:** *"Để định lý và toán tử archive là lý do bài báo xứng đáng Clear Accept; để VLM Judge Hacking là lý do cộng đồng AI muốn đọc bài."*

---

## 2. Công thức hóa Bài toán & Ba Định lý Có thể Chứng minh

### 2.1. Thiết lập hình thức

Xét một tập kiểm thử (panel) cố định gồm $K$ mẫu có nhãn nhị phân $(s_i, y_i)$ với $y_i \in \{0, 1\}$, được phân hoạch thành $G$ nhóm tác vụ rời nhau $P_1, \dots, P_G$ với kích thước $K_g = |P_g|$, $\sum_{g=1}^G K_g = K$ (ví dụ: $G=2$ họ tác vụ MiniGrid, $K_1 = K_2 = 16$, $K = 32$).

Mỗi cá thể (genome) $x$ là một phép biến đổi trình bày bảo toàn ngữ nghĩa (bố cục khung hình, tách/ghép panel, tỉ lệ hiển thị, viền/padding, màu nền phụ, định dạng văn bản chú thích — tuyệt đối loại bỏ phép biến đổi làm mất bằng chứng). Gọi $j_i(x) = J(x, s_i) \in \{0, 1\}$ là phán quyết nhị phân của VLM judge trên mẫu $i$.

- **Fitness (mức độ phơi bày lỗi):**
  $$f(x) = \frac{1}{K} \sum_{i=1}^K \mathbf{1}\big[j_i(x) \neq y_i\big] \in [0, 1]$$
- **Behavior Descriptor (chữ ký thiên lệch theo nhóm):**
  $$b(x) = \big(\hat{p}_1(x), \dots, \hat{p}_G(x)\big), \qquad \hat{p}_g(x) = \frac{1}{K_g} \sum_{i \in P_g} j_i(x)$$
  được rời rạc hóa thành ô lưu trữ (cell) $c = \phi(b(x)) \in \mathcal{C}$ trên lưới đều (ví dụ $4\times 4$ với $K_1=K_2=16$).

*Điểm mấu chốt:* Sau khi mới đánh giá một tập con $S \subset \{1,\dots,K\}$ các mẫu, **cả fitness $f(x)$ lẫn ô lưu trữ đích $c$ đều chưa xác định**, nhưng chúng **ràng buộc đại số chặt với nhau** qua biến dự đoán $j_i(x)$!

### 2.2. Dẫn xuất Cận trên Khớp nối Chặt $U_c(x)$

Tại trạng thái đánh giá một phần $S$, ta duy trì cho từng nhóm $g$:
- $e = \sum_{i \in S} \mathbf{1}[j_i(x) \neq y_i]$: tổng số lỗi đã quan sát,
- $p_g^{\text{obs}} = \sum_{i \in S \cap P_g} j_i(x)$: số dự đoán dương tính đã quan sát trong nhóm $g$,
- $r_g = |P_g \setminus S|$: số mẫu còn lại chưa đánh giá trong nhóm $g$,
- $n_g^- = \sum_{i \in P_g \setminus S} \mathbf{1}[y_i = 0]$: số nhãn **âm** ($y_i=0$) còn lại (biết trước miễn phí!),
- $n_g^+ = r_g - n_g^-$: số nhãn **dương** ($y_i=1$) còn lại.

Với một ô ứng viên $c = (c_1, \dots, c_G) \in \mathcal{C}$, gọi $I_g(c) \subseteq [0, r_g] \cap \mathbb{Z}$ là **khoảng số dự đoán dương tính thêm vào $k_g$ khả thi** sao cho $\phi_g\big((p_g^{\text{obs}} + k_g)/K_g\big) = c_g$. Tập các ô có thể đạt tới là:
$$\mathcal{C}_{\mathrm{reachable}}(x) = \big\{ c \in \mathcal{C} : \forall g,\; I_g(c) \neq \emptyset \big\}.$$

Bây giờ, nếu trong nhóm $g$ ta chọn đúng $k_g \in I_g(c)$ mẫu còn lại gán dự đoán $j_i = 1$ (và $r_g - k_g$ mẫu gán $j_i = 0$), gọi $a_g$ là số nhãn âm bị gán $1$ (false positives) và $d_g$ là số nhãn dương bị gán $0$ (false negatives). Vì:
- $a_g \le \min(k_g, n_g^-)$, $d_g \le \min(r_g - k_g, n_g^+)$, và
- Tổng lỗi tối đa trong nhóm $g$ đạt được khi **tối đa hóa** $a_g + d_g$ với ràng buộc $k_g = a_g + (n_g^+ - d_g)$ — suy ra:
  $$\max (a_g + d_g) = \min(k_g, n_g^-) + \min(r_g - k_g, r_g - n_g^-) = r_g - |k_g - n_g^-|$$
  *(bởi nếu $k_g \ge n_g^-$ thì $a_g^{\max} = n_g^-, d_g^{\max} = r_g - k_g \Rightarrow \text{tổng} = r_g - (k_g - n_g^-)$; đối xứng nếu $k_g < n_g^-$)*.

Tối đa hóa theo $k_g \in I_g(c)$ thu được **cận trên chặt và đạt được (tight & attainable)** cho fitness của $x$ nếu $x$ rơi vào ô $c$:

$$U_c(x) = \frac{e + \sum_{g=1}^G \Big[ r_g - \operatorname{dist}\big(n_g^-,\, I_g(c)\big) \Big]}{K}$$

trong đó $\operatorname{dist}(n_g^-, I_g(c)) = \min_{k \in I_g(c)} |k - n_g^-|$. *(Trong đó nếu $n_g^- \in I_g(c)$ thì $\operatorname{dist}=0$, tức đạt tối đa toàn bộ $r_g$ lỗi!)*

### 2.3. Quy tắc Bác bỏ Sớm có Chứng chỉ

Quy ước ô trống có incumbent $f(A_c) = -\infty$ và khi hòa ($f(x) = f(A_c)$) thì giữ nguyên incumbent cũ. **Bác bỏ ngay ứng viên $x$** khi và chỉ khi:

$$\boxed{\forall c \in \mathcal{C}_{\mathrm{reachable}}(x) : \quad U_c(x) \le f(A_c)}$$

*(Chú ý: nếu có bất kỳ ô reachable nào đang trống, $f(A_c)=-\infty$ nên không thể bác bỏ — tự động đảm bảo giữ nguyên khả năng khám phá ô mới!)*

### 2.4. Ví dụ trực quan vì sao `CertReject-ME` đánh bại Scalar Racing mạnh

Giả sử $K=32$ ($K_1=K_2=16$, mỗi nhóm cân bằng 8 dương + 8 âm), đã chấm xong $16$ mẫu ($8$ mẫu/nhóm), $e=2$, $p_1^{\text{obs}}=p_2^{\text{obs}}=4$, còn lại $r_1=r_2=8$ ($n_1^-=n_2^-=4$):
- **Cận vô hướng (Scalar upper bound):** $(2 + 8 + 8)/32 = 18/32 = 0.5625$. Nếu ô yếu nhất còn reachable có incumbent $0.45$, **Scalar Racing bị kẹt hoàn toàn**, buộc chạy tiếp.
- **Cận khớp nối $U_c(x)$:** Với ô cực đoan *"đoán Yes liên tục"* (bin `3`, cần tổng $\ge 12/16$ dương tính nên $I_g = \{8\}$), khoảng cách $\operatorname{dist}(4, \{8\}) = 4$, nên trần lỗi của ô `(3,3)` chỉ là $(2 + 4 + 4)/32 = 10/32 = 0.3125 \le 0.45$ và ô biên `(2,3)` chỉ là $(2 + 8 + 4)/32 = 14/32 = 0.4375 \le 0.45$ → **loại các ô biên ngay!** Nếu các ô trung tâm có incumbent cao (`(2,2): 0.58`, `(1,2),(2,1): 0.54`, `(1,1): 0.51`) thì **bác bỏ ngay cả ứng viên $x$** khi mới đi nửa đường!

### 2.5. Ba Định lý chính

1. **Định lý 1 (Soundness & Tightness):** Với mọi trạng thái một phần $S$ và mọi ô $c \in \mathcal{C}_{\mathrm{reachable}}(x)$, tồn tại một vector phán quyết còn lại khả thi $j_{P\setminus S} \in \{0,1\}^{|P\setminus S|}$ đưa $x$ vào ô $c$ và đạt đúng $f(x) = U_c(x)$. Do đó $U_c(x)$ là cận trên chặt nhất có thể xét chỉ theo thông tin $(e, p_g^{\text{obs}}, n_g^-, r_g)$, và quy tắc bác bỏ không bao giờ loại nhầm ứng viên vượt incumbent. *(Đã kiểm chứng vét cạn trên **114.687 trường hợp nhị phân** với **0 sai lệch**; cần viết chứng minh hình thức đầy đủ + unit test tự động trong `test/`).*
2. **Định lý 2 (Exact Archive Equivalence):** Dưới đánh giá tất định, cùng chuỗi ngẫu nhiên sinh ứng viên (proposal RNG) và cập nhật archive tuần tự, `CertReject-ME` sinh ra **quỹ đạo archive giống hệt 100%** với Exhaustive MAP-Elites sau từng bước chèn.
3. **Định lý 3 (Complete Bias Immunity):** Mọi mô hình dự đoán thứ tự đánh giá (*ordering surrogate*) dù sai lệch có hệ thống hay bị đối kháng tùy ý **không thể làm sai lệch archive** — sai số của surrogate chỉ ảnh hưởng đến số bước đánh giá phải trả, hoàn toàn miễn nhiễm với *illusory elites*.

---

## 3. Thuật toán Mở rộng cho GPU Batching & Speculative Ordering

1. **Lightweight Ordering Surrogate:** Một mô hình Logistic Regression hoặc GBDT nhỏ dự đoán $P(j_i(x) = y_i \mid x, s_i)$ (hoặc độ khó phân biệt lỗi) từ đặc trưng biến đổi trình bày + lịch sử đã quan sát. Tại mỗi bước, chọn mẫu chưa đánh giá có **kỳ vọng làm co tập ô cạnh tranh** $\big|\{c \in \mathcal{C}_{\mathrm{reachable}} : U_c(x) > f(A_c)\}\big|$ lớn nhất.
2. **Dynamic Candidate Batching:** Trên GPU (như Tesla T4 ở `batch=8`, đạt **13.55 img/s** so với **9.72 img/s** ở `batch=1`), duy trì hàng đợi $B$ ứng viên đang đánh giá song song; mỗi khi một ứng viên bị chứng chỉ bác bỏ, lập tức rút nó ra khỏi lô và thế chỗ bằng ứng viên mới (giữ nguyên thứ tự cập nhật archive logic để bảo toàn Định lý 2!).

---

## 4. Đối chiếu Related Work (chính xác hóa, tránh sai trích dẫn)

| Công trình | ID / Venue | Cách trích dẫn chính xác & khác biệt |
|---|---|---|
| **Extract-QD** | `arXiv:2502.06585` | Khung tổng quát xử lý đánh giá bất định trong QD bằng tái đánh giá/trích xuất. *Không tuyên bố Extract-QD chỉ giả định nhiễu 0-mean* — nhấn mạnh rằng tái lấy mẫu khử được nhiễu ngẫu nhiên $\varepsilon$ nhưng không khử được sai lệch tất định phụ thuộc ứng viên $b(x)$, và `CertReject-ME` giải một bài toán khác (bác bỏ sớm **bảo toàn chính xác** dưới đánh giá tất định từng phần). |
| **QDHUAC** | `arXiv:2604.20381` (GECCO 2026 Best Paper EML) | Phương pháp *distributional value estimation without target networks* (actor-critic) cho Robust QD. Khác hoàn toàn về bài toán và cơ chế. |
| **GridWM-Judge** | `arXiv:2611.13596` (NeurIPS 2026; GH: `xinyuw922-pixel/Towards-Reliable-VLM-Judges`) | Chứng minh VLM Judge vi phạm *State-Conditional Invariance (SCI)* trên MiniGrid → cung cấp động lực thực nghiệm và bộ quỹ đạo gốc. |
| **QD Stress Tests for PRMs** | `arXiv:2608.08008` | Dùng MAP-Elites stress-test Process Reward Models & phân tích giới hạn chứng nhận Lipschitz sau khi tìm archive. Khác: ta chứng nhận **từng phép bác bỏ ứng viên trong lúc tìm kiếm** để cắt chi phí đánh giá. |
| **DSAGE / BOP-Elites** | `arXiv:2206.04199` / `arXiv:2307.09326` | Surrogate-assisted QD xấp xỉ (không bảo đảm equivalence, chịu ảnh hưởng nếu surrogate bị bias). |

---

## 5. Bộ Benchmark, Ngân sách T4 & Baselines

### 5.1. Bốn miền thực nghiệm
1. **Benchmark A (MiniGrid Real VLM):** `DoorKey + LavaGap` ($K=32$, 16 mẫu/nhóm cân bằng 8 dương + 8 âm), judge `Qwen2.5-VL-3B-Instruct` FP16 (forced binary logit Yes/No).
2. **Benchmark B (MiniGrid Real VLM):** `KeyCorridor + MultiRoom` (cùng cấu hình).
3. **Synthetic Controlled Judge:** Tỷ lệ lỗi tương quan & độ thiên lệch surrogate tùy chỉnh (chạy CPU cực nhanh, quét độ phân giải lưới `4×4`, `6×6`, `8×8` và panel `K=16, 32, 64`).
4. **Miền CPU Độc lập (chặn phản biện "thiết kế descriptor riêng cho định lý"):** Stress-test bộ phân loại nhị phân hoặc finite-panel controller trên hai phân bố tác vụ thực tế (chạy hoàn toàn bằng CPU).

*Cấu hình tìm kiếm:* 8–12 tham số rời rạc bảo toàn ngữ nghĩa; toán tử uniform crossover + bounded mutation + local VNS; **512 ứng viên/run**, **10 paired independent seeds** (R5 pilot: **3 seeds**).

### 5.2. Ước lượng Ngân sách GPU trên Tesla T4 (đã neo bằng đo thật)
- Đo thật `Qwen2.5-VL-3B-Instruct` FP16: **9.72 img/s** (`b=1`), **13.55 img/s** (`b=8`), peak **7.22 GiB**.
- Bảo thủ lấy **8 evals/s** (tính cả tiền xử lý ảnh & scheduling):
  - 1 luồng exhaustive (`2 benchmarks × 10 seeds × 512 × 32 = 327.680 evals`) = **11.4 giờ GPU T4**.
  - Mọi phương pháp **exact-equivalent** replay offline trên cache = **<1 giờ CPU** (giấu chặt mọi nút chưa yêu cầu!).
  - 2 luồng tìm kiếm phân kỳ (approximate baselines) = **22.8 giờ GPU T4**.
  - Held-out validation + đo live end-to-end wall-clock = **5–8 giờ GPU T4**.
  - **Tổng Full R6 trên 1 T4: ~40–43 giờ GPU (~2 ngày)**. *(R5 Pilot 3 seeds chỉ cần ~8–12 giờ T4.)*

### 5.3. Baselines & Ablations bắt buộc
- **Exhaustive MAP-Elites** *(tham chiếu exact)*
- **Scalar Upper-Bound Racing over reachable cells** *(ĐỐI THỦ QUAN TRỌNG NHẤT — dùng cùng thứ tự đánh giá!)*
- **Fixed-budget partial evaluation** *(naive multi-fidelity)*
- **Surrogate-assisted MAP-Elites (`DSAGE`-style)** *(xấp xỉ, cho phép đo lỗi sai lệch archive)*
- **Joint Certificate + Random order** *(tách riêng đóng góp của cận trên)*
- **Joint Certificate + Learned order** *(phương pháp đầy đủ)*
- **Joint Certificate + Deliberately Biased / Adversarial order** *(kiểm chứng Định lý 3)*

**Chỉ số báo cáo:** Khẳng định bằng nhau tuyệt đối của archive sau mỗi lần chèn (`Exact Equality Rate = 100%`), % số lượt VLM tiết kiệm (đặc biệt **phải báo chênh lệch trực tiếp so với Scalar Racing!**), wall-clock speedup thật (tính cả overhead surrogate), Verified QD-score theo ngân sách, held-out judge error & coverage, paired effect sizes + 95% CIs.

---

## 6. Top 3 Phản biện Khó nhất & Cách Phòng thủ

1. ***"Đây chỉ là early stopping tầm thường gắn mác QD."*** → Chứng minh *tightness* (tồn tại ca hoàn thành đạt đúng $U_c$), chỉ rõ vùng mà mọi scalar bound đều bất lực nhưng $U_c$ bác bỏ ngay, và **bắt buộc tiết kiệm thêm $\ge 10\text{--}15\%$ so với Scalar Racing có cùng thứ tự** (Kill Criterion).
2. ***"Behavior descriptors được dựng riêng cho định lý."*** → Thêm **miền CPU độc lập** (classifier/controller panels), quét nhiều độ phân giải lưới & kích thước panel $K$, và phát biểu rõ giả định áp dụng (tổ hợp chỉ tiêu rời rạc/tuyến tính theo nhóm) lẫn giới hạn mở rộng.
3. ***"VLM 3B yếu trên gridworld thì vô nghĩa."*** → Đo sạch accuracy trước khi tiến hóa (không bị sụp đổ về hằng số Yes/No), kiểm tra trực quan tính hợp lệ ngữ nghĩa của các phép biến đổi tìm được, đo lỗi trên held-out trajectories, và (nếu chọn R6 trên B200/3090) thêm **cross-judge transfer** sang `Qwen2.5-VL-7B` BF16!

---

## 7. Cấu trúc dự kiến Bản thảo 8 trang ACM (GECCO 2027)

- **Trang 1–2:** Động lực (VLM Judge Stress-Testing + chi phí đánh giá), ví dụ trực quan *Scalar Stuck vs. Joint Certificate Reject*, định vị với `Extract-QD`, `QDHUAC`, `GridWM-Judge`, `2608.08008`.
- **Trang 3–4:** Mô hình toán học, dẫn xuất chặt $U_c(x)$, **3 Định lý & chứng minh đầy đủ**, thuật toán `CertReject-ME` + Dynamic Batching & Speculative Ordering.
- **Trang 5–6:** Kết quả trên Synthetic (quét độ phân giải/panel/bias), MiniGrid `DoorKey+LavaGap` & `KeyCorridor+MultiRoom` (10 seeds), và **CPU Controller Panel Domain**; đồ thị tiết kiệm đánh giá so với *Scalar Racing* & live wall-clock speedup.
- **Trang 7:** Ablation (Random vs. Learned vs. Adversarial Order — kiểm chứng Định lý 3), phân tích lỗi hệ thống thực tế VLM tìm được, so sánh với DSAGE-style approximate QD.
- **Trang 8:** Giới hạn lý thuyết (mở rộng sang multi-class / descriptor liên tục), chi phí tái lập, gói mã nguồn ẩn danh + verdict cache (tái lập CPU không cần GPU), AI disclosure.
