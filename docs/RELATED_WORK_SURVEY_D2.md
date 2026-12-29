# Khảo sát Tổng quan & Kiểm toán Trích dẫn Related Work — Idea D2 (`MO-EvoTeam-dLLM`, GECCO 2027)

- **Ngày xác minh trực tiếp (Live Registry Audit):** `2026-12-28` (qua arXiv API `search_arxiv.py`, OpenAlex REST API và Crossref REST API).
- **File LaTeX & BibTeX đi kèm:**
  - Bản thảo `\section{Related Work}` (chuẩn ACM `sigconf`): [paper/sections/related_work.tex](file:///home/tuantb/gecco2027/paper/sections/related_work.tex)
  - Bộ tài liệu tham khảo BibTeX đã xác minh: [paper/references.bib](file:///home/tuantb/gecco2027/paper/references.bib)
- **Tóm tắt kiểm toán độ tin cậy trích dẫn:**
  - **Tổng số tài liệu đã xác minh:** **`36`** (`0` trích dẫn bịa/không khớp).
  - **Đã xuất bản / chấp nhận phản biện (Peer-Reviewed):** **`25 / 36` (`69.4%`)** *(trong đó nâng cấp thành công **`18`** preprint arXiv lên đúng venue hội nghị/sách chính thức!)*.
  - **Preprint arXiv đã xác minh (chưa ghi nhận venue xuất bản tính đến 2026-12-28):** **`11 / 36` (`30.6%`)**.

---

## 1. Taxonomy 5 Trụ cột & Định vị Khoảng trống Nghiên cứu

1. **Trụ cột 1 — Masked Diffusion Language Models (8 papers):**
   - Nền tảng toán học: `D3PM` (NeurIPS 2021) → `SEDD` (ICML 2024 Oral) → `MDLM` & `MD4` (NeurIPS 2024).
   - Mô hình nền tảng quy mô lớn: `LLaDA` (NeurIPS 2025) → `LLaDA 1.5` (ACL 2026) → `LLaDA2.0` (100B, 2025) & `Dream 7B` (2025).
2. **Trụ cột 2 — Kiểm soát Thứ tự Unmasking & Remasking (9 papers):**
   - Heuristic tăng tốc/lập lịch 1 quỹ đạo: `P2` (2025), `ReMDM` (NeurIPS 2025), `Fast-dLLM` (ICLR 2026), `EB-Sampler` (NeurIPS 2025), `LogicDiff` (2026), `Fast-dLLM++` (2026), `Frequency-Aware Remasking` (2026).
   - Học bộ điều khiển RL 1 quỹ đạo: `Learning Unmasking Policies` (ICML 2026 Oral Spotlight), `ReMaRL` (2026).
   - *Khoảng trống:* Tất cả đều tìm **1 policy duy nhất** (cho 1 model), chưa khai thác tính **bù trừ đa quỹ đạo** và tính **trực giao thứ hạng xuyên kiến trúc** giữa `LLaDA-8B` và `Dream-7B`.
3. **Trụ cột 3 — Test-Time Scaling, Lấy mẫu Tương quan & Tìm kiếm trên dLLM (8 papers):**
   - Cổ điển (AR): `Self-Consistency` (ICLR 2023), `Large Language Monkeys` (2024), `Snell et al.` (ICLR 2025).
   - Gần nhất & đối thủ trực tiếp: `QuasiMoTTo` (2026, QMC cho AR LLM), `UnMaskFork` (ICML 2026, MCTS), `Reward-Guided Stitching` (NeurIPS 2026, ghép bước bằng PRM), `Escaping Confidence Trap / Evolutionary Decoding` (2026, đột biến logit block đơn), **`OSE: Sample the Order, Not the Token` (ICLR 2027, lấy mẫu i.i.d. Plackett-Luce)**.
4. **Trụ cột 4 — Tiến hóa Đa mục tiêu, QD & Chọn lọc Tổ hợp (7 papers — lõi GECCO):**
   - `NSGA-II` (IEEE TEVC 2002), `MAP-Elites` (2015), `Negative Correlation Learning` (Neural Networks 1999), `DIVACE / MOEA Ensemble` (JMMA 2006), `Pareto Ensemble Pruning` (AAAI 2015), `Submodular Maximization` (Math. Prog. 1978), `DPPs` (FnTML 2012).
5. **Trụ cột 5 — Tiến hóa Kết hợp LLM (4 papers):**
   - `ELM` (Springer GECCO Series 2023), `EvoPrompt` (ICLR 2024), `Promptbreeder` (ICML 2024), `FunSearch` (Nature 2024).
   - *Đối chiếu:* Thay vì tiến hóa prompt/code hoặc lai ghép token 2 cha mẹ (mà ablation `MaskCross` của chúng ta chứng minh thua `Mutation`/`OSE` trên `115` cặp sai), **`MO-EvoTeam`** tiến hóa **đội hình chính sách thứ tự unmasking** gọn nhẹ, tái sử dụng và chuyển giao xuyên kiến trúc.

---

## 2. Traffic-Light Citation & DOI Integrity Audit Table (36/36 Verified)

| BibTeX Key | Trạng thái | Venue chính thức (Đã xác minh) | Năm | ID / DOI | Liên kết |
|---|---|---|---:|---|---|
| `austin2021d3pm` | `UPGRADED` | NeurIPS 2021 | 2021 | `arXiv:2107.03006` | [arXiv](https://arxiv.org/abs/2107.03006) · [Proc.](https://proceedings.neurips.cc/paper_files/paper/2021/hash/958c530554f78bcd8e97125b70e6973d-Abstract.html) |
| `lou2024sedd` | `UPGRADED` | ICML 2024 (Oral) | 2024 | `arXiv:2310.16834` | [arXiv](https://arxiv.org/abs/2310.16834) · [PMLR](https://proceedings.mlr.press/v235/lou24a.html) |
| `sahoo2024mdlm` | `UPGRADED` | NeurIPS 2024 | 2024 | `arXiv:2406.07524` | [arXiv](https://arxiv.org/abs/2406.07524) |
| `shi2024md4` | `UPGRADED` | NeurIPS 2024 | 2024 | `arXiv:2406.04329` | [arXiv](https://arxiv.org/abs/2406.04329) |
| `nie2025llada` | `UPGRADED` | NeurIPS 2025 | 2025 | `10.52202/085713-1689` | [arXiv](https://arxiv.org/abs/2502.09992) · [DOI](https://doi.org/10.52202/085713-1689) |
| `zhu2026llada15` | `UPGRADED` | ACL 2026 | 2026 | `10.18653/v1/2026.acl-long.524` | [arXiv](https://arxiv.org/abs/2505.19223) · [DOI](https://doi.org/10.18653/v1/2026.acl-long.524) |
| `bie2025llada2` | `ARXIV` | arXiv preprint | 2025 | `arXiv:2512.15745` | [arXiv](https://arxiv.org/abs/2512.15745) |
| `ye2025dream` | `ARXIV` | arXiv preprint | 2025 | `arXiv:2508.15487` | [arXiv](https://arxiv.org/abs/2508.15487) |
| `peng2025p2` | `ARXIV` | arXiv preprint | 2025 | `arXiv:2502.03540` | [arXiv](https://arxiv.org/abs/2502.03540) |
| `wang2025remdm` | `UPGRADED` | NeurIPS 2025 | 2025 | `arXiv:2503.00307` | [arXiv](https://arxiv.org/abs/2503.00307) |
| `wu2026fastdllm` | `UPGRADED` | ICLR 2026 | 2026 | `arXiv:2505.22618` | [arXiv](https://arxiv.org/abs/2505.22618) |
| `benhamu2025ebsampler` | `UPGRADED` | NeurIPS 2025 | 2025 | `10.52202/085713-1874` | [arXiv](https://arxiv.org/abs/2505.24857) · [DOI](https://doi.org/10.52202/085713-1874) |
| `jazbec2026unmaskpolicy` | `UPGRADED` | ICML 2026 (Oral Spotlight) | 2026 | `arXiv:2512.09106` | [arXiv](https://arxiv.org/abs/2512.09106) |
| `aman2026logicdiff` | `ARXIV` | arXiv preprint | 2026 | `arXiv:2603.26771` | [arXiv](https://arxiv.org/abs/2603.26771) |
| `kasa2026fastdllmpp` | `ARXIV` | arXiv preprint | 2026 | `arXiv:2606.02955` | [arXiv](https://arxiv.org/abs/2606.02955) |
| `zuo2026freqremask` | `ARXIV` | arXiv preprint | 2026 | `arXiv:2611.10486` | [arXiv](https://arxiv.org/abs/2611.10486) |
| `shibaev2026remarl` | `ARXIV` | arXiv preprint | 2026 | `arXiv:2611.22576` | [arXiv](https://arxiv.org/abs/2611.22576) |
| `wang2023selfconsistency` | `UPGRADED` | ICLR 2023 | 2023 | `arXiv:2203.11171` | [arXiv](https://arxiv.org/abs/2203.11171) · [OpenReview](https://openreview.net/forum?id=1PL1NIMMrw) |
| `brown2024monkeys` | `ARXIV` | arXiv preprint | 2024 | `arXiv:2407.21787` | [arXiv](https://arxiv.org/abs/2407.21787) |
| `snell2025testtime` | `UPGRADED` | ICLR 2025 | 2025 | `arXiv:2408.03314` | [arXiv](https://arxiv.org/abs/2408.03314) · [Proc.](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1b623663fd9b874366f3ce019fdfdd44-Abstract-Conference.html) |
| `misaki2026unmaskfork` | `UPGRADED` | ICML 2026 (PMLR v306) | 2026 | `arXiv:2602.04344` | [arXiv](https://arxiv.org/abs/2602.04344) · [PMLR](https://proceedings.mlr.press/v306/misaki26a.html) |
| `miles2026stitching` | `UPGRADED` | NeurIPS 2026 | 2026 | `arXiv:2602.22871` | [arXiv](https://arxiv.org/abs/2602.22871) |
| `li2026quasimotto` | `ARXIV` | arXiv preprint | 2026 | `arXiv:2607.01179` | [arXiv](https://arxiv.org/abs/2607.01179) |
| `sun2026evodecoding` | `ARXIV` | arXiv preprint | 2026 | `arXiv:2608.00605` | [arXiv](https://arxiv.org/abs/2608.00605) |
| `hashemzadeh2027ose` | `UPGRADED` | ICLR 2027 | 2027 | `arXiv:2612.30508` | [arXiv](https://arxiv.org/abs/2612.30508) |
| `deb2002nsgaii` | `VERIFIED` | IEEE TEVC 6(2), 182–197 | 2002 | `10.1109/4235.996017` | [DOI](https://doi.org/10.1109/4235.996017) |
| `mouret2015mapelites` | `ARXIV` | arXiv preprint | 2015 | `arXiv:1504.04909` | [arXiv](https://arxiv.org/abs/1504.04909) |
| `liu1999ncl` | `VERIFIED` | Neural Networks 12(10) | 1999 | `10.1016/s0893-6080(99)00073-8` | [DOI](https://doi.org/10.1016/s0893-6080(99)00073-8) |
| `chandra2006divace` | `VERIFIED` | JMMA 5(4), 417–445 | 2006 | `10.1007/s10852-005-9020-3` | [DOI](https://doi.org/10.1007/s10852-005-9020-3) |
| `qian2015pareto` | `VERIFIED` | AAAI 2015, 29(1) | 2015 | `10.1609/aaai.v29i1.9579` | [DOI](https://doi.org/10.1609/aaai.v29i1.9579) |
| `nemhauser1978submodular` | `VERIFIED` | Math. Programming 14(1) | 1978 | `10.1007/bf01588971` | [DOI](https://doi.org/10.1007/bf01588971) |
| `kulesza2012dpp` | `VERIFIED` | FnTML 5(2–3), 123–286 | 2012 | `10.1561/2200000044` | [DOI](https://doi.org/10.1561/2200000044) |
| `lehman2023elm` | `UPGRADED` | Springer GECCO Series | 2023 | `10.1007/978-981-99-3814-8_11` | [arXiv](https://arxiv.org/abs/2206.08896) · [DOI](https://doi.org/10.1007/978-981-99-3814-8_11) |
| `guo2024evoprompt` | `UPGRADED` | ICLR 2024 | 2024 | `arXiv:2309.08532` | [arXiv](https://arxiv.org/abs/2309.08532) · [Proc.](https://proceedings.iclr.cc/paper_files/paper/2024/hash/9156b0f6dfa9bbd18c79cc459ef5d61c-Abstract-Conference.html) |
| `fernando2024promptbreeder` | `UPGRADED` | ICML 2024 (PMLR v235) | 2024 | `arXiv:2309.16797` | [arXiv](https://arxiv.org/abs/2309.16797) · [PMLR](https://proceedings.mlr.press/v235/fernando24a.html) |
| `romera2024funsearch` | `VERIFIED` | Nature 625, 468–475 | 2024 | `10.1038/s41586-023-06924-6` | [DOI](https://doi.org/10.1038/s41586-023-06924-6) |

*(Chỉnh sửa quan trọng nhờ live audit so với trí nhớ cũ: `qian2015pareto` là **AAAI 2015**, không phải IJCAI 2015; `chandra2006divace` là **Journal of Mathematical Modelling and Algorithms (2006)** — bản hội nghị DIVACE gốc là IDEAL 2004 `10.1007/978-3-540-28651-6_91`; `nie2025llada` đã xuất bản tại **NeurIPS 2025**; `zhu2026llada15` tại **ACL 2026**; `wu2026fastdllm` tại **ICLR 2026**; `benhamu2025ebsampler` tại **NeurIPS 2025**; `jazbec2026unmaskpolicy` tại **ICML 2026 Oral Spotlight**; `misaki2026unmaskfork` tại **ICML 2026**; `miles2026stitching` tại **NeurIPS 2026**; `hashemzadeh2027ose` tại **ICLR 2027**.)*

---

## 3. Closest-Competitor Defense Playbook (Trả lời Phản biện Khó nhất)

1. **vs. `OSE` (ICLR 2027, `2612.30508`):** *"`MO-EvoTeam` chỉ là `OSE` có tinh chỉnh nhẹ?"*
   - **Phản biện:** `OSE` lấy mẫu **i.i.d.** nhiễu Plackett–Luce một tham số $\tau$ quanh tiêu chí confidence mặc định. Trong thực nghiệm của chúng ta, `OSE-K4` chỉ đạt `55.8%` (`maj=8.3%`) trên `Dream-7B` và `59.6%` trên `LLaDA-8B`. Ngược lại, `MO-EvoTeam` tìm **đội hình tương quan bù trừ** trên không gian yếu tố hóa `(score_mode × positional_prior × temp)`, nâng `Pass@4` lên `60.8%–66.7%` (tiệm cận/vượt `OSE-K8` gấp đôi ngân sách!) và đẩy `Majority@4` lên gần **3×** (`22.5%–31.3%`) mà không cần verifier.
2. **vs. `QuasiMoTTo` (`2607.01179`):** *"Khác gì áp dụng QMC vào LLM?"*
   - **Phản biện:** `QuasiMoTTo` chỉ áp dụng cho **AR LLM** thông qua ánh xạ inverse-CDF / arithmetic coding ở mức **token** và tối ưu `pass@k`. Trên dLLM, can thiệp ở không gian thứ tự không cần arithmetic coding, và vì thứ hạng policy gần như trực giao giữa `LLaDA-8B` và `Dream-7B` (`ρ = 0.07` trên `sudoku_hard`), **QMC cố định (`Antithetic`) kém ổn định trên `Dream-7B` (`56.7%`, `maj=1.7%`)**, trong khi `MO-EvoTeam` cân bằng đồng thời cả `Pass@K` lẫn verifier-free `Majority@K`.
3. **vs. `Evolutionary Decoding` (`2608.00605`):** *"Đã có evolutionary decoding cho dLLM rồi?"*
   - **Phản biện:** Sun et al. thực hiện chọn lọc từng bước và đột biến logit theo block **bên trong 1 chuỗi giải duy nhất** nhằm thoát bẫy tự tin (confidence trap). Nó không tiến hóa **tập con đội hình chính sách thứ tự**, không tối ưu biên Pareto `(Pass@K, Majority@K)`, và không nghiên cứu chuyển giao zero-shot xuyên kiến trúc.
4. **vs. `Reward-Guided Stitching` (NeurIPS 2026, `2602.22871`) & `UnMaskFork` (ICML 2026, `2602.04344`):**
   - **Phản biện:** `Reward-Guided Stitching` phụ thuộc hoàn toàn vào **PRM ngoài** để chấm và ghép văn bản thô; `UnMaskFork` dùng **MCTS phân nhánh** tốn bộ nhớ cây tại runtime. `MO-EvoTeam` **không cần PRM hay huấn luyện RL**, tối ưu offline 1 lần trên CPU và triển khai song song hoàn toàn ở test time với đúng $K$ forward passes độc lập.
5. **vs. `Learning Unmasking Policies` (ICML 2026, `2512.09106`) & `ReMaRL` (`2611.22576`):**
   - **Phản biện:** Hai công trình này dùng **RL (MDP/GRPO)** huấn luyện 1 controller neural duy nhất cho 1 checkpoint cố định. `MO-EvoTeam` bổ sung trực giao: thay vì huấn luyện 1 controller gắn chặt vào 1 model, nó tiến hóa **đội hình $K$ chính sách training-free** chuyển giao được ngay từ `LLaDA-8B` sang `Dream-7B` (và ngược lại) mà không cần chạy lại RL.
