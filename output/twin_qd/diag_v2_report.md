# Twin-QD v2 Pilot Report (`diag_v2`)

- **Split Policy:** Discovery gates on Set B (shared anchors); R_twin mined on Set A; Set C strictly LOCKED
- **Total Wall-Clock:** `1741.23s`
- **Budget / Method / Env:** `320` atomic across `4` shared anchors

## Kill Threshold Summary
- **Gate 1 (Existence >= 20):** `0` confirmed -> `FAIL`
- **Gate 2 (Coev >= 2.0x Alt-BR / Nat-NN):** `0.00x` (`alt_br=0`, `nat_nn=1`) -> `FAIL`

## Diagnostic Funnel & Matched Compute
| Env | Method | lat_ok | phys_ok | blind_ok | all3 | prov_cells | confirmed | ViT | Prim | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wall` | `twin_qd_coev` | 40 | 9 | 285 | 0 | 0 | 0 | 178 | 28480 | 80.64 |
| `wall` | `joint_cem` | 142 | 7 | 289 | 0 | 0 | 0 | 640 | 27380 | 79.18 |
| `wall` | `alt_br_cmaes` | 84 | 6 | 284 | 0 | 0 | 0 | 318 | 23800 | 65.62 |
| `wall` | `natural_nn_opt` | 216 | 3 | 304 | 0 | 0 | 0 | 37 | 19840 | 52.31 |
| `pusht` | `twin_qd_coev` | 87 | 1 | 306 | 1 | 1 | 0 | 498 | 24280 | 174.34 |
| `pusht` | `joint_cem` | 209 | 5 | 317 | 5 | 5 | 0 | 1920 | 26840 | 280.78 |
| `pusht` | `alt_br_cmaes` | 173 | 0 | 319 | 0 | 0 | 0 | 696 | 23180 | 151.1 |
| `pusht` | `natural_nn_opt` | 242 | 2 | 318 | 1 | 1 | 1 | 117 | 19840 | 158.77 |

## Closed-Loop Stage-2 Set B Evaluation
| Env | Trained? | Nominal J | R_twin J | Rand-Mined J | Δ(R_twin - Nom) [CI95] |
|---|---|---:|---:|---:|---|
| `wall` | `False` | 0.8462 | 0.8462 | 0.8462 | +0.0000 [0.0, 0.0] |
| `pusht` | `False` | 0.2023 | 0.2023 | 0.2023 | +0.0000 [0.0, 0.0] |
