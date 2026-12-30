# Twin-QD v2 Pilot Report (`pilot_v2`)

- **Split Policy:** Discovery gates on Set B (shared anchors); R_twin mined on Set A; Set C strictly LOCKED
- **Total Wall-Clock:** `12956.78s`
- **Budget / Method / Env:** `2500` atomic across `8` shared anchors

## Kill Threshold Summary
- **Gate 1 (Existence >= 20):** `1` confirmed -> `FAIL`
- **Gate 2 (Coev >= 2.0x Alt-BR / Nat-NN):** `1.00x` (`alt_br=1`, `nat_nn=0`) -> `FAIL`

## Diagnostic Funnel & Matched Compute
| Env | Method | lat_ok | phys_ok | blind_ok | all3 | prov_cells | confirmed | ViT | Prim | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wall` | `twin_qd_coev` | 380 | 68 | 2232 | 1 | 1 | 0 | 1090 | 185100 | 534.17 |
| `wall` | `joint_cem` | 1918 | 10 | 2434 | 0 | 0 | 0 | 4995 | 201880 | 575.91 |
| `wall` | `alt_br_cmaes` | 1397 | 79 | 2381 | 20 | 4 | 0 | 2339 | 178180 | 614.92 |
| `wall` | `natural_nn_opt` | 486 | 8 | 1209 | 0 | 0 | 0 | 104 | 77960 | 205.17 |
| `pusht` | `twin_qd_coev` | 510 | 39 | 2446 | 18 | 8 | 1 | 2982 | 207540 | 1786.65 |
| `pusht` | `joint_cem` | 2181 | 192 | 2477 | 168 | 11 | 2 | 15000 | 205460 | 2400.04 |
| `pusht` | `alt_br_cmaes` | 1559 | 87 | 2490 | 57 | 8 | 1 | 6072 | 182000 | 1804.9 |
| `pusht` | `natural_nn_opt` | 432 | 21 | 1020 | 10 | 4 | 0 | 249 | 62840 | 699.52 |

## Closed-Loop Stage-2 Set B Evaluation
| Env | Trained? | Nominal J | R_twin J | Rand-Mined J | Δ(R_twin - Nom) [CI95] |
|---|---|---:|---:|---:|---|
| `wall` | `False` | 0.8351 | 0.8351 | 0.8351 | +0.0000 [0.0, 0.0] |
| `pusht` | `False` | 0.3774 | 0.3774 | 0.3774 | +0.0000 [0.0, 0.0] |
