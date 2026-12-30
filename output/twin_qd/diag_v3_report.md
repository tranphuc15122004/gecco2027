# Twin-QD v3 Pilot Report (`diag_v3`)

- **Split Policy:** Discovery gates on Set B (shared anchors); R_twin mined on Set A; Set C strictly LOCKED
- **Total Wall-Clock:** `640.53s`
- **Budget / Method / Env:** `160` atomic across `2` shared anchors (`n_p=4`, `set_a_budget=160`)

## Kill Threshold Summary
- **Gate 1 (Existence >= 20):** `0` confirmed -> `FAIL`
- **Gate 2 (Coev >= 2.0x Alt-BR / Nat-NN):** `0.00x` (`alt_br=0`, `nat_nn=0`) -> `FAIL`

## Diagnostic Funnel & Matched Compute
| Env | Method | inv/pairs | lat_ok | phys_ok | blind_ok | all3 | prov_cells | r1 | r2 | R_first | confirmed | ViT | Prim | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pusht` | `twin_qd_coev` | 0/100 | 132 | 1 | 160 | 1 | 1 | 0 | 1 | 1 | 0 | 120 | 11600 | 97.82 |
| `pusht` | `joint_cem` | 9/169 | 91 | 0 | 160 | 0 | 0 | 0 | 0 | 0 | 0 | 960 | 12980 | 85.94 |
| `pusht` | `alt_br_cmaes` | 0/78 | 66 | 5 | 160 | 0 | 0 | 0 | 0 | 0 | 0 | 444 | 11160 | 76.38 |
| `pusht` | `natural_nn_opt` | 1/32 | 160 | 0 | 160 | 0 | 0 | 0 | 0 | 0 | 0 | 93 | 9920 | 69.25 |

## Closed-Loop Stage-2 Set B Evaluation
| Env | Trained? | Nominal J | R_twin J | Rand-Mined J | Δ(R_twin - Nom) [CI95] |
|---|---|---:|---:|---:|---|
| `pusht` | `False` | 0.3669 | 0.3669 | 0.3669 | +0.0000 [0.0, 0.0] |
