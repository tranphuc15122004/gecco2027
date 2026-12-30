# Twin-QD Set B Go/No-Go Pilot Report

- **Split Policy:** Discovery & R_twin on Set A; Calib & Exploratory Eval on Set B; Set C strictly LOCKED
- **Total Wall-Clock:** `446.26s`
- **Budget / Method / Env:** `80` atomic 4-continuation interactions

## Kill Threshold Summary
- **Gate 1 (Existence >= 20):** `0` confirmed -> `FAIL`
- **Gate 2 (Coev >= 2.0x Alt-BR / Nat-NN):** ratio `0.00x` (`alt_br=0`, `nat_nn=0`) -> `FAIL`

| Env | Method | Split | Archive Cells | Confirmed | Wall (s) | Atomic |
|---|---|---|---:|---:|---:|---:|
| `wall` | `twin_qd_coev` | `A` | 0 | 0 | 30.29 | 80 |
| `wall` | `joint_cem` | `A` | 0 | 0 | 19.07 | 80 |
| `wall` | `alt_br_cmaes` | `A` | 0 | 0 | 17.14 | 80 |
| `wall` | `natural_nn_opt` | `A` | 0 | 0 | 14.27 | 80 |
| `pusht` | `twin_qd_coev` | `A` | 0 | 0 | 38.02 | 80 |
| `pusht` | `joint_cem` | `A` | 0 | 0 | 41.52 | 80 |
| `pusht` | `alt_br_cmaes` | `A` | 0 | 0 | 37.78 | 80 |
| `pusht` | `natural_nn_opt` | `A` | 0 | 0 | 37.85 | 80 |

## Exploratory Set B Stage-2 Sizing
| Env | Nominal J | R_twin J | Random-Mined J | Δ(R_twin - Nom) | Δ(R_twin - Rand) |
|---|---:|---:|---:|---:|---:|
| `wall` | 0.7001 | 0.7001 | 0.7001 | +0.0000 | +0.0000 |
| `pusht` | 0.0417 | 0.0395 | 0.0382 | -0.0023 | +0.0013 |
