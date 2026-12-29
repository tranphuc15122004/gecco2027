# GECCO 2027 Go/No-Go Pilot Decision Memo

*(Auto-generated from `output/pilots/idea_*/summary.json`)*

| Idea ID | Highest Green Rung | Dtype | Seeds | Time (s) | Gate Results | Recommendation |
|---|---|---|---|---:|---|---|
| `idea_a_cf_pareto_vision` | **R5** | `cached-fp16` | `[0, 1, 2, 3, 4]` | 118.44 | G1_oracle_headroom_ge_10pp=PASS, G2_adaptive_vs_static_ge_3pp=FAIL, G3_shared_vs_nsga2_hv_ge_15pct=FAIL, G4_wm_ablation_hv_ge_5pct=FAIL | KILL / revisit before R6 |
| `idea_a_cf_pareto_vision` | **R1** | `fp16` | `[0]` | 825.85 | cache_no_nan=FAIL | STOP: inspect choice-logit NaNs before running R5. |
| `idea_a_cf_pareto_vision` | **CACHE_READY** | `fp16` | `[0]` | 769.48 | cache_no_nan=PASS | Download cache + manifest and run locally with --from-cache-only. |
| `idea_a_cf_pareto_vision` | **R5** | `cached-fp16` | `[0, 1, 2, 3, 4]` | 54.40 | G1_oracle_headroom_ge_10pp=PASS, G2_adaptive_vs_static_ge_3pp=FAIL, G3_shared_vs_nsga2_hv_ge_15pct=FAIL, G4_wm_ablation_hv_ge_5pct=FAIL | KILL / revisit before R6 |
| `idea_a_cf_pareto_vision` | **R5** | `cached-fp16` | `[0, 1, 2, 3, 4]` | 67.50 | G1_oracle_headroom_ge_10pp=PASS, G2_adaptive_vs_static_ge_3pp=FAIL, G3_shared_vs_nsga2_hv_ge_15pct=FAIL, G4_wm_ablation_hv_ge_5pct=FAIL | KILL / revisit before R6 |
| `idea_b_cert_reject_me` | **R4** | `mock-fp32` | `[0]` | 25.56 | G1_exact_archive_100pct=PASS, G2_savings_vs_scalar_ge_15pct=FAIL, G3_vlm_non_constant=FAIL, G4_wallclock_positive=FAIL | R4 smoke passed — run R5 with real MiniGrid Qwen2.5-VL-3B on T4 |
| `idea_b_cert_reject_me` | **R5** | `cpu` | `[0, 1, 2]` | 155.57 | G1_exact_archive_100pct=PASS, G2_savings_vs_scalar_ge_15pct=FAIL, G3_vlm_non_constant=NOT_RUN_CPU, G4_wallclock_positive=FAIL | KILL / revisit |
| `idea_b_cert_reject_me` | **R5** | `cpu` | `[0, 1, 2]` | 112.90 | G1_exact_archive_100pct=PASS, G2_savings_vs_scalar_ge_15pct=FAIL, G3_vlm_non_constant=NOT_RUN_CPU, G4_wallclock_positive=PASS | KILL / revisit |
| `idea_b_cert_reject_me` | **R5** | `fp16` | `[0]` | 1966.63 | G1_exact_archive_100pct=PASS, G2_savings_vs_scalar_ge_15pct=FAIL, G3_vlm_non_constant=PASS, G4_wallclock_positive=FAIL | KILL / revisit |
| `idea_b_cert_reject_me` | **R2** | `fp16` | `[0, 1, 2]` | 41.27 | R2_no_nan=PASS, R2_non_constant=PASS, R2_acc_ge_56=PASS | Proceed to R5. |
| `idea_b_cert_reject_me` | **R2** | `fp16` | `[0, 1, 2]` | 150.20 | R2_no_nan=PASS, R2_non_constant=WARN_CONSTANT_CHECK_PROMPT, R2_acc_ge_56=FAIL | STOP: weak/constant judge signal before R5. |
| `idea_c_bcs_me` | **R5** | `cpu` | `[0, 1, 2, 3, 4]` | 322.05 | G1_prop1_monotonic_bias=PASS, G2_real_vlm_bias_autocorr=NOT_RUN_CPU, G3_beats_mf_gp_and_resampling=FAIL, G4_nonsmooth_failure_reported=PASS | KILL / revisit |
| `idea_d_dllm_evo` | **R5** | `nf4` | `[0, 1]` | 3464.01 | D1_maskcross_rescue_and_inheritance=FAIL, D2_evoteam_k4_vs_ose=FAIL | KILL / revisit |
| `idea_d_dllm_evo` | **R2** | `nf4` | `[0, 1, 2]` | 621.88 | R2_no_nan=PASS | Proceed to R3/R4. |
| `idea_d_dllm_evo` | **R5** | `nf4` | `[0, 1]` | 3562.60 | D1_maskcross_rescue_and_inheritance=FAIL, D2_evoteam_k4_vs_ose=PASS | GO_D2 |
| `idea_d_dllm_evo` | **R5** | `nf4` | `[0, 1]` | 3765.56 | D1_maskcross_rescue_and_inheritance=FAIL, D2_evoteam_k4_vs_ose=FAIL | KILL / revisit |
| `idea_d_dllm_evo` | **R2** | `nf4` | `[0, 1, 2]` | 77.87 | R2_no_nan=PASS | Proceed to R3/R4. |
| `idea_d_dllm_evo` | **R2** | `nf4` | `[0, 1, 2]` | 140.40 | R2_no_nan=PASS | Proceed to R3/R4. |

## Primary Metric Snapshots

### `idea_a_cf_pareto_vision` (R5)
```json
{
  "shared_tree_test_hv": 0.3383,
  "shared_tree_best_acc": 0.5876,
  "oracle_headroom_pp": 20.12,
  "adaptive_vs_static_pp": -4.33,
  "hv_gain_vs_vanilla_nsga2_pct": 1.96,
  "hv_gain_vs_model_free_pct": 0.0,
  "wm_flip_auroc": 0.7542,
  "wm_brier": 0.0107,
  "wm_entropy_mae": 0.1904
}
```

### `idea_a_cf_pareto_vision` (R1)
```json
{
  "dataset": "hrbench",
  "n_samples": 60,
  "n_scenes": 50,
  "added_states": 1260,
  "total_cached_states": 1260,
  "nan_count": 2,
  "vocab_nonfinite_count": 8,
  "peak_vram_gib": 8.205,
  "cache_path": "/content/idea_a_hrbench60.sqlite",
  "manifest_path": "/content/idea_a_hrbench60.manifest.json",
  "jsonl_records": 1260
}
```

### `idea_a_cf_pareto_vision` (CACHE_READY)
```json
{
  "dataset": "panoenv",
  "n_samples": 60,
  "n_scenes": 60,
  "added_states": 1260,
  "total_cached_states": 1260,
  "nan_count": 0,
  "nan_ratio": 0.0,
  "vocab_nonfinite_count": 0,
  "peak_vram_gib": 7.878,
  "cache_path": "/content/idea_a_pano60.sqlite",
  "manifest_path": "/content/idea_a_pano60.manifest.json",
  "jsonl_records": 1260
}
```

### `idea_a_cf_pareto_vision` (R5)
```json
{
  "shared_tree_test_hv": 0.2892,
  "shared_tree_best_acc": 0.5929,
  "oracle_headroom_pp": 29.56,
  "adaptive_vs_static_pp": -3.33,
  "hv_gain_vs_vanilla_nsga2_pct": 0.0,
  "hv_gain_vs_model_free_pct": 0.0,
  "wm_flip_auroc": 0.7059,
  "wm_brier": 0.0184,
  "wm_entropy_mae": 0.2155
}
```

### `idea_a_cf_pareto_vision` (R5)
```json
{
  "shared_tree_test_hv": 0.355,
  "shared_tree_best_acc": 0.5667,
  "oracle_headroom_pp": 21.67,
  "adaptive_vs_static_pp": -5.0,
  "hv_gain_vs_vanilla_nsga2_pct": 0.46,
  "hv_gain_vs_model_free_pct": 0.23,
  "wm_flip_auroc": 0.7209,
  "wm_brier": 0.0167,
  "wm_entropy_mae": 0.1327
}
```

### `idea_b_cert_reject_me` (R4)
```json
{
  "exact_archive_equal_100pct": true,
  "mean_savings_vs_scalar_same_order_pct": 0.93,
  "mean_savings_vs_exhaustive_learned_pct": 9.41,
  "clean_vlm_acc": 0.5,
  "clean_vlm_pos_rate": 0.375,
  "domains": {
    "synthetic": {
      "exact_archive_equal_100pct": true,
      "mean_evals_exhaustive": 2048.0,
      "mean_evals_scalar_racing": 1952.0,
      "mean_evals_scalar_learned": 1937.0,
      "mean_evals_joint_random": 1920.0,
      "mean_evals_joint_learned": 1880.0,
      "mean_evals_joint_adversarial": 1920.0,
      "dsage_archive_corruption_rate": 0.4667,
      "dsage_qd_score": 10.125,
      "fixed_partial_corruption_rate": 1.0667,
      "batched_wallclock_speedup": 0.444,
      "savings_vs_scalar_same_order_pct": 1.64,
      "savings_vs_scalar_learned_pct": 2.94,
      "savings_vs_exhaustive_learned_pct": 8.2
    },
    "cpu_panel": {
      "exact_archive_equal_100pct": true,
      "mean_evals_exhaustive": 2048.0,
      "mean_evals_scalar_racing": 1953.0,
      "mean_evals_scalar_learned": 1916.0,
      "mean_evals_joint_random": 1941.0,
      "mean_evals_joint_learned": 1833.0,
      "mean_evals_joint_adversarial": 1936.0,
      "dsage_archive_corruption_rate": 0.4444,
      "dsage_qd_score": 3.9688,
      "fixed_partial_corruption_rate": 0.8889,
      "batched_wallclock_speedup": 0.876,
      "savings_vs_scalar_same_order_pct": 0.61,
      "savings_vs_scalar_learned_pct": 4.33,
      "savings_vs_exhaustive_learned_pct": 10.5
    },
    "minigrid_vlm": {
      "exact_archive_equal_100pct": true,
      "mean_evals_exhaustive": 2048.0,
      "mean_evals_scalar_racing": 1830.0,
      "mean_evals_scalar_learned": 1879.0,
      "mean_evals_joint_random": 1820.0,
      "mean_evals_joint_learned": 1853.0,
      "mean_evals_joint_adversarial": 1880.0,
      "dsage_archive_corruption_rate": 0.6,
      "dsage_qd_score": 4.1562,
      "fixed_partial_corruption_rate": 1.5,
      "batched_wallclock_speedup": 1.03,
      "savings_vs_scalar_same_order_pct": 0.55,
      "savings_vs_scalar_learned_pct": 1.38,
      "savings_vs_exhaustive_learned_pct": 9.52
    }
  }
}
```

### `idea_b_cert_reject_me` (R5)
```json
{
  "exact_archive_equal_100pct": true,
  "mean_savings_vs_scalar_same_order_pct": 2.18,
  "mean_savings_vs_exhaustive_learned_pct": 19.98,
  "clean_vlm_acc": null,
  "clean_vlm_pos_rate": null,
  "domains": {
    "cpu_panel": {
      "exact_archive_equal_100pct": true,
      "mean_evals_exhaustive": 16384.0,
      "mean_evals_scalar_racing": 14761.0,
      "mean_evals_scalar_learned": 14507.0,
      "mean_evals_joint_random": 14439.3,
      "mean_evals_joint_learned": 13109.7,
      "mean_evals_joint_adversarial": 13791.3,
      "dsage_archive_corruption_rate": 0.831,
      "dsage_qd_score": 3.8229,
      "fixed_partial_corruption_rate": 1.1644,
      "batched_wallclock_speedup": 0.792,
      "savings_vs_scalar_same_order_pct": 2.18,
      "savings_vs_scalar_learned_pct": 9.63,
      "savings_vs_exhaustive_learned_pct": 19.98
    }
  }
}
```

### `idea_b_cert_reject_me` (R5)
```json
{
  "exact_archive_equal_100pct": true,
  "mean_savings_vs_scalar_same_order_pct": 8.06,
  "mean_savings_vs_exhaustive_learned_pct": 29.26,
  "clean_vlm_acc": null,
  "clean_vlm_pos_rate": null,
  "domains": {
    "synthetic": {
      "exact_archive_equal_100pct": true,
      "mean_evals_exhaustive": 16384.0,
      "mean_evals_scalar_racing": 13443.7,
      "mean_evals_scalar_learned": 13439.3,
      "mean_evals_joint_random": 12360.7,
      "mean_evals_joint_learned": 11589.7,
      "mean_evals_joint_adversarial": 12150.0,
      "dsage_archive_corruption_rate": 0.6458,
      "dsage_qd_score": 11.1771,
      "fixed_partial_corruption_rate": 0.8333,
      "batched_wallclock_speedup": 0.438,
      "savings_vs_scalar_same_order_pct": 8.06,
      "savings_vs_scalar_learned_pct": 13.76,
      "savings_vs_exhaustive_learned_pct": 29.26
    }
  }
}
```

### `idea_b_cert_reject_me` (R5)
```json
{
  "exact_archive_equal_100pct": true,
  "mean_savings_vs_scalar_same_order_pct": 2.13,
  "mean_savings_vs_exhaustive_learned_pct": 12.01,
  "clean_vlm_acc": 0.7188,
  "clean_vlm_pos_rate": 0.4688,
  "domains": {
    "hrbench_vlm": {
      "exact_archive_equal_100pct": true,
      "mean_evals_exhaustive": 6144.0,
      "mean_evals_scalar_racing": 5646.0,
      "mean_evals_scalar_learned": 5598.0,
      "mean_evals_joint_random": 5526.0,
      "mean_evals_joint_learned": 5406.0,
      "mean_evals_joint_adversarial": 5472.0,
      "dsage_archive_corruption_rate": 0.8333,
      "dsage_qd_score": 1.2812,
      "fixed_partial_corruption_rate": 1.8333,
      "batched_wallclock_speedup": 1.04,
      "savings_vs_scalar_same_order_pct": 2.13,
      "savings_vs_scalar_learned_pct": 3.43,
      "savings_vs_exhaustive_learned_pct": 12.01
    }
  }
}
```

### `idea_b_cert_reject_me` (R2)
```json
{
  "domain": "hrbench_vlm",
  "n_items": 32,
  "nan_count": 0,
  "clean_acc": 0.7188,
  "pos_rate": 0.4688,
  "per_group": {
    "group_0": {
      "acc": 0.8125,
      "pos_rate": 0.4375
    },
    "group_1": {
      "acc": 0.625,
      "pos_rate": 0.5
    }
  },
  "mean_latency_ms": 653.86,
  "peak_vram_gib": 7.689,
  "vis_tokens": 729
}
```

### `idea_b_cert_reject_me` (R2)
```json
{
  "domain": "panoenv_vlm",
  "n_items": 32,
  "nan_count": 0,
  "clean_acc": 0.5,
  "pos_rate": 0.0,
  "per_group": {
    "group_0": {
      "acc": 0.5,
      "pos_rate": 0.0
    },
    "group_1": {
      "acc": 0.5,
      "pos_rate": 0.0
    }
  },
  "mean_latency_ms": 280.88,
  "peak_vram_gib": 7.433,
  "vis_tokens": 200
}
```

### `idea_c_bcs_me` (R5)
```json
{
  "bcs_me_qd_score": 25.4765,
  "bcs_me_ier": 0.469,
  "qd_gain_vs_mf_gp_pct": -1.77,
  "ier_drop_vs_resampling_pp": 16.95,
  "ier_drop_vs_mf_gp_pp": -7.19,
  "vlm_morans_i": null,
  "proposition_1": {
    "K": [
      1,
      4,
      16,
      64,
      256
    ],
    "elite_bias_single": [
      -0.004,
      0.2295,
      0.3969,
      0.5435,
      0.6469
    ],
    "elite_bias_resampled": [
      -0.004,
      0.2441,
      0.4223,
      0.5801,
      0.6881
    ]
  }
}
```

### `idea_d_dllm_evo` (R5)
```json
{
  "d1_maskcross": {
    "total_tasks": 64,
    "parent_a_acc": 0.2656,
    "parent_b_acc": 0.3125,
    "either_parent_acc": 0.4531,
    "wrong_parent_pairs_total": 35,
    "identical_wrong_pairs": 4,
    "mean_disagree_frac": 0.1611,
    "mean_masked_frac": 0.1052,
    "maskcross_rescue_rate": 0.0888,
    "random_span_rescue_rate": 0.0,
    "mutation_rescue_rate": 0.1102,
    "ose_matched_nfe_rescue_rate": 0.0576,
    "mean_dual_inheritance_on_rescue": 0.25,
    "per_task_type": {
      "countdown": {
        "total_tasks": 32,
        "either_parent_acc": 0.1875,
        "wrong_parent_pairs": 26,
        "identical_wrong_pairs": 3,
        "maskcross_rescue_rate": 0.0,
        "random_span_rescue_rate": 0.0,
        "mutation_rescue_rate": 0.0357,
        "ose_matched_nfe_rescue_rate": 0.0,
        "mean_dual_inheritance_on_rescue": 0.0
      },
      "sudoku": {
        "total_tasks": 32,
        "either_parent_acc": 0.7188,
        "wrong_parent_pairs": 9,
        "identical_wrong_pairs": 1,
        "maskcross_rescue_rate": 0.35,
        "random_span_rescue_rate": 0.0,
        "mutation_rescue_rate": 0.325,
        "ose_matched_nfe_rescue_rate": 0.225,
        "mean_dual_inheritance_on_rescue": 0.25
      }
    }
  },
  "d2_evoteam": {
    "mean_single_order_acc": 0.388,
    "best_single_order_acc": 0.5312,
    "oracle_bank_pass_at_M": 0.6562,
    "n_nontrivial_tasks": 21,
    "evoteam_k4_test_pass": 0.625,
    "evoteam_k4_test_maj": 0.375,
    "topk_indiv_k4_test_pass": 0.625,
    "topk_indiv_k4_test_maj": 0.4375,
    "ose_k4_test_pass": 0.6562,
    "ose_k4_test_maj": 0.25,
    "ose_k8_test_pass": 0.75,
    "antithetic_k4_test_pass": 0.75,
    "antithetic_k4_test_maj": 0.375,
    "greedy_div_k4_test_pass": 0.625,
    "greedy_div_k4_test_maj": 0.4375,
    "evoteam_minus_ose4_pp": -3.12,
    "evoteam_minus_topk_pp": 0.0,
    "per_task_type_single_acc": {
      "countdown": 0.0729,
      "sudoku": 0.7031
    },
    "per_task_type_oracle_pass": {
      "countdown": 0.3125,
      "sudoku": 1.0
    }
  }
}
```

### `idea_d_dllm_evo` (R2)
```json
{
  "mask_token_id": 151666,
  "nan_found": false,
  "gen_nfe": 6,
  "gen_latency_ms": 7245.23,
  "repair_masked_tokens": 3,
  "repair_nfe": 3,
  "repair_latency_ms": 724.61,
  "peak_vram_gib": 6.586,
  "sample_output_prefix": "4 2 3 1\n 1 2 4\n 3 1 4 2",
  "batch_parity_exact_token_match_frac": 1.0,
  "batch_parity_max_conf_diff": 0.007756,
  "calibration": {
    "gen_len": 64,
    "gen_steps": 20,
    "d1_order_temp": 0.35,
    "sudoku_parent_acc": 0.0,
    "countdown_parent_acc": 0.5,
    "per_type_parent_acc": {
      "countdown3": 0.5,
      "sudoku_hard": 0.0
    },
    "sudoku_digit_counts": [
      12,
      11,
      16,
      12
    ],
    "mean_disagree_frac": 0.1562,
    "sample_previews": [
      {
        "task_id": "sudoku_hard_0000",
        "task_type": "sudoku_hard",
        "ok": [
          false,
          false
        ],
        "disagree_frac": 0.125,
        "p0_prefix": "4 2 3 1 3 2 1 2 3 1 3 2",
        "p1_prefix": "4 2 3 1\n2 2 1\n1 3 4 2"
      },
      {
        "task_id": "sudoku_hard_0001",
        "task_type": "sudoku_hard",
        "ok": [
          false,
          false
        ],
        "disagree_frac": 0.3281,
        "p0_prefix": "3 2 4 1\n2 1 3 4\n4 3 2 1\n2 4 1 3",
        "p1_prefix": "3 1 4\n1 2 3\n4 1 2\n2 4 3"
      },
      {
        "task_id": "countdown3_0000",
        "task_type": "countdown3",
        "ok": [
          false,
          true
        ],
        "disagree_frac": 0.0625,
        "p0_prefix": "(11 + 8) * 7",
        "p1_prefix": "(11 + 8 + 7)"
      },
      {
        "task_id": "countdown3_0001",
        "task_type": "countdown3",
        "ok": [
          true,
          false
        ],
        "disagree_frac": 0.1094,
        "p0_prefix": "(9 * 5 + 1)",
        "p1_prefix": "(9+1)*5"
      }
    ]
  }
}
```

### `idea_d_dllm_evo` (R5)
```json
{
  "d1_maskcross": {
    "total_tasks": 96,
    "parent_a_acc": 0.2917,
    "parent_b_acc": 0.1667,
    "either_parent_acc": 0.3958,
    "wrong_parent_pairs_total": 58,
    "identical_wrong_pairs": 7,
    "mean_disagree_frac": 0.1568,
    "mean_masked_frac": 0.103,
    "maskcross_rescue_rate": 0.0161,
    "random_span_rescue_rate": 0.0185,
    "mutation_rescue_rate": 0.0323,
    "ose_matched_nfe_rescue_rate": 0.0854,
    "mean_dual_inheritance_on_rescue": 0.3333,
    "mean_dual_inheritance_all_pairs": 0.5744,
    "per_task_type": {
      "countdown3": {
        "total_tasks": 48,
        "either_parent_acc": 0.2917,
        "wrong_parent_pairs": 34,
        "identical_wrong_pairs": 7,
        "maskcross_rescue_rate": 0.0263,
        "random_span_rescue_rate": 0.0,
        "mutation_rescue_rate": 0.0263,
        "ose_matched_nfe_rescue_rate": 0.086,
        "mean_dual_inheritance_on_rescue": 0.3333
      },
      "sudoku_hard": {
        "total_tasks": 48,
        "either_parent_acc": 0.5,
        "wrong_parent_pairs": 24,
        "identical_wrong_pairs": 0,
        "maskcross_rescue_rate": 0.0,
        "random_span_rescue_rate": 0.0416,
        "mutation_rescue_rate": 0.0416,
        "ose_matched_nfe_rescue_rate": 0.0833,
        "mean_dual_inheritance_on_rescue": 0.0
      }
    }
  },
  "d2_evoteam": {
    "n_splits": 5,
    "mean_single_order_acc": 0.2517,
    "best_single_order_acc": 0.4375,
    "oracle_bank_pass_at_M": 0.75,
    "n_nontrivial_tasks": 35,
    "evoteam_k4_test_pass": 0.6083,
    "evoteam_k4_test_pass_std": 0.0565,
    "evoteam_k4_test_maj": 0.225,
    "topk_indiv_k4_test_pass": 0.6,
    "topk_indiv_k4_test_pass_std": 0.0677,
    "topk_indiv_k4_test_maj": 0.3167,
    "ose_k4_test_pass": 0.5583,
    "ose_k4_test_pass_std": 0.0837,
    "ose_k4_test_maj": 0.0833,
    "ose_k8_test_pass": 0.6417,
    "ose_k8_test_pass_std": 0.0773,
    "antithetic_k4_test_pass": 0.5667,
    "antithetic_k4_test_pass_std": 0.0425,
    "antithetic_k4_test_maj": 0.0167,
    "greedy_div_k4_test_pass": 0.5917,
    "greedy_div_k4_test_pass_std": 0.0408,
    "greedy_div_k4_test_maj": 0.1083,
    "evoteam_minus_ose4_pp": 5.0,
    "evoteam_minus_topk_pp": 0.83,
    "antithetic_minus_ose4_pp": 0.83,
    "per_task_type_single_acc": {
      "countdown3": 0.1528,
      "sudoku_hard": 0.3507
    },
    "per_task_type_oracle_pass": {
      "countdown3": 0.5833,
      "sudoku_hard": 0.9167
    }
  }
}
```

### `idea_d_dllm_evo` (R5)
```json
{
  "d1_maskcross": {
    "total_tasks": 96,
    "parent_a_acc": 0.2917,
    "parent_b_acc": 0.2188,
    "either_parent_acc": 0.4062,
    "wrong_parent_pairs_total": 57,
    "identical_wrong_pairs": 5,
    "mean_disagree_frac": 0.1378,
    "mean_masked_frac": 0.0907,
    "maskcross_rescue_rate": 0.0352,
    "random_span_rescue_rate": 0.0352,
    "mutation_rescue_rate": 0.1241,
    "ose_matched_nfe_rescue_rate": 0.1259,
    "mean_dual_inheritance_on_rescue": 1.0,
    "mean_dual_inheritance_all_pairs": 0.6827,
    "per_task_type": {
      "countdown3": {
        "total_tasks": 48,
        "either_parent_acc": 0.3542,
        "wrong_parent_pairs": 31,
        "identical_wrong_pairs": 5,
        "maskcross_rescue_rate": 0.0,
        "random_span_rescue_rate": 0.0357,
        "mutation_rescue_rate": 0.0588,
        "ose_matched_nfe_rescue_rate": 0.1071,
        "mean_dual_inheritance_on_rescue": 0.0
      },
      "sudoku_hard": {
        "total_tasks": 48,
        "either_parent_acc": 0.4583,
        "wrong_parent_pairs": 26,
        "identical_wrong_pairs": 0,
        "maskcross_rescue_rate": 0.0769,
        "random_span_rescue_rate": 0.0384,
        "mutation_rescue_rate": 0.1923,
        "ose_matched_nfe_rescue_rate": 0.1538,
        "mean_dual_inheritance_on_rescue": 1.0
      }
    }
  },
  "d2_evoteam": {
    "n_splits": 5,
    "mean_single_order_acc": 0.342,
    "best_single_order_acc": 0.4792,
    "oracle_bank_pass_at_M": 0.7083,
    "n_nontrivial_tasks": 33,
    "evoteam_k4_test_pass": 0.5833,
    "evoteam_k4_test_pass_std": 0.0589,
    "evoteam_k4_test_maj": 0.275,
    "topk_indiv_k4_test_pass": 0.5833,
    "topk_indiv_k4_test_pass_std": 0.0833,
    "topk_indiv_k4_test_maj": 0.3417,
    "ose_k4_test_pass": 0.5958,
    "ose_k4_test_pass_std": 0.0747,
    "ose_k4_test_maj": 0.15,
    "ose_k8_test_pass": 0.6708,
    "ose_k8_test_pass_std": 0.0732,
    "antithetic_k4_test_pass": 0.675,
    "antithetic_k4_test_pass_std": 0.0667,
    "antithetic_k4_test_maj": 0.2417,
    "greedy_div_k4_test_pass": 0.5833,
    "greedy_div_k4_test_pass_std": 0.0527,
    "greedy_div_k4_test_maj": 0.2083,
    "evoteam_minus_ose4_pp": -1.25,
    "evoteam_minus_topk_pp": -0.0,
    "antithetic_minus_ose4_pp": 7.92,
    "per_task_type_single_acc": {
      "countdown3": 0.2847,
      "sudoku_hard": 0.3993
    },
    "per_task_type_oracle_pass": {
      "countdown3": 0.5417,
      "sudoku_hard": 0.875
    }
  }
}
```

### `idea_d_dllm_evo` (R2)
```json
{
  "mask_token_id": 126336,
  "nan_found": false,
  "gen_nfe": 6,
  "gen_latency_ms": 2058.34,
  "repair_masked_tokens": 9,
  "repair_nfe": 4,
  "repair_latency_ms": 1289.62,
  "peak_vram_gib": 6.61,
  "sample_output_prefix": "4 2 3\n1 4 2\n2 3\n2  1 4",
  "batch_parity_exact_token_match_frac": 1.0,
  "batch_parity_max_conf_diff": 0.004234,
  "calibration": {
    "gen_len": 64,
    "gen_steps": 20,
    "d1_order_temp": 0.35,
    "sudoku_parent_acc": 0.5,
    "countdown_parent_acc": 0.25,
    "per_type_parent_acc": {
      "countdown3": 0.25,
      "sudoku_hard": 0.5
    },
    "sudoku_digit_counts": [
      16,
      16,
      16,
      16
    ],
    "mean_disagree_frac": 0.2656,
    "sample_previews": [
      {
        "task_id": "sudoku_hard_0000",
        "task_type": "sudoku_hard",
        "ok": [
          false,
          true
        ],
        "disagree_frac": 0.5469,
        "p0_prefix": "```4 2 3 1\n3 1 2 4\n2 4 1 3\n1 4 3 2\n```",
        "p1_prefix": "4 2 3 1\n1 3 2 4\n2 4 1 3\n3 1 4 2"
      },
      {
        "task_id": "sudoku_hard_0001",
        "task_type": "sudoku_hard",
        "ok": [
          false,
          true
        ],
        "disagree_frac": 0.3438,
        "p0_prefix": "3 1 4 2 2 2 3 4 4 3 2 1 2 4 1 3",
        "p1_prefix": "1 3 4 2\n4 2 3 1 \n3 1 2 4\n2 4 1 3"
      },
      {
        "task_id": "countdown3_0000",
        "task_type": "countdown3",
        "ok": [
          true,
          false
        ],
        "disagree_frac": 0.0625,
        "p0_prefix": "(11 + 7) + 8",
        "p1_prefix": "(11 + 7) + 8 - 8"
      },
      {
        "task_id": "countdown3_0001",
        "task_type": "countdown3",
        "ok": [
          false,
          false
        ],
        "disagree_frac": 0.1094,
        "p0_prefix": "(9 + 5) * (5 - 1)",
        "p1_prefix": "(9 + 1) * 5"
      }
    ]
  }
}
```

### `idea_d_dllm_evo` (R2)
```json
{
  "mask_token_id": 126336,
  "nan_found": false,
  "gen_nfe": 6,
  "gen_latency_ms": 3073.07,
  "repair_masked_tokens": 9,
  "repair_nfe": 4,
  "repair_latency_ms": 1249.31,
  "peak_vram_gib": 6.607,
  "sample_output_prefix": "4 2 3\n1 4 2\n  3 \n  1 4",
  "batch_parity_exact_token_match_frac": 1.0,
  "batch_parity_max_conf_diff": 0.004891,
  "calibration": {
    "gen_len": 48,
    "gen_steps": 16,
    "d1_order_temp": 0.35,
    "sudoku_parent_acc": 0.25,
    "countdown_parent_acc": 0.0,
    "sudoku_digit_counts": [
      16,
      8,
      8,
      16
    ],
    "mean_disagree_frac": 0.3906,
    "sample_previews": [
      {
        "task_id": "sudoku_0000",
        "task_type": "sudoku",
        "ok": [
          true,
          false
        ],
        "disagree_frac": 0.625,
        "p0_prefix": "4 2 3 1\n1 3 2 4 \n2 4 1 3 \n3 1 4 2",
        "p1_prefix": "4 1 2 3 \n1 3 4 2"
      },
      {
        "task_id": "sudoku_0001",
        "task_type": "sudoku",
        "ok": [
          false,
          false
        ],
        "disagree_frac": 0.5417,
        "p0_prefix": "2 1\n4  3\n3  2\n1  2",
        "p1_prefix": "2 3 4 1\n1 4 2 3\n3 2 1 4\n4 1 2 3"
      },
      {
        "task_id": "countdown_0000",
        "task_type": "countdown",
        "ok": [
          false,
          false
        ],
        "disagree_frac": 0.1042,
        "p0_prefix": "(11 + 7) - 1",
        "p1_prefix": "(11 + 7) - 5 + 1"
      },
      {
        "task_id": "countdown_0001",
        "task_type": "countdown",
        "ok": [
          false,
          false
        ],
        "disagree_frac": 0.2917,
        "p0_prefix": "(12 - 11 - 9) + 1",
        "p1_prefix": "(9 - 1) + 12"
      }
    ]
  }
}
```
