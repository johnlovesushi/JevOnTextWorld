# E0015g3-C2toC4r2-cont: E0015 E0015g3-C2toC4r2-cont

- commit: `82fe479f92954b27a037325231c18ff89c7a957f` on `exp/E0015-calibration-channels`
- host: kn079, device: NVIDIA L40S, torch 2.14.1, transformers 5.22.2
- started: 2026-11-27T22:34:22-0500; report generated: 2026-11-29T22:09:36-0500
- run dir: `runs/E0015g3-C2toC4r2-cont`
- progress: 150 / 180 batches
- model: `runs/E0015g3-C2toC4r2/checkpoints/batch0030`, seed 17, eval seeds [17, 23]

## Configuration (non-default values)

```json
{
 "policy": {
  "max_reasoning_tokens": 0,
  "platt": true
 },
 "grpo": {
  "max_actions": 102,
  "lam": 0.3,
  "alpha": 0.1,
  "beta": 0.04,
  "warmup_batches": 5,
  "cal_loss": "bce",
  "cal_grad": "platt_only",
  "adv_norm": "mean"
 }
}
```

<details><summary>Full configuration</summary>

```json
{
 "policy": {
  "max_reasoning_tokens": 0,
  "reasoning_prefix": "Reasoning:",
  "answer_prefix": "Answer:",
  "prompt_format": "plain",
  "history_window": 8,
  "history_mode": "full",
  "confidence_prompt": "\nQuestion: will you complete the objective? Answer yes or no:",
  "yes_text": " yes",
  "no_text": " no",
  "forecast": true,
  "forecast_format": "after_eos",
  "forecast_question": "Will you complete the objective? Answer yes or no.",
  "chat_yes_text": "Yes",
  "chat_no_text": "No",
  "platt": true,
  "confidence_mode": "logit",
  "confidence_bins": 11,
  "verbal_prompt": "\nConfidence (0-100) that you will complete the objective:",
  "option_batch_size": 16
 },
 "grpo": {
  "games_per_batch": 4,
  "group_size": 8,
  "max_actions": 102,
  "lam": 0.3,
  "alpha": 0.1,
  "beta": 0.04,
  "clip_eps": 0.2,
  "adv_delta": 1e-08,
  "normalization": "token",
  "optimization_passes": 2,
  "learning_rate": 2e-06,
  "weight_decay": 0.0,
  "grad_clip": 1.0,
  "parallel_episodes": 32,
  "tis_cap": null,
  "warmup_batches": 5,
  "cal_loss": "bce",
  "cal_grad": "platt_only",
  "platt_lr": 0.01,
  "conf_advantage": "shared",
  "conf_coef": 1.0,
  "adv_norm": "mean"
 }
}
```

</details>

## Anomalies

- incomplete: 150 of 180 batches

## Validation

| batch | win rate | forecast Brier | constant-forecast Brier w(1-w) | mean p_t | mean length | episodes | eval s |
|---|---|---|---|---|---|---|---|
| 40 | 0.375 | 0.1651 | 0.1528 | 0.28 | 36.77 | 80 | 122.4 |
| 50 | 0.375 | 0.1384 | 0.1564 | 0.2342 | 35.61 | 80 | 115.9 |
| 60 | 0.375 | 0.1348 | 0.1556 | 0.221 | 35.99 | 80 | 114.1 |
| 70 | 0.375 | 0.1275 | 0.1558 | 0.2121 | 35.99 | 80 | 113.9 |
| 80 | 0.4 | 0.1524 | 0.1621 | 0.264 | 36.3 | 80 | 115.5 |
| 90 | 0.375 | 0.1783 | 0.1519 | 0.3061 | 35.61 | 80 | 114 |
| 100 | 0.3875 | 0.1935 | 0.152 | 0.3277 | 37.44 | 80 | 119.8 |
| 110 | 0.4 | 0.1647 | 0.1643 | 0.3108 | 35.51 | 80 | 112.5 |
| 120 | 0.375 | 0.1666 | 0.1447 | 0.3061 | 39.4 | 80 | 118.8 |
| 130 | 0.4 | 0.1896 | 0.1509 | 0.3303 | 40.01 | 80 | 122.8 |
| 140 | 0.375 | 0.1461 | 0.1567 | 0.2524 | 35.46 | 80 | 112.5 |
| 150 | 0.4 | 0.1559 | 0.1553 | 0.2496 | 38.36 | 80 | 127.8 |
| 160 | 0.375 | 0.1658 | 0.1512 | 0.2964 | 37.15 | 80 | 118.5 |
| 170 | 0.3875 | 0.1599 | 0.1531 | 0.2994 | 37.49 | 80 | 115.8 |
| 180 | 0.375 | 0.2173 | 0.1472 | 0.3596 | 39.39 | 80 | 127.2 |

Forecast logit s = l(yes) - l(no) during validation (one sample per decision, label z of its episode; AUC t0 uses the first decision of every episode only; the Brier columns above are over decisions too, w being the decision-weighted win rate):

| batch | AUC | AUC t0 | mean s (won) | mean s (lost) | mean s |
|---|---|---|---|---|---|
| 40 | 0.7997 | 0.584 | 14.94 | 11.04 | 11.77 |
| 50 | 0.8093 | 0.604 | 14.86 | 10.85 | 11.63 |
| 60 | 0.8109 | 0.6107 | 14.88 | 10.83 | 11.61 |
| 70 | 0.8149 | 0.5707 | 15.05 | 10.95 | 11.75 |
| 80 | 0.8052 | 0.5938 | 15.03 | 11.05 | 11.86 |
| 90 | 0.8065 | 0.6133 | 15.09 | 11.11 | 11.85 |
| 100 | 0.7927 | 0.5823 | 15 | 11.27 | 11.97 |
| 110 | 0.8121 | 0.5391 | 15.03 | 11.02 | 11.85 |
| 120 | 0.8203 | 0.6187 | 14.97 | 10.86 | 11.58 |
| 130 | 0.7989 | 0.5677 | 14.8 | 10.94 | 11.66 |
| 140 | 0.8064 | 0.5753 | 14.98 | 10.99 | 11.77 |
| 150 | 0.778 | 0.5417 | 14.91 | 11.28 | 11.98 |
| 160 | 0.8003 | 0.56 | 14.94 | 11.04 | 11.77 |
| 170 | 0.8195 | 0.5355 | 14.98 | 10.81 | 11.6 |
| 180 | 0.7739 | 0.5547 | 14.89 | 11.33 | 11.97 |

Calibration of p_t during validation (offset = |mean p - win rate|, log loss with p clipped to [0.01, 0.99], ECE over 10 equal-width bins, AUC within games, AUC gain over the step index t, fraction of p <= 0.005 or >= 0.995):

| batch | offset | log loss | ECE | AUC within | AUC gain over t | saturation |
|---|---|---|---|---|---|---|
| 40 | 0.0917 | 0.5643 | 0.1475 | – | 0.1026 | 0.2485 |
| 50 | 0.04014 | 0.4739 | 0.1083 | 0.5333 | 0.1071 | 0.2847 |
| 60 | 0.02823 | 0.4653 | 0.1005 | – | 0.1093 | 0.3022 |
| 70 | 0.019 | 0.4461 | 0.08999 | – | 0.1091 | 0.2852 |
| 80 | 0.06046 | 0.5187 | 0.1325 | – | 0.1054 | 0.2541 |
| 90 | 0.1193 | 0.5851 | 0.1682 | – | 0.1139 | 0.1955 |
| 100 | 0.1408 | 0.6386 | 0.1833 | 0.5344 | 0.1031 | 0.1699 |
| 110 | 0.1035 | 0.5605 | 0.1551 | – | 0.1091 | 0.1612 |
| 120 | 0.1307 | 0.5596 | 0.1668 | – | 0.1034 | 0.1824 |
| 130 | 0.1451 | 0.6313 | 0.1851 | – | 0.09572 | 0.1709 |
| 140 | 0.05786 | 0.4955 | 0.1228 | 0.535 | 0.1119 | 0.2587 |
| 150 | 0.05739 | 0.5205 | 0.1326 | – | 0.0953 | 0.2522 |
| 160 | 0.1106 | 0.566 | 0.1581 | – | 0.1032 | 0.1881 |
| 170 | 0.1106 | 0.5346 | 0.1541 | 0.5294 | 0.1065 | 0.1734 |
| 180 | 0.1803 | 0.7272 | 0.2272 | 0.5048 | 0.09111 | 0.1612 |

Sampling during validation (seconds are totals for the evaluation; the reasoning columns are the mean token count and the fractions ending with the answer prefix / EOS / the token cap):

| batch | s / decision | gen s | score s | env s | prompt s | reasoning tokens | answer | eos | cap | mean options |
|---|---|---|---|---|---|---|---|---|---|---|
| 40 | 0.04142 | 0.004 | 103.1 | 12.98 | 4.835 | 0 | – | – | – | – | 12.73 |
| 50 | 0.04032 | 0.004 | 97.08 | 12.37 | 4.593 | 0 | – | – | – | – | 12.07 |
| 60 | 0.03943 | 0.004 | 91.8 | 11.93 | 4.337 | 0 | – | – | – | – | 12.27 |
| 70 | 0.03934 | 0.004 | 95.63 | 12.4 | 4.492 | 0 | – | – | – | – | 12.31 |
| 80 | 0.03942 | 0.004 | 96.75 | 12.37 | 4.582 | 0 | – | – | – | – | 12.51 |
| 90 | 0.03971 | 0.004 | 95.72 | 12.03 | 4.555 | 0 | – | – | – | – | 12.97 |
| 100 | 0.03993 | 0.004 | 100.8 | 13.06 | 4.903 | 0 | – | – | – | – | 12.48 |
| 110 | 0.03947 | 0.004 | 94.78 | 12.09 | 4.541 | 0 | – | – | – | – | 12.28 |
| 120 | 0.0374 | 0.004 | 99.18 | 13.07 | 4.777 | 0 | – | – | – | – | 11.24 |
| 130 | 0.03811 | 0.004 | 98.45 | 13.01 | 4.7 | 0 | – | – | – | – | 11.26 |
| 140 | 0.03947 | 0.004 | 94.59 | 12.07 | 4.514 | 0 | – | – | – | – | 12.66 |
| 150 | 0.04137 | 0.004 | 99.13 | 12.6 | 4.868 | 0 | – | – | – | – | 12.57 |
| 160 | 0.0398 | 0.004 | 100.3 | 12.31 | 4.852 | 0 | – | – | – | – | 12.58 |
| 170 | 0.03845 | 0.004 | 92.68 | 12.32 | 4.442 | 0 | – | – | – | – | 11.2 |
| 180 | 0.04018 | 0.004 | 105.3 | 12.82 | 5.09 | 0 | – | – | – | – | 12.28 |

## Training (mean over the first and last 10 batches)

| metric | first [31, 40] | last [171, 180] |
|---|---|---|
| win_rate | 0.4688 | 0.5375 |
| mean_return | 0.6891 | 0.7678 |
| mean_bonus | 0.7344 | 0.7676 |
| mixed_groups | 0.1 | 0.3 |
| active_groups | 2.4 | 2.6 |
| mean_length | 26.99 | 33.41 |
| mean_forecast | 0.4061 | 0.3876 |
| mean_forecast_logit | 12.6 | 12.43 |
| cal_loss | 1.03 | 0.8945 |
| platt_a | 1.032 | 1.014 |
| platt_b | -14.42 | -13.82 |
| decisions | 863.8 | 1069 |
| reasoning_tokens | 0 | 0 |
| rollout_s | 40.71 | 54.74 |
| update_s | 262.4 | 339.7 |
| gen_s | 0.0018 | 0.002 |
| score_s | 30.05 | 33.02 |
| env_s | 4.269 | 4.42 |
| prompt_s | 1.413 | 1.611 |
| mean_reasoning_tokens | 0 | 0 |
| reasoning_end_answer | – | – |
| reasoning_end_eos | – | – |
| reasoning_end_cap | – | – |
| reasoning_end_cap_in_think | – | – |
| mean_options | 16.07 | 14.27 |
| behavior_old_mean_abs_diff | 0 | 0 |
| lr | 2e-06 | 2e-06 |
| mean_conf | – | – |
| mean_conf_hat | – | – |
| conf_entropy | – | – |
| conf_brier | – | – |
| mean_abs_conf_adv | – | – |
| first_pass_loss | 0.1045 | 0.0904 |
| last_pass_loss | 0.1173 | 0.09015 |
| first_pass_grad_norm | 6.855 | 4.076 |
| last_pass_grad_norm | 116.5 | 5.546 |
| first_pass_clip_frac | 0 | 0 |
| last_pass_clip_frac | 0.04979 | 0.0466 |
| first_pass_kl | 0.02264 | 0.02093 |
| last_pass_kl | 0.3541 | 0.02304 |
| first_pass_cal_loss | 1.03 | 0.8945 |
| last_pass_cal_loss | 1.025 | 0.8901 |
| first_pass_kl_old | 0 | 0 |
| last_pass_kl_old | 0.01623 | 0.01026 |
| first_pass_tis_mean_w | – | – |
| last_pass_tis_mean_w | – | – |
| first_pass_tis_capped_frac | – | – |
| last_pass_tis_capped_frac | – | – |
| first_pass_conf_loss | – | – |
| last_pass_conf_loss | – | – |
| first_pass_conf_clip_frac | – | – |
| last_pass_conf_clip_frac | – | – |
| first_pass_conf_kl | – | – |
| last_pass_conf_kl | – | – |
| sec_per_decision | 0.04713 | 0.0512 |
| sec_per_decision_with_update | 0.3509 | 0.3689 |

- peak GPU memory: 35.93 GiB
- max sampling vs training log-prob diff: 0
- cal_loss is the bce loss of the rollout forecasts (logged also when alpha = 0); first/last_pass_cal_loss are the values inside the update (0 when alpha = 0)

## Log tail

```
{"batch": 162, "split": "train", "rollout_s": 47.71, "update_s": 328.84, "reasoning_tokens": 0, "gpu_peak_gb": 33.7, "decisions": 760, "sec_per_decision": 0.06278099135348672, "gen_s": 0.002, "score_s": 41.443, "env_s": 3.924, "prompt_s": 1.994, "mean_reasoning_tokens": 0.0, "mean_options": 21.768421052631577, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.7158741141788886, "mean_bonus": 0.7195803805962951, "mean_length": 23.75, "mixed_groups": 0, "active_groups": 3, "mean_forecast": 0.5511757145484903, "mean_forecast_logit": 14.148969110689665, "cal_loss": 1.141293089171847, "cal_loss_kind": "bce", "platt_a": 0.9937193989753723, "platt_b": -13.897355079650879, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.12073867054692755, "grad_norm": 1.0859375, "clip_frac": 0.0, "kl": 0.04089328718087348, "cal_loss": 1.1412930891718485, "kl_old": 0.0}, {"loss": 0.12343095180926866, "grad_norm": 8.6875, "clip_frac": 0.05394736842105263, "kl": 0.05657769564033538, "cal_loss": 1.162226993032808, "kl_old": 0.010535158844370592}]}
{"batch": 163, "split": "train", "rollout_s": 55.87, "update_s": 379.26, "reasoning_tokens": 0, "gpu_peak_gb": 33.36, "decisions": 1328, "sec_per_decision": 0.042072082858487785, "gen_s": 0.003, "score_s": 47.451, "env_s": 6.28, "prompt_s": 1.767, "mean_reasoning_tokens": 0.0, "mean_options": 12.331325301204819, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.9810869875895907, "mean_bonus": 0.770289958631969, "mean_length": 41.5, "mixed_groups": 0, "active_groups": 1, "mean_forecast": 0.2356852605634921, "mean_forecast_logit": 9.699052457349847, "cal_loss": 0.961745293272678, "cal_loss_kind": "bce", "platt_a": 0.9944589138031006, "platt_b": -13.892477989196777, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.09633858211391466, "grad_norm": 0.63671875, "clip_frac": 0.0, "kl": 0.0041013425905014715, "cal_loss": 0.9617452932726884, "kl_old": 0.0}, {"loss": 0.09462024278357395, "grad_norm": 1.0625, "clip_frac": 0.01957831325301205, "kl": 0.0072573137871223235, "cal_loss": 0.9432994821409526, "kl_old": 0.005430286368691778}]}
{"batch": 164, "split": "train", "rollout_s": 64.94, "update_s": 361.37, "reasoning_tokens": 0, "gpu_peak_gb": 35.91, "decisions": 1279, "sec_per_decision": 0.05077254296840402, "gen_s": 0.001, "score_s": 23.782, "env_s": 2.945, "prompt_s": 1.143, "mean_reasoning_tokens": 0.0, "mean_options": 10.755277560594214, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.28125, "mean_return": 0.5154120843113962, "mean_bonus": 0.7805402810379874, "mean_length": 39.96875, "mixed_groups": 1, "active_groups": 3, "mean_forecast": 0.18126416243158347, "mean_forecast_logit": 10.514198191376568, "cal_loss": 0.8073046108504613, "cal_loss_kind": "bce", "platt_a": 0.9985025525093079, "platt_b": -13.884337425231934, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.0811138030147811, "grad_norm": 8.625, "clip_frac": 0.0, "kl": 0.009830107256667695, "cal_loss": 0.8073046108504621, "kl_old": 0.0}, {"loss": 0.08244487596476091, "grad_norm": 8.3125, "clip_frac": 0.017982799061767005, "kl": 0.006616332443568101, "cal_loss": 0.8205805700313403, "kl_old": 0.0030702167977757337}]}
{"batch": 165, "split": "train", "rollout_s": 28.17, "update_s": 171.23, "reasoning_tokens": 0, "gpu_peak_gb": 30.81, "decisions": 425, "sec_per_decision": 0.06628662502064424, "gen_s": 0.001, "score_s": 12.255, "env_s": 1.896, "prompt_s": 0.608, "mean_reasoning_tokens": 0.0, "mean_options": 24.872941176470587, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.3125, "mean_return": 0.5198092294547423, "mean_bonus": 0.6910307648491408, "mean_length": 13.28125, "mixed_groups": 1, "active_groups": 2, "mean_forecast": 0.527407721693025, "mean_forecast_logit": 13.886893826652976, "cal_loss": 1.023777002399642, "cal_loss_kind": "bce", "platt_a": 1.00149405002594, "platt_b": -13.877185821533203, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.10264685521451611, "grad_norm": 21.5, "clip_frac": 0.0, "kl": 0.004488039326676443, "cal_loss": 1.0237770023996424, "kl_old": 0.0}, {"loss": 0.0993445757567315, "grad_norm": 5.71875, "clip_frac": 0.007058823529411765, "kl": 0.0059357622224989436, "cal_loss": 1.0021901648959126, "kl_old": 0.0032918293335858512}]}
{"batch": 166, "split": "train", "rollout_s": 55.82, "update_s": 373.92, "reasoning_tokens": 0, "gpu_peak_gb": 35.77, "decisions": 1188, "sec_per_decision": 0.046982372850681395, "gen_s": 0.001, "score_s": 34.367, "env_s": 3.253, "prompt_s": 1.571, "mean_reasoning_tokens": 0.0, "mean_options": 13.847643097643097, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.9950007916353383, "mean_bonus": 0.8166693054511274, "mean_length": 37.125, "mixed_groups": 0, "active_groups": 1, "mean_forecast": 0.2690193105287347, "mean_forecast_logit": 11.09890931704229, "cal_loss": 0.6900755649101264, "cal_loss_kind": "bce", "platt_a": 1.0002235174179077, "platt_b": -13.874014854431152, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.06874998944149979, "grad_norm": 0.5546875, "clip_frac": 0.0, "kl": 0.0033915940178330497, "cal_loss": 0.6900755649101262, "kl_old": 0.0}, {"loss": 0.06969310000737039, "grad_norm": 0.90625, "clip_frac": 0.034511784511784514, "kl": 0.0033292455514809033, "cal_loss": 0.6993817929228969, "kl_old": 0.0038025144374731817}]}
{"batch": 167, "split": "train", "rollout_s": 42.29, "update_s": 247.01, "reasoning_tokens": 0, "gpu_peak_gb": 30.8, "decisions": 899, "sec_per_decision": 0.0470397634156156, "gen_s": 0.003, "score_s": 34.968, "env_s": 5.108, "prompt_s": 1.909, "mean_reasoning_tokens": 0.0, "mean_options": 11.283648498331479, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.4375, "mean_return": 0.6531439166092717, "mean_bonus": 0.7188130553642391, "mean_length": 28.09375, "mixed_groups": 1, "active_groups": 4, "mean_forecast": 0.27532587178534873, "mean_forecast_logit": 11.616227424714934, "cal_loss": 1.0777251338102896, "cal_loss_kind": "bce", "platt_a": 1.001286268234253, "platt_b": -13.868830680847168, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.1336967628791399, "grad_norm": 5.5625, "clip_frac": 0.0, "kl": 0.02495872247974583, "cal_loss": 1.0777251338102922, "kl_old": 0.0}, {"loss": 0.13561331489256645, "grad_norm": 5.46875, "clip_frac": 0.07230255839822025, "kl": 0.023720713625751722, "cal_loss": 1.093037963987478, "kl_old": 0.010087753429561357}]}
{"batch": 168, "split": "train", "rollout_s": 48.9, "update_s": 276.57, "reasoning_tokens": 0, "gpu_peak_gb": 32.33, "decisions": 1266, "sec_per_decision": 0.03862290661105236, "gen_s": 0.003, "score_s": 40.233, "env_s": 6.569, "prompt_s": 1.799, "mean_reasoning_tokens": 0.0, "mean_options": 6.8420221169036335, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.25, "mean_return": 0.4914867110528405, "mean_bonus": 0.8049557035094683, "mean_length": 39.5625, "mixed_groups": 0, "active_groups": 4, "mean_forecast": 0.11857047574572088, "mean_forecast_logit": 9.605173603618315, "cal_loss": 1.0901704029322745, "cal_loss_kind": "bce", "platt_a": 1.002992868423462, "platt_b": -13.862933158874512, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.11955039690039371, "grad_norm": 1.8984375, "clip_frac": 0.0, "kl": 0.024621365762699625, "cal_loss": 1.0901704029322739, "kl_old": 0.0}, {"loss": 0.11711370296136181, "grad_norm": 2.390625, "clip_frac": 0.08925750394944708, "kl": 0.02118267313320887, "cal_loss": 1.065514043115381, "kl_old": 0.009486428275115871}]}
{"batch": 169, "split": "train", "rollout_s": 24.69, "update_s": 155.72, "reasoning_tokens": 0, "gpu_peak_gb": 33.66, "decisions": 416, "sec_per_decision": 0.059362149582459375, "gen_s": 0.0, "score_s": 12.328, "env_s": 2.209, "prompt_s": 0.562, "mean_reasoning_tokens": 0.0, "mean_options": 20.932692307692307, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.7222759078198128, "mean_bonus": 0.7409196927327093, "mean_length": 13.0, "mixed_groups": 0, "active_groups": 1, "mean_forecast": 0.5877614094536582, "mean_forecast_logit": 14.288948031572195, "cal_loss": 0.9369226544755909, "cal_loss_kind": "bce", "platt_a": 1.0045052766799927, "platt_b": -13.856863021850586, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.09371414756191143, "grad_norm": 0.83203125, "clip_frac": 0.0, "kl": 0.0005469566831986106, "cal_loss": 0.9369226544755908, "kl_old": 0.0}, {"loss": 0.0937083800658911, "grad_norm": 2.09375, "clip_frac": 0.004807692307692308, "kl": 0.0017920461793740593, "cal_loss": 0.9363742584407908, "kl_old": 0.0002797085505265456}]}
{"batch": 170, "split": "train", "rollout_s": 68.61, "update_s": 421.89, "reasoning_tokens": 0, "gpu_peak_gb": 33.83, "decisions": 1248, "sec_per_decision": 0.05497450457933622, "gen_s": 0.004, "score_s": 58.138, "env_s": 6.601, "prompt_s": 3.412, "mean_reasoning_tokens": 0.0, "mean_options": 12.491987179487179, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.9670901492603804, "mean_bonus": 0.7236338308679348, "mean_length": 39.0, "mixed_groups": 0, "active_groups": 2, "mean_forecast": 0.4523579597518666, "mean_forecast_logit": 13.398100993572138, "cal_loss": 1.0201649859313962, "cal_loss_kind": "bce", "platt_a": 1.0042359828948975, "platt_b": -13.85240650177002, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.10243823876521674, "grad_norm": 1.484375, "clip_frac": 0.0, "kl": 0.010543431479737776, "cal_loss": 1.0201649859313957, "kl_old": 0.0}, {"loss": 0.10292560170955767, "grad_norm": 9.5625, "clip_frac": 0.052884615384615384, "kl": 0.027876714123612936, "cal_loss": 1.0179528729986407, "kl_old": 0.013413655117918283}]}
{"batch": 170, "split": "val", "eval_s": 115.81, "episodes": 80, "win_rate": 0.3875, "mean_length": 37.4875, "gpu_peak_gb": 17.42, "forecast_offset": 0.11064053838255952, "forecast_logloss": 0.5346410776182224, "forecast_ece": 0.15412589359715378, "forecast_auc_within": 0.5294117647058824, "forecast_auc_t_only": 0.8265497669703532, "forecast_auc_t_plus": 0.9330401037559237, "forecast_auc_step_gain": 0.10649033678557052, "forecast_saturation": 0.17339113037679227, "forecast_brier": 0.15991587126124066, "forecast_brier_const": 0.15311072347001073, "mean_forecast": 0.29937011490806803, "mean_forecast_logit": 11.597425918413743, "forecast_auc": 0.8194866231251969, "forecast_auc_t0": 0.5355497037524687, "forecast_s_mean_win": 14.981175292928311, "forecast_s_mean_lose": 10.810248710861238, "decisions": 2999, "sec_per_decision": 0.03845133706703707, "gen_s": 0.004, "score_s": 92.683, "env_s": 12.32, "prompt_s": 4.442, "mean_reasoning_tokens": 0.0, "mean_options": 11.19939979993331, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.10s/it]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.10s/it]
{"batch": 171, "split": "train", "rollout_s": 49.73, "update_s": 308.11, "reasoning_tokens": 0, "gpu_peak_gb": 32.73, "decisions": 1209, "sec_per_decision": 0.04113341344102934, "gen_s": 0.001, "score_s": 27.167, "env_s": 3.442, "prompt_s": 1.31, "mean_reasoning_tokens": 0.0, "mean_options": 10.052936311000828, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 1.010388668810162, "mean_bonus": 0.8679622293672067, "mean_length": 37.78125, "mixed_groups": 0, "active_groups": 2, "mean_forecast": 0.24420779559391914, "mean_forecast_logit": 11.015981106249333, "cal_loss": 0.4463038370922255, "cal_loss_kind": "bce", "platt_a": 1.0056215524673462, "platt_b": -13.846343040466309, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.045566494565482785, "grad_norm": 5.6875, "clip_frac": 0.0, "kl": 0.025467752335397206, "cal_loss": 0.4463038370922314, "kl_old": 0.0}, {"loss": 0.04435963216430938, "grad_norm": 2.25, "clip_frac": 0.021505376344086023, "kl": 0.009060366567776507, "cal_loss": 0.4403932342494434, "kl_old": 0.003333896620397828}]}
{"batch": 172, "split": "train", "rollout_s": 39.8, "update_s": 252.93, "reasoning_tokens": 0, "gpu_peak_gb": 33.21, "decisions": 791, "sec_per_decision": 0.05030996579436677, "gen_s": 0.003, "score_s": 33.274, "env_s": 4.717, "prompt_s": 1.512, "mean_reasoning_tokens": 0.0, "mean_options": 15.24905183312263, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.7172006278351182, "mean_bonus": 0.7240020927837273, "mean_length": 24.71875, "mixed_groups": 0, "active_groups": 2, "mean_forecast": 0.32349012584268255, "mean_forecast_logit": 11.465083803449359, "cal_loss": 1.3862808840326086, "cal_loss_kind": "bce", "platt_a": 1.0103318691253662, "platt_b": -13.837652206420898, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.14116528258617222, "grad_norm": 1.046875, "clip_frac": 0.0, "kl": 0.028204761375514788, "cal_loss": 1.3862808840326157, "kl_old": 0.0}, {"loss": 0.1379495910263273, "grad_norm": 0.640625, "clip_frac": 0.03286978508217446, "kl": 0.025094992986855476, "cal_loss": 1.3553026924377645, "kl_old": 0.0017051871597540816}]}
{"batch": 173, "split": "train", "rollout_s": 36.97, "update_s": 184.77, "reasoning_tokens": 0, "gpu_peak_gb": 32.0, "decisions": 493, "sec_per_decision": 0.07499311613504592, "gen_s": 0.0, "score_s": 7.204, "env_s": 1.936, "prompt_s": 0.321, "mean_reasoning_tokens": 0.0, "mean_options": 19.912778904665313, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.720574627846411, "mean_bonus": 0.7352487594880368, "mean_length": 15.40625, "mixed_groups": 0, "active_groups": 3, "mean_forecast": 0.5397319554116432, "mean_forecast_logit": 13.737878130125468, "cal_loss": 1.1470854689111267, "cal_loss_kind": "bce", "platt_a": 1.0161824226379395, "platt_b": -13.827479362487793, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.11652666440464543, "grad_norm": 4.84375, "clip_frac": 0.0, "kl": 0.016822548937018206, "cal_loss": 1.1470854689111263, "kl_old": 0.0}, {"loss": 0.11486680299547913, "grad_norm": 5.40625, "clip_frac": 0.07302231237322515, "kl": 0.019914053493404627, "cal_loss": 1.1251435423037002, "kl_old": 0.009863177129269613}]}
{"batch": 174, "split": "train", "rollout_s": 74.17, "update_s": 499.85, "reasoning_tokens": 0, "gpu_peak_gb": 33.47, "decisions": 1329, "sec_per_decision": 0.05580538928374211, "gen_s": 0.003, "score_s": 40.844, "env_s": 4.79, "prompt_s": 2.475, "mean_reasoning_tokens": 0.0, "mean_options": 14.38525206922498, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.7090038027003733, "mean_bonus": 0.6966793423345778, "mean_length": 41.53125, "mixed_groups": 0, "active_groups": 3, "mean_forecast": 0.6281773717772633, "mean_forecast_logit": 14.417863299023217, "cal_loss": 0.9090971166751349, "cal_loss_kind": "bce", "platt_a": 1.020463466644287, "platt_b": -13.818427085876465, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.09305191041414673, "grad_norm": 1.6953125, "clip_frac": 0.0, "kl": 0.038571559324484694, "cal_loss": 0.9090971166751358, "kl_old": 0.0}, {"loss": 0.09219288321656904, "grad_norm": 6.78125, "clip_frac": 0.11587659894657637, "kl": 0.046529962511460715, "cal_loss": 0.8957174191621107, "kl_old": 0.03020253255010279}]}
{"batch": 175, "split": "train", "rollout_s": 73.73, "update_s": 472.17, "reasoning_tokens": 0, "gpu_peak_gb": 34.2, "decisions": 1322, "sec_per_decision": 0.055768681185689166, "gen_s": 0.004, "score_s": 62.123, "env_s": 7.47, "prompt_s": 3.474, "mean_reasoning_tokens": 0.0, "mean_options": 15.545385779122542, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.46875, "mean_return": 0.7076765320368765, "mean_bonus": 0.7964217734562551, "mean_length": 41.3125, "mixed_groups": 1, "active_groups": 3, "mean_forecast": 0.45410563738427706, "mean_forecast_logit": 13.230385827224662, "cal_loss": 0.6883354266707449, "cal_loss_kind": "bce", "platt_a": 1.0204393863677979, "platt_b": -13.813581466674805, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.07259497893710432, "grad_norm": 11.375, "clip_frac": 0.0, "kl": 0.02224341439926618, "cal_loss": 0.6883354266707458, "kl_old": 0.0}, {"loss": 0.07398906353114398, "grad_norm": 11.8125, "clip_frac": 0.0680786686838124, "kl": 0.034656553960537184, "cal_loss": 0.695717587521633, "kl_old": 0.019336502914529704}]}
{"batch": 176, "split": "train", "rollout_s": 39.13, "update_s": 263.19, "reasoning_tokens": 0, "gpu_peak_gb": 33.34, "decisions": 1037, "sec_per_decision": 0.037729275490991636, "gen_s": 0.001, "score_s": 25.676, "env_s": 3.551, "prompt_s": 1.19, "mean_reasoning_tokens": 0.0, "mean_options": 8.46383799421408, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.25, "mean_return": 0.4851167463588715, "mean_bonus": 0.7837224878629049, "mean_length": 32.40625, "mixed_groups": 0, "active_groups": 2, "mean_forecast": 0.23469953215860634, "mean_forecast_logit": 11.03104913338171, "cal_loss": 0.8917347538127036, "cal_loss_kind": "bce", "platt_a": 1.0174695253372192, "platt_b": -13.811909675598145, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.08667866309667716, "grad_norm": 1.1953125, "clip_frac": 0.0, "kl": 0.006827014219144356, "cal_loss": 0.8917347538127056, "kl_old": 0.0}, {"loss": 0.08377354790309255, "grad_norm": 6.1875, "clip_frac": 0.02507232401157184, "kl": 0.013157187283397698, "cal_loss": 0.8579322092413857, "kl_old": 0.013341182625512147}]}
{"batch": 177, "split": "train", "rollout_s": 58.39, "update_s": 336.04, "reasoning_tokens": 0, "gpu_peak_gb": 33.95, "decisions": 791, "sec_per_decision": 0.07381421576257602, "gen_s": 0.001, "score_s": 20.487, "env_s": 2.799, "prompt_s": 0.995, "mean_reasoning_tokens": 0.0, "mean_options": 20.991150442477878, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.9617425228539501, "mean_bonus": 0.7058084095131668, "mean_length": 24.71875, "mixed_groups": 0, "active_groups": 2, "mean_forecast": 0.5716095110295545, "mean_forecast_logit": 14.191377877284845, "cal_loss": 0.9633537969038286, "cal_loss_kind": "bce", "platt_a": 1.0141668319702148, "platt_b": -13.810556411743164, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.09748942456133136, "grad_norm": 1.0703125, "clip_frac": 0.0, "kl": 0.026086933490694263, "cal_loss": 0.9633537969038273, "kl_old": 0.0}, {"loss": 0.1004375391850374, "grad_norm": 12.0625, "clip_frac": 0.0606826801517067, "kl": 0.03461768181339782, "cal_loss": 0.9888542985904856, "kl_old": 0.01340980445389199}]}
{"batch": 178, "split": "train", "rollout_s": 60.18, "update_s": 395.52, "reasoning_tokens": 0, "gpu_peak_gb": 32.91, "decisions": 1465, "sec_per_decision": 0.04108000810642698, "gen_s": 0.003, "score_s": 50.47, "env_s": 7.136, "prompt_s": 2.154, "mean_reasoning_tokens": 0.0, "mean_options": 11.392491467576791, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.375, "mean_return": 0.6028714723298039, "mean_bonus": 0.7595715744326798, "mean_length": 45.78125, "mixed_groups": 1, "active_groups": 4, "mean_forecast": 0.22466436260256284, "mean_forecast_logit": 11.178027847602506, "cal_loss": 0.9832968188787793, "cal_loss_kind": "bce", "platt_a": 1.013168215751648, "platt_b": -13.806967735290527, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.09726806237175545, "grad_norm": 10.4375, "clip_frac": 0.0, "kl": 0.013749131267687786, "cal_loss": 0.9832968188787805, "kl_old": 0.0}, {"loss": 0.09972667519660128, "grad_norm": 7.15625, "clip_frac": 0.023890784982935155, "kl": 0.021580185348212037, "cal_loss": 1.004134786244852, "kl_old": 0.0037876411102737585}]}
{"batch": 179, "split": "train", "rollout_s": 39.03, "update_s": 232.93, "reasoning_tokens": 0, "gpu_peak_gb": 31.09, "decisions": 1106, "sec_per_decision": 0.03528975211690175, "gen_s": 0.003, "score_s": 32.645, "env_s": 4.938, "prompt_s": 1.196, "mean_reasoning_tokens": 0.0, "mean_options": 7.115732368896926, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.53125, "mean_return": 0.7875940339441764, "mean_bonus": 0.8544801131472545, "mean_length": 34.5625, "mixed_groups": 1, "active_groups": 3, "mean_forecast": 0.18164608395117882, "mean_forecast_logit": 10.275520519580807, "cal_loss": 0.605464811358807, "cal_loss_kind": "bce", "platt_a": 1.0121346712112427, "platt_b": -13.803275108337402, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.06360113499999898, "grad_norm": 1.3125, "clip_frac": 0.0, "kl": 0.005414389339737878, "cal_loss": 0.605464811358806, "kl_old": 0.0}, {"loss": 0.0637730422124605, "grad_norm": 1.3515625, "clip_frac": 0.017179023508137433, "kl": 0.006050029577788991, "cal_loss": 0.6075651922062502, "kl_old": 0.0015178146026018084}]}
{"batch": 180, "split": "train", "rollout_s": 76.31, "update_s": 451.21, "reasoning_tokens": 0, "gpu_peak_gb": 33.7, "decisions": 1149, "sec_per_decision": 0.06641042471139508, "gen_s": 0.001, "score_s": 30.324, "env_s": 3.425, "prompt_s": 1.484, "mean_reasoning_tokens": 0.0, "mean_options": 19.565709312445605, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.9755296526471052, "mean_bonus": 0.7517655088236842, "mean_length": 35.90625, "mixed_groups": 0, "active_groups": 2, "mean_forecast": 0.4732337707379676, "mean_forecast_logit": 13.744876038208538, "cal_loss": 0.9237850070539083, "cal_loss_kind": "bce", "platt_a": 1.0125219821929932, "platt_b": -13.798497200012207, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.09002080215566366, "grad_norm": 2.09375, "clip_frac": 0.0, "kl": 0.025926576701790882, "cal_loss": 0.9237850070539031, "kl_old": 0.0}, {"loss": 0.09041137164808788, "grad_norm": 1.8125, "clip_frac": 0.0278503046127067, "kl": 0.01969403617591882, "cal_loss": 0.9301086310960567, "kl_old": 0.006094224044195562}]}
{"batch": 180, "split": "val", "eval_s": 127.25, "episodes": 80, "win_rate": 0.375, "mean_length": 39.3875, "gpu_peak_gb": 17.42, "forecast_offset": 0.1802735308362526, "forecast_logloss": 0.7271851220913866, "forecast_ece": 0.2272273800352704, "forecast_auc_within": 0.5048091720529394, "forecast_auc_t_only": 0.828808286963842, "forecast_auc_t_plus": 0.9199145843171879, "forecast_auc_step_gain": 0.09110629735334586, "forecast_saturation": 0.1612186607426214, "forecast_brier": 0.2172554798243549, "forecast_brier_const": 0.14715674128225553, "mean_forecast": 0.35958168697716025, "mean_forecast_logit": 11.970484391578376, "forecast_auc": 0.7738500023954719, "forecast_auc_t0": 0.5546666666666666, "forecast_s_mean_win": 14.887701331619668, "forecast_s_mean_lose": 11.333118741492015, "decisions": 3151, "sec_per_decision": 0.04018109066453823, "gen_s": 0.004, "score_s": 105.275, "env_s": 12.821, "prompt_s": 5.09, "mean_reasoning_tokens": 0.0, "mean_options": 12.280863218026024, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.31s/it]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.31s/it]
finished 2026-11-28T15:26:08-05:00, wall time 60774 s
```

## Executor notes

_(executor: deviations from the issue, problems met, your reading of the results, open questions)_
