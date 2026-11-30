# E0015g6-C4toC4-cont: E0015 E0015g6-C4toC4-cont

- commit: `82fe479f92954b27a037325231c18ff89c7a957f` on `exp/E0015-calibration-channels`
- host: kn078, device: NVIDIA L40S, torch 2.14.1, transformers 5.22.2
- started: 2026-11-27T22:34:18-0500; report generated: 2026-11-29T22:09:44-0500
- run dir: `runs/E0015g6-C4toC4-cont`
- progress: 120 / 180 batches
- model: `runs/E0015g6-C4toC4/checkpoints/batch0060`, seed 17, eval seeds [17, 23]

## Configuration (non-default values)

```json
{
 "policy": {
  "max_reasoning_tokens": 0,
  "forecast": false,
  "confidence_mode": "verbal",
  "confidence_bins": 101
 },
 "grpo": {
  "max_actions": 102,
  "lam": 0.3,
  "beta": 0.04,
  "warmup_batches": 5,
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
  "forecast": false,
  "forecast_format": "after_eos",
  "forecast_question": "Will you complete the objective? Answer yes or no.",
  "chat_yes_text": "Yes",
  "chat_no_text": "No",
  "platt": false,
  "confidence_mode": "verbal",
  "confidence_bins": 101,
  "verbal_prompt": "\nConfidence (0-100) that you will complete the objective:",
  "option_batch_size": 16
 },
 "grpo": {
  "games_per_batch": 4,
  "group_size": 8,
  "max_actions": 102,
  "lam": 0.3,
  "alpha": 0.0,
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
  "cal_loss": "brier",
  "cal_grad": "full",
  "platt_lr": 0.01,
  "conf_advantage": "shared",
  "conf_coef": 1.0,
  "adv_norm": "mean"
 }
}
```

</details>

## Anomalies

- incomplete: 120 of 180 batches
- sampling vs training log-prob max diff 2.34 > 0.05 (rollouts are off-policy by that much)

## Validation

| batch | win rate | forecast Brier | constant-forecast Brier w(1-w) | mean p_t | mean length | episodes | eval s |
|---|---|---|---|---|---|---|---|
| 70 | 0.625 | – | – | – | 40.74 | 80 | 1019 |
| 80 | 0.525 | – | – | – | 42.15 | 80 | 1051 |
| 90 | 0.5625 | – | – | – | 42.67 | 80 | 927.4 |
| 100 | 0.525 | – | – | – | 42.61 | 80 | 935.7 |
| 110 | 0.6375 | – | – | – | 37.81 | 80 | 980.4 |
| 120 | 0.55 | – | – | – | 37.67 | 80 | 896.3 |
| 130 | 0.5875 | – | – | – | 38.31 | 80 | 969.6 |
| 140 | 0.625 | – | – | – | 38.74 | 80 | 960.8 |
| 150 | 0.5875 | – | – | – | 38.33 | 80 | 910.5 |
| 160 | 0.6375 | – | – | – | 37.11 | 80 | 870.4 |
| 170 | 0.575 | – | – | – | 39.81 | 80 | 919.4 |
| 180 | 0.5875 | – | – | – | 36.99 | 80 | 879.1 |

Verbal confidence during validation (c-hat = sum_m pi^c(m) v_m per decision; Brier and AUC of c-hat against z; entropy of pi^c in nats; the last six columns as for p_t):

| batch | Brier | const Brier | mean c-hat | AUC | AUC t0 | entropy | offset | log loss | ECE | AUC within | AUC gain over t | saturation |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 70 | 0.3646 | 0.2497 | 0.8232 | 0.5412 | 0.5623 | 1.718 | 0.3412 | 1.025 | 0.3412 | 0.5393 | 0.01795 | 0 |
| 80 | 0.4817 | 0.2192 | 0.8332 | 0.4977 | 0.5984 | 1.712 | 0.5087 | 1.336 | 0.5087 | 0.5642 | 0.01077 | 0 |
| 90 | 0.4639 | 0.2325 | 0.8469 | 0.5127 | 0.5956 | 1.665 | 0.4793 | 1.329 | 0.4793 | 0.5173 | 0.01524 | 0 |
| 100 | 0.4818 | 0.2215 | 0.8303 | 0.4402 | 0.6278 | 1.738 | 0.4991 | 1.334 | 0.4991 | 0.5503 | 0.001598 | 0 |
| 110 | 0.342 | 0.2496 | 0.8246 | 0.5492 | 0.5805 | 1.726 | 0.3046 | 0.9593 | 0.3046 | 0.6065 | 0.02003 | 0 |
| 120 | 0.3828 | 0.248 | 0.8298 | 0.579 | 0.566 | 1.649 | 0.3749 | 1.072 | 0.3749 | 0.5316 | 0.02965 | 0 |
| 130 | 0.404 | 0.2452 | 0.8312 | 0.543 | 0.5113 | 1.669 | 0.4002 | 1.135 | 0.4002 | 0.5358 | 0.01855 | 0 |
| 140 | 0.3598 | 0.2492 | 0.8112 | 0.5657 | 0.525 | 1.782 | 0.3388 | 0.9973 | 0.3396 | 0.5696 | 0.02846 | 0 |
| 150 | 0.3995 | 0.2451 | 0.8247 | 0.5405 | 0.5764 | 1.765 | 0.3948 | 1.106 | 0.3949 | 0.5222 | 0.02225 | 0 |
| 160 | 0.3181 | 0.2455 | 0.839 | 0.5561 | 0.6535 | 1.696 | 0.2722 | 0.9058 | 0.2723 | 0.5818 | 0.01018 | 0 |
| 170 | 0.4275 | 0.2394 | 0.8302 | 0.5268 | 0.6125 | 1.756 | 0.4333 | 1.19 | 0.4333 | 0.5125 | 0.01511 | 0 |
| 180 | 0.3779 | 0.25 | 0.846 | 0.4887 | 0.6315 | 1.622 | 0.3495 | 1.093 | 0.3495 | 0.5128 | 0.001143 | 0 |

Sampling during validation (seconds are totals for the evaluation; the reasoning columns are the mean token count and the fractions ending with the answer prefix / EOS / the token cap):

| batch | s / decision | gen s | score s | env s | prompt s | reasoning tokens | answer | eos | cap | mean options |
|---|---|---|---|---|---|---|---|---|---|---|
| 70 | 0.3123 | 0.004 | 995.8 | 14.82 | 6.353 | 0 | – | – | – | – | 15.17 |
| 80 | 0.3113 | 0.004 | 1026 | 15.61 | 7.002 | 0 | – | – | – | – | 15.47 |
| 90 | 0.2712 | 0.004 | 868.5 | 14.69 | 6.074 | 0 | – | – | – | – | 14.13 |
| 100 | 0.2742 | 0.004 | 878.2 | 14.98 | 6.281 | 0 | – | – | – | – | 14.4 |
| 110 | 0.3238 | 0.004 | 959.9 | 13.1 | 5.628 | 0 | – | – | – | – | 16.53 |
| 120 | 0.297 | 0.004 | 875.5 | 13.46 | 5.632 | 0 | – | – | – | – | 15.28 |
| 130 | 0.3158 | 0.005 | 890.8 | 13.54 | 5.879 | 0 | – | – | – | – | 15.91 |
| 140 | 0.3095 | 0.004 | 872.9 | 13.28 | 5.51 | 0 | – | – | – | – | 15.65 |
| 150 | 0.2966 | 0.005 | 818.9 | 14.18 | 6.202 | 0 | – | – | – | – | 14.93 |
| 160 | 0.2928 | 0.004 | 850.5 | 12.7 | 5.475 | 0 | – | – | – | – | 15.04 |
| 170 | 0.2883 | 0.004 | 897.4 | 14.08 | 5.997 | 0 | – | – | – | – | 15.04 |
| 180 | 0.2968 | 0.003 | 774.1 | 12.37 | 5.28 | 0 | – | – | – | – | 14.93 |

## Training (mean over the first and last 10 batches)

| metric | first [61, 70] | last [171, 180] |
|---|---|---|
| win_rate | 0.8187 | 0.8531 |
| mean_return | 1.064 | 1.105 |
| mean_bonus | 0.8159 | 0.8399 |
| mixed_groups | 1.6 | 1.1 |
| active_groups | 4 | 4 |
| mean_length | 28.38 | 24.3 |
| mean_forecast | – | – |
| mean_forecast_logit | – | – |
| cal_loss | – | – |
| platt_a | – | – |
| platt_b | – | – |
| decisions | 908 | 777.5 |
| reasoning_tokens | 0 | 0 |
| rollout_s | 450.2 | 381.5 |
| update_s | 420.7 | 343 |
| gen_s | 0.0021 | 0.0015 |
| score_s | 370.1 | 272.8 |
| env_s | 4.709 | 3.808 |
| prompt_s | 1.973 | 1.678 |
| mean_reasoning_tokens | 0 | 0 |
| reasoning_end_answer | – | – |
| reasoning_end_eos | – | – |
| reasoning_end_cap | – | – |
| reasoning_end_cap_in_think | – | – |
| mean_options | 23.29 | 21.66 |
| behavior_old_mean_abs_diff | 0.06037 | 0.05719 |
| lr | 2e-06 | 2e-06 |
| mean_conf | 0.8343 | 0.8327 |
| mean_conf_hat | 0.8374 | 0.8328 |
| conf_entropy | 1.669 | 1.716 |
| conf_brier | 0.2563 | 0.2014 |
| mean_abs_conf_adv | – | – |
| first_pass_loss | 0.06106 | 0.003419 |
| last_pass_loss | 0.06541 | 0.004591 |
| first_pass_grad_norm | 15.35 | 10.24 |
| last_pass_grad_norm | 24.98 | 8.334 |
| first_pass_clip_frac | 0 | 0 |
| last_pass_clip_frac | 0.03459 | 0.02283 |
| first_pass_kl | 0.006656 | 0.00787 |
| last_pass_kl | 0.009403 | 0.009448 |
| first_pass_cal_loss | 0 | 0 |
| last_pass_cal_loss | 0 | 0 |
| first_pass_kl_old | -1.193e-11 | 0 |
| last_pass_kl_old | 0.003338 | 0.002097 |
| first_pass_tis_mean_w | – | – |
| last_pass_tis_mean_w | – | – |
| first_pass_tis_capped_frac | – | – |
| last_pass_tis_capped_frac | – | – |
| first_pass_conf_loss | 0.03146 | 0.002088 |
| last_pass_conf_loss | 0.03544 | 0.002865 |
| first_pass_conf_clip_frac | 0 | 0 |
| last_pass_conf_clip_frac | 0.2646 | 0.2113 |
| first_pass_conf_kl | 0.05327 | 0.02677 |
| last_pass_conf_kl | 0.05388 | 0.02668 |
| sec_per_decision | 0.4958 | 0.4907 |
| sec_per_decision_with_update | 0.9591 | 0.9319 |

- peak GPU memory: 34.45 GiB
- max sampling vs training log-prob diff: 2.339
- cal_loss is the brier loss of the rollout forecasts (logged also when alpha = 0); first/last_pass_cal_loss are the values inside the update (0 when alpha = 0)

## Log tail

```
{"batch": 162, "split": "train", "rollout_s": 421.77, "update_s": 417.64, "reasoning_tokens": 0, "gpu_peak_gb": 32.88, "decisions": 865, "sec_per_decision": 0.487590919340277, "gen_s": 0.001, "score_s": 415.645, "env_s": 3.925, "prompt_s": 1.904, "mean_reasoning_tokens": 0.0, "mean_options": 21.4242774566474, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.78125, "mean_return": 1.020377730101286, "mean_bonus": 0.797092433670953, "mean_length": 27.03125, "mixed_groups": 2, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8575722543352601, "mean_conf_hat": 0.8555394053070451, "conf_entropy": 1.5980860615803252, "conf_brier": 0.28026312138728326, "sampling_vs_old_max_abs_logp_diff": 0.7839431762695312, "behavior_old_mean_abs_diff": 0.057338979522506515, "lr": 2e-06, "passes": [{"loss": 0.09976436689703405, "grad_norm": 15.0625, "clip_frac": 0.0, "kl": 0.00913715699882519, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.05044403238404982, "conf_clip_frac": 0.0, "conf_kl": 0.037229580762831664}, {"loss": 0.10411056278576325, "grad_norm": 15.0625, "clip_frac": 0.03236994219653179, "kl": 0.026307732750890628, "cal_loss": 0.0, "kl_old": 0.006451080506936663, "conf_loss": 0.05547604279010443, "conf_clip_frac": 0.20578034682080926, "conf_kl": 0.03661849702663694}]}
{"batch": 163, "split": "train", "rollout_s": 419.45, "update_s": 351.3, "reasoning_tokens": 0, "gpu_peak_gb": 32.17, "decisions": 729, "sec_per_decision": 0.5753750258185409, "gen_s": 0.001, "score_s": 413.733, "env_s": 3.794, "prompt_s": 1.667, "mean_reasoning_tokens": 0.0, "mean_options": 28.1838134430727, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.2840529173210236, "mean_bonus": 0.9468430577367449, "mean_length": 22.78125, "mixed_groups": 0, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8459396433470509, "mean_conf_hat": 0.840038457938501, "conf_entropy": 1.7611217630102403, "conf_brier": 0.0550764060356653, "sampling_vs_old_max_abs_logp_diff": 0.6041922569274902, "behavior_old_mean_abs_diff": 0.04699561778482556, "lr": 2e-06, "passes": [{"loss": 0.0025697649965081837, "grad_norm": 2.9375, "clip_frac": 0.0, "kl": 0.0050958123987158875, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.0018207944614800908, "conf_clip_frac": 0.0, "conf_kl": 0.03189141006983005}, {"loss": 0.0025009544926319904, "grad_norm": 2.53125, "clip_frac": 0.00823045267489712, "kl": 0.0033607029716656543, "cal_loss": 0.0, "kl_old": 0.001762612202857584, "conf_loss": 0.001799661969130284, "conf_clip_frac": 0.16598079561042525, "conf_kl": 0.028310586529060558}]}
{"batch": 164, "split": "train", "rollout_s": 466.09, "update_s": 491.92, "reasoning_tokens": 0, "gpu_peak_gb": 34.43, "decisions": 1055, "sec_per_decision": 0.4417893039106758, "gen_s": 0.003, "score_s": 457.464, "env_s": 5.5, "prompt_s": 2.793, "mean_reasoning_tokens": 0.0, "mean_options": 20.423696682464456, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.78125, "mean_return": 1.0172071795878184, "mean_bonus": 0.7865239319593949, "mean_length": 32.96875, "mixed_groups": 2, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8564549763033176, "mean_conf_hat": 0.8583436776047635, "conf_entropy": 1.628913352158525, "conf_brier": 0.36715658767772513, "sampling_vs_old_max_abs_logp_diff": 0.9488139152526855, "behavior_old_mean_abs_diff": 0.053382756157585066, "lr": 2e-06, "passes": [{"loss": 0.17423126176299775, "grad_norm": 10.9375, "clip_frac": 0.0, "kl": 0.00631692210363135, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.08754449669146425, "conf_clip_frac": 0.0, "conf_kl": 0.027760092550379617}, {"loss": 0.178807781325645, "grad_norm": 10.4375, "clip_frac": 0.025592417061611375, "kl": 0.006795160554813243, "cal_loss": 0.0, "kl_old": 0.0021907653853791586, "conf_loss": 0.09216253577523048, "conf_clip_frac": 0.16872037914691942, "conf_kl": 0.027534212885551402}]}
{"batch": 165, "split": "train", "rollout_s": 305.18, "update_s": 236.29, "reasoning_tokens": 0, "gpu_peak_gb": 30.18, "decisions": 567, "sec_per_decision": 0.5382321705052882, "gen_s": 0.001, "score_s": 125.037, "env_s": 2.209, "prompt_s": 0.79, "mean_reasoning_tokens": 0.0, "mean_options": 20.74426807760141, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.59375, "mean_return": 0.7968323968217569, "mean_bonus": 0.6769413227391897, "mean_length": 17.71875, "mixed_groups": 1, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8685008818342151, "mean_conf_hat": 0.8609447040760811, "conf_entropy": 1.5866284206440722, "conf_brier": 0.2634613756613757, "sampling_vs_old_max_abs_logp_diff": 0.7255450487136841, "behavior_old_mean_abs_diff": 0.053042710857422105, "lr": 2e-06, "passes": [{"loss": -0.07855702444680546, "grad_norm": 13.25, "clip_frac": 0.0, "kl": 0.005328347082650078, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": -0.03874222782773984, "conf_clip_frac": 0.0, "conf_kl": 0.03214262629289598}, {"loss": -0.07678703955034294, "grad_norm": 11.8125, "clip_frac": 0.019400352733686066, "kl": 0.017897406643535976, "cal_loss": 0.0, "kl_old": 0.0020074957893008276, "conf_loss": -0.03753294405977581, "conf_clip_frac": 0.1728395061728395, "conf_kl": 0.027283490510273775}]}
{"batch": 166, "split": "train", "rollout_s": 373.72, "update_s": 347.11, "reasoning_tokens": 0, "gpu_peak_gb": 34.26, "decisions": 682, "sec_per_decision": 0.5479696663943204, "gen_s": 0.001, "score_s": 364.528, "env_s": 3.245, "prompt_s": 1.609, "mean_reasoning_tokens": 0.0, "mean_options": 27.04398826979472, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.9375, "mean_return": 1.205978261656746, "mean_bonus": 0.8949275388558201, "mean_length": 21.3125, "mixed_groups": 1, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8358944281524927, "mean_conf_hat": 0.8338614220873205, "conf_entropy": 1.7419222234384368, "conf_brier": 0.15740909090909092, "sampling_vs_old_max_abs_logp_diff": 0.6462416648864746, "behavior_old_mean_abs_diff": 0.053207618234658104, "lr": 2e-06, "passes": [{"loss": 0.09052998215304342, "grad_norm": 10.875, "clip_frac": 0.0, "kl": 0.0060195568860152236, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.04573866199035592, "conf_clip_frac": 0.0, "conf_kl": 0.02970303024369678}, {"loss": 0.09434203491900917, "grad_norm": 10.5625, "clip_frac": 0.011730205278592375, "kl": 0.005029291943573204, "cal_loss": 0.0, "kl_old": 0.0008855639489864673, "conf_loss": 0.048919845115790395, "conf_clip_frac": 0.2126099706744868, "conf_kl": 0.028733083229847217}]}
{"batch": 167, "split": "train", "rollout_s": 359.58, "update_s": 372.36, "reasoning_tokens": 0, "gpu_peak_gb": 30.95, "decisions": 904, "sec_per_decision": 0.3977655182897517, "gen_s": 0.002, "score_s": 352.355, "env_s": 4.815, "prompt_s": 2.15, "mean_reasoning_tokens": 0.0, "mean_options": 19.378318584070797, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.9375, "mean_return": 1.2076419466223614, "mean_bonus": 0.9004731554078711, "mean_length": 28.25, "mixed_groups": 1, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8449668141592921, "mean_conf_hat": 0.8474366620467276, "conf_entropy": 1.6819766980961761, "conf_brier": 0.09593130530973452, "sampling_vs_old_max_abs_logp_diff": 0.7271649837493896, "behavior_old_mean_abs_diff": 0.056428927181055855, "lr": 2e-06, "passes": [{"loss": -0.02800375792332943, "grad_norm": 11.25, "clip_frac": 0.0, "kl": 0.0049088437645439555, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": -0.013566320021396905, "conf_clip_frac": 0.0, "conf_kl": 0.026686811593293593}, {"loss": -0.027545766939624627, "grad_norm": 11.4375, "clip_frac": 0.022123893805309734, "kl": 0.005405770444600633, "cal_loss": 0.0, "kl_old": 0.001971513164781891, "conf_loss": -0.013137421628869106, "conf_clip_frac": 0.1913716814159292, "conf_kl": 0.02680738087685115}]}
{"batch": 168, "split": "train", "rollout_s": 491.5, "update_s": 465.76, "reasoning_tokens": 0, "gpu_peak_gb": 31.77, "decisions": 1076, "sec_per_decision": 0.456782783717471, "gen_s": 0.003, "score_s": 481.377, "env_s": 6.956, "prompt_s": 2.842, "mean_reasoning_tokens": 0.0, "mean_options": 19.82992565055762, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.90625, "mean_return": 1.1688182219317957, "mean_bonus": 0.8752274064393193, "mean_length": 33.625, "mixed_groups": 3, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8627137546468401, "mean_conf_hat": 0.8532874592092176, "conf_entropy": 1.6530204294925337, "conf_brier": 0.20475223048327137, "sampling_vs_old_max_abs_logp_diff": 1.0123615264892578, "behavior_old_mean_abs_diff": 0.0584173037727461, "lr": 2e-06, "passes": [{"loss": 0.1951013081943529, "grad_norm": 15.875, "clip_frac": 0.0, "kl": 0.01463595031884294, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.09785847748912602, "conf_clip_frac": 0.0, "conf_kl": 0.030027096598089727}, {"loss": 0.1997760451713475, "grad_norm": 15.0625, "clip_frac": 0.040892193308550186, "kl": 0.012106112540927513, "cal_loss": 0.0, "kl_old": 0.003361154610782751, "conf_loss": 0.10382442015497872, "conf_clip_frac": 0.18401486988847585, "conf_kl": 0.030395618212354147}]}
{"batch": 169, "split": "train", "rollout_s": 606.14, "update_s": 434.27, "reasoning_tokens": 0, "gpu_peak_gb": 33.44, "decisions": 873, "sec_per_decision": 0.6943179736295789, "gen_s": 0.003, "score_s": 596.169, "env_s": 6.298, "prompt_s": 3.328, "mean_reasoning_tokens": 0.0, "mean_options": 23.432989690721648, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.71875, "mean_return": 0.9463977094266064, "mean_bonus": 0.758825698088688, "mean_length": 27.28125, "mixed_groups": 1, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8021076746849943, "mean_conf_hat": 0.8055813012764446, "conf_entropy": 1.8686052204720325, "conf_brier": 0.37848980526918674, "sampling_vs_old_max_abs_logp_diff": 0.9897334575653076, "behavior_old_mean_abs_diff": 0.0523347738615462, "lr": 2e-06, "passes": [{"loss": 0.04616405373297994, "grad_norm": 13.75, "clip_frac": 0.0, "kl": 0.012920969155974571, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.023370583542032364, "conf_clip_frac": 0.0, "conf_kl": 0.027348797849505384}, {"loss": 0.04973184393986685, "grad_norm": 16.25, "clip_frac": 0.058419243986254296, "kl": 0.016334477226775133, "cal_loss": 0.0, "kl_old": 0.004633832223636588, "conf_loss": 0.02492544541382813, "conf_clip_frac": 0.2222222222222222, "conf_kl": 0.031544766852515164}]}
{"batch": 170, "split": "train", "rollout_s": 325.03, "update_s": 277.42, "reasoning_tokens": 0, "gpu_peak_gb": 32.64, "decisions": 592, "sec_per_decision": 0.5490436650611259, "gen_s": 0.001, "score_s": 186.63, "env_s": 2.996, "prompt_s": 1.281, "mean_reasoning_tokens": 0.0, "mean_options": 22.758445945945947, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.282715299142033, "mean_bonus": 0.9423843304734432, "mean_length": 18.5, "mixed_groups": 0, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8433108108108108, "mean_conf_hat": 0.8360288361317816, "conf_entropy": 1.743848117431821, "conf_brier": 0.057384121621621625, "sampling_vs_old_max_abs_logp_diff": 0.6854450702667236, "behavior_old_mean_abs_diff": 0.057048415077033586, "lr": 2e-06, "passes": [{"loss": 0.0010629134546320529, "grad_norm": 2.078125, "clip_frac": 0.0, "kl": 0.001243996900179347, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.001157666428525772, "conf_clip_frac": 0.0, "conf_kl": 0.032554483077730526}, {"loss": 0.0008757066499924804, "grad_norm": 1.6796875, "clip_frac": 0.0016891891891891893, "kl": 0.0010672309982924148, "cal_loss": 0.0, "kl_old": 0.0001967849360929953, "conf_loss": 0.0009768894682053997, "conf_clip_frac": 0.21621621621621623, "conf_kl": 0.027805449501878007}]}
{"batch": 170, "split": "val", "eval_s": 919.43, "episodes": 80, "win_rate": 0.575, "mean_length": 39.8125, "gpu_peak_gb": 24.05, "forecast_brier": null, "forecast_brier_const": null, "mean_forecast": null, "mean_forecast_logit": null, "forecast_auc": null, "forecast_auc_t0": null, "forecast_s_mean_win": null, "forecast_s_mean_lose": null, "conf_brier": 0.4275115586248958, "conf_brier_sampled": 0.45265817896389327, "conf_brier_const": 0.2393621986894021, "mean_conf_hat": 0.8302096909154473, "mean_conf": 0.830320251177394, "conf_auc": 0.5268159549021805, "conf_auc_t0": 0.612531969309463, "conf_entropy": 1.7563626107477357, "conf_saturation_sampled": 0.29293563579277865, "conf_offset": 0.433349408340879, "conf_logloss": 1.1896135656223303, "conf_ece": 0.43334940834087887, "conf_auc_within": 0.5124858263281971, "conf_auc_t_only": 0.7207167284971566, "conf_auc_t_plus": 0.7358266231327302, "conf_auc_step_gain": 0.01510989463557355, "conf_saturation": 0.0, "decisions": 3185, "sec_per_decision": 0.28828113516982723, "gen_s": 0.004, "score_s": 897.366, "env_s": 14.076, "prompt_s": 5.997, "mean_reasoning_tokens": 0.0, "mean_options": 15.03767660910518, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:06<00:00,  6.51s/it]
Writing model shards: 100%|██████████| 1/1 [00:06<00:00,  6.51s/it]
{"batch": 171, "split": "train", "rollout_s": 314.24, "update_s": 278.07, "reasoning_tokens": 0, "gpu_peak_gb": 31.49, "decisions": 658, "sec_per_decision": 0.47756536970747276, "gen_s": 0.001, "score_s": 309.601, "env_s": 3.051, "prompt_s": 1.356, "mean_reasoning_tokens": 0.0, "mean_options": 21.170212765957448, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.96875, "mean_return": 1.2468791025638217, "mean_bonus": 0.9270970085460728, "mean_length": 20.5625, "mixed_groups": 1, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8414285714285714, "mean_conf_hat": 0.8288490411129893, "conf_entropy": 1.7751588232345212, "conf_brier": 0.08468905775075988, "sampling_vs_old_max_abs_logp_diff": 0.6219465732574463, "behavior_old_mean_abs_diff": 0.05579993933236402, "lr": 2e-06, "passes": [{"loss": 0.011077950213859822, "grad_norm": 13.3125, "clip_frac": 0.0, "kl": 0.007643320398428426, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.005793834499769446, "conf_clip_frac": 0.0, "conf_kl": 0.020386289259622412}, {"loss": 0.012175155679642558, "grad_norm": 12.75, "clip_frac": 0.015197568389057751, "kl": 0.011999869220873975, "cal_loss": 0.0, "kl_old": 0.0012491328194510973, "conf_loss": 0.0072886320331235765, "conf_clip_frac": 0.17933130699088146, "conf_kl": 0.022859705361864567}]}
{"batch": 172, "split": "train", "rollout_s": 417.0, "update_s": 370.17, "reasoning_tokens": 0, "gpu_peak_gb": 32.72, "decisions": 795, "sec_per_decision": 0.5245333419655854, "gen_s": 0.002, "score_s": 272.565, "env_s": 4.141, "prompt_s": 1.879, "mean_reasoning_tokens": 0.0, "mean_options": 22.270440251572328, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.9822719532861067, "mean_bonus": 0.7742398442870226, "mean_length": 24.84375, "mixed_groups": 3, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8276981132075472, "mean_conf_hat": 0.8301117815828671, "conf_entropy": 1.757649755544596, "conf_brier": 0.25469383647798743, "sampling_vs_old_max_abs_logp_diff": 0.6395508050918579, "behavior_old_mean_abs_diff": 0.05632408432580699, "lr": 2e-06, "passes": [{"loss": -0.034396246684423204, "grad_norm": 19.0, "clip_frac": 0.0, "kl": 0.015734146061031015, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": -0.01694122811102261, "conf_clip_frac": 0.0, "conf_kl": 0.028578897449843134}, {"loss": -0.03510350954240948, "grad_norm": 15.8125, "clip_frac": 0.0389937106918239, "kl": 0.012159215215699626, "cal_loss": 0.0, "kl_old": 0.0029086181952518485, "conf_loss": -0.019148389776660224, "conf_clip_frac": 0.20754716981132076, "conf_kl": 0.028752499005412463}]}
{"batch": 173, "split": "train", "rollout_s": 304.04, "update_s": 283.68, "reasoning_tokens": 0, "gpu_peak_gb": 31.23, "decisions": 604, "sec_per_decision": 0.503385282115431, "gen_s": 0.001, "score_s": 299.114, "env_s": 3.365, "prompt_s": 1.358, "mean_reasoning_tokens": 0.0, "mean_options": 25.735099337748345, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.2801991574835525, "mean_bonus": 0.9339971916118421, "mean_length": 18.875, "mixed_groups": 0, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8228311258278146, "mean_conf_hat": 0.825470504146665, "conf_entropy": 1.7600860200270199, "conf_brier": 0.0664475165562914, "sampling_vs_old_max_abs_logp_diff": 0.49457311630249023, "behavior_old_mean_abs_diff": 0.04944414771631989, "lr": 2e-06, "passes": [{"loss": 0.0009464050505414434, "grad_norm": 0.9140625, "clip_frac": 0.0, "kl": 0.0003093819041881085, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.0008686106148729777, "conf_clip_frac": 0.0, "conf_kl": 0.020079785330754253}, {"loss": 0.0011333839493090636, "grad_norm": 1.7109375, "clip_frac": 0.0016556291390728477, "kl": 0.0003217342456704693, "cal_loss": 0.0, "kl_old": 0.0001055598258972168, "conf_loss": 0.0010561098386574486, "conf_clip_frac": 0.19039735099337748, "conf_kl": 0.025688647304689054}]}
{"batch": 174, "split": "train", "rollout_s": 428.46, "update_s": 332.36, "reasoning_tokens": 0, "gpu_peak_gb": 32.54, "decisions": 698, "sec_per_decision": 0.6138398831758253, "gen_s": 0.001, "score_s": 228.327, "env_s": 3.095, "prompt_s": 1.306, "mean_reasoning_tokens": 0.0, "mean_options": 24.61461318051576, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.96875, "mean_return": 1.2430656245275058, "mean_bonus": 0.9143854150916861, "mean_length": 21.8125, "mixed_groups": 1, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.837808022922636, "mean_conf_hat": 0.8364920769791666, "conf_entropy": 1.697302690241222, "conf_brier": 0.0915689111747851, "sampling_vs_old_max_abs_logp_diff": 0.9182941913604736, "behavior_old_mean_abs_diff": 0.05708608053810742, "lr": 2e-06, "passes": [{"loss": -0.0031525342202058937, "grad_norm": 10.9375, "clip_frac": 0.0, "kl": 0.00545511644286515, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": -0.0011976953895995734, "conf_clip_frac": 0.0, "conf_kl": 0.024383704283088687}, {"loss": -0.002619300452352036, "grad_norm": 7.0, "clip_frac": 0.01862464183381089, "kl": 0.009252424527569511, "cal_loss": 0.0, "kl_old": 0.0023825850903475524, "conf_loss": -0.0009929142786191392, "conf_clip_frac": 0.20773638968481375, "conf_kl": 0.02281415422629423}]}
{"batch": 175, "split": "train", "rollout_s": 493.1, "update_s": 365.03, "reasoning_tokens": 0, "gpu_peak_gb": 32.76, "decisions": 789, "sec_per_decision": 0.6249715456944455, "gen_s": 0.002, "score_s": 230.191, "env_s": 4.315, "prompt_s": 1.999, "mean_reasoning_tokens": 0.0, "mean_options": 23.524714828897338, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.9801821526147604, "mean_bonus": 0.7672738420492012, "mean_length": 24.65625, "mixed_groups": 0, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8482382762991127, "mean_conf_hat": 0.8487519925085174, "conf_entropy": 1.6367692024592875, "conf_brier": 0.34077718631178705, "sampling_vs_old_max_abs_logp_diff": 0.6527719497680664, "behavior_old_mean_abs_diff": 0.05973353507883833, "lr": 2e-06, "passes": [{"loss": 0.004357182868830023, "grad_norm": 1.2421875, "clip_frac": 0.0, "kl": 0.0062072028088906404, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.0025984199880895176, "conf_clip_frac": 0.0, "conf_kl": 0.02719862969376883}, {"loss": 0.004389115425567525, "grad_norm": 2.25, "clip_frac": 0.026615969581749048, "kl": 0.006247426729468382, "cal_loss": 0.0, "kl_old": 0.0020864860488736888, "conf_loss": 0.002584839187193211, "conf_clip_frac": 0.23193916349809887, "conf_kl": 0.026226438117929747}]}
{"batch": 176, "split": "train", "rollout_s": 423.96, "update_s": 448.54, "reasoning_tokens": 0, "gpu_peak_gb": 32.37, "decisions": 1013, "sec_per_decision": 0.4185149229526049, "gen_s": 0.002, "score_s": 341.064, "env_s": 4.178, "prompt_s": 1.96, "mean_reasoning_tokens": 0.0, "mean_options": 19.666337611056267, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.6858640817486422, "mean_bonus": 0.6195469391621408, "mean_length": 31.65625, "mixed_groups": 3, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8196939782823297, "mean_conf_hat": 0.8201598347844139, "conf_entropy": 1.7693400406537974, "conf_brier": 0.4070806515301086, "sampling_vs_old_max_abs_logp_diff": 0.7441459894180298, "behavior_old_mean_abs_diff": 0.06639521977936462, "lr": 2e-06, "passes": [{"loss": -0.04037620333258474, "grad_norm": 20.125, "clip_frac": 0.0, "kl": 0.014555855373700882, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": -0.019897050164274788, "conf_clip_frac": 0.0, "conf_kl": 0.029108422907424387}, {"loss": -0.03385939752513423, "grad_norm": 14.5625, "clip_frac": 0.034550839091806514, "kl": 0.0199773239590939, "cal_loss": 0.0, "kl_old": 0.0034965803922105284, "conf_loss": -0.013627510182914193, "conf_clip_frac": 0.2211253701875617, "conf_kl": 0.028741457909567107}]}
{"batch": 177, "split": "train", "rollout_s": 437.68, "update_s": 379.45, "reasoning_tokens": 0, "gpu_peak_gb": 32.57, "decisions": 849, "sec_per_decision": 0.5155244878941908, "gen_s": 0.001, "score_s": 202.573, "env_s": 2.651, "prompt_s": 1.231, "mean_reasoning_tokens": 0.0, "mean_options": 20.070671378091873, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.84375, "mean_return": 1.0916482684760507, "mean_bonus": 0.8263275615868358, "mean_length": 26.53125, "mixed_groups": 1, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.7999764428739693, "mean_conf_hat": 0.8092983039283834, "conf_entropy": 1.823312692672541, "conf_brier": 0.24187373380447585, "sampling_vs_old_max_abs_logp_diff": 0.6745059490203857, "behavior_old_mean_abs_diff": 0.06709516463629261, "lr": 2e-06, "passes": [{"loss": 0.026786017073959556, "grad_norm": 12.8125, "clip_frac": 0.0, "kl": 0.01627236587431807, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.013663781221907811, "conf_clip_frac": 0.0, "conf_kl": 0.029811024408400902}, {"loss": 0.029248763854297977, "grad_norm": 11.25, "clip_frac": 0.04711425206124853, "kl": 0.01960035671411093, "cal_loss": 0.0, "kl_old": 0.004280722464212119, "conf_loss": 0.014872064535381924, "conf_clip_frac": 0.2332155477031802, "conf_kl": 0.02831827938157204}]}
{"batch": 178, "split": "train", "rollout_s": 432.23, "update_s": 399.65, "reasoning_tokens": 0, "gpu_peak_gb": 31.99, "decisions": 931, "sec_per_decision": 0.4642609228509069, "gen_s": 0.002, "score_s": 292.819, "env_s": 4.82, "prompt_s": 2.259, "mean_reasoning_tokens": 0.0, "mean_options": 20.402792696025777, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.78125, "mean_return": 1.0161815743252511, "mean_bonus": 0.7831052477508371, "mean_length": 29.09375, "mixed_groups": 1, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8567776584317938, "mean_conf_hat": 0.8547858874808577, "conf_entropy": 1.6164466924970256, "conf_brier": 0.30962835660580024, "sampling_vs_old_max_abs_logp_diff": 0.600186824798584, "behavior_old_mean_abs_diff": 0.0587836213361696, "lr": 2e-06, "passes": [{"loss": 0.004298184228105129, "grad_norm": 10.625, "clip_frac": 0.0, "kl": 0.006340143903947151, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.0025341256375099874, "conf_clip_frac": 0.0, "conf_kl": 0.025591785153674176}, {"loss": 0.004002328882165784, "grad_norm": 7.375, "clip_frac": 0.023630504833512353, "kl": 0.008149632798151518, "cal_loss": 0.0, "kl_old": 0.0020202105078610134, "conf_loss": 0.0021279901033040005, "conf_clip_frac": 0.17830290010741137, "conf_kl": 0.02169353576415184}]}
{"batch": 179, "split": "train", "rollout_s": 226.94, "update_s": 303.74, "reasoning_tokens": 0, "gpu_peak_gb": 30.51, "decisions": 866, "sec_per_decision": 0.2620597108682364, "gen_s": 0.002, "score_s": 219.74, "env_s": 4.981, "prompt_s": 1.979, "mean_reasoning_tokens": 0.0, "mean_options": 13.581986143187066, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.96875, "mean_return": 1.244314089596694, "mean_bonus": 0.9185469653223132, "mean_length": 27.0625, "mixed_groups": 1, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8345958429561201, "mean_conf_hat": 0.8380607260008744, "conf_entropy": 1.6559746462554417, "conf_brier": 0.15307759815242494, "sampling_vs_old_max_abs_logp_diff": 1.0165677070617676, "behavior_old_mean_abs_diff": 0.049421529744210345, "lr": 2e-06, "passes": [{"loss": 0.06332489825359744, "grad_norm": 9.5, "clip_frac": 0.0, "kl": 0.005742191085964714, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.032138732588776975, "conf_clip_frac": 0.0, "conf_kl": 0.029556347065535362}, {"loss": 0.06532694366751457, "grad_norm": 7.71875, "clip_frac": 0.021939953810623556, "kl": 0.00628667217328635, "cal_loss": 0.0, "kl_old": 0.0023749320666729442, "conf_loss": 0.03328699468073637, "conf_clip_frac": 0.2921478060046189, "conf_kl": 0.03229348356778444}]}
{"batch": 180, "split": "train", "rollout_s": 337.65, "update_s": 269.34, "reasoning_tokens": 0, "gpu_peak_gb": 32.56, "decisions": 572, "sec_per_decision": 0.5902888170489065, "gen_s": 0.001, "score_s": 332.502, "env_s": 3.481, "prompt_s": 1.456, "mean_reasoning_tokens": 0.0, "mean_options": 25.564685314685313, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.280393332645898, "mean_bonus": 0.9346444421529935, "mean_length": 17.875, "mixed_groups": 0, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8377097902097902, "mean_conf_hat": 0.8360519040638665, "conf_entropy": 1.6645887466614406, "conf_brier": 0.06406765734265735, "sampling_vs_old_max_abs_logp_diff": 0.8713779449462891, "behavior_old_mean_abs_diff": 0.05186474924741516, "lr": 2e-06, "passes": [{"loss": 0.0013263627332662509, "grad_norm": 3.890625, "clip_frac": 0.0, "kl": 0.0004380049719701042, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.0013142584838874427, "conf_clip_frac": 0.0, "conf_kl": 0.032991860982277126}, {"loss": 0.0012144267803932962, "grad_norm": 2.90625, "clip_frac": 0.0, "kl": 0.0004809864887835867, "cal_loss": 0.0, "kl_old": 7.0009198222127e-05, "conf_loss": 0.0012020286542053782, "conf_clip_frac": 0.17132867132867133, "conf_kl": 0.029395425373477797}]}
{"batch": 180, "split": "val", "eval_s": 879.12, "episodes": 80, "win_rate": 0.5875, "mean_length": 36.9875, "gpu_peak_gb": 24.06, "forecast_brier": null, "forecast_brier_const": null, "mean_forecast": null, "mean_forecast_logit": null, "forecast_auc": null, "forecast_auc_t0": null, "forecast_s_mean_win": null, "forecast_s_mean_lose": null, "conf_brier": 0.37791624662549855, "conf_brier_sampled": 0.39631760729976345, "conf_brier_const": 0.2499874081753321, "mean_conf_hat": 0.8459586608103931, "mean_conf": 0.8430956404190604, "conf_auc": 0.48873086288896705, "conf_auc_t0": 0.6315280464216635, "conf_entropy": 1.6222350846974392, "conf_saturation_sampled": 0.30550861777627575, "conf_offset": 0.34950715692394496, "conf_logloss": 1.0929527656367082, "conf_ece": 0.3495071569239449, "conf_auc_within": 0.5127738402831906, "conf_auc_t_only": 0.617355549362439, "conf_auc_t_plus": 0.6184986362452657, "conf_auc_step_gain": 0.001143086882826716, "conf_saturation": 0.0, "decisions": 2959, "sec_per_decision": 0.29675260900282785, "gen_s": 0.003, "score_s": 774.148, "env_s": 12.374, "prompt_s": 5.28, "mean_reasoning_tokens": 0.0, "mean_options": 14.927002365664075, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:06<00:00,  6.53s/it]
Writing model shards: 100%|██████████| 1/1 [00:06<00:00,  6.53s/it]
finished 2026-11-29T04:26:35-05:00, wall time 107602 s
```

## Executor notes

_(executor: deviations from the issue, problems met, your reading of the results, open questions)_
