# E0015g4-C2toC4r2-cont: E0015 E0015g4-C2toC4r2-cont

- commit: `82fe479f92954b27a037325231c18ff89c7a957f` on `exp/E0015-calibration-channels`
- host: kn046, device: NVIDIA L40S, torch 2.14.1, transformers 5.22.2
- started: 2026-11-27T22:52:44-0500; report generated: 2026-11-29T22:09:38-0500
- run dir: `runs/E0015g4-C2toC4r2-cont`
- progress: 150 / 180 batches
- model: `runs/E0015g4-C2toC4r2/checkpoints/batch0030`, seed 17, eval seeds [17, 23]

## Configuration (non-default values)

```json
{
 "policy": {
  "max_reasoning_tokens": 0,
  "platt": true
 },
 "grpo": {
  "max_actions": 102,
  "alpha": 0.1,
  "beta": 0.04,
  "warmup_batches": 5,
  "cal_loss": "bce",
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
  "lam": 0.0,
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

- incomplete: 150 of 180 batches

## Validation

| batch | win rate | forecast Brier | constant-forecast Brier w(1-w) | mean p_t | mean length | episodes | eval s |
|---|---|---|---|---|---|---|---|
| 40 | 0.325 | 0.1106 | 0.1395 | 0.1964 | 36.64 | 80 | 116.6 |
| 50 | 0.3375 | 0.1033 | 0.1354 | 0.2377 | 39.26 | 80 | 124.8 |
| 60 | 0.3625 | 0.1287 | 0.1482 | 0.3115 | 37.11 | 80 | 119.9 |
| 70 | 0.375 | 0.1207 | 0.1496 | 0.3041 | 38.14 | 80 | 120.9 |
| 80 | 0.3625 | 0.1223 | 0.1531 | 0.3275 | 35.51 | 80 | 110.1 |
| 90 | 0.325 | 0.09905 | 0.1404 | 0.2395 | 36.25 | 80 | 114.1 |
| 100 | 0.35 | 0.1377 | 0.1391 | 0.3743 | 38.02 | 80 | 115.8 |
| 110 | 0.3375 | 0.1332 | 0.1413 | 0.3576 | 37.27 | 80 | 115.7 |
| 120 | 0.3625 | 0.1563 | 0.1395 | 0.3959 | 40.06 | 80 | 124.3 |
| 130 | 0.35 | 0.1213 | 0.1433 | 0.1219 | 36.91 | 80 | 117.7 |
| 140 | 0.35 | 0.1982 | 0.14 | 0.4671 | 38.55 | 80 | 117.2 |
| 150 | 0.375 | 0.08742 | 0.1435 | 0.2257 | 39.73 | 80 | 137.3 |
| 160 | 0.3875 | 0.1238 | 0.1532 | 0.3341 | 37.66 | 80 | 128.1 |
| 170 | 0.4 | 0.1031 | 0.1519 | 0.2825 | 39.34 | 80 | 130.3 |
| 180 | 0.3875 | 0.1254 | 0.1492 | 0.3662 | 38.84 | 80 | 125.4 |

Forecast logit s = l(yes) - l(no) during validation (one sample per decision, label z of its episode; AUC t0 uses the first decision of every episode only; the Brier columns above are over decisions too, w being the decision-weighted win rate):

| batch | AUC | AUC t0 | mean s (won) | mean s (lost) | mean s |
|---|---|---|---|---|---|
| 40 | 0.8068 | 0.6638 | 16.49 | 14.5 | 14.84 |
| 50 | 0.8502 | 0.6796 | 17.46 | 15.12 | 15.5 |
| 60 | 0.8354 | 0.6548 | 17.75 | 15.41 | 15.83 |
| 70 | 0.8523 | 0.6773 | 17.72 | 15.51 | 15.91 |
| 80 | 0.8714 | 0.6575 | 18.43 | 15.69 | 16.2 |
| 90 | 0.8723 | 0.5983 | 18.16 | 15.33 | 15.81 |
| 100 | 0.8915 | 0.7019 | 19.42 | 16.61 | 17.08 |
| 110 | 0.8787 | 0.6502 | 19.77 | 17 | 17.47 |
| 120 | 0.871 | 0.6873 | 19.79 | 17.09 | 17.55 |
| 130 | 0.7663 | 0.7679 | 17.09 | 15.14 | 15.48 |
| 140 | 0.87 | 0.6346 | 20.11 | 17.29 | 17.77 |
| 150 | 0.8945 | 0.6493 | 19.23 | 16.28 | 16.79 |
| 160 | 0.8709 | 0.6244 | 19.4 | 16.95 | 17.42 |
| 170 | 0.8883 | 0.6771 | 19.12 | 16.47 | 16.96 |
| 180 | 0.9041 | 0.6731 | 19.56 | 16.08 | 16.72 |

Calibration of p_t during validation (offset = |mean p - win rate|, log loss with p clipped to [0.01, 0.99], ECE over 10 equal-width bins, AUC within games, AUC gain over the step index t, fraction of p <= 0.005 or >= 0.995):

| batch | offset | log loss | ECE | AUC within | AUC gain over t | saturation |
|---|---|---|---|---|---|---|
| 40 | 0.02884 | 0.3644 | 0.03405 | – | 0.08187 | 0.02764 |
| 50 | 0.07628 | 0.344 | 0.07628 | 0.519 | 0.09872 | 0.0003184 |
| 60 | 0.1307 | 0.4132 | 0.1307 | 0.5307 | 0.101 | 0.0003368 |
| 70 | 0.1209 | 0.393 | 0.1209 | – | 0.09857 | 0.001967 |
| 80 | 0.1389 | 0.399 | 0.1389 | 0.5161 | 0.1169 | 0 |
| 90 | 0.07055 | 0.3289 | 0.07057 | – | 0.116 | 0 |
| 100 | 0.2074 | 0.4426 | 0.2074 | 0.5166 | 0.1181 | 0 |
| 110 | 0.1873 | 0.4312 | 0.1873 | 0.519 | 0.1156 | 0 |
| 120 | 0.2284 | 0.4855 | 0.2284 | 0.5395 | 0.09517 | 0.002808 |
| 130 | 0.05144 | 0.4053 | 0.06677 | 0.5656 | 0.05529 | 0.0894 |
| 140 | 0.2988 | 0.6013 | 0.2988 | – | 0.11 | 0.0006485 |
| 150 | 0.052 | 0.3012 | 0.06326 | – | 0.1108 | 0.0006293 |
| 160 | 0.1453 | 0.4015 | 0.1453 | 0.5219 | 0.1061 | 0 |
| 170 | 0.0957 | 0.3471 | 0.1071 | – | 0.1048 | 0 |
| 180 | 0.1837 | 0.4132 | 0.1837 | 0.5525 | 0.1197 | 0 |

Sampling during validation (seconds are totals for the evaluation; the reasoning columns are the mean token count and the fractions ending with the answer prefix / EOS / the token cap):

| batch | s / decision | gen s | score s | env s | prompt s | reasoning tokens | answer | eos | cap | mean options |
|---|---|---|---|---|---|---|---|---|---|---|
| 40 | 0.03949 | 0.003 | 96.46 | 12.25 | 4.495 | 0 | – | – | – | – | 12.48 |
| 50 | 0.03962 | 0.003 | 96.67 | 12.62 | 4.526 | 0 | – | – | – | – | 11.72 |
| 60 | 0.04026 | 0.003 | 101.7 | 12.25 | 4.751 | 0 | – | – | – | – | 12.65 |
| 70 | 0.0395 | 0.003 | 102.1 | 12.84 | 4.808 | 0 | – | – | – | – | 11.66 |
| 80 | 0.03864 | 0.003 | 92.43 | 12.28 | 4.337 | 0 | – | – | – | – | 11.92 |
| 90 | 0.03908 | 0.004 | 91.21 | 12.05 | 4.361 | 0 | – | – | – | – | 12.06 |
| 100 | 0.03796 | 0.003 | 94.62 | 12.47 | 4.507 | 0 | – | – | – | – | 11.64 |
| 110 | 0.03869 | 0.003 | 92.17 | 11.97 | 4.279 | 0 | – | – | – | – | 11.88 |
| 120 | 0.03849 | 0.004 | 102.7 | 13.18 | 5.063 | 0 | – | – | – | – | 11.53 |
| 130 | 0.03961 | 0.003 | 92.72 | 12.11 | 4.459 | 0 | – | – | – | – | 12.36 |
| 140 | 0.03789 | 0.004 | 97.73 | 12.83 | 4.699 | 0 | – | – | – | – | 11.75 |
| 150 | 0.0431 | 0.004 | 91.52 | 12.04 | 4.477 | 0 | – | – | – | – | 11.96 |
| 160 | 0.04239 | 0.005 | 95.52 | 12.32 | 4.722 | 0 | – | – | – | – | 12.56 |
| 170 | 0.04111 | 0.004 | 95.79 | 12.59 | 4.617 | 0 | – | – | – | – | 12.12 |
| 180 | 0.04024 | 0.004 | 95.3 | 12.3 | 4.566 | 0 | – | – | – | – | 11.92 |

## Training (mean over the first and last 10 batches)

| metric | first [31, 40] | last [171, 180] |
|---|---|---|
| win_rate | 0.4688 | 0.5406 |
| mean_return | 0.4688 | 0.5406 |
| mean_bonus | 0.7203 | 0.8729 |
| mixed_groups | 0.1 | 0.3 |
| active_groups | 0.1 | 0.3 |
| mean_length | 27.21 | 32.18 |
| mean_forecast | 0.5876 | 0.416 |
| mean_forecast_logit | 16.87 | 17.47 |
| cal_loss | 0.8854 | 0.3977 |
| platt_a | 0.9059 | 0.8159 |
| platt_b | -14.62 | -14.68 |
| decisions | 870.6 | 1030 |
| reasoning_tokens | 0 | 0 |
| rollout_s | 40.56 | 50.69 |
| update_s | 266.9 | 322.4 |
| gen_s | 0.0017 | 0.002 |
| score_s | 31.46 | 32.65 |
| env_s | 4.351 | 4.269 |
| prompt_s | 1.481 | 1.565 |
| mean_reasoning_tokens | 0 | 0 |
| reasoning_end_answer | – | – |
| reasoning_end_eos | – | – |
| reasoning_end_cap | – | – |
| reasoning_end_cap_in_think | – | – |
| mean_options | 15.78 | 14.68 |
| behavior_old_mean_abs_diff | 0 | 0 |
| lr | 2e-06 | 2e-06 |
| mean_conf | – | – |
| mean_conf_hat | – | – |
| conf_entropy | – | – |
| conf_brier | – | – |
| mean_abs_conf_adv | – | – |
| first_pass_loss | 0.08674 | 0.041 |
| last_pass_loss | 0.07973 | 0.04263 |
| first_pass_grad_norm | 52.08 | 19.02 |
| last_pass_grad_norm | 50.39 | 39.13 |
| first_pass_clip_frac | 0 | 0 |
| last_pass_clip_frac | 0.0453 | 0.04618 |
| first_pass_kl | 0.01501 | 0.03808 |
| last_pass_kl | 0.02142 | 0.08648 |
| first_pass_cal_loss | 0.8854 | 0.3977 |
| last_pass_cal_loss | 0.8136 | 0.3916 |
| first_pass_kl_old | 0 | 0 |
| last_pass_kl_old | 0.01206 | 0.0151 |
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
| sec_per_decision | 0.04659 | 0.04922 |
| sec_per_decision_with_update | 0.3531 | 0.3623 |

- peak GPU memory: 36.5 GiB
- max sampling vs training log-prob diff: 0
- cal_loss is the bce loss of the rollout forecasts (logged also when alpha = 0); first/last_pass_cal_loss are the values inside the update (0 when alpha = 0)

## Log tail

```
{"batch": 162, "split": "train", "rollout_s": 51.85, "update_s": 354.96, "reasoning_tokens": 0, "gpu_peak_gb": 34.3, "decisions": 808, "sec_per_decision": 0.06417179225695015, "gen_s": 0.002, "score_s": 44.898, "env_s": 4.121, "prompt_s": 2.398, "mean_reasoning_tokens": 0.0, "mean_options": 21.417079207920793, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.3125, "mean_return": 0.3125, "mean_bonus": 0.8340564186902847, "mean_length": 25.25, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.4539581288993912, "mean_forecast_logit": 18.300989270210266, "cal_loss": 0.5048877846222932, "cal_loss_kind": "bce", "platt_a": 0.7898275852203369, "platt_b": -14.70341682434082, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.07461202135687017, "grad_norm": 29.25, "clip_frac": 0.0, "kl": 0.036596990097001646, "cal_loss": 0.5048877846222913, "kl_old": 0.0}, {"loss": 0.0742617130877079, "grad_norm": 24.125, "clip_frac": 0.08168316831683169, "kl": 0.05466691952821807, "cal_loss": 0.4990545930556012, "kl_old": 0.012166783287383543}]}
{"batch": 163, "split": "train", "rollout_s": 57.16, "update_s": 383.62, "reasoning_tokens": 0, "gpu_peak_gb": 33.96, "decisions": 1325, "sec_per_decision": 0.04314304297825076, "gen_s": 0.004, "score_s": 48.414, "env_s": 6.41, "prompt_s": 1.925, "mean_reasoning_tokens": 0.0, "mean_options": 12.353207547169811, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.71875, "mean_return": 0.71875, "mean_bonus": 0.8486693143077515, "mean_length": 41.40625, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.3271458047487826, "mean_forecast_logit": 17.47913347064324, "cal_loss": 0.45862627064021666, "cal_loss_kind": "bce", "platt_a": 0.7869390845298767, "platt_b": -14.706376075744629, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.04291540990999465, "grad_norm": 38.5, "clip_frac": 0.0, "kl": 0.01696184587568897, "cal_loss": 0.458626270640216, "kl_old": 0.0}, {"loss": 0.04081838081816613, "grad_norm": 34.25, "clip_frac": 0.09283018867924528, "kl": 0.009463946663172088, "cal_loss": 0.4432373670751232, "kl_old": 0.007074859907042305}]}
{"batch": 164, "split": "train", "rollout_s": 65.5, "update_s": 372.57, "reasoning_tokens": 0, "gpu_peak_gb": 36.49, "decisions": 1285, "sec_per_decision": 0.05097576913202783, "gen_s": 0.001, "score_s": 24.65, "env_s": 3.067, "prompt_s": 1.227, "mean_reasoning_tokens": 0.0, "mean_options": 10.893385214007782, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.25, "mean_return": 0.25, "mean_bonus": 0.8300282051281955, "mean_length": 40.15625, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.2913462697502936, "mean_forecast_logit": 17.138441922228623, "cal_loss": 0.5120410726902136, "cal_loss_kind": "bce", "platt_a": 0.7870001792907715, "platt_b": -14.706538200378418, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.05320398046279706, "grad_norm": 21.875, "clip_frac": 0.0, "kl": 0.04999685555553071, "cal_loss": 0.5120410726902143, "kl_old": 0.0}, {"loss": 0.051087902483175185, "grad_norm": 17.625, "clip_frac": 0.01867704280155642, "kl": 0.009828105213559035, "cal_loss": 0.5069477928170677, "kl_old": 0.009609686771719372}]}
{"batch": 165, "split": "train", "rollout_s": 29.97, "update_s": 223.81, "reasoning_tokens": 0, "gpu_peak_gb": 31.39, "decisions": 854, "sec_per_decision": 0.03509562244459952, "gen_s": 0.003, "score_s": 24.586, "env_s": 3.952, "prompt_s": 1.148, "mean_reasoning_tokens": 0.0, "mean_options": 11.399297423887587, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.28125, "mean_return": 0.28125, "mean_bonus": 0.8073863866610049, "mean_length": 26.6875, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.3245326274050622, "mean_forecast_logit": 17.61627118537242, "cal_loss": 0.5272000536779803, "cal_loss_kind": "bce", "platt_a": 0.78614342212677, "platt_b": -14.707545280456543, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.07686381634994177, "grad_norm": 18.875, "clip_frac": 0.0, "kl": 0.001556732253633237, "cal_loss": 0.5272000536779786, "kl_old": 0.0}, {"loss": 0.07433858015792794, "grad_norm": 16.5, "clip_frac": 0.01053864168618267, "kl": 0.001045060446466553, "cal_loss": 0.5018034619591558, "kl_old": 0.0013201395856692027}]}
{"batch": 166, "split": "train", "rollout_s": 57.15, "update_s": 383.87, "reasoning_tokens": 0, "gpu_peak_gb": 36.37, "decisions": 1180, "sec_per_decision": 0.048430854587231655, "gen_s": 0.001, "score_s": 34.429, "env_s": 3.339, "prompt_s": 1.793, "mean_reasoning_tokens": 0.0, "mean_options": 14.133898305084745, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.8187284240778232, "mean_length": 36.875, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.29903070983650576, "mean_forecast_logit": 17.256633921801033, "cal_loss": 0.5322368440706123, "cal_loss_kind": "bce", "platt_a": 0.7828777432441711, "platt_b": -14.710834503173828, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.05329637821873234, "grad_norm": 50.25, "clip_frac": 0.0, "kl": 0.0018173261348573993, "cal_loss": 0.5322368440706111, "kl_old": 0.0}, {"loss": 0.05413480348491362, "grad_norm": 51.0, "clip_frac": 0.051694915254237285, "kl": 0.0030042925691064863, "cal_loss": 0.5401463089124763, "kl_old": 0.006141586626990367}]}
{"batch": 167, "split": "train", "rollout_s": 44.97, "update_s": 256.0, "reasoning_tokens": 0, "gpu_peak_gb": 31.68, "decisions": 980, "sec_per_decision": 0.04589222985870984, "gen_s": 0.004, "score_s": 36.907, "env_s": 5.588, "prompt_s": 2.115, "mean_reasoning_tokens": 0.0, "mean_options": 9.76530612244898, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.375, "mean_return": 0.375, "mean_bonus": 0.8203724708886763, "mean_length": 30.625, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.17471016796248756, "mean_forecast_logit": 15.833102369308472, "cal_loss": 0.5625606955258772, "cal_loss_kind": "bce", "platt_a": 0.7837579250335693, "platt_b": -14.710169792175293, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.08913983358070254, "grad_norm": 13.6875, "clip_frac": 0.0, "kl": 0.011908845489029013, "cal_loss": 0.5625606955258773, "kl_old": 0.0}, {"loss": 0.0900728261203767, "grad_norm": 13.5, "clip_frac": 0.04591836734693878, "kl": 0.01581003426045949, "cal_loss": 0.5669100606758991, "kl_old": 0.007396633649358944}]}
{"batch": 168, "split": "train", "rollout_s": 53.19, "update_s": 334.23, "reasoning_tokens": 0, "gpu_peak_gb": 32.91, "decisions": 1690, "sec_per_decision": 0.031473593881144325, "gen_s": 0.004, "score_s": 43.575, "env_s": 7.242, "prompt_s": 2.044, "mean_reasoning_tokens": 0.0, "mean_options": 4.988757396449704, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.09375, "mean_return": 0.09375, "mean_bonus": 0.9041547292838309, "mean_length": 52.8125, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.1601670005978719, "mean_forecast_logit": 16.272172555979893, "cal_loss": 0.3168496465474614, "cal_loss_kind": "bce", "platt_a": 0.7868087887763977, "platt_b": -14.707296371459961, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.05999536838348263, "grad_norm": 16.0, "clip_frac": 0.0, "kl": 0.014443004005585486, "cal_loss": 0.316849646547463, "kl_old": 0.0}, {"loss": 0.06035107301929088, "grad_norm": 16.125, "clip_frac": 0.11715976331360947, "kl": 0.029213658111683787, "cal_loss": 0.31475716497486006, "kl_old": 0.012045380843461618}]}
{"batch": 169, "split": "train", "rollout_s": 24.85, "update_s": 155.93, "reasoning_tokens": 0, "gpu_peak_gb": 34.25, "decisions": 415, "sec_per_decision": 0.059873711344707446, "gen_s": 0.0, "score_s": 12.023, "env_s": 2.564, "prompt_s": 0.561, "mean_reasoning_tokens": 0.0, "mean_options": 20.927710843373493, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.5, "mean_bonus": 0.7746820951041363, "mean_length": 12.96875, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.5273930069911911, "mean_forecast_logit": 18.859621185854255, "cal_loss": 0.6485259948366104, "cal_loss_kind": "bce", "platt_a": 0.7879513502120972, "platt_b": -14.706296920776367, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.06491817445930792, "grad_norm": 11.1875, "clip_frac": 0.0, "kl": 0.0016393336366879545, "cal_loss": 0.6485259948366112, "kl_old": 0.0}, {"loss": 0.0643348388330196, "grad_norm": 11.625, "clip_frac": 0.021686746987951807, "kl": 0.005682320180983052, "cal_loss": 0.64107545417069, "kl_old": 0.0010283096727118435}]}
{"batch": 170, "split": "train", "rollout_s": 77.05, "update_s": 465.03, "reasoning_tokens": 0, "gpu_peak_gb": 34.46, "decisions": 1248, "sec_per_decision": 0.061740015179683, "gen_s": 0.003, "score_s": 65.785, "env_s": 6.897, "prompt_s": 3.821, "mean_reasoning_tokens": 0.0, "mean_options": 14.229967948717949, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.8334793423091928, "mean_length": 39.0, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.2998654773818532, "mean_forecast_logit": 17.197141816982857, "cal_loss": 0.4894621497947954, "cal_loss_kind": "bce", "platt_a": 0.7881273627281189, "platt_b": -14.7061767578125, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.049601813170141895, "grad_norm": 42.25, "clip_frac": 0.0, "kl": 0.016389913680457988, "cal_loss": 0.48946214979479674, "kl_old": 0.0}, {"loss": 0.05072429270580869, "grad_norm": 43.25, "clip_frac": 0.07692307692307693, "kl": 0.020986604665159943, "cal_loss": 0.49884827130362863, "kl_old": 0.014748286694670334}]}
{"batch": 170, "split": "val", "eval_s": 130.29, "episodes": 80, "win_rate": 0.4, "mean_length": 39.3375, "gpu_peak_gb": 17.45, "forecast_offset": 0.0956975283543039, "forecast_logloss": 0.3470599623606876, "forecast_ece": 0.10707960056181268, "forecast_auc_within": null, "forecast_auc_t_only": 0.8366612569216824, "forecast_auc_t_plus": 0.9414710784665566, "forecast_auc_step_gain": 0.10480982154487428, "forecast_saturation": 0.0, "forecast_brier": 0.1031157039941145, "forecast_brier_const": 0.15193370416784427, "mean_forecast": 0.28254214227232105, "mean_forecast_logit": 16.96394233079346, "forecast_auc": 0.8882774680798462, "forecast_auc_t0": 0.6770833333333334, "forecast_s_mean_win": 19.117336357531904, "forecast_s_mean_lose": 16.469141358647228, "decisions": 3147, "sec_per_decision": 0.041106682563153835, "gen_s": 0.004, "score_s": 95.794, "env_s": 12.593, "prompt_s": 4.617, "mean_reasoning_tokens": 0.0, "mean_options": 12.121703209405783, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.28s/it]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.28s/it]
{"batch": 171, "split": "train", "rollout_s": 47.91, "update_s": 309.87, "reasoning_tokens": 0, "gpu_peak_gb": 33.33, "decisions": 1201, "sec_per_decision": 0.03988941285532777, "gen_s": 0.001, "score_s": 27.399, "env_s": 3.014, "prompt_s": 1.349, "mean_reasoning_tokens": 0.0, "mean_options": 10.13405495420483, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.8422418973091551, "mean_length": 37.53125, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.3099656948291671, "mean_forecast_logit": 17.056251853828524, "cal_loss": 0.47482857448083554, "cal_loss_kind": "bce", "platt_a": 0.7919261455535889, "platt_b": -14.702589988708496, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.04888078403143936, "grad_norm": 48.5, "clip_frac": 0.0, "kl": 0.03494815586541274, "cal_loss": 0.4748285744808324, "kl_old": 0.0}, {"loss": 0.06649072981105064, "grad_norm": 246.0, "clip_frac": 0.014154870940882597, "kl": 0.5246308869010576, "cal_loss": 0.4550549388347749, "kl_old": 0.002867607252484654}]}
{"batch": 172, "split": "train", "rollout_s": 51.86, "update_s": 292.29, "reasoning_tokens": 0, "gpu_peak_gb": 33.8, "decisions": 1179, "sec_per_decision": 0.04398473811614705, "gen_s": 0.003, "score_s": 43.367, "env_s": 6.378, "prompt_s": 1.773, "mean_reasoning_tokens": 0.0, "mean_options": 8.703138252756574, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.28125, "mean_return": 0.28125, "mean_bonus": 0.8891983992248401, "mean_length": 36.84375, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.2975918384599859, "mean_forecast_logit": 17.108568237634714, "cal_loss": 0.36855920616842586, "cal_loss_kind": "bce", "platt_a": 0.7998189926147461, "platt_b": -14.695147514343262, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.04758606715978431, "grad_norm": 11.9375, "clip_frac": 0.0, "kl": 0.008505584440783148, "cal_loss": 0.3685592061684295, "kl_old": 0.0}, {"loss": 0.047673956867470224, "grad_norm": 14.75, "clip_frac": 0.016115351993214587, "kl": 0.00746084776478651, "cal_loss": 0.36836515034323863, "kl_old": 0.002188099805736461}]}
{"batch": 173, "split": "train", "rollout_s": 37.62, "update_s": 230.22, "reasoning_tokens": 0, "gpu_peak_gb": 32.59, "decisions": 574, "sec_per_decision": 0.06554315854448059, "gen_s": 0.001, "score_s": 15.852, "env_s": 2.279, "prompt_s": 0.766, "mean_reasoning_tokens": 0.0, "mean_options": 22.306620209059233, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.65625, "mean_return": 0.65625, "mean_bonus": 0.8381054201515376, "mean_length": 17.9375, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.5870388746423848, "mean_forecast_logit": 18.79023286606792, "cal_loss": 0.5061680348556072, "cal_loss_kind": "bce", "platt_a": 0.8058173060417175, "platt_b": -14.689665794372559, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.04117501616565278, "grad_norm": 26.0, "clip_frac": 0.0, "kl": 0.08067827082469378, "cal_loss": 0.5061680348556069, "kl_old": 0.0}, {"loss": 0.044783317320252536, "grad_norm": 27.75, "clip_frac": 0.04006968641114982, "kl": 0.09242925219200596, "cal_loss": 0.5060154352550676, "kl_old": 0.004838072775963707}]}
{"batch": 174, "split": "train", "rollout_s": 72.42, "update_s": 445.74, "reasoning_tokens": 0, "gpu_peak_gb": 34.07, "decisions": 1079, "sec_per_decision": 0.06711646447698753, "gen_s": 0.002, "score_s": 30.642, "env_s": 4.018, "prompt_s": 1.742, "mean_reasoning_tokens": 0.0, "mean_options": 17.20852641334569, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.5, "mean_bonus": 0.8665942320270821, "mean_length": 33.71875, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.38105578366166415, "mean_forecast_logit": 17.261251085438698, "cal_loss": 0.3651675388477705, "cal_loss_kind": "bce", "platt_a": 0.8119253516197205, "platt_b": -14.684014320373535, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.039508569722556786, "grad_norm": 8.5625, "clip_frac": 0.0, "kl": 0.07479538315840555, "cal_loss": 0.3651675388477694, "kl_old": 0.0}, {"loss": 0.03962041808915728, "grad_norm": 7.9375, "clip_frac": 0.12974976830398516, "kl": 0.05684800106458787, "cal_loss": 0.3734649720158638, "kl_old": 0.0392056100892181}]}
{"batch": 175, "split": "train", "rollout_s": 71.06, "update_s": 468.67, "reasoning_tokens": 0, "gpu_peak_gb": 34.83, "decisions": 1217, "sec_per_decision": 0.058385673270621254, "gen_s": 0.003, "score_s": 59.677, "env_s": 7.216, "prompt_s": 3.558, "mean_reasoning_tokens": 0.0, "mean_options": 16.435497124075596, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.5, "mean_bonus": 0.9251197132145862, "mean_length": 38.03125, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.38446934420949086, "mean_forecast_logit": 17.342710954200662, "cal_loss": 0.272289046633135, "cal_loss_kind": "bce", "platt_a": 0.8173961043357849, "platt_b": -14.679019927978516, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.028094253186850437, "grad_norm": 7.84375, "clip_frac": 0.0, "kl": 0.02163369793002119, "cal_loss": 0.27228904663313475, "kl_old": 0.0}, {"loss": 0.028112533363810144, "grad_norm": 9.1875, "clip_frac": 0.10353327855382087, "kl": 0.028486477239898333, "cal_loss": 0.26973073994176416, "kl_old": 0.022290939028966398}]}
{"batch": 176, "split": "train", "rollout_s": 42.05, "update_s": 272.74, "reasoning_tokens": 0, "gpu_peak_gb": 33.91, "decisions": 1150, "sec_per_decision": 0.03656592182491137, "gen_s": 0.001, "score_s": 24.659, "env_s": 2.948, "prompt_s": 1.131, "mean_reasoning_tokens": 0.0, "mean_options": 6.78, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.25, "mean_return": 0.25, "mean_bonus": 0.8699629376744517, "mean_length": 35.9375, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.30489216621155324, "mean_forecast_logit": 16.680927167146102, "cal_loss": 0.411152180028608, "cal_loss_kind": "bce", "platt_a": 0.821498453617096, "platt_b": -14.675492286682129, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.04142271551882004, "grad_norm": 19.625, "clip_frac": 0.0, "kl": 0.007687406848340406, "cal_loss": 0.41115218002860726, "kl_old": 0.0}, {"loss": 0.03767394455508111, "grad_norm": 18.0, "clip_frac": 0.03130434782608696, "kl": 0.00293261401988324, "cal_loss": 0.37556638610119153, "kl_old": 0.015355643500452456}]}
{"batch": 177, "split": "train", "rollout_s": 60.08, "update_s": 342.99, "reasoning_tokens": 0, "gpu_peak_gb": 34.08, "decisions": 835, "sec_per_decision": 0.07195183816784156, "gen_s": 0.001, "score_s": 20.615, "env_s": 2.419, "prompt_s": 1.048, "mean_reasoning_tokens": 0.0, "mean_options": 19.068263473053893, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.888643402846305, "mean_length": 26.09375, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.4789836853820674, "mean_forecast_logit": 17.690205707664262, "cal_loss": 0.35139459450523286, "cal_loss_kind": "bce", "platt_a": 0.8230375647544861, "platt_b": -14.674555778503418, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.0366759588248442, "grad_norm": 24.875, "clip_frac": 0.0, "kl": 0.03841247537176826, "cal_loss": 0.35139459450523436, "kl_old": 0.0}, {"loss": 0.03690093945726858, "grad_norm": 24.75, "clip_frac": 0.06946107784431138, "kl": 0.04836106035015101, "cal_loss": 0.3496649694569371, "kl_old": 0.016359661510604584}]}
{"batch": 178, "split": "train", "rollout_s": 48.25, "update_s": 350.31, "reasoning_tokens": 0, "gpu_peak_gb": 33.52, "decisions": 1362, "sec_per_decision": 0.03542422600604714, "gen_s": 0.003, "score_s": 40.48, "env_s": 5.815, "prompt_s": 1.614, "mean_reasoning_tokens": 0.0, "mean_options": 10.500734214390603, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.46875, "mean_return": 0.46875, "mean_bonus": 0.8517240397528504, "mean_length": 42.5625, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.3857260232657282, "mean_forecast_logit": 17.214256714444154, "cal_loss": 0.4683479787257389, "cal_loss_kind": "bce", "platt_a": 0.8260640501976013, "platt_b": -14.672165870666504, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.04773199771034342, "grad_norm": 9.8125, "clip_frac": 0.0, "kl": 0.038912039517849814, "cal_loss": 0.468347978725741, "kl_old": 0.0}, {"loss": 0.05031380662421725, "grad_norm": 20.25, "clip_frac": 0.01908957415565345, "kl": 0.07455578995592492, "cal_loss": 0.48244640637183134, "kl_old": 0.00351743927436078}]}
{"batch": 179, "split": "train", "rollout_s": 39.78, "update_s": 233.36, "reasoning_tokens": 0, "gpu_peak_gb": 31.69, "decisions": 1123, "sec_per_decision": 0.035419839891279156, "gen_s": 0.004, "score_s": 33.325, "env_s": 4.993, "prompt_s": 1.192, "mean_reasoning_tokens": 0.0, "mean_options": 6.772039180765806, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.5, "mean_bonus": 0.943236160411633, "mean_length": 35.09375, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.3034045761509177, "mean_forecast_logit": 16.390650350922257, "cal_loss": 0.23637283055128697, "cal_loss_kind": "bce", "platt_a": 0.829101026058197, "platt_b": -14.669732093811035, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.023880887611539947, "grad_norm": 9.1875, "clip_frac": 0.0, "kl": 0.006090104013863716, "cal_loss": 0.2363728305512865, "kl_old": 0.0}, {"loss": 0.022046151065978847, "grad_norm": 9.1875, "clip_frac": 0.008904719501335707, "kl": 0.004133485668898314, "cal_loss": 0.21880811183559185, "kl_old": 0.0013309349890595977}]}
{"batch": 180, "split": "train", "rollout_s": 35.88, "update_s": 278.1, "reasoning_tokens": 0, "gpu_peak_gb": 34.31, "decisions": 578, "sec_per_decision": 0.062073505048520834, "gen_s": 0.001, "score_s": 30.49, "env_s": 3.614, "prompt_s": 1.477, "mean_reasoning_tokens": 0.0, "mean_options": 28.846020761245676, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.8144023061565807, "mean_length": 18.0625, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.7270594222219757, "mean_forecast_logit": 19.198936000414786, "cal_loss": 0.5225729205730502, "cal_loss_kind": "bce", "platt_a": 0.831999659538269, "platt_b": -14.667531967163086, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.055023226500907185, "grad_norm": 23.875, "clip_frac": 0.0, "kl": 0.06914831776630351, "cal_loss": 0.5225729205730505, "kl_old": 0.0}, {"loss": 0.05270170783842332, "grad_norm": 13.5, "clip_frac": 0.029411764705882353, "kl": 0.024926319446228418, "cal_loss": 0.5170465328052456, "kl_old": 0.04304069672488836}]}
{"batch": 180, "split": "val", "eval_s": 125.38, "episodes": 80, "win_rate": 0.3875, "mean_length": 38.8375, "gpu_peak_gb": 17.43, "forecast_offset": 0.1836774882461515, "forecast_logloss": 0.4131723456338062, "forecast_ece": 0.18367748824615146, "forecast_auc_within": 0.5525, "forecast_auc_t_only": 0.8327327139663098, "forecast_auc_t_plus": 0.9524246969128859, "forecast_auc_step_gain": 0.11969198294657613, "forecast_saturation": 0.0, "forecast_brier": 0.12537460257698702, "forecast_brier_const": 0.14918812954830965, "mean_forecast": 0.36616863726449717, "mean_forecast_logit": 16.719842572821502, "forecast_auc": 0.9040731019733644, "forecast_auc_t0": 0.6731402238314681, "forecast_s_mean_win": 19.564022602437877, "forecast_s_mean_lose": 16.08494096778509, "decisions": 3107, "sec_per_decision": 0.040244928080052624, "gen_s": 0.004, "score_s": 95.303, "env_s": 12.302, "prompt_s": 4.566, "mean_reasoning_tokens": 0.0, "mean_options": 11.920823945928548, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.34s/it]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.34s/it]
finished 2026-11-28T15:53:36-05:00, wall time 61320 s
```

## Executor notes

_(executor: deviations from the issue, problems met, your reading of the results, open questions)_
