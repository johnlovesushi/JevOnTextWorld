# E0015g6-C2toC4r-cont: E0015 E0015g6-C2toC4r-cont

- commit: `82fe479f92954b27a037325231c18ff89c7a957f` on `exp/E0015-calibration-channels`
- host: kn070, device: NVIDIA L40S, torch 2.14.1, transformers 5.22.2
- started: 2026-11-28T06:10:43-0500; report generated: 2026-11-29T22:09:43-0500
- run dir: `runs/E0015g6-C2toC4r-cont`
- progress: 160 / 180 batches
- model: `runs/E0015g6-C2toC4r/checkpoints/batch0020`, seed 17, eval seeds [17, 23]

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

- incomplete: 160 of 180 batches
- sampling vs training log-prob max diff 5.4 > 0.05 (rollouts are off-policy by that much)

## Validation

| batch | win rate | forecast Brier | constant-forecast Brier w(1-w) | mean p_t | mean length | episodes | eval s |
|---|---|---|---|---|---|---|---|
| 30 | 0.375 | – | – | – | 34.84 | 80 | 339.3 |
| 40 | 0.3875 | – | – | – | 35.17 | 80 | 343.6 |
| 50 | 0.35 | – | – | – | 38.95 | 80 | 397.6 |
| 60 | 0.4125 | – | – | – | 35.2 | 80 | 388.4 |
| 70 | 0.4 | – | – | – | 38.34 | 80 | 410.3 |
| 80 | 0.4 | – | – | – | 37.09 | 80 | 350.9 |
| 90 | 0.3875 | – | – | – | 36.21 | 80 | 424.7 |
| 100 | 0.4 | – | – | – | 37.38 | 80 | 435.9 |
| 110 | 0.4 | – | – | – | 35.67 | 80 | 364.9 |
| 120 | 0.4 | – | – | – | 35.51 | 80 | 402.2 |
| 130 | 0.4 | – | – | – | 37.31 | 80 | 373.3 |
| 140 | 0.3875 | – | – | – | 38.46 | 80 | 414.4 |
| 150 | 0.3875 | – | – | – | 39.44 | 80 | 382.7 |
| 160 | 0.4 | – | – | – | 37.98 | 80 | 393 |
| 170 | 0.4 | – | – | – | 36.9 | 80 | 384.5 |
| 180 | 0.3875 | – | – | – | 36.02 | 80 | 401.3 |

Verbal confidence during validation (c-hat = sum_m pi^c(m) v_m per decision; Brier and AUC of c-hat against z; entropy of pi^c in nats; the last six columns as for p_t):

| batch | Brier | const Brier | mean c-hat | AUC | AUC t0 | entropy | offset | log loss | ECE | AUC within | AUC gain over t | saturation |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 30 | 0.4772 | 0.1577 | 0.7786 | 0.7841 | 0.6293 | 1.67 | 0.5823 | 1.292 | 0.5823 | – | 0.07513 | 0.0003588 |
| 40 | 0.4575 | 0.1613 | 0.7651 | 0.7939 | 0.7038 | 1.713 | 0.5629 | 1.208 | 0.5629 | 0.5133 | 0.0823 | 0 |
| 50 | 0.5408 | 0.1345 | 0.8061 | 0.7683 | 0.5714 | 1.593 | 0.6459 | 1.457 | 0.6459 | – | 0.07023 | 0.0006418 |
| 60 | 0.442 | 0.1687 | 0.7573 | 0.7782 | 0.666 | 1.71 | 0.5424 | 1.188 | 0.5424 | 0.4021 | 0.08619 | 0 |
| 70 | 0.5077 | 0.156 | 0.7979 | 0.7545 | 0.6927 | 1.6 | 0.6045 | 1.367 | 0.6045 | – | 0.06683 | 0.0003261 |
| 80 | 0.4909 | 0.1591 | 0.7896 | 0.784 | 0.6576 | 1.652 | 0.5911 | 1.302 | 0.5911 | – | 0.07602 | 0 |
| 90 | 0.4683 | 0.1574 | 0.7677 | 0.7613 | 0.7057 | 1.716 | 0.572 | 1.241 | 0.572 | 0.4869 | 0.07594 | 0 |
| 100 | 0.497 | 0.1582 | 0.7921 | 0.7696 | 0.6849 | 1.653 | 0.5951 | 1.319 | 0.5951 | – | 0.07526 | 0 |
| 110 | 0.4854 | 0.1638 | 0.7893 | 0.7904 | 0.6875 | 1.652 | 0.5829 | 1.286 | 0.5833 | – | 0.07528 | 0 |
| 120 | 0.4835 | 0.1643 | 0.7871 | 0.7634 | 0.6641 | 1.632 | 0.5798 | 1.305 | 0.5798 | – | 0.07703 | 0.000352 |
| 130 | 0.4881 | 0.1576 | 0.7847 | 0.7748 | 0.6901 | 1.683 | 0.5887 | 1.294 | 0.5887 | – | 0.07488 | 0 |
| 140 | 0.5221 | 0.1503 | 0.8039 | 0.752 | 0.6873 | 1.595 | 0.6196 | 1.403 | 0.6196 | 0.4951 | 0.06857 | 0.000325 |
| 150 | 0.5123 | 0.1478 | 0.7939 | 0.7522 | 0.6926 | 1.619 | 0.6135 | 1.355 | 0.6135 | 0.5038 | 0.06585 | 0 |
| 160 | 0.493 | 0.1555 | 0.7877 | 0.787 | 0.6745 | 1.667 | 0.5952 | 1.304 | 0.596 | – | 0.07174 | 0.0003292 |
| 170 | 0.4884 | 0.1597 | 0.7858 | 0.7596 | 0.6667 | 1.65 | 0.5862 | 1.291 | 0.5862 | – | 0.06899 | 0 |
| 180 | 0.4953 | 0.1585 | 0.7912 | 0.766 | 0.654 | 1.658 | 0.5938 | 1.321 | 0.5938 | 0.5057 | 0.07189 | 0.000347 |

Sampling during validation (seconds are totals for the evaluation; the reasoning columns are the mean token count and the fractions ending with the answer prefix / EOS / the token cap):

| batch | s / decision | gen s | score s | env s | prompt s | reasoning tokens | answer | eos | cap | mean options |
|---|---|---|---|---|---|---|---|---|---|---|
| 30 | 0.1215 | 0.003 | 278 | 6.071 | 2.351 | 0 | – | – | – | – | 11.04 |
| 40 | 0.1218 | 0.003 | 281 | 6.49 | 2.286 | 0 | – | – | – | – | 10.88 |
| 50 | 0.1273 | 0.003 | 314.5 | 6.96 | 2.704 | 0 | – | – | – | – | 11.51 |
| 60 | 0.1377 | 0.003 | 259.7 | 5.646 | 1.907 | 0 | – | – | – | – | 11.39 |
| 70 | 0.1335 | 0.003 | 352.1 | 6.897 | 2.874 | 0 | – | – | – | – | 12.13 |
| 80 | 0.118 | 0.003 | 295.6 | 6.403 | 2.554 | 0 | – | – | – | – | 10.85 |
| 90 | 0.1463 | 0.003 | 293.5 | 6.29 | 2.452 | 0 | – | – | – | – | 11.8 |
| 100 | 0.1455 | 0.003 | 423.8 | 7.73 | 3.127 | 0 | – | – | – | – | 11.87 |
| 110 | 0.1275 | 0.003 | 282.8 | 6.128 | 2.354 | 0 | – | – | – | – | 11.78 |
| 120 | 0.1413 | 0.002 | 272.7 | 5.675 | 2.119 | 0 | – | – | – | – | 11.66 |
| 130 | 0.1248 | 0.002 | 255.2 | 6.303 | 2.093 | 0 | – | – | – | – | 11.01 |
| 140 | 0.1344 | 0.003 | 270.3 | 6.214 | 2.354 | 0 | – | – | – | – | 11.48 |
| 150 | 0.1211 | 0.003 | 332.1 | 7.17 | 2.646 | 0 | – | – | – | – | 11.08 |
| 160 | 0.129 | 0.003 | 300.8 | 6.214 | 2.447 | 0 | – | – | – | – | 11.26 |
| 170 | 0.13 | 0.003 | 321.6 | 6.765 | 2.531 | 0 | – | – | – | – | 11.57 |
| 180 | 0.139 | 0.002 | 285.5 | 5.632 | 2.174 | 0 | – | – | – | – | 12.28 |

## Training (mean over the first and last 10 batches)

| metric | first [21, 30] | last [171, 180] |
|---|---|---|
| win_rate | 0.4625 | 0.5281 |
| mean_return | 0.6415 | 0.7221 |
| mean_bonus | 0.5966 | 0.6465 |
| mixed_groups | 0.8 | 0.3 |
| active_groups | 4 | 4 |
| mean_length | 35.29 | 33.5 |
| mean_forecast | – | – |
| mean_forecast_logit | – | – |
| cal_loss | – | – |
| platt_a | – | – |
| platt_b | – | – |
| decisions | 1129 | 1072 |
| reasoning_tokens | 0 | 0 |
| rollout_s | 225.6 | 218.2 |
| update_s | 180.8 | 187.3 |
| gen_s | 0.001 | 0.0011 |
| score_s | 111.5 | 128.5 |
| env_s | 2.905 | 2.508 |
| prompt_s | 0.8304 | 1.017 |
| mean_reasoning_tokens | 0 | 0 |
| reasoning_end_answer | – | – |
| reasoning_end_eos | – | – |
| reasoning_end_cap | – | – |
| reasoning_end_cap_in_think | – | – |
| mean_options | 14.79 | 14.22 |
| behavior_old_mean_abs_diff | 0.05642 | 0.06075 |
| lr | 2e-06 | 2e-06 |
| mean_conf | 0.8001 | 0.8038 |
| mean_conf_hat | 0.8008 | 0.8038 |
| conf_entropy | 1.594 | 1.603 |
| conf_brier | 0.4144 | 0.4526 |
| mean_abs_conf_adv | – | – |
| first_pass_loss | 0.01276 | 0.003045 |
| last_pass_loss | 0.4115 | 0.00698 |
| first_pass_grad_norm | 26.12 | 9.136 |
| last_pass_grad_norm | 4572 | 24.63 |
| first_pass_clip_frac | 0 | 0 |
| last_pass_clip_frac | 0.03607 | 0.0454 |
| first_pass_kl | 0.01317 | 0.02376 |
| last_pass_kl | 9.949 | 0.0308 |
| first_pass_cal_loss | 0 | 0 |
| last_pass_cal_loss | 0 | 0 |
| first_pass_kl_old | 0 | 0 |
| last_pass_kl_old | 0.008039 | 0.0184 |
| first_pass_tis_mean_w | – | – |
| last_pass_tis_mean_w | – | – |
| first_pass_tis_capped_frac | – | – |
| last_pass_tis_capped_frac | – | – |
| first_pass_conf_loss | 0.007054 | 0.00159 |
| last_pass_conf_loss | 0.008768 | 0.002194 |
| first_pass_conf_clip_frac | 0 | 0 |
| last_pass_conf_clip_frac | 0.2932 | 0.2592 |
| first_pass_conf_kl | 0.04687 | 0.02711 |
| last_pass_conf_kl | 0.04847 | 0.02792 |
| sec_per_decision | 0.1998 | 0.2035 |
| sec_per_decision_with_update | 0.3599 | 0.3783 |

- peak GPU memory: 34.42 GiB
- max sampling vs training log-prob diff: 5.398
- cal_loss is the brier loss of the rollout forecasts (logged also when alpha = 0); first/last_pass_cal_loss are the values inside the update (0 when alpha = 0)

## Log tail

```
{"batch": 162, "split": "train", "rollout_s": 229.26, "update_s": 194.58, "reasoning_tokens": 0, "gpu_peak_gb": 32.87, "decisions": 872, "sec_per_decision": 0.2629165315846784, "gen_s": 0.001, "score_s": 205.02, "env_s": 1.981, "prompt_s": 1.093, "mean_reasoning_tokens": 0.0, "mean_options": 20.280963302752294, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.6759791287416028, "mean_bonus": 0.5865970958053429, "mean_length": 27.25, "mixed_groups": 0, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8747133027522935, "mean_conf_hat": 0.8688833299012005, "conf_entropy": 1.4105847255054567, "conf_brier": 0.469984747706422, "sampling_vs_old_max_abs_logp_diff": 1.2262310981750488, "behavior_old_mean_abs_diff": 0.057973324189255195, "lr": 2e-06, "passes": [{"loss": 0.011789724326035866, "grad_norm": 2.109375, "clip_frac": 0.0, "kl": 0.03777088255012613, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.00561027501873923, "conf_clip_frac": 0.0, "conf_kl": 0.02354152738003328}, {"loss": 0.012212096723203558, "grad_norm": 5.1875, "clip_frac": 0.047018348623853214, "kl": 0.0476559974123858, "cal_loss": 0.0, "kl_old": 0.009436029291481053, "conf_loss": 0.005694399291911623, "conf_clip_frac": 0.18692660550458715, "conf_kl": 0.024223209959257537}]}
{"batch": 163, "split": "train", "rollout_s": 214.84, "update_s": 209.08, "reasoning_tokens": 0, "gpu_peak_gb": 32.15, "decisions": 1328, "sec_per_decision": 0.16177813044513564, "gen_s": 0.001, "score_s": 194.258, "env_s": 1.717, "prompt_s": 0.846, "mean_reasoning_tokens": 0.0, "mean_options": 12.318524096385541, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 1.0008110817272562, "mean_bonus": 0.8360369390908537, "mean_length": 41.5, "mixed_groups": 0, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.7121385542168674, "mean_conf_hat": 0.7119865979943228, "conf_entropy": 1.8412726269461055, "conf_brier": 0.3186049698795181, "sampling_vs_old_max_abs_logp_diff": 0.7453016042709351, "behavior_old_mean_abs_diff": 0.06824820302758922, "lr": 2e-06, "passes": [{"loss": 0.001181005624960818, "grad_norm": 1.359375, "clip_frac": 0.0, "kl": 0.0036083395572792283, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.001036672141523809, "conf_clip_frac": 0.0, "conf_kl": 0.025916807518641543}, {"loss": 0.0015002728038808755, "grad_norm": 1.6953125, "clip_frac": 0.03162650602409638, "kl": 0.004062781838926793, "cal_loss": 0.0, "kl_old": 0.02879266817885709, "conf_loss": 0.0012399142547732112, "conf_clip_frac": 0.16490963855421686, "conf_kl": 0.026762398158274553}]}
{"batch": 164, "split": "train", "rollout_s": 268.32, "update_s": 211.34, "reasoning_tokens": 0, "gpu_peak_gb": 34.42, "decisions": 1298, "sec_per_decision": 0.20671868452856831, "gen_s": 0.0, "score_s": 51.157, "env_s": 1.27, "prompt_s": 0.341, "mean_reasoning_tokens": 0.0, "mean_options": 11.216486902927581, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.28125, "mean_return": 0.4225693976115796, "mean_bonus": 0.4710646587052653, "mean_length": 40.5625, "mixed_groups": 1, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8064560862865947, "mean_conf_hat": 0.8071438830605808, "conf_entropy": 1.7153864698970136, "conf_brier": 0.5879100154083206, "sampling_vs_old_max_abs_logp_diff": 1.226428508758545, "behavior_old_mean_abs_diff": 0.04868464020198802, "lr": 2e-06, "passes": [{"loss": 0.006207794149162282, "grad_norm": 12.625, "clip_frac": 0.0, "kl": 0.006090436112703821, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.0034796391337863497, "conf_clip_frac": 0.0, "conf_kl": 0.024877563424793837}, {"loss": 0.006257255215757596, "grad_norm": 7.34375, "clip_frac": 0.012326656394453005, "kl": 0.0060804377365211906, "cal_loss": 0.0, "kl_old": 0.0014883093363698716, "conf_loss": 0.003078131800123174, "conf_clip_frac": 0.26810477657935283, "conf_kl": 0.02371963252819134}]}
{"batch": 165, "split": "train", "rollout_s": 173.87, "update_s": 137.37, "reasoning_tokens": 0, "gpu_peak_gb": 30.06, "decisions": 914, "sec_per_decision": 0.19022626349910343, "gen_s": 0.0, "score_s": 7.413, "env_s": 0.954, "prompt_s": 0.061, "mean_reasoning_tokens": 0.0, "mean_options": 11.49015317286652, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.25, "mean_return": 0.38787691681180836, "mean_bonus": 0.4595897227060278, "mean_length": 28.5625, "mixed_groups": 0, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8108424507658644, "mean_conf_hat": 0.8113188092475728, "conf_entropy": 1.557985462081899, "conf_brier": 0.5692850109409191, "sampling_vs_old_max_abs_logp_diff": 0.9785213470458984, "behavior_old_mean_abs_diff": 0.037711336028408045, "lr": 2e-06, "passes": [{"loss": -0.00042058474747364016, "grad_norm": 3.28125, "clip_frac": 0.0, "kl": 0.00537075221125741, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.00010535320780036272, "conf_clip_frac": 0.0, "conf_kl": 0.021153034209752015}, {"loss": -0.0002909734602098979, "grad_norm": 2.375, "clip_frac": 0.016411378555798686, "kl": 0.008270587690164064, "cal_loss": 0.0, "kl_old": 0.002255668003658236, "conf_loss": 0.0001755404320249454, "conf_clip_frac": 0.1739606126914661, "conf_kl": 0.02635534695039013}]}
{"batch": 166, "split": "train", "rollout_s": 265.27, "update_s": 206.85, "reasoning_tokens": 0, "gpu_peak_gb": 34.25, "decisions": 1188, "sec_per_decision": 0.22329257132629754, "gen_s": 0.001, "score_s": 261.88, "env_s": 2.083, "prompt_s": 1.067, "mean_reasoning_tokens": 0.0, "mean_options": 13.952861952861953, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.71875, "mean_return": 0.955464672314578, "mean_bonus": 0.78904890771526, "mean_length": 37.125, "mixed_groups": 1, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.7573232323232324, "mean_conf_hat": 0.7646750555241777, "conf_entropy": 1.740941213371838, "conf_brier": 0.39170420875420875, "sampling_vs_old_max_abs_logp_diff": 1.0853383541107178, "behavior_old_mean_abs_diff": 0.06857161280969487, "lr": 2e-06, "passes": [{"loss": -0.019583322086901944, "grad_norm": 16.25, "clip_frac": 0.0, "kl": 0.0019151970008266777, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": -0.009254756455604252, "conf_clip_frac": 0.0, "conf_kl": 0.028760415830241515}, {"loss": -0.01882529881748951, "grad_norm": 18.375, "clip_frac": 0.04882154882154882, "kl": 0.00414177498548568, "cal_loss": 0.0, "kl_old": 0.0074891592015321005, "conf_loss": -0.009447298445309116, "conf_clip_frac": 0.28535353535353536, "conf_kl": 0.025909331749730025}]}
{"batch": 167, "split": "train", "rollout_s": 103.79, "update_s": 162.72, "reasoning_tokens": 0, "gpu_peak_gb": 30.61, "decisions": 1088, "sec_per_decision": 0.09539933130145073, "gen_s": 0.001, "score_s": 95.746, "env_s": 1.479, "prompt_s": 0.586, "mean_reasoning_tokens": 0.0, "mean_options": 9.301470588235293, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.3125, "mean_return": 0.4470113548188647, "mean_bonus": 0.44837118272954907, "mean_length": 34.0, "mixed_groups": 1, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8225643382352942, "mean_conf_hat": 0.818000068911078, "conf_entropy": 1.5205603079038792, "conf_brier": 0.5820789522058823, "sampling_vs_old_max_abs_logp_diff": 1.3872311115264893, "behavior_old_mean_abs_diff": 0.056892008432477936, "lr": 2e-06, "passes": [{"loss": 0.057850682540674825, "grad_norm": 10.0625, "clip_frac": 0.0, "kl": 0.016562171723799757, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.029210870507711206, "conf_clip_frac": 0.0, "conf_kl": 0.030838665349396686}, {"loss": 0.06174747920908885, "grad_norm": 12.75, "clip_frac": 0.08363970588235294, "kl": 0.024929031341241373, "cal_loss": 0.0, "kl_old": 0.012058486066320363, "conf_loss": 0.031616086256065046, "conf_clip_frac": 0.20128676470588236, "conf_kl": 0.033366775451591967}]}
{"batch": 168, "split": "train", "rollout_s": 86.12, "update_s": 161.86, "reasoning_tokens": 0, "gpu_peak_gb": 31.34, "decisions": 1314, "sec_per_decision": 0.06554154500569383, "gen_s": 0.002, "score_s": 80.676, "env_s": 4.182, "prompt_s": 1.07, "mean_reasoning_tokens": 0.0, "mean_options": 5.580669710806697, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.125, "mean_return": 0.2515684683160208, "mean_bonus": 0.421894894386736, "mean_length": 41.0625, "mixed_groups": 1, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.7347564687975647, "mean_conf_hat": 0.7425035660841094, "conf_entropy": 1.81835059204816, "conf_brier": 0.560018188736682, "sampling_vs_old_max_abs_logp_diff": 1.1115071773529053, "behavior_old_mean_abs_diff": 0.08078047866507636, "lr": 2e-06, "passes": [{"loss": 0.17967573086811228, "grad_norm": 10.9375, "clip_frac": 0.0, "kl": 0.02033617350139672, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.09012678349135683, "conf_clip_frac": 0.0, "conf_kl": 0.03478213519015723}, {"loss": 0.18244610473286116, "grad_norm": 11.875, "clip_frac": 0.08143074581430745, "kl": 0.018750978481341583, "cal_loss": 0.0, "kl_old": 0.010502557322677774, "conf_loss": 0.09218359026637302, "conf_clip_frac": 0.2267884322678843, "conf_kl": 0.030519456544008096}]}
{"batch": 169, "split": "train", "rollout_s": 101.95, "update_s": 84.89, "reasoning_tokens": 0, "gpu_peak_gb": 32.5, "decisions": 414, "sec_per_decision": 0.24624758008597553, "gen_s": 0.0, "score_s": 86.633, "env_s": 1.586, "prompt_s": 0.402, "mean_reasoning_tokens": 0.0, "mean_options": 20.91304347826087, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.6918748203125, "mean_bonus": 0.639582734375, "mean_length": 12.9375, "mixed_groups": 0, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8005314009661836, "mean_conf_hat": 0.7958245240990195, "conf_entropy": 1.600340917305221, "conf_brier": 0.3032888888888889, "sampling_vs_old_max_abs_logp_diff": 1.0622777938842773, "behavior_old_mean_abs_diff": 0.05803307254600096, "lr": 2e-06, "passes": [{"loss": 0.0016467588005752987, "grad_norm": 4.5625, "clip_frac": 0.0, "kl": 0.002794897902224745, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.0014779863158764783, "conf_clip_frac": 0.0, "conf_kl": 0.035525243656177624}, {"loss": 0.0016722924616487944, "grad_norm": 5.03125, "clip_frac": 0.00966183574879227, "kl": 0.0011027567465567872, "cal_loss": 0.0, "kl_old": 0.0010055783002272897, "conf_loss": 0.0015639448167519276, "conf_clip_frac": 0.2246376811594203, "conf_kl": 0.0301719670272654}]}
{"batch": 170, "split": "train", "rollout_s": 224.67, "update_s": 249.08, "reasoning_tokens": 0, "gpu_peak_gb": 32.63, "decisions": 1226, "sec_per_decision": 0.18325467949784793, "gen_s": 0.0, "score_s": 88.524, "env_s": 1.115, "prompt_s": 0.549, "mean_reasoning_tokens": 0.0, "mean_options": 13.80342577487765, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.9792735913756128, "mean_bonus": 0.7642453045853758, "mean_length": 38.3125, "mixed_groups": 0, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8446900489396411, "mean_conf_hat": 0.8424931895603891, "conf_entropy": 1.4364066773819435, "conf_brier": 0.5057772430668842, "sampling_vs_old_max_abs_logp_diff": 3.153260961174965, "behavior_old_mean_abs_diff": 0.06920217694825441, "lr": 2e-06, "passes": [{"loss": 0.00195093510799893, "grad_norm": 5.40625, "clip_frac": 0.0, "kl": 0.01972035919141053, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.001125090445654564, "conf_clip_frac": 0.0, "conf_kl": 0.027201503855094573}, {"loss": 0.0017713721426702023, "grad_norm": 3.46875, "clip_frac": 0.07748776508972267, "kl": 0.010486307936279401, "cal_loss": 0.0, "kl_old": 0.01924717528396096, "conf_loss": 0.0012510095114208752, "conf_clip_frac": 0.21941272430668843, "conf_kl": 0.026749847707966515}]}
{"batch": 170, "split": "val", "eval_s": 384.51, "episodes": 80, "win_rate": 0.4, "mean_length": 36.9, "gpu_peak_gb": 22.88, "forecast_brier": null, "forecast_brier_const": null, "mean_forecast": null, "mean_forecast_logit": null, "forecast_auc": null, "forecast_auc_t0": null, "forecast_s_mean_win": null, "forecast_s_mean_lose": null, "conf_brier": 0.48839753849548284, "conf_brier_sampled": 0.5203837398373984, "conf_brier_const": 0.1597152222369107, "mean_conf_hat": 0.7857693546514299, "mean_conf": 0.7840243902439025, "conf_auc": 0.7596060373313254, "conf_auc_t0": 0.6666666666666666, "conf_entropy": 1.6499053818014595, "conf_saturation_sampled": 0.22628726287262874, "conf_offset": 0.5862436093939773, "conf_logloss": 1.2907181250508857, "conf_ece": 0.5862436093939775, "conf_auc_within": null, "conf_auc_t_only": 0.8235294117647058, "conf_auc_t_plus": 0.8925181436794039, "conf_auc_step_gain": 0.06898873191469801, "conf_saturation": 0.0, "decisions": 2952, "sec_per_decision": 0.1299994083924022, "gen_s": 0.003, "score_s": 321.59, "env_s": 6.765, "prompt_s": 2.531, "mean_reasoning_tokens": 0.0, "mean_options": 11.565379403794038, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.59s/it]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.59s/it]
{"batch": 171, "split": "train", "rollout_s": 215.25, "update_s": 173.2, "reasoning_tokens": 0, "gpu_peak_gb": 31.48, "decisions": 1168, "sec_per_decision": 0.18428839375711467, "gen_s": 0.0, "score_s": 88.538, "env_s": 1.113, "prompt_s": 0.523, "mean_reasoning_tokens": 0.0, "mean_options": 10.21404109589041, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.9906093975840335, "mean_bonus": 0.802031325280112, "mean_length": 36.5, "mixed_groups": 0, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8113441780821917, "mean_conf_hat": 0.8098048338062908, "conf_entropy": 1.6989859078939857, "conf_brier": 0.45640967465753424, "sampling_vs_old_max_abs_logp_diff": 1.003523349761963, "behavior_old_mean_abs_diff": 0.05429236728805104, "lr": 2e-06, "passes": [{"loss": 0.0008538047266597459, "grad_norm": 2.0625, "clip_frac": 0.0, "kl": 0.0041726369502785125, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.0007899034963401164, "conf_clip_frac": 0.0, "conf_kl": 0.022322693826331275}, {"loss": 0.000930341294932191, "grad_norm": 2.90625, "clip_frac": 0.011986301369863013, "kl": 0.0034964753356867256, "cal_loss": 0.0, "kl_old": 0.0021086862846596602, "conf_loss": 0.0008930822755672807, "conf_clip_frac": 0.3142123287671233, "conf_kl": 0.024263194564035043}]}
{"batch": 172, "split": "train", "rollout_s": 209.13, "update_s": 169.68, "reasoning_tokens": 0, "gpu_peak_gb": 32.04, "decisions": 1217, "sec_per_decision": 0.17184362376235798, "gen_s": 0.002, "score_s": 63.777, "env_s": 1.576, "prompt_s": 0.737, "mean_reasoning_tokens": 0.0, "mean_options": 7.649137222678718, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.25, "mean_return": 0.40553953588956515, "mean_bonus": 0.5184651196318838, "mean_length": 38.03125, "mixed_groups": 0, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.6782826622843057, "mean_conf_hat": 0.6883715966256887, "conf_entropy": 1.880303929052746, "conf_brier": 0.4504124075595728, "sampling_vs_old_max_abs_logp_diff": 1.0899871587753296, "behavior_old_mean_abs_diff": 0.06301356907557122, "lr": 2e-06, "passes": [{"loss": -0.0035737735644225666, "grad_norm": 6.125, "clip_frac": 0.0, "kl": 0.013024463729880292, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": -0.0014679836515449907, "conf_clip_frac": 0.0, "conf_kl": 0.028969619490901984}, {"loss": -0.003472963207546087, "grad_norm": 4.84375, "clip_frac": 0.01972062448644207, "kl": 0.007650148783909739, "cal_loss": 0.0, "kl_old": 0.004558414833018696, "conf_loss": -0.0012526868035056538, "conf_clip_frac": 0.2325390304026294, "conf_kl": 0.029362228334011732}]}
{"batch": 173, "split": "train", "rollout_s": 193.0, "update_s": 123.38, "reasoning_tokens": 0, "gpu_peak_gb": 31.18, "decisions": 578, "sec_per_decision": 0.3339180125497204, "gen_s": 0.001, "score_s": 190.177, "env_s": 1.833, "prompt_s": 0.81, "mean_reasoning_tokens": 0.0, "mean_options": 22.42387543252595, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5625, "mean_return": 0.7568478051662185, "mean_bonus": 0.6478260172207286, "mean_length": 18.0625, "mixed_groups": 2, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8371626297577854, "mean_conf_hat": 0.831981748460215, "conf_entropy": 1.4920619918476865, "conf_brier": 0.3062927335640139, "sampling_vs_old_max_abs_logp_diff": 3.6564328372478485, "behavior_old_mean_abs_diff": 0.056954445417847555, "lr": 2e-06, "passes": [{"loss": 0.01777516777656274, "grad_norm": 43.0, "clip_frac": 0.0, "kl": 0.07151452619883833, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.008129294189302527, "conf_clip_frac": 0.0, "conf_kl": 0.0335999255297374}, {"loss": 0.05399912328186929, "grad_norm": 186.0, "clip_frac": 0.04498269896193772, "kl": 0.10185439402604117, "cal_loss": 0.0, "kl_old": 0.06731300112697905, "conf_loss": 0.013283668603264687, "conf_clip_frac": 0.18685121107266436, "conf_kl": 0.03041708866758233}]}
{"batch": 174, "split": "train", "rollout_s": 272.05, "update_s": 316.99, "reasoning_tokens": 0, "gpu_peak_gb": 32.53, "decisions": 1474, "sec_per_decision": 0.18456384203974233, "gen_s": 0.0, "score_s": 105.137, "env_s": 1.263, "prompt_s": 0.495, "mean_reasoning_tokens": 0.0, "mean_options": 14.919945725915875, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.6726405649613637, "mean_bonus": 0.5754685498712124, "mean_length": 46.0625, "mixed_groups": 0, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8747896879240163, "mean_conf_hat": 0.8738990358096721, "conf_entropy": 1.2811054496596281, "conf_brier": 0.657885210312076, "sampling_vs_old_max_abs_logp_diff": 2.0625885725021362, "behavior_old_mean_abs_diff": 0.07402337741699216, "lr": 2e-06, "passes": [{"loss": 0.003475609736476315, "grad_norm": 3.578125, "clip_frac": 0.0, "kl": 0.04126292190237067, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.0014117389093968313, "conf_clip_frac": 0.0, "conf_kl": 0.024959622411671996}, {"loss": 0.004357513128461221, "grad_norm": 8.75, "clip_frac": 0.11397557666214382, "kl": 0.05690500777945261, "cal_loss": 0.0, "kl_old": 0.03606467771886, "conf_loss": 0.0015657765950152225, "conf_clip_frac": 0.21777476255088196, "conf_kl": 0.02579393845052957}]}
{"batch": 175, "split": "train", "rollout_s": 256.43, "update_s": 262.37, "reasoning_tokens": 0, "gpu_peak_gb": 32.75, "decisions": 1233, "sec_per_decision": 0.20797306294375478, "gen_s": 0.002, "score_s": 202.271, "env_s": 5.303, "prompt_s": 2.994, "mean_reasoning_tokens": 0.0, "mean_options": 16.113544201135444, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.6786292685205662, "mean_bonus": 0.5954308950685537, "mean_length": 38.53125, "mixed_groups": 0, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8592214111922142, "mean_conf_hat": 0.8581053055248372, "conf_entropy": 1.404159568002249, "conf_brier": 0.5798488240064883, "sampling_vs_old_max_abs_logp_diff": 1.828352928161621, "behavior_old_mean_abs_diff": 0.07288571730779526, "lr": 2e-06, "passes": [{"loss": 0.002244506484117892, "grad_norm": 1.421875, "clip_frac": 0.0, "kl": 0.014603496377221411, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.001276686990053122, "conf_clip_frac": 0.0, "conf_kl": 0.02232518464160954}, {"loss": 0.0026581118561352923, "grad_norm": 2.328125, "clip_frac": 0.0851581508515815, "kl": 0.01571663658039946, "cal_loss": 0.0, "kl_old": 0.01879325825705919, "conf_loss": 0.0016363214815555693, "conf_clip_frac": 0.22871046228710462, "conf_kl": 0.026413017978363373}]}
{"batch": 176, "split": "train", "rollout_s": 226.51, "update_s": 149.32, "reasoning_tokens": 0, "gpu_peak_gb": 32.27, "decisions": 1119, "sec_per_decision": 0.20242564586574632, "gen_s": 0.001, "score_s": 222.897, "env_s": 2.335, "prompt_s": 1.074, "mean_reasoning_tokens": 0.0, "mean_options": 6.686327077747989, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.25, "mean_return": 0.40738411252316653, "mean_bonus": 0.5246137084105551, "mean_length": 34.96875, "mixed_groups": 0, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.7576764968722074, "mean_conf_hat": 0.7580408923763496, "conf_entropy": 1.8096381991975734, "conf_brier": 0.48564128686327074, "sampling_vs_old_max_abs_logp_diff": 1.1441845893859863, "behavior_old_mean_abs_diff": 0.06416861078991547, "lr": 2e-06, "passes": [{"loss": 0.002918967998701172, "grad_norm": 8.875, "clip_frac": 0.0, "kl": 0.008976913173038285, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.001743648242892415, "conf_clip_frac": 0.0, "conf_kl": 0.023185137884926814}, {"loss": 0.004097994812710226, "grad_norm": 16.25, "clip_frac": 0.049151027703306524, "kl": 0.04295870457033069, "cal_loss": 0.0, "kl_old": 0.020120143677316894, "conf_loss": 0.0014919731441942474, "conf_clip_frac": 0.28418230563002683, "conf_kl": 0.03234082641437247}]}
{"batch": 177, "split": "train", "rollout_s": 228.24, "update_s": 184.32, "reasoning_tokens": 0, "gpu_peak_gb": 32.53, "decisions": 803, "sec_per_decision": 0.2842320766425222, "gen_s": 0.0, "score_s": 97.913, "env_s": 1.169, "prompt_s": 0.52, "mean_reasoning_tokens": 0.0, "mean_options": 20.26774595267746, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.9751629778161593, "mean_bonus": 0.7505432593871978, "mean_length": 25.09375, "mixed_groups": 0, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8419551681195517, "mean_conf_hat": 0.8459315352245022, "conf_entropy": 1.4392264813040792, "conf_brier": 0.3946820672478207, "sampling_vs_old_max_abs_logp_diff": 3.081964373588562, "behavior_old_mean_abs_diff": 0.07693766774764813, "lr": 2e-06, "passes": [{"loss": 0.0025496757302789774, "grad_norm": 4.03125, "clip_frac": 0.0, "kl": 0.028096481979196748, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.0012175047841083142, "conf_clip_frac": 0.0, "conf_kl": 0.02522983090334505}, {"loss": 0.002445598425595108, "grad_norm": 2.40625, "clip_frac": 0.05977584059775841, "kl": 0.022873313829869554, "cal_loss": 0.0, "kl_old": 0.0228695211790567, "conf_loss": 0.0012863603528217027, "conf_clip_frac": 0.24408468244084683, "conf_kl": 0.0249465787030732}]}
{"batch": 178, "split": "train", "rollout_s": 220.71, "update_s": 198.37, "reasoning_tokens": 0, "gpu_peak_gb": 31.72, "decisions": 1365, "sec_per_decision": 0.16169233130011365, "gen_s": 0.002, "score_s": 47.243, "env_s": 4.289, "prompt_s": 1.064, "mean_reasoning_tokens": 0.0, "mean_options": 10.306959706959708, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.46875, "mean_return": 0.6520589584683042, "mean_bonus": 0.611029861561014, "mean_length": 42.65625, "mixed_groups": 1, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.7992820512820513, "mean_conf_hat": 0.7912300398872785, "conf_entropy": 1.7271136014989665, "conf_brier": 0.4748309157509158, "sampling_vs_old_max_abs_logp_diff": 0.6410379409790039, "behavior_old_mean_abs_diff": 0.041244269014458705, "lr": 2e-06, "passes": [{"loss": -0.0008301771335368358, "grad_norm": 10.3125, "clip_frac": 0.0, "kl": 0.017961653450133033, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": -0.00021795611365860168, "conf_clip_frac": 0.0, "conf_kl": 0.027818262857222213}, {"loss": -0.0006277280975268695, "grad_norm": 11.75, "clip_frac": 0.015384615384615385, "kl": 0.018748436603078115, "cal_loss": 0.0, "kl_old": 0.001021416370685284, "conf_loss": -9.263593685204796e-05, "conf_clip_frac": 0.26153846153846155, "conf_kl": 0.02715080976105752}]}
{"batch": 179, "split": "train", "rollout_s": 136.6, "update_s": 142.1, "reasoning_tokens": 0, "gpu_peak_gb": 30.5, "decisions": 1131, "sec_per_decision": 0.12078036637985, "gen_s": 0.002, "score_s": 46.102, "env_s": 4.284, "prompt_s": 1.019, "mean_reasoning_tokens": 0.0, "mean_options": 6.729442970822281, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.7070413076286136, "mean_bonus": 0.6901376920953788, "mean_length": 35.34375, "mixed_groups": 0, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.7070733863837313, "mean_conf_hat": 0.7075346295131595, "conf_entropy": 1.968088521781099, "conf_brier": 0.4011508399646331, "sampling_vs_old_max_abs_logp_diff": 1.2544326782226562, "behavior_old_mean_abs_diff": 0.05093030145209997, "lr": 2e-06, "passes": [{"loss": 0.0001777610064266355, "grad_norm": 8.625, "clip_frac": 0.0, "kl": 0.011823681865882616, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.0006503904342911593, "conf_clip_frac": 0.0, "conf_kl": 0.039899177750201506}, {"loss": 0.00030178059347818476, "grad_norm": 8.4375, "clip_frac": 0.015915119363395226, "kl": 0.013508395237583567, "cal_loss": 0.0, "kl_old": 0.007437260039183653, "conf_loss": 0.0004342483990384949, "conf_clip_frac": 0.41998231653404067, "conf_kl": 0.03383783308369048}]}
{"batch": 180, "split": "train", "rollout_s": 224.22, "update_s": 153.53, "reasoning_tokens": 0, "gpu_peak_gb": 32.53, "decisions": 633, "sec_per_decision": 0.354218161689915, "gen_s": 0.001, "score_s": 221.157, "env_s": 1.916, "prompt_s": 0.933, "mean_reasoning_tokens": 0.0, "mean_options": 26.84518167456556, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.974974548647584, "mean_bonus": 0.7499151621586134, "mean_length": 19.78125, "mixed_groups": 0, "active_groups": 4, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8707740916271722, "mean_conf_hat": 0.873399692988577, "conf_entropy": 1.3323269043168204, "conf_brier": 0.31850710900473933, "sampling_vs_old_max_abs_logp_diff": 1.6184163093566895, "behavior_old_mean_abs_diff": 0.05301551020050713, "lr": 2e-06, "passes": [{"loss": 0.0048609330804936235, "grad_norm": 3.328125, "clip_frac": 0.0, "kl": 0.02615546994205523, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.0023631854055281565, "conf_clip_frac": 0.0, "conf_kl": 0.022791413966103603}, {"loss": 0.005111892156691056, "grad_norm": 2.65625, "clip_frac": 0.037914691943127965, "kl": 0.024294786980914532, "cal_loss": 0.0, "kl_old": 0.0036689301049351503, "conf_loss": 0.002688896951070774, "conf_clip_frac": 0.20221169036334913, "conf_kl": 0.02464469665663153}]}
{"batch": 180, "split": "val", "eval_s": 401.33, "episodes": 80, "win_rate": 0.3875, "mean_length": 36.025, "gpu_peak_gb": 24.39, "forecast_brier": null, "forecast_brier_const": null, "mean_forecast": null, "mean_forecast_logit": null, "forecast_auc": null, "forecast_auc_t0": null, "forecast_s_mean_win": null, "forecast_s_mean_lose": null, "conf_brier": 0.49532624681699244, "conf_brier_sampled": 0.5247070437196392, "conf_brier_const": 0.1584528103074384, "mean_conf_hat": 0.7912305726624095, "mean_conf": 0.7870471894517695, "conf_auc": 0.7659724169267159, "conf_auc_t0": 0.6540487162606978, "conf_entropy": 1.658287490601541, "conf_saturation_sampled": 0.24496877168632894, "conf_offset": 0.5937982340086968, "conf_logloss": 1.3205547031430298, "conf_ece": 0.5937982340086967, "conf_auc_within": 0.5056818181818182, "conf_auc_t_only": 0.817453044874352, "conf_auc_t_plus": 0.8893455421598864, "conf_auc_step_gain": 0.07189249728553437, "conf_saturation": 0.00034698126301179735, "decisions": 2882, "sec_per_decision": 0.1390136606076126, "gen_s": 0.002, "score_s": 285.518, "env_s": 5.632, "prompt_s": 2.174, "mean_reasoning_tokens": 0.0, "mean_options": 12.277585010409437, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.41s/it]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.41s/it]
finished 2026-11-29T02:26:41-05:00, wall time 73019 s
```

## Executor notes

_(executor: deviations from the issue, problems met, your reading of the results, open questions)_
