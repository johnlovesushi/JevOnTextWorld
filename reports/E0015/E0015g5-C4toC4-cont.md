# E0015g5-C4toC4-cont: E0015 E0015g5-C4toC4-cont

- commit: `82fe479f92954b27a037325231c18ff89c7a957f` on `exp/E0015-calibration-channels`
- host: kn080, device: NVIDIA L40S, torch 2.14.1, transformers 5.22.2
- started: 2026-11-27T22:28:49-0500; report generated: 2026-11-29T22:09:42-0500
- run dir: `runs/E0015g5-C4toC4-cont`
- progress: 120 / 180 batches
- model: `runs/E0015g5-C4toC4/checkpoints/batch0060`, seed 17, eval seeds [17, 23]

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
  "beta": 0.04,
  "warmup_batches": 5,
  "conf_advantage": "decoupled",
  "conf_coef": 0.3,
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
  "lam": 0.0,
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
  "conf_advantage": "decoupled",
  "conf_coef": 0.3,
  "adv_norm": "mean"
 }
}
```

</details>

## Anomalies

- incomplete: 120 of 180 batches
- sampling vs training log-prob max diff 3.51 > 0.05 (rollouts are off-policy by that much)

## Validation

| batch | win rate | forecast Brier | constant-forecast Brier w(1-w) | mean p_t | mean length | episodes | eval s |
|---|---|---|---|---|---|---|---|
| 70 | 0.5125 | – | – | – | 41.6 | 80 | 1026 |
| 80 | 0.4625 | – | – | – | 39.01 | 80 | 904.3 |
| 90 | 0.5125 | – | – | – | 40.24 | 80 | 972.7 |
| 100 | 0.55 | – | – | – | 35.64 | 80 | 915.1 |
| 110 | 0.525 | – | – | – | 39.46 | 80 | 977.6 |
| 120 | 0.5375 | – | – | – | 37.89 | 80 | 879.9 |
| 130 | 0.5875 | – | – | – | 36.26 | 80 | 939.8 |
| 140 | 0.575 | – | – | – | 34.48 | 80 | 862 |
| 150 | 0.525 | – | – | – | 35.98 | 80 | 855.7 |
| 160 | 0.6125 | – | – | – | 35.02 | 80 | 836.5 |
| 170 | 0.5625 | – | – | – | 36.98 | 80 | 895.8 |
| 180 | 0.6 | – | – | – | 37.33 | 80 | 852 |

Verbal confidence during validation (c-hat = sum_m pi^c(m) v_m per decision; Brier and AUC of c-hat against z; entropy of pi^c in nats; the last six columns as for p_t):

| batch | Brier | const Brier | mean c-hat | AUC | AUC t0 | entropy | offset | log loss | ECE | AUC within | AUC gain over t | saturation |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 70 | 0.4055 | 0.2364 | 0.8102 | 0.6671 | 0.5278 | 1.822 | 0.4268 | 1.082 | 0.4268 | 0.6039 | 0.05634 | 0 |
| 80 | 0.4753 | 0.2226 | 0.8469 | 0.6578 | 0.6427 | 1.653 | 0.5124 | 1.303 | 0.5124 | 0.571 | 0.05296 | 0 |
| 90 | 0.4098 | 0.2329 | 0.8071 | 0.6896 | 0.5888 | 1.84 | 0.438 | 1.091 | 0.438 | 0.5841 | 0.06153 | 0 |
| 100 | 0.3894 | 0.2444 | 0.821 | 0.6611 | 0.6641 | 1.771 | 0.3959 | 1.053 | 0.3959 | 0.568 | 0.05652 | 0 |
| 110 | 0.4392 | 0.2339 | 0.8393 | 0.6721 | 0.6601 | 1.695 | 0.4662 | 1.195 | 0.4662 | 0.5484 | 0.04888 | 0 |
| 120 | 0.3947 | 0.2433 | 0.8252 | 0.6837 | 0.5968 | 1.753 | 0.4071 | 1.065 | 0.4071 | 0.5979 | 0.06567 | 0 |
| 130 | 0.3265 | 0.2488 | 0.7753 | 0.6935 | 0.5461 | 1.912 | 0.3092 | 0.8774 | 0.3092 | 0.5781 | 0.06987 | 0 |
| 140 | 0.3475 | 0.2496 | 0.8156 | 0.6695 | 0.5473 | 1.792 | 0.3355 | 0.9472 | 0.3355 | 0.5896 | 0.0736 | 0 |
| 150 | 0.3806 | 0.2385 | 0.7963 | 0.7079 | 0.5805 | 1.861 | 0.4033 | 1.016 | 0.4033 | 0.6005 | 0.08076 | 0 |
| 160 | 0.3541 | 0.25 | 0.8407 | 0.6737 | 0.6912 | 1.66 | 0.344 | 0.9834 | 0.344 | 0.5894 | 0.05966 | 0 |
| 170 | 0.3924 | 0.2426 | 0.8215 | 0.7015 | 0.6384 | 1.804 | 0.4073 | 1.056 | 0.4073 | 0.5904 | 0.05921 | 0 |
| 180 | 0.3677 | 0.2476 | 0.824 | 0.722 | 0.5785 | 1.772 | 0.3732 | 0.9948 | 0.3732 | 0.5885 | 0.06851 | 0 |

Sampling during validation (seconds are totals for the evaluation; the reasoning columns are the mean token count and the fractions ending with the answer prefix / EOS / the token cap):

| batch | s / decision | gen s | score s | env s | prompt s | reasoning tokens | answer | eos | cap | mean options |
|---|---|---|---|---|---|---|---|---|---|---|
| 70 | 0.3082 | 0.003 | 1003 | 15.07 | 6.613 | 0 | – | – | – | – | 15.49 |
| 80 | 0.2893 | 0.004 | 834.9 | 13.31 | 5.65 | 0 | – | – | – | – | 15.02 |
| 90 | 0.3018 | 0.003 | 950.1 | 14.56 | 6.109 | 0 | – | – | – | – | 15.43 |
| 100 | 0.3207 | 0.003 | 895.2 | 13.1 | 5.32 | 0 | – | – | – | – | 16.34 |
| 110 | 0.3093 | 0.004 | 954.9 | 14.38 | 6.228 | 0 | – | – | – | – | 15.25 |
| 120 | 0.2898 | 0.004 | 858.3 | 13.59 | 5.7 | 0 | – | – | – | – | 15.17 |
| 130 | 0.3237 | 0.004 | 919.1 | 13.45 | 5.763 | 0 | – | – | – | – | 16.25 |
| 140 | 0.3121 | 0.004 | 809.9 | 12.35 | 5.334 | 0 | – | – | – | – | 16.06 |
| 150 | 0.297 | 0.004 | 835.8 | 12.89 | 5.561 | 0 | – | – | – | – | 15.37 |
| 160 | 0.2981 | 0.004 | 817.1 | 12.36 | 5.245 | 0 | – | – | – | – | 15.35 |
| 170 | 0.3024 | 0.004 | 875 | 13.3 | 5.591 | 0 | – | – | – | – | 15.06 |
| 180 | 0.285 | 0.003 | 832 | 12.64 | 5.417 | 0 | – | – | – | – | 15.15 |

## Training (mean over the first and last 10 batches)

| metric | first [61, 70] | last [171, 180] |
|---|---|---|
| win_rate | 0.8031 | 0.8656 |
| mean_return | 0.8031 | 0.8656 |
| mean_bonus | 0.8243 | 0.8697 |
| mixed_groups | 1.5 | 0.9 |
| active_groups | 1.5 | 0.9 |
| mean_length | 29.32 | 23.47 |
| mean_forecast | – | – |
| mean_forecast_logit | – | – |
| cal_loss | – | – |
| platt_a | – | – |
| platt_b | – | – |
| decisions | 938.1 | 750.9 |
| reasoning_tokens | 0 | 0 |
| rollout_s | 440.2 | 373.2 |
| update_s | 426.4 | 329.2 |
| gen_s | 0.0016 | 0.0015 |
| score_s | 363.4 | 265.7 |
| env_s | 4.931 | 3.763 |
| prompt_s | 2.027 | 1.595 |
| mean_reasoning_tokens | 0 | 0 |
| reasoning_end_answer | – | – |
| reasoning_end_eos | – | – |
| reasoning_end_cap | – | – |
| reasoning_end_cap_in_think | – | – |
| mean_options | 22.72 | 21.94 |
| behavior_old_mean_abs_diff | 0.06313 | 0.0578 |
| lr | 2e-06 | 2e-06 |
| mean_conf | 0.8337 | 0.8567 |
| mean_conf_hat | 0.8372 | 0.8566 |
| conf_entropy | 1.709 | 1.63 |
| conf_brier | 0.2563 | 0.1606 |
| mean_abs_conf_adv | 0.09714 | 0.06845 |
| first_pass_loss | 0.02983 | -0.001068 |
| last_pass_loss | 0.03091 | -0.0006262 |
| first_pass_grad_norm | 9.306 | 6.138 |
| last_pass_grad_norm | 8.297 | 5.4 |
| first_pass_clip_frac | 0 | 0 |
| last_pass_clip_frac | 0.03632 | 0.01899 |
| first_pass_kl | 0.00657 | 0.007874 |
| last_pass_kl | 0.008815 | 0.007609 |
| first_pass_cal_loss | 0 | 0 |
| last_pass_cal_loss | 0 | 0 |
| first_pass_kl_old | -5.618e-12 | 0 |
| last_pass_kl_old | 0.003292 | 0.002079 |
| first_pass_tis_mean_w | – | – |
| last_pass_tis_mean_w | – | – |
| first_pass_tis_capped_frac | – | – |
| last_pass_tis_capped_frac | – | – |
| first_pass_conf_loss | 0.002819 | 0.003196 |
| last_pass_conf_loss | 0.003488 | 0.003538 |
| first_pass_conf_clip_frac | 0 | 0 |
| last_pass_conf_clip_frac | 0.2824 | 0.2058 |
| first_pass_conf_kl | 0.07407 | 0.07964 |
| last_pass_conf_kl | 0.0819 | 0.0806 |
| sec_per_decision | 0.4692 | 0.497 |
| sec_per_decision_with_update | 0.9237 | 0.9354 |

- peak GPU memory: 34.49 GiB
- max sampling vs training log-prob diff: 3.513
- cal_loss is the brier loss of the rollout forecasts (logged also when alpha = 0); first/last_pass_cal_loss are the values inside the update (0 when alpha = 0)

## Log tail

```
{"batch": 162, "split": "train", "rollout_s": 417.41, "update_s": 449.59, "reasoning_tokens": 0, "gpu_peak_gb": 32.88, "decisions": 985, "sec_per_decision": 0.4237657377562547, "gen_s": 0.001, "score_s": 411.627, "env_s": 3.601, "prompt_s": 1.868, "mean_reasoning_tokens": 0.0, "mean_options": 19.391878172588832, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.7936708468159613, "mean_length": 30.78125, "mixed_groups": 2, "active_groups": 2, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8661218274111675, "mean_conf_hat": 0.8649598499891847, "conf_entropy": 1.5237374662237493, "conf_brier": 0.31693269035532995, "mean_abs_conf_adv": 0.10436780715601293, "sampling_vs_old_max_abs_logp_diff": 0.5907924175262451, "behavior_old_mean_abs_diff": 0.0548298092347135, "lr": 2e-06, "passes": [{"loss": 0.05577337093396295, "grad_norm": 12.5, "clip_frac": 0.0, "kl": 0.012769889113204067, "cal_loss": 0.0, "kl_old": -6.051232972120876e-11, "conf_loss": 0.004293936494462969, "conf_clip_frac": 0.0, "conf_kl": 0.09749748541029854}, {"loss": 0.05624623885461233, "grad_norm": 9.3125, "clip_frac": 0.04365482233502538, "kl": 0.015275981873881996, "cal_loss": 0.0, "kl_old": 0.0030190932569164916, "conf_loss": 0.004301783792215019, "conf_clip_frac": 0.22538071065989848, "conf_kl": 0.09513688163997397}]}
{"batch": 163, "split": "train", "rollout_s": 419.4, "update_s": 351.82, "reasoning_tokens": 0, "gpu_peak_gb": 32.16, "decisions": 739, "sec_per_decision": 0.5675233139559445, "gen_s": 0.001, "score_s": 413.152, "env_s": 4.236, "prompt_s": 1.748, "mean_reasoning_tokens": 0.0, "mean_options": 27.952638700947226, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.0, "mean_bonus": 0.9702162018476586, "mean_length": 23.09375, "mixed_groups": 0, "active_groups": 0, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8835047361299052, "mean_conf_hat": 0.879508050779496, "conf_entropy": 1.588336448646873, "conf_brier": 0.031559810554803794, "mean_abs_conf_adv": 0.035774291784168924, "sampling_vs_old_max_abs_logp_diff": 0.6385791301727295, "behavior_old_mean_abs_diff": 0.05051217174249496, "lr": 2e-06, "passes": [{"loss": 0.0031967264489196623, "grad_norm": 1.6953125, "clip_frac": 0.0, "kl": 0.0038556069831925987, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.003042502192641905, "conf_clip_frac": 0.0, "conf_kl": 0.08743397471404105}, {"loss": 0.003346319066686476, "grad_norm": 1.6171875, "clip_frac": 0.009472259810554804, "kl": 0.004828700640423915, "cal_loss": 0.0, "kl_old": 0.0006298880131867322, "conf_loss": 0.0031531710357981524, "conf_clip_frac": 0.15426251691474965, "conf_kl": 0.08017119614385321}]}
{"batch": 164, "split": "train", "rollout_s": 378.43, "update_s": 400.95, "reasoning_tokens": 0, "gpu_peak_gb": 34.43, "decisions": 840, "sec_per_decision": 0.45050908837999615, "gen_s": 0.002, "score_s": 367.159, "env_s": 4.794, "prompt_s": 2.215, "mean_reasoning_tokens": 0.0, "mean_options": 22.514285714285716, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.71875, "mean_return": 0.71875, "mean_bonus": 0.7655838077253839, "mean_length": 26.25, "mixed_groups": 1, "active_groups": 1, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8573690476190476, "mean_conf_hat": 0.8595101246178961, "conf_entropy": 1.6349379678786604, "conf_brier": 0.3014679761904762, "mean_abs_conf_adv": 0.09156402794745952, "sampling_vs_old_max_abs_logp_diff": 0.6176066398620605, "behavior_old_mean_abs_diff": 0.0584280867184742, "lr": 2e-06, "passes": [{"loss": -0.00790889574799536, "grad_norm": 9.3125, "clip_frac": 0.0, "kl": 0.0201832696397625, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.0021010815249411507, "conf_clip_frac": 0.0, "conf_kl": 0.08041474161661284}, {"loss": -0.006517158113428678, "grad_norm": 9.25, "clip_frac": 0.030952380952380953, "kl": 0.018263262307891156, "cal_loss": 0.0, "kl_old": 0.0028287606579916816, "conf_loss": 0.002468111787365501, "conf_clip_frac": 0.20476190476190476, "conf_kl": 0.08340554942972161}]}
{"batch": 165, "split": "train", "rollout_s": 333.18, "update_s": 271.9, "reasoning_tokens": 0, "gpu_peak_gb": 30.18, "decisions": 650, "sec_per_decision": 0.5125810421430148, "gen_s": 0.001, "score_s": 146.404, "env_s": 2.441, "prompt_s": 0.941, "mean_reasoning_tokens": 0.0, "mean_options": 20.226153846153846, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.625, "mean_return": 0.625, "mean_bonus": 0.7114516069940349, "mean_length": 20.3125, "mixed_groups": 2, "active_groups": 2, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8629384615384615, "mean_conf_hat": 0.8638211121917997, "conf_entropy": 1.5802979537278263, "conf_brier": 0.2844792307692308, "mean_abs_conf_adv": 0.09320912362800476, "sampling_vs_old_max_abs_logp_diff": 1.0028249025344849, "behavior_old_mean_abs_diff": 0.06333667259081825, "lr": 2e-06, "passes": [{"loss": -0.05390652932362627, "grad_norm": 12.75, "clip_frac": 0.0, "kl": 0.01451880478575579, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.004815792435181265, "conf_clip_frac": 0.0, "conf_kl": 0.10654076737520445}, {"loss": -0.054481605077739914, "grad_norm": 9.8125, "clip_frac": 0.033846153846153845, "kl": 0.014195624151811286, "cal_loss": 0.0, "kl_old": 0.0028258110009706937, "conf_loss": 0.004699448888871416, "conf_clip_frac": 0.2353846153846154, "conf_kl": 0.10837241114053091}]}
{"batch": 166, "split": "train", "rollout_s": 384.49, "update_s": 364.52, "reasoning_tokens": 0, "gpu_peak_gb": 34.26, "decisions": 752, "sec_per_decision": 0.5112889380531108, "gen_s": 0.001, "score_s": 362.47, "env_s": 3.653, "prompt_s": 1.677, "mean_reasoning_tokens": 0.0, "mean_options": 25.08377659574468, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.90625, "mean_return": 0.90625, "mean_bonus": 0.8858533073513496, "mean_length": 23.5, "mixed_groups": 1, "active_groups": 1, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8504255319148936, "mean_conf_hat": 0.8481483771852817, "conf_entropy": 1.6517556850445931, "conf_brier": 0.21790212765957448, "mean_abs_conf_adv": 0.07302899142296619, "sampling_vs_old_max_abs_logp_diff": 0.8642376661300659, "behavior_old_mean_abs_diff": 0.05983789967373473, "lr": 2e-06, "passes": [{"loss": 0.0642001642653156, "grad_norm": 6.1875, "clip_frac": 0.0, "kl": 0.0054851262946539634, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.004282484281532106, "conf_clip_frac": 0.0, "conf_kl": 0.09356712172426877}, {"loss": 0.06439528380485626, "grad_norm": 6.875, "clip_frac": 0.0199468085106383, "kl": 0.011851330953926032, "cal_loss": 0.0, "kl_old": 0.002812301621158072, "conf_loss": 0.004645325015019353, "conf_clip_frac": 0.2327127659574468, "conf_kl": 0.09484840940175421}]}
{"batch": 167, "split": "train", "rollout_s": 361.12, "update_s": 376.7, "reasoning_tokens": 0, "gpu_peak_gb": 30.94, "decisions": 927, "sec_per_decision": 0.38955455356174046, "gen_s": 0.002, "score_s": 353.704, "env_s": 4.979, "prompt_s": 2.158, "mean_reasoning_tokens": 0.0, "mean_options": 19.25242718446602, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.9375, "mean_return": 0.9375, "mean_bonus": 0.9176148290725994, "mean_length": 28.96875, "mixed_groups": 1, "active_groups": 1, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8512513484358145, "mean_conf_hat": 0.8472661844904819, "conf_entropy": 1.700729901533322, "conf_brier": 0.08232934196332255, "mean_abs_conf_adv": 0.06115725323566423, "sampling_vs_old_max_abs_logp_diff": 0.9018573760986328, "behavior_old_mean_abs_diff": 0.05632027746844202, "lr": 2e-06, "passes": [{"loss": -0.009406732135794016, "grad_norm": 9.125, "clip_frac": 0.0, "kl": 0.005951898606267174, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.0019117958776959654, "conf_clip_frac": 0.0, "conf_kl": 0.07317571891745601}, {"loss": -0.009091508738208631, "grad_norm": 8.1875, "clip_frac": 0.019417475728155338, "kl": 0.006408074446914266, "cal_loss": 0.0, "kl_old": 0.0015385171484921486, "conf_loss": 0.0022507224245202906, "conf_clip_frac": 0.209277238403452, "conf_kl": 0.07293316105611967}]}
{"batch": 168, "split": "train", "rollout_s": 426.15, "update_s": 412.0, "reasoning_tokens": 0, "gpu_peak_gb": 31.76, "decisions": 972, "sec_per_decision": 0.43842595055270095, "gen_s": 0.002, "score_s": 417.525, "env_s": 5.961, "prompt_s": 2.364, "mean_reasoning_tokens": 0.0, "mean_options": 20.102880658436213, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.90625, "mean_return": 0.90625, "mean_bonus": 0.8884754514028924, "mean_length": 30.375, "mixed_groups": 3, "active_groups": 3, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8446913580246913, "mean_conf_hat": 0.8429506275236446, "conf_entropy": 1.7203233072739788, "conf_brier": 0.12291213991769548, "mean_abs_conf_adv": 0.0660996644152304, "sampling_vs_old_max_abs_logp_diff": 0.9631247520446777, "behavior_old_mean_abs_diff": 0.061215836446176744, "lr": 2e-06, "passes": [{"loss": 0.014330247904752014, "grad_norm": 8.8125, "clip_frac": 0.0, "kl": 0.008885677003361752, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.0050815619919735155, "conf_clip_frac": 0.0, "conf_kl": 0.0832445395458491}, {"loss": 0.014660474264189816, "grad_norm": 8.1875, "clip_frac": 0.026748971193415638, "kl": 0.0077481882234901964, "cal_loss": 0.0, "kl_old": 0.001691511383763066, "conf_loss": 0.005475574489793189, "conf_clip_frac": 0.205761316872428, "conf_kl": 0.08360268173032312}]}
{"batch": 169, "split": "train", "rollout_s": 643.54, "update_s": 474.87, "reasoning_tokens": 0, "gpu_peak_gb": 32.95, "decisions": 960, "sec_per_decision": 0.6703497104346752, "gen_s": 0.003, "score_s": 632.144, "env_s": 7.223, "prompt_s": 3.808, "mean_reasoning_tokens": 0.0, "mean_options": 22.661458333333332, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.71875, "mean_return": 0.71875, "mean_bonus": 0.787216398632794, "mean_length": 30.0, "mixed_groups": 1, "active_groups": 1, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.7957708333333334, "mean_conf_hat": 0.7971236714414617, "conf_entropy": 1.8547528124000754, "conf_brier": 0.37630541666666667, "mean_abs_conf_adv": 0.13423087777407633, "sampling_vs_old_max_abs_logp_diff": 0.6529617309570312, "behavior_old_mean_abs_diff": 0.058469735274756324, "lr": 2e-06, "passes": [{"loss": 0.022047076611372063, "grad_norm": 11.5625, "clip_frac": 0.0, "kl": 0.01659929697659031, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.001413591199174391, "conf_clip_frac": 0.0, "conf_kl": 0.06648824209686717}, {"loss": 0.0230542969632328, "grad_norm": 9.5625, "clip_frac": 0.07395833333333333, "kl": 0.017017448426989025, "cal_loss": 0.0, "kl_old": 0.0060928711667656895, "conf_loss": 0.001999008014999859, "conf_clip_frac": 0.20104166666666667, "conf_kl": 0.07113332797818611}]}
{"batch": 170, "split": "train", "rollout_s": 326.5, "update_s": 274.05, "reasoning_tokens": 0, "gpu_peak_gb": 32.64, "decisions": 586, "sec_per_decision": 0.5571601630884633, "gen_s": 0.001, "score_s": 183.048, "env_s": 2.619, "prompt_s": 1.247, "mean_reasoning_tokens": 0.0, "mean_options": 22.96075085324232, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.0, "mean_bonus": 0.9574438472713244, "mean_length": 18.3125, "mixed_groups": 0, "active_groups": 0, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8554095563139932, "mean_conf_hat": 0.8539879992998813, "conf_entropy": 1.6341686208124693, "conf_brier": 0.04337935153583618, "mean_abs_conf_adv": 0.043645735085741086, "sampling_vs_old_max_abs_logp_diff": 0.7619156837463379, "behavior_old_mean_abs_diff": 0.053985503571750644, "lr": 2e-06, "passes": [{"loss": 0.00241751335107665, "grad_norm": 5.875, "clip_frac": 0.0, "kl": 0.00416767356433665, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.002250806425593055, "conf_clip_frac": 0.0, "conf_kl": 0.058345768343474685}, {"loss": 0.0024407721621457767, "grad_norm": 4.875, "clip_frac": 0.005119453924914676, "kl": 0.0030504131923506242, "cal_loss": 0.0, "kl_old": 0.0003372210081119993, "conf_loss": 0.0023187556384414165, "conf_clip_frac": 0.24914675767918087, "conf_kl": 0.059910180104373524}]}
{"batch": 170, "split": "val", "eval_s": 895.83, "episodes": 80, "win_rate": 0.5625, "mean_length": 36.975, "gpu_peak_gb": 24.04, "forecast_brier": null, "forecast_brier_const": null, "mean_forecast": null, "mean_forecast_logit": null, "forecast_auc": null, "forecast_auc_t0": null, "forecast_s_mean_win": null, "forecast_s_mean_lose": null, "conf_brier": 0.3923942272488608, "conf_brier_sampled": 0.40890121703853954, "conf_brier_const": 0.24262654398450062, "mean_conf_hat": 0.8214555311878573, "mean_conf": 0.8131304935767409, "conf_auc": 0.7014918096494224, "conf_auc_t0": 0.6384126984126984, "conf_entropy": 1.8038293204057856, "conf_saturation_sampled": 0.22379986477349562, "conf_offset": 0.4073243614785943, "conf_logloss": 1.0563028454245846, "conf_ece": 0.40732436147859447, "conf_auc_within": 0.5904429866525289, "conf_auc_t_only": 0.6973147897358597, "conf_auc_t_plus": 0.7565198958983478, "conf_auc_step_gain": 0.059205106162488086, "conf_saturation": 0.0, "decisions": 2958, "sec_per_decision": 0.3024404900069169, "gen_s": 0.004, "score_s": 875.046, "env_s": 13.297, "prompt_s": 5.591, "mean_reasoning_tokens": 0.0, "mean_options": 15.062542258282624, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:04<00:00,  4.93s/it]
Writing model shards: 100%|██████████| 1/1 [00:04<00:00,  4.93s/it]
{"batch": 171, "split": "train", "rollout_s": 311.41, "update_s": 264.13, "reasoning_tokens": 0, "gpu_peak_gb": 31.49, "decisions": 613, "sec_per_decision": 0.5080042215972701, "gen_s": 0.001, "score_s": 306.762, "env_s": 3.05, "prompt_s": 1.398, "mean_reasoning_tokens": 0.0, "mean_options": 22.39804241435563, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.0, "mean_bonus": 0.961432986001078, "mean_length": 19.15625, "mixed_groups": 0, "active_groups": 0, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8674877650897227, "mean_conf_hat": 0.861864282326597, "conf_entropy": 1.612180044023075, "conf_brier": 0.04007846655791191, "mean_abs_conf_adv": 0.04241711397516052, "sampling_vs_old_max_abs_logp_diff": 0.8920567035675049, "behavior_old_mean_abs_diff": 0.05039021585249562, "lr": 2e-06, "passes": [{"loss": 0.0012259042197477754, "grad_norm": 4.1875, "clip_frac": 0.0, "kl": 0.002828496799257972, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.001112764345137407, "conf_clip_frac": 0.0, "conf_kl": 0.05270093167228874}, {"loss": 0.0012168720173271197, "grad_norm": 3.140625, "clip_frac": 0.008156606851549755, "kl": 0.0026314584460359015, "cal_loss": 0.0, "kl_old": 0.0009087811286453321, "conf_loss": 0.0011116136746416316, "conf_clip_frac": 0.18270799347471453, "conf_kl": 0.05376013848406018}]}
{"batch": 172, "split": "train", "rollout_s": 422.7, "update_s": 402.93, "reasoning_tokens": 0, "gpu_peak_gb": 32.72, "decisions": 864, "sec_per_decision": 0.4892372580038177, "gen_s": 0.003, "score_s": 315.8, "env_s": 4.779, "prompt_s": 2.282, "mean_reasoning_tokens": 0.0, "mean_options": 22.16087962962963, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.8125, "mean_return": 0.8125, "mean_bonus": 0.8416635609465959, "mean_length": 27.0, "mixed_groups": 2, "active_groups": 2, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8264699074074074, "mean_conf_hat": 0.8361308219418604, "conf_entropy": 1.7141284680583893, "conf_brier": 0.21845150462962962, "mean_abs_conf_adv": 0.0872049968680488, "sampling_vs_old_max_abs_logp_diff": 0.6578125953674316, "behavior_old_mean_abs_diff": 0.06411433615336284, "lr": 2e-06, "passes": [{"loss": 0.009335134095522335, "grad_norm": 8.875, "clip_frac": 0.0, "kl": 0.014322422913931036, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.0024904183125897816, "conf_clip_frac": 0.0, "conf_kl": 0.0773749390675969}, {"loss": 0.011800346763379821, "grad_norm": 8.8125, "clip_frac": 0.03819444444444445, "kl": 0.012473342073498903, "cal_loss": 0.0, "kl_old": 0.004400530623065101, "conf_loss": 0.003271665599712037, "conf_clip_frac": 0.22800925925925927, "conf_kl": 0.07811122879163453}]}
{"batch": 173, "split": "train", "rollout_s": 300.53, "update_s": 278.5, "reasoning_tokens": 0, "gpu_peak_gb": 31.19, "decisions": 600, "sec_per_decision": 0.500890797773997, "gen_s": 0.001, "score_s": 295.574, "env_s": 3.396, "prompt_s": 1.347, "mean_reasoning_tokens": 0.0, "mean_options": 25.893333333333334, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.0, "mean_bonus": 0.9637723375822368, "mean_length": 18.75, "mixed_groups": 0, "active_groups": 0, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8736833333333334, "mean_conf_hat": 0.87272280844138, "conf_entropy": 1.542929606593998, "conf_brier": 0.03595516666666667, "mean_abs_conf_adv": 0.03969776356523429, "sampling_vs_old_max_abs_logp_diff": 0.5446779727935791, "behavior_old_mean_abs_diff": 0.04641096781103746, "lr": 2e-06, "passes": [{"loss": 0.0031010748699884516, "grad_norm": 1.859375, "clip_frac": 0.0, "kl": 0.00011643087001223305, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.0030964176288250655, "conf_clip_frac": 0.0, "conf_kl": 0.07985038051724823}, {"loss": 0.0032698585930432955, "grad_norm": 2.0625, "clip_frac": 0.0, "kl": 8.231223021682936e-05, "cal_loss": 0.0, "kl_old": 1.721302668253581e-05, "conf_loss": 0.00326656612915599, "conf_clip_frac": 0.165, "conf_kl": 0.08527355607795088}]}
{"batch": 174, "split": "train", "rollout_s": 382.13, "update_s": 305.28, "reasoning_tokens": 0, "gpu_peak_gb": 32.55, "decisions": 655, "sec_per_decision": 0.5833976632766141, "gen_s": 0.001, "score_s": 221.854, "env_s": 3.059, "prompt_s": 1.211, "mean_reasoning_tokens": 0.0, "mean_options": 24.35267175572519, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.90625, "mean_return": 0.90625, "mean_bonus": 0.8870885505733109, "mean_length": 20.46875, "mixed_groups": 2, "active_groups": 2, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8650381679389313, "mean_conf_hat": 0.87378890484138, "conf_entropy": 1.5595207389891972, "conf_brier": 0.08727480916030535, "mean_abs_conf_adv": 0.05470214505912933, "sampling_vs_old_max_abs_logp_diff": 0.6377906799316406, "behavior_old_mean_abs_diff": 0.05753750051203245, "lr": 2e-06, "passes": [{"loss": -0.040028600793561964, "grad_norm": 6.09375, "clip_frac": 0.0, "kl": 0.008194542769422334, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.00441158242136197, "conf_clip_frac": 0.0, "conf_kl": 0.07796700709233262}, {"loss": -0.04068426383878432, "grad_norm": 5.53125, "clip_frac": 0.010687022900763359, "kl": 0.008043898732343277, "cal_loss": 0.0, "kl_old": 0.0012278764302493961, "conf_loss": 0.004531227471034072, "conf_clip_frac": 0.21374045801526717, "conf_kl": 0.0851835944476082}]}
{"batch": 175, "split": "train", "rollout_s": 494.99, "update_s": 359.6, "reasoning_tokens": 0, "gpu_peak_gb": 32.76, "decisions": 783, "sec_per_decision": 0.6321738588398901, "gen_s": 0.002, "score_s": 231.831, "env_s": 4.301, "prompt_s": 1.948, "mean_reasoning_tokens": 0.0, "mean_options": 23.784163473818648, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.7824448456727571, "mean_length": 24.46875, "mixed_groups": 0, "active_groups": 0, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.866934865900383, "mean_conf_hat": 0.8702041423980432, "conf_entropy": 1.5653064456835266, "conf_brier": 0.321537803320562, "mean_abs_conf_adv": 0.09812592738684199, "sampling_vs_old_max_abs_logp_diff": 0.7941803932189941, "behavior_old_mean_abs_diff": 0.06040542543183041, "lr": 2e-06, "passes": [{"loss": 0.006429352396210675, "grad_norm": 8.4375, "clip_frac": 0.0, "kl": 0.008583686811963288, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.006086004937259304, "conf_clip_frac": 0.0, "conf_kl": 0.09176150414474418}, {"loss": 0.006861012217825646, "grad_norm": 7.28125, "clip_frac": 0.021711366538952746, "kl": 0.008180672948236148, "cal_loss": 0.0, "kl_old": 0.002662262012218607, "conf_loss": 0.006533785338262987, "conf_clip_frac": 0.1966794380587484, "conf_kl": 0.08969656579428792}]}
{"batch": 176, "split": "train", "rollout_s": 393.38, "update_s": 421.0, "reasoning_tokens": 0, "gpu_peak_gb": 32.36, "decisions": 1009, "sec_per_decision": 0.3898741901216233, "gen_s": 0.002, "score_s": 291.248, "env_s": 4.18, "prompt_s": 1.707, "mean_reasoning_tokens": 0.0, "mean_options": 17.777998017839444, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5625, "mean_return": 0.5625, "mean_bonus": 0.6708707247212089, "mean_length": 31.53125, "mixed_groups": 3, "active_groups": 3, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8348761149653122, "mean_conf_hat": 0.8377337960190803, "conf_entropy": 1.7243537866058292, "conf_brier": 0.3507081268582755, "mean_abs_conf_adv": 0.10839969254954004, "sampling_vs_old_max_abs_logp_diff": 1.2584649324417114, "behavior_old_mean_abs_diff": 0.07101139831088257, "lr": 2e-06, "passes": [{"loss": -0.005140223968510327, "grad_norm": 11.625, "clip_frac": 0.0, "kl": 0.014185124378668028, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.0011020467324556193, "conf_clip_frac": 0.0, "conf_kl": 0.08071369921421818}, {"loss": -0.004609118954078895, "grad_norm": 8.6875, "clip_frac": 0.03964321110009911, "kl": 0.013316223690461454, "cal_loss": 0.0, "kl_old": 0.0035670789547552558, "conf_loss": 0.0012218587485222088, "conf_clip_frac": 0.22893954410307235, "conf_kl": 0.08293267360325357}]}
{"batch": 177, "split": "train", "rollout_s": 430.38, "update_s": 353.27, "reasoning_tokens": 0, "gpu_peak_gb": 32.54, "decisions": 786, "sec_per_decision": 0.5475569462958183, "gen_s": 0.001, "score_s": 194.006, "env_s": 2.407, "prompt_s": 1.027, "mean_reasoning_tokens": 0.0, "mean_options": 21.104325699745548, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.84375, "mean_return": 0.84375, "mean_bonus": 0.8518572950758669, "mean_length": 24.5625, "mixed_groups": 1, "active_groups": 1, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8382697201017811, "mean_conf_hat": 0.8361643647708865, "conf_entropy": 1.7258255292134899, "conf_brier": 0.23251323155216286, "mean_abs_conf_adv": 0.08632469659964863, "sampling_vs_old_max_abs_logp_diff": 0.9561319351196289, "behavior_old_mean_abs_diff": 0.06670903378373519, "lr": 2e-06, "passes": [{"loss": 0.013920057741046321, "grad_norm": 6.65625, "clip_frac": 0.0, "kl": 0.01910655748297363, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.00568898128796036, "conf_clip_frac": 0.0, "conf_kl": 0.10170707612336345}, {"loss": 0.01425996492213244, "grad_norm": 6.25, "clip_frac": 0.027989821882951654, "kl": 0.018687519530347946, "cal_loss": 0.0, "kl_old": 0.004099878646035231, "conf_loss": 0.006250482617758735, "conf_clip_frac": 0.20865139949109415, "conf_kl": 0.10646818958341839}]}
{"batch": 178, "split": "train", "rollout_s": 432.37, "update_s": 359.16, "reasoning_tokens": 0, "gpu_peak_gb": 32.0, "decisions": 837, "sec_per_decision": 0.5165662919321368, "gen_s": 0.001, "score_s": 247.792, "env_s": 4.13, "prompt_s": 1.8, "mean_reasoning_tokens": 0.0, "mean_options": 21.272401433691755, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.78125, "mean_return": 0.78125, "mean_bonus": 0.812218991842249, "mean_length": 26.15625, "mixed_groups": 1, "active_groups": 1, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8706810035842294, "mean_conf_hat": 0.8645963816175756, "conf_entropy": 1.6150106962818829, "conf_brier": 0.23707909199522104, "mean_abs_conf_adv": 0.07810087507033305, "sampling_vs_old_max_abs_logp_diff": 1.2738909721374512, "behavior_old_mean_abs_diff": 0.05983842309547126, "lr": 2e-06, "passes": [{"loss": -0.003494574835883668, "grad_norm": 4.875, "clip_frac": 0.0, "kl": 0.006511097131850765, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.004193588869163989, "conf_clip_frac": 0.0, "conf_kl": 0.09288349508129531}, {"loss": -0.0031320177171672015, "grad_norm": 3.578125, "clip_frac": 0.015531660692951015, "kl": 0.007604969101063682, "cal_loss": 0.0, "kl_old": 0.0016315741066152193, "conf_loss": 0.004643295525482927, "conf_clip_frac": 0.19474313022700118, "conf_kl": 0.08829516662376645}]}
{"batch": 179, "split": "train", "rollout_s": 228.81, "update_s": 281.57, "reasoning_tokens": 0, "gpu_peak_gb": 30.52, "decisions": 790, "sec_per_decision": 0.28962689683407167, "gen_s": 0.002, "score_s": 221.904, "env_s": 4.873, "prompt_s": 1.79, "mean_reasoning_tokens": 0.0, "mean_options": 15.131645569620254, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.0, "mean_bonus": 0.9601880763614485, "mean_length": 24.6875, "mixed_groups": 0, "active_groups": 0, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8536708860759493, "mean_conf_hat": 0.849403419492836, "conf_entropy": 1.6734967533160212, "conf_brier": 0.04591746835443038, "mean_abs_conf_adv": 0.049491140036656577, "sampling_vs_old_max_abs_logp_diff": 0.6474819183349609, "behavior_old_mean_abs_diff": 0.05012174453442576, "lr": 2e-06, "passes": [{"loss": 0.0029847348127560736, "grad_norm": 5.59375, "clip_frac": 0.0, "kl": 0.002575736751796935, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.002881705347249408, "conf_clip_frac": 0.0, "conf_kl": 0.07944344562541529}, {"loss": 0.0034542914873725294, "grad_norm": 5.34375, "clip_frac": 0.02278481012658228, "kl": 0.0031824395537175705, "cal_loss": 0.0, "kl_old": 0.0017665910569927361, "conf_loss": 0.0033269938978151004, "conf_clip_frac": 0.27341772151898736, "conf_kl": 0.07669773807067343}]}
{"batch": 180, "split": "train", "rollout_s": 334.96, "update_s": 266.7, "reasoning_tokens": 0, "gpu_peak_gb": 32.55, "decisions": 572, "sec_per_decision": 0.5855867587603055, "gen_s": 0.001, "score_s": 329.848, "env_s": 3.46, "prompt_s": 1.442, "mean_reasoning_tokens": 0.0, "mean_options": 25.566433566433567, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.0, "mean_bonus": 0.9651119152217046, "mean_length": 17.875, "mixed_groups": 0, "active_groups": 0, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.8702972027972028, "mean_conf_hat": 0.8635025972276905, "conf_entropy": 1.5682022750820597, "conf_brier": 0.03638793706293706, "mean_abs_conf_adv": 0.04000106347036405, "sampling_vs_old_max_abs_logp_diff": 0.5284563899040222, "behavior_old_mean_abs_diff": 0.05146820054319387, "lr": 2e-06, "passes": [{"loss": 0.0009876433267379525, "grad_norm": 3.171875, "clip_frac": 0.0, "kl": 0.002315497021303963, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.0008950234407336666, "conf_clip_frac": 0.0, "conf_kl": 0.06195795275496328}, {"loss": 0.0013007107876461532, "grad_norm": 3.3125, "clip_frac": 0.005244755244755245, "kl": 0.001892049296650044, "cal_loss": 0.0, "kl_old": 0.0005039570631680789, "conf_loss": 0.0012250288302055878, "conf_clip_frac": 0.1660839160839161, "conf_kl": 0.05953222830183026}]}
{"batch": 180, "split": "val", "eval_s": 852.05, "episodes": 80, "win_rate": 0.6, "mean_length": 37.325, "gpu_peak_gb": 24.05, "forecast_brier": null, "forecast_brier_const": null, "mean_forecast": null, "mean_forecast_logit": null, "forecast_auc": null, "forecast_auc_t0": null, "forecast_s_mean_win": null, "forecast_s_mean_lose": null, "conf_brier": 0.3676632274014557, "conf_brier_sampled": 0.38514008707300734, "conf_brier_const": 0.24757643281955669, "mean_conf_hat": 0.8239529016818172, "mean_conf": 0.8151540522438044, "conf_auc": 0.7220314028920378, "conf_auc_t0": 0.5784505208333334, "conf_entropy": 1.7718109134914846, "conf_saturation_sampled": 0.22337575351640993, "conf_offset": 0.37318264046279515, "conf_logloss": 0.9947518332901374, "conf_ece": 0.37318264046279503, "conf_auc_within": 0.5885425461291265, "conf_auc_t_only": 0.7010294730547603, "conf_auc_t_plus": 0.7695443590765774, "conf_auc_step_gain": 0.0685148860218171, "conf_saturation": 0.0, "decisions": 2986, "sec_per_decision": 0.2849869474978233, "gen_s": 0.003, "score_s": 832.024, "env_s": 12.636, "prompt_s": 5.417, "mean_reasoning_tokens": 0.0, "mean_options": 15.147019423978566, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.01s/it]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.01s/it]
finished 2026-11-29T04:12:36-05:00, wall time 107101 s
```

## Executor notes

_(executor: deviations from the issue, problems met, your reading of the results, open questions)_
