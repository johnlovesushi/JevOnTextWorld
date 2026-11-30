# E0015g5-C2toC4r-cont: E0015 E0015g5-C2toC4r-cont

- commit: `82fe479f92954b27a037325231c18ff89c7a957f` on `exp/E0015-calibration-channels`
- host: kn082, device: NVIDIA L40S, torch 2.14.1, transformers 5.22.2
- started: 2026-11-28T05:24:07-0500; report generated: 2026-11-29T22:09:41-0500
- run dir: `runs/E0015g5-C2toC4r-cont`
- progress: 160 / 180 batches
- model: `runs/E0015g5-C2toC4r/checkpoints/batch0020`, seed 17, eval seeds [17, 23]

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

- incomplete: 160 of 180 batches
- sampling vs training log-prob max diff 7.42 > 0.05 (rollouts are off-policy by that much)

## Validation

| batch | win rate | forecast Brier | constant-forecast Brier w(1-w) | mean p_t | mean length | episodes | eval s |
|---|---|---|---|---|---|---|---|
| 30 | 0.375 | – | – | – | 37.62 | 80 | 348.1 |
| 40 | 0.3875 | – | – | – | 36.4 | 80 | 379.6 |
| 50 | 0.3875 | – | – | – | 35.1 | 80 | 391.6 |
| 60 | 0.375 | – | – | – | 38.48 | 80 | 363.5 |
| 70 | 0.4 | – | – | – | 37.33 | 80 | 348.4 |
| 80 | 0.3875 | – | – | – | 34.73 | 80 | 349.1 |
| 90 | 0.4 | – | – | – | 35.12 | 80 | 360.4 |
| 100 | 0.4 | – | – | – | 39.8 | 80 | 406.6 |
| 110 | 0.3875 | – | – | – | 39.26 | 80 | 394.6 |
| 120 | 0.4 | – | – | – | 38.2 | 80 | 358.7 |
| 130 | 0.4 | – | – | – | 36.67 | 80 | 356.3 |
| 140 | 0.4 | – | – | – | 37.98 | 80 | 357.4 |
| 150 | 0.425 | – | – | – | 38.31 | 80 | 381.7 |
| 160 | 0.4 | – | – | – | 37.29 | 80 | 407.3 |
| 170 | 0.4 | – | – | – | 38.65 | 80 | 380.9 |
| 180 | 0.4 | – | – | – | 38.48 | 80 | 356.8 |

Verbal confidence during validation (c-hat = sum_m pi^c(m) v_m per decision; Brier and AUC of c-hat against z; entropy of pi^c in nats; the last six columns as for p_t):

| batch | Brier | const Brier | mean c-hat | AUC | AUC t0 | entropy | offset | log loss | ECE | AUC within | AUC gain over t | saturation |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 30 | 0.2821 | 0.1493 | 0.5877 | 0.8417 | 0.6473 | 1.995 | 0.405 | 0.7819 | 0.405 | 0.5013 | 0.1048 | 0 |
| 40 | 0.2559 | 0.1574 | 0.5697 | 0.8642 | 0.6669 | 1.995 | 0.3739 | 0.7178 | 0.3739 | 0.5117 | 0.1158 | 0 |
| 50 | 0.2321 | 0.1626 | 0.5498 | 0.872 | 0.6662 | 2.01 | 0.3454 | 0.6648 | 0.3454 | 0.5073 | 0.1243 | 0 |
| 60 | 0.2465 | 0.1476 | 0.5551 | 0.8657 | 0.6507 | 2.002 | 0.3751 | 0.696 | 0.3751 | – | 0.1131 | 0 |
| 70 | 0.2169 | 0.1592 | 0.5286 | 0.8832 | 0.6562 | 1.981 | 0.33 | 0.6268 | 0.3309 | – | 0.1252 | 0 |
| 80 | 0.2187 | 0.162 | 0.5404 | 0.8876 | 0.7209 | 1.968 | 0.337 | 0.635 | 0.337 | 0.533 | 0.1348 | 0 |
| 90 | 0.2105 | 0.1657 | 0.5328 | 0.8968 | 0.6901 | 1.906 | 0.3232 | 0.6174 | 0.3232 | – | 0.1343 | 0 |
| 100 | 0.2224 | 0.15 | 0.5327 | 0.8848 | 0.6302 | 1.95 | 0.3489 | 0.6397 | 0.3489 | – | 0.1174 | 0 |
| 110 | 0.2633 | 0.1479 | 0.5824 | 0.8809 | 0.6419 | 1.948 | 0.4018 | 0.7333 | 0.4018 | 0.4984 | 0.1163 | 0.0006367 |
| 120 | 0.2282 | 0.1548 | 0.5543 | 0.8998 | 0.638 | 1.978 | 0.3629 | 0.6525 | 0.3629 | – | 0.1251 | 0.0006545 |
| 130 | 0.2241 | 0.1604 | 0.5523 | 0.9057 | 0.638 | 1.994 | 0.3515 | 0.6408 | 0.3529 | – | 0.1303 | 0 |
| 140 | 0.2373 | 0.1555 | 0.5638 | 0.8986 | 0.6536 | 1.98 | 0.3713 | 0.6696 | 0.3719 | – | 0.1247 | 0 |
| 150 | 0.2231 | 0.1623 | 0.5554 | 0.9093 | 0.6957 | 1.961 | 0.3515 | 0.6377 | 0.3534 | – | 0.1246 | 0 |
| 160 | 0.2065 | 0.1585 | 0.5261 | 0.9027 | 0.6445 | 1.948 | 0.3286 | 0.6033 | 0.3292 | – | 0.1296 | 0 |
| 170 | 0.2037 | 0.155 | 0.5194 | 0.9033 | 0.6719 | 1.986 | 0.3276 | 0.5973 | 0.3279 | – | 0.1259 | 0 |
| 180 | 0.2524 | 0.1543 | 0.5864 | 0.9003 | 0.6589 | 1.866 | 0.3956 | 0.7126 | 0.3956 | – | 0.1257 | 0.003249 |

Sampling during validation (seconds are totals for the evaluation; the reasoning columns are the mean token count and the fractions ending with the answer prefix / EOS / the token cap):

| batch | s / decision | gen s | score s | env s | prompt s | reasoning tokens | answer | eos | cap | mean options |
|---|---|---|---|---|---|---|---|---|---|---|
| 30 | 0.1154 | 0.003 | 295.4 | 6.804 | 2.525 | 0 | – | – | – | – | 10.99 |
| 40 | 0.1301 | 0.002 | 283.3 | 5.908 | 2.262 | 0 | – | – | – | – | 11.43 |
| 50 | 0.1391 | 0.003 | 276.2 | 5.942 | 2.179 | 0 | – | – | – | – | 11.47 |
| 60 | 0.1179 | 0.003 | 302 | 6.93 | 2.648 | 0 | – | – | – | – | 10.89 |
| 70 | 0.1163 | 0.003 | 306.2 | 6.412 | 2.316 | 0 | – | – | – | – | 11.44 |
| 80 | 0.1253 | 0.002 | 268.5 | 5.482 | 2.062 | 0 | – | – | – | – | 11.08 |
| 90 | 0.128 | 0.002 | 249 | 5.846 | 2.023 | 0 | – | – | – | – | 11.44 |
| 100 | 0.1273 | 0.003 | 313.3 | 7.071 | 2.661 | 0 | – | – | – | – | 11.25 |
| 110 | 0.1252 | 0.003 | 345.3 | 7.137 | 2.798 | 0 | – | – | – | – | 11.48 |
| 120 | 0.117 | 0.003 | 283 | 6.605 | 2.449 | 0 | – | – | – | – | 11.01 |
| 130 | 0.1212 | 0.003 | 286.2 | 6.297 | 2.384 | 0 | – | – | – | – | 11.21 |
| 140 | 0.1174 | 0.003 | 291.1 | 6.635 | 2.355 | 0 | – | – | – | – | 11.28 |
| 150 | 0.1243 | 0.003 | 303.8 | 6.621 | 2.529 | 0 | – | – | – | – | 11.39 |
| 160 | 0.1363 | 0.002 | 260 | 5.817 | 2.105 | 0 | – | – | – | – | 11.45 |
| 170 | 0.1229 | 0.003 | 349.6 | 7.213 | 2.741 | 0 | – | – | – | – | 11.53 |
| 180 | 0.1157 | 0.003 | 345.5 | 7.282 | 2.723 | 0 | – | – | – | – | 11.06 |

## Training (mean over the first and last 10 batches)

| metric | first [21, 30] | last [171, 180] |
|---|---|---|
| win_rate | 0.4594 | 0.5312 |
| mean_return | 0.4594 | 0.5312 |
| mean_bonus | 0.6775 | 0.7653 |
| mixed_groups | 0.8 | 0.2 |
| active_groups | 0.8 | 0.2 |
| mean_length | 34.65 | 34.15 |
| mean_forecast | – | – |
| mean_forecast_logit | – | – |
| cal_loss | – | – |
| platt_a | – | – |
| platt_b | – | – |
| decisions | 1109 | 1093 |
| reasoning_tokens | 0 | 0 |
| rollout_s | 220.7 | 216.9 |
| update_s | 176.3 | 190.5 |
| gen_s | 0.001 | 0.0009 |
| score_s | 113.5 | 120.9 |
| env_s | 2.836 | 2.439 |
| prompt_s | 0.807 | 0.9615 |
| mean_reasoning_tokens | 0 | 0 |
| reasoning_end_answer | – | – |
| reasoning_end_eos | – | – |
| reasoning_end_cap | – | – |
| reasoning_end_cap_in_think | – | – |
| mean_options | 15.13 | 13.84 |
| behavior_old_mean_abs_diff | 0.05584 | 0.05329 |
| lr | 2e-06 | 2e-06 |
| mean_conf | 0.6369 | 0.5902 |
| mean_conf_hat | 0.6346 | 0.5913 |
| conf_entropy | 1.962 | 1.886 |
| conf_brier | 0.3029 | 0.2558 |
| mean_abs_conf_adv | 0.1756 | 0.1857 |
| first_pass_loss | 0.01872 | 0.02078 |
| last_pass_loss | 0.3406 | 0.02082 |
| first_pass_grad_norm | 22.48 | 37.19 |
| last_pass_grad_norm | 3372 | 21.53 |
| first_pass_clip_frac | 0 | 0 |
| last_pass_clip_frac | 0.03561 | 0.04249 |
| first_pass_kl | 0.01379 | 0.05784 |
| last_pass_kl | 8.038 | 0.03765 |
| first_pass_cal_loss | 0 | 0 |
| last_pass_cal_loss | 0 | 0 |
| first_pass_kl_old | 0 | 0 |
| last_pass_kl_old | 0.007129 | 0.01339 |
| first_pass_tis_mean_w | – | – |
| last_pass_tis_mean_w | – | – |
| first_pass_tis_capped_frac | – | – |
| last_pass_tis_capped_frac | – | – |
| first_pass_conf_loss | 0.01365 | 0.0209 |
| last_pass_conf_loss | 0.01409 | 0.02143 |
| first_pass_conf_clip_frac | 0 | 0 |
| last_pass_conf_clip_frac | 0.2394 | 0.1805 |
| first_pass_conf_kl | 0.3445 | 0.5395 |
| last_pass_conf_kl | 0.3439 | 0.5303 |
| sec_per_decision | 0.1991 | 0.1985 |
| sec_per_decision_with_update | 0.3581 | 0.3728 |

- peak GPU memory: 34.42 GiB
- max sampling vs training log-prob diff: 7.423
- cal_loss is the brier loss of the rollout forecasts (logged also when alpha = 0); first/last_pass_cal_loss are the values inside the update (0 when alpha = 0)

## Log tail

```
{"batch": 162, "split": "train", "rollout_s": 219.02, "update_s": 197.89, "reasoning_tokens": 0, "gpu_peak_gb": 32.87, "decisions": 901, "sec_per_decision": 0.24308267735217706, "gen_s": 0.001, "score_s": 202.974, "env_s": 1.906, "prompt_s": 1.055, "mean_reasoning_tokens": 0.0, "mean_options": 19.23418423973363, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.46875, "mean_return": 0.46875, "mean_bonus": 0.7204992370957201, "mean_length": 28.15625, "mixed_groups": 1, "active_groups": 1, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.6209100998890122, "mean_conf_hat": 0.6191932011891004, "conf_entropy": 1.896841534161674, "conf_brier": 0.2620577136514983, "mean_abs_conf_adv": 0.1894565980560962, "sampling_vs_old_max_abs_logp_diff": 1.3996204733848572, "behavior_old_mean_abs_diff": 0.05503290056917844, "lr": 2e-06, "passes": [{"loss": 0.03599167448578555, "grad_norm": 11.25, "clip_frac": 0.0, "kl": 0.05280672162620374, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.03372237125074662, "conf_clip_frac": 0.0, "conf_kl": 0.925719273393532}, {"loss": 0.03690954867680318, "grad_norm": 13.9375, "clip_frac": 0.05216426193118757, "kl": 0.07489975796638038, "cal_loss": 0.0, "kl_old": 0.013341138749223174, "conf_loss": 0.03422848518665944, "conf_clip_frac": 0.21753607103218647, "conf_kl": 0.9348957628789503}]}
{"batch": 163, "split": "train", "rollout_s": 216.34, "update_s": 207.81, "reasoning_tokens": 0, "gpu_peak_gb": 32.15, "decisions": 1328, "sec_per_decision": 0.16290559556828924, "gen_s": 0.001, "score_s": 193.442, "env_s": 1.714, "prompt_s": 0.807, "mean_reasoning_tokens": 0.0, "mean_options": 12.343373493975903, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.8633780438398185, "mean_length": 41.5, "mixed_groups": 0, "active_groups": 0, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.5056174698795181, "mean_conf_hat": 0.5138852007499323, "conf_entropy": 1.8463895039199498, "conf_brier": 0.15280617469879518, "mean_abs_conf_adv": 0.12787012179768803, "sampling_vs_old_max_abs_logp_diff": 0.9240336418151855, "behavior_old_mean_abs_diff": 0.05376049505626342, "lr": 2e-06, "passes": [{"loss": 0.013619996757405772, "grad_norm": 19.5, "clip_frac": 0.0, "kl": 0.0024012421124294143, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.013523947077551668, "conf_clip_frac": 0.0, "conf_kl": 0.33878220015488686}, {"loss": 0.013959997666584734, "grad_norm": 18.125, "clip_frac": 0.021837349397590362, "kl": 0.0032976742603829366, "cal_loss": 0.0, "kl_old": 0.007901614778731242, "conf_loss": 0.013828090676298643, "conf_clip_frac": 0.1430722891566265, "conf_kl": 0.33836440752611874}]}
{"batch": 164, "split": "train", "rollout_s": 262.21, "update_s": 202.32, "reasoning_tokens": 0, "gpu_peak_gb": 34.42, "decisions": 1275, "sec_per_decision": 0.2056547639884201, "gen_s": 0.0, "score_s": 45.276, "env_s": 1.197, "prompt_s": 0.317, "mean_reasoning_tokens": 0.0, "mean_options": 10.804705882352941, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.25, "mean_return": 0.25, "mean_bonus": 0.6682289702065907, "mean_length": 39.84375, "mixed_groups": 0, "active_groups": 0, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.527035294117647, "mean_conf_hat": 0.5221632009725298, "conf_entropy": 2.021898568774432, "conf_brier": 0.29298549019607845, "mean_abs_conf_adv": 0.20476975477057152, "sampling_vs_old_max_abs_logp_diff": 0.9061019420623779, "behavior_old_mean_abs_diff": 0.03914488161481784, "lr": 2e-06, "passes": [{"loss": 0.027131987314660932, "grad_norm": 11.1875, "clip_frac": 0.0, "kl": 0.011286521437327487, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.0266805264618597, "conf_clip_frac": 0.0, "conf_kl": 0.6837329825472782}, {"loss": 0.027780710077252024, "grad_norm": 10.375, "clip_frac": 0.022745098039215685, "kl": 0.018635010880426107, "cal_loss": 0.0, "kl_old": 0.0033117725334915462, "conf_loss": 0.027035309642315042, "conf_clip_frac": 0.1952941176470588, "conf_kl": 0.6795070817148536}]}
{"batch": 165, "split": "train", "rollout_s": 170.28, "update_s": 103.47, "reasoning_tokens": 0, "gpu_peak_gb": 30.06, "decisions": 548, "sec_per_decision": 0.31073422109993704, "gen_s": 0.0, "score_s": 7.366, "env_s": 0.99, "prompt_s": 0.062, "mean_reasoning_tokens": 0.0, "mean_options": 19.715328467153284, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.25, "mean_return": 0.25, "mean_bonus": 0.5641254844426102, "mean_length": 17.125, "mixed_groups": 0, "active_groups": 0, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.7001824817518248, "mean_conf_hat": 0.6829287684077033, "conf_entropy": 1.8081838351916257, "conf_brier": 0.40869525547445257, "mean_abs_conf_adv": 0.20216429520806242, "sampling_vs_old_max_abs_logp_diff": 0.5514161586761475, "behavior_old_mean_abs_diff": 0.04714798325041475, "lr": 2e-06, "passes": [{"loss": 0.03284240131665683, "grad_norm": 14.375, "clip_frac": 0.0, "kl": 0.0054965323714870834, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.032622540027887226, "conf_clip_frac": 0.0, "conf_kl": 0.6111631032714345}, {"loss": 0.033702620312137554, "grad_norm": 13.625, "clip_frac": 0.014598540145985401, "kl": 0.018133418090678834, "cal_loss": 0.0, "kl_old": 0.0010447169307374606, "conf_loss": 0.03297728364350405, "conf_clip_frac": 0.145985401459854, "conf_kl": 0.6056754559507237}]}
{"batch": 166, "split": "train", "rollout_s": 264.95, "update_s": 205.23, "reasoning_tokens": 0, "gpu_peak_gb": 34.25, "decisions": 1202, "sec_per_decision": 0.22042169606626133, "gen_s": 0.001, "score_s": 261.636, "env_s": 2.081, "prompt_s": 1.019, "mean_reasoning_tokens": 0.0, "mean_options": 13.455074875207986, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.8566916874562325, "mean_length": 37.5625, "mixed_groups": 0, "active_groups": 0, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.5029617304492513, "mean_conf_hat": 0.5105640424336076, "conf_entropy": 1.8516205389118428, "conf_brier": 0.15670266222961732, "mean_abs_conf_adv": 0.12338841802632243, "sampling_vs_old_max_abs_logp_diff": 1.1353442668914795, "behavior_old_mean_abs_diff": 0.06113815298508008, "lr": 2e-06, "passes": [{"loss": 0.019300171178429082, "grad_norm": 21.0, "clip_frac": 0.0, "kl": 0.00565175005032797, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.01907410117368613, "conf_clip_frac": 0.0, "conf_kl": 0.44205767862019746}, {"loss": 0.020291519553779835, "grad_norm": 19.625, "clip_frac": 0.04492512479201331, "kl": 0.01022358568359599, "cal_loss": 0.0, "kl_old": 0.0038073160584873446, "conf_loss": 0.019882576144539144, "conf_clip_frac": 0.129783693843594, "conf_kl": 0.4439900381012518}]}
{"batch": 167, "split": "train", "rollout_s": 108.41, "update_s": 162.33, "reasoning_tokens": 0, "gpu_peak_gb": 30.61, "decisions": 1109, "sec_per_decision": 0.0977586637863283, "gen_s": 0.0, "score_s": 69.626, "env_s": 1.49, "prompt_s": 0.443, "mean_reasoning_tokens": 0.0, "mean_options": 8.731289449954915, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.34375, "mean_return": 0.34375, "mean_bonus": 0.6314096923523624, "mean_length": 34.65625, "mixed_groups": 1, "active_groups": 1, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.4910279531109107, "mean_conf_hat": 0.49660570968880424, "conf_entropy": 2.0078625447910756, "conf_brier": 0.29639287646528406, "mean_abs_conf_adv": 0.18878988249531795, "sampling_vs_old_max_abs_logp_diff": 2.367513597011566, "behavior_old_mean_abs_diff": 0.0486817210339632, "lr": 2e-06, "passes": [{"loss": 0.0436112607889072, "grad_norm": 9.0, "clip_frac": 0.0, "kl": 0.020299139478841835, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.03432061554345012, "conf_clip_frac": 0.0, "conf_kl": 0.8798724081322237}, {"loss": 0.04699441938112159, "grad_norm": 12.1875, "clip_frac": 0.04328223624887286, "kl": 0.017560335312492296, "cal_loss": 0.0, "kl_old": 0.013877864675117679, "conf_loss": 0.0359969042564785, "conf_clip_frac": 0.14156898106402163, "conf_kl": 0.8910235372473894}]}
{"batch": 168, "split": "train", "rollout_s": 83.61, "update_s": 173.39, "reasoning_tokens": 0, "gpu_peak_gb": 30.97, "decisions": 1465, "sec_per_decision": 0.05707275810502088, "gen_s": 0.002, "score_s": 73.595, "env_s": 4.532, "prompt_s": 1.139, "mean_reasoning_tokens": 0.0, "mean_options": 4.827303754266212, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.09375, "mean_return": 0.09375, "mean_bonus": 0.684050448896572, "mean_length": 45.78125, "mixed_groups": 1, "active_groups": 1, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.4189215017064847, "mean_conf_hat": 0.4099158521932013, "conf_entropy": 1.9824950872550686, "conf_brier": 0.23182484641638226, "mean_abs_conf_adv": 0.16852547853568253, "sampling_vs_old_max_abs_logp_diff": 2.6630659103393555, "behavior_old_mean_abs_diff": 0.06729483963163418, "lr": 2e-06, "passes": [{"loss": 0.10379749874525857, "grad_norm": 13.8125, "clip_frac": 0.0, "kl": 0.03573165155734312, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.04066951315752476, "conf_clip_frac": 0.0, "conf_kl": 0.8869858292568606}, {"loss": 0.10381978837645178, "grad_norm": 8.3125, "clip_frac": 0.049829351535836175, "kl": 0.015572703188327965, "cal_loss": 0.0, "kl_old": 0.027335558206148115, "conf_loss": 0.04182402805525953, "conf_clip_frac": 0.13651877133105803, "conf_kl": 0.881659101848747}]}
{"batch": 169, "split": "train", "rollout_s": 102.88, "update_s": 83.5, "reasoning_tokens": 0, "gpu_peak_gb": 32.5, "decisions": 415, "sec_per_decision": 0.24790843308690083, "gen_s": 0.0, "score_s": 86.095, "env_s": 1.596, "prompt_s": 0.404, "mean_reasoning_tokens": 0.0, "mean_options": 20.903614457831324, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.5, "mean_bonus": 0.6873014800347222, "mean_length": 12.96875, "mixed_groups": 0, "active_groups": 0, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.6810843373493976, "mean_conf_hat": 0.6726485404437528, "conf_entropy": 1.9066740633205963, "conf_brier": 0.2857057831325301, "mean_abs_conf_adv": 0.15656469268664502, "sampling_vs_old_max_abs_logp_diff": 1.0174014568328857, "behavior_old_mean_abs_diff": 0.053708350117453, "lr": 2e-06, "passes": [{"loss": 0.014933354964796308, "grad_norm": 11.8125, "clip_frac": 0.0, "kl": 0.008728098060865778, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.014584231031676609, "conf_clip_frac": 0.0, "conf_kl": 0.3413860238957363}, {"loss": 0.015868502999296652, "grad_norm": 12.0625, "clip_frac": 0.00963855421686747, "kl": 0.006529493205699667, "cal_loss": 0.0, "kl_old": 0.0011061441467468997, "conf_loss": 0.015607323327571976, "conf_clip_frac": 0.18313253012048192, "conf_kl": 0.34502739740006566}]}
{"batch": 170, "split": "train", "rollout_s": 234.61, "update_s": 255.59, "reasoning_tokens": 0, "gpu_peak_gb": 32.63, "decisions": 1241, "sec_per_decision": 0.18905233241779779, "gen_s": 0.0, "score_s": 88.626, "env_s": 1.115, "prompt_s": 0.538, "mean_reasoning_tokens": 0.0, "mean_options": 13.73166800966962, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.8214752326972455, "mean_length": 38.78125, "mixed_groups": 0, "active_groups": 0, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.5732715551974213, "mean_conf_hat": 0.5719712123128443, "conf_entropy": 2.0096852569121624, "conf_brier": 0.24872078968573733, "mean_abs_conf_adv": 0.19701269050303508, "sampling_vs_old_max_abs_logp_diff": 2.3076051473617554, "behavior_old_mean_abs_diff": 0.06715657463068245, "lr": 2e-06, "passes": [{"loss": 0.02765819283749238, "grad_norm": 28.0, "clip_frac": 0.0, "kl": 0.01612217364249341, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.027013305916291586, "conf_clip_frac": 0.0, "conf_kl": 0.709160892885706}, {"loss": 0.027164856961249484, "grad_norm": 23.75, "clip_frac": 0.0862207896857373, "kl": 0.01309526090092749, "cal_loss": 0.0, "kl_old": 0.02212084108163617, "conf_loss": 0.02664104657866062, "conf_clip_frac": 0.18211120064464142, "conf_kl": 0.6962595603077109}]}
{"batch": 170, "split": "val", "eval_s": 380.88, "episodes": 80, "win_rate": 0.4, "mean_length": 38.65, "gpu_peak_gb": 24.39, "forecast_brier": null, "forecast_brier_const": null, "mean_forecast": null, "mean_forecast_logit": null, "forecast_auc": null, "forecast_auc_t0": null, "forecast_s_mean_win": null, "forecast_s_mean_lose": null, "conf_brier": 0.20371421864341407, "conf_brier_sampled": 0.24329191461837, "conf_brier_const": 0.15500366927797646, "mean_conf_hat": 0.5193766925578385, "mean_conf": 0.5080336351875808, "conf_auc": 0.9032901524859522, "conf_auc_t0": 0.671875, "conf_entropy": 1.9863288033452466, "conf_saturation_sampled": 0.1316300129366106, "conf_offset": 0.3275914402939316, "conf_logloss": 0.5973441199086387, "conf_ece": 0.3278956126906699, "conf_auc_within": null, "conf_auc_t_only": 0.8319955300838716, "conf_auc_t_plus": 0.9578705006454521, "conf_auc_step_gain": 0.12587497056158048, "conf_saturation": 0.0, "decisions": 3092, "sec_per_decision": 0.12292839823842511, "gen_s": 0.003, "score_s": 349.605, "env_s": 7.213, "prompt_s": 2.741, "mean_reasoning_tokens": 0.0, "mean_options": 11.53104786545925, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.31s/it]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.31s/it]
{"batch": 171, "split": "train", "rollout_s": 216.66, "update_s": 175.95, "reasoning_tokens": 0, "gpu_peak_gb": 31.48, "decisions": 1200, "sec_per_decision": 0.1805469044049581, "gen_s": 0.0, "score_s": 88.37, "env_s": 1.117, "prompt_s": 0.533, "mean_reasoning_tokens": 0.0, "mean_options": 9.9175, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.8576265606110866, "mean_length": 37.5, "mixed_groups": 0, "active_groups": 0, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.5475916666666667, "mean_conf_hat": 0.5314164385477532, "conf_entropy": 2.0141308544441427, "conf_brier": 0.21030958333333333, "mean_abs_conf_adv": 0.18314887573503025, "sampling_vs_old_max_abs_logp_diff": 0.9091408252716064, "behavior_old_mean_abs_diff": 0.05112902792061047, "lr": 2e-06, "passes": [{"loss": 0.01739590738498009, "grad_norm": 24.0, "clip_frac": 0.0, "kl": 0.005051929046571938, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.017193830233111385, "conf_clip_frac": 0.0, "conf_kl": 0.5080383366553519}, {"loss": 0.016588241346340737, "grad_norm": 19.875, "clip_frac": 0.005, "kl": 0.0048950747418316535, "cal_loss": 0.0, "kl_old": 0.00024196038643519083, "conf_loss": 0.016392438374850826, "conf_clip_frac": 0.23083333333333333, "conf_kl": 0.47649955730256455}]}
{"batch": 172, "split": "train", "rollout_s": 204.39, "update_s": 144.61, "reasoning_tokens": 0, "gpu_peak_gb": 32.04, "decisions": 1127, "sec_per_decision": 0.18135955932400558, "gen_s": 0.0, "score_s": 11.033, "env_s": 0.892, "prompt_s": 0.167, "mean_reasoning_tokens": 0.0, "mean_options": 6.960070984915705, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.25, "mean_return": 0.25, "mean_bonus": 0.7410793312869406, "mean_length": 35.21875, "mixed_groups": 0, "active_groups": 0, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.4495208518189885, "mean_conf_hat": 0.4526244448069363, "conf_entropy": 1.8936013790748818, "conf_brier": 0.1907307009760426, "mean_abs_conf_adv": 0.1485631629822917, "sampling_vs_old_max_abs_logp_diff": 0.5497584342956543, "behavior_old_mean_abs_diff": 0.03903154704922258, "lr": 2e-06, "passes": [{"loss": 0.024591303696929856, "grad_norm": 12.5625, "clip_frac": 0.0, "kl": 0.021651247610079534, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.02372525386230606, "conf_clip_frac": 0.0, "conf_kl": 0.5910872637032805}, {"loss": 0.024909459360443975, "grad_norm": 13.5, "clip_frac": 0.019520851818988466, "kl": 0.009593863394476569, "cal_loss": 0.0, "kl_old": 0.009441423648844384, "conf_loss": 0.024525704831134476, "conf_clip_frac": 0.15705412599822538, "conf_kl": 0.5717205158219507}]}
{"batch": 173, "split": "train", "rollout_s": 160.88, "update_s": 113.78, "reasoning_tokens": 0, "gpu_peak_gb": 31.18, "decisions": 544, "sec_per_decision": 0.29574121666305203, "gen_s": 0.001, "score_s": 142.26, "env_s": 1.486, "prompt_s": 0.593, "mean_reasoning_tokens": 0.0, "mean_options": 22.200367647058822, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.625, "mean_return": 0.625, "mean_bonus": 0.7711402491549504, "mean_length": 17.0, "mixed_groups": 1, "active_groups": 1, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.6957720588235294, "mean_conf_hat": 0.6937843229028292, "conf_entropy": 1.8726119935795562, "conf_brier": 0.20238713235294117, "mean_abs_conf_adv": 0.14545326730730446, "sampling_vs_old_max_abs_logp_diff": 1.9055753350257874, "behavior_old_mean_abs_diff": 0.051783148441663554, "lr": 2e-06, "passes": [{"loss": -0.004014256544678574, "grad_norm": 32.0, "clip_frac": 0.0, "kl": 0.05150919332937997, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.015984199343392902, "conf_clip_frac": 0.0, "conf_kl": 0.5140511049215681}, {"loss": 0.0002771211569552179, "grad_norm": 26.625, "clip_frac": 0.016544117647058824, "kl": 0.06502954271345762, "cal_loss": 0.0, "kl_old": 0.009967619443640989, "conf_loss": 0.015591717809456895, "conf_clip_frac": 0.19669117647058823, "conf_kl": 0.5151987409829594}]}
{"batch": 174, "split": "train", "rollout_s": 269.23, "update_s": 309.1, "reasoning_tokens": 0, "gpu_peak_gb": 32.53, "decisions": 1444, "sec_per_decision": 0.18644495964710733, "gen_s": 0.0, "score_s": 104.699, "env_s": 1.27, "prompt_s": 0.5, "mean_reasoning_tokens": 0.0, "mean_options": 14.887119113573407, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.5, "mean_bonus": 0.7462457203595186, "mean_length": 45.125, "mixed_groups": 0, "active_groups": 0, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.5960872576177285, "mean_conf_hat": 0.6058741263450007, "conf_entropy": 2.0274901170708914, "conf_brier": 0.330899376731302, "mean_abs_conf_adv": 0.24202730471162684, "sampling_vs_old_max_abs_logp_diff": 2.9550766944885254, "behavior_old_mean_abs_diff": 0.07174787260991544, "lr": 2e-06, "passes": [{"loss": 0.030657611701684573, "grad_norm": 7.09375, "clip_frac": 0.0, "kl": 0.047993752852846176, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.028737861713977964, "conf_clip_frac": 0.0, "conf_kl": 0.8149614688692155}, {"loss": 0.031807454389138456, "grad_norm": 8.875, "clip_frac": 0.10595567867036011, "kl": 0.06671970955761944, "cal_loss": 0.0, "kl_old": 0.031089081410886177, "conf_loss": 0.029138666113738054, "conf_clip_frac": 0.21121883656509696, "conf_kl": 0.8008756355743241}]}
{"batch": 175, "split": "train", "rollout_s": 251.51, "update_s": 279.41, "reasoning_tokens": 0, "gpu_peak_gb": 32.75, "decisions": 1301, "sec_per_decision": 0.19331916197733545, "gen_s": 0.002, "score_s": 230.249, "env_s": 5.627, "prompt_s": 3.231, "mean_reasoning_tokens": 0.0, "mean_options": 16.25672559569562, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.4375, "mean_return": 0.4375, "mean_bonus": 0.7026266379181642, "mean_length": 40.65625, "mixed_groups": 1, "active_groups": 1, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.612544196771714, "mean_conf_hat": 0.6297417843552403, "conf_entropy": 1.9779576866402138, "conf_brier": 0.3295969254419677, "mean_abs_conf_adv": 0.22540169698147267, "sampling_vs_old_max_abs_logp_diff": 1.462109088897705, "behavior_old_mean_abs_diff": 0.06889132068845406, "lr": 2e-06, "passes": [{"loss": 0.02398099611743021, "grad_norm": 23.125, "clip_frac": 0.0, "kl": 0.02781563787350819, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.025127406958347365, "conf_clip_frac": 0.0, "conf_kl": 0.5965566202940081}, {"loss": 0.024406156734322337, "grad_norm": 23.375, "clip_frac": 0.10760953112990007, "kl": 0.05270757697492875, "cal_loss": 0.0, "kl_old": 0.024394552493260332, "conf_loss": 0.02554413135140976, "conf_clip_frac": 0.180630284396618, "conf_kl": 0.5945058050781816}]}
{"batch": 176, "split": "train", "rollout_s": 225.49, "update_s": 146.91, "reasoning_tokens": 0, "gpu_peak_gb": 32.27, "decisions": 1083, "sec_per_decision": 0.20821171894408108, "gen_s": 0.001, "score_s": 221.854, "env_s": 2.339, "prompt_s": 1.067, "mean_reasoning_tokens": 0.0, "mean_options": 7.349953831948292, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.25, "mean_return": 0.25, "mean_bonus": 0.715303296383191, "mean_length": 33.84375, "mixed_groups": 0, "active_groups": 0, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.5064358264081256, "mean_conf_hat": 0.4937961561223047, "conf_entropy": 2.017372633981564, "conf_brier": 0.25751975992613113, "mean_abs_conf_adv": 0.2025037151577667, "sampling_vs_old_max_abs_logp_diff": 2.3993746042251587, "behavior_old_mean_abs_diff": 0.06215165923031743, "lr": 2e-06, "passes": [{"loss": 0.04715557128363912, "grad_norm": 228.0, "clip_frac": 0.0, "kl": 0.35252902015168375, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.03305441101127826, "conf_clip_frac": 0.0, "conf_kl": 0.7599360659843458}, {"loss": 0.03694146136319887, "grad_norm": 69.0, "clip_frac": 0.038781163434903045, "kl": 0.06787752375346966, "cal_loss": 0.0, "kl_old": 0.01789606503612557, "conf_loss": 0.03422636024970416, "conf_clip_frac": 0.10433979686057249, "conf_kl": 0.7747287870476607}]}
{"batch": 177, "split": "train", "rollout_s": 249.99, "update_s": 215.67, "reasoning_tokens": 0, "gpu_peak_gb": 32.53, "decisions": 955, "sec_per_decision": 0.26176774514283185, "gen_s": 0.0, "score_s": 97.936, "env_s": 1.185, "prompt_s": 0.529, "mean_reasoning_tokens": 0.0, "mean_options": 18.706806282722514, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.8030241723159345, "mean_length": 29.84375, "mixed_groups": 0, "active_groups": 0, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.6521256544502617, "mean_conf_hat": 0.651144677177633, "conf_entropy": 1.8167739039627646, "conf_brier": 0.2740504712041885, "mean_abs_conf_adv": 0.1850414808042152, "sampling_vs_old_max_abs_logp_diff": 2.0810335278511047, "behavior_old_mean_abs_diff": 0.06800043568158393, "lr": 2e-06, "passes": [{"loss": 0.01956035772415987, "grad_norm": 15.9375, "clip_frac": 0.0, "kl": 0.02980620368237437, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.018368109681659917, "conf_clip_frac": 0.0, "conf_kl": 0.4186397648171709}, {"loss": 0.02099420185101053, "grad_norm": 16.375, "clip_frac": 0.09005235602094241, "kl": 0.030094240722918483, "cal_loss": 0.0, "kl_old": 0.022170159954051073, "conf_loss": 0.01979043233185962, "conf_clip_frac": 0.19162303664921465, "conf_kl": 0.42967849141689196}]}
{"batch": 178, "split": "train", "rollout_s": 217.45, "update_s": 207.6, "reasoning_tokens": 0, "gpu_peak_gb": 31.72, "decisions": 1410, "sec_per_decision": 0.1542224222886647, "gen_s": 0.002, "score_s": 46.06, "env_s": 4.3, "prompt_s": 1.059, "mean_reasoning_tokens": 0.0, "mean_options": 10.76595744680851, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.5, "mean_bonus": 0.7476458120361423, "mean_length": 44.0625, "mixed_groups": 0, "active_groups": 0, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.5517659574468086, "mean_conf_hat": 0.5519990288008219, "conf_entropy": 1.852077972529679, "conf_brier": 0.23168687943262412, "mean_abs_conf_adv": 0.1809067235046048, "sampling_vs_old_max_abs_logp_diff": 0.9268069267272949, "behavior_old_mean_abs_diff": 0.02588354584240598, "lr": 2e-06, "passes": [{"loss": 0.017854074847678092, "grad_norm": 7.03125, "clip_frac": 0.0, "kl": 0.02248046624421495, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.01695485595689661, "conf_clip_frac": 0.0, "conf_kl": 0.45301946047009656}, {"loss": 0.02049585223574013, "grad_norm": 6.9375, "clip_frac": 0.007801418439716312, "kl": 0.025144261282314374, "cal_loss": 0.0, "kl_old": 0.0011937544278219237, "conf_loss": 0.019490081680373805, "conf_clip_frac": 0.17163120567375886, "conf_kl": 0.42726674638111795}]}
{"batch": 179, "split": "train", "rollout_s": 137.43, "update_s": 139.55, "reasoning_tokens": 0, "gpu_peak_gb": 30.5, "decisions": 1123, "sec_per_decision": 0.12237492163905266, "gen_s": 0.002, "score_s": 46.107, "env_s": 4.262, "prompt_s": 1.006, "mean_reasoning_tokens": 0.0, "mean_options": 6.809439002671416, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.5, "mean_bonus": 0.8133463891806723, "mean_length": 35.09375, "mixed_groups": 0, "active_groups": 0, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.4947373107747106, "mean_conf_hat": 0.49761309502633694, "conf_entropy": 1.8268453492924326, "conf_brier": 0.19245779162956367, "mean_abs_conf_adv": 0.17277465275575424, "sampling_vs_old_max_abs_logp_diff": 1.0308918952941895, "behavior_old_mean_abs_diff": 0.03308404088757734, "lr": 2e-06, "passes": [{"loss": 0.019998152412682657, "grad_norm": 10.375, "clip_frac": 0.0, "kl": 0.001602781525932251, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.019934041167857686, "conf_clip_frac": 0.0, "conf_kl": 0.5131124194039978}, {"loss": 0.02173246931639028, "grad_norm": 16.5, "clip_frac": 0.013357079252003561, "kl": 0.028374684502753683, "cal_loss": 0.0, "kl_old": 0.005751900766326823, "conf_loss": 0.020597481993007705, "conf_clip_frac": 0.1522707034728406, "conf_kl": 0.4868970185514634}]}
{"batch": 180, "split": "train", "rollout_s": 235.78, "update_s": 172.89, "reasoning_tokens": 0, "gpu_peak_gb": 32.53, "decisions": 741, "sec_per_decision": 0.31819015540252976, "gen_s": 0.001, "score_s": 220.871, "env_s": 1.908, "prompt_s": 0.93, "mean_reasoning_tokens": 0.0, "mean_options": 24.55600539811066, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.7552630159094887, "mean_length": 23.15625, "mixed_groups": 0, "active_groups": 0, "mean_forecast": null, "mean_forecast_logit": null, "cal_loss": null, "cal_loss_kind": "brier", "mean_conf": 0.7953306342780028, "mean_conf_hat": 0.8050830864496313, "conf_entropy": 1.5656268452603537, "conf_brier": 0.33821295546558705, "mean_abs_conf_adv": 0.1710746576213568, "sampling_vs_old_max_abs_logp_diff": 1.4744806289672852, "behavior_old_mean_abs_diff": 0.06123228970298748, "lr": 2e-06, "passes": [{"loss": 0.01063590756780286, "grad_norm": 11.8125, "clip_frac": 0.0, "kl": 0.01792712693693427, "cal_loss": 0.0, "kl_old": 0.0, "conf_loss": 0.009918822566532981, "conf_clip_frac": 0.0, "conf_kl": 0.22531979495198143}, {"loss": 0.010018600258860033, "grad_norm": 14.25, "clip_frac": 0.020242914979757085, "kl": 0.026020752862505984, "cal_loss": 0.0, "kl_old": 0.011712769506431301, "conf_loss": 0.008977770160527143, "conf_clip_frac": 0.20917678812415655, "conf_kl": 0.2253799614192854}]}
{"batch": 180, "split": "val", "eval_s": 356.79, "episodes": 80, "win_rate": 0.4, "mean_length": 38.475, "gpu_peak_gb": 22.88, "forecast_brier": null, "forecast_brier_const": null, "mean_forecast": null, "mean_forecast_logit": null, "forecast_auc": null, "forecast_auc_t0": null, "forecast_s_mean_win": null, "forecast_s_mean_lose": null, "conf_brier": 0.2523740084119577, "conf_brier_sampled": 0.3009815464587394, "conf_brier_const": 0.15433861468823792, "mean_conf_hat": 0.586357381348555, "mean_conf": 0.5783170890188434, "conf_auc": 0.9003458447002053, "conf_auc_t0": 0.6588541666666666, "conf_entropy": 1.8664272972674543, "conf_saturation_sampled": 0.20435347628330083, "conf_offset": 0.3956491292367941, "conf_logloss": 0.7125606169589658, "conf_ece": 0.3956491292367941, "conf_auc_within": null, "conf_auc_t_only": 0.832636674310311, "conf_auc_t_plus": 0.9583844258410346, "conf_auc_step_gain": 0.1257477515307236, "conf_saturation": 0.003248862897985705, "decisions": 3078, "sec_per_decision": 0.11567598809817924, "gen_s": 0.003, "score_s": 345.54, "env_s": 7.282, "prompt_s": 2.723, "mean_reasoning_tokens": 0.0, "mean_options": 11.05912930474334, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.14s/it]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.14s/it]
finished 2026-11-29T01:44:44-05:00, wall time 73301 s
```

## Executor notes

_(executor: deviations from the issue, problems met, your reading of the results, open questions)_
