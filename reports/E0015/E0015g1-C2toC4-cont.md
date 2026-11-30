# E0015g1-C2toC4-cont: E0015 E0015g1-C2toC4-cont

- commit: `82fe479f92954b27a037325231c18ff89c7a957f` on `exp/E0015-calibration-channels`
- host: kn041, device: NVIDIA L40S, torch 2.14.1, transformers 5.22.2
- started: 2026-11-27T22:06:09-0500; report generated: 2026-11-29T22:09:32-0500
- run dir: `runs/E0015g1-C2toC4-cont`
- progress: 40 / 180 batches
- model: `runs/E0015g1-C2toC4/checkpoints/batch0140`, seed 17, eval seeds [17, 23]

## Configuration (non-default values)

```json
{
 "policy": {
  "max_reasoning_tokens": 0
 },
 "grpo": {
  "max_actions": 102,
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
  "platt": false,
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

- incomplete: 40 of 180 batches

## Validation

| batch | win rate | forecast Brier | constant-forecast Brier w(1-w) | mean p_t | mean length | episodes | eval s |
|---|---|---|---|---|---|---|---|
| 150 | 0.4 | 0.8135 | 0.1512 | 0.9996 | 39.38 | 80 | 125.5 |
| 160 | 0.4 | 0.8172 | 0.1489 | 0.9996 | 40.5 | 80 | 126.8 |
| 170 | 0.3875 | 0.8071 | 0.1552 | 0.9996 | 36.83 | 80 | 116.8 |
| 180 | 0.375 | 0.8235 | 0.145 | 0.9997 | 37.95 | 80 | 117.4 |

Forecast logit s = l(yes) - l(no) during validation (one sample per decision, label z of its episode; AUC t0 uses the first decision of every episode only; the Brier columns above are over decisions too, w being the decision-weighted win rate):

| batch | AUC | AUC t0 | mean s (won) | mean s (lost) | mean s |
|---|---|---|---|---|---|
| 150 | 0.7923 | 0.5807 | 14.79 | 11.1 | 11.79 |
| 160 | 0.7894 | 0.5703 | 14.89 | 11.25 | 11.91 |
| 170 | 0.8044 | 0.5566 | 15.04 | 11.12 | 11.87 |
| 180 | 0.8125 | 0.5947 | 15.08 | 11.11 | 11.81 |

Calibration of p_t during validation (offset = |mean p - win rate|, log loss with p clipped to [0.01, 0.99], ECE over 10 equal-width bins, AUC within games, AUC gain over the step index t, fraction of p <= 0.005 or >= 0.995):

| batch | offset | log loss | ECE | AUC within | AUC gain over t | saturation |
|---|---|---|---|---|---|---|
| 150 | 0.8139 | 3.751 | 0.8139 | – | 0.0003705 | 0.9676 |
| 160 | 0.8175 | 3.768 | 0.8175 | – | 0.0005705 | 0.9704 |
| 170 | 0.8075 | 3.722 | 0.8075 | 0.5525 | 0.0006332 | 0.9671 |
| 180 | 0.8238 | 3.797 | 0.8238 | – | 0.0005973 | 0.9674 |

Sampling during validation (seconds are totals for the evaluation; the reasoning columns are the mean token count and the fractions ending with the answer prefix / EOS / the token cap):

| batch | s / decision | gen s | score s | env s | prompt s | reasoning tokens | answer | eos | cap | mean options |
|---|---|---|---|---|---|---|---|---|---|---|
| 150 | 0.03957 | 0.005 | 97.19 | 12.94 | 4.73 | 0 | – | – | – | – | 11.69 |
| 160 | 0.03891 | 0.003 | 98.64 | 12.87 | 4.592 | 0 | – | – | – | – | 11.32 |
| 170 | 0.0394 | 0.003 | 92.52 | 11.86 | 4.242 | 0 | – | – | – | – | 12.13 |
| 180 | 0.03836 | 0.003 | 98.44 | 12.72 | 4.544 | 0 | – | – | – | – | 12.19 |

## Training (mean over the first and last 10 batches)

| metric | first [141, 150] | last [171, 180] |
|---|---|---|
| win_rate | 0.3812 | 0.5188 |
| mean_return | 0.3812 | 0.5188 |
| mean_bonus | 0.3813 | 0.5188 |
| mixed_groups | 0.3 | 0.6 |
| active_groups | 0.3 | 0.6 |
| mean_length | 32.61 | 33.87 |
| mean_forecast | 0.9999 | 0.9999 |
| mean_forecast_logit | 12.69 | 12.55 |
| cal_loss | 7.754 | 5.81 |
| platt_a | – | – |
| platt_b | – | – |
| decisions | 1043 | 1084 |
| reasoning_tokens | 0 | 0 |
| rollout_s | 57.4 | 53.83 |
| update_s | 330.5 | 342.7 |
| gen_s | 0.0022 | 0.0013 |
| score_s | 45.57 | 34.34 |
| env_s | 5.754 | 4.397 |
| prompt_s | 2.356 | 1.629 |
| mean_reasoning_tokens | 0 | 0 |
| reasoning_end_answer | – | – |
| reasoning_end_eos | – | – |
| reasoning_end_cap | – | – |
| reasoning_end_cap_in_think | – | – |
| mean_options | 14.31 | 14.07 |
| behavior_old_mean_abs_diff | 0 | 0 |
| lr | 2e-06 | 2e-06 |
| mean_conf | – | – |
| mean_conf_hat | – | – |
| conf_entropy | – | – |
| conf_brier | – | – |
| mean_abs_conf_adv | – | – |
| first_pass_loss | 0.01086 | 0.003665 |
| last_pass_loss | 0.01824 | 0.04628 |
| first_pass_grad_norm | 4.668 | 10.84 |
| last_pass_grad_norm | 325.3 | 1202 |
| first_pass_clip_frac | 0 | 0 |
| last_pass_clip_frac | 0.07841 | 0.05356 |
| first_pass_kl | 0.0272 | 0.02406 |
| last_pass_kl | 0.2121 | 1.082 |
| first_pass_cal_loss | 0 | 0 |
| last_pass_cal_loss | 0 | 0 |
| first_pass_kl_old | 0 | 0 |
| last_pass_kl_old | 0.02458 | 0.01371 |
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
| sec_per_decision | 0.05502 | 0.04966 |
| sec_per_decision_with_update | 0.3718 | 0.3658 |

- peak GPU memory: 35.91 GiB
- max sampling vs training log-prob diff: 0
- cal_loss is the bce loss of the rollout forecasts (logged also when alpha = 0); first/last_pass_cal_loss are the values inside the update (0 when alpha = 0)

## Log tail

```
{"batch": 162, "split": "train", "rollout_s": 46.3, "update_s": 282.65, "reasoning_tokens": 0, "gpu_peak_gb": 33.7, "decisions": 594, "sec_per_decision": 0.07795168414260402, "gen_s": 0.001, "score_s": 39.891, "env_s": 4.083, "prompt_s": 1.911, "mean_reasoning_tokens": 0.0, "mean_options": 26.015151515151516, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.46875, "mean_return": 0.46875, "mean_bonus": 0.46879419254606663, "mean_length": 18.5625, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.9999801456326186, "mean_forecast_logit": 14.577956557675243, "cal_loss": 7.12443826856224, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.015289591236903434, "grad_norm": 10.125, "clip_frac": 0.0, "kl": 0.08108752016218104, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.022249356661620846, "grad_norm": 53.75, "clip_frac": 0.06902356902356903, "kl": 0.05724936701854516, "cal_loss": 0.0, "kl_old": 0.021206889790718}]}
{"batch": 163, "split": "train", "rollout_s": 56.01, "update_s": 373.79, "reasoning_tokens": 0, "gpu_peak_gb": 33.37, "decisions": 1328, "sec_per_decision": 0.04217403408992721, "gen_s": 0.002, "score_s": 47.464, "env_s": 6.585, "prompt_s": 1.644, "mean_reasoning_tokens": 0.0, "mean_options": 12.330572289156626, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.7508794321672151, "mean_length": 41.5, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.9988325739122299, "mean_forecast_logit": 9.857298265020532, "cal_loss": 1.7206836569049673, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.0002485169600186535, "grad_norm": 0.99609375, "clip_frac": 0.0, "kl": 0.006212924060236729, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.00022980842390571247, "grad_norm": 0.60546875, "clip_frac": 0.009036144578313253, "kl": 0.005745210773782836, "cal_loss": 0.0, "kl_old": 0.0010063018963997622}]}
{"batch": 164, "split": "train", "rollout_s": 64.04, "update_s": 359.29, "reasoning_tokens": 0, "gpu_peak_gb": 35.91, "decisions": 1281, "sec_per_decision": 0.04999342549135683, "gen_s": 0.001, "score_s": 23.798, "env_s": 3.32, "prompt_s": 1.104, "mean_reasoning_tokens": 0.0, "mean_options": 10.785323965651834, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.28125, "mean_return": 0.28125, "mean_bonus": 0.28140739083833527, "mean_length": 40.03125, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.9998414292175448, "mean_forecast_logit": 10.716408749654086, "cal_loss": 8.211881294805892, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.00047082596051229407, "grad_norm": 8.3125, "clip_frac": 0.0, "kl": 0.016234931541968783, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.0025078632051531166, "grad_norm": 19.75, "clip_frac": 0.0702576112412178, "kl": 0.0820957878842134, "cal_loss": 0.0, "kl_old": 0.014927665764795999}]}
{"batch": 165, "split": "train", "rollout_s": 30.21, "update_s": 219.6, "reasoning_tokens": 0, "gpu_peak_gb": 30.82, "decisions": 868, "sec_per_decision": 0.03479882841286022, "gen_s": 0.002, "score_s": 25.048, "env_s": 3.931, "prompt_s": 1.003, "mean_reasoning_tokens": 0.0, "mean_options": 11.274193548387096, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.3125, "mean_return": 0.3125, "mean_bonus": 0.3125579697630934, "mean_length": 27.125, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.9998943147846081, "mean_forecast_logit": 11.331072468911447, "cal_loss": 8.873839380476333, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.04337199727007193, "grad_norm": 5.53125, "clip_frac": 0.0, "kl": 0.0042560609848682415, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.04385931242418871, "grad_norm": 5.09375, "clip_frac": 0.014976958525345621, "kl": 0.003810347193780937, "cal_loss": 0.0, "kl_old": 0.005322354867161694}]}
{"batch": 166, "split": "train", "rollout_s": 56.71, "update_s": 377.59, "reasoning_tokens": 0, "gpu_peak_gb": 35.76, "decisions": 1189, "sec_per_decision": 0.047696624913067254, "gen_s": 0.001, "score_s": 34.136, "env_s": 3.213, "prompt_s": 1.534, "mean_reasoning_tokens": 0.0, "mean_options": 14.205214465937763, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.7501530263822632, "mean_length": 37.15625, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.9997972779358205, "mean_forecast_logit": 11.293730303457146, "cal_loss": 2.220536343286996, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 9.568303090540893e-05, "grad_norm": 0.443359375, "clip_frac": 0.0, "kl": 0.0023920756976039542, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 9.19549434394251e-05, "grad_norm": 0.1884765625, "clip_frac": 0.04709840201850295, "kl": 0.0022988735170108793, "cal_loss": 0.0, "kl_old": 0.004518788636883735}]}
{"batch": 167, "split": "train", "rollout_s": 41.82, "update_s": 237.86, "reasoning_tokens": 0, "gpu_peak_gb": 30.77, "decisions": 893, "sec_per_decision": 0.046827065317254314, "gen_s": 0.002, "score_s": 34.578, "env_s": 5.134, "prompt_s": 1.793, "mean_reasoning_tokens": 0.0, "mean_options": 10.833146696528555, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.40625, "mean_return": 0.40625, "mean_bonus": 0.4063380504404451, "mean_length": 27.90625, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.9997268748310085, "mean_forecast_logit": 11.934976818046271, "cal_loss": 7.73180102839408, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.04490556792317363, "grad_norm": 15.375, "clip_frac": 0.0, "kl": 0.10522937329368058, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.0467608875542676, "grad_norm": 35.0, "clip_frac": 0.0671892497200448, "kl": 0.15765749270357154, "cal_loss": 0.0, "kl_old": 0.008640376010373619}]}
{"batch": 168, "split": "train", "rollout_s": 48.63, "update_s": 256.23, "reasoning_tokens": 0, "gpu_peak_gb": 32.12, "decisions": 1059, "sec_per_decision": 0.045916733818306354, "gen_s": 0.002, "score_s": 40.373, "env_s": 6.228, "prompt_s": 1.718, "mean_reasoning_tokens": 0.0, "mean_options": 9.127478753541077, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.25, "mean_return": 0.25, "mean_bonus": 0.2502279200700147, "mean_length": 33.09375, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.999764938530098, "mean_forecast_logit": 10.213771780444498, "cal_loss": 7.884050863530723, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.0014440315219245358, "grad_norm": 2.265625, "clip_frac": 0.0, "kl": 0.03610078825468284, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.0018417133449454418, "grad_norm": 5.5, "clip_frac": 0.08498583569405099, "kl": 0.04604283352583021, "cal_loss": 0.0, "kl_old": 0.010073478600121085}]}
{"batch": 169, "split": "train", "rollout_s": 24.29, "update_s": 153.67, "reasoning_tokens": 0, "gpu_peak_gb": 33.66, "decisions": 415, "sec_per_decision": 0.05853432689804629, "gen_s": 0.0, "score_s": 12.142, "env_s": 2.177, "prompt_s": 0.529, "mean_reasoning_tokens": 0.0, "mean_options": 20.942168674698795, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.5, "mean_bonus": 0.500118838725379, "mean_length": 12.96875, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.9999302993337792, "mean_forecast_logit": 14.234530331715044, "cal_loss": 6.350454112517332, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 4.861268578459921e-05, "grad_norm": 0.48046875, "clip_frac": 0.0, "kl": 0.0012153170897927083, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 2.412626909142901e-05, "grad_norm": 0.056884765625, "clip_frac": 0.0024096385542168677, "kl": 0.0006031567327013597, "cal_loss": 0.0, "kl_old": 0.0005492152937923569}]}
{"batch": 170, "split": "train", "rollout_s": 73.76, "update_s": 443.83, "reasoning_tokens": 0, "gpu_peak_gb": 33.84, "decisions": 1248, "sec_per_decision": 0.05909990996886522, "gen_s": 0.002, "score_s": 63.13, "env_s": 6.619, "prompt_s": 3.488, "mean_reasoning_tokens": 0.0, "mean_options": 13.423878205128204, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.750006042280601, "mean_length": 39.0, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.9999818291801673, "mean_forecast_logit": 13.742060409906584, "cal_loss": 3.263901544640552, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.0007151860620326798, "grad_norm": 1.3828125, "clip_frac": 0.0, "kl": 0.017879651678181722, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.0007758465642166204, "grad_norm": 2.796875, "clip_frac": 0.08173076923076923, "kl": 0.019396164476259303, "cal_loss": 0.0, "kl_old": 0.025762320281221315}]}
{"batch": 170, "split": "val", "eval_s": 116.8, "episodes": 80, "win_rate": 0.3875, "mean_length": 36.825, "gpu_peak_gb": 17.42, "forecast_offset": 0.8074924847704168, "forecast_logloss": 3.72188710832033, "forecast_ece": 0.8074924847704168, "forecast_auc_within": 0.5525, "forecast_auc_t_only": 0.8213695548890935, "forecast_auc_t_plus": 0.8220027763755678, "forecast_auc_step_gain": 0.0006332214864743779, "forecast_saturation": 0.9670739986422268, "forecast_brier": 0.8071424706359092, "forecast_brier_const": 0.15521293212193782, "mean_forecast": 0.9996173999095885, "mean_forecast_logit": 11.870960384829871, "forecast_auc": 0.8043531193396086, "forecast_auc_t0": 0.5566161948650428, "forecast_s_mean_win": 15.039655158039539, "forecast_s_mean_lose": 11.117396837923707, "decisions": 2946, "sec_per_decision": 0.039404219862399906, "gen_s": 0.003, "score_s": 92.521, "env_s": 11.863, "prompt_s": 4.242, "mean_reasoning_tokens": 0.0, "mean_options": 12.132382892057027, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.36s/it]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.36s/it]
{"batch": 171, "split": "train", "rollout_s": 48.01, "update_s": 302.11, "reasoning_tokens": 0, "gpu_peak_gb": 32.74, "decisions": 1206, "sec_per_decision": 0.039809590943812534, "gen_s": 0.0, "score_s": 26.988, "env_s": 3.338, "prompt_s": 1.282, "mean_reasoning_tokens": 0.0, "mean_options": 10.011608623548922, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.7501090372799043, "mean_length": 37.6875, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.9998511124408462, "mean_forecast_logit": 11.093399124556711, "cal_loss": 2.256489145535682, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.0002946053361391395, "grad_norm": 0.67578125, "clip_frac": 0.0, "kl": 0.007365133815606143, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.00031124293670054936, "grad_norm": 0.65625, "clip_frac": 0.005804311774461028, "kl": 0.007781073672457502, "cal_loss": 0.0, "kl_old": 0.002062972208753747}]}
{"batch": 172, "split": "train", "rollout_s": 41.31, "update_s": 250.88, "reasoning_tokens": 0, "gpu_peak_gb": 33.22, "decisions": 946, "sec_per_decision": 0.04366662159530607, "gen_s": 0.002, "score_s": 34.643, "env_s": 5.102, "prompt_s": 1.31, "mean_reasoning_tokens": 0.0, "mean_options": 11.116279069767442, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.40625, "mean_return": 0.40625, "mean_bonus": 0.40638822504652333, "mean_length": 29.5625, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.9996651342378863, "mean_forecast_logit": 10.595386696668307, "cal_loss": 6.697412480869448, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.026784110223126927, "grad_norm": 4.09375, "clip_frac": 0.0, "kl": 0.010997958835988818, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.027511041296747044, "grad_norm": 3.75, "clip_frac": 0.013742071881606765, "kl": 0.009702584847830199, "cal_loss": 0.0, "kl_old": 0.0014939597998814653}]}
{"batch": 173, "split": "train", "rollout_s": 37.75, "update_s": 199.85, "reasoning_tokens": 0, "gpu_peak_gb": 31.99, "decisions": 527, "sec_per_decision": 0.0716290727286004, "gen_s": 0.0, "score_s": 10.343, "env_s": 2.161, "prompt_s": 0.451, "mean_reasoning_tokens": 0.0, "mean_options": 20.804554079696395, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5625, "mean_return": 0.5625, "mean_bonus": 0.5625192377443594, "mean_length": 16.46875, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.9998507831083077, "mean_forecast_logit": 13.910032219859636, "cal_loss": 4.973315551146589, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": -0.03335009793299318, "grad_norm": 29.25, "clip_frac": 0.0, "kl": 0.030932040114335865, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": -0.03309610145075231, "grad_norm": 23.5, "clip_frac": 0.030360531309297913, "kl": 0.03543225326784094, "cal_loss": 0.0, "kl_old": 0.004238413113118122}]}
{"batch": 174, "split": "train", "rollout_s": 77.95, "update_s": 564.61, "reasoning_tokens": 0, "gpu_peak_gb": 33.48, "decisions": 1559, "sec_per_decision": 0.05000037318089591, "gen_s": 0.002, "score_s": 51.036, "env_s": 5.8, "prompt_s": 2.916, "mean_reasoning_tokens": 0.0, "mean_options": 13.354714560615779, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.28125, "mean_return": 0.28125, "mean_bonus": 0.28125453030592124, "mean_length": 48.71875, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.9999970857572525, "mean_forecast_logit": 14.399877937884572, "cal_loss": 10.493397289714133, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": -0.0007953091325872234, "grad_norm": 7.375, "clip_frac": 0.0, "kl": 0.047632702057340326, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.0005542361439491942, "grad_norm": 7.21875, "clip_frac": 0.11866581141757537, "kl": 0.05117108589391692, "cal_loss": 0.0, "kl_old": 0.0349589414593499}]}
{"batch": 175, "split": "train", "rollout_s": 80.41, "update_s": 500.06, "reasoning_tokens": 0, "gpu_peak_gb": 34.2, "decisions": 1330, "sec_per_decision": 0.060456132888793944, "gen_s": 0.003, "score_s": 67.866, "env_s": 7.873, "prompt_s": 3.968, "mean_reasoning_tokens": 0.0, "mean_options": 16.121052631578948, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.5, "mean_bonus": 0.5000556520578765, "mean_length": 41.5625, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.9999815277587202, "mean_forecast_logit": 13.858309068177876, "cal_loss": 6.496051534191357, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.0011102081684478367, "grad_norm": 2.6875, "clip_frac": 0.0, "kl": 0.027755204737063048, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.0019870185709674883, "grad_norm": 4.875, "clip_frac": 0.08421052631578947, "kl": 0.049675464064378554, "cal_loss": 0.0, "kl_old": 0.03096138866324174}]}
{"batch": 176, "split": "train", "rollout_s": 39.26, "update_s": 262.65, "reasoning_tokens": 0, "gpu_peak_gb": 33.31, "decisions": 925, "sec_per_decision": 0.04243920429332836, "gen_s": 0.001, "score_s": 24.362, "env_s": 2.917, "prompt_s": 1.063, "mean_reasoning_tokens": 0.0, "mean_options": 10.387027027027028, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.25, "mean_return": 0.25, "mean_bonus": 0.25025440290365797, "mean_length": 28.90625, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.9998606857093605, "mean_forecast_logit": 12.039522943238953, "cal_loss": 8.055421828323242, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.00037911584155952537, "grad_norm": 1.6171875, "clip_frac": 0.0, "kl": 0.009477895987176955, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.0014767931360879427, "grad_norm": 47.0, "clip_frac": 0.13405405405405404, "kl": 0.03691982769097768, "cal_loss": 0.0, "kl_old": 0.012853425708976952}]}
{"batch": 177, "split": "train", "rollout_s": 55.57, "update_s": 325.85, "reasoning_tokens": 0, "gpu_peak_gb": 33.5, "decisions": 789, "sec_per_decision": 0.07043402699614357, "gen_s": 0.0, "score_s": 20.49, "env_s": 2.409, "prompt_s": 0.983, "mean_reasoning_tokens": 0.0, "mean_options": 20.211660329531053, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.71875, "mean_return": 0.71875, "mean_bonus": 0.7187584015519731, "mean_length": 24.65625, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.9999874607389568, "mean_forecast_logit": 14.152254802041483, "cal_loss": 3.7842983458355697, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": -0.0004057240229239801, "grad_norm": 15.8125, "clip_frac": 0.0, "kl": 0.031461966038135517, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.0019897973883660734, "grad_norm": 17.25, "clip_frac": 0.07858048162230671, "kl": 0.027058565551023143, "cal_loss": 0.0, "kl_old": 0.02469180435584374}]}
{"batch": 178, "split": "train", "rollout_s": 51.77, "update_s": 359.43, "reasoning_tokens": 0, "gpu_peak_gb": 32.93, "decisions": 1404, "sec_per_decision": 0.0368758732097441, "gen_s": 0.002, "score_s": 43.65, "env_s": 6.084, "prompt_s": 1.681, "mean_reasoning_tokens": 0.0, "mean_options": 10.868945868945868, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.5, "mean_bonus": 0.5001010803105271, "mean_length": 43.875, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.9998738931709545, "mean_forecast_logit": 11.201796866550065, "cal_loss": 5.612149153441991, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.0012533502980054342, "grad_norm": 0.93359375, "clip_frac": 0.0, "kl": 0.0313337568511165, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.0012794442366755158, "grad_norm": 1.359375, "clip_frac": 0.020655270655270654, "kl": 0.03198610522026497, "cal_loss": 0.0, "kl_old": 0.002543736556995968}]}
{"batch": 179, "split": "train", "rollout_s": 37.5, "update_s": 224.94, "reasoning_tokens": 0, "gpu_peak_gb": 31.1, "decisions": 1056, "sec_per_decision": 0.03551198971090895, "gen_s": 0.002, "score_s": 31.413, "env_s": 4.7, "prompt_s": 1.096, "mean_reasoning_tokens": 0.0, "mean_options": 7.680871212121212, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5625, "mean_return": 0.5625, "mean_bonus": 0.562613278281848, "mean_length": 33.0, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.9998108051491507, "mean_forecast_logit": 10.414704089814967, "cal_loss": 4.634018129950328, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.016308683121659086, "grad_norm": 2.671875, "clip_frac": 0.0, "kl": 0.008780948028088124, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.016377825817590033, "grad_norm": 6.78125, "clip_frac": 0.008522727272727272, "kl": 0.01404007899089727, "cal_loss": 0.0, "kl_old": 0.0014406873872785857}]}
{"batch": 180, "split": "train", "rollout_s": 68.77, "update_s": 436.4, "reasoning_tokens": 0, "gpu_peak_gb": 33.71, "decisions": 1097, "sec_per_decision": 0.06268689495493525, "gen_s": 0.001, "score_s": 32.579, "env_s": 3.583, "prompt_s": 1.536, "mean_reasoning_tokens": 0.0, "mean_options": 20.125797629899726, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.65625, "mean_return": 0.65625, "mean_bonus": 0.6562526631811296, "mean_length": 34.28125, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.9999867135433034, "mean_forecast_logit": 13.829851819041, "cal_loss": 5.1002133176784445, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.025067606004765788, "grad_norm": 43.25, "clip_frac": 0.0, "kl": 0.03483416172278926, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.4443760416290254, "grad_norm": 11904.0, "clip_frac": 0.04102096627164995, "kl": 10.553560528141043, "cal_loss": 0.0, "kl_old": 0.02189891981665612}]}
{"batch": 180, "split": "val", "eval_s": 117.38, "episodes": 80, "win_rate": 0.375, "mean_length": 37.95, "gpu_peak_gb": 17.43, "forecast_offset": 0.8237929060682164, "forecast_logloss": 3.7966910612769547, "forecast_ece": 0.8237929060682164, "forecast_auc_within": null, "forecast_auc_t_only": 0.8305340746129688, "forecast_auc_t_plus": 0.8311313496019663, "forecast_auc_step_gain": 0.0005972749889975315, "forecast_saturation": 0.967391304347826, "forecast_brier": 0.8234923233344357, "forecast_brier_const": 0.14495227233670266, "mean_forecast": 0.9996822341314575, "mean_forecast_logit": 11.80792388363161, "forecast_auc": 0.8124631381037493, "forecast_auc_t0": 0.5946666666666667, "forecast_s_mean_win": 15.079046840524851, "forecast_s_mean_lose": 11.10977054271195, "decisions": 3036, "sec_per_decision": 0.03836471109365129, "gen_s": 0.003, "score_s": 98.443, "env_s": 12.717, "prompt_s": 4.544, "mean_reasoning_tokens": 0.0, "mean_options": 12.191040843214756, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.25s/it]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.25s/it]
finished 2026-11-28T02:43:32-05:00, wall time 16716 s
```

## Executor notes

_(executor: deviations from the issue, problems met, your reading of the results, open questions)_
