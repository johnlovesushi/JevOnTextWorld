# E0015g1-C4toC4-cont: E0015 E0015g1-C4toC4-cont

- commit: `82fe479f92954b27a037325231c18ff89c7a957f` on `exp/E0015-calibration-channels`
- host: kn143, device: NVIDIA L40S, torch 2.14.1, transformers 5.22.2
- started: 2026-11-27T22:09:50-0500; report generated: 2026-11-29T22:09:33-0500
- run dir: `runs/E0015g1-C4toC4-cont`
- progress: 50 / 180 batches
- model: `runs/E0015g1-C4toC4/checkpoints/batch0130`, seed 17, eval seeds [17, 23]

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

- incomplete: 50 of 180 batches

## Validation

| batch | win rate | forecast Brier | constant-forecast Brier w(1-w) | mean p_t | mean length | episodes | eval s |
|---|---|---|---|---|---|---|---|
| 140 | 0.525 | 0.5766 | 0.244 | 0.9994 | 39.6 | 80 | 140.7 |
| 150 | 0.5625 | 0.5647 | 0.2457 | 0.9993 | 38.01 | 80 | 136.4 |
| 160 | 0.5875 | 0.5369 | 0.2486 | 0.9993 | 37.69 | 80 | 138.2 |
| 170 | 0.525 | 0.619 | 0.2356 | 0.9993 | 37.89 | 80 | 149.7 |
| 180 | 0.575 | 0.5511 | 0.2473 | 0.9993 | 39.1 | 80 | 139.2 |

Forecast logit s = l(yes) - l(no) during validation (one sample per decision, label z of its episode; AUC t0 uses the first decision of every episode only; the Brier columns above are over decisions too, w being the decision-weighted win rate):

| batch | AUC | AUC t0 | mean s (won) | mean s (lost) | mean s |
|---|---|---|---|---|---|
| 140 | 0.5117 | 0.5996 | 10.28 | 10.1 | 10.17 |
| 150 | 0.5663 | 0.6232 | 10.32 | 9.639 | 9.933 |
| 160 | 0.5335 | 0.619 | 10.36 | 9.955 | 10.14 |
| 170 | 0.5336 | 0.6291 | 10.44 | 10.07 | 10.21 |
| 180 | 0.5242 | 0.5889 | 10.26 | 9.991 | 10.11 |

Calibration of p_t during validation (offset = |mean p - win rate|, log loss with p clipped to [0.01, 0.99], ECE over 10 equal-width bins, AUC within games, AUC gain over the step index t, fraction of p <= 0.005 or >= 0.995):

| batch | offset | log loss | ECE | AUC within | AUC gain over t | saturation |
|---|---|---|---|---|---|---|
| 140 | 0.5767 | 2.659 | 0.5767 | 0.5866 | 0.0007723 | 0.9795 |
| 150 | 0.5649 | 2.606 | 0.5649 | 0.6212 | 6.008e-05 | 0.9757 |
| 160 | 0.537 | 2.477 | 0.537 | 0.5736 | 0.000196 | 0.9748 |
| 170 | 0.6192 | 2.854 | 0.6192 | 0.6076 | 0.0006327 | 0.9746 |
| 180 | 0.5511 | 2.542 | 0.5511 | 0.5964 | 0.0005393 | 0.9735 |

Sampling during validation (seconds are totals for the evaluation; the reasoning columns are the mean token count and the fractions ending with the answer prefix / EOS / the token cap):

| batch | s / decision | gen s | score s | env s | prompt s | reasoning tokens | answer | eos | cap | mean options |
|---|---|---|---|---|---|---|---|---|---|---|
| 140 | 0.0443 | 0.003 | 106.9 | 13.67 | 5.383 | 0 | – | – | – | – | 14.01 |
| 150 | 0.04455 | 0.003 | 102.6 | 13.06 | 5.047 | 0 | – | – | – | – | 14.74 |
| 160 | 0.04552 | 0.003 | 105.5 | 13.22 | 5.261 | 0 | – | – | – | – | 15.66 |
| 170 | 0.04925 | 0.003 | 101.5 | 12.63 | 5.02 | 0 | – | – | – | – | 16.13 |
| 180 | 0.04438 | 0.003 | 117.5 | 14.47 | 5.876 | 0 | – | – | – | – | 15.35 |

## Training (mean over the first and last 10 batches)

| metric | first [131, 140] | last [171, 180] |
|---|---|---|
| win_rate | 0.875 | 0.85 |
| mean_return | 0.875 | 0.85 |
| mean_bonus | 0.8751 | 0.8502 |
| mixed_groups | 1.7 | 0.9 |
| active_groups | 1.7 | 0.9 |
| mean_length | 26.32 | 25.54 |
| mean_forecast | 0.9995 | 0.9995 |
| mean_forecast_logit | 10.81 | 10.61 |
| cal_loss | 1.7 | 1.616 |
| platt_a | – | – |
| platt_b | – | – |
| decisions | 842.4 | 817.4 |
| reasoning_tokens | 0 | 0 |
| rollout_s | 51.56 | 49.24 |
| update_s | 365.5 | 333.1 |
| gen_s | 0.0014 | 0.0014 |
| score_s | 36.81 | 34.32 |
| env_s | 4.326 | 4.053 |
| prompt_s | 1.757 | 1.685 |
| mean_reasoning_tokens | 0 | 0 |
| reasoning_end_answer | – | – |
| reasoning_end_eos | – | – |
| reasoning_end_cap | – | – |
| reasoning_end_cap_in_think | – | – |
| mean_options | 22.52 | 21.26 |
| behavior_old_mean_abs_diff | 1.256e-09 | 6.694e-10 |
| lr | 2e-06 | 2e-06 |
| mean_conf | – | – |
| mean_conf_hat | – | – |
| conf_entropy | – | – |
| conf_brier | – | – |
| mean_abs_conf_adv | – | – |
| first_pass_loss | 0.03649 | 0.0101 |
| last_pass_loss | 2.092 | 0.01037 |
| first_pass_grad_norm | 7.048 | 3.846 |
| last_pass_grad_norm | 2.95e+04 | 3.772 |
| first_pass_clip_frac | 0 | 0 |
| last_pass_clip_frac | 0.02584 | 0.02433 |
| first_pass_kl | 0.009893 | 0.009554 |
| last_pass_kl | 51.4 | 0.009886 |
| first_pass_cal_loss | 0 | 0 |
| last_pass_cal_loss | 0 | 0 |
| first_pass_kl_old | -1.316e-11 | -2.495e-12 |
| last_pass_kl_old | 0.004235 | 0.002033 |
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
| sec_per_decision | 0.0612 | 0.06024 |
| sec_per_decision_with_update | 0.4951 | 0.4677 |

- peak GPU memory: 35.9 GiB
- max sampling vs training log-prob diff: 1.907e-06
- cal_loss is the bce loss of the rollout forecasts (logged also when alpha = 0); first/last_pass_cal_loss are the values inside the update (0 when alpha = 0)

## Log tail

```
{"batch": 162, "split": "train", "rollout_s": 60.11, "update_s": 430.48, "reasoning_tokens": 0, "gpu_peak_gb": 33.72, "decisions": 966, "sec_per_decision": 0.06222789035820813, "gen_s": 0.001, "score_s": 39.149, "env_s": 3.966, "prompt_s": 1.801, "mean_reasoning_tokens": 0.0, "mean_options": 21.238095238095237, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.84375, "mean_return": 0.84375, "mean_bonus": 0.8438182818831025, "mean_length": 30.1875, "mixed_groups": 2, "active_groups": 2, "mean_forecast": 0.9995815071506776, "mean_forecast_logit": 11.086536909976115, "cal_loss": 2.5886783263986044, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.08336526680905909, "grad_norm": 8.75, "clip_frac": 0.0, "kl": 0.017776329642850933, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.08568936537955647, "grad_norm": 18.75, "clip_frac": 0.034161490683229816, "kl": 0.06726018348782443, "cal_loss": 0.0, "kl_old": 0.004691538973624662}]}
{"batch": 163, "split": "train", "rollout_s": 41.69, "update_s": 334.74, "reasoning_tokens": 0, "gpu_peak_gb": 33.39, "decisions": 698, "sec_per_decision": 0.05972450305534297, "gen_s": 0.001, "score_s": 34.088, "env_s": 4.062, "prompt_s": 1.562, "mean_reasoning_tokens": 0.0, "mean_options": 29.191977077363898, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.0, "mean_bonus": 0.999988032926197, "mean_length": 21.8125, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.9989520829693977, "mean_forecast_logit": 10.36754669637598, "cal_loss": 0.001033621269633905, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 1.6936284861504124e-05, "grad_norm": 0.05615234375, "clip_frac": 0.0, "kl": 0.00042340712245994875, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 2.4600815687472266e-05, "grad_norm": 0.1767578125, "clip_frac": 0.0028653295128939827, "kl": 0.0006150203848360045, "cal_loss": 0.0, "kl_old": 0.0004590058907396814}]}
{"batch": 164, "split": "train", "rollout_s": 50.14, "update_s": 409.99, "reasoning_tokens": 0, "gpu_peak_gb": 35.9, "decisions": 899, "sec_per_decision": 0.055776169090568026, "gen_s": 0.001, "score_s": 42.719, "env_s": 4.846, "prompt_s": 2.164, "mean_reasoning_tokens": 0.0, "mean_options": 22.661846496106786, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.875, "mean_return": 0.875, "mean_bonus": 0.8751585425677877, "mean_length": 28.09375, "mixed_groups": 2, "active_groups": 2, "mean_forecast": 0.9990951533577466, "mean_forecast_logit": 9.707316633061122, "cal_loss": 1.4843396955833656, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.02637731771349294, "grad_norm": 6.40625, "clip_frac": 0.0, "kl": 0.003960502998322512, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.02541650708708723, "grad_norm": 6.0, "clip_frac": 0.013348164627363738, "kl": 0.004584377770402354, "cal_loss": 0.0, "kl_old": 0.0014432312649269655}]}
{"batch": 165, "split": "train", "rollout_s": 41.57, "update_s": 246.48, "reasoning_tokens": 0, "gpu_peak_gb": 30.81, "decisions": 658, "sec_per_decision": 0.06317407708037588, "gen_s": 0.001, "score_s": 17.471, "env_s": 2.846, "prompt_s": 0.917, "mean_reasoning_tokens": 0.0, "mean_options": 19.74924012158055, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.53125, "mean_return": 0.53125, "mean_bonus": 0.5315033959546631, "mean_length": 20.5625, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.9997262448344187, "mean_forecast_logit": 10.485013834248923, "cal_loss": 3.407446200247141, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": -0.12629693619578547, "grad_norm": 10.375, "clip_frac": 0.0, "kl": 0.008695260783713804, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": -0.12758411802171787, "grad_norm": 8.4375, "clip_frac": 0.0425531914893617, "kl": 0.007623803982752369, "cal_loss": 0.0, "kl_old": 0.00471803265139687}]}
{"batch": 166, "split": "train", "rollout_s": 40.19, "update_s": 322.16, "reasoning_tokens": 0, "gpu_peak_gb": 35.75, "decisions": 637, "sec_per_decision": 0.06308534905150696, "gen_s": 0.001, "score_s": 34.931, "env_s": 3.3, "prompt_s": 1.601, "mean_reasoning_tokens": 0.0, "mean_options": 28.33751962323391, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.0, "mean_bonus": 0.9999921914414992, "mean_length": 19.90625, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.9993222887325137, "mean_forecast_logit": 10.66932027867675, "cal_loss": 0.0007159856167143041, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 5.662441253662109e-07, "behavior_old_mean_abs_diff": 8.889232737303155e-10, "lr": 2e-06, "passes": [{"loss": 0.00022002764387288104, "grad_norm": 0.5546875, "clip_frac": 0.0, "kl": 0.005500690895065339, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.00010890329607453168, "grad_norm": 0.265625, "clip_frac": 0.006279434850863423, "kl": 0.0027225823480865204, "cal_loss": 0.0, "kl_old": 0.0010478234553075098}]}
{"batch": 167, "split": "train", "rollout_s": 48.11, "update_s": 363.56, "reasoning_tokens": 0, "gpu_peak_gb": 31.98, "decisions": 942, "sec_per_decision": 0.051068825833103966, "gen_s": 0.001, "score_s": 36.101, "env_s": 4.275, "prompt_s": 1.752, "mean_reasoning_tokens": 0.0, "mean_options": 19.902335456475583, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.875, "mean_return": 0.875, "mean_bonus": 0.8752502041314625, "mean_length": 29.4375, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.9992750902717533, "mean_forecast_logit": 10.396300202468904, "cal_loss": 1.488421323080435, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.018334541997816287, "grad_norm": 4.8125, "clip_frac": 0.0, "kl": 0.00486749022889929, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.019254842763226886, "grad_norm": 5.3125, "clip_frac": 0.02335456475583864, "kl": 0.0053516687162697375, "cal_loss": 0.0, "kl_old": 0.002275028299627284}]}
{"batch": 168, "split": "train", "rollout_s": 51.84, "update_s": 388.63, "reasoning_tokens": 0, "gpu_peak_gb": 33.03, "decisions": 1013, "sec_per_decision": 0.05117771561971892, "gen_s": 0.001, "score_s": 43.53, "env_s": 5.75, "prompt_s": 2.152, "mean_reasoning_tokens": 0.0, "mean_options": 18.941757156959525, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.96875, "mean_return": 0.96875, "mean_bonus": 0.968747362221463, "mean_length": 31.65625, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.999279241571304, "mean_forecast_logit": 10.311696006420922, "cal_loss": 0.9719779258438823, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.06047571301861462, "grad_norm": 5.3125, "clip_frac": 0.0, "kl": 0.008196523872907025, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.06115643112173602, "grad_norm": 6.25, "clip_frac": 0.02566633761105627, "kl": 0.0080008512834297, "cal_loss": 0.0, "kl_old": 0.0020087464305278933}]}
{"batch": 169, "split": "train", "rollout_s": 65.29, "update_s": 372.97, "reasoning_tokens": 0, "gpu_peak_gb": 33.6, "decisions": 883, "sec_per_decision": 0.07394538028323906, "gen_s": 0.002, "score_s": 55.681, "env_s": 6.342, "prompt_s": 2.783, "mean_reasoning_tokens": 0.0, "mean_options": 20.164212910532278, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.71875, "mean_return": 0.71875, "mean_bonus": 0.7194705095201479, "mean_length": 27.59375, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.9989948206552698, "mean_forecast_logit": 10.22699483955703, "cal_loss": 2.9004925585298302, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 1.9073486328125e-06, "behavior_old_mean_abs_diff": 2.1600777268544735e-09, "lr": 2e-06, "passes": [{"loss": 0.008802098623614026, "grad_norm": 9.625, "clip_frac": 0.0, "kl": 0.010865288584811774, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.007568961701259304, "grad_norm": 5.6875, "clip_frac": 0.0464326160815402, "kl": 0.011608001187754355, "cal_loss": 0.0, "kl_old": 0.004477557887577389}]}
{"batch": 170, "split": "train", "rollout_s": 35.94, "update_s": 261.84, "reasoning_tokens": 0, "gpu_peak_gb": 33.84, "decisions": 586, "sec_per_decision": 0.06133475564038794, "gen_s": 0.001, "score_s": 23.965, "env_s": 2.65, "prompt_s": 1.205, "mean_reasoning_tokens": 0.0, "mean_options": 23.252559726962456, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.0, "mean_bonus": 0.9999974340089045, "mean_length": 18.3125, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.9996334133294662, "mean_forecast_logit": 11.542688171204446, "cal_loss": 0.000402658820436461, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 3.508157719657088e-05, "grad_norm": 0.09228515625, "clip_frac": 0.0, "kl": 0.0008770394541580723, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 8.645800276274465e-05, "grad_norm": 0.220703125, "clip_frac": 0.008532423208191127, "kl": 0.0021614501460828937, "cal_loss": 0.0, "kl_old": 0.0005315167912037299}]}
{"batch": 170, "split": "val", "eval_s": 149.71, "episodes": 80, "win_rate": 0.525, "mean_length": 37.8875, "gpu_peak_gb": 17.43, "forecast_offset": 0.6192166309315785, "forecast_logloss": 2.854342682322789, "forecast_ece": 0.6192166309315786, "forecast_auc_within": 0.607624397273923, "forecast_auc_t_only": 0.6945553190231211, "forecast_auc_t_plus": 0.6951879970876944, "forecast_auc_step_gain": 0.0006326780645733443, "forecast_saturation": 0.9745958429561201, "forecast_brier": 0.619041522060124, "forecast_brier_const": 0.23561741472506526, "mean_forecast": 0.9992892142374182, "mean_forecast_logit": 10.212579413161974, "forecast_auc": 0.5335970762373603, "forecast_auc_t0": 0.6290726817042607, "forecast_s_mean_win": 10.438538235094812, "forecast_s_mean_lose": 10.07404585123189, "decisions": 3031, "sec_per_decision": 0.04925208137358662, "gen_s": 0.003, "score_s": 101.456, "env_s": 12.628, "prompt_s": 5.02, "mean_reasoning_tokens": 0.0, "mean_options": 16.1270207852194, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:06<00:00,  6.07s/it]
Writing model shards: 100%|██████████| 1/1 [00:06<00:00,  6.07s/it]
{"batch": 171, "split": "train", "rollout_s": 32.09, "update_s": 242.55, "reasoning_tokens": 0, "gpu_peak_gb": 32.73, "decisions": 598, "sec_per_decision": 0.05366407868056792, "gen_s": 0.001, "score_s": 27.275, "env_s": 3.335, "prompt_s": 1.25, "mean_reasoning_tokens": 0.0, "mean_options": 22.464882943143813, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.9375, "mean_return": 0.9375, "mean_bonus": 0.9376421689842604, "mean_length": 18.6875, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.9991083202952127, "mean_forecast_logit": 10.458772072425255, "cal_loss": 0.4762542733840321, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": -0.010324865409221968, "grad_norm": 5.875, "clip_frac": 0.0, "kl": 0.0036169331850618375, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": -0.00978262525136207, "grad_norm": 5.59375, "clip_frac": 0.01839464882943144, "kl": 0.00381476444306483, "cal_loss": 0.0, "kl_old": 0.0010754761089848037}]}
{"batch": 172, "split": "train", "rollout_s": 63.73, "update_s": 452.19, "reasoning_tokens": 0, "gpu_peak_gb": 33.63, "decisions": 1031, "sec_per_decision": 0.06181710952699589, "gen_s": 0.002, "score_s": 54.58, "env_s": 5.914, "prompt_s": 2.792, "mean_reasoning_tokens": 0.0, "mean_options": 21.037827352085355, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.78125, "mean_return": 0.78125, "mean_bonus": 0.781650914193149, "mean_length": 32.21875, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.9994916262034649, "mean_forecast_logit": 10.785392026780995, "cal_loss": 2.342239593531019, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 1.6689300537109375e-06, "behavior_old_mean_abs_diff": 4.350387506642235e-09, "lr": 2e-06, "passes": [{"loss": -0.0039073755183077555, "grad_norm": 3.84375, "clip_frac": 0.0, "kl": 0.01013142859667254, "cal_loss": 0.0, "kl_old": -5.7812458560029705e-11}, {"loss": -0.0034762977840173846, "grad_norm": 3.1875, "clip_frac": 0.041707080504364696, "kl": 0.01065766813909902, "cal_loss": 0.0, "kl_old": 0.0029716521761697203}]}
{"batch": 173, "split": "train", "rollout_s": 41.81, "update_s": 308.77, "reasoning_tokens": 0, "gpu_peak_gb": 32.49, "decisions": 697, "sec_per_decision": 0.05998449243466173, "gen_s": 0.002, "score_s": 35.654, "env_s": 4.082, "prompt_s": 1.699, "mean_reasoning_tokens": 0.0, "mean_options": 24.81061692969871, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.96875, "mean_return": 0.96875, "mean_bonus": 0.9687557835936879, "mean_length": 21.78125, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.999757484606383, "mean_forecast_logit": 11.07705809156727, "cal_loss": 1.1438938428733483, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 8.940696716308594e-07, "behavior_old_mean_abs_diff": 1.2827398445206018e-09, "lr": 2e-06, "passes": [{"loss": 0.07492439823697472, "grad_norm": 8.0625, "clip_frac": 0.0, "kl": 0.002844718089897543, "cal_loss": 0.0, "kl_old": -8.551598963470678e-11}, {"loss": 0.07556089375598363, "grad_norm": 8.6875, "clip_frac": 0.01721664275466284, "kl": 0.0024011004349227963, "cal_loss": 0.0, "kl_old": 0.0010092578283170375}]}
{"batch": 174, "split": "train", "rollout_s": 46.3, "update_s": 309.93, "reasoning_tokens": 0, "gpu_peak_gb": 33.7, "decisions": 687, "sec_per_decision": 0.06739571868418953, "gen_s": 0.001, "score_s": 25.047, "env_s": 3.03, "prompt_s": 1.213, "mean_reasoning_tokens": 0.0, "mean_options": 24.62008733624454, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.9375, "mean_return": 0.9375, "mean_bonus": 0.9375355589379579, "mean_length": 21.46875, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.999825708210208, "mean_forecast_logit": 10.86839542638787, "cal_loss": 0.470154485082197, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": -0.014712152650977427, "grad_norm": 3.8125, "clip_frac": 0.0, "kl": 0.004219981365519149, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": -0.015376176397590854, "grad_norm": 2.359375, "clip_frac": 0.021834061135371178, "kl": 0.006378531647422763, "cal_loss": 0.0, "kl_old": 0.0016938055793617836}]}
{"batch": 175, "split": "train", "rollout_s": 47.48, "update_s": 372.36, "reasoning_tokens": 0, "gpu_peak_gb": 34.22, "decisions": 874, "sec_per_decision": 0.054327809565127304, "gen_s": 0.001, "score_s": 40.046, "env_s": 4.901, "prompt_s": 2.117, "mean_reasoning_tokens": 0.0, "mean_options": 22.32608695652174, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.7501192219975903, "mean_length": 27.3125, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.9997892021041713, "mean_forecast_logit": 10.858148635934093, "cal_loss": 2.559548180916094, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 2.1606683731079102e-07, "behavior_old_mean_abs_diff": 2.4721606099632837e-10, "lr": 2e-06, "passes": [{"loss": 0.00024769768043526505, "grad_norm": 0.51171875, "clip_frac": 0.0, "kl": 0.00619244204923191, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.0002235652457753674, "grad_norm": 0.478515625, "clip_frac": 0.029748283752860413, "kl": 0.005589131171947824, "cal_loss": 0.0, "kl_old": 0.0021790888680473346}]}
{"batch": 176, "split": "train", "rollout_s": 72.7, "update_s": 411.22, "reasoning_tokens": 0, "gpu_peak_gb": 34.73, "decisions": 1007, "sec_per_decision": 0.07219840706045838, "gen_s": 0.001, "score_s": 24.684, "env_s": 2.861, "prompt_s": 1.165, "mean_reasoning_tokens": 0.0, "mean_options": 19.892750744786493, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.625, "mean_return": 0.625, "mean_bonus": 0.6254069609262881, "mean_length": 31.46875, "mixed_groups": 2, "active_groups": 2, "mean_forecast": 0.9994557314619881, "mean_forecast_logit": 10.346826553344727, "cal_loss": 3.796708048290062, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 5.364418029785156e-07, "behavior_old_mean_abs_diff": 8.138667980750954e-10, "lr": 2e-06, "passes": [{"loss": 0.013765672557430832, "grad_norm": 7.28125, "clip_frac": 0.0, "kl": 0.012674726387045664, "cal_loss": 0.0, "kl_old": 1.1838062517455933e-10}, {"loss": 0.015126378693752166, "grad_norm": 6.6875, "clip_frac": 0.044687189672293945, "kl": 0.012311324536383377, "cal_loss": 0.0, "kl_old": 0.003354842044864416}]}
{"batch": 177, "split": "train", "rollout_s": 56.24, "update_s": 340.78, "reasoning_tokens": 0, "gpu_peak_gb": 33.66, "decisions": 865, "sec_per_decision": 0.06501236540733735, "gen_s": 0.001, "score_s": 24.007, "env_s": 2.749, "prompt_s": 1.189, "mean_reasoning_tokens": 0.0, "mean_options": 18.815028901734102, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.78125, "mean_return": 0.78125, "mean_bonus": 0.7813244400015751, "mean_length": 27.03125, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.9996419550366484, "mean_forecast_logit": 10.940900074953289, "cal_loss": 2.4380963096306547, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.005929504672940589, "grad_norm": 1.984375, "clip_frac": 0.0, "kl": 0.04362578205446031, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.005599449764597197, "grad_norm": 1.7109375, "clip_frac": 0.03930635838150289, "kl": 0.041116341393140396, "cal_loss": 0.0, "kl_old": 0.004117449377313515}]}
{"batch": 178, "split": "train", "rollout_s": 53.55, "update_s": 380.2, "reasoning_tokens": 0, "gpu_peak_gb": 32.91, "decisions": 961, "sec_per_decision": 0.05572636988358989, "gen_s": 0.002, "score_s": 45.234, "env_s": 5.572, "prompt_s": 2.308, "mean_reasoning_tokens": 0.0, "mean_options": 20.537981269510926, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.78125, "mean_return": 0.78125, "mean_bonus": 0.7814216528398615, "mean_length": 30.03125, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.9994049912064679, "mean_forecast_logit": 10.15446459068592, "cal_loss": 2.094378181636169, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": -0.011990918313735135, "grad_norm": 3.375, "clip_frac": 0.0, "kl": 0.007879199142016277, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": -0.011460188053712121, "grad_norm": 2.875, "clip_frac": 0.01040582726326743, "kl": 0.008594131141634296, "cal_loss": 0.0, "kl_old": 0.0016202540228939949}]}
{"batch": 179, "split": "train", "rollout_s": 41.49, "update_s": 253.33, "reasoning_tokens": 0, "gpu_peak_gb": 32.11, "decisions": 860, "sec_per_decision": 0.04824817596479904, "gen_s": 0.002, "score_s": 35.014, "env_s": 4.499, "prompt_s": 1.659, "mean_reasoning_tokens": 0.0, "mean_options": 13.396511627906976, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.9375, "mean_return": 0.9375, "mean_bonus": 0.9377852520171531, "mean_length": 26.875, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.9987311049256213, "mean_forecast_logit": 9.60068302154541, "cal_loss": 0.8366207762971368, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.047066334612282434, "grad_norm": 2.921875, "clip_frac": 0.0, "kl": 0.003106862923374205, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.04710981968024389, "grad_norm": 2.953125, "clip_frac": 0.011627906976744186, "kl": 0.002985308417322559, "cal_loss": 0.0, "kl_old": 0.001432212563448174}]}
{"batch": 180, "split": "train", "rollout_s": 36.99, "update_s": 259.58, "reasoning_tokens": 0, "gpu_peak_gb": 33.66, "decisions": 594, "sec_per_decision": 0.062276037855180426, "gen_s": 0.001, "score_s": 31.66, "env_s": 3.591, "prompt_s": 1.462, "mean_reasoning_tokens": 0.0, "mean_options": 24.65824915824916, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.0, "mean_bonus": 0.9999970098300095, "mean_length": 18.5625, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.9995222840244923, "mean_forecast_logit": 10.99213229927551, "cal_loss": 0.000500817678968088, "cal_loss_kind": "bce", "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 5.00006415375552e-05, "grad_norm": 0.796875, "clip_frac": 0.0, "kl": 0.001250016048546214, "cal_loss": 0.0, "kl_old": 0.0}, {"loss": 0.00020064166528425877, "grad_norm": 3.1875, "clip_frac": 0.008417508417508417, "kl": 0.005016041476572642, "cal_loss": 0.0, "kl_old": 0.0008730293323696663}]}
{"batch": 180, "split": "val", "eval_s": 139.22, "episodes": 80, "win_rate": 0.575, "mean_length": 39.1, "gpu_peak_gb": 17.43, "forecast_offset": 0.5510940154838135, "forecast_logloss": 2.5415979940983306, "forecast_ece": 0.5510940154838135, "forecast_auc_within": 0.596360408955494, "forecast_auc_t_only": 0.6556293525389156, "forecast_auc_t_plus": 0.6561686417185845, "forecast_auc_step_gain": 0.0005392891796688337, "forecast_saturation": 0.97346547314578, "forecast_brier": 0.5510516748175076, "forecast_brier_const": 0.2473177667597674, "mean_forecast": 0.9993037341538903, "mean_forecast_logit": 10.113453533338463, "forecast_auc": 0.5241603618733708, "forecast_auc_t0": 0.5888746803069054, "forecast_s_mean_win": 10.264105049927803, "forecast_s_mean_lose": 9.99108190746462, "decisions": 3128, "sec_per_decision": 0.0443799239595223, "gen_s": 0.003, "score_s": 117.485, "env_s": 14.467, "prompt_s": 5.876, "mean_reasoning_tokens": 0.0, "mean_options": 15.34878516624041, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.90s/it]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.90s/it]
finished 2026-11-28T04:07:58-05:00, wall time 21558 s
```

## Executor notes

_(executor: deviations from the issue, problems met, your reading of the results, open questions)_
