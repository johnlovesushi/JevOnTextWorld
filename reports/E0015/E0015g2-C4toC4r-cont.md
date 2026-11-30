# E0015g2-C4toC4r-cont: E0015 E0015g2-C4toC4r-cont

- commit: `82fe479f92954b27a037325231c18ff89c7a957f` on `exp/E0015-calibration-channels`
- host: kn019, device: NVIDIA L40S, torch 2.14.1, transformers 5.22.2
- started: 2026-11-27T22:10:28-0500; report generated: 2026-11-29T22:09:35-0500
- run dir: `runs/E0015g2-C4toC4r-cont`
- progress: 60 / 180 batches
- model: `runs/E0015g2-C4toC4r/checkpoints/batch0120`, seed 17, eval seeds [17, 23]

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

- incomplete: 60 of 180 batches

## Validation

| batch | win rate | forecast Brier | constant-forecast Brier w(1-w) | mean p_t | mean length | episodes | eval s |
|---|---|---|---|---|---|---|---|
| 130 | 0.55 | 0.4286 | 0.2425 | 0.7343 | 38.45 | 80 | 140.7 |
| 140 | 0.525 | 0.4048 | 0.2318 | 0.6349 | 39.6 | 80 | 147.4 |
| 150 | 0.55 | 0.4039 | 0.2455 | 0.6365 | 39.6 | 80 | 149.8 |
| 160 | 0.5625 | 0.3803 | 0.2492 | 0.727 | 38.23 | 80 | 138.8 |
| 170 | 0.575 | 0.408 | 0.2495 | 0.7742 | 35.26 | 80 | 127.9 |
| 180 | 0.5875 | 0.3801 | 0.2495 | 0.7516 | 34.38 | 80 | 126.9 |

Forecast logit s = l(yes) - l(no) during validation (one sample per decision, label z of its episode; AUC t0 uses the first decision of every episode only; the Brier columns above are over decisions too, w being the decision-weighted win rate):

| batch | AUC | AUC t0 | mean s (won) | mean s (lost) | mean s |
|---|---|---|---|---|---|
| 130 | 0.5613 | 0.5969 | 10.76 | 10.2 | 10.43 |
| 140 | 0.5583 | 0.599 | 10.55 | 9.964 | 10.18 |
| 150 | 0.5027 | 0.5672 | 10.58 | 10.47 | 10.52 |
| 160 | 0.5706 | 0.5987 | 10.72 | 10.01 | 10.34 |
| 170 | 0.5707 | 0.5898 | 10.54 | 9.868 | 10.19 |
| 180 | 0.6001 | 0.6231 | 10.61 | 9.68 | 10.13 |

Calibration of p_t during validation (offset = |mean p - win rate|, log loss with p clipped to [0.01, 0.99], ECE over 10 equal-width bins, AUC within games, AUC gain over the step index t, fraction of p <= 0.005 or >= 0.995):

| batch | offset | log loss | ECE | AUC within | AUC gain over t | saturation |
|---|---|---|---|---|---|---|
| 130 | 0.3211 | 1.492 | 0.4066 | 0.5936 | 0.04331 | 0.0751 |
| 140 | 0.2697 | 1.29 | 0.3849 | 0.5947 | 0.03229 | 0.03662 |
| 150 | 0.2034 | 1.258 | 0.375 | 0.5452 | 0.0198 | 0.02683 |
| 160 | 0.2548 | 1.351 | 0.3367 | 0.5859 | 0.04495 | 0.07685 |
| 170 | 0.2971 | 1.504 | 0.3803 | 0.587 | 0.03639 | 0.1553 |
| 180 | 0.2734 | 1.403 | 0.3478 | 0.5904 | 0.05281 | 0.1364 |

Sampling during validation (seconds are totals for the evaluation; the reasoning columns are the mean token count and the fractions ending with the answer prefix / EOS / the token cap):

| batch | s / decision | gen s | score s | env s | prompt s | reasoning tokens | answer | eos | cap | mean options |
|---|---|---|---|---|---|---|---|---|---|---|
| 130 | 0.04559 | 0.005 | 118.1 | 14.98 | 6.157 | 0 | – | – | – | – | 15.15 |
| 140 | 0.04639 | 0.004 | 109 | 13.6 | 5.607 | 0 | – | – | – | – | 15.05 |
| 150 | 0.04719 | 0.004 | 110.9 | 14.12 | 5.773 | 0 | – | – | – | – | 15.29 |
| 160 | 0.0451 | 0.004 | 116.3 | 14.62 | 6.052 | 0 | – | – | – | – | 14.71 |
| 170 | 0.0452 | 0.004 | 101.3 | 12.68 | 5.282 | 0 | – | – | – | – | 15.19 |
| 180 | 0.04602 | 0.004 | 106.9 | 13.29 | 5.448 | 0 | – | – | – | – | 16.15 |

## Training (mean over the first and last 10 batches)

| metric | first [121, 130] | last [171, 180] |
|---|---|---|
| win_rate | 0.7719 | 0.8688 |
| mean_return | 0.7719 | 0.8688 |
| mean_bonus | 0.736 | 0.8128 |
| mixed_groups | 1.5 | 0.9 |
| active_groups | 1.5 | 0.9 |
| mean_length | 28.26 | 24.93 |
| mean_forecast | 0.8116 | 0.8212 |
| mean_forecast_logit | 10.77 | 10.73 |
| cal_loss | 0.9952 | 0.7379 |
| platt_a | 1.126 | 1.143 |
| platt_b | -9.376 | -9.024 |
| decisions | 904.4 | 797.7 |
| reasoning_tokens | 0 | 0 |
| rollout_s | 61.41 | 47.39 |
| update_s | 417.2 | 329 |
| gen_s | 0.0021 | 0.0017 |
| score_s | 45.26 | 32.05 |
| env_s | 5.226 | 3.924 |
| prompt_s | 2.268 | 1.677 |
| mean_reasoning_tokens | 0 | 0 |
| reasoning_end_answer | – | – |
| reasoning_end_eos | – | – |
| reasoning_end_cap | – | – |
| reasoning_end_cap_in_think | – | – |
| mean_options | 24.33 | 21.2 |
| behavior_old_mean_abs_diff | 1.157e-09 | 7.618e-11 |
| lr | 2e-06 | 2e-06 |
| mean_conf | – | – |
| mean_conf_hat | – | – |
| conf_entropy | – | – |
| conf_brier | – | – |
| mean_abs_conf_adv | – | – |
| first_pass_loss | 0.1079 | 0.0887 |
| last_pass_loss | 0.1077 | 0.08787 |
| first_pass_grad_norm | 5.459 | 3.663 |
| last_pass_grad_norm | 4.388 | 3.304 |
| first_pass_clip_frac | 0 | 0 |
| last_pass_clip_frac | 0.03045 | 0.02219 |
| first_pass_kl | 0.02211 | 0.006956 |
| last_pass_kl | 0.02287 | 0.008273 |
| first_pass_cal_loss | 0.9952 | 0.7379 |
| last_pass_cal_loss | 0.9913 | 0.7294 |
| first_pass_kl_old | -2.403e-11 | 0 |
| last_pass_kl_old | 0.003333 | 0.002087 |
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
| sec_per_decision | 0.0679 | 0.05941 |
| sec_per_decision_with_update | 0.5292 | 0.4719 |

- peak GPU memory: 35.9 GiB
- max sampling vs training log-prob diff: 3.338e-06
- cal_loss is the bce loss of the rollout forecasts (logged also when alpha = 0); first/last_pass_cal_loss are the values inside the update (0 when alpha = 0)

## Log tail

```
{"batch": 162, "split": "train", "rollout_s": 51.14, "update_s": 394.62, "reasoning_tokens": 0, "gpu_peak_gb": 33.71, "decisions": 886, "sec_per_decision": 0.057718835888813096, "gen_s": 0.001, "score_s": 39.328, "env_s": 4.061, "prompt_s": 1.87, "mean_reasoning_tokens": 0.0, "mean_options": 21.141083521444695, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.875, "mean_return": 0.875, "mean_bonus": 0.8010673804108359, "mean_length": 27.6875, "mixed_groups": 2, "active_groups": 2, "mean_forecast": 0.8424301978046155, "mean_forecast_logit": 11.315125073590075, "cal_loss": 0.8056402775085684, "cal_loss_kind": "bce", "platt_a": 1.0858635902404785, "platt_b": -9.162240028381348, "sampling_vs_old_max_abs_logp_diff": 1.1734664440155029e-07, "behavior_old_mean_abs_diff": 1.324454225751132e-10, "lr": 2e-06, "passes": [{"loss": 0.10631873747013287, "grad_norm": 7.40625, "clip_frac": 0.0, "kl": 0.014042663420698005, "cal_loss": 0.8056402775085709, "kl_old": 0.0}, {"loss": 0.10703294470447133, "grad_norm": 6.71875, "clip_frac": 0.02144469525959368, "kl": 0.01542598580868853, "cal_loss": 0.8028916108077871, "kl_old": 0.0021190307613958353}]}
{"batch": 163, "split": "train", "rollout_s": 43.05, "update_s": 350.44, "reasoning_tokens": 0, "gpu_peak_gb": 33.39, "decisions": 764, "sec_per_decision": 0.056341786347134576, "gen_s": 0.002, "score_s": 36.458, "env_s": 4.399, "prompt_s": 1.715, "mean_reasoning_tokens": 0.0, "mean_options": 26.87041884816754, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.0, "mean_bonus": 0.8281492134160967, "mean_length": 23.875, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.7012090707238622, "mean_forecast_logit": 10.059842427987704, "cal_loss": 0.7675489057787076, "cal_loss_kind": "bce", "platt_a": 1.0972039699554443, "platt_b": -9.145851135253906, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.07678260910626733, "grad_norm": 0.10791015625, "clip_frac": 0.0, "kl": 0.0006929587101699039, "cal_loss": 0.7675489057787079, "kl_old": 0.0}, {"loss": 0.07517868713859954, "grad_norm": 0.1337890625, "clip_frac": 0.007853403141361256, "kl": 0.001252251199376097, "cal_loss": 0.7512859614842691, "kl_old": 0.0006021762081465796}]}
{"batch": 164, "split": "train", "rollout_s": 52.83, "update_s": 424.09, "reasoning_tokens": 0, "gpu_peak_gb": 35.9, "decisions": 901, "sec_per_decision": 0.05864001114281116, "gen_s": 0.002, "score_s": 45.03, "env_s": 5.085, "prompt_s": 2.294, "mean_reasoning_tokens": 0.0, "mean_options": 23.458379578246394, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.9375, "mean_return": 0.9375, "mean_bonus": 0.7598342516276095, "mean_length": 28.15625, "mixed_groups": 2, "active_groups": 2, "mean_forecast": 0.6929496772683946, "mean_forecast_logit": 9.779059447141387, "cal_loss": 0.8554478115909214, "cal_loss_kind": "bce", "platt_a": 1.1092604398727417, "platt_b": -9.128260612487793, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.11743604493562998, "grad_norm": 5.28125, "clip_frac": 0.0, "kl": 0.12047822306474612, "cal_loss": 0.8554478115909185, "kl_old": 0.0}, {"loss": 0.11732265212251036, "grad_norm": 5.03125, "clip_frac": 0.011098779134295227, "kl": 0.12086284649897255, "cal_loss": 0.8508088783954939, "kl_old": 0.0009689073716099069}]}
{"batch": 165, "split": "train", "rollout_s": 46.7, "update_s": 243.26, "reasoning_tokens": 0, "gpu_peak_gb": 30.95, "decisions": 631, "sec_per_decision": 0.07400680608492456, "gen_s": 0.001, "score_s": 12.704, "env_s": 2.374, "prompt_s": 0.622, "mean_reasoning_tokens": 0.0, "mean_options": 20.58161648177496, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5625, "mean_return": 0.5625, "mean_bonus": 0.6683317486098586, "mean_length": 19.71875, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.8136623481158669, "mean_forecast_logit": 10.637680365053107, "cal_loss": 1.1718134792268993, "cal_loss_kind": "bce", "platt_a": 1.1221411228179932, "platt_b": -9.109442710876465, "sampling_vs_old_max_abs_logp_diff": 1.0728836059570312e-06, "behavior_old_mean_abs_diff": 2.2611508467684833e-09, "lr": 2e-06, "passes": [{"loss": 0.1180647451632808, "grad_norm": 4.28125, "clip_frac": 0.0, "kl": 0.006816311685588864, "cal_loss": 1.171813479226898, "kl_old": 0.0}, {"loss": 0.11994851765140169, "grad_norm": 4.5, "clip_frac": 0.03645007923930269, "kl": 0.007552967414074472, "cal_loss": 1.1797856666462994, "kl_old": 0.0031438891181099432}]}
{"batch": 166, "split": "train", "rollout_s": 44.83, "update_s": 369.28, "reasoning_tokens": 0, "gpu_peak_gb": 35.76, "decisions": 779, "sec_per_decision": 0.057549817877342216, "gen_s": 0.002, "score_s": 38.883, "env_s": 3.742, "prompt_s": 1.868, "mean_reasoning_tokens": 0.0, "mean_options": 24.804878048780488, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.96875, "mean_return": 0.96875, "mean_bonus": 0.8698158099820793, "mean_length": 24.34375, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.845818035228032, "mean_forecast_logit": 11.018692538123076, "cal_loss": 0.4546168967964676, "cal_loss_kind": "bce", "platt_a": 1.1290382146835327, "platt_b": -9.096445083618164, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.052872070489130785, "grad_norm": 4.5, "clip_frac": 0.0, "kl": 0.004971008268100306, "cal_loss": 0.45461689679646655, "kl_old": 0.0}, {"loss": 0.051337967709589094, "grad_norm": 5.78125, "clip_frac": 0.01540436456996149, "kl": 0.003643303811813973, "cal_loss": 0.43669168852769447, "kl_old": 0.001783215724151768}]}
{"batch": 167, "split": "train", "rollout_s": 44.63, "update_s": 347.23, "reasoning_tokens": 0, "gpu_peak_gb": 31.97, "decisions": 918, "sec_per_decision": 0.04861748634080741, "gen_s": 0.002, "score_s": 37.643, "env_s": 4.605, "prompt_s": 1.98, "mean_reasoning_tokens": 0.0, "mean_options": 18.676470588235293, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.84375, "mean_return": 0.84375, "mean_bonus": 0.779113590088681, "mean_length": 28.6875, "mixed_groups": 2, "active_groups": 2, "mean_forecast": 0.8088765661724212, "mean_forecast_logit": 10.455979812638692, "cal_loss": 0.8798571919882321, "cal_loss_kind": "bce", "platt_a": 1.1346427202224731, "platt_b": -9.084993362426758, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.12442928347116045, "grad_norm": 8.8125, "clip_frac": 0.0, "kl": 0.006702373114401654, "cal_loss": 0.8798571919882323, "kl_old": 0.0}, {"loss": 0.12356835974399338, "grad_norm": 7.6875, "clip_frac": 0.02287581699346405, "kl": 0.008582696845974137, "cal_loss": 0.8805956768239613, "kl_old": 0.002069179593607751}]}
{"batch": 168, "split": "train", "rollout_s": 57.97, "update_s": 411.71, "reasoning_tokens": 0, "gpu_peak_gb": 33.03, "decisions": 1101, "sec_per_decision": 0.052648366093094194, "gen_s": 0.003, "score_s": 48.554, "env_s": 6.462, "prompt_s": 2.468, "mean_reasoning_tokens": 0.0, "mean_options": 17.77656675749319, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.90625, "mean_return": 0.90625, "mean_bonus": 0.7961872737130337, "mean_length": 34.40625, "mixed_groups": 3, "active_groups": 3, "mean_forecast": 0.8035562480701519, "mean_forecast_logit": 10.341036771450337, "cal_loss": 1.001973213147045, "cal_loss_kind": "bce", "platt_a": 1.1386300325393677, "platt_b": -9.075065612792969, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.21037010968391456, "grad_norm": 10.125, "clip_frac": 0.0, "kl": 0.005125743963459478, "cal_loss": 1.0019732131470451, "kl_old": 0.0}, {"loss": 0.210652877642179, "grad_norm": 8.875, "clip_frac": 0.018165304268846504, "kl": 0.0055537535450284605, "cal_loss": 1.0062813952292797, "kl_old": 0.0028861840674273}]}
{"batch": 169, "split": "train", "rollout_s": 52.04, "update_s": 322.79, "reasoning_tokens": 0, "gpu_peak_gb": 33.75, "decisions": 728, "sec_per_decision": 0.07148153048295242, "gen_s": 0.002, "score_s": 44.221, "env_s": 5.09, "prompt_s": 2.283, "mean_reasoning_tokens": 0.0, "mean_options": 21.785714285714285, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.7617592804023778, "mean_length": 22.75, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.7749130574718968, "mean_forecast_logit": 10.308935000346256, "cal_loss": 1.043519232697986, "cal_loss_kind": "bce", "platt_a": 1.1402041912078857, "platt_b": -9.067154884338379, "sampling_vs_old_max_abs_logp_diff": 1.1920928955078125e-07, "behavior_old_mean_abs_diff": 1.6374902410821602e-10, "lr": 2e-06, "passes": [{"loss": 0.10475124502555477, "grad_norm": 0.51953125, "clip_frac": 0.0, "kl": 0.009983010631789635, "cal_loss": 1.0435192326979865, "kl_old": 0.0}, {"loss": 0.10374669210744081, "grad_norm": 0.388671875, "clip_frac": 0.03296703296703297, "kl": 0.008452600768680268, "cal_loss": 1.034085865709768, "kl_old": 0.003686249338008545}]}
{"batch": 170, "split": "train", "rollout_s": 36.64, "update_s": 264.56, "reasoning_tokens": 0, "gpu_peak_gb": 33.84, "decisions": 596, "sec_per_decision": 0.06147157065820374, "gen_s": 0.001, "score_s": 24.103, "env_s": 2.743, "prompt_s": 1.261, "mean_reasoning_tokens": 0.0, "mean_options": 22.654362416107382, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.0, "mean_bonus": 0.9056644747017965, "mean_length": 18.625, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.8585974677690874, "mean_forecast_logit": 11.60998379944155, "cal_loss": 0.3140132281232661, "cal_loss_kind": "bce", "platt_a": 1.13920259475708, "platt_b": -9.061454772949219, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.031417889871338645, "grad_norm": 0.043212890625, "clip_frac": 0.0, "kl": 0.0004141744980597036, "cal_loss": 0.31401322812326676, "kl_old": 0.0}, {"loss": 0.03135756254962452, "grad_norm": 0.044677734375, "clip_frac": 0.003355704697986577, "kl": 0.0005119103227647591, "cal_loss": 0.31337085744201393, "kl_old": 0.0002733734030051519}]}
{"batch": 170, "split": "val", "eval_s": 127.87, "episodes": 80, "win_rate": 0.575, "mean_length": 35.2625, "gpu_peak_gb": 17.43, "forecast_offset": 0.29706195193860846, "forecast_logloss": 1.5039331532876687, "forecast_ece": 0.3803124932406516, "forecast_auc_within": 0.5869828300903444, "forecast_auc_t_only": 0.6380265444380084, "forecast_auc_t_plus": 0.6744198755886871, "forecast_auc_step_gain": 0.036393331150678665, "forecast_saturation": 0.1552640907479617, "forecast_brier": 0.40800538234845424, "forecast_brier_const": 0.2494772268702813, "mean_forecast": 0.7741977193969566, "mean_forecast_logit": 10.186190905025013, "forecast_auc": 0.5707066764046642, "forecast_auc_t0": 0.5898337595907929, "forecast_s_mean_win": 10.535301718633916, "forecast_s_mean_lose": 9.867612494775804, "decisions": 2821, "sec_per_decision": 0.045199690537856684, "gen_s": 0.004, "score_s": 101.287, "env_s": 12.675, "prompt_s": 5.282, "mean_reasoning_tokens": 0.0, "mean_options": 15.190712513293159, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.18s/it]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.18s/it]
{"batch": 171, "split": "train", "rollout_s": 32.54, "update_s": 250.81, "reasoning_tokens": 0, "gpu_peak_gb": 32.73, "decisions": 607, "sec_per_decision": 0.0536079143574446, "gen_s": 0.001, "score_s": 27.592, "env_s": 3.397, "prompt_s": 1.328, "mean_reasoning_tokens": 0.0, "mean_options": 22.614497528830313, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.0, "mean_bonus": 0.8549501239470766, "mean_length": 18.96875, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.7759415246070634, "mean_forecast_logit": 10.626157656925711, "cal_loss": 0.48913798746131004, "cal_loss_kind": "bce", "platt_a": 1.1396020650863647, "platt_b": -9.054652214050293, "sampling_vs_old_max_abs_logp_diff": 1.1548399925231934e-07, "behavior_old_mean_abs_diff": 3.8050741104553324e-10, "lr": 2e-06, "passes": [{"loss": 0.04904684160554851, "grad_norm": 0.26953125, "clip_frac": 0.0, "kl": 0.0033260446329673966, "cal_loss": 0.48913798746131115, "kl_old": 0.0}, {"loss": 0.048009617749876554, "grad_norm": 0.224609375, "clip_frac": 0.013179571663920923, "kl": 0.0032018372241016052, "cal_loss": 0.4788154285091637, "kl_old": 0.0010013785550778936}]}
{"batch": 172, "split": "train", "rollout_s": 56.92, "update_s": 445.12, "reasoning_tokens": 0, "gpu_peak_gb": 33.62, "decisions": 1019, "sec_per_decision": 0.055858388616245556, "gen_s": 0.004, "score_s": 47.981, "env_s": 5.696, "prompt_s": 2.781, "mean_reasoning_tokens": 0.0, "mean_options": 21.068694798822374, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.84375, "mean_return": 0.84375, "mean_bonus": 0.7970258286694434, "mean_length": 31.84375, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.8414462497265931, "mean_forecast_logit": 10.768923374808688, "cal_loss": 0.8260365548472602, "cal_loss_kind": "bce", "platt_a": 1.1430349349975586, "platt_b": -9.044940948486328, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.09349666530205691, "grad_norm": 4.40625, "clip_frac": 0.0, "kl": 0.011908560456067285, "cal_loss": 0.8260365548472599, "kl_old": 0.0}, {"loss": 0.0949460942365874, "grad_norm": 4.28125, "clip_frac": 0.040235525024533855, "kl": 0.01385670311302497, "cal_loss": 0.832434597776112, "kl_old": 0.0031485376227007294}]}
{"batch": 173, "split": "train", "rollout_s": 34.82, "update_s": 280.97, "reasoning_tokens": 0, "gpu_peak_gb": 31.97, "decisions": 642, "sec_per_decision": 0.05424143146503009, "gen_s": 0.001, "score_s": 29.328, "env_s": 3.673, "prompt_s": 1.483, "mean_reasoning_tokens": 0.0, "mean_options": 24.353582554517136, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.0, "mean_bonus": 0.9166452935370593, "mean_length": 20.0625, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.8531965224936929, "mean_forecast_logit": 11.273169585848894, "cal_loss": 0.26065956310442145, "cal_loss_kind": "bce", "platt_a": 1.1456722021102905, "platt_b": -9.035948753356934, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.026136445130307884, "grad_norm": 0.181640625, "clip_frac": 0.0, "kl": 0.0017622233578693627, "cal_loss": 0.26065956310442084, "kl_old": 0.0}, {"loss": 0.025424117681478897, "grad_norm": 0.1591796875, "clip_frac": 0.00778816199376947, "kl": 0.0015365010348126749, "cal_loss": 0.25362657830388596, "kl_old": 0.00037022004617708867}]}
{"batch": 174, "split": "train", "rollout_s": 48.12, "update_s": 319.53, "reasoning_tokens": 0, "gpu_peak_gb": 33.65, "decisions": 692, "sec_per_decision": 0.06953269277693909, "gen_s": 0.001, "score_s": 25.552, "env_s": 3.17, "prompt_s": 1.273, "mean_reasoning_tokens": 0.0, "mean_options": 24.90028901734104, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.96875, "mean_return": 0.96875, "mean_bonus": 0.9157455045607459, "mean_length": 21.625, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.8781422609624835, "mean_forecast_logit": 11.03087630023846, "cal_loss": 0.2657987591207445, "cal_loss_kind": "bce", "platt_a": 1.14944326877594, "platt_b": -9.026256561279297, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.02006134898775258, "grad_norm": 2.625, "clip_frac": 0.0, "kl": 0.007821698813801028, "cal_loss": 0.26579875912074435, "kl_old": 0.0}, {"loss": 0.02145348743271236, "grad_norm": 2.40625, "clip_frac": 0.014450867052023121, "kl": 0.010145539021847762, "cal_loss": 0.28154644832003667, "kl_old": 0.0017269828243751746}]}
{"batch": 175, "split": "train", "rollout_s": 47.35, "update_s": 373.25, "reasoning_tokens": 0, "gpu_peak_gb": 34.21, "decisions": 875, "sec_per_decision": 0.054110791615077425, "gen_s": 0.002, "score_s": 39.668, "env_s": 5.024, "prompt_s": 2.26, "mean_reasoning_tokens": 0.0, "mean_options": 21.136, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.71875, "mean_return": 0.71875, "mean_bonus": 0.7259691362430586, "mean_length": 27.34375, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.8913104097268411, "mean_forecast_logit": 11.08523498753139, "cal_loss": 1.2623493726870432, "cal_loss_kind": "bce", "platt_a": 1.1543614864349365, "platt_b": -9.01601791381836, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.16623422736729943, "grad_norm": 7.96875, "clip_frac": 0.0, "kl": 0.012364366125759127, "cal_loss": 1.2623493726870432, "kl_old": 0.0}, {"loss": 0.16604489022786062, "grad_norm": 7.53125, "clip_frac": 0.026285714285714287, "kl": 0.01656810006461652, "cal_loss": 1.2578031160526164, "kl_old": 0.0027209057807922364}]}
{"batch": 176, "split": "train", "rollout_s": 75.26, "update_s": 430.01, "reasoning_tokens": 0, "gpu_peak_gb": 33.36, "decisions": 1016, "sec_per_decision": 0.07407693928620947, "gen_s": 0.001, "score_s": 25.99, "env_s": 3.08, "prompt_s": 1.283, "mean_reasoning_tokens": 0.0, "mean_options": 20.188976377952756, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.65625, "mean_return": 0.65625, "mean_bonus": 0.6983243518963416, "mean_length": 31.75, "mixed_groups": 2, "active_groups": 2, "mean_forecast": 0.8452202744935969, "mean_forecast_logit": 10.605178649031272, "cal_loss": 1.4425759845886663, "cal_loss_kind": "bce", "platt_a": 1.1541804075241089, "platt_b": -9.010676383972168, "sampling_vs_old_max_abs_logp_diff": 3.8743019104003906e-07, "behavior_old_mean_abs_diff": 3.813289281890148e-10, "lr": 2e-06, "passes": [{"loss": 0.21753132179158996, "grad_norm": 6.71875, "clip_frac": 0.0, "kl": 0.009386543071858405, "cal_loss": 1.4425759845886659, "kl_old": 0.0}, {"loss": 0.2134460849468951, "grad_norm": 6.53125, "clip_frac": 0.03248031496062992, "kl": 0.011135616939153072, "cal_loss": 1.410945451384018, "kl_old": 0.0027863527024824786}]}
{"batch": 177, "split": "train", "rollout_s": 59.26, "update_s": 348.66, "reasoning_tokens": 0, "gpu_peak_gb": 33.65, "decisions": 877, "sec_per_decision": 0.06757456465213302, "gen_s": 0.001, "score_s": 23.523, "env_s": 2.735, "prompt_s": 1.242, "mean_reasoning_tokens": 0.0, "mean_options": 18.43557582668187, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.84375, "mean_return": 0.84375, "mean_bonus": 0.7939760770204383, "mean_length": 27.40625, "mixed_groups": 2, "active_groups": 2, "mean_forecast": 0.874161497210848, "mean_forecast_logit": 11.02613572845981, "cal_loss": 0.7897957509942812, "cal_loss_kind": "bce", "platt_a": 1.1476339101791382, "platt_b": -9.011311531066895, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.05710556329086014, "grad_norm": 4.4375, "clip_frac": 0.0, "kl": 0.011025638162255907, "cal_loss": 0.7897957509942819, "kl_old": 0.0}, {"loss": 0.0570362834142073, "grad_norm": 3.84375, "clip_frac": 0.04218928164196123, "kl": 0.012075321544624793, "cal_loss": 0.780329302881742, "kl_old": 0.004389353597721461}]}
{"batch": 178, "split": "train", "rollout_s": 40.72, "update_s": 323.92, "reasoning_tokens": 0, "gpu_peak_gb": 32.93, "decisions": 807, "sec_per_decision": 0.0504554357965935, "gen_s": 0.002, "score_s": 34.061, "env_s": 4.269, "prompt_s": 1.824, "mean_reasoning_tokens": 0.0, "mean_options": 21.086741016109045, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.71875, "mean_return": 0.71875, "mean_bonus": 0.675008246684397, "mean_length": 25.21875, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.7721345831341164, "mean_forecast_logit": 10.15971925208412, "cal_loss": 1.2067678286363037, "cal_loss_kind": "bce", "platt_a": 1.1399266719818115, "platt_b": -9.012925148010254, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.1238108012566892, "grad_norm": 6.46875, "clip_frac": 0.0, "kl": 0.00900875811914093, "cal_loss": 1.2067678286363073, "kl_old": 0.0}, {"loss": 0.12005833339183036, "grad_norm": 3.359375, "clip_frac": 0.023543990086741014, "kl": 0.009595675915749075, "cal_loss": 1.1770927261049957, "kl_old": 0.0021449272812816144}]}
{"batch": 179, "split": "train", "rollout_s": 41.74, "update_s": 255.73, "reasoning_tokens": 0, "gpu_peak_gb": 32.1, "decisions": 848, "sec_per_decision": 0.04922486729217025, "gen_s": 0.003, "score_s": 35.087, "env_s": 4.55, "prompt_s": 1.775, "mean_reasoning_tokens": 0.0, "mean_options": 13.548349056603774, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.9375, "mean_return": 0.9375, "mean_bonus": 0.8622026592791783, "mean_length": 26.5, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.6494274268474294, "mean_forecast_logit": 9.580452993230999, "cal_loss": 0.47191407287388665, "cal_loss_kind": "bce", "platt_a": 1.131240963935852, "platt_b": -9.015064239501953, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.09711522743751289, "grad_norm": 3.484375, "clip_frac": 0.0, "kl": 0.0022254839468302946, "cal_loss": 0.4719140728738883, "kl_old": 0.0}, {"loss": 0.09703700235088775, "grad_norm": 4.1875, "clip_frac": 0.008254716981132075, "kl": 0.0030412931465904685, "cal_loss": 0.4693104989526902, "kl_old": 0.001687804272152343}]}
{"batch": 180, "split": "train", "rollout_s": 37.21, "update_s": 262.42, "reasoning_tokens": 0, "gpu_peak_gb": 33.66, "decisions": 594, "sec_per_decision": 0.0626433561948012, "gen_s": 0.001, "score_s": 31.743, "env_s": 3.647, "prompt_s": 1.522, "mean_reasoning_tokens": 0.0, "mean_options": 24.65824915824916, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.0, "mean_bonus": 0.8877090143115134, "mean_length": 18.5625, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.830848623571999, "mean_forecast_logit": 11.113694627678354, "cal_loss": 0.3638559316407606, "cal_loss_kind": "bce", "platt_a": 1.1249184608459473, "platt_b": -9.014932632446289, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.03641495804421968, "grad_norm": 0.06640625, "clip_frac": 0.0, "kl": 0.0007340934728139134, "cal_loss": 0.3638559316407597, "kl_old": 0.0}, {"loss": 0.03523911235175925, "grad_norm": 0.515625, "clip_frac": 0.013468013468013467, "kl": 0.0015745948537889938, "cal_loss": 0.35176127809892244, "kl_old": 0.0008950243493924639}]}
{"batch": 180, "split": "val", "eval_s": 126.93, "episodes": 80, "win_rate": 0.5875, "mean_length": 34.375, "gpu_peak_gb": 17.43, "forecast_offset": 0.27343929359452285, "forecast_logloss": 1.4026254570592336, "forecast_ece": 0.3477698698761788, "forecast_auc_within": 0.5904186752219704, "forecast_auc_t_only": 0.6585143281090605, "forecast_auc_t_plus": 0.7113199348180337, "forecast_auc_step_gain": 0.05280560670897316, "forecast_saturation": 0.13636363636363635, "forecast_brier": 0.3801066538588592, "forecast_brier_const": 0.24952396694214873, "mean_forecast": 0.751621111776341, "mean_forecast_logit": 10.126243963068182, "forecast_auc": 0.6001187053695632, "forecast_auc_t0": 0.6231463571889104, "forecast_s_mean_win": 10.613582815598173, "forecast_s_mean_lose": 9.679658185314219, "decisions": 2750, "sec_per_decision": 0.046020971558310766, "gen_s": 0.004, "score_s": 106.913, "env_s": 13.285, "prompt_s": 5.448, "mean_reasoning_tokens": 0.0, "mean_options": 16.151272727272726, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:04<00:00,  4.97s/it]
Writing model shards: 100%|██████████| 1/1 [00:04<00:00,  4.97s/it]
finished 2026-11-28T05:32:40-05:00, wall time 26600 s
```

## Executor notes

_(executor: deviations from the issue, problems met, your reading of the results, open questions)_
