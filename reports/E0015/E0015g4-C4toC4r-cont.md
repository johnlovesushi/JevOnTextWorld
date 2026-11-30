# E0015g4-C4toC4r-cont: E0015 E0015g4-C4toC4r-cont

- commit: `82fe479f92954b27a037325231c18ff89c7a957f` on `exp/E0015-calibration-channels`
- host: kn023, device: NVIDIA L40S, torch 2.14.1, transformers 5.22.2
- started: 2026-11-27T22:10:28-0500; report generated: 2026-11-29T22:09:40-0500
- run dir: `runs/E0015g4-C4toC4r-cont`
- progress: 60 / 180 batches
- model: `runs/E0015g4-C4toC4r/checkpoints/batch0120`, seed 17, eval seeds [17, 23]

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

- incomplete: 60 of 180 batches

## Validation

| batch | win rate | forecast Brier | constant-forecast Brier w(1-w) | mean p_t | mean length | episodes | eval s |
|---|---|---|---|---|---|---|---|
| 130 | 0.575 | 0.2176 | 0.2492 | 0.421 | 37.2 | 80 | 134.6 |
| 140 | 0.5875 | 0.3184 | 0.2495 | 0.7334 | 34.8 | 80 | 125.4 |
| 150 | 0.525 | 0.2679 | 0.2327 | 0.6158 | 35.61 | 80 | 132.6 |
| 160 | 0.55 | 0.3444 | 0.24 | 0.7442 | 37.39 | 80 | 140.4 |
| 170 | 0.5625 | 0.2303 | 0.2386 | 0.5587 | 38.83 | 80 | 145.7 |
| 180 | 0.5625 | 0.2373 | 0.2401 | 0.5441 | 40.59 | 80 | 144.3 |

Forecast logit s = l(yes) - l(no) during validation (one sample per decision, label z of its episode; AUC t0 uses the first decision of every episode only; the Brier columns above are over decisions too, w being the decision-weighted win rate):

| batch | AUC | AUC t0 | mean s (won) | mean s (lost) | mean s |
|---|---|---|---|---|---|
| 130 | 0.7392 | 0.757 | 12.37 | 10.59 | 11.43 |
| 140 | 0.696 | 0.7382 | 13.81 | 12.26 | 13 |
| 150 | 0.771 | 0.7675 | 13.6 | 11.31 | 12.15 |
| 160 | 0.7423 | 0.7181 | 14.23 | 12.24 | 13.04 |
| 170 | 0.7703 | 0.7667 | 13.73 | 11.46 | 12.35 |
| 180 | 0.7481 | 0.6498 | 13.74 | 11.42 | 12.35 |

Calibration of p_t during validation (offset = |mean p - win rate|, log loss with p clipped to [0.01, 0.99], ECE over 10 equal-width bins, AUC within games, AUC gain over the step index t, fraction of p <= 0.005 or >= 0.995):

| batch | offset | log loss | ECE | AUC within | AUC gain over t | saturation |
|---|---|---|---|---|---|---|
| 130 | 0.05141 | 0.6544 | 0.1043 | 0.626 | 0.1059 | 0.000672 |
| 140 | 0.2568 | 0.9819 | 0.2969 | 0.5393 | 0.06788 | 0.05819 |
| 150 | 0.2472 | 0.8186 | 0.2685 | 0.6811 | 0.09671 | 0.03054 |
| 160 | 0.344 | 1.072 | 0.3446 | 0.6215 | 0.08546 | 0.0769 |
| 170 | 0.1656 | 0.6817 | 0.1885 | 0.6383 | 0.0885 | 0.01191 |
| 180 | 0.1437 | 0.7173 | 0.1998 | 0.634 | 0.08914 | 0.02587 |

Sampling during validation (seconds are totals for the evaluation; the reasoning columns are the mean token count and the fractions ending with the answer prefix / EOS / the token cap):

| batch | s / decision | gen s | score s | env s | prompt s | reasoning tokens | answer | eos | cap | mean options |
|---|---|---|---|---|---|---|---|---|---|---|
| 130 | 0.04482 | 0.003 | 112.5 | 14.17 | 5.679 | 0 | – | – | – | – | 15.61 |
| 140 | 0.0448 | 0.003 | 104.7 | 13.31 | 5.265 | 0 | – | – | – | – | 16.74 |
| 150 | 0.04634 | 0.003 | 111.3 | 14.14 | 5.65 | 0 | – | – | – | – | 15.74 |
| 160 | 0.04657 | 0.003 | 100.2 | 12.8 | 5.046 | 0 | – | – | – | – | 15.23 |
| 170 | 0.04672 | 0.003 | 106.2 | 13.51 | 5.455 | 0 | – | – | – | – | 15.41 |
| 180 | 0.04427 | 0.003 | 121.5 | 14.91 | 6.244 | 0 | – | – | – | – | 15.36 |

## Training (mean over the first and last 10 batches)

| metric | first [121, 130] | last [171, 180] |
|---|---|---|
| win_rate | 0.7969 | 0.8531 |
| mean_return | 0.7969 | 0.8531 |
| mean_bonus | 0.8882 | 0.9257 |
| mixed_groups | 1 | 0.9 |
| active_groups | 1 | 0.9 |
| mean_length | 27.37 | 24.98 |
| mean_forecast | 0.7401 | 0.7992 |
| mean_forecast_logit | 14.14 | 14.39 |
| cal_loss | 0.3889 | 0.2445 |
| platt_a | 0.8915 | 0.8881 |
| platt_b | -10.37 | -10.36 |
| decisions | 875.9 | 799.5 |
| reasoning_tokens | 0 | 0 |
| rollout_s | 60.18 | 46.51 |
| update_s | 414.6 | 327.9 |
| gen_s | 0.0015 | 0.0013 |
| score_s | 45.83 | 32.8 |
| env_s | 5.128 | 4.138 |
| prompt_s | 2.227 | 1.633 |
| mean_reasoning_tokens | 0 | 0 |
| reasoning_end_answer | – | – |
| reasoning_end_eos | – | – |
| reasoning_end_cap | – | – |
| reasoning_end_cap_in_think | – | – |
| mean_options | 25.03 | 21.17 |
| behavior_old_mean_abs_diff | 8.23e-10 | 5.638e-10 |
| lr | 2e-06 | 2e-06 |
| mean_conf | – | – |
| mean_conf_hat | – | – |
| conf_entropy | – | – |
| conf_brier | – | – |
| mean_abs_conf_adv | – | – |
| first_pass_loss | 0.0441 | 0.0349 |
| last_pass_loss | 0.04237 | 0.03483 |
| first_pass_grad_norm | 24.25 | 11.4 |
| last_pass_grad_norm | 21.46 | 10.87 |
| first_pass_clip_frac | 0 | 0 |
| last_pass_clip_frac | 0.02931 | 0.02151 |
| first_pass_kl | 0.005514 | 0.0075 |
| last_pass_kl | 0.005962 | 0.007922 |
| first_pass_cal_loss | 0.3889 | 0.2445 |
| last_pass_cal_loss | 0.37 | 0.2431 |
| first_pass_kl_old | 9.965e-12 | 0 |
| last_pass_kl_old | 0.00245 | 0.001861 |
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
| sec_per_decision | 0.0687 | 0.05818 |
| sec_per_decision_with_update | 0.5421 | 0.4684 |

- peak GPU memory: 36.49 GiB
- max sampling vs training log-prob diff: 1.907e-06
- cal_loss is the bce loss of the rollout forecasts (logged also when alpha = 0); first/last_pass_cal_loss are the values inside the update (0 when alpha = 0)

## Log tail

```
{"batch": 162, "split": "train", "rollout_s": 53.49, "update_s": 406.42, "reasoning_tokens": 0, "gpu_peak_gb": 34.29, "decisions": 935, "sec_per_decision": 0.05721376388468207, "gen_s": 0.001, "score_s": 38.757, "env_s": 3.988, "prompt_s": 1.807, "mean_reasoning_tokens": 0.0, "mean_options": 20.345454545454544, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.8125, "mean_return": 0.8125, "mean_bonus": 0.8920347975391162, "mean_length": 29.21875, "mixed_groups": 2, "active_groups": 2, "mean_forecast": 0.8052836493056088, "mean_forecast_logit": 13.946957497418245, "cal_loss": 0.38430685230704026, "cal_loss_kind": "bce", "platt_a": 0.9297685027122498, "platt_b": -10.31855583190918, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.09127853057812274, "grad_norm": 19.5, "clip_frac": 0.0, "kl": 0.008423160874087985, "cal_loss": 0.3843068523070403, "kl_old": 0.0}, {"loss": 0.08877259212249555, "grad_norm": 16.75, "clip_frac": 0.040641711229946524, "kl": 0.0108844263535509, "cal_loss": 0.3699495958146201, "kl_old": 0.0037440170578778107}]}
{"batch": 163, "split": "train", "rollout_s": 43.85, "update_s": 355.14, "reasoning_tokens": 0, "gpu_peak_gb": 33.97, "decisions": 792, "sec_per_decision": 0.05536406479700647, "gen_s": 0.002, "score_s": 37.282, "env_s": 4.529, "prompt_s": 1.702, "mean_reasoning_tokens": 0.0, "mean_options": 25.92676767676768, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.0, "mean_bonus": 0.9904698403261731, "mean_length": 24.75, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.9197816770486157, "mean_forecast_logit": 14.740316340417573, "cal_loss": 0.07938699694719799, "cal_loss_kind": "bce", "platt_a": 0.9214076399803162, "platt_b": -10.32626724243164, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.007966253031867154, "grad_norm": 11.8125, "clip_frac": 0.0, "kl": 0.0006888320422788821, "cal_loss": 0.07938699694719789, "kl_old": 0.0}, {"loss": 0.008795496682921566, "grad_norm": 12.9375, "clip_frac": 0.015151515151515152, "kl": 0.0007443271108943821, "cal_loss": 0.08765723586961353, "kl_old": 0.000813682046201494}]}
{"batch": 164, "split": "train", "rollout_s": 53.44, "update_s": 422.02, "reasoning_tokens": 0, "gpu_peak_gb": 36.49, "decisions": 902, "sec_per_decision": 0.05924377869608133, "gen_s": 0.002, "score_s": 45.529, "env_s": 5.135, "prompt_s": 2.353, "mean_reasoning_tokens": 0.0, "mean_options": 23.159645232815965, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.96875, "mean_return": 0.96875, "mean_bonus": 0.9340668556768611, "mean_length": 28.1875, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.7902750542341936, "mean_forecast_logit": 13.440142212844476, "cal_loss": 0.23714889610377698, "cal_loss_kind": "bce", "platt_a": 0.9159789085388184, "platt_b": -10.331257820129395, "sampling_vs_old_max_abs_logp_diff": 8.344650268554688e-07, "behavior_old_mean_abs_diff": 9.251275242300098e-10, "lr": 2e-06, "passes": [{"loss": 0.040661016312782294, "grad_norm": 21.125, "clip_frac": 0.0, "kl": 0.005212811633844536, "cal_loss": 0.2371488961037771, "kl_old": -1.3216107489000139e-10}, {"loss": 0.039153547266977284, "grad_norm": 20.0, "clip_frac": 0.017738359201773836, "kl": 0.005787578153097746, "cal_loss": 0.22895443315497926, "kl_old": 0.0017491304821555737}]}
{"batch": 165, "split": "train", "rollout_s": 35.8, "update_s": 201.13, "reasoning_tokens": 0, "gpu_peak_gb": 31.39, "decisions": 525, "sec_per_decision": 0.06819431713649204, "gen_s": 0.001, "score_s": 12.676, "env_s": 2.436, "prompt_s": 0.681, "mean_reasoning_tokens": 0.0, "mean_options": 21.35809523809524, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.5, "mean_bonus": 0.7027282655418305, "mean_length": 16.40625, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.7586343327803271, "mean_forecast_logit": 13.42888675508045, "cal_loss": 0.9508340312454396, "cal_loss_kind": "bce", "platt_a": 0.9153603911399841, "platt_b": -10.33143424987793, "sampling_vs_old_max_abs_logp_diff": 4.76837158203125e-07, "behavior_old_mean_abs_diff": 9.082612537202381e-10, "lr": 2e-06, "passes": [{"loss": 0.09529763092336907, "grad_norm": 61.5, "clip_frac": 0.0, "kl": 0.005355710064722121, "cal_loss": 0.9508340312454401, "kl_old": 0.0}, {"loss": 0.09416471545682725, "grad_norm": 61.0, "clip_frac": 0.022857142857142857, "kl": 0.006361303215939674, "cal_loss": 0.939102630673731, "kl_old": 0.00178516910189674}]}
{"batch": 166, "split": "train", "rollout_s": 44.91, "update_s": 347.29, "reasoning_tokens": 0, "gpu_peak_gb": 36.35, "decisions": 720, "sec_per_decision": 0.06237118873331282, "gen_s": 0.003, "score_s": 38.76, "env_s": 3.785, "prompt_s": 2.028, "mean_reasoning_tokens": 0.0, "mean_options": 25.541666666666668, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.96875, "mean_return": 0.96875, "mean_bonus": 0.9778205671083682, "mean_length": 22.5, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.8478680568643742, "mean_forecast_logit": 14.486553947130838, "cal_loss": 0.17493099443635127, "cal_loss_kind": "bce", "platt_a": 0.9073222875595093, "platt_b": -10.338516235351562, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.10718975976931233, "grad_norm": 6.59375, "clip_frac": 0.0, "kl": 0.0023394432268878692, "cal_loss": 0.17493099443635018, "kl_old": 0.0}, {"loss": 0.10697096430794772, "grad_norm": 6.5, "clip_frac": 0.0125, "kl": 0.0011633312007651303, "cal_loss": 0.1764432463223697, "kl_old": 0.0008075971570279863}]}
{"batch": 167, "split": "train", "rollout_s": 51.92, "update_s": 379.89, "reasoning_tokens": 0, "gpu_peak_gb": 32.55, "decisions": 1013, "sec_per_decision": 0.05125862095221833, "gen_s": 0.002, "score_s": 43.915, "env_s": 5.358, "prompt_s": 2.23, "mean_reasoning_tokens": 0.0, "mean_options": 18.053307008884502, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.8797392119850433, "mean_length": 31.65625, "mixed_groups": 2, "active_groups": 2, "mean_forecast": 0.6634596016502554, "mean_forecast_logit": 12.786877215085118, "cal_loss": 0.39061712739920695, "cal_loss_kind": "bce", "platt_a": 0.8988867402076721, "platt_b": -10.346142768859863, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.10231364853120795, "grad_norm": 14.25, "clip_frac": 0.0, "kl": 0.009262846034201706, "cal_loss": 0.3906171273992066, "kl_old": 0.0}, {"loss": 0.10293134568678397, "grad_norm": 13.0, "clip_frac": 0.04244817374136229, "kl": 0.011518482281157526, "cal_loss": 0.3890095876818416, "kl_old": 0.0031218638189453246}]}
{"batch": 168, "split": "train", "rollout_s": 51.33, "update_s": 390.87, "reasoning_tokens": 0, "gpu_peak_gb": 33.61, "decisions": 1002, "sec_per_decision": 0.05122781513693804, "gen_s": 0.001, "score_s": 43.098, "env_s": 5.737, "prompt_s": 2.088, "mean_reasoning_tokens": 0.0, "mean_options": 18.856287425149702, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.90625, "mean_return": 0.90625, "mean_bonus": 0.9070195016731755, "mean_length": 31.3125, "mixed_groups": 3, "active_groups": 3, "mean_forecast": 0.7406356716918909, "mean_forecast_logit": 13.346669759579047, "cal_loss": 0.371827528468525, "cal_loss_kind": "bce", "platt_a": 0.8912193775177002, "platt_b": -10.353214263916016, "sampling_vs_old_max_abs_logp_diff": 2.980232238769531e-07, "behavior_old_mean_abs_diff": 8.922851014280034e-10, "lr": 2e-06, "passes": [{"loss": 0.1167411115750383, "grad_norm": 17.625, "clip_frac": 0.0, "kl": 0.009086379152176409, "cal_loss": 0.37182752846852596, "kl_old": 0.0}, {"loss": 0.1166950930337407, "grad_norm": 17.5, "clip_frac": 0.029940119760479042, "kl": 0.01111992578999553, "cal_loss": 0.3780619448631639, "kl_old": 0.0020996374403407236}]}
{"batch": 169, "split": "train", "rollout_s": 67.12, "update_s": 391.55, "reasoning_tokens": 0, "gpu_peak_gb": 34.24, "decisions": 866, "sec_per_decision": 0.07751059339448431, "gen_s": 0.003, "score_s": 57.56, "env_s": 6.248, "prompt_s": 2.837, "mean_reasoning_tokens": 0.0, "mean_options": 21.40415704387991, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.8888102477519139, "mean_length": 27.0625, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.7110299591843994, "mean_forecast_logit": 13.268135806429468, "cal_loss": 0.32865098964121425, "cal_loss_kind": "bce", "platt_a": 0.886772871017456, "platt_b": -10.357152938842773, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.033207607481017476, "grad_norm": 12.375, "clip_frac": 0.0, "kl": 0.008562693581489802, "cal_loss": 0.328650989641214, "kl_old": 0.0}, {"loss": 0.03300081943029909, "grad_norm": 12.1875, "clip_frac": 0.04157043879907621, "kl": 0.01054131219003594, "cal_loss": 0.32579166146143235, "kl_old": 0.0037309603795718928}]}
{"batch": 170, "split": "train", "rollout_s": 36.64, "update_s": 268.6, "reasoning_tokens": 0, "gpu_peak_gb": 34.45, "decisions": 595, "sec_per_decision": 0.06158663966074711, "gen_s": 0.001, "score_s": 23.989, "env_s": 2.668, "prompt_s": 1.223, "mean_reasoning_tokens": 0.0, "mean_options": 23.00672268907563, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.0, "mean_bonus": 0.97854598440269, "mean_length": 18.59375, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.900964456896822, "mean_forecast_logit": 15.034299558751723, "cal_loss": 0.11551846208928937, "cal_loss_kind": "bce", "platt_a": 0.8827227354049683, "platt_b": -10.360913276672363, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.011649873226190266, "grad_norm": 16.0, "clip_frac": 0.0, "kl": 0.0024506723047840414, "cal_loss": 0.11551846208928895, "kl_old": 0.0}, {"loss": 0.01188076839906671, "grad_norm": 16.375, "clip_frac": 0.008403361344537815, "kl": 0.0014500176669708018, "cal_loss": 0.11822767662108308, "kl_old": 0.00042239257267543247}]}
{"batch": 170, "split": "val", "eval_s": 145.74, "episodes": 80, "win_rate": 0.5625, "mean_length": 38.825, "gpu_peak_gb": 17.44, "forecast_offset": 0.16562561358397748, "forecast_logloss": 0.6817182082353651, "forecast_ece": 0.18847099976543355, "forecast_auc_within": 0.6382709414633468, "forecast_auc_t_only": 0.7201604546432132, "forecast_auc_t_plus": 0.8086568603809983, "forecast_auc_step_gain": 0.08849640573778506, "forecast_saturation": 0.011912427559562138, "forecast_brier": 0.230275011735141, "forecast_brier_const": 0.23857455130153343, "mean_forecast": 0.558735723049528, "mean_forecast_logit": 12.352486328854534, "forecast_auc": 0.7702817840748876, "forecast_auc_t0": 0.7666666666666667, "forecast_s_mean_win": 13.734157962158603, "forecast_s_mean_lose": 11.457514941976937, "decisions": 3106, "sec_per_decision": 0.04672191224402178, "gen_s": 0.003, "score_s": 106.198, "env_s": 13.509, "prompt_s": 5.455, "mean_reasoning_tokens": 0.0, "mean_options": 15.413393432066966, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.11s/it]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.11s/it]
{"batch": 171, "split": "train", "rollout_s": 32.08, "update_s": 250.92, "reasoning_tokens": 0, "gpu_peak_gb": 33.32, "decisions": 609, "sec_per_decision": 0.05267973447276649, "gen_s": 0.001, "score_s": 27.21, "env_s": 3.381, "prompt_s": 1.271, "mean_reasoning_tokens": 0.0, "mean_options": 22.34975369458128, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.96875, "mean_return": 0.96875, "mean_bonus": 0.9674654250702476, "mean_length": 19.03125, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.859598257271527, "mean_forecast_logit": 14.44307632007818, "cal_loss": 0.15227233732602638, "cal_loss_kind": "bce", "platt_a": 0.8817103505134583, "platt_b": -10.3618745803833, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.02033594112413084, "grad_norm": 15.625, "clip_frac": 0.0, "kl": 0.00271766963039724, "cal_loss": 0.1522723373260264, "kl_old": 0.0}, {"loss": 0.01873043586044787, "grad_norm": 14.3125, "clip_frac": 0.008210180623973728, "kl": 0.003835236632758201, "cal_loss": 0.14714125424347405, "kl_old": 0.0010929861287961062}]}
{"batch": 172, "split": "train", "rollout_s": 65.21, "update_s": 466.72, "reasoning_tokens": 0, "gpu_peak_gb": 34.23, "decisions": 1087, "sec_per_decision": 0.05999229956682165, "gen_s": 0.002, "score_s": 55.219, "env_s": 6.656, "prompt_s": 2.878, "mean_reasoning_tokens": 0.0, "mean_options": 20.85280588776449, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.78125, "mean_return": 0.78125, "mean_bonus": 0.919352472875911, "mean_length": 33.96875, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.646069864686767, "mean_forecast_logit": 13.194153246138221, "cal_loss": 0.2397314858654102, "cal_loss_kind": "bce", "platt_a": 0.8841149210929871, "platt_b": -10.359628677368164, "sampling_vs_old_max_abs_logp_diff": 4.470348358154297e-07, "behavior_old_mean_abs_diff": 4.1125559872624627e-10, "lr": 2e-06, "passes": [{"loss": 0.02393937744750474, "grad_norm": 4.0, "clip_frac": 0.0, "kl": 0.00640292754634918, "cal_loss": 0.23973148586541082, "kl_old": 0.0}, {"loss": 0.024129031702130987, "grad_norm": 4.34375, "clip_frac": 0.04231830726770929, "kl": 0.007040422894290074, "cal_loss": 0.23877855080869465, "kl_old": 0.0034746029230028307}]}
{"batch": 173, "split": "train", "rollout_s": 34.04, "update_s": 278.52, "reasoning_tokens": 0, "gpu_peak_gb": 32.58, "decisions": 628, "sec_per_decision": 0.054208753974574385, "gen_s": 0.001, "score_s": 28.097, "env_s": 3.842, "prompt_s": 1.344, "mean_reasoning_tokens": 0.0, "mean_options": 24.835987261146496, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.0, "mean_bonus": 0.9851613355699073, "mean_length": 19.625, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.9220641194635136, "mean_forecast_logit": 15.377253486851977, "cal_loss": 0.08790885954550473, "cal_loss_kind": "bce", "platt_a": 0.8867801427841187, "platt_b": -10.357242584228516, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.00883421329825751, "grad_norm": 12.0625, "clip_frac": 0.0, "kl": 0.0010831772948048492, "cal_loss": 0.08790885954550468, "kl_old": 0.0}, {"loss": 0.00799341707727308, "grad_norm": 10.875, "clip_frac": 0.006369426751592357, "kl": 0.0006945556610252181, "cal_loss": 0.07965634665813062, "kl_old": 0.0005536559660723254}]}
{"batch": 174, "split": "train", "rollout_s": 45.11, "update_s": 306.08, "reasoning_tokens": 0, "gpu_peak_gb": 34.24, "decisions": 673, "sec_per_decision": 0.06702581876100083, "gen_s": 0.001, "score_s": 24.598, "env_s": 2.998, "prompt_s": 1.18, "mean_reasoning_tokens": 0.0, "mean_options": 24.39524517087667, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.875, "mean_return": 0.875, "mean_bonus": 0.9457878126567338, "mean_length": 21.03125, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.8368548651600884, "mean_forecast_logit": 14.603029581271167, "cal_loss": 0.18924217541738889, "cal_loss_kind": "bce", "platt_a": 0.8908711075782776, "platt_b": -10.353525161743164, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.013602641835767315, "grad_norm": 6.75, "clip_frac": 0.0, "kl": 0.012988634394043951, "cal_loss": 0.1892421754173888, "kl_old": 0.0}, {"loss": 0.013516773231856405, "grad_norm": 5.625, "clip_frac": 0.01188707280832095, "kl": 0.014077832836805883, "cal_loss": 0.19026367923698528, "kl_old": 0.0006705449027788409}]}
{"batch": 175, "split": "train", "rollout_s": 48.66, "update_s": 381.81, "reasoning_tokens": 0, "gpu_peak_gb": 34.8, "decisions": 888, "sec_per_decision": 0.0547928896036234, "gen_s": 0.001, "score_s": 40.608, "env_s": 5.433, "prompt_s": 2.213, "mean_reasoning_tokens": 0.0, "mean_options": 21.41554054054054, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.71875, "mean_return": 0.71875, "mean_bonus": 0.9032724567312095, "mean_length": 27.75, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.7407877439179936, "mean_forecast_logit": 14.167145638852507, "cal_loss": 0.3393732614644019, "cal_loss_kind": "bce", "platt_a": 0.8952892422676086, "platt_b": -10.3495512008667, "sampling_vs_old_max_abs_logp_diff": 2.384185791015625e-07, "behavior_old_mean_abs_diff": 4.0273408632020695e-10, "lr": 2e-06, "passes": [{"loss": 0.07108926603149257, "grad_norm": 23.5, "clip_frac": 0.0, "kl": 0.01321583871275106, "cal_loss": 0.3393732614644023, "kl_old": 0.0}, {"loss": 0.07345590257438062, "grad_norm": 24.625, "clip_frac": 0.03490990990990991, "kl": 0.015283026650872833, "cal_loss": 0.3511409713960443, "kl_old": 0.0037823412063959483}]}
{"batch": 176, "split": "train", "rollout_s": 64.23, "update_s": 400.77, "reasoning_tokens": 0, "gpu_peak_gb": 33.95, "decisions": 966, "sec_per_decision": 0.06649217916571576, "gen_s": 0.001, "score_s": 28.263, "env_s": 3.687, "prompt_s": 1.377, "mean_reasoning_tokens": 0.0, "mean_options": 19.72360248447205, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.6875, "mean_return": 0.6875, "mean_bonus": 0.7999676340368621, "mean_length": 30.1875, "mixed_groups": 2, "active_groups": 2, "mean_forecast": 0.7090956510601886, "mean_forecast_logit": 13.603031401308426, "cal_loss": 0.5459883849212708, "cal_loss_kind": "bce", "platt_a": 0.8956912159919739, "platt_b": -10.349638938903809, "sampling_vs_old_max_abs_logp_diff": 1.430511474609375e-06, "behavior_old_mean_abs_diff": 4.7510948734007016e-09, "lr": 2e-06, "passes": [{"loss": 0.08602711032176558, "grad_norm": 15.375, "clip_frac": 0.0, "kl": 0.010676758274751806, "cal_loss": 0.545988384921271, "kl_old": 0.0}, {"loss": 0.08551920952885439, "grad_norm": 15.125, "clip_frac": 0.032091097308488616, "kl": 0.011837740180111057, "cal_loss": 0.5458444782534956, "kl_old": 0.002874763053890094}]}
{"batch": 177, "split": "train", "rollout_s": 54.95, "update_s": 330.46, "reasoning_tokens": 0, "gpu_peak_gb": 34.24, "decisions": 808, "sec_per_decision": 0.06800602450229154, "gen_s": 0.001, "score_s": 22.149, "env_s": 2.564, "prompt_s": 1.081, "mean_reasoning_tokens": 0.0, "mean_options": 19.632425742574256, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.84375, "mean_return": 0.84375, "mean_bonus": 0.9108837822396677, "mean_length": 25.25, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.8059988438041125, "mean_forecast_logit": 14.541286695121538, "cal_loss": 0.2875728834366975, "cal_loss_kind": "bce", "platt_a": 0.8925991058349609, "platt_b": -10.352827072143555, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.025517918766723824, "grad_norm": 4.53125, "clip_frac": 0.0, "kl": 0.020118672100617845, "cal_loss": 0.28757288343669773, "kl_old": 0.0}, {"loss": 0.02587517072106138, "grad_norm": 3.984375, "clip_frac": 0.034653465346534656, "kl": 0.013669932212408177, "cal_loss": 0.28715874420904075, "kl_old": 0.0032688169048564267}]}
{"batch": 178, "split": "train", "rollout_s": 41.17, "update_s": 335.81, "reasoning_tokens": 0, "gpu_peak_gb": 33.51, "decisions": 818, "sec_per_decision": 0.05032714975492295, "gen_s": 0.002, "score_s": 34.276, "env_s": 4.57, "prompt_s": 1.737, "mean_reasoning_tokens": 0.0, "mean_options": 21.640586797066014, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.78125, "mean_return": 0.78125, "mean_bonus": 0.8882649899328307, "mean_length": 25.5625, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.8022395380998081, "mean_forecast_logit": 14.660634938545506, "cal_loss": 0.29944634751658045, "cal_loss_kind": "bce", "platt_a": 0.8889581561088562, "platt_b": -10.35634994506836, "sampling_vs_old_max_abs_logp_diff": 5.960464477539063e-08, "behavior_old_mean_abs_diff": 7.286631390634551e-11, "lr": 2e-06, "passes": [{"loss": 0.008743339735381994, "grad_norm": 8.4375, "clip_frac": 0.0, "kl": 0.005681940559399239, "cal_loss": 0.2994463475165804, "kl_old": 0.0}, {"loss": 0.008062280627552099, "grad_norm": 7.09375, "clip_frac": 0.028117359413202935, "kl": 0.010683880401251114, "cal_loss": 0.2894601292352643, "kl_old": 0.0015963097364803398}]}
{"batch": 179, "split": "train", "rollout_s": 43.96, "update_s": 268.51, "reasoning_tokens": 0, "gpu_peak_gb": 31.7, "decisions": 942, "sec_per_decision": 0.04666964516771321, "gen_s": 0.002, "score_s": 37.047, "env_s": 4.783, "prompt_s": 1.818, "mean_reasoning_tokens": 0.0, "mean_options": 11.475583864118896, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.875, "mean_return": 0.875, "mean_bonus": 0.950934983771306, "mean_length": 29.4375, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.7443291309691032, "mean_forecast_logit": 13.851179744534178, "cal_loss": 0.21789967589379125, "cal_loss_kind": "bce", "platt_a": 0.8849611878395081, "platt_b": -10.360199928283691, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.08227954062090248, "grad_norm": 11.125, "clip_frac": 0.0, "kl": 0.0008756992373913429, "cal_loss": 0.21789967589379228, "kl_old": 0.0}, {"loss": 0.0815783335319793, "grad_norm": 9.1875, "clip_frac": 0.009554140127388535, "kl": 0.0011769094079559766, "cal_loss": 0.20790365637401115, "kl_old": 0.0008289783623567812}]}
{"batch": 180, "split": "train", "rollout_s": 35.71, "update_s": 259.77, "reasoning_tokens": 0, "gpu_peak_gb": 34.24, "decisions": 576, "sec_per_decision": 0.06200478391514884, "gen_s": 0.001, "score_s": 30.532, "env_s": 3.471, "prompt_s": 1.434, "mean_reasoning_tokens": 0.0, "mean_options": 25.354166666666668, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.0, "mean_bonus": 0.9861354266700294, "mean_length": 18.0, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.9245708943862054, "mean_forecast_logit": 15.498534116480085, "cal_loss": 0.08548039149128067, "cal_loss_kind": "bce", "platt_a": 0.8804349303245544, "platt_b": -10.364778518676758, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.00859757728967736, "grad_norm": 12.625, "clip_frac": 0.0, "kl": 0.001238451447190791, "cal_loss": 0.0854803914912807, "kl_old": 0.0}, {"loss": 0.009398350316224935, "grad_norm": 13.5, "clip_frac": 0.006944444444444444, "kl": 0.0009224008400177489, "cal_loss": 0.0936145400442723, "kl_old": 0.000466341773668925}]}
{"batch": 180, "split": "val", "eval_s": 144.34, "episodes": 80, "win_rate": 0.5625, "mean_length": 40.5875, "gpu_peak_gb": 17.42, "forecast_offset": 0.14370920247027452, "forecast_logloss": 0.7173186389838788, "forecast_ece": 0.1998493015736888, "forecast_auc_within": 0.633996935000606, "forecast_auc_t_only": 0.6958946703014499, "forecast_auc_t_plus": 0.7850306190984158, "forecast_auc_step_gain": 0.08913594879696585, "forecast_saturation": 0.025870033877425317, "forecast_brier": 0.23728268248333245, "forecast_brier_const": 0.2400737777991084, "mean_forecast": 0.5440787743828092, "mean_forecast_logit": 12.351597577122346, "forecast_auc": 0.7480549958516061, "forecast_auc_t0": 0.6498412698412699, "forecast_s_mean_win": 13.739481640595656, "forecast_s_mean_lose": 11.424915870642993, "decisions": 3247, "sec_per_decision": 0.04426821679895681, "gen_s": 0.003, "score_s": 121.546, "env_s": 14.907, "prompt_s": 6.244, "mean_reasoning_tokens": 0.0, "mean_options": 15.357560825377272, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.04s/it]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.04s/it]
finished 2026-11-28T05:28:44-05:00, wall time 26365 s
```

## Executor notes

_(executor: deviations from the issue, problems met, your reading of the results, open questions)_
