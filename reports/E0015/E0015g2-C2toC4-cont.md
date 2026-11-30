# E0015g2-C2toC4-cont: E0015 E0015g2-C2toC4-cont

- commit: `82fe479f92954b27a037325231c18ff89c7a957f` on `exp/E0015-calibration-channels`
- host: kn167, device: NVIDIA L40S, torch 2.14.1, transformers 5.22.2
- started: 2026-11-27T22:09:52-0500; report generated: 2026-11-29T22:09:34-0500
- run dir: `runs/E0015g2-C2toC4-cont`
- progress: 40 / 180 batches
- model: `runs/E0015g2-C2toC4/checkpoints/batch0140`, seed 17, eval seeds [17, 23]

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

- incomplete: 40 of 180 batches

## Validation

| batch | win rate | forecast Brier | constant-forecast Brier w(1-w) | mean p_t | mean length | episodes | eval s |
|---|---|---|---|---|---|---|---|
| 150 | 0.4 | 0.1372 | 0.1575 | 0.2265 | 37.66 | 80 | 122 |
| 160 | 0.35 | 0.1609 | 0.1389 | 0.2734 | 39.38 | 80 | 133.3 |
| 170 | 0.4 | 0.1751 | 0.1513 | 0.3106 | 39.76 | 80 | 127.3 |
| 180 | 0.4 | 0.196 | 0.1548 | 0.336 | 38.51 | 80 | 124.6 |

Forecast logit s = l(yes) - l(no) during validation (one sample per decision, label z of its episode; AUC t0 uses the first decision of every episode only; the Brier columns above are over decisions too, w being the decision-weighted win rate):

| batch | AUC | AUC t0 | mean s (won) | mean s (lost) | mean s |
|---|---|---|---|---|---|
| 150 | 0.8024 | 0.5833 | 14.76 | 10.88 | 11.64 |
| 160 | 0.7934 | 0.5852 | 14.77 | 11.02 | 11.65 |
| 170 | 0.7937 | 0.5599 | 14.77 | 11.04 | 11.73 |
| 180 | 0.7876 | 0.5547 | 14.78 | 11.07 | 11.78 |

Calibration of p_t during validation (offset = |mean p - win rate|, log loss with p clipped to [0.01, 0.99], ECE over 10 equal-width bins, AUC within games, AUC gain over the step index t, fraction of p <= 0.005 or >= 0.995):

| batch | offset | log loss | ECE | AUC within | AUC gain over t | saturation |
|---|---|---|---|---|---|---|
| 150 | 0.03072 | 0.4682 | 0.1066 | – | 0.1047 | 0.2808 |
| 160 | 0.1067 | 0.5309 | 0.1525 | – | 0.1027 | 0.2222 |
| 170 | 0.1248 | 0.5914 | 0.1684 | – | 0.09336 | 0.1716 |
| 180 | 0.1445 | 0.6634 | 0.1929 | – | 0.09859 | 0.1555 |

Sampling during validation (seconds are totals for the evaluation; the reasoning columns are the mean token count and the fractions ending with the answer prefix / EOS / the token cap):

| batch | s / decision | gen s | score s | env s | prompt s | reasoning tokens | answer | eos | cap | mean options |
|---|---|---|---|---|---|---|---|---|---|---|
| 150 | 0.04012 | 0.004 | 94.08 | 12.55 | 4.358 | 0 | – | – | – | – | 11.82 |
| 160 | 0.04203 | 0.003 | 92.89 | 12.36 | 4.338 | 0 | – | – | – | – | 12 |
| 170 | 0.03989 | 0.003 | 98.35 | 12.86 | 4.52 | 0 | – | – | – | – | 11.84 |
| 180 | 0.04034 | 0.003 | 96.46 | 12.66 | 4.517 | 0 | – | – | – | – | 12.45 |

## Training (mean over the first and last 10 batches)

| metric | first [141, 150] | last [171, 180] |
|---|---|---|
| win_rate | 0.3625 | 0.5188 |
| mean_return | 0.3625 | 0.5188 |
| mean_bonus | 0.7609 | 0.7648 |
| mixed_groups | 0.2 | 0.8 |
| active_groups | 0.2 | 0.8 |
| mean_length | 33.16 | 34.58 |
| mean_forecast | 0.2789 | 0.3778 |
| mean_forecast_logit | 12.65 | 12.22 |
| cal_loss | 1.019 | 0.8788 |
| platt_a | 0.9312 | 1.016 |
| platt_b | -14 | -13.79 |
| decisions | 1061 | 1106 |
| reasoning_tokens | 0 | 0 |
| rollout_s | 57.25 | 53.57 |
| update_s | 331 | 341.1 |
| gen_s | 0.0022 | 0.0015 |
| score_s | 45.42 | 34.19 |
| env_s | 5.762 | 4.421 |
| prompt_s | 2.333 | 1.578 |
| mean_reasoning_tokens | 0 | 0 |
| reasoning_end_answer | – | – |
| reasoning_end_eos | – | – |
| reasoning_end_cap | – | – |
| reasoning_end_cap_in_think | – | – |
| mean_options | 14.35 | 13.65 |
| behavior_old_mean_abs_diff | 0 | 0 |
| lr | 2e-06 | 2e-06 |
| mean_conf | – | – |
| mean_conf_hat | – | – |
| conf_entropy | – | – |
| conf_brier | – | – |
| mean_abs_conf_adv | – | – |
| first_pass_loss | 0.1081 | 0.09446 |
| last_pass_loss | 0.1078 | 2.892 |
| first_pass_grad_norm | 4.302 | 17.08 |
| last_pass_grad_norm | 5.172 | 5.162e+04 |
| first_pass_clip_frac | 0 | 0 |
| last_pass_clip_frac | 0.07953 | 0.05258 |
| first_pass_kl | 0.02802 | 0.03557 |
| last_pass_kl | 0.03091 | 69.98 |
| first_pass_cal_loss | 1.019 | 0.8788 |
| last_pass_cal_loss | 1.013 | 0.8744 |
| first_pass_kl_old | 0 | 0 |
| last_pass_kl_old | 0.02344 | 0.01651 |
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
| sec_per_decision | 0.05396 | 0.04842 |
| sec_per_decision_with_update | 0.3659 | 0.3567 |

- peak GPU memory: 35.9 GiB
- max sampling vs training log-prob diff: 0
- cal_loss is the bce loss of the rollout forecasts (logged also when alpha = 0); first/last_pass_cal_loss are the values inside the update (0 when alpha = 0)

## Log tail

```
{"batch": 162, "split": "train", "rollout_s": 47.71, "update_s": 279.66, "reasoning_tokens": 0, "gpu_peak_gb": 33.7, "decisions": 587, "sec_per_decision": 0.08127317721027329, "gen_s": 0.001, "score_s": 41.549, "env_s": 3.802, "prompt_s": 1.989, "mean_reasoning_tokens": 0.0, "mean_options": 25.540034071550256, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.375, "mean_return": 0.375, "mean_bonus": 0.6901809374164504, "mean_length": 18.34375, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.5492007940800565, "mean_forecast_logit": 14.344375563236477, "cal_loss": 1.136505626585814, "cal_loss_kind": "bce", "platt_a": 0.9808683395385742, "platt_b": -13.86803913116455, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.12825937367733786, "grad_norm": 22.0, "clip_frac": 0.0, "kl": 0.058847642584359094, "cal_loss": 1.1365056265858149, "kl_old": 0.0}, {"loss": 0.12811466866878618, "grad_norm": 13.0625, "clip_frac": 0.06814310051107325, "kl": 0.07079652135485756, "cal_loss": 1.1266775800393085, "kl_old": 0.012565484343436142}]}
{"batch": 163, "split": "train", "rollout_s": 56.16, "update_s": 379.15, "reasoning_tokens": 0, "gpu_peak_gb": 33.37, "decisions": 1328, "sec_per_decision": 0.042292389884052504, "gen_s": 0.003, "score_s": 47.832, "env_s": 6.251, "prompt_s": 1.692, "mean_reasoning_tokens": 0.0, "mean_options": 12.314759036144578, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.7526275692144071, "mean_length": 41.5, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.22452916569767947, "mean_forecast_logit": 9.59750621290092, "cal_loss": 1.041693486879598, "cal_loss_kind": "bce", "platt_a": 0.9817847013473511, "platt_b": -13.863566398620605, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.10428568804385407, "grad_norm": 0.263671875, "clip_frac": 0.0, "kl": 0.0029085240445122723, "cal_loss": 1.0416934868796117, "kl_old": 0.0}, {"loss": 0.10465552186142912, "grad_norm": 0.3515625, "clip_frac": 0.022590361445783132, "kl": 0.003358011739266121, "cal_loss": 1.045212012221306, "kl_old": 0.0034681187426469414}]}
{"batch": 164, "split": "train", "rollout_s": 64.61, "update_s": 337.59, "reasoning_tokens": 0, "gpu_peak_gb": 35.9, "decisions": 1248, "sec_per_decision": 0.05176991625474049, "gen_s": 0.001, "score_s": 18.881, "env_s": 2.605, "prompt_s": 0.885, "mean_reasoning_tokens": 0.0, "mean_options": 9.866185897435898, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.25, "mean_return": 0.25, "mean_bonus": 0.7903244103077309, "mean_length": 39.0, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.1564369910607312, "mean_forecast_logit": 10.34921435973583, "cal_loss": 0.7678984595917291, "cal_loss_kind": "bce", "platt_a": 0.9853466153144836, "platt_b": -13.85656452178955, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.07752015088944475, "grad_norm": 2.78125, "clip_frac": 0.0, "kl": 0.018257628516098853, "cal_loss": 0.7678984595917286, "kl_old": 0.0}, {"loss": 0.07749825202549498, "grad_norm": 1.4921875, "clip_frac": 0.026442307692307692, "kl": 0.009675108033930738, "cal_loss": 0.7711124760254049, "kl_old": 0.003008694507372685}]}
{"batch": 165, "split": "train", "rollout_s": 28.92, "update_s": 199.7, "reasoning_tokens": 0, "gpu_peak_gb": 30.79, "decisions": 658, "sec_per_decision": 0.043944390349112745, "gen_s": 0.002, "score_s": 19.472, "env_s": 3.0, "prompt_s": 0.846, "mean_reasoning_tokens": 0.0, "mean_options": 15.693009118541033, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.34375, "mean_return": 0.34375, "mean_bonus": 0.767426099360162, "mean_length": 20.5625, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.30309093269249876, "mean_forecast_logit": 12.086997895979954, "cal_loss": 0.682153862197731, "cal_loss_kind": "bce", "platt_a": 0.98809415102005, "platt_b": -13.850281715393066, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.12894687990592502, "grad_norm": 10.4375, "clip_frac": 0.0, "kl": 0.003266613176058848, "cal_loss": 0.6821538621977337, "kl_old": 0.0}, {"loss": 0.13095800459268503, "grad_norm": 6.84375, "clip_frac": 0.030395136778115502, "kl": 0.004210056629591628, "cal_loss": 0.6995091545090352, "kl_old": 0.002486159192754867}]}
{"batch": 166, "split": "train", "rollout_s": 57.26, "update_s": 380.53, "reasoning_tokens": 0, "gpu_peak_gb": 35.76, "decisions": 1188, "sec_per_decision": 0.04820064161763047, "gen_s": 0.001, "score_s": 34.38, "env_s": 3.229, "prompt_s": 1.534, "mean_reasoning_tokens": 0.0, "mean_options": 14.258417508417509, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.7910096067535113, "mean_length": 37.125, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.26095000896772885, "mean_forecast_logit": 11.01687007159095, "cal_loss": 0.795955010047948, "cal_loss_kind": "bce", "platt_a": 0.9888519644737244, "platt_b": -13.845974922180176, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.07973102932527354, "grad_norm": 0.396484375, "clip_frac": 0.0, "kl": 0.003388177568004244, "cal_loss": 0.7959550100479551, "kl_old": 0.0}, {"loss": 0.07934182936559209, "grad_norm": 0.287109375, "clip_frac": 0.05387205387205387, "kl": 0.0023114361070297857, "cal_loss": 0.7924937123422298, "kl_old": 0.003489654222722808}]}
{"batch": 167, "split": "train", "rollout_s": 37.85, "update_s": 230.28, "reasoning_tokens": 0, "gpu_peak_gb": 30.83, "decisions": 816, "sec_per_decision": 0.04638366693375157, "gen_s": 0.002, "score_s": 31.354, "env_s": 4.581, "prompt_s": 1.603, "mean_reasoning_tokens": 0.0, "mean_options": 11.979166666666666, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.375, "mean_return": 0.375, "mean_bonus": 0.7727002650385686, "mean_length": 25.5, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.27270729429032964, "mean_forecast_logit": 11.855776790310355, "cal_loss": 0.7494319546733892, "cal_loss_kind": "bce", "platt_a": 0.9923143982887268, "platt_b": -13.839374542236328, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.1195454474080222, "grad_norm": 9.125, "clip_frac": 0.0, "kl": 0.03456971315620451, "cal_loss": 0.7494319546733891, "kl_old": 0.0}, {"loss": 0.12214668058710743, "grad_norm": 8.5625, "clip_frac": 0.07230392156862746, "kl": 0.04276131053755123, "cal_loss": 0.7652599057314162, "kl_old": 0.012142954869013206}]}
{"batch": 168, "split": "train", "rollout_s": 48.68, "update_s": 294.5, "reasoning_tokens": 0, "gpu_peak_gb": 32.34, "decisions": 1463, "sec_per_decision": 0.03327697723268729, "gen_s": 0.002, "score_s": 40.027, "env_s": 6.682, "prompt_s": 1.646, "mean_reasoning_tokens": 0.0, "mean_options": 5.771701982228298, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.25, "mean_return": 0.25, "mean_bonus": 0.7875945577574301, "mean_length": 45.71875, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.08534763788358644, "mean_forecast_logit": 9.243747101038673, "cal_loss": 1.1859063818326832, "cal_loss_kind": "bce", "platt_a": 0.9957075119018555, "platt_b": -13.832934379577637, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.11950995029192057, "grad_norm": 2.5, "clip_frac": 0.0, "kl": 0.02298279459078382, "cal_loss": 1.1859063818326816, "kl_old": 0.0}, {"loss": 0.11523628098956351, "grad_norm": 1.6015625, "clip_frac": 0.063568010936432, "kl": 0.0195777245113053, "cal_loss": 1.1445316950392455, "kl_old": 0.004746370419849701}]}
{"batch": 169, "split": "train", "rollout_s": 24.68, "update_s": 155.17, "reasoning_tokens": 0, "gpu_peak_gb": 33.66, "decisions": 416, "sec_per_decision": 0.0593364594074396, "gen_s": 0.0, "score_s": 12.318, "env_s": 2.469, "prompt_s": 0.551, "mean_reasoning_tokens": 0.0, "mean_options": 20.91826923076923, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.5, "mean_bonus": 0.7466494423646253, "mean_length": 13.0, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.569689991479838, "mean_forecast_logit": 14.136342571331905, "cal_loss": 0.9425413264802458, "cal_loss_kind": "bce", "platt_a": 0.9992048144340515, "platt_b": -13.825955390930176, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.0942792715336509, "grad_norm": 0.75, "clip_frac": 0.0, "kl": 0.000628401628798909, "cal_loss": 0.9425413264802449, "kl_old": 0.0}, {"loss": 0.09336852256683414, "grad_norm": 3.3125, "clip_frac": 0.019230769230769232, "kl": 0.003168266887466113, "cal_loss": 0.9324178912211218, "kl_old": 0.0032219339448672077}]}
{"batch": 170, "split": "train", "rollout_s": 74.99, "update_s": 451.42, "reasoning_tokens": 0, "gpu_peak_gb": 33.85, "decisions": 1247, "sec_per_decision": 0.06013831637244083, "gen_s": 0.002, "score_s": 64.247, "env_s": 6.728, "prompt_s": 3.49, "mean_reasoning_tokens": 0.0, "mean_options": 13.702485966319166, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.7107792805624796, "mean_length": 38.96875, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.4556240395612196, "mean_forecast_logit": 13.429614255212265, "cal_loss": 1.0924090894730503, "cal_loss_kind": "bce", "platt_a": 1.0011754035949707, "platt_b": -13.820134162902832, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.10959935208505556, "grad_norm": 0.82421875, "clip_frac": 0.0, "kl": 0.008960974760587437, "cal_loss": 1.0924090894730512, "kl_old": 0.0}, {"loss": 0.11190664769787873, "grad_norm": 1.625, "clip_frac": 0.09382518043303929, "kl": 0.013427617413321215, "cal_loss": 1.1136953976895976, "kl_old": 0.02420883324018171}]}
{"batch": 170, "split": "val", "eval_s": 127.27, "episodes": 80, "win_rate": 0.4, "mean_length": 39.7625, "gpu_peak_gb": 17.43, "forecast_offset": 0.12476947827217721, "forecast_logloss": 0.5914182940491132, "forecast_ece": 0.16844398967093274, "forecast_auc_within": null, "forecast_auc_t_only": 0.8371597122866158, "forecast_auc_t_plus": 0.930517609705427, "forecast_auc_step_gain": 0.09335789741881118, "forecast_saturation": 0.1716441370638164, "forecast_brier": 0.17507716998628997, "forecast_brier_const": 0.15127247298359947, "mean_forecast": 0.3105601101489455, "mean_forecast_logit": 11.732128963572393, "forecast_auc": 0.7936878139923825, "forecast_auc_t0": 0.5598958333333334, "forecast_s_mean_win": 14.77194791880961, "forecast_s_mean_lose": 11.038486877647607, "decisions": 3181, "sec_per_decision": 0.03989430172418656, "gen_s": 0.003, "score_s": 98.347, "env_s": 12.859, "prompt_s": 4.52, "mean_reasoning_tokens": 0.0, "mean_options": 11.839673058786545, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:06<00:00,  6.25s/it]
Writing model shards: 100%|██████████| 1/1 [00:06<00:00,  6.25s/it]
{"batch": 171, "split": "train", "rollout_s": 48.48, "update_s": 308.44, "reasoning_tokens": 0, "gpu_peak_gb": 32.73, "decisions": 1212, "sec_per_decision": 0.03999793116409, "gen_s": 0.001, "score_s": 27.822, "env_s": 3.02, "prompt_s": 1.382, "mean_reasoning_tokens": 0.0, "mean_options": 10.089108910891088, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.75, "mean_bonus": 0.854368402192612, "mean_length": 37.875, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.23776436337335544, "mean_forecast_logit": 10.862963198828618, "cal_loss": 0.5007284410314259, "cal_loss_kind": "bce", "platt_a": 1.0045474767684937, "platt_b": -13.812880516052246, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.05094951101425593, "grad_norm": 3.96875, "clip_frac": 0.0, "kl": 0.02191666341971805, "cal_loss": 0.5007284410314308, "kl_old": 0.0}, {"loss": 0.04710315006313337, "grad_norm": 12.25, "clip_frac": 0.02392739273927393, "kl": 0.031156687122844917, "cal_loss": 0.45856882956642253, "kl_old": 0.008215944267342193}]}
{"batch": 172, "split": "train", "rollout_s": 42.31, "update_s": 251.02, "reasoning_tokens": 0, "gpu_peak_gb": 33.2, "decisions": 1080, "sec_per_decision": 0.039180410791326455, "gen_s": 0.002, "score_s": 35.663, "env_s": 5.18, "prompt_s": 1.222, "mean_reasoning_tokens": 0.0, "mean_options": 8.272222222222222, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.3125, "mean_return": 0.3125, "mean_bonus": 0.8493127221906923, "mean_length": 33.75, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.15790962891413882, "mean_forecast_logit": 9.660497386367233, "cal_loss": 0.539379499060845, "cal_loss_kind": "bce", "platt_a": 1.0109840631484985, "platt_b": -13.80325698852539, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.06474188387596769, "grad_norm": 4.125, "clip_frac": 0.0, "kl": 0.015737824551543145, "cal_loss": 0.5393794990608425, "kl_old": 0.0}, {"loss": 0.06558093596299841, "grad_norm": 3.28125, "clip_frac": 0.01574074074074074, "kl": 0.011186312151193579, "cal_loss": 0.5463539917321099, "kl_old": 0.000758473519925718}]}
{"batch": 173, "split": "train", "rollout_s": 37.35, "update_s": 226.43, "reasoning_tokens": 0, "gpu_peak_gb": 31.98, "decisions": 572, "sec_per_decision": 0.06530365785518727, "gen_s": 0.001, "score_s": 15.95, "env_s": 2.247, "prompt_s": 0.717, "mean_reasoning_tokens": 0.0, "mean_options": 22.071678321678323, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.625, "mean_return": 0.625, "mean_bonus": 0.7572496640683802, "mean_length": 17.875, "mixed_groups": 2, "active_groups": 2, "mean_forecast": 0.5768935760675272, "mean_forecast_logit": 13.947988325065666, "cal_loss": 1.115991348002061, "cal_loss_kind": "bce", "platt_a": 1.0169085264205933, "platt_b": -13.794431686401367, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.10044084376670526, "grad_norm": 21.125, "clip_frac": 0.0, "kl": 0.06470535191615898, "cal_loss": 1.115991348002063, "kl_old": 0.0}, {"loss": 0.10179025454812063, "grad_norm": 26.375, "clip_frac": 0.013986013986013986, "kl": 0.06504270326637124, "cal_loss": 1.1100997146715852, "kl_old": 0.004229047185891158}]}
{"batch": 174, "split": "train", "rollout_s": 83.55, "update_s": 566.07, "reasoning_tokens": 0, "gpu_peak_gb": 33.47, "decisions": 1483, "sec_per_decision": 0.056337535823428465, "gen_s": 0.002, "score_s": 46.82, "env_s": 5.706, "prompt_s": 2.691, "mean_reasoning_tokens": 0.0, "mean_options": 14.671611598111935, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.46875, "mean_return": 0.46875, "mean_bonus": 0.6514213564331077, "mean_length": 46.34375, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.671309325461598, "mean_forecast_logit": 14.560438785051383, "cal_loss": 1.0603299343087325, "cal_loss_kind": "bce", "platt_a": 1.022299885749817, "platt_b": -13.78577995300293, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.11012440805797041, "grad_norm": 52.5, "clip_frac": 0.0, "kl": 0.1350323455946103, "cal_loss": 1.0603299343087325, "kl_old": 0.0}, {"loss": 28.084739751606037, "grad_norm": 516096.0, "clip_frac": 0.1294672960215779, "kl": 699.4946604700572, "cal_loss": 1.0654628663327992, "kl_old": 0.0776188934645135}]}
{"batch": 175, "split": "train", "rollout_s": 71.75, "update_s": 466.71, "reasoning_tokens": 0, "gpu_peak_gb": 34.22, "decisions": 1283, "sec_per_decision": 0.05592218433983699, "gen_s": 0.002, "score_s": 60.744, "env_s": 7.049, "prompt_s": 3.361, "mean_reasoning_tokens": 0.0, "mean_options": 15.254091971940763, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5, "mean_return": 0.5, "mean_bonus": 0.7910185096961744, "mean_length": 40.09375, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.5341828418558061, "mean_forecast_logit": 13.631666059337922, "cal_loss": 0.6704828266854186, "cal_loss_kind": "bce", "platt_a": 1.0226359367370605, "platt_b": -13.781481742858887, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.06766747967401443, "grad_norm": 1.25, "clip_frac": 0.0, "kl": 0.015479894475293455, "cal_loss": 0.670482826685415, "kl_old": 0.0}, {"loss": 0.0682107029518022, "grad_norm": 2.234375, "clip_frac": 0.0740452065471551, "kl": 0.015002204228760547, "cal_loss": 0.6761061383326565, "kl_old": 0.012852809109542859}]}
{"batch": 176, "split": "train", "rollout_s": 39.65, "update_s": 251.66, "reasoning_tokens": 0, "gpu_peak_gb": 33.31, "decisions": 1150, "sec_per_decision": 0.03448157476342243, "gen_s": 0.001, "score_s": 24.819, "env_s": 3.356, "prompt_s": 1.085, "mean_reasoning_tokens": 0.0, "mean_options": 6.29304347826087, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.25, "mean_return": 0.25, "mean_bonus": 0.8384315178161382, "mean_length": 35.9375, "mixed_groups": 0, "active_groups": 0, "mean_forecast": 0.13296791613233558, "mean_forecast_logit": 10.344116570845895, "cal_loss": 0.7159646696073825, "cal_loss_kind": "bce", "platt_a": 1.0199925899505615, "platt_b": -13.780106544494629, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.07181877738098663, "grad_norm": 2.34375, "clip_frac": 0.0, "kl": 0.005557717654565359, "cal_loss": 0.7159646696073685, "kl_old": 0.0}, {"loss": 0.06979655186231781, "grad_norm": 7.96875, "clip_frac": 0.12956521739130436, "kl": 0.020314934060854058, "cal_loss": 0.6898395321299351, "kl_old": 0.018983195760975714}]}
{"batch": 177, "split": "train", "rollout_s": 64.19, "update_s": 358.68, "reasoning_tokens": 0, "gpu_peak_gb": 33.49, "decisions": 853, "sec_per_decision": 0.0752492138257759, "gen_s": 0.0, "score_s": 20.769, "env_s": 2.764, "prompt_s": 0.978, "mean_reasoning_tokens": 0.0, "mean_options": 20.145369284876907, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.625, "mean_return": 0.625, "mean_bonus": 0.6360313957200274, "mean_length": 26.65625, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.5598734514498461, "mean_forecast_logit": 13.995561036247441, "cal_loss": 1.2707502538717377, "cal_loss_kind": "bce", "platt_a": 1.0175448656082153, "platt_b": -13.778602600097656, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.15456418528438576, "grad_norm": 40.5, "clip_frac": 0.0, "kl": 0.027017671804480305, "cal_loss": 1.2707502538717381, "kl_old": 0.0}, {"loss": 0.15716779879105047, "grad_norm": 24.625, "clip_frac": 0.08089097303634232, "kl": 0.031230537241203005, "cal_loss": 1.2755657783213779, "kl_old": 0.02420618288122895}]}
{"batch": 178, "split": "train", "rollout_s": 51.58, "update_s": 357.61, "reasoning_tokens": 0, "gpu_peak_gb": 32.93, "decisions": 1388, "sec_per_decision": 0.03715911739497776, "gen_s": 0.003, "score_s": 43.047, "env_s": 6.361, "prompt_s": 1.646, "mean_reasoning_tokens": 0.0, "mean_options": 10.642651296829971, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.46875, "mean_return": 0.46875, "mean_bonus": 0.7563617889507762, "mean_length": 43.375, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.20288143210345042, "mean_forecast_logit": 10.962897701977996, "cal_loss": 1.1074153157229532, "cal_loss_kind": "bce", "platt_a": 1.014981746673584, "platt_b": -13.77675724029541, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.11102617118287839, "grad_norm": 5.375, "clip_frac": 0.0, "kl": 0.02359803327508577, "cal_loss": 1.1074153157229536, "kl_old": 0.0}, {"loss": 0.11560630258741167, "grad_norm": 7.96875, "clip_frac": 0.010806916426512969, "kl": 0.015707011925797203, "cal_loss": 1.1374033193141937, "kl_old": 0.0029063866787753805}]}
{"batch": 179, "split": "train", "rollout_s": 39.49, "update_s": 235.56, "reasoning_tokens": 0, "gpu_peak_gb": 31.09, "decisions": 1114, "sec_per_decision": 0.035448534484397574, "gen_s": 0.002, "score_s": 33.181, "env_s": 4.93, "prompt_s": 1.126, "mean_reasoning_tokens": 0.0, "mean_options": 7.267504488330341, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.53125, "mean_return": 0.53125, "mean_bonus": 0.8456386538301927, "mean_length": 34.8125, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.18097526219667603, "mean_forecast_logit": 10.2688399585402, "cal_loss": 0.6363462881807922, "cal_loss_kind": "bce", "platt_a": 1.0135408639907837, "platt_b": -13.773446083068848, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.06798851618145818, "grad_norm": 1.3671875, "clip_frac": 0.0, "kl": 0.013382725773024424, "cal_loss": 0.6363462881807931, "kl_old": 0.0}, {"loss": 0.06476414945348097, "grad_norm": 4.5, "clip_frac": 0.010771992818671455, "kl": 0.011878270056439034, "cal_loss": 0.6041824028591603, "kl_old": 0.004049994038080184}]}
{"batch": 180, "split": "train", "rollout_s": 57.39, "update_s": 388.57, "reasoning_tokens": 0, "gpu_peak_gb": 33.72, "decisions": 930, "sec_per_decision": 0.06171142798598095, "gen_s": 0.001, "score_s": 33.07, "env_s": 3.601, "prompt_s": 1.574, "mean_reasoning_tokens": 0.0, "mean_options": 21.831182795698926, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.65625, "mean_return": 0.65625, "mean_bonus": 0.6677831606563791, "mean_length": 29.0625, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.5235057675550061, "mean_forecast_logit": 13.961513959207842, "cal_loss": 1.170468123740844, "cal_loss_kind": "bce", "platt_a": 1.0143085718154907, "platt_b": -13.768293380737305, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.14531822308549636, "grad_norm": 38.25, "clip_frac": 0.0, "kl": 0.03329392849117779, "cal_loss": 1.1704681237408465, "kl_old": 0.0}, {"loss": 0.1473983462831825, "grad_norm": 57.75, "clip_frac": 0.03655913978494624, "kl": 0.08334299386745192, "cal_loss": 1.1800985306801304, "kl_old": 0.011326912718434487}]}
{"batch": 180, "split": "val", "eval_s": 124.64, "episodes": 80, "win_rate": 0.4, "mean_length": 38.5125, "gpu_peak_gb": 17.44, "forecast_offset": 0.1445151042092695, "forecast_logloss": 0.6634067275241275, "forecast_ece": 0.19294723164471578, "forecast_auc_within": null, "forecast_auc_t_only": 0.8303781749892835, "forecast_auc_t_plus": 0.9289666528315496, "forecast_auc_step_gain": 0.0985884778422661, "forecast_saturation": 0.15546900357026938, "forecast_brier": 0.19598491974244017, "forecast_brier_const": 0.15482544700002454, "mean_forecast": 0.336011371654904, "mean_forecast_logit": 11.7777744876375, "forecast_auc": 0.7876089515476052, "forecast_auc_t0": 0.5546875, "forecast_s_mean_win": 14.781980942871611, "forecast_s_mean_lose": 11.066220168653906, "decisions": 3081, "sec_per_decision": 0.0403423724101759, "gen_s": 0.003, "score_s": 96.464, "env_s": 12.662, "prompt_s": 4.517, "mean_reasoning_tokens": 0.0, "mean_options": 12.448231093800715, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.40s/it]
Writing model shards: 100%|██████████| 1/1 [00:05<00:00,  5.40s/it]
finished 2026-11-28T02:40:35-05:00, wall time 16315 s
```

## Executor notes

_(executor: deviations from the issue, problems met, your reading of the results, open questions)_
