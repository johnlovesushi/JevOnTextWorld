# E0015g3-C4toC4r-cont: E0015 E0015g3-C4toC4r-cont

- commit: `82fe479f92954b27a037325231c18ff89c7a957f` on `exp/E0015-calibration-channels`
- host: kn030, device: NVIDIA L40S, torch 2.14.1, transformers 5.22.2
- started: 2026-11-27T22:10:30-0500; report generated: 2026-11-29T22:09:37-0500
- run dir: `runs/E0015g3-C4toC4r-cont`
- progress: 60 / 180 batches
- model: `runs/E0015g3-C4toC4r/checkpoints/batch0120`, seed 17, eval seeds [17, 23]

## Configuration (non-default values)

```json
{
 "policy": {
  "max_reasoning_tokens": 0,
  "platt": true
 },
 "grpo": {
  "max_actions": 102,
  "lam": 0.3,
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
  "lam": 0.3,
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
| 130 | 0.5375 | 0.4182 | 0.2436 | 0.7234 | 37.06 | 80 | 132.2 |
| 140 | 0.575 | 0.3401 | 0.2486 | 0.6331 | 37.89 | 80 | 134.3 |
| 150 | 0.5375 | 0.4255 | 0.2405 | 0.6447 | 41.81 | 80 | 150.3 |
| 160 | 0.55 | 0.4237 | 0.2447 | 0.7224 | 37.77 | 80 | 130.2 |
| 170 | 0.5625 | 0.4419 | 0.2487 | 0.7838 | 34.55 | 80 | 120.9 |
| 180 | 0.575 | 0.4191 | 0.2493 | 0.7874 | 35.81 | 80 | 132.3 |

Forecast logit s = l(yes) - l(no) during validation (one sample per decision, label z of its episode; AUC t0 uses the first decision of every episode only; the Brier columns above are over decisions too, w being the decision-weighted win rate):

| batch | AUC | AUC t0 | mean s (won) | mean s (lost) | mean s |
|---|---|---|---|---|---|
| 130 | 0.568 | 0.6157 | 10.41 | 9.808 | 10.06 |
| 140 | 0.6067 | 0.6362 | 10.47 | 9.54 | 9.971 |
| 150 | 0.4921 | 0.675 | 10.2 | 10.18 | 10.19 |
| 160 | 0.5516 | 0.6076 | 10.3 | 9.821 | 10.02 |
| 170 | 0.5309 | 0.5946 | 10.34 | 10.04 | 10.18 |
| 180 | 0.5507 | 0.6061 | 10.47 | 9.956 | 10.2 |

Calibration of p_t during validation (offset = |mean p - win rate|, log loss with p clipped to [0.01, 0.99], ECE over 10 equal-width bins, AUC within games, AUC gain over the step index t, fraction of p <= 0.005 or >= 0.995):

| batch | offset | log loss | ECE | AUC within | AUC gain over t | saturation |
|---|---|---|---|---|---|---|
| 130 | 0.3035 | 1.442 | 0.3972 | 0.5781 | 0.04774 | 0.07184 |
| 140 | 0.1709 | 1.079 | 0.2908 | 0.5693 | 0.05018 | 0.03761 |
| 150 | 0.242 | 1.347 | 0.4012 | 0.5178 | 0.01126 | 0.02691 |
| 160 | 0.2949 | 1.464 | 0.395 | 0.5523 | 0.0275 | 0.07909 |
| 170 | 0.3193 | 1.609 | 0.4208 | 0.5447 | 0.02284 | 0.1476 |
| 180 | 0.313 | 1.538 | 0.3932 | 0.6663 | 0.04001 | 0.1326 |

Sampling during validation (seconds are totals for the evaluation; the reasoning columns are the mean token count and the fractions ending with the answer prefix / EOS / the token cap):

| batch | s / decision | gen s | score s | env s | prompt s | reasoning tokens | answer | eos | cap | mean options |
|---|---|---|---|---|---|---|---|---|---|---|
| 130 | 0.04441 | 0.003 | 110.6 | 14.23 | 5.791 | 0 | – | – | – | – | 15.11 |
| 140 | 0.04418 | 0.003 | 102.1 | 13.38 | 5.188 | 0 | – | – | – | – | 14.17 |
| 150 | 0.04482 | 0.003 | 112.6 | 14.37 | 5.723 | 0 | – | – | – | – | 13.88 |
| 160 | 0.04294 | 0.003 | 109.4 | 13.86 | 5.512 | 0 | – | – | – | – | 14.29 |
| 170 | 0.0436 | 0.003 | 101.3 | 12.83 | 5.09 | 0 | – | – | – | – | 15.36 |
| 180 | 0.04605 | 0.003 | 111.5 | 13.82 | 5.628 | 0 | – | – | – | – | 15.7 |

## Training (mean over the first and last 10 batches)

| metric | first [121, 130] | last [171, 180] |
|---|---|---|
| win_rate | 0.7656 | 0.8531 |
| mean_return | 0.9846 | 1.097 |
| mean_bonus | 0.7301 | 0.8137 |
| mixed_groups | 1.5 | 0.7 |
| active_groups | 2.9 | 2.7 |
| mean_length | 28.31 | 25.01 |
| mean_forecast | 0.8129 | 0.8104 |
| mean_forecast_logit | 10.47 | 10.51 |
| cal_loss | 1.067 | 0.68 |
| platt_a | 1.164 | 1.151 |
| platt_b | -9.371 | -9.063 |
| decisions | 905.9 | 800.3 |
| reasoning_tokens | 0 | 0 |
| rollout_s | 60.98 | 46.79 |
| update_s | 411.1 | 322.4 |
| gen_s | 0.0016 | 0.0013 |
| score_s | 45.93 | 32.2 |
| env_s | 5.231 | 3.791 |
| prompt_s | 2.285 | 1.571 |
| mean_reasoning_tokens | 0 | 0 |
| reasoning_end_answer | – | – |
| reasoning_end_eos | – | – |
| reasoning_end_cap | – | – |
| reasoning_end_cap_in_think | – | – |
| mean_options | 24.15 | 21.17 |
| behavior_old_mean_abs_diff | 1.536e-09 | 2.433e-10 |
| lr | 2e-06 | 2e-06 |
| mean_conf | – | – |
| mean_conf_hat | – | – |
| conf_entropy | – | – |
| conf_brier | – | – |
| mean_abs_conf_adv | – | – |
| first_pass_loss | 0.1347 | 0.07994 |
| last_pass_loss | 0.1325 | 0.08004 |
| first_pass_grad_norm | 5.067 | 3.913 |
| last_pass_grad_norm | 4.866 | 3.659 |
| first_pass_clip_frac | 0 | 0 |
| last_pass_clip_frac | 0.03068 | 0.02241 |
| first_pass_kl | 0.007766 | 0.006926 |
| last_pass_kl | 0.007268 | 0.00788 |
| first_pass_cal_loss | 1.067 | 0.68 |
| last_pass_cal_loss | 1.047 | 0.6803 |
| first_pass_kl_old | -3.164e-11 | 0 |
| last_pass_kl_old | 0.003703 | 0.001993 |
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
| sec_per_decision | 0.06731 | 0.05847 |
| sec_per_decision_with_update | 0.5211 | 0.4614 |

- peak GPU memory: 35.9 GiB
- max sampling vs training log-prob diff: 1.907e-06
- cal_loss is the bce loss of the rollout forecasts (logged also when alpha = 0); first/last_pass_cal_loss are the values inside the update (0 when alpha = 0)

## Log tail

```
{"batch": 162, "split": "train", "rollout_s": 53.59, "update_s": 403.5, "reasoning_tokens": 0, "gpu_peak_gb": 33.71, "decisions": 922, "sec_per_decision": 0.058125265766896805, "gen_s": 0.001, "score_s": 39.288, "env_s": 3.982, "prompt_s": 1.81, "mean_reasoning_tokens": 0.0, "mean_options": 20.843817787418654, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.84375, "mean_return": 1.0803847585956932, "mean_bonus": 0.7887825286523107, "mean_length": 28.8125, "mixed_groups": 2, "active_groups": 3, "mean_forecast": 0.8536098031508949, "mean_forecast_logit": 11.106391250957895, "cal_loss": 0.9483212360967258, "cal_loss_kind": "bce", "platt_a": 1.1125184297561646, "platt_b": -9.182909965515137, "sampling_vs_old_max_abs_logp_diff": 2.384185791015625e-07, "behavior_old_mean_abs_diff": 2.58588480587378e-10, "lr": 2e-06, "passes": [{"loss": 0.1636810122265686, "grad_norm": 9.375, "clip_frac": 0.0, "kl": 0.007919937483995962, "cal_loss": 0.9483212360967262, "kl_old": 0.0}, {"loss": 0.1624707521983595, "grad_norm": 8.875, "clip_frac": 0.04013015184381779, "kl": 0.008830234778451226, "cal_loss": 0.9462230627537236, "kl_old": 0.0034019824868944874}]}
{"batch": 163, "split": "train", "rollout_s": 41.62, "update_s": 334.53, "reasoning_tokens": 0, "gpu_peak_gb": 33.4, "decisions": 698, "sec_per_decision": 0.05962055802003702, "gen_s": 0.001, "score_s": 34.169, "env_s": 4.039, "prompt_s": 1.549, "mean_reasoning_tokens": 0.0, "mean_options": 29.18051575931232, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.2536272535379944, "mean_bonus": 0.8454241784599815, "mean_length": 21.8125, "mixed_groups": 0, "active_groups": 2, "mean_forecast": 0.7512116448297953, "mean_forecast_logit": 10.252851609172657, "cal_loss": 0.5781912917334933, "cal_loss_kind": "bce", "platt_a": 1.1190853118896484, "platt_b": -9.170513153076172, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.06185148248018635, "grad_norm": 0.384765625, "clip_frac": 0.0, "kl": 0.0013812951719717895, "cal_loss": 0.5781912917334939, "kl_old": 0.0}, {"loss": 0.06246521485927303, "grad_norm": 0.345703125, "clip_frac": 0.0071633237822349575, "kl": 0.0013100992014175952, "cal_loss": 0.5840196800656636, "kl_old": 0.0005802337966197541}]}
{"batch": 164, "split": "train", "rollout_s": 69.06, "update_s": 473.91, "reasoning_tokens": 0, "gpu_peak_gb": 35.9, "decisions": 1077, "sec_per_decision": 0.0641203840905688, "gen_s": 0.002, "score_s": 58.997, "env_s": 6.49, "prompt_s": 3.048, "mean_reasoning_tokens": 0.0, "mean_options": 20.90714948932219, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.84375, "mean_return": 1.0580019793577948, "mean_bonus": 0.7141732645259826, "mean_length": 33.65625, "mixed_groups": 1, "active_groups": 2, "mean_forecast": 0.7264326929011855, "mean_forecast_logit": 9.72541565394778, "cal_loss": 0.9741656618709523, "cal_loss_kind": "bce", "platt_a": 1.126772165298462, "platt_b": -9.156875610351562, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.1440385674640794, "grad_norm": 3.5625, "clip_frac": 0.0, "kl": 0.007359198131123371, "cal_loss": 0.9741656618709535, "kl_old": 0.0}, {"loss": 0.1465566465933854, "grad_norm": 3.515625, "clip_frac": 0.017641597028783658, "kl": 0.007258532295962308, "cal_loss": 0.9990150144646923, "kl_old": 0.0016587185660444593}]}
{"batch": 165, "split": "train", "rollout_s": 40.07, "update_s": 219.19, "reasoning_tokens": 0, "gpu_peak_gb": 30.95, "decisions": 562, "sec_per_decision": 0.07129641826466733, "gen_s": 0.0, "score_s": 12.686, "env_s": 1.942, "prompt_s": 0.598, "mean_reasoning_tokens": 0.0, "mean_options": 22.225978647686834, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.5625, "mean_return": 0.7658210865845229, "mean_bonus": 0.677736955281743, "mean_length": 17.5625, "mixed_groups": 1, "active_groups": 1, "mean_forecast": 0.7865525219735302, "mean_forecast_logit": 10.32218543829867, "cal_loss": 1.0866788494291644, "cal_loss_kind": "bce", "platt_a": 1.1343446969985962, "platt_b": -9.142988204956055, "sampling_vs_old_max_abs_logp_diff": 2.1606683731079102e-07, "behavior_old_mean_abs_diff": 3.8446056460994843e-10, "lr": 2e-06, "passes": [{"loss": 0.110395813216833, "grad_norm": 4.34375, "clip_frac": 0.0, "kl": 0.008729020601584888, "cal_loss": 1.0866788494291626, "kl_old": 0.0}, {"loss": 0.10681948978258404, "grad_norm": 3.828125, "clip_frac": 0.037366548042704624, "kl": 0.010889118333785055, "cal_loss": 1.0580496625784357, "kl_old": 0.0037315711644196423}]}
{"batch": 166, "split": "train", "rollout_s": 44.77, "update_s": 342.85, "reasoning_tokens": 0, "gpu_peak_gb": 35.76, "decisions": 718, "sec_per_decision": 0.06235328723461183, "gen_s": 0.002, "score_s": 38.635, "env_s": 3.985, "prompt_s": 1.806, "mean_reasoning_tokens": 0.0, "mean_options": 25.9066852367688, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.2662528614118735, "mean_bonus": 0.8875095380395784, "mean_length": 22.4375, "mixed_groups": 0, "active_groups": 2, "mean_forecast": 0.8308366689218785, "mean_forecast_logit": 10.845705555674094, "cal_loss": 0.35778157661277254, "cal_loss_kind": "bce", "platt_a": 1.136677622795105, "platt_b": -9.13440990447998, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.033572616360959984, "grad_norm": 0.515625, "clip_frac": 0.0, "kl": 0.004919924163131188, "cal_loss": 0.3577815766127715, "kl_old": 0.0}, {"loss": 0.033687258738744674, "grad_norm": 0.31640625, "clip_frac": 0.006963788300835654, "kl": 0.0026888981500738543, "cal_loss": 0.3597191600019478, "kl_old": 0.0011590495913141618}]}
{"batch": 167, "split": "train", "rollout_s": 45.41, "update_s": 350.32, "reasoning_tokens": 0, "gpu_peak_gb": 31.97, "decisions": 901, "sec_per_decision": 0.05039965987337813, "gen_s": 0.001, "score_s": 36.149, "env_s": 4.607, "prompt_s": 1.724, "mean_reasoning_tokens": 0.0, "mean_options": 20.265260821309656, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.8125, "mean_return": 1.0402816434886308, "mean_bonus": 0.7592721449621032, "mean_length": 28.15625, "mixed_groups": 1, "active_groups": 4, "mean_forecast": 0.8070907450005098, "mean_forecast_logit": 10.390143054703893, "cal_loss": 0.9179755016688079, "cal_loss_kind": "bce", "platt_a": 1.1395889520645142, "platt_b": -9.125650405883789, "sampling_vs_old_max_abs_logp_diff": 1.1920928955078125e-07, "behavior_old_mean_abs_diff": 1.323077575480369e-10, "lr": 2e-06, "passes": [{"loss": 0.10400953806913549, "grad_norm": 5.0, "clip_frac": 0.0, "kl": 0.009086404216187888, "cal_loss": 0.9179755016688099, "kl_old": 0.0}, {"loss": 0.10502551464730914, "grad_norm": 4.8125, "clip_frac": 0.025527192008879023, "kl": 0.009482975288540484, "cal_loss": 0.9250957106213147, "kl_old": 0.0018380425878687784}]}
{"batch": 168, "split": "train", "rollout_s": 51.99, "update_s": 384.38, "reasoning_tokens": 0, "gpu_peak_gb": 33.04, "decisions": 1029, "sec_per_decision": 0.0505217718081757, "gen_s": 0.001, "score_s": 43.625, "env_s": 5.796, "prompt_s": 2.154, "mean_reasoning_tokens": 0.0, "mean_options": 18.085519922254615, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.90625, "mean_return": 1.1479644972046563, "mean_bonus": 0.8057149906821875, "mean_length": 32.15625, "mixed_groups": 3, "active_groups": 4, "mean_forecast": 0.793174102354163, "mean_forecast_logit": 10.236513679066947, "cal_loss": 0.8446266603482011, "cal_loss_kind": "bce", "platt_a": 1.1416033506393433, "platt_b": -9.117637634277344, "sampling_vs_old_max_abs_logp_diff": 1.6689300537109375e-06, "behavior_old_mean_abs_diff": 2.490767468748102e-09, "lr": 2e-06, "passes": [{"loss": 0.14920908579625802, "grad_norm": 8.875, "clip_frac": 0.0, "kl": 0.011256479037126217, "cal_loss": 0.8446266603481968, "kl_old": 0.0}, {"loss": 0.14824186572394638, "grad_norm": 6.65625, "clip_frac": 0.034013605442176874, "kl": 0.013935290563881268, "cal_loss": 0.8480374554845355, "kl_old": 0.002679524546809516}]}
{"batch": 169, "split": "train", "rollout_s": 67.26, "update_s": 382.2, "reasoning_tokens": 0, "gpu_peak_gb": 33.67, "decisions": 888, "sec_per_decision": 0.0757395034437781, "gen_s": 0.002, "score_s": 57.875, "env_s": 6.052, "prompt_s": 2.859, "mean_reasoning_tokens": 0.0, "mean_options": 21.274774774774773, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.78125, "mean_return": 1.0072615747816167, "mean_bonus": 0.7533719159387223, "mean_length": 27.75, "mixed_groups": 1, "active_groups": 3, "mean_forecast": 0.7489200857266582, "mean_forecast_logit": 10.068187219602567, "cal_loss": 0.93926970993157, "cal_loss_kind": "bce", "platt_a": 1.1428197622299194, "platt_b": -9.110108375549316, "sampling_vs_old_max_abs_logp_diff": 8.940696716308594e-08, "behavior_old_mean_abs_diff": 1.0068352158005174e-10, "lr": 2e-06, "passes": [{"loss": 0.0965110764272481, "grad_norm": 2.953125, "clip_frac": 0.0, "kl": 0.015696883325211214, "cal_loss": 0.9392697099315706, "kl_old": 0.0}, {"loss": 0.09376597453027102, "grad_norm": 2.640625, "clip_frac": 0.04391891891891892, "kl": 0.011088277781088625, "cal_loss": 0.9124445248584242, "kl_old": 0.004441123287956994}]}
{"batch": 170, "split": "train", "rollout_s": 35.78, "update_s": 263.12, "reasoning_tokens": 0, "gpu_peak_gb": 33.84, "decisions": 591, "sec_per_decision": 0.06053946425668681, "gen_s": 0.001, "score_s": 24.285, "env_s": 2.658, "prompt_s": 1.217, "mean_reasoning_tokens": 0.0, "mean_options": 23.148900169204737, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.274295170199279, "mean_bonus": 0.9143172339975966, "mean_length": 18.46875, "mixed_groups": 0, "active_groups": 4, "mean_forecast": 0.8653990366415778, "mean_forecast_logit": 11.49678701313619, "cal_loss": 0.2803561838773266, "cal_loss_kind": "bce", "platt_a": 1.1425422430038452, "platt_b": -9.103811264038086, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.029203344892991367, "grad_norm": 0.283203125, "clip_frac": 0.0, "kl": 0.00254361799731601, "cal_loss": 0.2803561838773267, "kl_old": 0.0}, {"loss": 0.02956614260515522, "grad_norm": 0.3359375, "clip_frac": 0.005076142131979695, "kl": 0.0027393799551398645, "cal_loss": 0.28390969807826194, "kl_old": 0.000559635372129592}]}
{"batch": 170, "split": "val", "eval_s": 120.87, "episodes": 80, "win_rate": 0.5625, "mean_length": 34.55, "gpu_peak_gb": 17.43, "forecast_offset": 0.31928102019399285, "forecast_logloss": 1.6089752397603228, "forecast_ece": 0.4208274086820725, "forecast_auc_within": 0.5446658874685292, "forecast_auc_t_only": 0.6427338553506777, "forecast_auc_t_plus": 0.6655710617159215, "forecast_auc_step_gain": 0.02283720636524378, "forecast_saturation": 0.1476121562952243, "forecast_brier": 0.4418928788542766, "forecast_brier_const": 0.24874288191572022, "mean_forecast": 0.7838251591230811, "mean_forecast_logit": 10.183416998679663, "forecast_auc": 0.5309434726782858, "forecast_auc_t0": 0.5946031746031746, "forecast_s_mean_win": 10.344937542888605, "forecast_s_mean_lose": 10.043287013028118, "decisions": 2764, "sec_per_decision": 0.04360335720258235, "gen_s": 0.003, "score_s": 101.303, "env_s": 12.831, "prompt_s": 5.09, "mean_reasoning_tokens": 0.0, "mean_options": 15.356005788712011, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:06<00:00,  6.37s/it]
Writing model shards: 100%|██████████| 1/1 [00:06<00:00,  6.37s/it]
{"batch": 171, "split": "train", "rollout_s": 32.17, "update_s": 242.06, "reasoning_tokens": 0, "gpu_peak_gb": 32.73, "decisions": 604, "sec_per_decision": 0.05326229294404289, "gen_s": 0.001, "score_s": 27.617, "env_s": 3.027, "prompt_s": 1.277, "mean_reasoning_tokens": 0.0, "mean_options": 22.33112582781457, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.96875, "mean_return": 1.2230559357469475, "mean_bonus": 0.8476864524898251, "mean_length": 18.875, "mixed_groups": 1, "active_groups": 3, "mean_forecast": 0.7574080122505247, "mean_forecast_logit": 10.395446123666321, "cal_loss": 0.4834825516956553, "cal_loss_kind": "bce", "platt_a": 1.143721580505371, "platt_b": -9.096451759338379, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.03789209132311555, "grad_norm": 4.34375, "clip_frac": 0.0, "kl": 0.003503509599657697, "cal_loss": 0.48348255169565524, "kl_old": 0.0}, {"loss": 0.0407365343794055, "grad_norm": 4.0, "clip_frac": 0.011589403973509934, "kl": 0.005628966786986111, "cal_loss": 0.5144574238404026, "kl_old": 0.0007328962450785353}]}
{"batch": 172, "split": "train", "rollout_s": 54.94, "update_s": 413.02, "reasoning_tokens": 0, "gpu_peak_gb": 33.63, "decisions": 959, "sec_per_decision": 0.057290087153938934, "gen_s": 0.002, "score_s": 46.872, "env_s": 5.294, "prompt_s": 2.362, "mean_reasoning_tokens": 0.0, "mean_options": 21.677789363920752, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.78125, "mean_return": 1.0069198757558546, "mean_bonus": 0.7522329191861815, "mean_length": 29.96875, "mixed_groups": 1, "active_groups": 3, "mean_forecast": 0.8196946700123975, "mean_forecast_logit": 10.556362472311424, "cal_loss": 0.9260259724789193, "cal_loss_kind": "bce", "platt_a": 1.1478419303894043, "platt_b": -9.086295127868652, "sampling_vs_old_max_abs_logp_diff": 1.3113021850585938e-06, "behavior_old_mean_abs_diff": 2.2996578276219533e-09, "lr": 2e-06, "passes": [{"loss": 0.08804456002997085, "grad_norm": 4.3125, "clip_frac": 0.0, "kl": 0.008109574765184657, "cal_loss": 0.9260259724789197, "kl_old": 0.0}, {"loss": 0.08810212639497905, "grad_norm": 3.875, "clip_frac": 0.03858185610010428, "kl": 0.007908330128982205, "cal_loss": 0.9305318922806438, "kl_old": 0.003964099508629601}]}
{"batch": 173, "split": "train", "rollout_s": 33.74, "update_s": 274.35, "reasoning_tokens": 0, "gpu_peak_gb": 31.98, "decisions": 626, "sec_per_decision": 0.05390470134564482, "gen_s": 0.001, "score_s": 28.369, "env_s": 3.42, "prompt_s": 1.348, "mean_reasoning_tokens": 0.0, "mean_options": 24.90894568690096, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.274001884201949, "mean_bonus": 0.9133396140064963, "mean_length": 19.5625, "mixed_groups": 0, "active_groups": 2, "mean_forecast": 0.8400498661703576, "mean_forecast_logit": 11.09566899077199, "cal_loss": 0.26795479906737385, "cal_loss_kind": "bce", "platt_a": 1.1505860090255737, "platt_b": -9.077299118041992, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.02744873393206504, "grad_norm": 0.1044921875, "clip_frac": 0.0, "kl": 0.0010645542189144015, "cal_loss": 0.2679547990673743, "kl_old": 0.0}, {"loss": 0.02729781729122216, "grad_norm": 0.115234375, "clip_frac": 0.003194888178913738, "kl": 0.001407483891908372, "cal_loss": 0.26611179646100247, "kl_old": 0.00023123879021349044}]}
{"batch": 174, "split": "train", "rollout_s": 49.38, "update_s": 322.03, "reasoning_tokens": 0, "gpu_peak_gb": 33.66, "decisions": 715, "sec_per_decision": 0.0690611572532387, "gen_s": 0.001, "score_s": 24.84, "env_s": 3.007, "prompt_s": 1.198, "mean_reasoning_tokens": 0.0, "mean_options": 24.613986013986015, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.9375, "mean_return": 1.203004132502588, "mean_bonus": 0.8850137750086262, "mean_length": 22.34375, "mixed_groups": 1, "active_groups": 3, "mean_forecast": 0.8677476532392568, "mean_forecast_logit": 10.77593718842193, "cal_loss": 0.4384781737678739, "cal_loss_kind": "bce", "platt_a": 1.154512882232666, "platt_b": -9.06750774383545, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.06121188092591723, "grad_norm": 8.1875, "clip_frac": 0.0, "kl": 0.012280320101841023, "cal_loss": 0.4384781737678746, "kl_old": 0.0}, {"loss": 0.06192017834168695, "grad_norm": 6.28125, "clip_frac": 0.015384615384615385, "kl": 0.011643947116710388, "cal_loss": 0.432728285054074, "kl_old": 0.0011703337822760735}]}
{"batch": 175, "split": "train", "rollout_s": 48.04, "update_s": 372.69, "reasoning_tokens": 0, "gpu_peak_gb": 34.21, "decisions": 887, "sec_per_decision": 0.05416184347941883, "gen_s": 0.001, "score_s": 40.444, "env_s": 4.941, "prompt_s": 2.232, "mean_reasoning_tokens": 0.0, "mean_options": 21.144306651634725, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.75, "mean_return": 0.9759500429767578, "mean_bonus": 0.753166809922526, "mean_length": 27.71875, "mixed_groups": 0, "active_groups": 2, "mean_forecast": 0.8798608733036607, "mean_forecast_logit": 10.891151802381238, "cal_loss": 0.8739882269817179, "cal_loss_kind": "bce", "platt_a": 1.1588494777679443, "platt_b": -9.057754516601562, "sampling_vs_old_max_abs_logp_diff": 1.1827796697616577e-07, "behavior_old_mean_abs_diff": 1.3334607325385094e-10, "lr": 2e-06, "passes": [{"loss": 0.08775493042360694, "grad_norm": 0.96875, "clip_frac": 0.0, "kl": 0.011905988785483955, "cal_loss": 0.8739882269817185, "kl_old": 0.0}, {"loss": 0.08979161470377583, "grad_norm": 1.5625, "clip_frac": 0.03269447576099211, "kl": 0.017213025391731508, "cal_loss": 0.8921950817058645, "kl_old": 0.0035222812462283094}]}
{"batch": 176, "split": "train", "rollout_s": 62.2, "update_s": 367.52, "reasoning_tokens": 0, "gpu_peak_gb": 33.37, "decisions": 861, "sec_per_decision": 0.07224002006300373, "gen_s": 0.001, "score_s": 23.767, "env_s": 2.73, "prompt_s": 1.098, "mean_reasoning_tokens": 0.0, "mean_options": 21.447154471544714, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.71875, "mean_return": 0.9502037186262562, "mean_bonus": 0.771512395420854, "mean_length": 26.90625, "mixed_groups": 1, "active_groups": 4, "mean_forecast": 0.8295130556244857, "mean_forecast_logit": 10.368518572374226, "cal_loss": 0.9395412451927708, "cal_loss_kind": "bce", "platt_a": 1.1596401929855347, "platt_b": -9.051658630371094, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.11451377489453307, "grad_norm": 6.125, "clip_frac": 0.0, "kl": 0.010095733152236996, "cal_loss": 0.9395412451927705, "kl_old": 0.0}, {"loss": 0.11087340025486014, "grad_norm": 5.8125, "clip_frac": 0.026713124274099883, "kl": 0.009500399456023524, "cal_loss": 0.9106092100324334, "kl_old": 0.0022383018653151883}]}
{"batch": 177, "split": "train", "rollout_s": 64.47, "update_s": 381.91, "reasoning_tokens": 0, "gpu_peak_gb": 33.67, "decisions": 981, "sec_per_decision": 0.06572336134682129, "gen_s": 0.002, "score_s": 25.59, "env_s": 2.912, "prompt_s": 1.258, "mean_reasoning_tokens": 0.0, "mean_options": 17.996941896024463, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.8125, "mean_return": 1.0420699831418212, "mean_bonus": 0.7652332771394043, "mean_length": 30.65625, "mixed_groups": 1, "active_groups": 3, "mean_forecast": 0.8803628319043716, "mean_forecast_logit": 10.841427442373728, "cal_loss": 0.9553084690616356, "cal_loss_kind": "bce", "platt_a": 1.1569116115570068, "platt_b": -9.0490083694458, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.10890196950401787, "grad_norm": 3.859375, "clip_frac": 0.0, "kl": 0.011714678385020924, "cal_loss": 0.9553084690616356, "kl_old": 0.0}, {"loss": 0.1079535390186237, "grad_norm": 3.140625, "clip_frac": 0.03669724770642202, "kl": 0.014409092795096595, "cal_loss": 0.9443360926948462, "kl_old": 0.0034293124070590426}]}
{"batch": 178, "split": "train", "rollout_s": 42.08, "update_s": 330.46, "reasoning_tokens": 0, "gpu_peak_gb": 32.94, "decisions": 824, "sec_per_decision": 0.05106199887192365, "gen_s": 0.001, "score_s": 35.707, "env_s": 4.228, "prompt_s": 1.756, "mean_reasoning_tokens": 0.0, "mean_options": 21.487864077669904, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.71875, "mean_return": 0.9234875387766437, "mean_bonus": 0.6824584625888124, "mean_length": 25.75, "mixed_groups": 1, "active_groups": 3, "mean_forecast": 0.779015793148609, "mean_forecast_logit": 10.072836531018748, "cal_loss": 1.1563048882176628, "cal_loss_kind": "bce", "platt_a": 1.1517843008041382, "platt_b": -9.04847240447998, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.1251273556907222, "grad_norm": 8.1875, "clip_frac": 0.0, "kl": 0.008172474000941506, "cal_loss": 1.1563048882176623, "kl_old": 0.0}, {"loss": 0.12370067093826265, "grad_norm": 8.5625, "clip_frac": 0.03155339805825243, "kl": 0.00865412469698374, "cal_loss": 1.1434437385789427, "kl_old": 0.002372084529075808}]}
{"batch": 179, "split": "train", "rollout_s": 44.35, "update_s": 262.29, "reasoning_tokens": 0, "gpu_peak_gb": 32.11, "decisions": 960, "sec_per_decision": 0.04619628017147382, "gen_s": 0.002, "score_s": 37.458, "env_s": 4.823, "prompt_s": 1.734, "mean_reasoning_tokens": 0.0, "mean_options": 11.107291666666667, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 0.84375, "mean_return": 1.1086758197930742, "mean_bonus": 0.8830860659769139, "mean_length": 30.0, "mixed_groups": 1, "active_groups": 2, "mean_forecast": 0.6224369175222819, "mean_forecast_logit": 9.1556922852993, "cal_loss": 0.3943415599761532, "cal_loss_kind": "bce", "platt_a": 1.1447291374206543, "platt_b": -9.049327850341797, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.11105893826189117, "grad_norm": 2.84375, "clip_frac": 0.0, "kl": 0.002047162613774487, "cal_loss": 0.39434155997615283, "kl_old": 0.0}, {"loss": 0.11302130002437139, "grad_norm": 3.0, "clip_frac": 0.020833333333333332, "kl": 0.001856114402163556, "cal_loss": 0.4096194116433689, "kl_old": 0.0017884150768319766}]}
{"batch": 180, "split": "train", "rollout_s": 36.54, "update_s": 257.97, "reasoning_tokens": 0, "gpu_peak_gb": 33.66, "decisions": 586, "sec_per_decision": 0.06235872519301066, "gen_s": 0.001, "score_s": 31.31, "env_s": 3.528, "prompt_s": 1.45, "mean_reasoning_tokens": 0.0, "mean_options": 24.947098976109213, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null, "win_rate": 1.0, "mean_return": 1.2649853105503635, "mean_bonus": 0.8832843685012113, "mean_length": 18.3125, "mixed_groups": 0, "active_groups": 2, "mean_forecast": 0.8278182473783811, "mean_forecast_logit": 10.983615683207333, "cal_loss": 0.36423880608563497, "cal_loss_kind": "bce", "platt_a": 1.1382731199264526, "platt_b": -9.050052642822266, "sampling_vs_old_max_abs_logp_diff": 0.0, "behavior_old_mean_abs_diff": 0.0, "lr": 2e-06, "passes": [{"loss": 0.03743583118946958, "grad_norm": 0.1982421875, "clip_frac": 0.0, "kl": 0.00037098611548581483, "cal_loss": 0.3642388060856363, "kl_old": 0.0}, {"loss": 0.0370354861034059, "grad_norm": 0.2392578125, "clip_frac": 0.006825938566552901, "kl": 0.0005777841536881693, "cal_loss": 0.35942153473150806, "kl_old": 0.00048142620727877565}]}
{"batch": 180, "split": "val", "eval_s": 132.3, "episodes": 80, "win_rate": 0.575, "mean_length": 35.8125, "gpu_peak_gb": 17.42, "forecast_offset": 0.3130462364480549, "forecast_logloss": 1.538296041606614, "forecast_ece": 0.3932081479988797, "forecast_auc_within": 0.6662576740383086, "forecast_auc_t_only": 0.6502581774936066, "forecast_auc_t_plus": 0.6902695814729798, "forecast_auc_step_gain": 0.040011403979373195, "forecast_saturation": 0.13263525305410123, "forecast_brier": 0.41907542325054997, "forecast_brier_const": 0.24934184918176588, "mean_forecast": 0.7873917861862748, "mean_forecast_logit": 10.197719907510967, "forecast_auc": 0.5506534079526877, "forecast_auc_t0": 0.6061381074168798, "forecast_s_mean_win": 10.465596713416273, "forecast_s_mean_lose": 9.955990439233869, "decisions": 2865, "sec_per_decision": 0.046045054440723036, "gen_s": 0.003, "score_s": 111.548, "env_s": 13.818, "prompt_s": 5.628, "mean_reasoning_tokens": 0.0, "mean_options": 15.70261780104712, "reasoning_end_answer": null, "reasoning_end_eos": null, "reasoning_end_cap": null, "reasoning_end_cap_in_think": null}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:06<00:00,  6.24s/it]
Writing model shards: 100%|██████████| 1/1 [00:06<00:00,  6.24s/it]
finished 2026-11-28T05:30:10-05:00, wall time 26451 s
```

## Executor notes

_(executor: deviations from the issue, problems met, your reading of the results, open questions)_
