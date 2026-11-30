# E0016 · Does rewarding progress help an agent win TextWorld in fewer turns?

**On C4, both recipe-score policies scored 0/80 at every validation through batch 180. Their selected batch-10 checkpoints each won 0/120 held-out episodes.** The two C4 planner policies were still training and each scored 0/80 at batch 100. All four C2 policies also had 0/120 test wins. On C3, recipe score with whole-episode credit led at 97/120. Planner reward-to-go won 92/120 with a turn cost and 89/120 without it. The turn-cost policy used two more commands across their 84 shared wins.

## 1. What actually ran

**November 30, 2026, 00:24 ET.** Fourteen of the 16 Slurm jobs in `runs/E0016-four-gpu-r1/jobs.jsonl` had completed. The two C4 planner jobs were running. Each allocation requested four L40S GPUs. Ten policies in this run had held-out results (four on C3, four on C2 and two on C4). The earlier one-GPU C3 recipe-score runs bring the total to 12 of the 14 E0016 configurations. [Earlier E0016 report](E0016-interim.md)

| Arm | Slurm job (train / test if separate) | Training reward | Credit assignment | Last validation batch | Outcome |
|---|---|---|---|---:|---|
| C3 d0 | 8213499 / 8213500 | Sparse | Reward-to-go | 180 | Tested batch 150 |
| C3 d3 | 8213507 / 8213508 | Planner | Whole episode | 180 | Tested batch 150 |
| C3 d4 | 8213501 / 8213502 | Planner | Reward-to-go | 180 | Tested batch 90 |
| C3 speed | 8213509 / 8213510 | Planner + turn cost | Reward-to-go | 143 | KL stop, tested batch 143 |
| C2 d1 | 8213503 | Recipe score | Whole episode | 180 | Tested batch 30 |
| C2 d2 | 8213511 | Recipe score | Reward-to-go | 180 | Tested batch 10 |
| C2 d3 | 8213504 | Planner | Whole episode | 180 | Tested batch 10 |
| C2 d4 | 8213512 | Planner | Reward-to-go | 180 | Tested batch 10 |
| C4 d1 | 8213505 | Recipe score | Whole episode | 180 | Tested batch 10 |
| C4 d2 | 8213513 | Recipe score | Reward-to-go | 180 | Tested batch 10 |
| C4 d3 | 8213506 | Planner | Whole episode | 100 | Running |
| C4 d4 | 8213514 | Planner | Reward-to-go | 100 | Running |

The earlier C3 d0, d3 and d4 jobs hit the KL guard at batch 143. The four-GPU runs restarted from the common supervised checkpoint and reached batch 180. This time the speed arm hit the guard when reference-policy KL exceeded 0.5 for three consecutive batches. The training code saved and evaluated that stop checkpoint as the protocol requires. [Checkpoint selection](../scripts/E0016_select.py)

## 2. Why use GRPO, and why these five comparisons?

Group Relative Policy Optimization (GRPO) samples eight attempts from the same initial game state and compares each with its group. Four games give 32 episodes per training batch. All arms used training seed 17 and the reconstructed C1 supervised model as both the starting policy and the KL reference. The win forecast used Platt-only calibration and contributed zero reward.

- **Progress signal.** C3 d0, d2 and d4 all use reward-to-go and earn one point for a win. d2 adds recipe-score progress and d4 adds planner progress. The four-GPU d0 and d4 give a direct comparison under the same training setup.
- **Credit assignment.** Compare d1 with d2 for recipe score, and d3 with d4 for the planner. Each C3 pair shares its GPU count. C2 tests both pairs on recipes with two or three ingredients in one room. C3 uses one ingredient in six rooms, and C4 combines multiple ingredients with navigation. [Difficulty definitions](../docs/data.md)
- **Turn cost and historical control.** The speed arm adds a turn cost to d4. Historical g2 used sparse whole-episode credit and won 92/120 on C3. Its starting model won 80/80 on C1 validation, versus 71/80 for the reconstruction, which limits comparisons with g2. [Baseline provenance](E0016-start.md)

## 3. How the dense reward works

Let $T_i$ be the number of commands in attempt $i$, $z_i$ its win indicator, and $\Phi_{i,t}$ its progress before command $t$, counting from zero. The horizon $H$ is 38 on C2, 30 on C3 and 102 on C4. The progress coefficient $\eta$ is 0 for d0 and 0.5 for dense arms. The turn-cost coefficient $\kappa$ is 0.1 for speed and zero elsewhere.

| Signal | Definition | What a change means |
|---|---|---|
| Recipe score | Current score divided by maximum score | Earning one point in a five-point recipe adds 0.10 to the reward. |
| Planner | $1-L_t/L_0$ clipped to $[-1,1]$, where $L_t$ is the remaining planner command count and $L_0$ is its initial value | With an initial ten-command plan, shortening it by one adds 0.05 within the unclipped range. |

Both potentials start at zero and reach one on a win. An irreversible loss freezes the preceding potential. A timeout keeps the last live value. The policy sees observations and admissible commands. The environment supplies both progress measures during training.

$$
r_{i,t}=\eta(\Phi_{i,t+1}-\Phi_{i,t})-\frac{\kappa}{H}
+\mathbf{1}_{\{t=T_i-1\}}\left[z_i-(1-z_i)\kappa\left(1-\frac{T_i}{H}\right)\right].
$$

The progress differences telescope. A winner pays for the commands it uses. A failure also pays the unused part of its horizon on the last command, so its total time cost is $\kappa$.

$$
R_i=\sum_{t=0}^{T_i-1}r_{i,t}
=z_i+\eta(\Phi_{i,T_i}-\Phi_{i,0})
-\kappa\left[z_i\frac{T_i}{H}+(1-z_i)\right].
$$

For C3 speed, a ten-command win earns $1.5-0.1(10/30)\approx1.4667$ and a fifteen-command win earns $1.4500$. A failure at progress 0.4 earns $0.5(0.4)-0.1=0.10$ at any length. [Reward implementation](../jevtw/rewards.py)

## 4. Why credit assignment can change the result

**Whole-episode credit (d1 and d3).** Every action in attempt $i$ receives its total return minus the mean return of the eight attempts at that game.

$$
A^{\mathrm{episode}}_{i,t}=R_i-\frac{1}{8}\sum_{j=1}^{8}R_j,
\qquad 0\le t<T_i.
$$

**Reward-to-go credit (d0, d2, d4 and speed).** Let $G_{i,t}$ be the return remaining at turn $t$. When $t\ge T_i$, the sum is empty and the finished attempt contributes zero to that turn's mean. The denominator stays eight, and the policy update uses only actions actually taken.

$$
G_{i,t}=\sum_{u=t}^{T_i-1}r_{i,u}.
$$

The advantage compares the eight remaining returns at the same turn.

$$
A^{\mathrm{RTG}}_{i,t}=G_{i,t}-\frac{1}{8}\sum_{j=1}^{8}G_{j,t},
\qquad 0\le t<T_i.
$$

**Worked example.** Suppose all eight attempts lose and the only reward is 0.20 on turn 2 of one attempt. Its whole-episode advantage is $0.20-0.20/8=0.175$ on every action. Reward-to-go assigns it 0.175 through turn 2 and zero on every later action. At turn zero the two rules agree for every attempt because $G_{i,0}=R_i$.

## 5. Did dense reward supply information when the policy lost?

In the starting-policy probe, all 320 attempts lost on each of C2 and C4. Sparse return was equal within every eight-attempt group. Recipe score distinguished 19/40 groups on each difficulty, and planner return distinguished 22/40 on C2 and 27/40 on C4. During training, a group counts as active if any action receives a nonzero advantage. [Coverage measurements](E0016-interim.md)

| C2 arm | Active training groups / 720 | Training wins / 5,760 | Selected validation wins / 80 | Test wins / 120 | Mean final score / planner progress on test losses |
|---|---:|---:|---:|---:|---:|
| d1 | 346 | 8 | 1 | 0 | 0.320 / 0.328 |
| d2 | 360 | 11 | 1 | 0 | 0.309 / 0.319 |
| d3 | 400 | 6 | 1 | 0 | 0.317 / 0.324 |
| d4 | 466 | 13 | 0 | 0 | 0.315 / 0.328 |

For C2 d4, 458 of the 466 active training groups consisted entirely of losses. Each C2 policy lost all 120 held-out episodes before the 38-command horizon. Cooking was the last command in 89–92 episodes per arm.

**C4.** The two recipe-score policies tied at 0/80 wins at all 18 scheduled post-start validations, so the earliest-checkpoint rule selected batch 10 for both held-out tests. The planner rows include all completed training batches at the cutoff. Both planner policies scored 0/80 at every validation through batch 100.

| C4 arm | Through batch | Active training groups | Training wins / episodes | Test wins / 120 | Test timeouts / 120 | Mean final score / planner progress on test losses |
|---|---:|---:|---:|---:|---:|---:|
| d1 · score, whole episode | 180 | 381/720 | 2/5,760 | 0 | 20 | 0.176 / 0.221 |
| d2 · score, reward-to-go | 180 | 458/720 | 6/5,760 | 0 | 18 | 0.166 / 0.216 |
| d3 · planner, whole episode | 109 | 283/436 | 3/3,488 | Pending | — | — |
| d4 · planner, reward-to-go | 107 | 346/428 | 4/3,424 | Pending | — | — |

Replaying the C4 test commands showed that d1 earned at least one recipe point in 101/120 episodes and d2 in 102/120. Most episodes ended in a loss before the 102-command limit (100 for d1 and 102 for d2). [Episode replay](../scripts/replay_progress.py)

At the same 100-batch training budget, planner shaping supplied credit in more groups than recipe score under both rules. The counts were 262 versus 204 out of 400 for whole-episode credit and 323 versus 261 for reward-to-go. All four policies scored 0/80 on the batch-100 validation.

Historical g2 won 0/120 on both C2 and C4. H31 requires a dense policy to win at least 6/120 on either difficulty. All four C2 policies and both tested C4 policies fell short. The two C4 planner tests are still outstanding. [Historical results](E0016-start.md)

## 6. Which policies won, and how many turns did they use?

**Validation.** All six C3 policies started at 11/80 wins on 40 games with sampling seeds 17 and 23. We selected the earliest post-zero checkpoint with the highest validation win rate for each completed schedule. The speed arm used its mandatory stop checkpoint (61/80 at batch 143). The 18-point mean uses scheduled validations at batches 10 through 180.

| C3 arm | First peak batch | Peak wins / 80 | Commands per win at peak | 18-point mean win rate | First batch ≥58/80 |
|---|---:|---:|---:|---:|---:|
| d0 · sparse, reward-to-go | 150 | 58 | 11.26 | 59.8% | 150 |
| d1 · score, whole episode | 140 | 59 | 12.51 | 61.7% | 90 |
| d2 · score, reward-to-go | 160 | 62 | 12.29 | 64.5% | 90 |
| d3 · planner, whole episode | 150 | 63 | 12.27 | 65.2% | 110 |
| d4 · planner, reward-to-go | 90 | 62 | 12.24 | 62.9% | 90 |
| speed · d4 + turn cost | 100 | 62 | 11.74 | — | 80 |

H32 predicted that reward-to-go would improve the curve mean for both signals. It improved the recipe-score mean and lowered the planner mean. The earliest dense arm in the original matrix to reach g2's 58/80 validation benchmark did so at batch 90. H34 required batch 60 or earlier. [Prespecified criteria](../docs/E0016.md)

**Held-out test.** Within each difficulty, every tested checkpoint played the same 40 held-out games once at each of sampling seeds 101, 102 and 103. Mean commands per win uses each policy's own wins. The Brier score and absolute calibration offset weight each decision equally. The constant forecast uses the fraction of decisions that came from winning episodes.

| C3 arm | Wins / 120 | Win rate | Timeouts / 120 | Mean commands per win | Brier / constant | Absolute offset |
|---|---:|---:|---:|---:|---:|---:|
| d0 | 89 | 74.2% | 19 | 12.61 | 0.216 / 0.237 | 0.069 |
| d1 | 97 | 80.8% | 16 | 12.91 | 0.195 / 0.212 | 0.114 |
| d2 | 88 | 73.3% | 22 | 12.66 | 0.233 / 0.243 | 0.184 |
| d3 | 84 | 70.0% | 22 | 12.43 | 0.226 / 0.248 | 0.073 |
| d4 | 89 | 74.2% | 21 | 12.19 | 0.183 / 0.241 | 0.001 |
| speed | 92 | 76.7% | 22 | 12.16 | 0.184 / 0.238 | 0.081 |

Matched by game, environment seed and sampling seed, speed gained eight wins and lost five against d4. On their 84 joint wins it was faster on 14, tied on 54 and slower on 16, for **two extra commands in total** ($2/84\approx0.024$ per shared win). The three-win gain is 2.5 percentage points, below the design's five-point margin for this single training seed. Comparing d4 with d0, each policy won 12 episodes the other lost. On their 77 shared wins, d4 used **40 fewer commands** (0.52 fewer per shared win).

d1 came closest to H30's target of $92+0.05(120)=98$ C3 test wins, one win short. Both planner arms timed out more often than d1, missing H33's required 10-percentage-point reduction against each comparison arm. All four preregistered dense arms beat their own constant Brier baseline. Of those, d3 and d4 also fell below H35's absolute-offset limit of 0.1. The exploratory speed arm met both calibration criteria. The three sampling seeds repeat the same games, and the experiment used one training seed.

**Reproducibility.** With the local artifacts, run `python scripts/E0016_results.py --runs runs/E0016-four-gpu-r1` for the four-GPU results and `python scripts/E0016_results.py --runs runs` for the earlier C3 score arms. Checkpoint choices come from `metrics.jsonl`, test totals from `final_test/summary.json`, and paired counts and lengths from `final_test/episodes.jsonl`. Run `python -m pytest -q tests/test_e0016.py` to check the return decomposition, turn cost and padded group baseline. [Results script](../scripts/E0016_results.py) · [Equation tests](../tests/test_e0016.py)
