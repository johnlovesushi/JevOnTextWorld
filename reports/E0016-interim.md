# E0016 · Does rewarding progress help an agent win TextWorld in fewer turns?

**Five GRPO training runs started, all on C3. Two completed the 180-batch schedule and held-out test.** Recipe-score shaping with whole-episode credit won **97/120** test episodes. The same reward with reward-to-go credit won **88/120**. On the 85 episodes both models solved, whole-episode credit also used 12 fewer commands in total. Planner shaping reached the highest validation win rate, **64/80**, but both planner runs hit the training stop rule before final testing. The experiment established that dense rewards can distinguish unsuccessful attempts. It did not establish that planner shaping or an explicit turn cost makes a trained agent win faster.

## 1. What actually ran

**Final scheduler status, November 28, 2026 at 16:58 ET.** All ten E0016 submissions had reached a terminal state. Slurm recorded four completed jobs (SFT, coverage, d1 and d2), three failed jobs (d0, d3 and d4, each stopped by the KL guard), and three dependent jobs cancelled with zero elapsed time. The E0016 queue was empty. Only d1 and d2 produced held-out test directories.

We submitted ten Slurm jobs requesting one L40S GPU each. Seven jobs started. One rebuilt the C1 supervised starting model, one measured how often the starting model received a useful reward signal, and five trained C3 policies. The other three jobs were cancelled before receiving a GPU. The held-out evaluations ran inside the two successful training jobs.

| C3 arm | Slurm job | Training reward | Credit assignment | Batches run | Outcome |
|---|---:|---|---|---:|---|
| d0 | 8173583 | Terminal win only | Reward-to-go | 143 | KL stop |
| d1 | 8173585 | Terminal win + recipe-score progress | Whole episode | 180 | Tested batch 140 |
| d2 | 8173586 | Terminal win + recipe-score progress | Reward-to-go | 180 | Tested batch 160 |
| d3 | 8173587 | Terminal win + planner progress | Whole episode | 143 | KL stop |
| d4 | 8173588 | Terminal win + planner progress | Reward-to-go | 143 | KL stop |

For d0, d3 and d4, the maximum logged reference-policy KL across optimization passes exceeded 0.5 for three consecutive batches. The guard stopped training at batch 143. Because the jobs exited there, the C3 turn-cost run scheduled after d4 never started. The dependent jobs 8173589–8173591 contained four C2 and four C4 training configurations. None of those eight started. We prepared 1,400 games across C0–C4. Preparing a difficulty, replaying a walkthrough and measuring coverage are distinct from training a policy on that difficulty.

## 2. Why use GRPO, and why these five comparisons?

C3 requires finding and preparing one ingredient across six rooms, with at most 30 commands. Each training batch sampled four games. For each game, the policy played eight attempts from the same initial state, giving 32 episodes per batch. **Group Relative Policy Optimization (GRPO)** compares each attempt with the mean of its own eight-attempt group. Actions with above-average credit are encouraged; actions with below-average credit are discouraged. Comparing attempts on the same map controls for differences in how difficult individual games are.

The original C1 starting checkpoint was unavailable. Job 8173405 rebuilt it from Qwen3-1.7B and 1,709 expert C1 examples. All five arms used that same rebuilt model as their starting policy and KL reference, training seed 17, learning rate 0.000002, two optimization passes per batch and KL coefficient 0.04. The win-probability forecast was trained on the binary outcome with Platt-only calibration. Its prediction contributed zero reward. Those choices keep the comparison focused on two questions:

- **Which progress signal helps?** Compare d0, d2 and d4. All use reward-to-go; the signal changes from terminal win alone to recipe progress or planner progress.
- **Which actions should receive the credit?** Compare d1 with d2 for the recipe reward, and d3 with d4 for the planner reward. Within each pair the reward is identical.
- **How does this compare with earlier work?** Historical g2 used sparse reward and whole-episode credit and won 92/120 on C3 test. Its starting model won 80/80 on C1 validation; our reconstruction won 71/80. The historical comparison therefore mixes reward changes with a measured difference in initialization. [Historical g2 results](https://github.com/johnlovesushi/JevOnTextWorld/issues/43#issuecomment-7214942871)

## 3. How the dense reward works

A sparse reward gives one point for winning and zero otherwise. If eight attempts all lose, they all get zero, even if one agent prepared most of the recipe and another wandered until timeout. Their group-relative reward advantages are all zero.

For dense shaping, let $\Phi_t$ be progress immediately before command $t$. It starts at zero. Every command earns half the change it causes in progress. The winning command earns one extra point:

$$r_t = 0.5(\Phi_{t+1}-\Phi_t) + \mathbf{1}[\text{command }t\text{ wins}].$$

We used two definitions of progress. Both are computed by the environment. The policy sees the game text and admissible commands; score and planner commands are withheld from its prompt.

| Signal | Definition | What one action can earn |
|---|---|---|
| Recipe score | Current game score divided by maximum game score | In a five-point recipe, a milestone that raises the score from 1 to 2 earns $0.5(2/5-1/5)=0.10$. Walking toward the kitchen or picking up a required knife can earn zero. |
| Planner | $1-L_t/L_0$, clipped to $[-1,1]$. $L_t$ is the length of TextWorld’s current plan to win. | If the initial plan has ten commands, shortening it from ten to nine earns +0.05. A detour from nine back to ten earns −0.05. The planner supplies privileged navigation feedback during training. |

**Why reward the change?** The outward step and the return step cancel. Summing all commands leaves just the terminal outcome and the final progress:

$$R = \mathbf{1}[\text{win}] + 0.5\,\Phi_{\mathrm{final}}.$$

A win reaches progress 1 and earns **1.5**. A timeout at progress 0.4 earns **0.2**. An irreversible loss freezes progress at the preceding state. This matters because TextWorld returns an empty plan after a loss; treating an empty plan as zero distance to victory would reward failure. Recipe score has a different limitation: once a milestone is credited, its point can persist even if the agent later puts the ingredient back. Both reward definitions can value a partially completed recipe, so we select models on actual wins.

**Why a separate turn-cost experiment?** A ten-turn win and a fifteen-turn win both earn 1.5 under ordinary shaping. For the proposed efficiency arm, each command costs $0.1/30$ on C3. A winner pays for the commands it used. On failure, the final action also charges the remaining turn budget, so every failure pays 0.1 in total. In a replay of C3 training game `cook_r1_t1_g6_0000.z8`, the ten-command solution earned **1.4667**; inserting five redundant cookbook examinations earned **1.4500**. This verifies the incentive on a real game. Its effect on a learned policy remains unmeasured.

## 4. Why credit assignment can change the result

Consider eight attempts at the same game. Attempt $i$ takes $T_i$ actions. Its action at turn $t$ earns reward $r_{i,t}$, with turns numbered from zero.

**Whole-episode credit (d1 and d3).** Sum the rewards over each attempt to obtain its total return $R_i$. Every action taken in attempt $i$ receives the same advantage:

$$
R_i=\sum_{u=0}^{T_i-1}r_{i,u}, \qquad
A^{\mathrm{episode}}_{i,t}=R_i-\frac{1}{8}\sum_{j=1}^{8}R_j,
\qquad 0\le t<T_i.
$$

**Reward-to-go credit (d0, d2 and d4).** At turn $t$, count the reward for the current action and all later actions. Call this remaining return $G_{i,t}$. Once attempt $i$ has ended, its remaining return is zero:

$$
G_{i,t}=
\begin{cases}
\displaystyle\sum_{u=t}^{T_i-1}r_{i,u}, & t<T_i,\\
0, & t\ge T_i.
\end{cases}
$$

The advantage compares the eight remaining returns at the **same turn**:

$$
A^{\mathrm{RTG}}_{i,t}=G_{i,t}-\frac{1}{8}\sum_{j=1}^{8}G_{j,t},
\qquad 0\le t<T_i.
$$

The denominator stays eight throughout the game. Finished attempts contribute zero to the group mean. Only actions actually taken receive a policy update. At turn zero, the two methods agree because $G_{i,0}=R_i$.

**Worked example.** Suppose all eight attempts lose. One earns a recipe reward of 0.20 on turn 2, then wanders. Every other reward is zero. With whole-episode credit, the group mean is $0.20/8=0.025$, so every action in that attempt receives $0.20-0.025=0.175$. With reward-to-go, its actions on turns 0, 1 and 2 also receive 0.175 because the reward is still ahead or occurs on the current action. From turn 3 onward, all eight remaining returns are zero, so each subsequent wandering action receives zero advantage.

## 5. Did dense reward supply information when the policy lost?

Job 8173472 sampled the reconstructed policy on **40 training games per difficulty × eight attempts**, or 960 episodes total. A group has *coverage* when at least two of its eight attempts receive different total returns. Steps per reward is the total number of commands divided by the number with a nonzero reward, including negative planner rewards.

| Difficulty | Wins / 320 | Groups with coverage / 40, sparse | Recipe score | Planner | Commands per nonzero reward, score / planner |
|---|---:|---:|---:|---:|---:|
| C2 · multiple ingredients, one room | 0 | 0 | 19 | 22 | 3.26 / 1.73 |
| C3 · one ingredient, six rooms | 51 | 15 | 26 | 31 | 9.07 / 1.24 |
| C4 · multiple ingredients, six or nine rooms | 0 | 0 | 19 | 27 | 26.87 / 1.14 |

C4 shows the clearest difference. Across 320 unsuccessful attempts, sparse reward distinguished **zero** groups. Planner shaping distinguished **27/40 (67.5%)** and produced a nonzero event roughly every 1.14 commands. That answers whether GRPO can receive a signal before the first win. The unstarted C4 training runs leave open whether it can turn that signal into wins.

## 6. Which policies won, and how many turns did they use?

**Validation.** All five arms started at 11/80 wins on the same 40 C3 validation games at sampling seeds 17 and 23. For a fair comparison across all arms, the table uses batches 10 through 140, the last common evaluation. The peak is the earliest batch attaining the highest win rate in that window; the curve mean averages all 14 evaluations.

| Arm | Peak batch through 140 | Peak wins / 80 | Commands per win at peak | Curve mean win rate |
|---|---:|---:|---:|---:|
| d0 · sparse, reward-to-go | 130 | 56 | 12.05 | 60.8% |
| d1 · score, whole episode | 140 | 59 | 12.51 | 59.4% |
| d2 · score, reward-to-go | 120 | 60 | 12.35 | 61.4% |
| d3 · planner, whole episode | 80 | 62 | 12.42 | **64.3%** |
| d4 · planner, reward-to-go | 90 | **64** | 13.13 | 62.8% |

Compared with d0 at its peak, d4 gained 12 wins and lost four on matched validation game/seed pairs. On the 52 pairs both solved, d4 used **20 more commands in total**, or **0.38 more per win**. Planner reward-to-go produced the highest peak, while planner whole-episode credit sustained the highest average across the common window.

**Held-out test.** For the two completed runs, we selected the earliest checkpoint with the highest validation win rate over all 180 batches, excluding batch zero. This selected d1 at batch 140 (59/80) and d2 at batch 160 (62/80). We then evaluated each once on 40 held-out games at sampling seeds 101, 102 and 103.

| Arm | Test wins / 120 | Win rate | Timeouts / 120 | Mean commands per win |
|---|---:|---:|---:|---:|
| d1 · score, whole episode | **97** | **80.8%** | 16 | 12.91 |
| d2 · score, reward-to-go | 88 | 73.3% | 22 | 12.66 |

The two averages cover different wins. Matching by game and sampling seed, **85 episodes were won by both**, 12 only by d1, three only by d2, and 20 by neither. On the 85 shared wins, **d2 took 12 more commands in total**, or 0.14 more per win. Thus d1 won nine more test episodes and solved the shared wins slightly faster. Its five-win gain over historical g2 fell one win short of the prespecified 98/120 threshold. With one training seed, a different historical initialization and no held-out results for d0, d3 or d4, this supports whole-episode credit for the tested recipe-score pair; it does not establish a general ranking of all five arms.

**Reproducibility.** The job ledger and CPU checks are in the [initial investigation](E0016-start.md). The [experiment design](../docs/E0016.md) defines the comparison and stop rules. With the local run artifacts available, `python scripts/E0016_results.py` reads the completed test summaries. The coverage counts come from `runs/E0016-coverage/C{2,3,4}.json`; the paired test counts come from matching the two `final_test/episodes.jsonl` files by game, environment seed and sampling seed. [Reward implementation](../jevtw/rewards.py) · [Results script](../scripts/E0016_results.py)
