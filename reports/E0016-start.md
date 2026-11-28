# E0016 · Initial reward investigation

## Data and empirical reward checks

Downloaded the five cooking levels from data-v1. Every archive passed its release SHA-256. All 1,400 compiled games matched their repository UUID, walkthrough and binary SHA-256. Each level has 200 training, 40 validation and 40 test games. The dataset uses 1,000 distinct training entries across the five levels. Related levels share generator seeds.

The CPU probe used the first eight lexically sorted **training** games per level. It followed the admissible walkthrough, skipped inventory and redundant opens, and replayed the same commands with tracking disabled and enabled in alternating order. Each entry under a reward is total commands divided by nonzero reward events. Each terminal win counts as one event even if the final potential also changes. All 40 wins reached score and planner potential 1.0. Run `python scripts/E0016_walkthroughs.py` to repeat.

| Level | Commands | Sparse | Score | Planner | Mean step ms, tracking off / on |
|---|---:|---:|---:|---:|---:|
| C0 | 64 | 8.00 | 1.60 | 1.33 | 7.84 / 8.87 |
| C1 | 67 | 8.38 | 1.68 | 1.31 | 6.45 / 7.52 |
| C2 | 110 | 13.75 | 1.72 | 1.17 | 8.93 / 11.19 |
| C3 | 80 | 10.00 | 2.00 | 1.25 | 8.44 / 11.72 |
| C4 | 122 | 15.25 | 1.91 | 1.15 | 9.11 / 10.83 |

The planner gives the most frequent signal on these successful walkthroughs. Sorting places two-ingredient games first on C2 and two-ingredient, six-room games first on C4. This sample contains no model decisions and cannot estimate policy success, all-loss group coverage or training speedup.

## Can the reward distinguish failures?

A second CPU probe sampled eight training games per difficulty without replacement (seed 17), then played eight episodes per game by sampling uniformly from the policy-visible legal commands. It used the training horizons. All **192 episodes lost**. Sparse return was identical within every group. Both dense returns distinguished trajectories in **24 of 24 groups**, including on the single-room C2 games. Under plan shaping a navigation step can incur a negative reward. Reward frequency counts both signs.

| Difficulty | Games with unequal returns, sparse / score / plan | Steps per score reward | Steps per planner reward | Timeout rate |
|---|---|---:|---:|---:|
| C2 | 0 / 8 / 8, out of 8 | 14.81 | 3.22 | 28.1% |
| C3 | 0 / 8 / 8, out of 8 | 41.86 | 1.62 | 81.3% |
| C4 | 0 / 8 / 8, out of 8 | 34.23 | 1.46 | 26.6% |

Run `python scripts/E0016_random_probe.py` to reproduce. The high C3 timeout fraction and the sharp difference in event spacing support testing planner credit for navigation. This probe establishes signal availability for a uniform policy. The separate GPU coverage stage measures it for the reconstructed C1-SFT policy.

## Reward for efficient wins

The additional C3 arm uses d4 with a turn charge of 0.1/H and charges unsuccessful trajectories the balance of their horizon. On C3 train game cook_r1_t1_g6_0000.z8, the recorded ten-command solution earned 1.4667. Repeating the admissible cookbook examination five times and completing the same recipe earned 1.4500. Both won with identical final progress. At the same failure progress, immediate failure and timeout have equal total cost. Compare this arm with d4 on win rate and winning turns. The four original dense arms retain zero turn cost.

## Baseline and provenance

The published sparse g2 results are 0/120 on C2 (batch 170), 92/120 on C3 (batch 120) and 0/120 on C4 (batch 30, early stop). C3's best validation win rate was 0.725. The H30 test threshold is therefore 98/120 on C3. H31 requires 6/120 on C2 or C4. C3 H34 requires validation win rate at least 0.725 by batch 60. Historical action logs are unavailable for replay, so we cannot recover g2 timeout rate, winning turns or terminal progress distributions from these counts. [Published test table](https://github.com/johnlovesushi/JevOnTextWorld/issues/43#issuecomment-7214942871) · [Checkpoint selection and validation results](https://github.com/johnlovesushi/JevOnTextWorld/issues/43#issuecomment-7212688399)

The original E0010b weights and E0013/E0015 per-episode traces were unavailable. Reconstruct epoch01 from the pinned Qwen3-1.7B revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e and the byte-identical C1 SFT file (1,709 examples, SHA-256 b73df4096cfe0552dfd8e1baf7af4a28bbf402fbcc6e30e50bbb9187ff72e76f). One epoch at warmup fraction 0.5 gives the original 27 warmup updates in the first 54 steps. The reproduction uses Python 3.11.15, torch 2.12.1+cu130 and transformers 5.13.0. The original used 3.12.4, 2.14.1 and 5.22.2. Within-study arm comparisons share the reproduction. A difference from historical g2 can also reflect initialization or runtime.

### Reconstructed starting policy

Job 8173405 completed in 6 min 51 s. On the 40 C1 validation games at seeds 17/23 it won **71/80 (88.75%)**, averaged **8.62 commands per win**, and had zero timeouts. The historical epoch01 won **80/80** on the same protocol. This 11.25-point initialization difference makes the historical g2 comparison descriptive. The cleanest tests of progress shaping are d2/d4 against d0 on C3, which share the same initialization and reward-to-go credit. [Historical E0010b seed-17 report](E0010/E0010b-s17.md)

## Slurm submission, November 28

| Job | Work |
|---|---|
| 8173405 | Reconstruct C1-SFT and validate on C1 |
| 8173472 | Measure coverage on 40 training games × 8 policy samples on each of C2, C3 and C4 |
| 8173583, 8173585, 8173586, 8173587, 8173588 | C3 d0, d1, d2, d3 and d4 respectively. The last allocation then runs the C3 turn-cost arm. |
| 8173589 | C2 d1–d4 sequentially |
| 8173590, 8173591 | C4 d1/d2 and d3/d4 respectively |

All ten allocations request one L40S each. Coverage depends on successful SFT. C3 training depends on successful coverage. The C2/C4 jobs depend on the C3 jobs. Each training arm selects its checkpoint on validation and writes a final held-out evaluation at seeds 101, 102 and 103. The baseline will be reused. No E0016 trained-policy performance is reported at submission.

## Implementation checks

The before/after sparse-update snapshots matched byte for byte in the same runtime (SHA-256 dcf42e0937bbb0ffef271f1097f94e83da5621031bda7f9e27d17b5c5a1951c4). CPU tests checked action availability, identical policy-visible observations, frozen loss potential, return decomposition, the padded group baseline and Monte Carlo gradient agreement on KeyChest. Each d1–d4 configuration completed one training batch and validation through the smoke entry point. Raw tracking data stays out of SFT records and policy prompts.

A two-process CPU smoke of d4 matched the single-process run on wins, both progress measures, decisions and active groups. Both optimization-pass losses agreed to within 1e−6. The initial full-suite run found two regressions in observation handling. Both passed after preserving the legacy text-only observation path and the public SFT record schema.

Run `python scripts/E0016_results.py` to summarize finished arms. For the turn-cost comparison it counts gained and lost wins on the same game and sampling seed, then compares command counts on episodes both models win. This distinguishes faster solutions from changes in the mix of solved games.

## First GPU coverage result

On C2 the reconstructed starting policy won **0/320** across 40 training games × eight samples. Sparse return distinguished **0/40** groups. Score shaping distinguished **19/40 (47.5%)** and planner shaping **22/40 (55.0%)**. Score produced one nonzero event every 3.26 commands and planner shaping every 1.73. Mean terminal progress on losses was 0.276 for score and 0.304 for plan. All 320 episodes ended before timeout, averaging 8.325 commands. The last command was cook in 254 episodes, slice in 36, dice in 15, eat in 13 and chop in two. On C2, simply encouraging earlier termination would reward an existing failure pattern. The turn-cost arm therefore charges the full horizon on every loss.

The final CPU regression run completed with **270 passed and two skipped**. Results for the remaining GPU pilot levels and trained arms go under the run directories listed above.
