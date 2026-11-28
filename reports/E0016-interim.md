# E0016 interim results · November 28, 2026, 13:50 ET

Planner shaping produced the highest C3 validation win rate. With reward-to-go, it won 64/80 episodes at batch 90, up from 56/80 for the best sparse reward-to-go checkpoint. Across the 52 game/seed pairs both checkpoints won, the planner model used 20 more commands in total (+0.38 per win). The observed gain is in solving more episodes. Faster wins remain unproven.

## C3 validation

All arms started at 11/80 wins and used the same 40 games and two sampling seeds. The table uses the earliest highest-win checkpoint through batch 140, the last evaluation shared by all five arms. The curve mean weights the 14 post-training validation points equally. These single-seed checkpoint comparisons are exploratory.

| Reward and credit | Best batch | Wins / 80 | Mean turns per win | Mean win rate across curve |
|---|---:|---:|---:|---:|
| d0 · sparse, reward-to-go | 130 | 56 | 12.05 | 60.8% |
| d1 · score, episode | 140 | 59 | 12.51 | 59.4% |
| d2 · score, reward-to-go | 120 | 60 | 12.35 | 61.4% |
| d3 · planner, episode | 80 | 62 | 12.42 | 64.3% |
| d4 · planner, reward-to-go | 90 | 64 | 13.13 | 62.8% |

Planner episode credit led on average across training. Reward-to-go improved the curve mean for score shaping and reduced it for planner shaping. The historical g2 control used a different starting checkpoint. The within-run d0 comparison above shares the reconstructed initialization.

## Coverage and run status

The completed coverage pilot sampled 40 training games × eight rollouts per difficulty from the starting policy. On C2 and C4 it won 0/320 each. Sparse returns tied within all 40 groups on both levels. Score returns distinguished 19/40 groups on each, and planner returns distinguished 22/40 on C2 and 27/40 on C4. On C3 it won 51/320, with unequal returns in 15/40 sparse, 26/40 score and 31/40 planner groups. Dense shaping supplies a learning signal even on difficulties with zero wins.

The sparse arm d0 and both planner arms d3/d4 triggered the specified KL stop at batch 143. Slurm recorded failures, which prevented their final evaluations, the C3 turn-cost arm bundled after d4, and the dependent C2/C4 training jobs from starting. The score arms d1/d2 were still running and both won 60 or fewer of 80 validation episodes at batch 150 (59 and 60 respectively). Held-out test results and a direct turn-cost comparison remain pending.

Sources are the Slurm accounting records and job logs, training metrics, validation forecast records paired by game and seed, and coverage summaries in the local runs directory. The protocol and original checkpoint provenance are recorded in the [design](../docs/E0016.md) and [initial investigation](E0016-start.md).
