# TextWorld data, difficulty levels, splits and seeds

The original games and SFT examples are available in the GitHub release. The data directory is excluded from Git and uses about 140–180 MB per difficulty after extraction. The release preserves the compiled games used in the experiments. [data-v1](https://github.com/johnlovesushi/JevOnTextWorld/releases/tag/data-v1)

```bash
mkdir -p data && cd data
gh release download data-v1 -R johnlovesushi/JevOnTextWorld
sha256sum -c SHA256SUMS
for archive in *.tar.gz; do tar -xzf "$archive"; done
cd ..
python scripts/data_fingerprint.py verify data/games_C3 docs/fingerprints/games_C3.jsonl
```

Each games_LEVEL.tar.gz contains train, valid and test directories with .z8, .json and .ni files, plus manifest.json. The SFT archive contains T0010/after/C1 through C4 training examples and statistics under data/sft. Its C1 file is byte-identical to the original C1 SFT data. SHA256SUMS covers the release archives.

## 1. Difficulty

All levels use TextWorld 1.7.0 cooking. Recipe is the number of ingredients. Take is the number to find, capped at recipe size. Go gives the number of rooms. Skills determine whether a recipe can require opening doors or containers, cooking and cutting. H is the experiment's action limit. Walkthrough length excludes the initial inventory command.

| Level | Recipe | Take | Rooms | Skills | Walkthrough length (mean train / valid / test) | H | First use |
|---|---|---|---|---|---|---:|---|
| C0 | 1 | 1 | 1 | cook, cut | 8 on every split | 30 | E0009 |
| C1 | 1 | 1 | 1 | open, cook, cut | 8–9 (8.5 / 8.6 / 8.5) | 30 | E0009 |
| C2 | 2 or 3 | all | 1 | open, cook, cut | 13–21 (17.3 / 17.4 / 16.6) | 38 | E0011 |
| C3 | 1 | 1 | 6 | open, cook, cut | 8–13 (10.1 / 10.1 / 9.9) | 30 | E0011 |
| C4 | 2 or 3 | all | 6 or 9 | open, cook, cut | 13–56 (22.9 / 23.1 / 23.8) | 102 | E0011 |
| L0 | 1 | 1 | 1 | none | 4 | 30 | E0003 |
| L1 | 1 | 1 | 1 | open, cut | 7–8 | 30 | E0003 |

C1 adds opening to C0. C2 increases ingredient count, C3 adds navigation, and C4 combines both changes. Earlier E0003–E0008 experiments used L0/L1. L0 recipes can mention cooking even though the ingredient starts cooked. Repeating the instruction burns it and loses the game. E0009 introduced C0/C1 to avoid this trap.

Recipe and room counts are sampled uniformly from the levels' allowed values. C2 has 86 / 19 / 22 two-ingredient games and 114 / 21 / 18 three-ingredient games across train / valid / test. C4 counts are as follows.

| Split | 2 ingredients, 6 rooms | 2 ingredients, 9 rooms | 3 ingredients, 6 rooms | 3 ingredients, 9 rooms |
|---|---:|---:|---:|---:|
| train | 45 | 41 | 69 | 45 |
| valid | 10 | 9 | 6 | 15 |
| test | 8 | 14 | 8 | 10 |

The original games passed scripts/check_games.py. Walkthroughs cover each recipe instruction and win in TextWorldEnv (E0009 section A and E0011 part A). E0001 alone used an older data/games set of 300 / 40 / 80 games, recipes and take counts 1–3, rooms 1/6/9 and all skills.

## 2. Generation and reproducibility

Each difficulty uses 200 train, 40 validation and 40 test games. To regenerate with seed zero and check each level, run the repository wrapper. With no arguments it also generates L0/L1.

```bash
bash scripts/make_levels.sh C0 C1 C2 C3 C4
```

The individual generation commands use the protocol split sizes shown below.

```bash
common=(--train 200 --valid 40 --test 40 --seed 0)
python scripts/make_games.py --out data/games_C0 "${common[@]}" --recipe 1 --take 1 --go 1 --skills cook cut
python scripts/make_games.py --out data/games_C1 "${common[@]}" --recipe 1 --take 1 --go 1 --skills open cook cut
python scripts/make_games.py --out data/games_C2 "${common[@]}" --recipe 2 3 --take 3 --go 1 --skills open cook cut
python scripts/make_games.py --out data/games_C3 "${common[@]}" --recipe 1 --take 1 --go 6 --skills open cook cut
python scripts/make_games.py --out data/games_C4 "${common[@]}" --recipe 2 3 --take 3 --go 6 9 --skills open cook cut
python scripts/make_games.py --out data/games_L0 "${common[@]}" --recipe 1 --take 1 --go 1 --skills
python scripts/make_games.py --out data/games_L1 "${common[@]}" --recipe 1 --take 1 --go 1 --skills open cut
```

The wrapper passes the recipe, take, room and skill choices above to scripts/make_games.py. For C2 and C4 it passes take 3 and the generator caps it at recipe size. A single random.Random(0) draws recipe, take, rooms, game seed and recipe seed in order across train, valid and test. The generator calls tw-make tw-cooking with the corresponding split. The three food pools are disjoint, and the 280 game UUIDs within each level are distinct. Filenames restart at 0000 in each split. Always identify a game by difficulty, split and filename.

C0, C1, C3, L0 and L1 share seed pairs because all parameter lists are singletons. Corresponding foods and recipes are closely related. C1 adds an opening step relative to C0 in 109/200 train, 24/40 validation and 20/40 test games. Cross-level samples on this part of the ladder are correlated. C2/C4 draws differ and overlap C0 in about ten games.

scripts/data_fingerprint.py writes or checks the split, filename, recipe, take, rooms, skills, seed pair, UUID, walkthrough and compiled-file SHA-256 against docs/fingerprints/games_LEVEL.jsonl. Regenerating the same C3 valid 0000 game preserved its UUID, objects, recipe and walkthrough. Python hash randomization can reorder sets in the metadata and binary. The verifier requires complete membership and matching UUIDs and walkthroughs. It reports the separate number of byte-identical binaries. The release should match all 280 binary hashes per level.

## 3. Split usage

| Split | Purpose | Sampling |
|---|---|---|
| Train, 200 | GRPO samples games with replacement. SFT uses expert walkthroughs. | Training seeds 17, 23 and 29, with some single-seed runs from E0012. |
| Valid, 40 | Training evaluation, model selection, tuning, pilots and cross-difficulty evaluation | Seeds 17 and 23, giving 80 episodes. E0003a/b used 17/23/29 and E0001 used 17. |
| Test, 40 | Final evaluation with scripts/final_eval.py after checkpoint selection | Seeds 101, 102 and 103, giving 120 episodes. |

TextWorld resets use environment seed zero. Each game has a deterministic initial state. Evaluation runs one episode per game and policy sampling seed. GRPO's seeded RNG samples four games by default and draws eight rollout seeds per game (16 in the E0014 draft). Torch also receives the training seed. The independent validation RNG can use the same numeric seeds. Use scripts/aggregate_final.py to combine training seeds. For OOD evaluation use the other difficulty's validation set, sampling seeds 17 and 23 and its own H (38 for C2 and 102 for C4).

## 4. SFT examples

scripts/build_sft_data.py records a state and the correct command at each train walkthrough step. Since T0010 it skips redundant opening commands. The --keep-redundant-open flag restores the earlier behavior.

```bash
python scripts/build_sft_data.py --games data/games_C3/train --out data/sft/T0010/after/C3_train.jsonl
```

| File under data/sft | Games | States | Redundant opens skipped | Use |
|---|---:|---:|---:|---|
| C1_train.jsonl (earlier version) | 200 | 1709 | — | E0010b |
| T0010/after/C1_train.jsonl | 200 | 1709 | 0 | E0013b, identical to earlier C1 |
| T0010/after/C2_train.jsonl | 200 | 3354 | 111 | — |
| T0010/after/C3_train.jsonl | 200 | 2024 | 0 | E0013a/b |
| T0010/after/C4_train.jsonl | 200 | 4315 | 274 | — |

Evaluate each SFT epoch on validation at seeds 17/23 and select there. Hashes are recorded in docs/fingerprints/sft_sha256.txt.

## 5. Experiment inventory

The entries below come from the reported run arguments. Validation and final test use the standard seed sets unless specified.

| Experiment | Initialization and training | Evaluation |
|---|---|---|
| E0001a/b | Qwen3-1.7B, games/train, two smoke batches, seed 17 | First ten games/valid, seed 17 |
| E0003a/b | Qwen base, evaluation only | L0/L1 valid, seeds 17/23/29 |
| E0003c/d | Qwen base, L0 train, 100 batches, seed 17 | L0 valid |
| E0004a–h | Qwen base, evaluation only | L1 valid |
| E0005a–f / g | Qwen base, evaluation only | L0 / L1 valid respectively |
| E0005h–k | Qwen base, L0 train, 40 batches, seed 17 | L0 valid |
| E0006/E0007 | Qwen base, diagnostics | L0/L1 valid |
| E0008a–e | Qwen base, L0 train, 40 batches, seed 17 | L0 valid |
| E0009a–d / e–h | Qwen base, evaluation only | C0 / C1 valid respectively |
| E0010a | Qwen base, baseline | C1 test |
| E0010b | Qwen base, C1 SFT, five epochs, seeds 17/23/29 | C1 valid and test |
| E0010c/d/e | C1 train, 60 batches, seeds 17/23/29 | C1 valid and test |
| E0011 | Base, E0010b-s17 epoch01, E0010c-s17 batch0020 and E0010e-s17 batch0010, evaluation only | C2/C3/C4 valid |
| E0012a–e | E0010b-s17 epoch01, C3 train, 60 batches, seeds 17/23/29. Arms d/e included s17r/s29r reruns. | C3 valid and test, C2/C4 valid |
| E0013a | Qwen base, C3 SFT, seeds 17/23/29 | C3 valid and test, C2/C4 valid |
| E0013b | Qwen base, C1+C3 SFT, seeds 17/23/29 | C3 valid and test, C2/C4 valid |
| E0013c | E0013a-s17 epoch02, C3 train, 60 batches, seed 17 | C3 valid and test, C2/C4 valid |
| E0013r | E0010b-s17 reference, evaluation only | C3 test, C2/C4 valid |
| E0014 draft | E0012 A setup, separate C2/C3/C4 train runs, G=16, 120 batches, seed 17 | In-domain and both other validation sets |
| E0015 configurations | g0–g6 on each of C2/C3/C4 | See issue #43 for run status |

## 6. Verification

```bash
python scripts/data_fingerprint.py verify data/games_C3 docs/fingerprints/games_C3.jsonl
(cd data/sft && sha256sum -c ../../docs/fingerprints/sft_sha256.txt)
```

For the complete SFT hash check, the earlier C1_train.jsonl path must also exist. It can be populated from the identical T0010 C1 file. A missing or extra game, or a different UUID or walkthrough, invalidates comparisons with the original dataset.
