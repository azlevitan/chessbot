# Roadmap

The priority is **playing strength per hour while keeping the laptop
available**. [Check the Mac run first](docs/HANDOFF.md). Gen 6 B is the saved champion.
The eight-hour [M1 target](#m1-milestones) remains a separate benchmark.

## Generation 6 experiment

**Complete.** [Gen 6 results](docs/TRAINING_RESULTS.md#generation-6-budget-comparison)
and [runbook](docs/GEN6.md) document the comparison from Gen 5 D.

- [x] Freeze the three recipes and train A, B and C independently on the
  same sources for 4,000, 8,000 and 12,000 updates respectively.
- [x] Screen B against A and select B. C finished training but has no
  published ONNX model or recorded screen against A.
- [x] Promote B at the 200-game cap with 55.75% against D. The estimated
  +40.13 Elo interval includes zero. The match leaves the relative strength
  of the three training budgets unresolved.

Optional follow-up includes reviewing C's parity report, preserving the B–A
score and recording end-to-end wall time and GPU-hours from private logs.
Keep any additional screens separate from the completed ladder decision.

## Generation 7 proposal

Compare a fresh 6 × 64 control with an 8 × 64 challenger. Use B's 8,000
updates as a provisional budget. Hold the training data, split, sampling,
Q weight and optimizer schedule fixed. Specify how both models will be
initialized before training. Evaluate at equal simulations and equal time,
and report GPU throughput, Mac memory use and value calibration alongside
playing strength. Keep Gen 6 B as the incumbent.

## Learning-process experiments

**Available for matched experiments.** These come from
Sutton & Barto's *Reinforcement Learning: An Introduction*. Each is off by
default and changes nothing in existing runs. [Design and rationale](docs/RL_IMPROVEMENTS_PLAN.md) ·
[Settings](SPEC.md#optional-learning-settings)

Start with a matched comparison from the Gen 6 B checkpoint. Keep the
depth experiment separate. The [trial recipes](docs/trial_recipes.json)
use six blocks, 8,000 updates, Q weight 0.10 and the expanded Elite pool.
Check that the saved run uses batch 512 and B's optimizer schedule. Freeze
a single complete self-play import and train a fresh control A alongside E.
Only E changes the value target, using λ = 0.97.

```bash
"$PY" pipeline/experiment.py plan --run "$RUN" --work "$WORK" --pool "$POOL" --recipes docs/trial_recipes.json
"$PY" pipeline/experiment.py train --run "$RUN" --work "$WORK" --candidates A E
"$PY" pipeline/experiment.py race --run "$RUN" --work "$WORK" --control A --candidates E
```

Compare the change in held-out self-play Brier score from step zero
(lower is better). Check human Brier, policy KL, drift alarms and elapsed
time including preprocessing. Training losses use different targets.
New named trials record both holdouts throughout training. Use the
[Phase 9 runbook](docs/PHASE9.md) to replicate A, E, H and their combined
trial I across independent training seeds with the same seed within each pair.
Track both equal-update and equal-time results. Run F, G and H individually against A on the same
frozen data. G needs replay from multiple generations.

Use the benchmark race to screen. Confirm any apparent gain against
the matched control on unused openings with colors reversed per pair.
Choose the match budget and minimum useful gain before playing. Report
the paired score interval and treat an interval spanning both a gain
and a loss as inconclusive. Keep the promotion match against Gen 6 B
independent of this comparison.

- [ ] **λ-return value targets (E).** Self-play chunks now list
  `game_samples`, and older chunks are segmented from their start positions.
  λ = 0.97 gives a mean outcome weight of about 0.29 at `q_ratio` 0.1.
  The trainer refuses runs below 0.1. Compare self-play holdout Brier as
  well as play.
- [ ] **Down-weight human outcomes (F).** Human moves still teach the policy
  at full weight.
- [ ] **Recency-weighted replay (G).** Most relevant once 8k–12k updates reuse
  the same replay.
- [ ] **Prioritized replay (H).** Costs one forward pass over the replay rows
  before training. Compare at equal elapsed time as well as equal updates.
- [ ] **Exploring starts.** A self-play setting, not a training recipe. Set
  `selfplay.opening_book` to `engine/data/selfplay_openings.txt` (1,117 lines
  disjoint from the three evaluation books) with `opening_fraction` 0.15–0.2 for one
  generation, then compare against a generation without it. Test it before
  changing the 30 sampling plies.
- [x] **Racing for selection.** `experiment.py race` replaces fixed 40-game
  screens. List cheaper candidates first: unclear races keep the control or
  the earliest survivor.
- [x] **Drift alarm.** Every `train.json` has `value_drift`, and `experiment.py`
  warns on alarms.

## Generation 5 experiments

[Results and history](docs/TRAINING_RESULTS.md) · [Original runbook](docs/GEN5.md)

### Expand the human training pool

- [x] Add 11,805,673 training positions from four monthly Lichess Elite
  archives to the original 4,194,402. Preserve the original validation set,
  deduplicate whole games and reserve 1,000 additional games for final audits.
  Keep source details, filters, counts and checksums in the external manifest.
- [ ] Verify licence terms before redistribution. The existing expansion
  uses Elite games. For future curation aim for 50% strong rapid/classical,
  25% licensed master tournament, 15% high-rated blitz and 10% selected
  endgames. Assign each game to one group and measure actual position mix
  and opening repetition.
- [ ] Compare a 4.2M subset matched to the expanded pool's composition with
  the full 16M to separate size from game selection. At 492 bytes per row
  the full training data takes 7.87 GB before PGNs and metadata. Only try
  32–64M after measuring benefit and free space. The loop's 20 GB budget
  excludes the external pool and trials.

### Compare four candidates

All four trained from Gen 4 with the same 4,000 × 512 schedule, seed 4,
50/50 sampling, replay sequence and held-out chunk. The last Gen 5
self-play chunk was reserved for validation. Networks used 64 channels.

| Trial | Blocks | Human pool | Q weight | Question and outcome |
| --- | ---: | ---: | ---: | --- |
| A | 6 | 4.2M | 0.30 | Original control, eligible |
| B | 6 | 4.2M | 0.10 | Lower search weight, diagnostic only after a synthetic parity failure |
| C | 8 | 4.2M | 0.10 | Two extra identity-initialized blocks, inconclusive gain at higher cost |
| D | 6 | 16M | 0.10 | Expanded human pool, eligible and selected |

### Select a challenger

- [x] Screen B–A, C–B and D–B on 40 games each using the benchmark book.
  D scored 65% against B and had the lowest human validation loss. The
  opt-in diagnostic did not authorize B for promotion.
- [x] Run D against Gen 4 on Kaggle and validate the returned games in
  preview. D scored 73.125% in 80 games with LLR +3.812.
- [x] [Confirm import and publication](docs/HANDOFF.md) on the Mac.
- [ ] Measure training overlap across generations (G1–3 reused seed 0),
  compare depth at equal wall time and repeat close screens with fresh seeds.
  Check whether reducing Q weighting improves outcome calibration. At Q = 0
  the [loss](training/losses.py) assigns the search component to a draw,
  though balanced winning and losing chances can also yield a zero value.
  Keep these questions separate from the Gen 6 training-budget comparison.

## Longer-term training plan

Once the two-source baseline is stable, test **35% human play, 50% self-play
and 15% engine analysis** by sampled position against the 50/50 baseline.
Keep the total training budget fixed for the first comparison.

- [ ] Use Stockfish to analyse selected training positions where Chessbot
  disagrees with strong players, search changes the evaluation sharply, or
  endgame technique looks weak. Keep evaluation games and test sets out of
  training. Save the engine version, settings, search budget and scores.
- [ ] Add a third source for engine-labelled positions. Use Stockfish's
  top alternatives to teach a probability distribution over legal moves.
  Test value targets separately. Compare with learning from the played move
  and game result on the same positions, including the cost of analysis.
- [ ] Reduce human supervision as the engine improves only when repeated
  matches support the change. Keep the strongest verified mixture as the
  control for the next experiment.

### Further self-play experiments

- [ ] Run the [depth comparison](#generation-7-proposal). Retain the smaller
  model if added depth costs more search than it gains.
- [ ] Refill finished game slots promptly on GPU workers. Measure real
  positions per batch and games per hour while preserving game seeds, output
  order and resumable chunks.
- [ ] Test one exploration change at a time. Compare 30 vs 40 plies of
  move sampling, then try 80% standard starts, 15% balanced opening lines
  and 5% selected middlegames or endgames. Keep match openings separate.
  The balanced-opening part is available as `selfplay.opening_book`
  ([above](#learning-process-experiments)). Middlegame and endgame starts
  still need a position source.
- [ ] Compare 400 simulations on every move with 400 on a quarter of moves
  and 100 on the rest. Train the policy on full searches and retain outcome
  supervision for all positions. Compare strength at equal elapsed time.
- [ ] If evaluation limits throughput, distribute colour-swapped opening
  pairs and process completed blocks in order so stopping decisions stay
  reproducible. The Gen 5 Kaggle run used one worker for the whole match.

## M1 milestones

### Generation 0

The M1 results reported on November 8, 2026 met the supervised bootstrap
targets. Training ran for 30,000 steps on about 4.2 million source positions.

| Metric | Target | Reported |
| --- | ---: | ---: |
| Held-out policy top-1 accuracy | ≥ 35% | 41.43% |
| Held-out WDL loss | ≤ 1.0 | 0.8882 |
| Score vs. random | ≥ 0.95 | 1.0 |
| Score vs. material | ≥ 0.70 | 1.0 |
| Peak RSS | ≤ 2.5 GB | 1.31 GB in training |

Each baseline match used 20 games and 200 simulations per move. The model and
original match files are on the Mac used for the run. The results record gives
the full metrics and provenance. [Generation 0 results](training/GENERATION_0_RESULTS.json) · [Export recovery and archiving](training/EXPORT_RECOVERY.md)

### First overnight generation

- [ ] Finish one generation on the 8 GB M1 with self-play, training, and
  matches taking at most eight hours combined and peak RSS at most 3.5 GB
  per stage.
- [ ] Interrupt self-play with Ctrl-C, then restart the loop and confirm that
  it reuses the completed chunks.
- [x] Record self-play and match durations in `report.tsv` and capture peak
  stage RSS. The reported local Generation 3 took 8 h 22 min across self-play,
  training and matches, with peak stage RSS of 1.25 GB. For imported games,
  [measure worker wall time separately](docs/DISTRIBUTED_SELFPLAY.md#4-validate-and-import-on-the-mac).

Run from an existing M1 bootstrap directory using the release binary.

```bash
python pipeline/loop.py --run data_store/runs/main \
  --engine engine/target/release/engine --generations 1
```

### Strength across generations

- [x] Promote at least three generations after Generation 0. The reported
  ladder rose through G1, G2 and G4 to +74.84 Elo, then through G5 and G6 to +288.86 Elo.
- [ ] Run a direct 200-game `pipeline/evaluate.py` match of the latest champion
  against Generation 0. The lower end of its 95% Elo interval should exceed zero.
- [ ] Calibrate the latest champion against Stockfish and complete a 20-game
  `cutechess-cli` match at Stockfish `UCI_Elo 1320` without illegal moves or time
  forfeits.

## Phase 10. Play strength and UCI

- [ ] Allocate move time from the remaining clock, increment, moves to go,
  and move overhead. Preserve the explicit `movetime` limit.
- [ ] Run search asynchronously with `go infinite`, `stop`, `isready` during
  search, and periodic `info` output. Keep bounded node searches working.
- [ ] Add UCI options for model path, threads, batch size, and move overhead.
  Use position history for repetition detection and carry a matching subtree
  across moves. Keep the current evaluator if a model reload fails.
- [ ] Exercise clocks in a referee-run UCI game, including move legality and
  stop latency. Run the two-engine `cutechess-cli` check when available.
- [ ] Add optional Stockfish calibration at several fixed strength levels.
  Use 1320, 1600, and 1900 for the initial comparison. Fit a single Elo
  estimate and 95% interval and write `calibration.json`.
  [Planned UCI contract](SPEC.md#11-planned-uci-extensions-phase-10)

## M1 inference benchmark

The benchmark results reported on November 6, 2026 used a MacBook Pro
(`MacBookPro17,1`, Apple M1, 8 GB RAM, macOS 15.4 build 24E248), commit
`f1fd64411b956836331de0bfc5cc92150072a9ac`, and the SE-ResNet-6x64 model
`benchmark.onnx` (SHA-256
`21765965c84d1368bb5131714fecb557384f47de143a367ba36235439908ff73`). Each
run searched six positions at 800 simulations per position with one inference
thread. Timing excludes model loading and includes the first inference call.

| Requested provider | Batch | Simulations | Evaluations | Seconds | Sims/s | Evals/s | Avg. batch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cpu | 1 | 4800 | 4691 | 13.852 | 346.5 | 338.7 | 1.000 |
| cpu | 8 | 4800 | 4691 | 75.067 | 63.9 | 62.5 | 7.741 |
| cpu | 32 | 4800 | 4693 | 27.651 | 173.6 | 169.7 | 29.892 |
| coreml | 1 | 4800 | 4691 | 12.883 | 372.6 | 364.1 | 1.000 |
| coreml | 8 | 4800 | 4691 | 74.550 | 64.4 | 62.9 | 7.741 |
| coreml | 32 | 4800 | 4693 | 27.260 | 176.1 | 172.2 | 29.892 |

Batch 1 was fastest in this single-tree test. The M1 preset requests CoreML
for self-play and uses one pending leaf per tree. The benchmark ran each
configuration once. The provider column reports the request, and ONNX Runtime
can fall back to CPU. CoreML graph-cache conditions were unrecorded.
[M1 preset](pipeline/configs/m1_overnight.json)

To repeat the comparison, build the release engine and set `bench_model` to the
model path.

```bash
shasum -a 256 "$bench_model"
for provider in cpu coreml; do
  for batch in 1 8 32; do
    engine/target/release/engine bench --model "$bench_model" \
      --sims 800 --positions 6 --batch "$batch" --ep "$provider" --threads 1
  done
done
```

## Completed work

| Phases | Result | Verification |
| --- | --- | --- |
| 1–2 | Legal moves, canonical encoding, and the Rust-to-Python binary format | Start-position perft, move-index round trips, and the independent `python-chess` contract test |
| 3–5 | PyTorch model, ONNX inference, MCTS, basic UCI, PGN conversion, and self-play | Synthetic overfit and export parity, UCI mate positions, and PGN contract tests |
| 6 | Chunked datasets, streaming trainer, and resumable Generation 0 bootstrap | Chunk, trainer, bootstrap, and export-recovery tests. fixed physical batches are supported |
| 7 | Repetition-aware search, batched leaves, subtree reuse, parallel self-play, and resignation auditing | Search visit accounting, deterministic uniform self-play, and the throughput benchmark |
| 8 | Color-swapped matches, random and material baselines, and promotion statistics | Match CLI, Elo, and block-wise evaluation tests |
| 9 | Replay windows, resumable stages, run locking, pruning, and reporting | Small CPU generations, crash and resume, and report tests |

### Changes after Phase 9

| Commit | Change |
| --- | --- |
| `cc7dd01`, `d73b324` | Fixed physical inference batches and stabilized M1 ONNX comparison |
| `a4fb0a5`, `73e3767` | Phase 2b paired opening schedule, 200-game cap and exact-tie handling |
| `c404bbd` | Colab and Kaggle CUDA self-play with resumable, verified chunks |
| `863334f`, `a19b4a0` | Elite importer, Gen 5 trials and legacy zero-move game handling |
| `e92bd70`, `a9ea98d` | Pending training recovery and isolated diagnostic screening |
| `aa244e9` | Gen 6 budget comparison and resumable GPU promotion |

The [README](README.md#verification) lists the current verification commands.
