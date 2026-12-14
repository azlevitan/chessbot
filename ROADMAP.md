# Roadmap

The next priority is to improve **playing strength per hour**. Use
[distributed self-play](docs/DISTRIBUTED_SELFPLAY.md) to generate games once,
then compare candidates trained from the same checkpoint. The
[longer-term plan](#longer-term-training-plan) adds targeted Stockfish
analysis to human games and self-play. The eight-hour
[M1 milestone](#m1-milestones) remains a local benchmark. Work on
[UCI time controls](#phase-10-play-strength-and-uci) can proceed independently.

## Generation 5 experiments

Use the [Generation 5 runbook](docs/GEN5.md) to preview monthly Elite ZIPs,
build a separate pool, and train four candidates from the same incumbent.
The comparison is opt-in. After collecting all distributed chunks, run
`experiment.py plan` before starting the normal loop. Select one challenger
for the official promotion match.

### Expand the human training pool

- [ ] Expand the [original 4,194,402 records](training/GENERATION_0_RESULTS.json)
  to **16 million human training positions** in total. Convert additional
  games separately and preserve the original pool and `supervised_val/`.
  Record source, licence, date range, filters, game counts, position counts and
  checksums in a manifest.
- [ ] Use [Lichess games](https://database.lichess.org/) with both players
  rated 2200+ and licensed master collections. Prefer slower games with
  increment. Exclude variants, bullet, aborted games and clear disconnects.
  Deduplicate whole games against the original pool and holdouts before
  conversion. Reserve an independent test set for occasional final checks.
- [ ] Aim for 50% strong rapid/classical games, 25% master tournament
  games, 15% high-rated blitz and 10% games selected for endgame coverage.
  Count each game in one group and measure the resulting position mix and
  opening repetition. Adjust these targets to the available games.
- [ ] Check disk space and training throughput on the 8 GB M1. At 492 bytes
  per record, 16 million positions take 7.87 GB before PGNs, checkpoints and
  replay. Consider 32–64 million only if the larger pool improves playing
  strength and storage allows it. The default run budget is 20 GB.

### Compare four candidates

Generate 1,200 self-play games at 400 simulations per move. Reserve whole
games for validation and freeze the remaining replay window for all four
candidates. Use `--supervised-weight 0.5` at collection for **50% human and
50% self-play by sampled position**. The Generation 4 override expires and the
[default schedule](pipeline/configs/m1_overnight.json) reaches zero human
weight in Generation 5.

| Candidate | Blocks × channels | Human pool | `q_ratio` | Comparison |
| --- | ---: | ---: | ---: | --- |
| A | 6 × 64 | 4.2M | 0.30 | Current training settings at 50/50 |
| B | 6 × 64 | 4.2M | 0.10 | A vs B tests how much weight to give search values |
| C | 8 × 64 | 4.2M | 0.10 | B vs C tests added depth |
| D | 6 × 64 | 16M | 0.10 | B vs D tests the expanded human pool |

- [x] Share a reproducible generation seed across candidates and retries.
  Keep the self-play sequence fixed as the human pool changes. Log distinct
  records sampled per source in each trial.
- [ ] Measure overlap with earlier generations. Generations 1–3 reused seed 0.
- [ ] Use the same learning-rate schedule and 4,000 updates of 512 positions.
  This draws about 1.024 million human samples per candidate. If D looks
  promising, test longer training separately and compare against a 4.2M
  subset matched to the new pool's composition to isolate the effect of size.
- [ ] For B, test whether reducing the search contribution improves win/draw/loss
  calibration. The [current loss](training/losses.py) assigns all the search
  component to a draw at Q = 0. An even score can also reflect equal chances
  of winning and losing.
- [x] For C, save the architecture in the checkpoint and initialize two extra
  residual blocks as identity mappings. Verify both output heads against the
  incumbent before training.
- [ ] Check ONNX parity and throughput on the target devices.

### Select a challenger

1. Compare policy accuracy and win/draw/loss calibration on held-out human
   games and whole self-play games excluded from training. Record throughput,
   memory and [training diagnostics](docs/RUN_ANALYSIS.md).
2. Play both colours from the same [benchmark openings](engine/data/benchmark.txt).
   Compare at equal simulations and run a separate equal-time comparison for
   different network sizes. Report Elo estimates and 95% intervals. Repeat
   close comparisons with fresh training seeds before drawing conclusions.
3. Send one challenger to the [paired promotion match](docs/EVALUATION.md)
   against the incumbent on separate openings. Keep 200 simulations per move,
   40-game blocks and the 200-game cap. Only this match can update the ladder.
4. Track strength against a fixed reference over successive generations.
   Include self-play, data preparation, training, export and evaluation in
   elapsed time. Count overlapping worker time once and report GPU-hours separately.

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

- [ ] Refill finished game slots promptly on GPU workers. Measure real
  positions per batch and games per hour while preserving game seeds, output
  order and resumable chunks.
- [ ] Test one exploration change at a time. Compare 30 vs 40 plies of
  move sampling, then try 80% standard starts, 15% balanced opening lines
  and 5% selected middlegames or endgames. Keep match openings separate.
- [ ] Compare 400 simulations on every move with 400 on a quarter of moves
  and 100 on the rest. Train the policy on full searches and retain outcome
  supervision for all positions. Compare strength at equal elapsed time.
- [ ] If evaluation limits throughput, distribute colour-swapped opening
  pairs and process completed blocks in order so stopping decisions stay
  reproducible.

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

- [ ] Promote at least three generations after Generation 0 and record
  increasing Elo across the promotions in `ladder.json`.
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
| 6 | Chunked datasets, streaming trainer, and resumable Generation 0 bootstrap | Chunk, trainer, bootstrap, and export-recovery tests. CoreML fixed-bucket padding remains open |
| 7 | Repetition-aware search, batched leaves, subtree reuse, parallel self-play, and resignation auditing | Search visit accounting, deterministic uniform self-play, and the throughput benchmark |
| 8 | Color-swapped matches, random and material baselines, and promotion statistics | Match CLI, Elo, and block-wise evaluation tests |
| 9 | Replay windows, resumable stages, run locking, pruning, and reporting | Small CPU generations, crash and resume, and report tests |

The [README](README.md#verification) lists the current verification commands.
