# Roadmap

The training loop can bootstrap a model, generate self-play, train and evaluate
a candidate, and resume a run from disk. The next work is collecting full-run
measurements on the M1 and making the UCI interface usable with game clocks.
[Current setup and checks](README.md)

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
- [ ] Record self-play and match durations in `report.tsv` and capture peak
  stage RSS. The current report shows `NA` for `selfplay_secs` and `match_secs`.
  [Telemetry and CoreML batch-padding draft](https://github.com/azlevitan/chessbot/pull/18)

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

The [README](README.md#verification) lists the current verification commands and
known fixture issue.
