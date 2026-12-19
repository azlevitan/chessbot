# chessbot

chessbot is an AlphaZero-style chess engine built to train on an 8 GB Apple M1.
The Rust engine searches with Monte Carlo tree search (MCTS) and runs a PyTorch
model exported to ONNX. The Python pipeline trains the model on human games
and self-play, then tests each candidate against the current best model.

- `engine/` contains the UCI engine, search, PGN conversion, and self-play.
- `training/` contains the model, sample loader, trainer, and ONNX exporter.
- `pipeline/` contains bootstrap, the resumable generation loop, and match reports.

**Continuing the existing run?** [Start with the Codex handoff](docs/HANDOFF.md)
before changing the checkout or starting the loop.
[Results through Gen 6](docs/TRAINING_RESULTS.md) · [Gen 6 runbook](docs/GEN6.md) · [Learning-process options](docs/RL_IMPROVEMENTS_PLAN.md) · [Phase 9 experiments](docs/PHASE9.md)

[Split self-play across a Mac, Colab and Kaggle](docs/DISTRIBUTED_SELFPLAY.md)

## Run a smoke test

Use a C toolchain and a recent stable Rust toolchain (`ort` requires Rust 1.92 or newer). The Python tools require Python 3.11 or newer. Commands below run from the repository root.

```bash
python3 -m venv ../chessbot-venv
source ../chessbot-venv/bin/activate
```

On Linux, install the CPU build of PyTorch first.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Install the training package and its dependencies.

```bash
python -m pip install -e training
```

On x86-64 Linux, the pinned `ort` build requests CoreML, for which the Linux prebuilt distribution has no matching binary. Link against the CPU library from the ONNX Runtime wheel before building. Keep these variables set for subsequent builds and runs.

```bash
python -m pip install 'onnxruntime==1.31.1'
export ORT_LIB_PATH="$VIRTUAL_ENV/ort-lib"
mkdir -p "$ORT_LIB_PATH"
ort_so=$(python -c 'from importlib.util import find_spec; from pathlib import Path; print(next((Path(find_spec("onnxruntime").origin).parent / "capi").glob("libonnxruntime.so.*")))')
ln -sfn "$ort_so" "$ORT_LIB_PATH/libonnxruntime.so"
ln -sfn "$ort_so" "$ORT_LIB_PATH/libonnxruntime.so.1"
export ORT_PREFER_DYNAMIC_LINK=1
export LD_LIBRARY_PATH="$ORT_LIB_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Build the engine and ask it for a move. The uniform evaluator runs this demo without trained weights.

```bash
cargo build --locked --release --manifest-path engine/Cargo.toml
printf 'uci\nisready\nposition startpos\ngo nodes 64\nquit\n' | \
  engine/target/release/engine uci --model uniform
```

Expect `uciok`, `readyok`, and a `bestmove` line. To play with a trained checkpoint, pass its exported `.onnx` file to `uci --model`.

## Run a small training cycle

This CPU example uses the bundled PGN fixture and a temporary run directory. It creates a supervised Generation 0, runs one small self-play generation, and prints the report.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run_dir=$(mktemp -d)
python pipeline/bootstrap.py \
  --pgn training/tests/fixtures/sample.pgn --run "$run_dir" \
  --config pipeline/configs/ci_tiny.json --val-games 1 --steps 1 \
  --batch-size 2 --device cpu
python pipeline/loop.py \
  --run "$run_dir" --engine engine/target/release/engine --until-gen 1
cat "$run_dir/report.tsv"
```

Use a new run directory when changing bootstrap training flags, and a fresh output directory for standalone `convert-pgn --out-dir` runs. For a larger bootstrap, supply a standard-chess `.pgn` or `.pgn.zst` and keep the input and config with the run metadata. Compressed input requires the `zstd` CLI. [Export recovery](training/EXPORT_RECOVERY.md)

## Current status

- The reported Generation 0 run reached 41.43% policy top-1 accuracy on
  held-out human positions after 30,000 training steps. It scored 1.0 in each
  20-game match against the random and material baselines at 200 simulations
  per move. [Results and provenance](training/GENERATION_0_RESULTS.json)
- Distributed CUDA self-play on Colab and Kaggle supplied games for
  Generations 4–6. The Mac retains the run and trains the networks.
  [Gen 5 runbook](docs/GEN5.md)
- **Gen 6 B is the current champion.** It trained for 8,000 updates with
  six 64-channel blocks, Q weight 0.10 and equal human and replay sampling.
  Against Gen 5 D it scored **55.75% in 200 games**, reaching **+288.86 ladder
  Elo** relative to Gen 0. The estimated gain was +40.13 Elo, with an
  approximate 95% interval of [−2.16, +81.72].
  [Compare all three training budgets](docs/TRAINING_RESULTS.md#generation-6-budget-comparison)
- [Longer-term experiments](ROADMAP.md#longer-term-training-plan) include
  targeted Stockfish analysis, exploration and GPU batching.
- UCI supports synchronous `go nodes` and `go movetime`. Game-clock
  management, interruptible search, and Stockfish calibration are planned.
  [UCI roadmap](ROADMAP.md#phase-10-play-strength-and-uci)

The generation loop writes `ladder.json` and `report.tsv`. Ladder Elo is
relative to Generation 0. Each interval comes from a single promotion match
with the incumbent's Elo treated as fixed. The [paired evaluator](docs/EVALUATION.md)
plays each opening with both colours and scores the pair together.
[Match and reporting details](SPEC.md#9-matches--evaluation)

## Verification

```bash
cargo test --locked --release --manifest-path engine/Cargo.toml
python -m pytest -c training/pyproject.toml training/tests
python -m pytest -c pipeline/pyproject.toml pipeline/tests
python pipeline/test_uci_mate.py
python pipeline/bench_gate.py
```

The benchmark uses the uniform evaluator and measures search throughput and
batch filling.

## Project docs

[Architecture](docs/architecture.md) · [Specification](SPEC.md) · [Contributing](CONTRIBUTING.md) · [Roadmap](ROADMAP.md)
