# Resume Generation 0 after an export parity failure

Bootstrap saves the checkpoint and `train.json` before ONNX export starts.
To retry export from the saved checkpoint, activate the chessbot Python
environment and run these commands from the repository root.

```bash
python -m pip install -e training
set -o pipefail
pgn_path="$(python -c 'import json; from pathlib import Path; print(json.loads(Path("data_store/runs/main/supervised/.complete.json").read_text())["input"]["pgn"])')"
python -u pipeline/bootstrap.py \
  --pgn "$pgn_path" \
  --run data_store/runs/main \
  --config data_store/bootstrap.json \
  --export-only \
  2>&1 | tee /tmp/chessbot-export-retry.log
```

This reads the original PGN path from the conversion manifest. Use the config
from the original run. Recovery verifies the completed chunk manifests,
checkpoint, and training summary, then exports and validates the saved model.
The command reads existing data and can run without a Rust binary. It preserves
the checkpoint and any previously published model if recovery fails.

Success ends with `Generation 0 ready: .../gens/gen_0000`. The finalized
`model.onnx`, bootstrap `decision.json`, and `run.json` are then available. A failed
parity check still exits nonzero and prevents bootstrap publication; do not rename
an unverified `.onnx.tmp` file yourself.

## Export parity

The original random-input check rejected a trained M1 model with a maximum
absolute logit difference of `1.83e-4` and policy logits as large as 264. In a
follow-up on 64 held-out positions, the owner reported logit differences within
`1e-4` at batches 1, 7, and 32, probability differences below `4.5e-6`, and
agreement on the highest-scoring legal move in every position.

The exporter runs two kinds of checks. [ONNX contract](../SPEC.md#4-neural-network--onnx-contract)

- Seeded random stress inputs keep batches 1 and 7. Each raw logit must satisfy
  `abs(onnx - reference) <= 1e-4 + 1e-6 * abs(reference)`. A large logit elsewhere
  cannot hide a mismatch near zero.
- Bootstrap also checks up to 64 evenly spaced held-out Rust-encoded positions
  at batches 1, 7 and 32. Selected positions repeat to fill small/partial batches.
  These raw checks retain strict absolute `1e-4`, without a relative allowance.
- Both paths independently require softmax probability differences at most
  `1e-5` in both heads. Real policy probabilities use the stored legal-move mask.
- Nonfinite outputs, shape mismatches, empty sources, and invalid masks fail.

The owner reported a successful retry from the saved Generation 0 checkpoint.
For a candidate export failure, resume with `pipeline/loop.py`.
[Generation 0 results and provenance](GENERATION_0_RESULTS.json)

## Continue with the baseline matches

After successful export recovery, build the engine if needed and run the
baseline matches.

```bash
cargo build --release --manifest-path engine/Cargo.toml
gen_dir=data_store/runs/main/gens/gen_0000
for opponent in random material; do
  /usr/bin/time -l engine/target/release/engine match \
    --a "$gen_dir/model.onnx" --b "$opponent" \
    --games 20 --sims 200 --seed 0 \
    --batch 1 --ep auto --threads 1 \
    --out "$gen_dir/anchors/vs_${opponent}.json" \
    2>&1 | tee "/tmp/chessbot-anchor-${opponent}.log"
done
```

Compare each match's `a_score` against `0.95` for random and `0.70` for material.
Generation 0 also needs final `val.policy_top1 >= 0.35`, `val.wdl_loss <= 1.0`,
and measured maximum RSS no greater than 2.5 GB. Batch 1 follows the recorded
M1 benchmark. `--ep auto` can fall back to CPU.
[M1 inference benchmark](../ROADMAP.md#m1-inference-benchmark)

## Preserve the completed run

Run this from the repository root on the Mac that holds the model and match
files.

```bash
python pipeline/archive_generation_zero.py
```

The command copies both models, the training summary, both anchor JSON files,
bootstrap decision/run state, and available logs into a new timestamped directory
under `~/Library/Application Support/chessbot/archives/`, outside OneDrive. Source
files are retained. The command verifies each copy with SHA-256 and records the
hashes, match results, available RSS values, and missing optional logs in
`manifest.json`. Missing required artifacts stop the archive. Original tee logs
may be incomplete because of earlier OneDrive timeouts. The command copies
temporary logs under `/tmp` when they are available.
