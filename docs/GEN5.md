# Generation 5 on the Mac

**Historical runbook.** All four trials already trained and D played Gen 4
on Kaggle. [Resume the existing run](HANDOFF.md) or [review the results](TRAINING_RESULTS.md).
Use the following steps only to reproduce the experiment in a fresh run.

Run these commands from the repository root with Generation 4 finished and the
loop stopped. The [four trials](../ROADMAP.md#compare-four-candidates) use the
same incumbent and one set of self-play games. Only D uses extra human games.
The human data stays on the Mac.

## 1. Check the monthly Lichess Elite ZIPs

Keep the original ZIPs compressed. Put only those archives directly in
`elite-zips`. Preserve the monthly filenames and the source's licensing information.
Keep the data outside OneDrive, Git and the active run. Use a new output path
with no commas. The converter creates it after successful checks.

```bash
export PY="$HOME/.venvs/chessbot/bin/python"
export RUN="$PWD/data_store/runs/main"
export ENGINE="$PWD/engine/target/release/engine"
export ZIPS="$HOME/ChessbotData/elite-zips"
export POOL="$HOME/ChessbotData/elite-16m"
export WORK="$HOME/ChessbotData/gen5-trials"
export JOB="$HOME/Library/Logs/chessbot/gen5-distributed"
mkdir -p "$ZIPS"
open "$ZIPS"
```

After placing the ZIPs in Finder, check available space and preview the inputs.

```bash
df -h "$ZIPS"
cargo build --release --locked --manifest-path engine/Cargo.toml
"$PY" pipeline/elite.py --run "$RUN" --zips "$ZIPS" --out "$POOL"
```

The preview lists PGN members, checks the beginning of each file and reads
existing chunk metadata. Eligibility and duplicate counts require conversion.
Investigate missing rating or time-control warnings before committing to a long
run. With the original 4,194,402 positions, the target is 11,805,598 additional
positions, about 5.81 GB. Allow at least 10 GB **free after storing the ZIPs**
for the new records, test games, models and working space. These external
directories are outside the loop's retention budget.

## 2. Build the extra pool once

```bash
caffeinate -i "$PY" -u pipeline/elite.py --run "$RUN" --zips "$ZIPS" --out "$POOL" --apply
```

- ZIPs are read in filename order without extracting files. The converter
  divides the remaining position and test quotas among remaining PGN members.
  It takes eligible games in file order and finishes the final game. Counts
  describe games examined up to the quota. Remaining bytes are read for CRC.
- Both ratings must be at least 2200. The base clock plus 40 increments must
  be at least 180 seconds. Bullet events, declared bots, nonstandard starts,
  conflicting or missing results, non-normal termination tags and illegal
  moves are excluded. Time forfeits are excluded too. A missing termination
  tag is allowed when the game has a completed result.
- The Rust converter compares complete move sequences across the original
  training and validation chunks, test games and new games. Repeated positions
  within different games are allowed. If it cannot verify the original game
  boundaries it stops. Keep the original files intact.
- The target is **16 million training positions total**. The default 1,000
  additional test games are separate. `extra/` and `test/` contain new records.
  `manifest.json` records filters, checksums, counts and dates when present.
  Supply `--license` with the source's verified terms if known. The default
  records the licence as unspecified.
- If the result says **BELOW TARGET**, D can use the actual size. To expand it
  first, add more ZIPs and rebuild from all months into a fresh output path.
  Keep the same `POOL` value from planning through selection. An Elite-only
  expansion changes the mix of games as well as the size of the dataset.

## 3. Generate and collect self-play once

The notebooks fetch a commit from GitHub. Use a published, unmodified
revision throughout preparation and collection. The Gen 5 training plan
was frozen on `a19b4a0`. Check the separate `$JOB/plan.json` for the
self-play revision. For a fresh reproduction use one compatible published
revision with recovery and diagnostics from the start.

```bash
cargo build --release --locked --manifest-path engine/Cargo.toml
"$PY" pipeline/distribute.py prepare --run "$RUN" --job "$JOB" \
  --workers mac colab kaggle colab kaggle colab kaggle colab kaggle colab kaggle kaggle
open "$JOB"
```

Check the generation and incumbent, then confirm the self-play settings in
`$JOB/plan.json` are 1,200 games, 50 games per chunk and 400 simulations.
The suggested split gives the Mac 2 chunks, Colab 10 and Kaggle 12. It assumes
both GPUs are available. Start one process per worker. Use the
[notebook instructions in section 3](DISTRIBUTED_SELFPLAY.md#3-launch-the-notebook-workers-in-parallel)
with this new private `job.zip`. Save both result ZIPs in `$JOB`.

```bash
caffeinate -i "$PY" -u pipeline/distribute.py worker \
  --bundle "$JOB/job.zip" --worker mac --out "$JOB" --engine "$ENGINE"
"$PY" pipeline/distribute.py collect --job "$JOB" --run "$RUN" --supervised-weight 0.5
```

Wait for **24/24** and an empty missing list before applying. This comparison
requires all assigned chunks. The weight applies only to this generation.

```bash
"$PY" pipeline/distribute.py collect --job "$JOB" --run "$RUN" --supervised-weight 0.5 --apply
```

**Stop before running loop.py.** Stay on the same training commit from
planning through selection. The historical recovery exceptions are below.

## 4. Compare A, B, C and D

```bash
"$PY" pipeline/experiment.py plan --run "$RUN" --work "$WORK" --pool "$POOL"
caffeinate -i "$PY" -u pipeline/experiment.py train --run "$RUN" --work "$WORK"
caffeinate -i "$PY" -u pipeline/experiment.py screen --run "$RUN" --work "$WORK" --engine "$ENGINE"
```

- Plan creates a new working directory and fingerprints the inputs. The last
  numbered self-play chunk is held out of this generation's training. The
  original human validation set stays fixed. The new Elite test set is kept
  out of candidate selection. Omit `--pool` at planning for A, B and C only.
- Check `$WORK/plan.json` for 4,000 steps and batch size 512. Training uses the
  run's settings. Half the draws are human in expectation. All candidates share
  the same self-play draw sequence. Training includes ONNX export and parity.
  Rerun the train command after interruption to reuse completed trials.
  For a subset, append `--candidates A B`. See recovery below for failed exports.
- Read each trial's `train.json` for the two validation results, elapsed training
  time and draw counts in self-play then human order. Lower WDL Brier scores
  mean smaller probability errors. Distinct counts refer to sample rows.
- Screen plays B against A, C against B and D against B, 40 games each on
  colour-swapped benchmark openings at equal simulations. The first letter is
  the scoring side. Inspect `BA-40.json`, `CB-40.json` and `DB-40.json`.
  These are noisy estimates. Check inference cost before favouring a deeper
  model. Equal-time testing and repeat training seeds remain separate work.

### Recover a failed trial export

Each completed training run saves its checkpoint, history, summary and
checksums under `$WORK/B.pending` (substitute the trial letter). A retry of
the same train command verifies the frozen plan and files and skips directly
to export. If training itself was interrupted or an older runner removed its
temporary checkpoint, that candidate must train again. Keep existing
receipts and `plan.json` unchanged.

```bash
caffeinate -i "$PY" -u pipeline/experiment.py train --run "$RUN" --work "$WORK" --candidates B
```

If an exported graph fails verification, look for `$WORK/B.pending/parity.json`.
The diagnostic compares both heads on the seeded random batches and held-out
positions. It also compares PyTorch and ONNX Runtime to CPU float64 PyTorch
and checks ONNX Runtime with graph optimizations off. A diagnostic cannot
approve an export. If the failure repeats, inspect these results before
retrying. Ordinary screening and selection still require a complete passing export.
Only a successful export publishes `$WORK/B` and removes the pending files.

Plans created at `a19b4a0` can resume on the recovery update `e92bd70`
and its direct diagnostic-screening update `a9ea98d`. The latter also accepts plans from
`e92bd70`. The runner verifies commit relationships, changed paths and all
other frozen fields. Original receipts retain their plan signature.

### Optional diagnostic matches

If a trial fails only the synthetic batch of seven, keep its pending directory.
You can train other trials independently with `train --candidates C` and
`train --candidates D`. To investigate a pending model against A, run

```bash
caffeinate -i "$PY" -u pipeline/experiment.py screen --diagnostic \
  --run "$RUN" --work "$WORK" --engine "$ENGINE" --pairs BA
```

Omit `--pairs BA` for the three scheduled comparisons after all trials have
trained. The diagnostic is exploratory. It uses each completed trial's verified
export. For a pending trial it checks the frozen training hashes and re-exports
the original graph with explicit batch normalization. The graph must match the
SHA-256 recorded in its failed export diagnostic.

This separate rule was chosen after observing B's synthetic discrepancies.
It has no effect on ordinary export, selection or promotion. For each pending
model, CPU PyTorch FP32, CPU ONNX Runtime and CPU PyTorch FP64 are compared
pairwise. All probabilities must agree within 1e-5 and every top choice must
agree. The 64 sampled human and 64 held-out self-play positions must meet
the absolute raw limit of 1e-4 at batch sizes 1, 7 and 32. The original
synthetic batch of one uses the usual per-logit bound. Only for the synthetic
batch of seven, each FP32 result must be within twice the usual per-logit bound
of FP64, and the mutual difference must be within four times the usual bound.
The two FP32 errors can have opposite signs. These multipliers are an
exploratory allowance, not validated production tolerances.

Results and check reports go in a fresh `screen-only-*` directory under
`$WORK`. Temporary graphs are removed on normal exit. This mode never creates
a receipt, changes the ladder, or makes a pending trial eligible for selection.
Each invocation reruns the checks and matches with the same scheduled openings.
Repeating a match does not provide independent evidence.

## 5. Choose one challenger

Set `PICK` after reviewing the results. Preview first. The application step
records one selection in the generation. Keep the work directory in place.

```bash
"$PY" pipeline/experiment.py select --run "$RUN" --work "$WORK" --candidate "${PICK:?Set PICK to A, B, C or D}"
```

After confirming the preview, record the selection once.

```bash
"$PY" pipeline/experiment.py select --run "$RUN" --work "$WORK" --candidate "$PICK" --apply
```

For the real Gen 5 run, D passed normal export and was selected. B remained
ineligible. At this point the owner ran the [Kaggle promotion job](gen5-promotion/README.md).
**Import remote games before starting the loop** to avoid replaying the
match. Follow the [handoff](HANDOFF.md) for that path.

For an entirely local evaluation in a fresh reproduction, run

```bash
caffeinate -i "$PY" -u pipeline/loop.py --run "$RUN" --engine "$ENGINE" --until-gen 5
```

The loop verifies and installs the chosen candidate, then plays the incumbent
on the separate promotion book. Only this match can change the ladder. Trial
training and export happened outside the loop, so use the trial files for
those timings. Later generations retain the run's existing training settings.
