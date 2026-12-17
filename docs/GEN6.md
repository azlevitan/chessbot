# Generation 6 from the confirmed D checkpoint

[Mac state](HANDOFF.md) · [Results](TRAINING_RESULTS.md) · [Experiment design](../ROADMAP.md#generation-6-experiment)

## Recorded outcome

**Completed on revision `aa244e9`.** The Mac selected B (8,000 updates)
and promoted it against Gen 5 D at 55.75% after 200 games. The saved state
advanced to `7 / 6 / selfplay`. See the [trial comparison](TRAINING_RESULTS.md#generation-6-budget-comparison).

A and B completed export. The trial directory contained `BA-40.json`.
C completed 12,000 updates and retained `model.pt`, `trained.json`,
training logs and `parity.json` in `C.pending`. The listing showed no
`model.onnx` there and no `CA-40.json` in the trial directory. Inspect
the parity report before diagnosing the export. Preserve the checkpoint
and keep any later diagnostic separate from the saved promotion.

**Historical procedure.** Do not replay these commands on the completed
run. The steps below describe the original Gen 5 starting state, hosted
self-play, Mac trials and Kaggle promotion. For current work use the
[Gen 7 handoff](HANDOFF.md).

## 1. Check the existing Mac run

In the original repository, with the loop stopped, check the current state.
Use the same shell for the remaining steps. Run each command only after the
previous one succeeds.

```bash
export PY="$HOME/.venvs/chessbot/bin/python"
export RUN="$PWD/data_store/runs/main"
export ENGINE="$PWD/engine/target/release/engine"
export POOL="$HOME/ChessbotData/elite-16m"
export JOB="$HOME/Library/Logs/chessbot/gen6-distributed"
export WORK="$HOME/ChessbotData/gen6-trials"
export MATCH="$HOME/ChessbotData/gen6-promotion"
export RESULT="$HOME/Downloads/promotion-result.json"
git status --short --branch
git rev-parse HEAD
"$PY" - <<'PY'
import json, os
from pathlib import Path
r = Path(os.environ["RUN"])
s = json.loads((r/"run.json").read_text())
print(s["current_gen"], s["best_gen"], s["stage"], "seed", s["config"]["seed"])
print("Lock", (r/"loop.lock").exists(), "Gen 6", (r/"gens/gen_0006").exists())
print("Existing directories", [k for k in ("JOB","WORK","MATCH") if Path(os.environ[k]).exists()])
PY
```

For a **new** job expect `6 5 selfplay`, seed 0, no lock, no Gen 6 directory
and fresh external directories. If work already exists, inspect its plans
and resume the corresponding step. Keep the same checkout paths. Preserve
untracked files and local edits. Never clean the checkout or remove a lock
to proceed.

Use the published worker revision throughout, including the notebooks.
If using the development branch directly, fetch it and check out its
commit without moving local main. Record the SHA before preparing a job.
If switching would overwrite any of your files, stop and inspect them.

```bash
git fetch origin refs/heads/codex/gen6-budget-comparison
git switch --detach FETCH_HEAD
git rev-parse HEAD
cargo build --release --locked --manifest-path engine/Cargo.toml
```

## 2. Collect one set of games

Check both hosts' GPU quotas first. The following split gives Colab and
Kaggle 12 chunks each. For a Mac share use the [Gen 5 worker list](GEN5.md#3-generate-and-collect-self-play-once)
instead, keeping `--gen6`. That assigns 2 Mac, 10 Colab and 12 Kaggle chunks.

```bash
"$PY" pipeline/distribute.py prepare --run "$RUN" --job "$JOB" --gen6 --workers colab kaggle
```

Preparation checks the installed D files against the original trial receipts,
the saved decision, ladder, report, anchors and optimizer settings. Confirm
Gen 6 from Gen 5, 24 × 50 games and 400 simulations in `$JOB/plan.json`.
Use the [notebook instructions](DISTRIBUTED_SELFPLAY.md#3-launch-the-notebook-workers-in-parallel)
with this revision's notebooks and private `$JOB/job.zip`. Return each
worker's cumulative ZIP to `$JOB` under its original name.

```bash
"$PY" pipeline/distribute.py collect --run "$RUN" --job "$JOB" --supervised-weight 0.5
```

Wait for **24/24**, no missing chunks and a 0.5 generation weight.
The Gen 6 job rejects local fill. Apply once.

```bash
"$PY" pipeline/distribute.py collect --run "$RUN" --job "$JOB" --supervised-weight 0.5 --apply
```

Keep the loop stopped through training, selection and remote import. The
collection override leaves the fallback human share for Gen 7 unchanged.

## 3. Train and choose one challenger

```bash
"$PY" pipeline/experiment.py plan --recipe gen6 --run "$RUN" --work "$WORK" --pool "$POOL"
caffeinate -i "$PY" -u pipeline/experiment.py train --run "$RUN" --work "$WORK"
caffeinate -i "$PY" -u pipeline/experiment.py screen --run "$RUN" --work "$WORK" --engine "$ENGINE"
```

- A, B and C mean **4,000, 8,000 and 12,000** updates in this plan. Each
  starts independently from D with fresh AdamW, six 64-channel blocks,
  batch 512, training seed 5 and Q weight 0.10. After 100 warmup updates
  each schedule decays from 0.001 to 0.0001 over its own budget.
- Each draw chooses replay or human data with equal probability. The human
  pool includes the same 16,000,075 training rows as D. The 1,000 Elite
  test games stay separate. Replay covers G3–6 except the final 50-game
  G6 chunk. The original human validation set and this chunk are the probes.
- For shorter sessions add `--candidates A`, then B or C, to the training
  command. A repeat verifies completed trials. After a failed export keep
  the pending directory and retry the same command to reuse the checkpoint.
  Only a normal passing export can be selected.
- Inspect each trial's `train.json` for `baseline_val`, `val`,
  `baseline_selfplay_val`, `selfplay_val`, `draw_counts`, `draw_hashes`,
  `seconds` and `peak_rss_bytes`. Compare policy loss/top-1 and WDL
  loss/Brier. Hashes at the common draw counts must agree. The trainer
  includes both probes in its elapsed time. Track export time separately.
- Review `BA-40.json` and `CA-40.json`. Both screens use the same 20
  colour-swapped benchmark openings at 200 simulations with seed 6,500,000.
  Prefer the shorter budget if gains are unclear. Screens never change
  the ladder. Set `PICK` to the eligible trial after review.

```bash
"$PY" pipeline/experiment.py select --run "$RUN" --work "$WORK" --candidate "${PICK:?Set PICK to A, B or C}"
```

Check the preview, then select once and retain the entire comparison.

```bash
"$PY" pipeline/experiment.py select --run "$RUN" --work "$WORK" --candidate "$PICK" --apply
```

## 4. Run one promotion on Kaggle

```bash
"$PY" pipeline/promote.py prepare --run "$RUN" --job "$MATCH"
```

In a new **private** Kaggle notebook with Internet and GPU enabled, use
[this revision's Kaggle notebook](../notebooks/Kaggle.ipynb). Attach only
`promotion.json`, `challenger.onnx` and `incumbent.onnx` from `$MATCH`
together as a private dataset. Keep checkpoints, training data and local
paths on the Mac. Run one session. The worker verifies the pinned source
and both ONNX hashes, profiles CUDA and checks CPU parity at seven batch
sizes for each network before playing.

The promotion book uses seed 6,000,000, 40-game blocks and a 200-game cap.
The first 0 vs +40 Elo SPRT decision ends the match. Only a promotion
requires both 20-game anchors. Each block and anchor updates
`/kaggle/working/promotion-result.json` atomically. Download the latest
checkpoint before losing the runtime. Rerun the worker cell to resume or
attach the last JSON as an additional private input in a fresh session.
Use only outputs from your own job. Checksums detect changes but cannot
authenticate a remote machine.

Save the complete JSON at `$RESULT` on the Mac. Preview first.

```bash
"$PY" pipeline/promote.py collect --run "$RUN" --job "$MATCH" --result "$RESULT"
```

The Mac validates the job, both profiles, each opening pair and the first
stopping point, then displays the recomputed decision, scores and times.
Check the preview before importing.

```bash
"$PY" pipeline/promote.py collect --run "$RUN" --job "$MATCH" --result "$RESULT" --apply
```

An interrupted import can be repeated with the identical return while
the loop is still stopped. The importer refuses conflicting files. Retain
the original JSON and job. If a check fails, investigate before proceeding.

## 5. Finish only Gen 6

After a successful import the loop checks the receipt and reports, installs
the selection and rebuilds the decision. It stops on incomplete remote
caches. Use the inclusive generation bound.

```bash
caffeinate -i "$PY" -u pipeline/loop.py --run "$RUN" --engine "$ENGINE" --until-gen 6
"$PY" -m json.tool "$RUN/gens/gen_0006/decision.json"
tail -1 "$RUN/report.tsv"
"$PY" pipeline/analyze.py --run "$RUN"
```

Expect `7 / 6 / selfplay` if promoted or `7 / 5 / selfplay` otherwise.
Record elapsed wall time including setup and transfers, GPU-hours separately,
and the match estimate and interval. Use `remote.json` and `distributed.json`
for worker timings. Concurrent worker times cannot be summed for wall time.
