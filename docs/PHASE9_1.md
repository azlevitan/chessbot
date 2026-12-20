# Phase 9.1 · Recover the paused Gen 7 experiments

Use these steps for the [Phase 9](PHASE9.md) study frozen at
`23e8d550f3d1ecf4c661b4c05acf67f607919861`. Keep the loop stopped.
Preserve the original checkout, engine executable, imported run, pool, plans,
pending directories, receipts and confirmation blocks. Back up both pending
directories and their plans before publication. Verify the copies with `cmp`.

## 1. Open a separate checkout

From the original clean Phase 9 checkout on the Mac, run this once.

```bash
P9="$HOME/ChessbotData/gen7-experiments/phase9"
cd "$P9/code"
git fetch origin refs/heads/codex/phase9-1-recovery
git worktree add --detach "$P9/code-91" FETCH_HEAD
cd "$P9/code-91"
```

For later sessions, go directly to `$P9/code-91`. The [Mac helper](phase9_mac.sh)
uses the original directory layout, the Python environment at
`~/.venvs/chessbot/bin/python` and the pool at `~/ChessbotData/elite-16m`.
Export PY, EXP, P9, POOL, RUN or ENGINE before calling it if your paths differ.
Use the original Python environment. Keep the original engine for confirmation.

## 2. Check both arms without training or publishing

```bash
bash docs/phase9_mac.sh check
```

The helper runs `replicate --recover-phase9 --check-exports` on both original
manifests with seeds 7, 8 and 9, validation every 500 updates and the original
1,200-second cap on the time arm. It checks the import, training data, plans
and every available checkpoint. It exports temporary graphs for both published
and pending trials. Both the supervised validation data and the held-out
self-play chunk get strict real-position checks at batches 1, 7 and 32, up
to 64 positions per source. Temporary graph paths disappear on exit.

For the interrupted study, expect six checkpoints in updates (seed 7 A/E/H/I,
seed 8 E and pending H) and one in time (seed 7 pending A). If the counts
differ, the wrong trials appear, or a check fails, stop and investigate.
Keep the terminal output and pending diagnostics. Do not edit receipts or plans.

## 3. Recover pending exports only

```bash
bash docs/phase9_mac.sh publish
```

This runs `--export-only` separately for each arm. Expect one new publication
per arm on the first pass. A repeat skips existing verified candidates.
Each successful ordinary export publishes the candidate with its receipt
and removes the corresponding pending files. A failure leaves that checkpoint
pending. The two arms publish independently. No games, training or selection
run in this step. Check the inventory for six published trials in updates and
one in time. The remaining 17 trials should be unstarted.

Run `bash docs/phase9_mac.sh inventory` anytime the runner is stopped.
The partial reports in `updates-inventory` and `time-inventory` list every
trial. They include verified training metrics for pending checkpoints and
omit paired, factorial and match summaries. Only a successful normal export
creates an eligible model. A failed training subprocess leaves a
`<name>.failed.json` marker. Earlier attempts without saved evidence appear
as unstarted. Corrupt or mismatched records stop the report.

## 4. Resume one training arm at a time

```bash
caffeinate -i bash docs/phase9_mac.sh updates
```

Check `updates-report/index.html` for 12 verified trials before proceeding.

```bash
caffeinate -i bash docs/phase9_mac.sh time
```

Check `time-report/index.html` for 12 trials and inspect elapsed time and
stop reasons. Both commands preserve the original rotated order within each
seed. With `--continue-on-export-error`, a failed export leaves a verified
checkpoint pending while independent trials continue. The command exits
nonzero with a list of outstanding exports. Training or integrity errors stop
immediately. Use the inventory to investigate failures. Resume the same arm
after resolving the cause.

## 5. Complete H against A

```bash
caffeinate -i bash docs/phase9_mac.sh confirm
```

The helper revalidates the existing seed 7 schedule and blocks before
continuing seeds 8 and 9 on the original 400-game schedule. If the engine
hash differs, locate the original executable. Keep all schedules intact.
Read the updated scorecard and report each seed separately. The 200 opening
pairs repeat across seeds. No promotion or selection occurs.

## Calibration and audit

The Mac sweep covered two checkpoints, five random seeds and two batch
sizes. Synthetic policy violations totaled 2,448 at relative tolerance
1e-6, 287 at 2e-6 and zero at 3e-6. The last setting is the smallest
tested value that passed these cases. See [SPEC §4](../SPEC.md) for
the independent probability, WDL and real-position requirements.

The opt-in recovery path checks the Git ancestry, clean sources and a
[pinned digest](phase9_recovery.json) of the tracked engine, pipeline,
training and recipe entries. It compares the reconstructed inputs to the
original manifest and plan checksums while retaining the frozen revision.
A separate `phase9-recovery.json` in each seed directory records both
revisions and the initial artifact hashes before publication or resumed
training. The existing plan and model receipts stay intact. Use the same
recovery checkout throughout the study. Ordinary new studies omit
`--recover-phase9`.
