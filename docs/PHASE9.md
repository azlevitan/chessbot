# Phase 9 · Replicate the Gen 7 learning experiments

For an interrupted Gen 7 study at `23e8d55`, follow [Phase 9.1 recovery](PHASE9_1.md).

The Phase 8 screen used training seed 6 and the benchmark openings. Use it
to choose hypotheses. Test them on fresh training draws, then confirm one
predeclared comparison on reserved openings. Keep the Gen 6 incumbent,
distributed import, human data and validation split fixed.

## 1. Prepare the experiment checkout

Use a checkout containing these commands and the existing training environment.
Keep the original checkout and Phase 8 directory available for reproducing
the pilot. Run from the repository root. In the existing Mac shell, `PY`
points to the training Python, `EXP` to the experiment directory, `RUN` to
its imported Gen 7 run and `POOL` to the original expanded Elite pool.

```bash
: "${PY:?}" "${EXP:?}" "${RUN:?}" "${POOL:?}"
cargo build --release --manifest-path engine/Cargo.toml
P9="$EXP/phase9"
mkdir -p "$P9"
"$PY" pipeline/experiment.py scorecard --work "$EXP/trials" --out "$P9/phase8-report"
```

The last command is optional. It reads completed Phase 8 artifacts in their
original locations. It verifies the plan checksum, model and training receipts
and reconstructs the last race from its blocks. Older trials have only
baseline and final self-play measurements. Their time estimate includes the
loop and the recorded priority pass. Keep them separate from new replicates.

## 2. Freeze the equal-update study

[The four recipes](phase9_recipes.json) use 6 blocks, Q weight 0.10, 8,000
updates and the expanded human pool. Half the draw probability goes to human
records. Use batch 512 and the same optimizer settings as the prior experiment.

| Trial | Value target | Replay sampling |
| --- | --- | --- |
| A | Outcome | Uniform |
| E | λ = 0.97 | Uniform |
| H | Outcome | Priority α = 0.6, mix = 0.5, β = 1 |
| I | λ = 0.97 | Same priority settings as H |

```bash
"$PY" pipeline/experiment.py replicate --run "$RUN" --pool "$POOL" \
  --work "$P9/updates" --recipes docs/phase9_recipes.json \
  --seeds 7 8 9 --validation-steps 500 --plan-only
```

Inspect `$P9/updates/seed-7/plan.json`. Check the incumbent checkpoint,
training settings, replay files, human pool and final whole-chunk holdout.
The importer must already have all chunks and the generation must still be
unselected at the self-play stage. No new worker job is needed. The three
plans differ only in training seed. The seed affects training draws and the
training probe. The holdout indices, search settings and opening order stay
fixed. Priority sampling intentionally changes the selected replay rows.

For a single independent plan use `experiment.py plan --training-seed 7` with
the same run, pool, recipe file and a fresh work directory, followed by
`experiment.py train`. Gen 6's fixed-budget protocol keeps its original seed.

## 3. Train and review the matched trials

```bash
caffeinate -i "$PY" pipeline/experiment.py replicate --run "$RUN" --pool "$POOL" \
  --work "$P9/updates" --recipes docs/phase9_recipes.json \
  --seeds 7 8 9 --validation-steps 500
"$PY" pipeline/experiment.py scorecard --work "$P9/updates" \
  --out "$P9/updates-report" --control A --factorial A E H I
```

This runs twelve trials serially and rotates the starting recipe across seeds.
Repeat the same command after an interruption. Completed candidates are
verified and reused. A saved pending checkpoint retries export. An interrupted
training attempt restarts that trial. Keep the code revision and inputs
unchanged. Use `--candidates A H` on both commands to run and report a subset,
omitting `--factorial` until all four cells finish. On Linux omit `caffeinate -i`.

Open `index.html` in the report directory. The same data are in
`scorecard.json` and CSV tables. Each row in `trials.csv` describes one
verified completed attempt. `curves.csv` records both holdouts at step zero,
every 500 steps and the last update. The learning rate follows one continuous
schedule. A shorter independent training budget would change that schedule.

- Choose a primary measure and practical threshold before looking at results.
  A useful primary measure is **self-play Brier gain**, baseline minus final.
  Positive values favor learning. Also check human Brier, policy KL, top-1,
  outcome weight, peak memory, distinct sample coverage and drift warnings.
  Lower KL is better. A best intermediate step is descriptive.
- `paired_deltas.csv` subtracts that seed's control for each metric.
  `paired_summary.csv` gives the across-seed mean, sample SD and range.
  Check each seed. Three seeds give limited information about variability.
  They all share one import and one validation split.
- The factorial report checks that the cells differ only in λ and priority.
  For any metric, the λ main effect is `((E-A)+(I-H))/2`, priority is
  `((H-A)+(I-E))/2`, and interaction is `I-E-H+A`. A positive interaction
  on gain means the combination exceeded the sum of the individual gains
  relative to A. Signs for raw costs and losses have the opposite preference.
- To combine individual work directories, list them after `--work`. Duplicate
  seeds, differing budgets, revisions or data, missing candidates and receipt
  mismatches fail the comparison.

## 4. Repeat with a common wall-clock budget

Choose the cap before starting this arm. Use a duration that leaves room for
priority scoring and baseline evaluation and is short enough that all trials
can reach the cap before 8,000 steps. The 1,200 seconds below are an example.
Run on the same hardware under similar load.

```bash
caffeinate -i "$PY" pipeline/experiment.py replicate --run "$RUN" --pool "$POOL" \
  --work "$P9/time" --recipes docs/phase9_recipes.json --seeds 7 8 9 \
  --validation-steps 500 --compute-seconds 1200
"$PY" pipeline/experiment.py scorecard --work "$P9/time" \
  --out "$P9/time-report" --control A --factorial A E H I
```

Timing starts after argument parsing. It includes data and model setup, the
priority pass, target construction, optimization and validation. Checkpoint
writing, ONNX export, parity checks and games are outside the budget.
`elapsed_seconds` is the measured total. `priority_seconds` is part of setup.
The shared step ceiling still sets the learning-rate schedule. A trial stops
at an update boundary and completes validation, so actual times may differ.
A cap exhausted before any update fails the trial. Compare elapsed times and
stop reasons before interpreting the results. The report flags a step ceiling
or more than 5% overshoot. Wall time depends on the machine and its load.

## 5. Confirm a predeclared challenger

The existing `race` command is optional exploratory screening on the 100
benchmark openings. Before using the confirmation book, fix the challenger,
seeds, game count, minimum meaningful effect and analysis rule. This example
uses H against A on the equal-update arm, 400 games per seed.

```bash
for seed in 7 8 9
do
  caffeinate -i "$PY" pipeline/experiment.py confirm \
    --work "$P9/updates/seed-$seed" --candidate H --control A \
    --games 400 --block-games 20 || break
done
"$PY" pipeline/experiment.py scorecard --work "$P9/updates" \
  --out "$P9/updates-report" --control A --factorial A E H I
```

Each confirmation locks the exact model and engine hashes, plan, game and
block budgets, opening offset and book before the first block. Repeat the
command to resume. Read `confirmation/H.A/summary.json` and check all three
seeds completed. Scores and W/D/L are from H's perspective. The same 200
positions are played with both colors across seeds. Each pair is one
observation. `confirmation_summary.csv` shows descriptive means and SDs only
when every seed completed the same schedule with the same engine. The 95%
score and Elo intervals are pointwise within a match.
Do not pool repeated openings as independent evidence. An interval covering
both a useful gain and a loss leaves the result unresolved.

If reserving separate subsets for multiple hypotheses, declare nonoverlapping
ranges using `--opening-offset` in pairs and an even game count. The default
400 games use the entire book. Choosing another challenger after seeing
these outcomes makes a repeat on these positions exploratory.

These commands leave selection, the ladder and the official promotion match
untouched. A training gain alone does not establish stronger play.
