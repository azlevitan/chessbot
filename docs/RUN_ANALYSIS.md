# Analyzing an RL run

Run from the repository root on the Mac that owns the run:

```bash
~/.venvs/chessbot/bin/python pipeline/analyze.py --run data_store/runs/main
open data_store/runs/main/analysis/index.html
```

The exporter uses only Python's standard library. It writes CSV tables, an input-diagnostics JSON file, and a standalone HTML report containing SVG plots. The report works offline and requires no plotting service or additional packages. Rerun the command to refresh it, including while training is active. `--out /path/to/directory` chooses another output directory. Source models and sample contents are never opened.

Pipeline verification tests use temporary runs with the `ci_tiny.json` preset. Its evaluation games are capped at 40 individual moves (`max_plies: 40`) with match batch size 1; temporary training/export jobs use one CPU thread. These limits reduce the test workload on slower machines while retaining the existing timeout. The owner's Mac rerun is still required to verify its runtime there. These test settings do not change an overnight run's saved configuration. If a verification check fails, rerun that check alone before repeating the full suite.

The HTML charts show training objective, fixed training-probe and held-out policy/WDL losses, policy accuracy, held-out WDL Brier score, generation validation, baseline match scores, candidate Elo with confidence intervals, the promoted ladder, SPRT progress, self-play outcomes, durations, and measured process memory. Hover over points for their values. Missing measurements remain unavailable rather than becoming zero.

## Distributed and trial measurements

For [Gen 5](TRAINING_RESULTS.md), the local loop can measure verification
and installation while most computation happened elsewhere. Treat missing
stage durations as unknown. Use these sources for the original work.

| Question | Source |
| --- | --- |
| Which host played which games? | `gens/gen_0005/distributed.json` has worker names, per-chunk provider, start and duration. Worker names track ownership and can survive a host migration. |
| How long did self-play take? | Estimate the interval from earliest chunk start to latest finish across synchronized hosts. Report summed GPU time separately. Include setup and transfer overhead when timing a complete generation. |
| Which network and training data actually ran? | Follow `selection.json` to the external plan and trial receipt. Inspect the selected `train.json`, `train_history.jsonl`, source weights and draw counts. The saved run config can differ from that trial. |
| Where are the other trials? | In `~/ChessbotData/gen5-trials/`, including `B.pending` and the isolated diagnostic screens. The normal generation CSVs do not cover all four candidates. |
| How long did promotion take? | The private `gen5-result.json` records `match_secs` before anchors. The local match stage validates the cached blocks. Its configured provider does not identify where those games ran. |

## Plot-ready tables

| File | One row represents | Useful plots |
| --- | --- | --- |
| `training.csv` | One baseline or epoch evaluation within an optimizer attempt | Loss, accuracy, learning rate and WDL probability quality versus optimizer step |
| `training_attempts.csv` | One training attempt, with outcome and source/probe metadata | Separate retries; identify the attempt published in `train.json` |
| `generations.csv` | One candidate, including rejected and unfinished candidates | Validation, promotion, anchors, relative Elo, resource costs versus generation |
| `matches.csv` | One match block with cumulative results | Cumulative W/D/L, unique openings, score, Elo/CI, SPRT LLR and pair counts |
| `match_games.csv` | One saved evaluation game | Game length and termination distributions, grouped by color/opening/generation |
| `selfplay.csv` | One complete chunk, or its preserved metadata snapshot | Draw/resignation/termination rates, samples per game and audit results |
| `stages.csv` | One stage invocation, including interrupted and failed attempts | Attempt durations and captured effective configuration |
| `processes.csv` | One measured process/worker invocation | Peak RSS, command/unit, exit status and measurement provenance |
| `stage_summary.csv` | One stage, aggregating its attempts | Full stage duration and resource-measurement completeness |

Use the `format` column in `matches.csv` to distinguish match versions. V2 computes intervals and promotion evidence over colour-swapped pairs. `pair_counts` holds the cumulative histogram for 0, ½, 1, 1½ and 2 points per opening. V1 retains the original game-level estimates. When an opening was reused, check `unique_openings` and `diagnostics.json` before interpreting historical intervals. See [evaluation and migration](EVALUATION.md).

CSV missing values are `NA`. Nested provenance is JSON inside quoted CSV fields. `diagnostics.json` lists ignored partial history records, malformed optional artifacts, missing diagnostic counters and unavailable historic SPRT settings. Check that file before drawing conclusions from a sparse plot.

For example, in a separate plotting environment with pandas:

```python
import pandas as pd

history = pd.read_csv("data_store/runs/main/analysis/training.csv")
candidate = history[(history.gen == 1) & history.published]
candidate.plot(x="steps", y=["train_probe_policy_loss", "val_policy_loss"])
```

## Interpreting training and overfitting

`train_loss`, `train_policy_loss` and `train_wdl_loss` are optimizer block means. In RL the WDL objective blends game outcomes with search Q values. These optimizer losses cannot be treated as directly comparable to hard-outcome validation WDL loss.

`train_probe_*` and `val_*` are evaluations with the model in evaluation mode and Q blending disabled. The probe is a fixed, bounded sample of that attempt's training mixture. Validation uses an evenly spaced subset across the held-out supervised source. The baseline at optimizer step zero evaluates the incoming model before any update, so compare the candidate with that baseline on exactly the same held-out subset.

Watch for a sustained fall in training-probe loss accompanied by rising validation loss or falling validation accuracy. That is a reason to inspect training duration, learning rate, replay diversity and source weights. It is not proof of overfitting: the supervised holdout and evolving RL replay data have different distributions. Compare probe curves within an attempt; probe composition changes between generations. Policy targets in self-play are distributions, so their entropy affects policy cross-entropy. `*_policy_target_entropy` and `*_policy_kl` distinguish target entropy from fit. WDL Brier score measures probability quality against true outcomes; lower is better, with a three-class summed range of 0 to 2.

Every training invocation has a new `attempt_id`. An interrupted training stage restarts optimization rather than continuing the same optimizer state. Curves and CSVs keep those attempts separate; `published` identifies the attempt referenced by the completed `train.json`. `unfinished` means no terminal history event was recorded and can describe either an active process or an abrupt crash. A published summary establishes completion even if the final history append was lost.

Repeatedly choosing hyperparameters or training duration from the same validation results gradually adapts the workflow to that validation set. Keep a separate untouched test source for occasional final audits and avoid using its results to select checkpoints or tune settings. The current loop evaluates `supervised_val`; an independent final test set is not evaluated automatically.

Older generation-0 summaries contain only their saved final metrics. Past learning curves cannot be reconstructed from those summaries. Generation 0 may also have used a different held-out sample selector; its recorded validation score is not automatically comparable to a newly selected subset. Use each new attempt's step-zero baseline for a controlled before/after comparison.

## Interpreting model quality and self-play

Policy accuracy and validation losses measure prediction on a supervised holdout. Evaluation matches measure playing strength. Check both: a better imitation score alone does not establish a stronger engine. Candidate Elo compares each candidate to its own incumbent; ladder Elo is relative to generation 0 and is not an absolute Stockfish calibration. Candidate confidence intervals describe individual matches rather than accumulated ladder uncertainty. Anchor scores are only present for generations whose anchor matches were run, ordinarily promoted generations.

Match LLR uses effective settings captured in stage telemetry, or the generation's saved configuration when no matching telemetry exists. Differing match-stage settings make historical LLR ambiguous; the exporter leaves it unavailable. For legacy blocks without generation/stage provenance, match counts, empirical scores and relative Elo remain useful, but LLR is not reconstructed from today's potentially different run configuration.

Self-play snapshots are saved as `gens/gen_GGGG/selfplay_summary.json` outside the removable `selfplay/` directory. Chunk diagnostics therefore survive later replay pruning. Legacy runs can only preserve metadata that still exists. `samples_per_game` counts training samples per game; it is not an exact mean ply count, because a resignation can add a final sample without a played move. Exact evaluation-game plies are available in `match_games.csv`. A missing resignation playthrough denominator gives `NA`, not a zero false-positive rate.

## Time, memory and resumption

### Checking a quiet self-play run

The engine prints a progress line every five seconds, even before a game finishes. Read `moves` and `eval_positions` across successive lines: increasing values show actual moves or successful model evaluations. `first_game=1:ply12` means the first game has played 12 individual moves. `completed` includes finished games waiting for an earlier game; `emitted` counts games written in the required order. A saved chunk still requires the final `.bin` and `.json` files.

`phase=loading_model` identifies startup. `phase=evaluating` with a growing `in_flight` duration and unchanged evaluation/move counts shows one evaluation has not returned; a changing elapsed-time display alone does not establish progress. `since_progress` measures time since a move, successful evaluation, completion or write count changed. Keep several successive lines when diagnosing a stall. A short probe completing four moves does not establish full-game speed or an eight-hour generation ETA.

Existing run files and their measurements should be preserved after interruption. Restart through `pipeline/loop.py`; an unfinished chunk will be regenerated. Keep diagnostic outputs separate from the run. On a Mac with a OneDrive-backed repository, use a local directory such as `~/Library/Logs/chessbot` for console logs and probes. Moving a console log does not establish that dataset or checkpoint writes are healthy. The overnight preset remains a workload to measure, and M2's eight-hour target requires measured generation results.

### Measuring model-call overhead

If self-play advances slowly, pause the real loop before running this bounded comparison:

```bash
~/.venvs/chessbot/bin/python pipeline/infer_probe.py \
  --model data_store/runs/main/gens/gen_0000/model.onnx
```

On macOS, the script runs six cases using the actual Rust inference path: CPU and CoreML selection, each with ordinary inputs and memory patterns enabled (`exact_on`), ordinary inputs and memory patterns disabled (`exact_off`), and inputs padded to 32 positions with memory patterns enabled (`fixed32_on`). Production inference retains its existing settings. Linux defaults to the three CPU cases. `--providers cpu` selects CPU alone; `--timeout 30` limits each subprocess, so the default six-case Mac comparison has at most three minutes of engine work. A timeout marks an incomplete diagnostic rather than proving a deadlock.

Each case loads one model session, encodes the same position in Rust, and repeats the requested group sizes `32,31,32,20` five times with two calls per group. Timing covers tensor construction, model execution and result extraction. Input preparation, output validation and file writing occur outside those timings. The comparison is useful because repeated fixed-size calls can be fast even when changing sizes incurs setup costs. The ORT library recommends disabling memory patterns for varying input sizes; this experiment measures that setting rather than assuming it resolves the owner's slowdown.

Results go to a new local `~/Library/Logs/chessbot/infer-probe-*` directory on macOS (`work/` on Linux), or a new directory supplied by `--out`. Raw JSONL retains every call and session settings. `summary.json` and `summary.csv` record the model hash, startup time, first-cycle time, total model-call time, and median durations after a requested-size change and on immediate repeats. The two medians exclude the first cycle; startup and first-use costs remain available in the raw records. A zero-rounded duration in old game logs is not a zero-cost model call. The selected provider label still permits ORT CPU fallback.

The equivalent individual command is `engine infer-bench --model PATH --ep cpu --batches 32,31,32,20 --cycles 5 --repeat 2 --memory-pattern on`. Add `--pad-to 32` for fixed-size inputs or use `--memory-pattern off` to isolate that setting. Batches are capped at 64 and only one call's outputs are retained. These diagnostics establish model-call behavior; full-generation duration and actual process RSS still require an M2 run. Preserving complete chunks on resume remains a separate acceptance check.

### Enabling fixed inference for an existing M1 run

`--infer-batch 32` makes every underlying ONNX call use 32 rows. Smaller requests are zero-padded; requests larger than 32 are split into ordered calls with a padded tail. Padding does not add simulations, games or saved samples. The adapter retains one model session. Both CPU and CoreML selection support it. The M1 preset enables 32 for self-play and matches, while default inference and the CPU CI preset remain dynamic.

Changing the preset file does not update a saved run. Pause the real loop with one Ctrl-C and wait for cleanup before building or changing its saved configuration. First check the owner's model through the actual production adapter:

```bash
~/.venvs/chessbot/bin/python pipeline/infer_probe.py \
  --model data_store/runs/main/gens/gen_0000/model.onnx \
  --providers cpu coreml --verify-fixed 32 --timeout 60
```

This prints PASS only after all seven requested sizes preserve raw logits and output probabilities within the recorded tolerances. It uses mixed Rust-encoded benchmark positions and tests padding and split boundaries. Raw comparisons are saved under the local Logs directory. Stop on a failed comparison; a latency win alone does not establish prediction parity. Small floating-point differences within tolerance can still change individual game trajectories.

After both providers pass, apply the setting to the stopped run:

```bash
~/.venvs/chessbot/bin/python pipeline/set_inference_batch.py \
  --run data_store/runs/main --batch 32
```

The helper uses the loop's lock, refuses a live owner/worker, saves the exact old `run.json`, and fingerprints every complete self-play chunk in the current generation before updating only `selfplay.infer_batch` and `match.infer_batch`. It prints the new backup directory, outside the run. Existing outputs, generation manifests and telemetry stay in place; future stage attempts record the new effective configuration. Incomplete chunks are omitted from the fingerprint manifest and regenerated normally on resume. A published chunk with corrupt metadata or a wrong binary size blocks the update.

Resume with the same `pipeline/loop.py --until-gen 1` command and a console log under `~/Library/Logs/chessbot`. The startup line `inference: fixed physical batch 32` confirms the adapter is active. Heartbeat `batch_positions` and `eval_positions` continue to count real requested inputs, so their values may be below 32. Confirm sustained progress and completed-batch runtime before making another overnight estimate.

After the loop finishes or is stopped again, verify the previously complete chunks using the printed backup path:

```bash
~/.venvs/chessbot/bin/python pipeline/set_inference_batch.py \
  --run data_store/runs/main --verify-saved /path/printed/by/the/setup/helper
```

This checks bytes, SHA-256 and modification times. It establishes preservation only for the recorded complete chunks, and needs a nonzero recorded chunk count to provide resume evidence. An earlier attempt that already exceeded eight hours remains a timing failure: its measurements are retained. Finish that generation as a trial if useful, then measure a fresh generation against M2's complete time, RSS and interruption/resumption criteria.

Stage elapsed time is summed across all recorded attempts, including work lost to interruption or failure. Process durations are retained separately and must not be added again to stage totals. Measured stage spans include setup/validation and retries. `train_attempt_seconds` retains the trainer's narrower successful-attempt duration, including its probe/validation evaluations; it is not pure optimizer time. `train_seconds` prefers complete stage telemetry and falls back to that legacy duration only when no training stage ledger exists.

`stage_summary.csv` reports `rss_complete` per stage. Process records include measurement method, platform and byte-normalized peak RSS. `recorded_rss_complete` in the generation table describes available attempted stages only. Full-generation `rss_complete` also requires a finished generation and all seven stage boundaries, so an early live run cannot accidentally claim complete memory evidence. Peak RSS is the largest recorded process peak, not the sum of independently attained peaks and not a measure of total unified GPU/system memory.

Pre-telemetry work, abrupt unfinalized attempts and missing resource records keep evidence incomplete. Historical work is never retroactively assigned zero time or memory. The native milestone report remains `report.tsv`; the analysis tables provide the detail needed to audit it.
