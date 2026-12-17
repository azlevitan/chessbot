# Chessbot handoff for Generation 7

**Gen 6 is complete.** The original Mac checkout under OneDrive was at
`aa244e9` (detached HEAD). The last observed state was `7 / 6 / selfplay`
(current generation / champion / stage), seed 0, no loop lock and no
`gen_0007` directory. Gen 7 had not started. Leave the loop stopped while
planning the [next comparison](../ROADMAP.md#generation-7-proposal).

| Saved item | Value |
| --- | --- |
| Champion | Gen 6 B, 6 × 64, 8,000 updates, batch 512, Q weight 0.10, 50/50 human and replay |
| Against Gen 5 D | 55.75% in 200 games, LLR +1.733, promoted at the cap |
| Ladder relative to Gen 0 | +288.86 Elo |
| Report | 115,597 self-play rows, final loss 2.49914, human top-1 44.26%, both anchors 1.0 |

## Before starting Gen 7

1. Recheck the original checkout, `data_store/runs/main/run.json`, loop
   lock and generation directories. Preserve any newer work and local edits.
2. Verify the installed Gen 6 files against the hashes in
   `gens/gen_0006/selection.json` and back up the run before changing models.
   Preserve the Elite pool, Gen 5 and Gen 6 trials, screens, job receipts
   and returned results outside Git.
3. Use the saved B recipe as the reference for the control. Check the new
   plan explicitly because ordinary loop defaults can differ from the trial.
   Start a development branch before editing a detached checkout.

The [Gen 6 runbook](GEN6.md) is historical. Skip all Gen 5 and Gen 6
imports, selections and loop runs. C trained for 12,000 steps and remains
in `C.pending`. Its export investigation is optional. See the
[trial results](TRAINING_RESULTS.md#generation-6-budget-comparison).

---

## Archived Gen 5 recovery instructions

The following steps describe the earlier preview and recovery process.
They are retained for an older backup. **Do not repeat them on the completed run.**

## 1. Read the Mac state first

Use Terminal in the owner's **existing** `azlevitan/chessbot` repository on
the M1 MacBook Pro (8 GB). Its `data_store` is local to that checkout under
OneDrive. Use the dedicated Python 3.11 environment even if the prompt says
`(base)`. Run the exports again in a new shell. These checks only read files.

```bash
export PY="$HOME/.venvs/chessbot/bin/python"
export RUN="$PWD/data_store/runs/main"
export ENGINE="$PWD/engine/target/release/engine"
export LOGS="$HOME/Library/Logs/chessbot"
export JOB="$LOGS/gen5-distributed"
export ZIPS="$HOME/ChessbotData/elite-zips"
export POOL="$HOME/ChessbotData/elite-16m"
export WORK="$HOME/ChessbotData/gen5-trials"
export G5="$RUN/gens/gen_0005"
export HELPER="$HOME/Downloads/gen5_mac.py"
export RESULT="$HOME/Downloads/gen5-result.json"
git status --short --branch
git rev-parse HEAD
"$PY" - <<'PY'
import json, os
from pathlib import Path
run, g = (Path(os.environ[k]) for k in ("RUN", "G5"))
state = json.loads((run / "run.json").read_text())
print({k: state[k] for k in ("current_gen", "best_gen", "stage", "resign_threshold")})
for k in ("selfplay", "train", "window", "match", "anchors"):
    print(k, state["config"].get(k))
print("Loop lock present", (run / "loop.lock").exists())
print("Gen 6 directory present", (run / "gens/gen_0006").exists())
for k in ("HELPER", "RESULT", "ENGINE"):
    print(k, Path(os.environ[k]).is_file())
for name in ("selection.json", "decision.json"):
    path = g / name
    print(name, json.loads(path.read_text()) if path.exists() else "absent")
print("G5 files", sorted(p.name for p in g.iterdir()))
for sub in ("match", "anchors"):
    print(sub, sorted(p.name for p in (g / sub).glob("*")))
PY
```

**For a pending import keep the Mac on
`a9ea98d75332f8aaee81e8ef88e4491f472fd876` through finalization.**
The Gen 5 helper checks that exact HEAD, even for a docs-only
change. A fetch leaves HEAD alone. A pull can change it. If already updated,
check the run path and preserve local edits. With a clean checkout and the
loop stopped, record the current branch and SHA. If step 2 is needed, use
`git switch --detach a9ea98d75332f8aaee81e8ef88e4491f472fd876` in that
checkout for the helper. Rebuild if the release engine is missing or stale
with `cargo build --release --locked --manifest-path engine/Cargo.toml`.
Return to the recorded branch or SHA after step 4. A fresh clone lacks the
run and changing paths breaks the recorded absolute paths. See the [archive](gen5-promotion/README.md)
if the helper is missing. Check for an active loop before making changes.
Never remove a lock to force a second process.

| Observed state on the Mac | Next action |
| --- | --- |
| `5 / 4 / selfplay`, D selected, no `match/`, `anchors/`, `decision.json` or Gen 5 `model.onnx` | Expected immediately after preview. Follow step 2. |
| D selected and both complete match blocks and both anchors from this import are present, still at Gen 5 | Skip the helper. Check the files in step 3 and resume from the saved stage. |
| `6 / 5 / selfplay` | Skip import and loop. Verify step 4. A Gen 6 directory may indicate work already started. |
| Partial import, different selection, unexpected stage or champion, or a local match already underway | Inspect files, job hashes, logs and state before proceeding. Keep existing results. Avoid mixing local and remote games. |

Here and below the state order is `current_gen / best_gen / stage`. A successful
preview already required a valid D selection. Do **not** rerun Elite conversion,
collection, planning, training, screening, selection or the Kaggle match to
finish this run.

## 2. Apply the verified results once

Only for the first row above. Keep the original JSON and the whole comparison
directory. If the download was renamed, point `RESULT` at the actual file.
Run the preview again to verify the file and checkout.

```bash
PYTHONPATH="$PWD/pipeline" "$PY" "$HELPER" "$RESULT"
```

Expect 330.988 match seconds, 80 games, 0.73125 score, `sprt_accept`,
`promoted=True`, LLR 3.8120, and `pair_counts=[1,2,11,11,15]`. A different
result needs investigation. After confirming the preview, apply once.

```bash
PYTHONPATH="$PWD/pipeline" "$PY" "$HELPER" "$RESULT" --apply
```

Expect `Imported. Resume loop.py now.` This publishes cached games only.
The helper renames the anchors and match directories separately. If interrupted
between them, preserve both the returned JSON and the partial state for recovery.

## 3. Finish only Generation 5

Before resuming, check for `match/block_00.json`, `match/block_01.json`,
`anchors/vs_random.json` and `anchors/vs_material.json` in `$G5`. Missing
blocks can cause the normal evaluator to launch local games. The following
guard checks the cached games against the returned file, allowing only the
expected translation of player paths. Run from the same Mac shell.

```bash
"$PY" - <<'PY'
import json, os
from pathlib import Path
if not __debug__:
    raise RuntimeError("Use Python without -O so checks run")
g = Path(os.environ["G5"]).resolve()
r = json.loads(Path(os.environ["RESULT"]).read_text())
assert json.loads((g / "selection.json").read_text())["candidate"] == "D"
assert len(r["blocks"]) == 2
expected = {f"match/block_{i:02}.json": (b, str(g.parent / "gen_0004/model.onnx"))
            for i, b in enumerate(r["blocks"])}
expected.update({f"anchors/vs_{p}.json": (r[p], p) for p in ("random", "material")})
assert {p.name for p in (g / "match").glob("block_*.json")} == {"block_00.json", "block_01.json"}
for name, (block, opponent) in expected.items():
    assert json.loads((g / name).read_text()) == dict(block, a=str(g / "model.onnx"), b=opponent), name
print("D and all four cached reports match the returned results.")
PY
```

After that check succeeds, run the normal loop with an **inclusive** bound.

```bash
caffeinate -i "$PY" -u pipeline/loop.py --run "$RUN" --engine "$ENGINE" --until-gen 5
```

The Mac checks the self-play import, updates resignation tracking, installs
D's verified files via `selection.json`, checks the export contract, validates
the cached blocks and rebuilds the decision. It reuses the anchors, prunes
under the run's normal policy and refreshes the reports. The loop alone
advances the generation. Never create a decision by hand.

## 4. Verify persistence and stop before Generation 6

```bash
"$PY" -m json.tool "$G5/decision.json"
column -t -s $'\t' "$RUN/report.tsv"
"$PY" - <<'PY'
import json, os
from pathlib import Path
run = Path(os.environ["RUN"])
def load(name):
    return json.loads((run / name).read_text())
s = load("run.json")
print("State", s["current_gen"], s["best_gen"], s["stage"])
print("Latest promotion", load("ladder.json")[-1])
t = load("gens/gen_0005/train.json")
print("Installed trial", t["candidate"], t["blocks"], t["q_ratio"], t["steps"])
PY
"$PY" pipeline/analyze.py --run "$RUN"
```

Expected state **6 / 5 / selfplay**, last ladder entry Gen 5 around **+248.73**
relative to Gen 0, installed trial **D / 6 / 0.1 / 4000**. Verify both anchor
scores from the report. They were not in the preview. No Gen 6 games are needed to verify it.

## What to carry into the next chat

- [Results and engineering history](TRAINING_RESULTS.md) explains the choice
  of D and the limits of the evidence. [Gen 5 runbook](GEN5.md) describes
  how to reproduce the experiment in a separate run.
- Keep `$WORK` (including `B.pending` and `screen-only-prwn369o`), `$JOB`,
  `$POOL`, original ZIPs, `$RESULT` and the local run. The job receipts and
  remote result carry timings the loop cannot reconstruct. Do not commit
  private models, game archives, run directories or logs.
- For review, use `$RUN/analysis/{generations,training,training_attempts,selfplay,matches,match_games,stage_summary,processes}.csv`,
  `diagnostics.json`, the Gen 5 decision and `distributed.json`. Also check
  `$WORK/D/train.json`, the trial histories and diagnostic screens.
  [Analysis guide](RUN_ANALYSIS.md)
- **Next experiment** after verifying the champion is the
  [Generation 6 comparison](../ROADMAP.md#generation-6-experiment). Ordinary
  training will not carry D's external pool, Q ratio or sampling override
  forward. A new job needs a fresh directory and a published worker revision.
