# Generation 5 promotion on Kaggle

**The match already ran.** Use the [handoff](../HANDOFF.md) to check or
finish the Mac import, and the [results](../TRAINING_RESULTS.md#promotion-evidence)
to check the score. This archive records the single-job procedure used
outside the repository. The current [promotion workflow](../GEN6.md#4-run-one-promotion-on-kaggle)
uses a different job format. Keep these Gen 5 files separate.

## Archived files

These are text copies of the exact helper and notebook supplied for the
experiment, preserved for recovery. They contain no models or game data.

| File | SHA-256 |
| --- | --- |
| [gen5_mac.py.txt](gen5_mac.py.txt) | `10a324c9892f9c95454a8562fe9fc1f7ca31ee68c6becbbc680e2bd821187835` |
| [Gen5-Kaggle.ipynb.txt](Gen5-Kaggle.ipynb.txt) | `55f31bd717aa603d5e00f1205c98a0c05f281f180ea2f4678c9b9c808648be9b` |

The Mac copy was `~/Downloads/gen5_mac.py`. To recover a missing copy,
save the linked text as `gen5_mac.py` outside the checkout. If these docs are
on a fetched Git ref, use `git show <ref>:docs/gen5-promotion/gen5_mac.py.txt`
to read it without changing HEAD. Confirm the hash with
`shasum -a 256 "$HELPER"`. Use normal Python with assertions enabled.

Both files pin **a9ea98d75332f8aaee81e8ef88e4491f472fd876**. The helper
expects the repository root as the working directory, `data_store/runs/main`,
`~/ChessbotData/gen5-trials`, the D receipt and selection, and state
`5 / 4 / selfplay`. Its paths are hard-coded. Changing shell variables
cannot redirect it to another run. Never use this helper for Gen 6.

## What ran

1. After selecting D and before `loop.py`, the owner ran
   `PYTHONPATH="$PWD/pipeline" "$PY" "$HELPER"` on the Mac. It took the loop
   lock and checked selection, configuration, distributed inputs and revision.
   The private dataset contained only `D.onnx`, `G4.onnx` and `gen5-job.json`
   from `$WORK/promotion/`. Job fields were `opts`, `anchors`, `revision` and
   ordered model SHA-256 hashes in `models`. No training checkpoint was needed.
2. A private Kaggle notebook with Internet and an NVIDIA GPU located the
   single job file under `/kaggle/input`, fetched the pinned source, built
   the CUDA engine and checked both models' digests and CPU/CUDA parity.
   For background execution use **Save Version → Save & Run All (Commit)**.
   A new commit reruns the notebook. This one-off version has no durable
   partial-block resume across lost sessions.
3. The notebook called [evaluate.evaluate](../../pipeline/evaluate.py)
   with CUDA options directly. The regular evaluator CLI at this revision
   only offers auto, CPU and CoreML. The Rust match command supports CUDA.
   The notebook ran anchors against random and material after acceptance.
4. Output was `/kaggle/working/gen5-result.json`. For a completed version,
   select that version's **Output** and download the file or **Download All**.
   In a live notebook, change directory to `/kaggle/working` and display
   `IPython.display.FileLink("gen5-result.json")`. Preserve the original JSON.
   It contains `job`, `verified`, `match_secs`, an ordered `blocks` array and,
   on acceptance, `random` and `material` reports. The printed decision alone
   cannot replace it.
5. The Mac compared the job and model hashes, replayed the block reports
   through the evaluator with a disabled engine, checked the stopping point
   and validated both anchors. The preview recomputed the decision in a
   temporary directory. With `--apply`, the helper rewrites the two player
   paths for local cache checks and publishes the reports. It never writes
   `run.json` or a persistent `decision.json`. The normal loop does that.

Only use results from the owner's own private job. Integrity checks cannot
authenticate the remote machine. The returned `verified` field contains hashes.
CUDA profiling output is separate. Retain the notebook version and logs. The Mac
stage ledger describes cache reuse, so use the remote result for elapsed time.
See the [Gen 6 implementation plan](../../ROADMAP.md#generation-6-experiment)
for the replacement.
