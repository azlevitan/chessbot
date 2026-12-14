# Run self-play on a Mac, Colab and Kaggle

The Mac owns the run and all training, export, evaluation and promotion decisions.
Each worker plays whole games against itself with the same incumbent network.
The only transfers are a private input ZIP and a cumulative results ZIP per remote
worker. No public dataset, repository token, shared filesystem or network service
is needed. GPU access, session duration and speed vary by host.

The commands below target an unstarted Generation 4 after Generation 3 was
rejected. Start in the repository on the Mac with the existing virtual environment.
Run each step only after the previous command succeeds. Leave `pipeline/loop.py`
stopped until the import succeeds.

## 1. Prepare one job on the Mac

First fetch the code and build the normal Mac engine.

```bash
git fetch origin
git switch --track origin/codex/distributed-selfplay
cargo build --release --locked --manifest-path engine/Cargo.toml
```

If you already have the local branch, use `git switch codex/distributed-selfplay`.
Keep the same checkout and engine until you finish the job. Set the paths below
again if you open a new Terminal.

```bash
export PY="$HOME/.venvs/chessbot/bin/python"
export ENGINE="$PWD/engine/target/release/engine"
export RUN="$PWD/data_store/runs/main"
export JOB="$HOME/Library/Logs/chessbot/gen4-distributed"
```

The job directory must be new. This step takes the run lock briefly, reads the
current state and incumbent model, then creates `plan.json` and `job.zip` outside
the run. It leaves the saved configuration and generations unchanged.

```bash
"$PY" pipeline/distribute.py prepare --run "$RUN" --job "$JOB" \
  --workers mac colab mac kaggle
open "$JOB"
```

Confirm **Generation 4 from incumbent 2**. The repeated `mac` gives it two
turns in each group of four chunks. Start just **one** worker per name.

| Worker | Provider | Chunks | Games | Output in the job folder |
| --- | --- | ---: | ---: | --- |
| Mac | CoreML as configured | 12 | 600 | `mac-<id>.zip` |
| Colab | CUDA | 6 | 300 | `colab-<id>.zip` |
| Kaggle | CUDA | 6 | 300 | `kaggle-<id>.zip` |

This first split keeps half the games on the known machine and limits exposure to
either remote session. It preserves 50 games per chunk, 400 simulations, parallelism
32 and a physical batch of 32. The plan controls seed ranges and worker assignments.
If you know only one remote GPU is available **before preparing**, use
`--workers mac mac colab` or `--workers mac mac kaggle` for a 16/8 split.
After preparation, keep that plan and use the recovery steps for unavailable workers.

## 2. Launch the Mac worker now

```bash
caffeinate -i "$PY" -u pipeline/distribute.py worker \
  --bundle "$JOB/job.zip" --worker mac --out "$JOB" --engine "$ENGINE"
```

Leave the lid open and the Mac plugged in. You can set up the other workers
while this runs. Append `--limit 1` for a one-chunk trial. Rerun without that
option to continue. The checkpoint is replaced after each completed chunk.

## 3. Launch the notebook workers in parallel

Keep the working notebooks, datasets, inputs and outputs private. Upload only
your own `job.zip`. It contains the incumbent ONNX weights and a plan with
settings, identifiers and hashes. The training checkpoint, game database and
run directory stay on the Mac. Anyone with the ZIP can use the model. Never run
a third-party job or import someone else's output. Checksums detect errors but
cannot authenticate the sender.

**Colab**

1. Open [Colab](https://colab.research.google.com/), choose **File → Upload notebook**
   and select [notebooks/Colab.ipynb](../notebooks/Colab.ipynb) from your checkout.
2. Select **Runtime → Change runtime type** and choose a GPU such as a T4.
3. Run all cells. Select `job.zip` from the Mac job folder at the upload prompt.
4. Save the final `colab-<id>.zip` download. You can also download it from
   `/content/chessbot-results` in the Files pane.

**Kaggle**

1. Create a [private notebook](https://www.kaggle.com/code) and import
   [notebooks/Kaggle.ipynb](../notebooks/Kaggle.ipynb) with **File → Import Notebook**.
2. Select an NVIDIA GPU under **Accelerator** and enable **Internet**.
3. Use **Add Input → Upload** to attach just `job.zip` as a **private** dataset.
   The notebook recognizes the ZIP or its expanded `model.onnx` and `plan.json`.
4. Run all cells. Download `kaggle-<id>.zip` from `/kaggle/working` in the Output pane.

Both notebooks fetch the public source at the exact job commit, build Rust and
install a private ONNX Runtime GPU wheel. The first build needs Internet. Check
the output for `"cuda_verified":true`, seven passing batches and a summary with
`"pass":true` before trusting GPU timings. The Rust diagnostic profiles a
convolution on CUDA and compares both output heads against CPU. Some operators
can still run on CPU. TF32 is off. A failed check stops the notebook worker.
Do not relax tolerances or change the Mac's model.

The results ZIP on each host grows after every completed chunk. **A runtime
reset can erase the entire local disk.** Download interim copies during long
runs. Interrupting midway through a chunk loses that chunk's progress. Keep the
latest complete archive from each worker with its original name. Browsers may
automatically expand ZIPs or add `(1)` to a repeated download. Preserve the ZIP
and restore its original filename as printed by `prepare`.

## 4. Validate and import on the Mac

When workers finish, put both downloaded result ZIPs directly in `$JOB` beside
the Mac ZIP. Preview the import.

```bash
"$PY" pipeline/distribute.py collect --job "$JOB" --run "$RUN" \
  --supervised-weight 0.5
```

Expect `Verified 24/24 chunks. Missing: []` and a supervised weight of `0.5`.
If any are missing, see recovery below. Apply once, then start the generation
loop **only if the import succeeded**.

```bash
"$PY" pipeline/distribute.py collect --job "$JOB" --run "$RUN" \
  --supervised-weight 0.5 --apply &&
caffeinate -i "$PY" -u pipeline/loop.py \
  --run "$RUN" --engine "$ENGINE" --until-gen 4
```

The import saves `$JOB/run-before.json`, sets the supervised sampling probability
for Generation 4 only and publishes validated chunks in the normal self-play
directory. The loop checks the incumbent and imported files before reuse,
updates the resignation threshold once, trains from Generation 2, exports and
plays the usual match. The 200-game cap is unchanged. The 50/50 recommendation
refers to sampled positions over the entire replay window and supervised source.
The [Generation 5 experiments](../ROADMAP.md#generation-5-experiments) call for
setting that weight again when preparing the next training comparison.

```bash
"$PY" -m json.tool "$RUN/gens/gen_0004/decision.json"
column -t -s $'\t' "$RUN/report.tsv"
```

`gens/gen_0004/distributed.json` records the plan, imported chunk times, providers
and any indices assigned to local recovery. `selfplay_secs` can be `NA` because
the loop did not measure the imported work. Parallel worker times overlap.
Compare wall time from the first worker start to the last worker finish separately.

## Recovery

- **Interrupted worker with its disk still available** — rerun the same worker
  command or notebook worker cell. It verifies the existing ZIP and skips completed
  work. Keep only one active session per name.
- **Lost or unavailable GPU** — retrieve its latest checkpoint if possible. Stop
  workers before applying a partial import. Leave unavailable outputs absent.
  Preview as above. If the missing indices are expected and at least one chunk
  passed validation, run the commands below. The Mac loop plays just the missing
  chunks, then continues training. Late ZIPs cannot be added after import.

```bash
"$PY" pipeline/distribute.py collect --job "$JOB" --run "$RUN" \
  --supervised-weight 0.5 --apply --fill-local &&
caffeinate -i "$PY" -u pipeline/loop.py \
  --run "$RUN" --engine "$ENGINE" --until-gen 4
```

- **Invalid ZIP** — download a clean copy or move the invalid file outside the
  job folder and preview again. `--fill-local` never bypasses validation.
- **Stale plan, model or run** — check the branch, job folder, run and generation.
  Do not force an import, overwrite a generation, or edit the plan.
- **Interrupted after import** — resume only `pipeline/loop.py` with the same
  arguments. No second import is needed.

## Linux build details

The notebooks call `pipeline/notebook_gpu.py` on x86-64 Linux. It uses Rust
1.92 or newer, `onnxruntime-gpu==1.24.4`, CUDA 12 and cuDNN 9. It looks for
existing GPU libraries first, then installs missing dependencies in an isolated
directory if required. A compatible NVIDIA driver is supplied by the host.
The build uses `--locked --release --no-default-features --features cuda`
and dynamically links the wheel's shared library and provider plugins.
The normal Mac build retains its existing ONNX Runtime API. Explicit CUDA is
a worker option. The coordinator's saved CoreML setting stays in place.
