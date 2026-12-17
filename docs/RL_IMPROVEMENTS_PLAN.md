# Learning-process improvements from Sutton & Barto

**Status: implemented, opt-in, not yet tested in play.** Settings are in
[SPEC §10](../SPEC.md#optional-learning-settings) and suggested trials are in
the [roadmap](../ROADMAP.md#learning-process-experiments).

This plan turns seven suggestions drawn from *Reinforcement Learning: An
Introduction* (2nd ed.) into opt-in pipeline features. Each one is a single
variable that a Gen 6+ trial can test against a frozen control.

## Ground rules

1. **Nothing changes unless asked.** Every feature is off by default. With the
   new keys absent, self-play bytes, sampler streams, losses and match
   schedules stay exactly as they are now.
2. **The live run is safe.** The new configuration keys are **not** added to
   `pipeline/config.DEFAULTS`. Otherwise `normalize_config` would add them to
   every saved config, and the frozen Gen 5 plan's `install_selection` check
   (`plan["config"] == normalize_config(state["config"])`) would fail. Keys
   are validated only when present. The Mac stays pinned to `a9ea98d` for
   Gen 5 ([handoff](HANDOFF.md)).
3. **The binary sample format stays the same.** The 492-byte record is
   untouched. New per-game metadata goes in the JSON sidecar, which readers
   already accept as a superset.
4. **One variable per trial.** The comparison recipes (item 6) set each
   feature independently, so the D settings remain the control.

## 1. Multi-step (λ-return) value targets (Ch. 7, Ch. 12)

**Today:** WDL target = `(1-q)·onehot(z_t) + q·softq(root_q_t)`. It mixes the
noisy full-game result with the search value of the *same* position and never
bootstraps from a later position.

**Change:** replace `onehot(z_t)` with a λ-return computed in WDL space over
the same game, then apply `q_ratio` on top as before.

```
T_{n-1} = onehot(z_{n-1})                     # last searched position
T_t     = flip((1-λ)·softq(q_{t+1}) + λ·T_{t+1})
flip([L, D, W]) = [W, D, L]                   # change side-to-move perspective
target_t = (1-q_ratio)·T_t + q_ratio·softq(q_t)
```

The recursion is linear, so `T_t` is a proper distribution. With λ = 1 it
equals `onehot(z_t)`. The weight that row *t* places on the true outcome is
`λ^(n-1-t)`, which item 7 records.

- **Engine:** the self-play sidecar gains `game_samples`, the number of
  samples each game wrote, in order. Their sum must equal `samples`.
- **Legacy chunks:** every game started from the initial position, so
  boundaries are recovered from rows that encode the start position with
  halfmove clock 0 and all castling rights. A real game cannot return there
  with a zero clock, because the knight moves needed to return don't reset it.
  The recovered count must equal the sidecar's `games`. If it doesn't, the
  chunk fails with a clear error. Opening-book games (item 5) always carry
  `game_samples`.
- **Trainer:** `--value-lambda L` (default 1.0 = legacy path, no extra
  work). Targets are precomputed per self-play chunk (12 bytes/row, about
  12 MB per million rows). Human chunks keep one-hot targets, because their
  `q_value` already equals the result.
- **Pipeline:** optional `train.value_lambda`.
- **Tests:** recursion against a hand-computed 3-ply game; λ=1 equals one-hot;
  legacy boundary recovery on a uniform self-play chunk; mismatch error.

## 2. Per-source value-loss weights (§5.5, §11.3)

**Today:** one sampling weight per source governs both heads.

**Change:** `--source-value-weights w0,w1,...` (one per `--source`, default
all 1.0) multiplies each row's WDL loss term. The loss is averaged over the
batch size, not the weight sum, so self-play value gradients keep their
scale. The policy loss is unchanged. Optional pipeline key:
`window.supervised_value_weight` (default 1.0).

- **Tests:** weight 0 removes human rows from the WDL gradient; all-ones
  equals the legacy loss bit-for-bit.

## 3. Recency-weighted replay (§2.5)

**Today:** all rows in the four-generation window are equally likely.

**Change:** optional `window.recency_decay` = d in (0, 1]. When it is
present and below 1, `select_window` returns one self-play source per
generation. Generation weight ∝ `rows_g · d^age`, normalized to the
self-play share. With d = 1 or the key absent, the single-source layout (and
therefore the exact RNG stream) is preserved. Trials use the same helper on
their frozen replay list.

- **Tests:** weights for a three-generation window; absent key → old output.

## 4. Prioritized replay by search surprise (§8.4–8.6)

**Change:** before training, score every row of the self-play sources with
the *initial* network:

```
priority_i = KL(π_visits || p_net) + |E_net[v] - z|
p_i = (1-m)/N + m · priority_i^α / Σ priority^α     # m = mix, keeps every row reachable
w_i = (N·p_i)^(-β) / max_j (N·p_j)^(-β)             # importance-sampling correction (§5.5)
```

- **Trainer:** `--priority-alpha α` (0 = off, the default), `--priority-mix m`
  (default 0.5), `--priority-beta β` (default 1.0), `--priority-sources
  i,j,...` (indices of prioritized sources). The sampler draws from a
  precomputed CDF per prioritized source. Each row's IS weight multiplies its
  whole loss. The priority digest, scoring time and summary statistics go in
  `train.json`.
- **Pipeline:** optional `train.priority = {"alpha", "mix", "beta"}`.
  Prioritization applies to all self-play sources.
- **Cost:** one forward pass over the replay rows, roughly a quarter of a
  4,000-step run at the current window size. It is recorded so trials can
  compare at equal time.
- **Tests:** a sampler with priorities reproduces target frequencies; IS
  weights are ≤ 1 and equal 1 for uniform priorities; α = 0 leaves the
  stream unchanged.

## 5. Exploring starts from a training-only opening book (§5.3)

**Change:**

- New `engine/data/selfplay_openings.txt`, built reproducibly by
  `engine/data/build_selfplay_book.py` from the same pinned Lichess
  chess-openings TSVs. It keeps balanced positions after 4–8 plies, not in
  check, and excludes **every** position in the promotion book
  (`openings.txt`) and benchmark book (`benchmark.txt`).
- `engine selfplay --opening-book FILE --opening-fraction F`. Each game draws
  one extra `f32` after the playthrough draw, only when a book is given.
  Below `F`, it plays a uniformly chosen line without search (those plies
  produce no samples) and then self-plays normally. The engine refuses a book
  that contains any evaluation-book position.
- The sidecar records `opening_book` (SHA-256), `opening_fraction` and
  `opening_games`.
- **Pipeline:** optional `selfplay.opening_book` and
  `selfplay.opening_fraction` are passed by the loop and distributed workers,
  and checked in chunk validation.
- **Tests:** fraction 0 with no book gives byte-identical chunks; fraction 1
  starts every game from a book line; overlap rejection; sidecar fields.

## 6. Bandit racing for challenger selection (Ch. 2)

**Change:**

- `pipeline/racing.py` implements successive elimination. Each round, every
  surviving candidate plays a block of colour-swapped benchmark pairs against
  a common control, on fresh openings. Pair scores give a mean and a
  confidence bound (the pentanomial interval from `paired.py`). A candidate is
  dropped when its upper bound falls below the best lower bound. The race
  stops at one survivor or when the budget runs out. Survivors are then chosen
  in the order given, so listing cheaper budgets first implements "prefer the
  shorter budget when the gain is unclear".
- `experiment.py race --control A --candidates B C D` runs it on the
  benchmark book, saves each block (resumable) and writes `race.json`.
  Screening only; no promotion decision.
- **Comparison recipes:** `experiment.py plan --recipes FILE` freezes
  arbitrary named trials (`blocks`, `q_ratio`, `human: base|extra`, `steps`,
  `value_lambda`, `supervised_value_weight`, `recency_decay`, `priority`).
  Legacy plans without recipes keep the A–D table and signatures.
- **Tests:** elimination logic with a scripted fake match, budget stop,
  cost-order tie-break, resume from saved blocks, recipe freeze and receipt.

## 7. Outcome anchoring and drift alarm (§16.1–16.2)

**Change:**

- The trainer reports `outcome_weight` (the mean weight on the true outcome,
  `λ^(n-1-t)·(1-q_ratio)`, over self-play rows). It refuses to train when
  this falls below `--min-outcome-weight` (default 0.1, checked only when
  λ < 1).
- Baseline (step 0) evaluation of the self-play holdout is added. The final
  `train.json` gains `value_drift` with baseline/final Brier for the human
  validation set and the self-play holdout. It sets `alarm: true` when either
  worsens by more than `--drift-tolerance` (default 0.01). The trainer prints
  a warning. `experiment.py` reports alarms during training and racing.
- **Tests:** guard refuses a low anchor; alarm fires on a synthetic
  regression; legacy runs still write the record.

## Verification done

- Engine, training and pipeline suites pass, with new tests in
  `engine/tests/selfplay_openings.rs`, `engine/src/selfplay/openings.rs`,
  `training/tests/test_learning_options.py`, `pipeline/tests/test_learning.py`
  and `pipeline/tests/test_racing.py`.
- `ci_tiny` was run for two generations on the original commit and on this
  change, without the new keys. Self-play chunks, the Gen 2 ONNX weights,
  every training loss and the promotion decision were identical. Match block
  files differed only in absolute model paths. Sidecars gained only
  `game_samples`.
- `ci_tiny` was run for two generations with every option enabled. Book
  starts, per-generation replay sources, value weights, priorities and the
  drift report all reached `train.json` and the chunk sidecars.

## Order of work

1. Engine: `game_samples` sidecar, opening-book self-play, training book.
2. Training: target augmentation (items 1, 2, 4, 7), loss weights,
   prioritized sampler, drift report.
3. Pipeline: config validation, recency window, loop and distributed flags,
   recipes, racing.
4. Documentation: SPEC, ROADMAP, README links. Then a full test run and an
   end-to-end CPU smoke run with every feature on.
