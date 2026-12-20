# Engine and training specifications

Sections 1–10 cover the current engine and training pipeline. Section 11
describes the planned UCI extensions. [Build instructions](README.md)

## 1. Canonical Perspective & Move Indexing (`4,168` Action Space)
All boards and moves are canonicalized relative to the **side to move** (`us` vs `them`).
- If `side_to_move == Color::Black`, mirror every square vertically (`sq_idx ^ 56`) before encoding planes or move indices.
- **Move indices (`0..4168`)**
  Given canonical `from_sq` (`0..63`) and `to_sq` (`0..63`):
  1. For moves without promotion and queen promotions, use
     `index = from_sq * 64 + to_sq` (indices `0..4095`).
  2. For underpromotions (`Knight = 0`, `Bishop = 1`, `Rook = 2`), the pawn starts on the seventh rank (`from_sq` in `48..=55`).
     - `from_file = from_sq % 8` (`0..7`)
     - `delta = (to_sq % 8) as i32 - (from_file as i32) + 1` (`0` for left capture, `1` for straight, `2` for right capture)
     - `index = 4096 + (from_file * 9) + (delta as usize * 3) + promo_idx` (indices `4096..4167`).
- **Castling** uses the king's destination square (`e1g1` or `e1c1` in canonical coordinates). This matches UCI and python-chess. `move_mapper.rs` converts from cozy-chess's internal king-captures-rook form.
- **Decoding needs the board:** a Queen promotion shares `from*64+to` with no other legal move, but its index is indistinguishable from a non-promotion without context. `index_to_move(&Board, idx)` attaches `Promotion::Queen` when the piece on `from` is a pawn landing on the last rank.
- **Illegal move masking:** MCTS computes softmax over legal moves only. The training loss masks logits outside the stored policy slots to `-1e9` before softmax, including moves dropped by the 64-slot rule in §3.

## 2. Input Tensor Schema (`18 x 8 x 8` Float32 Planes)
Constructed in Rust from a `18 * 64` flat array:
- Planes `0..=5`: `us` pieces (`Pawn, Knight, Bishop, Rook, Queen, King`). `1.0` if present on square, else `0.0`.
- Planes `6..=11`: `them` pieces (`Pawn, Knight, Bishop, Rook, Queen, King`), already vertically flipped if Black is to move.
- Plane `12`: `us` kingside castling right (all `1.0` if the *right* is held — not whether castling is legal this move — else `0.0`).
- Plane `13`: `us` queenside castling right.
- Plane `14`: `them` kingside castling right.
- Plane `15`: `them` queenside castling right.
- Plane `16`: En passant target square (`1.0` on the canonical target square if available, else `0.0`).
- Plane `17`: Halfmove (50-move rule) clock normalized as `halfmove_clock as f32 / 100.0`.

## 3. Shared Binary Training Sample (`#[repr(C, packed)]`)
Written by Rust (`engine`) and read via `np.memmap` in Python (`training`). Total size: **492 bytes per sample** (little-endian).

~~~rust
#[repr(C, packed)]
pub struct SparsePolicyEntry {
    pub move_idx: u16, // 0..4167 (u16::MAX = unused padding slot)
    pub prob: f32,     // MCTS visit probability (or 1.0 for supervised played move)
}

#[repr(C, packed)]
pub struct TrainingSample {
    pub bitboards: [u64; 12],             // 96 bytes: Planes 0..11 packed as 64-bit integers
    pub castling_and_ep: u8,              // 1 byte: bit0 = us K, bit1 = us Q, bit2 = them K, bit3 = them Q, bit4 = has_ep
    pub ep_square: u8,                    // 1 byte: canonical ep target square (40..47 when has_ep, else 0)
    pub halfmove_clock: u8,               // 1 byte: clamped to 0..100
    pub outcome_wdl: u8,                  // 1 byte: 0 = Loss, 1 = Draw, 2 = Win (from `us` perspective)
    pub q_value: f32,                     // 4 bytes: MCTS root evaluation in [-1.0, 1.0]
    pub policy: [SparsePolicyEntry; 64],  // 384 bytes: legal moves & probabilities
    pub num_legal_moves: u32,             // 4 bytes: Number of active entries in `policy`
}
~~~

**Policy slot rules:**
- Every legal move is written (prob `0.0` for unvisited / unplayed moves), so the active entries are the exact legal-move mask for the loss.
- Unused slots are `{ move_idx: u16::MAX, prob: 0.0 }`.
- If a position has more than 64 legal moves, keep the top 64 by prob (ties → lower `move_idx`) and renormalize the kept probs to sum to 1. `num_legal_moves` is then 64 (entries written), not the true legal count.
- Active entries are written sorted by ascending `move_idx`.

*Note for Python reader:* Unpack the 12 `uint64` bitboards into `(12, 8, 8)` `float32` planes using bitwise shifts `((bb >> sq) & 1)` inside `__getitem__` so disk storage stays compact.

## 4. Neural Network & ONNX Contract
- **Architecture:** `SE-ResNet-6x64` by default. Checkpoints identify the trunk as `se-resnet-6x64` or `se-resnet-8x64`. The depth trial appends two blocks with zero scale and bias on the final batch normalization of each residual branch. Before training it checks both heads for exact identity on a CPU validation batch.
  - Stem: `Conv2d(18, 64, kernel_size=3, padding=1, bias=False)` -> `BatchNorm2d(64)` -> `ReLU`
  - Trunk: 6 or 8 Residual Blocks, each with two `3x3` conv layers (64 channels) + Squeeze-and-Excitation (reduction ratio 4).
  - Policy Head: `Conv2d(64, 32, kernel_size=1)` -> `BN` -> `ReLU` -> `Flatten` -> `Linear(32*64, 4168)` outputting `policy_logits`.
  - Value (WDL) Head: `Conv2d(64, 8, kernel_size=1)` -> `BN` -> `ReLU` -> `Flatten` -> `Linear(8*64, 64)` -> `ReLU` -> `Linear(64, 3)` outputting `wdl_logits` (`[Loss, Draw, Win]`).
- **ONNX Export Contract:**
  - Opset: `17`
  - Input name: `"input_planes"`, shape `[batch_size, 18, 8, 8]`, type `float32`
  - Output 0 name: `"policy_logits"`, shape `[batch_size, 4168]`, type `float32`
  - Output 1 name: `"wdl_logits"`, shape `[batch_size, 3]`, type `float32`
  - Dynamic axis `0` (`batch_size`) on all inputs and outputs.
  - **Export parity (CPU PyTorch vs CPU ONNX Runtime):** reject nonfinite outputs and shape mismatches. For the seeded random-input stress cases (batches 1 and 7), compare each raw logit using `abs(onnx - reference) <= 1e-4 + rtol * abs(reference)`. Use `3e-6` for synthetic policy logits and `1e-6` for WDL. The relative term applies only to the individual logit. Both heads' softmax probabilities must also agree within an absolute `1e-5`. [Phase 9.1 calibration](docs/PHASE9_1.md#calibration-and-audit)
  - Bootstrap, loop exports and comparison trials additionally supply held-out Rust chunks with `export_onnx.py --parity-source PATH`. Check up to 64 evenly spaced distinct positions across the complete source, at batches 1, 7 and 32 (repeat selected positions to fill small or partial batches), keeping the stricter raw-logit absolute `1e-4` bound (no relative term). Compare policy probabilities after legal-move masking and WDL probabilities within `1e-5`. Read samples lazily through the existing chunk decoder. Rust encodes positions. Any failed check prevents publication of that export. The CLI disables NNPACK during the reference comparison, exports with explicit batch normalization, and disables ConvBNFusion in the ORT comparison. The engine also disables ConvBNFusion.
- **Rust `ort` (`=2.0.0-rc.15`) Session Initialization:**
  - Initialize an ONNX Runtime environment once per process and share it across sessions. On macOS, `--ep auto` and `--ep coreml` request CoreML and allow ONNX Runtime to fall back to CPU. [Linux CPU build instructions](README.md#run-a-smoke-test)
  - Linux CUDA workers use the optional `cuda` feature with `--no-default-features`, ONNX Runtime API 24 and an explicit `--ep cuda`. Registration errors are fatal. The notebook worker profiles a CUDA convolution and checks CPU parity (§8) before self-play.

## 5. MCTS Search Formula (PUCT)
- Scalar value from `wdl_logits`: after Softmax `[p_loss, p_draw, p_win]`, compute `v = p_win - p_loss` in `[-1.0, 1.0]`.
- At node `s`, pick legal child action `a` maximizing:
  `Q(s, a) + c_puct * P(s, a) * sqrt(N(s)) / (1 + N(s, a))`
  where `c_puct = 1.5`, and `Q(s, a)` is negated when backing up between alternating sides to move.
- **First Play Urgency (FPU, Task 7.1):** For an unvisited child, use `Q = 0.0` at the root and `Q = (-parent_edge_q - 0.25).clamp(-1.0, 1.0)` elsewhere. The edge into the current node is scored from its parent's side to move, so negation converts it to the current side's perspective. Visited children use their measured Q.

## 6. Sample Chunks & Sidecars
A **chunk** is a plain `.bin` file of back-to-back §3 `TrainingSample` records — no header, so §3 readers (`open_samples`, `ReplayBuffer`) work unchanged. Metadata lives in a JSON **sidecar** with the same stem (`chunk_000042.bin` ↔ `chunk_000042.json`).
- **Naming:** `chunk_{index:06}.bin` inside a chunk directory; `index` starts at `0` and is dense.
- **Atomic write order (Rust writer):** write `<stem>.bin.tmp` → flush + `sync_all` → rename to `<stem>.bin` → write `<stem>.json.tmp` → rename to `<stem>.json`.
- **A chunk is complete** when `<stem>.json` exists and `size(<stem>.bin) == json.samples * 492`. Readers ignore incomplete chunks and every `*.tmp` file. A writer about to produce index `i` first deletes any stale `chunk_i.bin`, `chunk_i.bin.tmp`, and `chunk_i.json.tmp`.
- **Sidecar schema** (`format` is always `"chessbot-chunk-v1"`; extra keys allowed, readers ignore them):
~~~json
{ "format": "chessbot-chunk-v1", "kind": "selfplay", "samples": 7421, "games": 50,
  "model": "data_store/runs/main/gens/gen_0003/model.onnx",
  "seed": 3001000, "sims": 200, "max_plies": 512, "temp_plies": 30,
  "results": { "white": 12, "black": 10, "draw": 28 },
  "terminations": { "checkmate": 18, "resign": 4, "rule_draw": 3, "repetition": 9,
                    "insufficient_material": 6, "ply_cap": 10 },
  "resign": { "threshold": -0.95, "consecutive": 3, "playthrough_games": 5, "false_positives": 0 } }
~~~
~~~json
{ "format": "chessbot-chunk-v1", "kind": "pgn", "samples": 262144, "games": 3120,
  "source": "lichess_elite_2025-01.pgn", "first_game": 2000 }
~~~
- Uniform self-play records `"model": "uniform"`. PGN input from stdin records `"source": "-"`.
- Self-play sidecars also list `"game_samples"`, the number of samples each game wrote in game order. They sum to `samples`. Chunks written before this field existed are read by detecting rows that encode the start position with halfmove clock 0 and all castling rights. A chunk made with a training book (§7) adds `"opening_book"` (SHA-256 of the book file), `"opening_fraction"` and `"opening_games"`, and must list `game_samples`.
- Selfplay game `i` (0-based within one `engine selfplay` call) uses RNG seed `seed + i`. The loop picks `seed = 1_000_000 * gen + 1_000 * chunk_index + config.seed` (§10), so `games_per_chunk <= 1000`.
- Games are written in game-index order (a finished game waits in memory until all lower-index games are written). Each game's RNG stream is independent of `--parallel`. Exact byte equality across batch sizes is tested with the uniform evaluator. Neural-network results can depend on provider and batch shape.

## 7. Self-Play Policy
- **Noise:** Root Dirichlet `alpha = 0.3`, `eps = 0.25`, mixed into the root children's priors once per move: right after the root is expanded, or right away if the root is already expanded because of tree reuse.
- **Simulations:** `--sims N` means `N` *new* playouts per move. With tree reuse, the root may already hold visits. The policy target is the visit share over **all** root child visits (reused + new), written for every legal move (0.0 if unvisited). §3 slot rules apply.
- **Temperature schedule:** For plies `0 .. temp_plies-1` (default `30`), the move is sampled in proportion to root child visits (τ = 1). From ply `temp_plies` on, the most-visited child is played (ties → higher prior, then lower canonical move index).
- **Tree reuse:** After a move is played, the chosen child's subtree is compacted into a fresh arena (still ≤ 65,536 nodes) and becomes the next root. The noise from the earlier move is not carried forward: non-root priors are always clean network priors.
- **Training opening book (optional):** `--opening-book FILE --opening-fraction F` (both or neither). The book uses the §9 line format. The engine refuses a book in which any line passes through a final position of the promotion book (`openings.txt`), benchmark book (`benchmark.txt`) or confirmation book (`confirmation.txt`). With a book, each game draws a second `f32` straight after the playthrough draw. Below `F`, it plays a uniformly chosen line without search: those plies write no samples, and the sampling-temperature and ply-cap counts start after them. Without a book the RNG stream and sample bytes are unchanged. The bundled `engine/data/selfplay_openings.txt` is rebuilt by `engine/data/build_selfplay_book.py` from the same pinned Lichess sources as the match books.
- **Termination:** checkmate; stalemate / 50-move (`GameStatus::Drawn`); threefold repetition (by `Board::hash()` over the game history); insufficient material (K v K, K+minor v K); `max_plies` (default `512`) → draw; resignation (below).
- **Resignation:** A side resigns when its own `root_q < resign_threshold` on `resign_consecutive` (default `3`) of its own moves in a row. Resignation is disabled when `threshold <= -1.0`. Each game draws one `f32` from its RNG at game start (before any search); if it is `< resign_playthrough` (default `0.1`), the game is a *playthrough* game: it never resigns, but records the first side that would have resigned. A playthrough game where that side did **not** lose counts as a *false positive*. Labels always use the real final result. A resigned game is a loss for the resigner (`outcome_wdl` from each side's perspective, as in §3).
- **Outcome back-fill:** Every sample of a game gets `outcome_wdl` from the final result relative to that sample's side to move, and `q_value` = that ply's MCTS `root_q`.
- **Live CLI progress:** `engine selfplay` prints a heartbeat on stderr every 5 seconds, beginning before model loading. It reports the current phase, completed games (including finished games waiting for earlier game indices), emitted games, active/waiting counts, actual played moves, the oldest game's move count, attempted evaluator calls, successful evaluator input positions, the current batch size, and elapsed/in-flight/time-since-progress seconds. A single small watchdog thread can report while model loading or an evaluation is blocked. Reporting consumes no RNG and does not change sample bytes, game order, search limits, or training sidecars. The CLI reports completion after the chunk binary and JSON are published; failures receive an explicit failed phase.

## 8. Batched Search & Benchmark
- **Batch size `B`** (`SearchLimits.batch`, default `1`). With `B = 1`, the same evaluator must produce the pre-batching visit counts.
- **Visit accounting:** Initial root expansion counts as one simulation, preserving Task 7.1's golden baseline. On a fresh, expanded tree, `root.visits == simulations` and every expanded node (root included) has `visits == 1 + sum(child.visits)`. Thus 400 simulations give 399 root-child visits. Pending virtual losses are excluded from completed simulations and fully removed before returning a result.
- **Virtual loss:** When a leaf is selected for evaluation, every node on its path (root excluded) gets `visits += 1` and `value_sum -= 1.0` (a loss from the perspective of the side that chose that node). When the batch's results arrive, each path first undoes its virtual loss and then applies the normal §5 alternating backup.
- **Gathering:** Up to `min(B, remaining sims)` leaves are gathered per evaluator call. Terminal leaves are backed up at once and count as simulations. A path that reaches a leaf already pending in this batch is a *collision*: undo its virtual loss and stop gathering for this batch.
- **Multi-game batching (selfplay/match):** Each of `P` concurrent games contributes its pending leaves to **one** evaluator call per step. Each game's tree has its own arena (≤ 65,536 nodes ≈ 1.8 MB).
- **Inference options:** `--ep auto|cpu|coreml|cuda` (`auto` = CoreML on macOS, CPU elsewhere; CoreML is never registered on non-macOS targets), `--threads T` (ORT intra-op threads, default `1`), and optional `--infer-batch N` (1..64). The latter fixes every underlying ONNX call to exactly N rows for each provider. Smaller logical batches are zero-padded, larger ones are split into ordered N-row calls with a padded tail, and only real rows are returned. One ORT session is retained. Default inference remains dynamic; uniform/material evaluators need no padding. Search simulation counts and saved sample metadata count real positions, excluding padded rows. The M1 overnight preset selects 32 for self-play and matches; saved run configuration requires an explicit update, preserving completed artifacts and previous attempt measurements.
- **Inference-only diagnostic:** `engine infer-bench --model PATH [--ep cpu|coreml|cuda|auto] [--threads 1] [--batches 32,31,32,20] [--cycles 5] [--repeat 2] [--memory-pattern on|off] [--pad-to N]` uses one real ORT session and fixed Rust-encoded inputs. Batch sizes and optional fixed padding are limited to 1..64; total calls are capped at 10,000. Default memory patterns remain on and padding is absent, matching existing production inference. Each requested group repeats before changing size, allowing first-use, transition and immediate-repeat costs to be distinguished. Timed calls include tensor creation, model execution and extraction, while model loading, input encoding, validation and JSON writing are measured separately or excluded. It streams versioned JSONL session/call/summary records with selected provider, tuning, requested/physical batch, cycle/repeat indices, shape-change/first-use markers and full-precision durations. Selected provider does not confirm actual hardware execution. Diagnostic tuning does not alter self-play, matches, UCI or the existing search benchmark.
- **`engine bench` output:** one JSON line on stdout:
  `{"sims":4800,"evals":4710,"seconds":0.41,"sims_per_sec":11707.3,"evals_per_sec":11487.8,"avg_batch":7.6,"ep":"uniform"}`
- **Fixed-inference parity check:** `engine infer-bench --model PATH --verify-fixed N [--ep cpu|coreml|cuda]` compares exact inference with the production fixed-batch adapter on mixed Rust-encoded benchmark positions at requested sizes 1, 7, 20, 31, 32, 33 and 65. Validate counts, finite values, every raw logit (`abs(error) <= 1e-4 + 1e-6 * abs(reference)`) and both heads' softmax probabilities (absolute error <= 1e-5). Stream per-size JSONL results and fail with a nonzero exit if any comparison fails. Its two diagnostic sessions are temporary; production fixed inference retains one. Numerical tolerance does not imply byte-identical game trajectories across floating-point implementations.

## 9. Matches & Evaluation
- **CLI:** `engine match --a <PLAYER> --b <PLAYER> --games <N even> --sims <S> --seed <X> --out <match.json> [--openings <file>] [--opening-offset K] [--max-plies 300] [--batch 8] [--moves-out <txt>] [--ep ..] [--threads ..]`
- **`<PLAYER>`:** a path to a `.onnx` file | `uniform` (MCTS + uniform net) | `material` (MCTS + material evaluator) | `random` (uniformly random legal move, RNG seeded `X + 2K + game`).
- **Material evaluator:** uniform policy. It counts us/them material from planes 0..11 (P=1, N=3, B=3, R=5, Q=9, K=0), sets `d = us - them` and `v = tanh(0.25 * d)`, and reports WDL logits `ln(max(p, 1e-6))` with `p_win = (1+v)/2`, `p_draw = 0`, `p_loss = (1-v)/2`.
- `engine/data/openings.txt` contains 500 distinct legal positions reached by 2–8 UCI plies. IDs are zero-based line indices. IDs 0–49 retain their historical meanings. Custom books require at least 50 lines. Two lines reaching the same chess position are duplicates, including transpositions.
- Sort IDs by the SHA-256 bytes of ASCII `X:id` (both unsigned decimal, no whitespace), breaking ties by ID. Games `2k` and `2k+1` share entry `K+k` from this permutation. A plays White first and Black second. `K` counts pairs consumed. Require `K + games/2 <= book length` and check the final player seed fits in u64. The separate 100-position `engine/data/benchmark.txt` is reserved for direct benchmarks.
- **Play:** no Dirichlet noise, most-visited move, tree reuse on, a separate tree per player. Same termination rules as §7 minus resignation. At `max_plies`, the game is **adjudicated by material**: `|d| >= 5` → win for the side ahead, else draw.
- **`match.json`:**
~~~json
{ "format": "chessbot-match-v2", "a": "gens/gen_0004/model.onnx", "b": "gens/gen_0003/model.onnx",
  "games": 40, "a_wins": 15, "b_wins": 9, "draws": 16, "a_score": 0.575,
  "batch": 8, "book_sha256": "513b002018bbf6532a16417373c007e7c57d1b9d113cebde643686c1eb337c7f",
  "sims": 200, "seed": 4000, "opening_offset": 20, "max_plies": 300,
  "results": [ { "game": 0, "opening": 459, "white": "a", "result": "1-0",
                 "termination": "checkmate", "plies": 87 } ] }
~~~
- **`--moves-out`** (optional): one line per game, `<game> <white:a|b> <result> <uci moves…>`, opening moves included.
- The score is `x = (W + 0.5 D) / n` for `n` games. Clamp the score and interval endpoints to `[1/(2n), 1 - 1/(2n)]` for conversion to Elo via `400 log10(x/(1-x))`.
- Each opening contributes one observation. `pair_counts[i]` records how often A earned `i` half-points in a pair, so `i` runs from 0 through 4 and the normalized score is `i/4`. For a target mean `s`, the pentanomial profile log-likelihood loss `D(s)` is the maximum of `sum_i pair_counts[i] log(1 + t(i/4 - s))` over `-1/(1-s) <= t <= 1/s`. Omit zero-count terms.
- For `s_i = 1 / (1 + 10^(-elo_i/400))`, use `LLR = D(s0) - D(s1)`. Bounds are `lower = ln(β/(1-α))` and `upper = ln((1-β)/α)`. The approximate pointwise 95% interval includes means with `2 D(s) <= 3.841459`. Sequential stopping and finite-book sampling affect coverage. A promotion at the cap need not exclude zero Elo.
- V1 reports retain their historical game-level intervals and LLR. Never mix v1 and v2 blocks in one evaluation. V2 validates the SHA-256 of the exact book bytes, the logical search batch, match settings, scheduled pair IDs and results. See [evaluation and migration](docs/EVALUATION.md).

## 10. Run Directory, RL Loop & Promotion
~~~
<run>/                                   e.g. data_store/runs/main
  run.json                               loop state (atomic tmp+rename writes)
  loop.lock                              PID of the running loop
  supervised/chunk_NNNNNN.{bin,json}     convert-pgn output (training)
  supervised_val/chunk_000000.{bin,json} first `val_games` PGN games (held out)
  gens/gen_GGGG/                         4-digit zero-padded generation
    selfplay/chunk_NNNNNN.{bin,json}     made by the best net at the start of gen G (absent for G = 0)
    distributed.json                     optional plan and receipts for imported self-play
    selection.json                       optional reference to one verified external trial
    remote.json                          optional verified GPU job, probes and timed reports
    train_history.jsonl                  training attempt events when available
    model.pt  model.onnx  train.json     candidate G
    match/block_BB.json                  candidate G vs best (§9 match.json per block)
    decision.json                        promotion decision
    anchors/vs_random.json  anchors/vs_material.json   (promoted gens only)
  ladder.json  report.tsv                derived; rebuilt by pipeline/report.py
~~~
- **`run.json`:** `{"format":"chessbot-run-v1","config":{…},"best_gen":3,"current_gen":4,"stage":"selfplay","resign_threshold":-0.95}`. `stage` is one of `selfplay → train → export → match → decide → anchors → prune → done`. After `done`, `current_gen += 1` and `stage = "selfplay"`.
- **[Distributed self-play](docs/DISTRIBUTED_SELFPLAY.md)** uses a fresh self-play generation. `pipeline/distribute.py prepare` assigns `chessbot-selfplay-plan-v1` chunks by index with the same seeds as §6. Each worker saves an atomic ZIP containing `receipt.json` and complete chunk pairs. `collect --apply` checks the plan, incumbent digest, input state, code revision, ownership, checksums, sidecars and sample fields under the run lock. It binds the model path to the incumbent, publishes the generation directory and leaves the loop at self-play. Partial import needs `--fill-local`. The optional `--supervised-weight` override applies only to the current generation. Imported timing coverage is incomplete in the local loop.
- **Generation 0** is the supervised net (`pipeline/bootstrap.py`). It is always promoted (`decision.json` has `"reason": "bootstrap"`).
- **Export-only bootstrap recovery:** `pipeline/bootstrap.py --export-only` requires complete converted-data manifests, `model.pt` and `train.json`, and retries the export/publication steps without converting data or training. Missing/incomplete inputs fail without deleting the checkpoint. The original PGN and config arguments remain required; this mode does not rebuild data when PGN metadata changes.
- **Stage idempotence (resume rule):** Every stage checks its outputs before doing any work. selfplay: chunks `0..ceil(games/games_per_chunk)-1` complete (§6). train: `model.pt` and `train.json` exist. export: `model.onnx` exists and passes `check_contract`. match: one block file per block played, then stop at the SPRT decision or `max_games`. decide: `decision.json` exists. Partial outputs (`*.tmp`, a `.pt` without `train.json`) are deleted and redone.
- **[Optional comparison](docs/GEN5.md)** requires a fully collected distributed generation and 50/50 sampling. An external plan fingerprints the incumbent checkpoint, replay window, held-out final self-play chunk, validation and training data. An optional `chessbot-elite-v1` manifest identifies extra PGN records for D and separate test games. Each successful trial produces a checkpoint, training history, summary, parity-checked ONNX model and receipt. Screening uses the benchmark book. Only explicit selection writes `selection.json` in the generation. The training stage verifies and installs that candidate before official evaluation.
- **[Generation 6](docs/GEN6.md)** uses `distribute.py prepare --gen6` for a complete 50/50 import and `experiment.py plan --recipe gen6` for a `chessbot-comparison-v2` plan. Each `chessbot-budget-v1` recipe binds the common inputs, sampler, architecture, optimizer and schedule to a step count. Pending and published receipts include the recipe and the full plan digest. Draw hashes are SHA-256 of ordered little-endian signed 64-bit global row indices at each shared sample count. Each trial uses fresh AdamW and its own cosine horizon. Both probes use hard labels at step zero and completion.
- **Remote promotion** uses `pipeline/promote.py`. The private `chessbot-promotion-v1` job pins source, revision, both model digests, selection, distributed inputs, settings and ordered opening IDs. The GPU worker checks CUDA and CPU parity for each model and atomically saves a cumulative result after every block and anchor. Collection verifies all reports locally in order, stopping at the first decision. Only a promotion includes the two anchors. Under the run lock, `collect --apply` saves `remote.json` before publishing the translated report directories. An identical retry can complete interrupted publication. Tagged Gen 6 runs require the complete cache before entering the loop. The loop alone writes the decision and advances the ladder.
- **[Trial recovery](docs/GEN5.md#recover-a-failed-trial-export)** saves completed training under `<trial>.pending/` outside the run. `trained.json` binds the checkpoint, history and summary to the plan. An export failure can add `parity.json`. Retry checks the hashes before reusing training. Only a successful normal export adds a selectable `receipt.json`. An opt-in [diagnostic screen](docs/GEN5.md#optional-diagnostic-matches) can test a matching temporary graph under separate exploratory limits. It never issues a receipt.
- **Selection and reuse.** The selected trial's training settings and sources are in its plan, summary and history. Installing the trial does not persist new training defaults. The [Gen 5 Kaggle experiment](docs/gen5-promotion/README.md) supplied cached match and anchor reports for the ordinary loop. It used an external helper specific to that generation.
- **Training seed** for RL generation G is `(config.seed + G - 1) mod 2^64`. Independent random streams select the source and draw rows within each source. Trials share the same replay sequence even if their human pool sizes differ.
- **Training a candidate:** Start from the best gen's `model.pt` with a fresh AdamW optimizer. Train on the **replay window**:
  - Self-play chunks from gens `max(1, G-W+1) .. G`, taking whole chunks newest-first until the total reaches `window.max_samples` (default `W = 4`, `max_samples = 1,000,000` ≈ 492 MB on disk, memmapped, never loaded into RAM).
  - Plus the `supervised/` chunks, sampled with batch fraction `window.supervised_weight[min(G-1, len-1)]` (default `[0.5, 0.3, 0.2, 0.1, 0.0]`).
  - Each draw picks a source by weight, then a sample uniformly within that source.
- **Promotion:** Matches run in blocks of `block_games` (default `40`) with `opening_offset = (block_games / 2) * block` and the same `seed = 1_000_000 * G` across blocks. After each block, compute the cumulative LLR (§9, `elo0 = 0`, `elo1 = 40`, α = β = 0.05). Promote when `LLR >= upper`. Reject when `LLR <= lower`. At `max_games` (default `200`), promote iff `LLR > 0`.
  - `decision.json`: `{"promoted":true,"reason":"sprt_accept","games":200,"score":0.59,"elo":63.23,"elo_ci95":[23.89,103.19],"llr":4.21,"pair_counts":[6,14,37,24,19]}`
- **Resign threshold update:** After a generation's self-play, compute the false-positive rate (`sum(false_positives) / sum(playthrough_games)`, skipped when there are 0 playthrough games). If it is `> 0.05`, set `resign_threshold = max(resign_threshold - 0.02, -0.99)` in `run.json`. Gen-1 starts at `-0.95`.
- **Elo ladder (`ladder.json`):** `[{"gen":0,"elo":0.0,"ci95":[0,0],"vs_random":0.97,"vs_material":0.81}, …]`. Each promoted gen `G` gets `elo = elo(best before G) + decision.elo`. `vs_*` are anchor-match scores of `anchors.games` (default `20`) games at the match `sims`.
  - Generation 0 has `ci95 = [0,0]`. Later intervals are the promotion's `decision.elo_ci95` shifted by the previous best's point Elo; they describe conditional match uncertainty, not accumulated ladder uncertainty.
  - Reporting includes generations with published decisions; rejected candidates appear only in `report.tsv`, with `ladder_elo = NA`. Missing optional values are `null` in JSON and `NA` in TSV. `train_loss` and `val_top1` come from `train.json.final_loss` and `val.policy_top1`. The three duration columns use measured stage spans (§12), including interrupted/retried work; legacy `train_secs` falls back to `train.json.seconds` when there is no training-stage ledger. Selfplay samples are summed from complete chunks, with a saved `selfplay_summary.json` fallback after pruning. Reports are rebuilt after successful pruning before checkpointing `done`, and on resumption at `done`; rebuilding preserves unchanged output bytes and mtimes.
- **Disk pruning (stage `prune`):**
  - Delete `selfplay/` of gens `< G-W+1`.
  - Delete `model.pt` and `model.onnx` of rejected candidates; keep their `train.json`, `match/` and `decision.json`.
  - If the run is still over `disk_budget_gb` (default `20`), delete `model.pt` of the oldest promoted gens (never the best gen). Their `.onnx` is kept for the ladder.
  - Never delete `supervised*/`, the best gen, or the current gen. If the run is still over budget, the loop exits non-zero with a message.
- **Config (`pipeline/configs/*.json`):**
~~~json
{ "seed": 0, "disk_budget_gb": 20,
  "selfplay": { "games": 1200, "games_per_chunk": 50, "sims": 200, "parallel": 32, "leaf_batch": 1,
                "max_plies": 512, "temp_plies": 30, "resign_consecutive": 3, "resign_playthrough": 0.1,
                "ep": "auto", "threads": 1 },
  "train":    { "steps": 4000, "batch_size": 512, "lr": 0.001, "weight_decay": 0.0001,
                "warmup_steps": 100, "steps_per_epoch": 500, "device": "auto", "q_ratio": 0.3 },
  "window":   { "generations": 4, "max_samples": 1000000, "supervised_weight": [0.5, 0.3, 0.2, 0.1, 0.0] },
  "match":    { "block_games": 40, "max_games": 200, "sims": 200, "batch": 8, "max_plies": 300,
                "elo0": 0, "elo1": 40, "alpha": 0.05, "beta": 0.05 },
  "anchors":  { "games": 20 } }
~~~

### Optional learning settings

These keys are **not** defaults: absent keys leave configuration, self-play bytes, sampler streams and losses unchanged. Present keys are validated by `pipeline/learning.py`. [Rationale and design](docs/RL_IMPROVEMENTS_PLAN.md)

| Key | Range | Effect |
| --- | --- | --- |
| `selfplay.opening_book`, `selfplay.opening_fraction` | path, [0, 1] | Training book (§7). Relative paths resolve from the repository root. Distributed jobs bundle the book and verify `opening_book_sha256`. |
| `train.selfplay_val` | path | Independent self-play holdout chunk for the ordinary loop. |
| `train.drift_tolerance` | ≥ 0 | Allowed Brier increase, default 0.01. |
| `train.value_lambda` | [0, 1] | Self-play WDL target = λ-return in WDL space: `T_last = onehot(z)`, `T_t = flip((1-λ)·softq(q_{t+1}) + λ·T_{t+1})`, `flip([L,D,W]) = [W,D,L]`, then the usual `q_ratio` blend. Human rows keep one-hot targets. |
| `train.min_outcome_weight` | [0, 1] | Refuse a λ < 1 run whose mean outcome weight `λ^(n-1-t)·(1-q_ratio)` over self-play rows is lower (trainer default 0.1). |
| `train.priority` | `alpha ≥ 0 (zero disables)`, `mix` ∈ [0, 1] (0.5), `beta ≥ 0` (1.0) | Score self-play rows with the initial network: `KL(π_visits ‖ p_net) + |v_net − z|`. Sample `p = (1-mix)/N + mix·prio^α/Σ`. Weight each row's loss by `(N·p)^(-β)/max`. |
| `window.recency_decay` | (0, 1] | Below 1, one self-play source per generation with weight ∝ `rows · decay^age`, summing to the self-play share. |
| `window.supervised_value_weight` | ≥ 0 | Multiplies the WDL loss of human rows. The mean stays over batch rows, and the policy loss is unchanged. |

The trainer records non-default options, `outcome_weight` and `priority_summary` in the history metadata and `train.json`. Every run also records `value_drift`, the human-validation and (when given) self-play-holdout Brier change from step 0. It sets `alarm` when either rises by more than `--drift-tolerance` (default 0.01) and prints a warning.

**Comparison recipes and racing.** `experiment.py plan --recipes FILE` freezes named trials with `blocks`, `q_ratio` (required), `human` (`base`/`extra`), `steps` and the options above (`value_lambda`, `min_outcome_weight`, `priority`, `recency_decay`, `supervised_value_weight`). Plans without recipes or experiment overrides keep the legacy A–D table and signatures. `experiment.py race --control X --candidates Y Z …` runs successive elimination on the benchmark book (`pipeline/racing.py`). Each round, every surviving candidate plays the same fresh colour-swapped openings against the control (seed `generation·10^6 + 600,000`). The control is an arm with score 0.5. An arm is dropped when its profile-likelihood upper bound (`--confidence`, default 0.95) falls below the best lower bound. Ties at the budget go to the earliest arm in the order control, then candidates as listed. Use `--challengers-first` to put the control last. Blocks are saved under `race/` and reused. The summary is written to `race.json`. The race never promotes.

**[Replicated comparisons](docs/PHASE9.md).** New named plans and plans with overrides sign an `experiment` object containing `training_seed` (u64), `validation_steps` and optionally `compute_seconds`. The top-level training seed matches this seed. The distributed config is unchanged. `replicate` stores a manifest of distinct seeds and plan hashes, with independent work directories. `scorecard` verifies candidate receipts and completed history attempts before computing paired differences. Its optional four-cell factorial contrasts require matched λ and priority settings.

**[Phase 9.1 recovery](docs/PHASE9_1.md).** The opt-in recovery command preserves frozen plan hashes and records provenance separately in each seed's `phase9-recovery.json`. A training subprocess failure can leave `<trial>.failed.json`. Partial reports use `chessbot-inventory-v1` and omit aggregate contrasts and match evidence. The strict scorecard remains the default.

**Trial measurements.** `--intermediate-selfplay` adds fixed, outcome-only replay validation at every epoch. Timed trials include setup, priority scoring and validation. The finite positive `--compute-seconds` limit is checked at update boundaries with final validation. The original step limit defines the LR schedule. Summaries include actual steps, sample counts, `elapsed_seconds` through final validation and, for timed trials, `step_limit`, `compute_seconds` and `stop_reason` (`time` or `steps`). Checkpoint and export work is excluded. Existing plans retain their validation cadence.

**Confirmation.** `experiment.py confirm` uses the independent 200-position `engine/data/confirmation.txt` and seed `generation·10^6 + 700,000`. The fixed even budget must fit from the requested pair offset. The signed inputs, schedule, validated paired blocks and summary stay under the comparison's `confirmation/` directory. This produces no promotion decision.

## 11. Planned UCI extensions (Phase 10)
The current UCI loop runs synchronously and accepts `go nodes N` and `go movetime MS`. The following extensions are Phase 10 acceptance criteria.

- **`go` limits:** `nodes N`, `movetime MS`, `wtime/btime/winc/binc MS`, `movestogo M`, `infinite`. When several are given, whichever limit is hit first stops the search. `infinite` searches until `stop` (still capped by the arena: once the arena is full, simulations continue without expanding).
- **Time budget** (side to move has `rem` ms and `inc` ms increment): `mtg = movestogo or 30`; `budget = rem/mtg + 0.75*inc`; `budget = min(budget, rem/4) - MoveOverhead`; floor `10 ms`. `movetime` overrides the clock formula.
- **Options** (printed after `id`, before `uciok`):
  - `option name ModelPath type string default <empty>` (empty = uniform net)
  - `option name Threads type spin default 1 min 1 max 8`
  - `option name BatchSize type spin default 8 min 1 max 64`
  - `option name MoveOverhead type spin default 50 min 0 max 5000`
- **Async search:** `go` returns at once. The search runs on a worker thread. `stop` ends it, and `bestmove` follows within 100 ms. `isready` is answered during search. `info nodes N nps X time T score … pv …` is printed at least every 500 ms and once at the end.
- **Repetition awareness:** The game history from `position … moves …` (position hashes) is passed to the search. A non-root node whose position already occurs in the history or earlier on its own path is a terminal draw (`value 0`).
- **Tree reuse:** When a new `position` command extends the previous one by 1–2 plies, the matching subtree becomes the new root (§7 compaction). Otherwise the tree is reset. `ucinewgame` always resets it.

## 12. Durable Training History & Run Analysis
- Every trainer invocation appends to `gens/gen_GGGG/train_history.jsonl` by default (`--history-jsonl` overrides it). Format is `chessbot-train-history-v1`; each line has a unique invocation `attempt_id`, UTC `timestamp`, and event `start | metrics | complete | interrupted | failed`. Each append is flushed and fsynced. A retry preserves completed prior rows and removes only an unterminated final line. `train.json.attempt_id` identifies the published checkpoint's invocation, even if the final completion event was interrupted.
- Metrics are recorded before optimization (`phase: baseline`, `steps: 0`) and after every `steps_per_epoch` block, including the final partial block. Fields include `steps`, `samples_seen`, monotonic elapsed `seconds`, `lr`, `q_ratio`, and `train` block-mean optimization losses. `train_probe` and `val` are fixed, bounded evaluation subsets with hard outcome labels (`q_ratio: 0`) and the network in eval mode; they contain total/policy/WDL loss, policy top-1, policy target entropy and KL, WDL accuracy, WDL Brier score (sum over 3 categories, range 0–2), and sample count. Training probes use fixed source-weighted draws; validation selects evenly spaced samples across the complete held-out source. Probe loaders use isolated RNG state and the usual zero-worker/no-pinned-memory guardrails.
- `start.metadata` captures sources/weights, seed, device, batch size, initialization checkpoint, learning-rate settings, and probe selection. Fixed probes diagnose trends within an attempt. Mixed selfplay targets and supervised holdout targets have different distributions and policy entropy; changing source mix can change a gap without proving overfitting. Historical generation-0 validation used a different subset, so the new incumbent baseline is the comparison for within-attempt progress. Held-out data is not sampled for optimizer updates. Match results remain the evidence for playing strength.
- Before a generation's first stage, `generation.json` (`chessbot-generation-v1`) records the normalized config, engine path, best generation at capture, Git commit and dirty-source flag. It is retained unchanged; individual stage records also capture their effective config. This allows configuration changes on recovery (for example a higher disk budget) without silently replacing initial provenance.
- The loop saves `telemetry/{stage|worker|process}_{attempt_id}.json` (`chessbot-metrics-v1`). A started record is published atomically before work and finalized atomically with status `complete | interrupted | failed`, elapsed seconds and UTC timestamps. Each process/worker record links to its enclosing `stage_attempt`. A hard crash can leave `status: running`; it is incomplete evidence, not zero cost. Records are outside `selfplay/` and survive pruning.
- Stage spans are measured by the orchestrator and summed once over attempts. Nested worker/process durations are exported separately and never added again. `selfplay_secs`, `train_secs` and `match_secs` use these spans, including cleanup and retries, and exclude time while the loop is stopped. `anchors` and other stages have separate spans. Existing work predating telemetry sets `coverage_complete: false`; that stage's total remains unavailable instead of replacing historical cost with a cache-check duration.
- Heavy subprocesses use POSIX `wait4` to measure resource usage for the actual workload PID, preserving existing process groups and shutdown behavior. Peak RSS is normalized to bytes (Darwin bytes; Linux KiB × 1024); worker peaks are measured separately. Per-stage peak is the largest measured process/worker peak, not a sum of asynchronous maxima or a GPU-memory estimate. `rss_complete` is false when worker/process records or pre-instrumentation coverage are incomplete. Missing/corrupt records remain explicit; no automatic M2 pass is inferred from partial evidence.
- On successful selfplay, `selfplay_summary.json` (`chessbot-selfplay-summary-v1`) retains complete per-chunk sample/game counts, outcomes, termination counts and resignation audit outside the prunable directory. Legacy complete chunks are also summarized before loop pruning. Atomic rewrites preserve identical summaries and mtimes.
- `python pipeline/analyze.py --run DIR [--out DIR]` reads metadata and produces `analysis/index.html` with standalone SVG plots plus `generations.csv`, `training.csv`, `training_attempts.csv`, `matches.csv`, `match_games.csv`, `selfplay.csv`, `stages.csv`, `processes.csv`, `stage_summary.csv` and `diagnostics.json`. Analysis includes live and rejected candidates, separates training attempts, and tolerates incomplete histories. Missing CSV values are `NA`. Match-block tables include cumulative score/Elo/CI/LLR; generation-specific config is preferred to mutable run config. No plotting dependency or sample/model-body read is required. Rebuilding after new metrics is explicit and preserves unchanged output bytes/mtimes.

## Open Questions (do not act on without the owner's decision)
- §4 requires the CoreML EP. §8 restricts CoreML to macOS so Linux gates can run. Confirm the `ort` `coreml` feature still compiles on Linux; if it does not, move it to a macOS-only target dependency.
- CONTRIBUTING.md quotes the arena as "~4MB" while `arena.rs` measures ~1.8 MB (28 B/node). The cap (65,536) is what matters; the number in the text is out of date.
