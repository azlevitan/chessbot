# Paired evaluation

A default promotion match now uses up to **100 distinct positions and 200 games**, with a decision after every 40 games. The candidate plays each opening once with White and once with Black. The 500-position promotion book supports up to 1,000 games in one evaluation. The seed varies by generation, so later generations may revisit a position.

## Generation 5 on Kaggle

The [one-off Kaggle procedure](gen5-promotion/README.md) played both models
on CUDA and returned paired blocks for local validation. [Check the Mac
state](HANDOFF.md) before applying the results. The cap migration below was
already completed ahead of Gen 3. The standard Gen 5 self-play notebooks
do not run promotion matches.

## Use the new evaluator on an existing run

Run these commands from the repository root. Finish any active v1 evaluation and its anchors on the original code first. The new evaluator rejects incompatible blocks to preserve the evidence already on disk.

1. Rebuild the engine together with the updated Python code. Run a quick CPU check.

~~~bash
PY="$HOME/.venvs/chessbot/bin/python"
RUN="$PWD/data_store/runs/main"
cargo build --release --locked --manifest-path engine/Cargo.toml
"$PY" -m pytest -q -c pipeline/pyproject.toml pipeline/tests/test_paired.py pipeline/tests/test_match_cap.py
~~~

2. Preview the saved cap. An explicit value in `run.json` overrides the new default.

~~~bash
"$PY" pipeline/set_match_cap.py --run "$RUN"
~~~

3. To move from 400 to 200 games, specify a new backup file. The helper takes the loop lock, checks that the next generation has no artifacts, copies the original `run.json` outside the run and atomically updates only `config.match.max_games`.

~~~bash
"$PY" pipeline/set_match_cap.py --run "$RUN" \
  --backup "$HOME/Library/Logs/chessbot/before-paired-$(date +%Y%m%d-%H%M%S).json"
~~~

No step above starts training. Self-play, training, inference and saved generation results stay unchanged. The next loop invocation will use the saved cap. A run kept at 400 games uses 200 distinct positions with the new engine.

## Audit a match

Each block records a book digest, seed, logical search batch, offset measured in **pairs**, and the original opening IDs. Keep the same engine, models and settings on resume. Each block uses the next slice of the same permutation. The engine rejects wraparound. The Python evaluator checks both fresh and cached blocks against the expected order and totals.

`decision.json` contains `pair_counts` in order of candidate points per pair, from 0 to 2 in increments of ½. The counts sum to half the number of games. Two draws and a win plus a loss each give one point. Results with more two-game sweeps generally give wider intervals at the same overall score. [SPEC §9](../SPEC.md#9-matches--evaluation) describes the likelihood calculation.

Treat the 95% interval as approximate for an individual look at the data. The loop checks after each block and uses the sign of the likelihood ratio at the game cap if neither boundary was reached. A promotion at the cap can still have an interval spanning zero Elo. The historical v1 reports retain the original decisions and game-level statistics. `pipeline/analyze.py` flags repeated openings and shows cumulative `unique_openings` in `matches.csv`.

## Opening sources

`engine/data/openings.txt` keeps IDs 0–49 unchanged. The additional 450 lines and 100 separate benchmark lines come from the [public-domain Lichess opening collection](https://github.com/lichess-org/chess-openings/tree/48a8c0e733facfdc9a3723fe882e51ec28014074) (CC0). The generator takes six- and eight-ply prefixes with equal material by piece type and no check or game end. It deduplicates by resulting position, ranks the surviving UCI sequences by SHA-256, and sets aside the last 100 of the first 550. This filter does not guarantee an equal engine assessment.

To verify the files offline, install `python-chess` in a development environment and run `python engine/data/build_books.py /path/to/chess-openings` with the pinned checkout. Add `--write` only to regenerate the two assets. Production uses the checked-in files. Rust independently verifies legality and rejects transpositions across both books in tests.

Reserve `engine/data/benchmark.txt` for separate comparisons. Pass it to `engine match --openings engine/data/benchmark.txt` and choose a separate output path. Its IDs refer to that book alone. Promotion and anchor matches use the embedded book.

## Confirmation openings

[Phase 9 confirmation](PHASE9.md) uses `engine/data/confirmation.txt` with
200 color-swapped opening pairs. Verify the file with
`python engine/data/build_confirmation.py /path/to/chess-openings` using the
same pinned CC0 checkout described above. The builder extends six- or
seven-ply prefixes with common quiet moves from the source collection. It
filters for equal material by piece type, no check or terminal position and
no immediate mate or undefended capture on the extensions. The final
eight-ply positions are unique and absent from every prefix of the three
existing books, including transpositions. Earlier plies may be shared.
This provides a distinct match schedule. It cannot exclude positions
encountered naturally in self-play or human data.
