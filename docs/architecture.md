# chessbot architecture

Rust handles legal move generation, position encoding, search, and inference.
Python trains the network with PyTorch and exports it to ONNX. The two share
binary training records and exported models. The scripts in `pipeline/` run
bootstrap, self-play, training, and evaluation as separate processes.

## From a position to a move

The engine uses `cozy-chess` for legal move generation. Each position becomes
18 float32 planes of 8 × 8 squares. The first six planes hold the side to move's
pieces, and the next six hold the opponent's. The remaining planes hold the four
castling rights, the en passant target, and the halfmove clock divided by 100.
When Black is to move, the encoder flips ranks so both colors use the same
coordinate system. [Tensor layout](../SPEC.md#2-input-tensor-schema-18-x-8-x-8-float32-planes)

The policy has 4,168 move slots. Ordinary moves and queen promotions use
`from * 64 + to`. The last 72 slots encode knight, bishop, and rook promotions.
Castling uses the king's destination square, as in standard UCI. Search applies
softmax only to the legal moves in the current position.
[Move indexing](../SPEC.md#1-canonical-perspective--move-indexing-4168-action-space)

The baseline is a six-block, 64-channel squeeze-and-excitation ResNet.
The checkpoint can also describe the eight-block trial. Both networks have
a policy head for move logits and a value head for loss, draw, and win logits
from the side to move's perspective. Search uses `P(win) - P(loss)` as the
scalar value. In the baseline, the final policy layer accounts for about 95% of the model's
9 million parameters. [Model and ONNX contract](../SPEC.md#4-neural-network--onnx-contract)

### Search

Each MCTS simulation follows the highest PUCT score, which balances a move's
average backed-up value against its network prior and visit count. A simulation
uses the exact result at a terminal position or evaluates a new leaf with the
network. It backs the value up to the root, reversing its sign at each ply as
the side to move changes. After search, UCI and match play normally choose the
most-visited move. [Search specification](../SPEC.md#5-mcts-search-formula-puct)

Every tree uses a fixed arena of at most 65,536 nodes. Self-play and matches
can carry the chosen move's subtree into the next search. Several pending
leaves can share an inference call, with temporary virtual loss discouraging
repeated selection of the same path. Parallel self-play also combines pending
leaves from different games. [Batching and benchmark output](../SPEC.md#8-batched-search--benchmark)

## From games to training records

- `engine convert-pgn` reads the main line of completed standard-chess games.
  Each record gets the move that was played and the final result from that
  position's side to move.
- `engine selfplay` adds Dirichlet noise to root priors and samples moves by
  visit count for the first 30 plies by default. It then chooses the most-visited
  move. The training target always comes from the root visit distribution. Each
  position also records the search value and the eventual game result. A sample
  of games plays through would-be resignations to measure false positives.
  [Self-play policy](../SPEC.md#7-self-play-policy)

Rust writes each position as a 492-byte little-endian record. Piece locations
stay packed as bitboards on disk. The record has room for up to 64 move indices
and probabilities. If there are more than 64 legal moves, the writer keeps the
highest-probability entries and renormalizes them. A JSON sidecar records the
sample count and source or game statistics. Readers use only chunks whose file
size agrees with the sidecar. [Record layout](../SPEC.md#3-shared-binary-training-sample-reprc-packed) · [Chunk format](../SPEC.md#6-sample-chunks--sidecars)

The Python reader memory-maps the binary files and decodes batches as needed.
Contract tests compare the Rust encoder and Python reader with an independent
`python-chess` implementation.
[Contract tests](../training/tests/test_contract.py)

## From a checkpoint to the next generation

1. Bootstrap converts a PGN into separate training and validation chunks and
   uses them to train Generation 0. The initial network trains on played-move
   and game-result labels.
2. The incumbent generates the next round of self-play locally or on
   [distributed workers](DISTRIBUTED_SELFPLAY.md). Training starts from
   its checkpoint and samples recent replay plus a configurable supervised
   share. An optional [comparison](GEN5.md) trains several candidates on
   one frozen import, holds out whole games and selects one export. Candidate
   training blends the game result with a target derived from search values.
3. The exporter writes a dynamic-batch ONNX model and checks both output heads
   against CPU PyTorch on seeded stress inputs and held-out positions. Rust
   loads the exported model through ONNX Runtime. On macOS it can request CoreML
   with CPU fallback. Linux notebook workers verify CUDA execution and
   CPU parity before using a model.
4. The candidate and incumbent play opening pairs with colors swapped. The
   promotion test compares the running results to 0 and +40 relative Elo by
   default. The loop runs baseline matches for promotions, prunes old artifacts,
   and updates `ladder.json` and `report.tsv`.

The loop saves progress after each stage and reuses completed work when
restarted. The ladder starts at Generation 0. Each interval describes the
individual promotion match, with the incumbent's Elo treated as fixed.
[Run layout and promotion rules](../SPEC.md#10-run-directory-rl-loop--promotion)

## Code map

| Area | Entry points |
| --- | --- |
| Position encoding and move indices | [tensor_encoder.rs](../engine/src/encoder/tensor_encoder.rs), [move_mapper.rs](../engine/src/encoder/move_mapper.rs) |
| Search, batching, and inference | [tree.rs](../engine/src/mcts/tree.rs), [batch.rs](../engine/src/mcts/batch.rs), [ort_infer.rs](../engine/src/nn/ort_infer.rs) |
| PGN conversion, self-play, and UCI | [convert_pgn.rs](../engine/src/cli/convert_pgn.rs), [driver.rs](../engine/src/selfplay/driver.rs), [uci_loop.rs](../engine/src/uci/uci_loop.rs) |
| Samples, network, and export | [chunk_dataset.py](../training/data/chunk_dataset.py), [net.py](../training/models/net.py), [export_onnx.py](../training/export_onnx.py) |
| Bootstrap, generations, and reports | [bootstrap.py](../pipeline/bootstrap.py), [loop.py](../pipeline/loop.py), [report.py](../pipeline/report.py) |
| Distributed workers and imports | [distribute.py](../pipeline/distribute.py), [shards.py](../pipeline/shards.py), [shard_worker.py](../pipeline/shard_worker.py), [notebook_gpu.py](../pipeline/notebook_gpu.py) |
| Elite games and trials | [elite.py](../pipeline/elite.py), [experiment.py](../pipeline/experiment.py), [candidates.py](../pipeline/candidates.py), [screen_only.py](../pipeline/screen_only.py) |
| Evaluation and promotion | [evaluate.py](../pipeline/evaluate.py), [pairing.py](../pipeline/pairing.py), [paired.py](../pipeline/paired.py), [stages.py](../pipeline/stages.py) |
