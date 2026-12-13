# Contributing

Set up the Rust toolchain and Python environment from the repository root. The
README includes the Linux ONNX Runtime setup and a small CPU training run.
[Setup and verification](README.md#run-a-smoke-test)

## Code and data

- Keep production board canonicalization and move indexing in Rust. Python
  decodes the shared 492-byte records. The independent `python-chess` encoder
  under `training/tests/` checks both sides of that contract.
- Encode positions and moves relative to the side to move. For Black, flip ranks
  with `square ^ 56` and put Black's pieces in the first six planes.
- Check the specification when changing a record layout, tensor shape, move
  index, or run artifact. Keep Rust and Python source files under 250 lines.
  [Specification](SPEC.md)

## Memory on the 8 GB M1

- Open sample files with `numpy.memmap` and decode the requested records on
  demand. Use `make_loader` with `num_workers=0` and `pin_memory=False` to
  keep an additional set of worker processes from competing for unified memory.
- Keep each MCTS arena capped at 65,536 nodes, about 1.8 MB for the node array.
- Release cached MPS memory at the end of each training epoch.
- Keep orchestration in `pipeline/` on the Python standard library. Run
  conversion, inference, and training in separate subprocesses so each stage
  releases its memory when it exits.

## Checks

Run the release Rust suite and the Python tests that exercise the change. For
encoding changes, run both `training/tests/test_contract.py` and
`training/tests/test_pgn_contract.py` with the training pytest config. For search
changes, run the UCI mate check and throughput benchmark. For pipeline changes,
use the CPU preset and the pipeline pytest config. The README lists the full
commands and the known fixture issue. [Verification](README.md#verification)
