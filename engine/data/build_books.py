"""Rebuild both opening books offline from a Lichess chess-openings checkout.

Requires python-chess only for regeneration. Neither engine nor pipeline needs it.
See docs/EVALUATION.md for provenance and selection criteria.
"""

import argparse
import csv
import hashlib
from pathlib import Path

import chess

DATA = Path(__file__).resolve().parent
SOURCES = {
    "a.tsv": "3282e4c9155289a29224f9a85fba0decb46efa35c2fa5e39662d2ac48fb0f793",
    "b.tsv": "2744a3890879bd9dce79093147fe5b6c3a9d9d42a3388af698e67b6829be1c48",
    "c.tsv": "447bbd4b15d68067b150faf12bf66aa14b18582cf80d736aaa7c0081131806ef",
    "d.tsv": "1cf4057a8aece94f27bb3f278ad410ee2844831a642364eeceaafa091dbcceda",
    "e.tsv": "48c6f6645b031a5937c8386839debab0e2e48837251687ba1afb6369677f8546",
}


def prefixes(pgn):
    board = chess.Board()
    for san in pgn.split():
        if san.endswith("."):
            continue
        board.push_san(san)
        if (board.ply() in (6, 8) and not board.is_check() and not board.is_game_over()
                and all(len(board.pieces(piece, chess.WHITE)) == len(board.pieces(piece, chess.BLACK))
                        for piece in chess.PIECE_TYPES)):
            yield board.epd(), " ".join(move.uci() for move in board.move_stack)
        if board.ply() == 8:
            break


def build(source: Path):
    original = (DATA / "openings.txt").read_text().splitlines()[:50]
    seen = set()
    for line in original:
        board = chess.Board()
        for move in line.split():
            board.push_uci(move)
        seen.add(board.epd())
    if len(seen) != 50:
        raise ValueError("expected the 50 historical openings")
    candidates = {}
    for name, digest in SOURCES.items():
        path = source / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path} differs from the pinned source")
        with path.open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                for position, line in prefixes(row["pgn"]):
                    if position not in seen:
                        candidates.setdefault(position, line)
    ordered = sorted(candidates.values(), key=lambda line: hashlib.sha256(line.encode()).digest())
    if len(ordered) < 550:
        raise ValueError("insufficient distinct openings")
    return {"openings.txt": original + ordered[:450], "benchmark.txt": ordered[450:550]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--write", action="store_true", help="replace files instead of verifying them")
    args = parser.parse_args()
    for name, lines in build(args.source).items():
        contents = ("\n".join(lines) + "\n").encode()
        if args.write:
            (DATA / name).write_bytes(contents)
        elif (DATA / name).read_bytes() != contents:
            raise SystemExit(f"{name} differs")
        print(f"{name} matches {len(lines)} positions")
