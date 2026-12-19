"""Build the training-only self-play opening book from pinned Lichess openings.

Usage: python engine/data/build_selfplay_book.py SOURCE_DIR

SOURCE_DIR holds a.tsv..e.tsv from github.com/lichess-org/chess-openings with
the same SHA-256 digests that build_books.py pins. Requires python-chess for
regeneration only.

Lines end after 4–8 plies in a position that is not check, not game over and
has equal material by piece type. No line may pass through the final position
of any promotion, benchmark or confirmation line. The engine checks this
rule when loading a book (selfplay/openings.rs).
"""

import argparse
import csv
import hashlib
from pathlib import Path

import chess

from build_books import SOURCES

DATA = Path(__file__).resolve().parent
OUTPUT = DATA / "selfplay_openings.txt"


def evaluation_positions(names=("openings.txt", "benchmark.txt", "confirmation.txt")):
    positions = set()
    for name in names:
        for line in (DATA / name).read_text().splitlines():
            board = chess.Board()
            for move in line.split():
                board.push_uci(move)
            positions.add(board.epd())
    return positions


def balanced(board):
    return (not board.is_check() and not board.is_game_over()
            and all(len(board.pieces(piece, chess.WHITE)) == len(board.pieces(piece, chess.BLACK))
                    for piece in chess.PIECE_TYPES))


def lines(pgn, reserved):
    board = chess.Board()
    for san in pgn.split():
        if san.endswith("."):
            continue
        board.push_san(san)
        if board.epd() in reserved:
            return  # every longer prefix passes through an evaluation position
        if 4 <= board.ply() <= 8 and balanced(board):
            yield board.epd(), " ".join(move.uci() for move in board.move_stack)
        if board.ply() == 8:
            return


def build(source: Path) -> list[str]:
    reserved = evaluation_positions()
    candidates = {}
    for name, digest in SOURCES.items():
        path = source / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path} differs from the pinned source")
        with path.open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                for position, line in lines(row["pgn"], reserved):
                    candidates.setdefault(position, line)
    ordered = sorted(candidates.values(), key=lambda line: hashlib.sha256(line.encode()).digest())
    if len(ordered) < 500:
        raise ValueError("insufficient distinct self-play openings")
    return ordered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    book = build(args.source)
    OUTPUT.write_text("\n".join(book) + "\n")
    print(f"wrote {len(book)} lines to {OUTPUT}")


if __name__ == "__main__":
    main()
