"""Rebuild the independent confirmation set from the pinned Lichess TSV files.

Keep the existing three books byte-for-byte intact. Extend a six-ply prefix
by two common development moves, or a seven-ply prefix by one such move.
Prefer longer source prefixes. No candidate model or game result is consulted.
"""

import argparse
import csv
from collections import Counter
from hashlib import sha256
from pathlib import Path

import chess

from build_selfplay_book import DATA, SOURCES, balanced, evaluation_positions

OUTPUT = DATA / "confirmation.txt"


def occupied():
    positions = set()
    for file in ("openings.txt", "benchmark.txt", "selfplay_openings.txt"):
        for line in (DATA / file).read_text().splitlines():
            board = chess.Board()
            for move in line.split():
                board.push_uci(move)
                positions.add(board.epd())
    return positions


def inputs(source):
    reserved = evaluation_positions(("openings.txt", "benchmark.txt"))
    prefixes, moves = {}, {7: Counter(), 8: Counter()}
    for name, checksum in SOURCES.items():
        path = source / name
        if sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"{path} differs from the pinned source")
        with path.open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                board, overlap = chess.Board(), False
                for san in row["pgn"].split():
                    if san.endswith("."):
                        continue
                    move = board.parse_san(san)
                    ply = board.ply() + 1
                    if ply in moves and not board.is_capture(move):
                        moves[ply][move.uci()] += 1
                    board.push(move)
                    overlap |= board.epd() in reserved
                    if not overlap and ply in (6, 7) and balanced(board):
                        prefixes.setdefault((ply, board.epd()), board.copy())
                    if ply == 8:
                        break
    return prefixes, moves, reserved


def safe(board):
    # Filter immediate mates and free captures. This is not an engine evaluation.
    for move in board.legal_moves:
        if board.is_capture(move) and not board.is_attacked_by(not board.turn, move.to_square):
            return False
        if board.gives_check(move):
            board.push(move)
            mate = board.is_checkmate()
            board.pop()
            if mate:
                return False
    return True


def extensions(board, moves, reserved):
    if board.ply() == 8:
        yield board
        return
    for uci, count in moves[board.ply()+1].most_common():
        if count < 25:
            break
        move = chess.Move.from_uci(uci)
        if not board.is_legal(move) or board.is_capture(move):
            continue
        child = board.copy()
        child.push(move)
        if child.epd() not in reserved and balanced(child) and safe(child):
            yield from extensions(child, moves, reserved)


def build(source):
    prefixes, moves, reserved = inputs(source)
    seen = occupied()
    result = []
    # Round robin limits clustering around any one source position.
    choices = [extensions(board, moves, reserved) for key, board in sorted(
        prefixes.items(), key=lambda item: (-item[0][0], sha256(item[0][1].encode()).digest()))]
    for _ in range(3):
        for variants in choices:
            for board in variants:
                if board.epd() not in seen:
                    seen.add(board.epd())
                    result.append(" ".join(m.uci() for m in board.move_stack))
                    break
            if len(result) == 200:
                return result
    raise ValueError(f"only {len(result)} independent positions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    contents = ("\n".join(build(args.source)) + "\n").encode()
    if args.write:
        OUTPUT.write_bytes(contents)
    if OUTPUT.read_bytes() != contents:
        raise SystemExit("confirmation.txt differs")
    print(sha256(contents).hexdigest(), OUTPUT)
