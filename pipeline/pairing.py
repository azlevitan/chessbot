"""Shared checks for fresh, cached and archived paired match blocks."""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import math

import elo
from run_layout import ENGINE_DIR

BOOK = (ENGINE_DIR / "data" / "openings.txt").read_bytes()
BOOK_SHA256 = sha256(BOOK).hexdigest()
LENGTHS = tuple(len(line.split()) for line in BOOK.splitlines())
CAPACITY = 2 * len(LENGTHS)
FORMAT = "chessbot-match-v2"
TERMINATIONS = ("checkmate", "rule_draw", "repetition", "insufficient_material", "ply_cap")


@lru_cache(maxsize=8)
def opening_order(seed: int, size: int = len(LENGTHS)) -> tuple[int, ...]:
    """Identical to engine/src/eval/openings.rs, including tie-breaking by ID."""
    return tuple(sorted(range(size), key=lambda i: sha256(f"{seed}:{i}".encode()).digest()))


def validate(report: dict, *, games: int, offset: int, seed: int, max_plies: int,
             a: str, b: str, sims: int, batch: int, book: bytes = BOOK) -> list[int]:
    lengths = LENGTHS if book is BOOK else tuple(len(line.split()) for line in book.splitlines())
    expected = {"format": FORMAT, "book_sha256": sha256(book).hexdigest(), "a": a, "b": b,
                "games": games, "sims": sims, "seed": seed, "batch": batch,
                "opening_offset": offset, "max_plies": max_plies}
    for key, value in expected.items():
        if type(report.get(key)) is not type(value) or report[key] != value:
            raise ValueError(f"incompatible match field {key}")
    if (not all(isinstance(player, str) and player for player in (a, b))
            or any(type(v) is not int or v <= 0 for v in (games, max_plies, sims, batch))
            or games % 2 or offset < 0 or 2 * offset + games > 2 * len(lengths)
            or type(seed) is not int or not 0 <= seed <= 2**64 - 2 * offset - games):
        raise ValueError("invalid match schedule")
    counts = tuple(report.get(key) for key in ("a_wins", "draws", "b_wins"))
    if any(type(count) is not int or count < 0 for count in counts) or sum(counts) != games:
        raise ValueError("invalid match W/D/L totals")
    score = report.get("a_score")
    if (type(score) not in (int, float) or not 0 <= score <= 1
            or not math.isclose(score, elo.score(*counts), rel_tol=0, abs_tol=1e-12)):
        raise ValueError("inconsistent match score")
    results = report.get("results")
    if not isinstance(results, list) or len(results) != games:
        raise ValueError("missing game results")
    order = opening_order(seed, len(lengths))
    observed = [0, 0, 0]
    scores = [0] * (games // 2)
    for i, result in enumerate(results):
        opening = order[offset + i // 2]
        if (not isinstance(result, dict)
                or type(result.get("game")) is not int or result["game"] != i
                or type(result.get("opening")) is not int or result["opening"] != opening
                or result.get("white") != ("a" if i % 2 == 0 else "b")
                or result.get("result") not in ("1-0", "0-1", "1/2-1/2")
                or result.get("termination") not in TERMINATIONS
                or type(result.get("plies")) is not int
                or not lengths[opening] <= result["plies"] <= max_plies):
            raise ValueError(f"invalid game result {i}")
        draw = result["result"] == "1/2-1/2"
        a_win = (result["result"] == "1-0") == (result["white"] == "a")
        outcome = 1 if draw else (0 if a_win else 2)
        observed[outcome] += 1
        scores[i // 2] += 2 - outcome
    if tuple(observed) != counts:
        raise ValueError("game results disagree with W/D/L totals")
    return scores
