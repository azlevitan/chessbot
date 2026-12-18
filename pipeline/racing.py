"""Successive-elimination racing of challengers against one control (Sutton & Barto Ch. 2).

Choosing among k candidates with noisy match results is a k-armed bandit. The
race plays blocks of colour-swapped opening pairs. In each round every
surviving candidate plays the *same* fresh openings against the control. Pair
scores (0..4 half-points) give each candidate a mean score and a profile-
likelihood interval (as in ``paired.py``). The control is an arm with known
score 0.5. An arm is dropped when its upper bound falls below the best lower
bound. The race ends with one survivor, at the pair budget or when the book
runs out. Among indistinguishable survivors the earliest in ``order`` wins,
so listing cheaper options first prefers them when the gain is unclear.

This is a screening tool. Promotion still needs the SPRT match in the loop.
"""

from __future__ import annotations

from collections.abc import Callable
from statistics import NormalDist

import paired

CONTROL = "control"


def score_interval(scores: list[int], confidence: float) -> tuple[float, float]:
    """Profile-likelihood interval for the mean pair score in [0, 1]."""
    counts = paired.histogram(scores)
    mean = sum(scores) / (4 * len(scores))
    critical = NormalDist().inv_cdf((1 - confidence) / 2) ** 2

    def endpoint(outside):
        inside = mean
        for _ in range(44):
            mid = (inside + outside) / 2
            if 2 * paired._loss(counts, mid) <= critical:
                inside = mid
            else:
                outside = mid
        return inside

    return endpoint(0.0), endpoint(1.0)


def summarize(scores: dict[str, list[int]], confidence: float) -> dict[str, dict]:
    rows = {CONTROL: {"pairs": 0, "score": 0.5, "lower": 0.5, "upper": 0.5}}
    for name, values in scores.items():
        if values:
            lower, upper = score_interval(values, confidence)
            rows[name] = {"pairs": len(values), "score": sum(values) / (4 * len(values)),
                          "lower": lower, "upper": upper}
    return rows


def eliminate(survivors: list[str], rows: dict[str, dict]) -> list[str]:
    best_lower = max(rows[name]["lower"] for name in survivors)
    return [name for name in survivors if rows[name]["upper"] >= best_lower]


def race(play_block: Callable[[str, int, int], list[int]], candidates: list[str], *,
         block_pairs: int, max_pairs: int, book_pairs: int, confidence: float = 0.95,
         control_first: bool = True, history: dict | None = None) -> dict:
    """Run the race. ``play_block(candidate, offset, pairs)`` returns pair scores.

    ``history`` maps candidate -> pair scores already played from offset 0, for
    resumption; it must hold whole rounds.
    """
    if len(set(candidates)) != len(candidates) or not candidates or CONTROL in candidates:
        raise ValueError("candidates must be distinct, nonempty and not named control")
    if (any(type(x) is not int or x < 1 for x in (block_pairs, max_pairs, book_pairs))
            or max_pairs < block_pairs or not 0 < confidence < 1):
        raise ValueError("require 1 <= block_pairs <= max_pairs and 0 < confidence < 1")
    max_pairs = min(max_pairs, book_pairs)
    order = [CONTROL, *candidates] if control_first else [*candidates, CONTROL]
    history = history or {}
    if set(history) - set(candidates):
        raise ValueError("history contains an unknown candidate")
    scores = {name: list(history.get(name, [])) for name in candidates}
    for name, values in scores.items():
        if len(values) > max_pairs or (len(values) % block_pairs and len(values) != max_pairs):
            raise ValueError(f"{name}: saved blocks do not align with the race")
        if values:
            paired.histogram(values)
    survivors = list(order)
    rounds, offset = [], 0
    while True:
        alive = [name for name in survivors if name != CONTROL]
        if len(survivors) == 1 or not alive or offset >= max_pairs:
            break
        count = min(block_pairs, max_pairs - offset)
        for name in alive:
            if len(scores[name]) == offset:
                block = play_block(name, offset, count)
                if len(block) != count:
                    raise ValueError(f"{name}: block returned {len(block)} pairs, expected {count}")
                paired.histogram(block)
                scores[name].extend(block)
        offset += count
        rows = summarize({name: scores[name][:offset] for name in alive}, confidence)
        survivors = eliminate(survivors, rows)
        rounds.append({"pairs": offset, "survivors": list(survivors),
                       "arms": {name: rows[name] for name in rows if name == CONTROL or name in alive}})
        if any(len(scores[name]) > offset for name in alive if name not in survivors):
            raise ValueError("history contains scores after elimination")
    if any(len(values) > offset for values in scores.values()):
        raise ValueError("history contains scores after the end of the race")
    final = summarize(scores, confidence)
    winner = next(name for name in order if name in survivors)
    return {"format": "chessbot-race-v1", "order": order, "confidence": confidence,
            "block_pairs": block_pairs, "max_pairs": max_pairs, "pairs": offset,
            "winner": winner, "survivors": survivors, "rounds": rounds,
            "arms": final, "scores": scores,
            "decided": len(survivors) == 1}
