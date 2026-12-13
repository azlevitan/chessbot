"""Pentanomial likelihood for colour-swapped opening pairs (SPEC §9)."""

from __future__ import annotations

import math

import elo


def histogram(scores: list[int]) -> list[int]:
    """One observation per opening, measured in half-points across its two games."""
    if not scores or any(type(s) is not int or not 0 <= s <= 4 for s in scores):
        raise ValueError("expected nonempty pair scores in 0..4")
    return [scores.count(i) for i in range(5)]


def _loss(counts: list[int], mean: float) -> float:
    """Log-likelihood loss from constraining the mean of a five-category sample.

    Maximize sum c_i log(1 + lambda*(i/4 - mean)). Parameter t maps the
    feasible lambda interval [-1/(1-mean), 1/mean] onto [0, 1]. The endpoints
    allow probability on an unobserved extreme, e.g. when every pair drew.
    """
    mean = min(max(mean, 1e-15), 1 - 1e-15)
    terms = [(c, (1 - i/4) / (1 - mean), (i/4) / mean)
             for i, c in enumerate(counts) if c]
    left, right = 0.0, 1.0
    for _ in range(50):
        t = (left + right) / 2
        slope = sum(c * (b - a) / ((1 - t)*a + t*b) for c, a, b in terms)
        if slope > 0:
            left = t
        else:
            right = t
    t = (left + right) / 2
    return max(0.0, sum(c * math.log((1 - t)*a + t*b) for c, a, b in terms))


def elo_ci95(scores: list[int]) -> tuple[float, float]:
    """Approximate pointwise interval by inverting the likelihood ratio test."""
    counts = histogram(scores)
    mean = sum(scores) / (4 * len(scores))

    def endpoint(outside):
        inside = mean
        for _ in range(44):
            mid = (inside + outside) / 2
            if 2 * _loss(counts, mid) <= 3.841458820694124:
                inside = mid  # chi-square, one degree of freedom
            else:
                outside = mid
        return elo.score_to_elo(inside, 2 * len(scores))

    return endpoint(0.0), endpoint(1.0)


def llr(scores: list[int], elo0: float, elo1: float) -> float:
    counts = histogram(scores)
    s0, s1 = elo.hypotheses(elo0, elo1)
    # Mirrored hypotheses and a symmetric histogram give an exact tie.
    # Roundoff from two profile fits must not trigger promotion at the cap.
    if elo0 == -elo1 and counts == counts[::-1]:
        return 0.0
    return _loss(counts, s0) - _loss(counts, s1)


def decide(scores, args) -> dict | None:
    lower, upper = elo.sprt_bounds(args.alpha, args.beta)
    likelihood = llr(scores, args.elo0, args.elo1)
    games = 2 * len(scores)
    if likelihood >= upper:
        reason, promoted = "sprt_accept", True
    elif likelihood <= lower:
        reason, promoted = "sprt_reject", False
    elif games >= args.max_games:
        reason, promoted = "max_games", likelihood > 0
    else:
        return None
    score = sum(scores) / (2 * games)
    return {"promoted": promoted, "reason": reason, "games": games,
            "score": score, "elo": elo.score_to_elo(score, games),
            "elo_ci95": list(elo_ci95(scores)), "llr": likelihood,
            "pair_counts": histogram(scores)}
