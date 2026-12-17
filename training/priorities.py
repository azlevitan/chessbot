"""Prioritized replay by search surprise (Sutton & Barto §8.4, §5.5).

A row's priority is how much the initial network disagrees with what self-play
learned there: the KL divergence from the network's policy to the search visit
distribution, plus the gap between the network's value and the game result.
"""

from __future__ import annotations

import hashlib
import time

import numpy as np
import torch

from losses import masked_logits


def score_rows(model, dataset, start: int, end: int, device: torch.device,
               batch_size: int = 1024) -> np.ndarray:
    """Priority for each global row in ``[start, end)``, without changing the model."""
    was_training = model.training
    model.to(device).eval()
    scores = np.empty(end - start, dtype=np.float64)
    try:
        with torch.no_grad():
            for offset in range(start, end, batch_size):
                rows = list(range(offset, min(offset + batch_size, end)))
                batch = dataset.__getitems__(rows)
                policy, wdl = model(batch["planes"].to(device))
                target = batch["policy"].to(device)
                log_p = torch.log_softmax(masked_logits(policy, batch["legal_mask"].to(device)), -1)
                kl = (target * (target.clamp_min(1e-30).log() - log_p)).sum(-1)
                probs = wdl.softmax(-1)
                value = probs[:, 2] - probs[:, 0]
                outcome = batch["wdl"].to(device).to(value.dtype) - 1
                surprise = kl.clamp_min(0) + (value - outcome).abs()
                scores[offset - start:offset - start + len(rows)] = surprise.double().cpu().numpy()
    finally:
        model.train(was_training)
    return scores


def probabilities(priority: np.ndarray, alpha: float, mix: float) -> np.ndarray:
    """Mix uniform sampling with ``priority**alpha`` so every row stays reachable."""
    if not np.all(np.isfinite(priority)) or np.any(priority < 0):
        raise ValueError("priorities must be finite and nonnegative")
    if alpha < 0 or not 0 <= mix <= 1:
        raise ValueError("require alpha >= 0 and 0 <= mix <= 1")
    n = len(priority)
    scaled = np.power(priority + 1e-6, alpha)
    return (1 - mix) / n + mix * scaled / scaled.sum()


def importance_weights(probs: np.ndarray, beta: float) -> np.ndarray:
    """``(N p)^-beta`` normalized so the largest weight is 1."""
    if beta < 0:
        raise ValueError("beta must be nonnegative")
    raw = np.power(len(probs) * probs, -beta)
    return (raw / raw.max()).astype(np.float32)


def prioritize(model, dataset, ranges, sources: list[int], device, *, alpha: float,
               mix: float, beta: float) -> tuple[dict, dict, dict]:
    """Return per-source sampling probabilities, IS weights and a summary."""
    probs, weights, summary = {}, {}, {"alpha": alpha, "mix": mix, "beta": beta, "sources": {}}
    started = time.perf_counter()
    for index in sources:
        start, end = ranges[index]
        if start == end:
            continue
        priority = score_rows(model, dataset, start, end, device)
        probs[index] = probabilities(priority, alpha, mix)
        weights[index] = importance_weights(probs[index], beta)
        summary["sources"][str(index)] = {
            "rows": end - start,
            "priority_mean": float(priority.mean()),
            "priority_p90": float(np.quantile(priority, 0.9)),
            "max_over_uniform": float(probs[index].max() * (end - start)),
            "min_weight": float(weights[index].min()),
            "sha256": hashlib.sha256(priority.astype("<f8").tobytes()).hexdigest(),
        }
    summary["seconds"] = time.perf_counter() - started
    return probs, weights, summary
