"""Per-row training targets and weights layered over ``ChunkDataset``.

Three opt-in additions, each inert at its default:

* lambda-return WDL targets for self-play rows (``value_lambda < 1``);
* per-source multipliers on the WDL loss (``source_value_weights``);
* importance-sampling weights for prioritized sources (``importance``).

Self-play samples are stored back to back in game order. Each game's rows
alternate side to move, ``q_value`` is that ply's MCTS root value for the side
to move and ``outcome_wdl`` is the final result from the same perspective.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .chunk_dataset import ChunkDataset, read_sidecar
from .replay_buffer import open_samples

# Canonical start position with all castling rights and a zero halfmove clock.
START_BITBOARDS = np.array([
    0xFF00, 0x42, 0x24, 0x81, 0x08, 0x10,
    0x00FF000000000000, 0x4200000000000000, 0x2400000000000000,
    0x8100000000000000, 0x0800000000000000, 0x1000000000000000,
], dtype=np.uint64)


def soft_q(q: np.ndarray) -> np.ndarray:
    """``[Loss, Draw, Win]`` distribution for a scalar value, as in ``losses.wdl_loss``."""
    q = np.clip(q.astype(np.float32), -1.0, 1.0)
    return np.stack((np.clip(-q, 0, 1), 1 - np.abs(q), np.clip(q, 0, 1)), axis=-1)


def game_lengths(path: str | Path, records=None) -> np.ndarray:
    """Samples per game in file order, from the sidecar or legacy start detection.

    Legacy self-play always started at the initial position, which a game can
    only revisit with a nonzero halfmove clock, so rows encoding it with clock
    zero and full castling rights begin a game.
    """
    metadata = read_sidecar(path)
    total = metadata["samples"]
    listed = metadata.get("game_samples")
    if listed is not None:
        lengths = np.asarray(listed, dtype=np.int64)
        if lengths.ndim != 1 or np.any(lengths < 1) or int(lengths.sum()) != total:
            raise ValueError(f"{path}: game_samples must be positive and sum to samples")
        return lengths
    if metadata.get("opening_book") is not None:
        raise ValueError(f"{path}: book-opening chunks must list game_samples")
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    records = open_samples(path) if records is None else records
    starts = np.flatnonzero(
        np.all(records["bitboards"] == START_BITBOARDS, axis=1)
        & (records["halfmove_clock"] == 0) & ((records["castling_and_ep"] & 0x0F) == 0x0F))
    games = metadata.get("games")
    if not len(starts) or starts[0] != 0 or (games is not None and len(starts) != games):
        raise ValueError(f"{path}: cannot recover game boundaries "
                         f"(found {len(starts)} starts, sidecar lists {games} games)")
    return np.diff(np.append(starts, total))


def lambda_targets(q: np.ndarray, outcome: np.ndarray, lengths: np.ndarray,
                   lam: float) -> tuple[np.ndarray, np.ndarray]:
    """WDL lambda-returns and each row's weight on the true outcome.

    ``T[last] = onehot(z)``; ``T[t] = flip((1-lam)*softq(q[t+1]) + lam*T[t+1])``
    with ``flip([L, D, W]) = [W, D, L]``. Rows at the same distance from their
    game's end are processed together, so the loop runs once per ply.
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError("value lambda must be in [0, 1]")
    n = len(q)
    if int(np.sum(lengths)) != n:
        raise ValueError("game lengths must cover every row")
    ends = np.repeat(np.cumsum(lengths) - 1, lengths)
    distance = ends - np.arange(n)
    targets = np.zeros((n, 3), dtype=np.float32)
    targets[np.arange(n), outcome.astype(np.int64)] = 1.0  # rows with distance 0 keep this
    order = np.argsort(distance, kind="stable")
    bounds = np.searchsorted(distance[order], np.arange(int(distance.max(initial=0)) + 2))
    boot = soft_q(q)
    for k in range(1, len(bounds) - 1):
        rows = order[bounds[k]:bounds[k + 1]]
        if not len(rows):
            break
        mixed = (1 - lam) * boot[rows + 1] + lam * targets[rows + 1]
        targets[rows] = mixed[:, ::-1]
    return targets, (lam ** distance).astype(np.float32)


class TrainingTargets(Dataset):
    """Add ``wdl_target``, ``value_weight`` and ``sample_weight`` where enabled."""

    def __init__(self, base: ChunkDataset, ranges: list[tuple[int, int]], *,
                 value_lambda: float = 1.0, source_value_weights: list[float] | None = None,
                 importance: dict[int, np.ndarray] | None = None):
        self.base = base
        self.ranges = ranges
        self.value_lambda = float(value_lambda)
        weights = [1.0] * len(ranges) if source_value_weights is None else list(source_value_weights)
        if len(weights) != len(ranges):
            raise ValueError("one value weight is required per source")
        if any(not np.isfinite(w) or w < 0 for w in weights):
            raise ValueError("source value weights must be finite and nonnegative")
        self.source_value_weights = weights
        self.importance = importance or {}
        for index, values in self.importance.items():
            start, end = ranges[index]
            if values.shape != (end - start,):
                raise ValueError("importance weights must cover their source")
        self._targets: dict[int, np.ndarray] = {}
        self.outcome_weights: list[np.ndarray] = []
        if self.value_lambda < 1.0:
            for chunk, path in enumerate(base.paths):
                if read_sidecar(path).get("kind") != "selfplay" or base._samples[chunk] is None:
                    continue
                records = base._samples[chunk]
                targets, outcome = lambda_targets(records["q_value"], records["outcome_wdl"],
                                                  game_lengths(path, records), self.value_lambda)
                self._targets[chunk] = targets
                self.outcome_weights.append(outcome)

    def outcome_weight(self, q_ratio: float) -> float | None:
        """Mean weight on the true outcome across self-play rows (None if lambda = 1)."""
        if not self.outcome_weights:
            return None
        return float(np.concatenate(self.outcome_weights).mean() * (1 - q_ratio))

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int):
        return self.__getitems__([i])

    def __getitems__(self, indices: list[int]) -> dict[str, torch.Tensor]:
        batch = self.base.__getitems__(indices)
        if not len(indices):
            return batch
        global_rows = np.asarray(indices, dtype=np.int64)
        if self._targets:
            chunks, local = self.base._locate(indices)
            target = np.zeros((len(indices), 3), dtype=np.float32)
            target[np.arange(len(indices)), batch["wdl"].numpy()] = 1.0
            for chunk in np.unique(chunks):
                if int(chunk) in self._targets:
                    positions = np.flatnonzero(chunks == chunk)
                    target[positions] = self._targets[int(chunk)][local[positions]]
            batch["wdl_target"] = torch.from_numpy(target)
        if any(w != 1.0 for w in self.source_value_weights):
            weight = np.ones(len(indices), dtype=np.float32)
            for (start, end), w in zip(self.ranges, self.source_value_weights):
                weight[(global_rows >= start) & (global_rows < end)] = w
            batch["value_weight"] = torch.from_numpy(weight)
        if self.importance:
            weight = np.ones(len(indices), dtype=np.float32)
            for index, values in self.importance.items():
                start, end = self.ranges[index]
                inside = (global_rows >= start) & (global_rows < end)
                weight[inside] = values[global_rows[inside] - start]
            batch["sample_weight"] = torch.from_numpy(weight)
        return batch
