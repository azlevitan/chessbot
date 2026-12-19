"""Reproducible source-weighted sampling without a dataset-sized index list."""

from __future__ import annotations

from collections.abc import Iterator
import hashlib
from operator import index

import numpy as np
from torch.utils.data import Sampler


class WeightedSourceSampler(Sampler[int]):
    """Draw a weighted source, then a uniform row; each iterator resets its seed."""

    def __init__(
        self, source_ranges: list[tuple[int, int]], weights: list[float],
        num_samples: int, seed: int, *, track_draws: bool = False, prefixes=(),
        row_probabilities: dict[int, np.ndarray] | None = None, draw_batch: int = 4096,
    ):
        """``row_probabilities`` maps a source index (caller order) to a
        distribution over that source's rows; other sources stay uniform."""
        self.num_samples = index(num_samples)
        self.seed = index(seed)
        if self.num_samples < 0 or self.seed < 0:
            raise ValueError("num_samples and seed must be nonnegative")
        weights = np.asarray(weights, dtype=np.float64)
        if weights.ndim != 1 or len(weights) != len(source_ranges):
            raise ValueError("one weight is required per source range")
        if not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("weights must be finite and nonnegative")
        row_probabilities = row_probabilities or {}
        ranges, active_weights, cdfs = [], [], []
        for number, ((start, end), weight) in enumerate(zip(source_ranges, weights)):
            start, end = index(start), index(end)
            if not 0 <= start <= end <= np.iinfo(np.int64).max:
                raise ValueError("source ranges must satisfy 0 <= start <= end <= int64 max")
            if start < end and weight > 0:
                ranges.append((start, end))
                active_weights.append(weight)
                cdfs.append(self._cdf(row_probabilities.get(number), end - start))
        if self.num_samples and not ranges:
            raise ValueError("sampling requires a nonempty source with positive weight")
        self._ranges = ranges
        self._cdfs = cdfs
        self.track_draws = track_draws
        # A timed trial uses one loader batch per draw batch, with no prefetch.
        self.draw_batch = index(draw_batch)
        if self.draw_batch < 1:
            raise ValueError("draw batch must be positive")
        self._counts = []
        self._seen = []
        self.prefixes = sorted(set(map(index, prefixes)))
        if any(not 0 < n <= self.num_samples for n in self.prefixes):
            raise ValueError("draw checkpoints must be within the sample stream")
        self.draw_hashes: dict[str, str] = {}
        self._weights = np.asarray(active_weights, dtype=np.float64)
        if ranges:
            # Scale first so even very large finite weights normalize safely.
            self._weights /= self._weights.max()
            self._weights /= self._weights.sum()

    @staticmethod
    def _cdf(probs, rows: int):
        if probs is None:
            return None
        probs = np.asarray(probs, dtype=np.float64)
        if probs.shape != (rows,) or not np.all(np.isfinite(probs)) or np.any(probs < 0):
            raise ValueError("row probabilities must be finite, nonnegative and cover the source")
        cdf = np.cumsum(probs)
        if cdf[-1] <= 0:
            raise ValueError("row probabilities must have a positive sum")
        return cdf / cdf[-1]

    @property
    def draw_counts(self):
        return [dict(draws=count, distinct=int(np.count_nonzero(seen)))
                for count, seen in zip(self._counts, self._seen)]

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self) -> Iterator[int]:
        # A different row range can change rejection sampling. Keep source
        # choices and each source's row stream independent across candidates.
        if self.track_draws:
            # One byte per record, allocated only for comparison training.
            self._seen = [np.zeros(end - start, dtype=bool) for start, end in self._ranges]
            self._counts = [0] * len(self._seen)
        streams = np.random.SeedSequence(self.seed).spawn(len(self._ranges) + 1)
        choice, *rows = [np.random.default_rng(stream) for stream in streams]
        self.draw_hashes = {}
        checksum = hashlib.sha256()
        for offset in range(0, self.num_samples, self.draw_batch):
            n = min(self.draw_batch, self.num_samples - offset)
            sources = choice.choice(len(rows), size=n, p=self._weights)
            indices = np.empty(n, dtype=np.int64)
            for i, (start, end) in enumerate(self._ranges):
                mask = sources == i
                count = np.count_nonzero(mask)
                if self._cdfs[i] is None:
                    values = rows[i].integers(start, end, size=count)
                else:
                    drawn = np.searchsorted(self._cdfs[i], rows[i].random(count), side="right")
                    values = start + np.minimum(drawn, end - start - 1)
                if self.track_draws:
                    self._counts[i] += len(values)
                    self._seen[i][values - start] = True
                indices[mask] = values
            if self.prefixes:
                # A global index identifies both the source and its row under
                # the frozen source order. Never retain the whole draw stream.
                start = 0
                for count in self.prefixes:
                    if offset < count <= offset + n:
                        checksum.update(indices[start:count-offset].astype("<i8", copy=False))
                        self.draw_hashes[str(count)] = checksum.hexdigest()
                        start = count - offset
                checksum.update(indices[start:].astype("<i8", copy=False))
            yield from indices.tolist()
