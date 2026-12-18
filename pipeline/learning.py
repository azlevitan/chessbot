"""Optional learning-process settings (docs/RL_IMPROVEMENTS_PLAN.md), stdlib only.

None of these keys are in config.DEFAULTS: adding them there would change every
normalized saved config and break frozen comparison plans. Each is validated
only when present, and absent keys reproduce the original behaviour exactly.

selfplay.opening_book      path to a training-only book (relative to the repo)
selfplay.opening_fraction  probability that a game starts from the book
train.value_lambda         lambda-return WDL targets for self-play rows
train.min_outcome_weight   trainer guard on the mean outcome weight
train.priority             {"alpha": >0, "mix": [0, 1], "beta": >=0}
window.recency_decay       per-generation replay weight factor in (0, 1]
window.supervised_value_weight  WDL loss multiplier for human rows
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re

from run_layout import REPO_ROOT

OPENING_KEYS = ("opening_book", "opening_fraction")


def _finite(value, name, low=None, high=None, *, low_open=False):
    try:
        ok = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        ok = False
    if not ok:
        raise ValueError(f"{name} must be a finite number")
    if low is not None and (value <= low if low_open else value < low):
        raise ValueError(f"{name} must be {'greater than' if low_open else 'at least'} {low}")
    if high is not None and value > high:
        raise ValueError(f"{name} must be at most {high}")


def validate(cfg: dict) -> None:
    sp, train, window = cfg["selfplay"], cfg["train"], cfg["window"]
    present = [key for key in OPENING_KEYS if sp.get(key) is not None]
    if present and len(present) != 2:
        raise ValueError("selfplay.opening_book and selfplay.opening_fraction go together")
    if present:
        if not isinstance(sp["opening_book"], str) or not sp["opening_book"]:
            raise ValueError("selfplay.opening_book must be a nonempty path")
        _finite(sp["opening_fraction"], "selfplay.opening_fraction", 0, 1)
    if "selfplay_val" in train and (not isinstance(train["selfplay_val"], str) or not train["selfplay_val"].strip()):
        raise ValueError("train.selfplay_val requires a path")
    if "drift_tolerance" in train:
        _finite(train["drift_tolerance"], "train.drift_tolerance", 0)
    if "value_lambda" in train:
        _finite(train["value_lambda"], "train.value_lambda", 0, 1)
    if "min_outcome_weight" in train:
        _finite(train["min_outcome_weight"], "train.min_outcome_weight", 0, 1)
    if "priority" in train:
        priority = train["priority"]
        if not isinstance(priority, dict) or set(priority) - {"alpha", "mix", "beta"} or "alpha" not in priority:
            raise ValueError("train.priority must be an object with alpha and optional mix, beta")
        _finite(priority["alpha"], "train.priority.alpha", 0)
        _finite(priority.get("mix", 0.5), "train.priority.mix", 0, 1)
        _finite(priority.get("beta", 1.0), "train.priority.beta", 0)
    if "recency_decay" in window:
        _finite(window["recency_decay"], "window.recency_decay", 0, 1, low_open=True)
    if "supervised_value_weight" in window:
        _finite(window["supervised_value_weight"], "window.supervised_value_weight", 0)


def book_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def book_digest(value: str) -> str:
    return hashlib.sha256(book_path(value).read_bytes()).hexdigest()


def opening_flags(sp: dict) -> list[str]:
    """Engine flags for a configured book, else nothing."""
    if sp.get("opening_book") is None:
        return []
    return ["--opening-book", str(book_path(sp["opening_book"])),
            "--opening-fraction", repr(float(sp["opening_fraction"]))]


def opening_expected(sp: dict, digest: str | None = None) -> dict:
    """Sidecar fields a chunk made with this book must carry."""
    if sp.get("opening_book") is None:
        return {}
    return {"opening_book": digest or book_digest(sp["opening_book"]),
            "opening_fraction": float(sp["opening_fraction"])}


_GEN = re.compile(r"gen_([0-9]+)")


def chunk_generation(path: Path) -> int:
    """Generation of a ``gens/gen_NNNN/selfplay/chunk_*.bin`` path."""
    match = _GEN.fullmatch(Path(path).parent.parent.name)
    if match is None:
        raise ValueError(f"{path}: not inside a gen_NNNN/selfplay directory")
    return int(match.group(1))


def recency_sources(paths: list[Path], counts: list[int], share: float,
                    decay: float) -> list[tuple[list[Path], float]]:
    """Split self-play rows by generation, weighted by rows * decay**age.

    The newest generation has age 0. Weights sum to ``share``, so the human
    share is unchanged; decay 1 reproduces uniform per-row sampling in
    expectation (but with a different random stream, hence the caller keeps
    the single-source layout when the key is absent).
    """
    groups: dict[int, tuple[list[Path], int]] = {}
    for path, count in zip(paths, counts):
        files, rows = groups.get(chunk_generation(path), ([], 0))
        groups[chunk_generation(path)] = (files + [Path(path)], rows + count)
    newest = max(groups)
    raw = {gen: rows * decay ** (newest - gen) for gen, (_, rows) in groups.items()}
    total = sum(raw.values())
    return [(groups[gen][0], share * raw[gen] / total) for gen in sorted(groups, reverse=True)]


def train_flags(cfg: dict, sources: list[tuple[list[Path], float]],
                supervised: set[int]) -> list[str]:
    """Trainer flags for configured options; ``supervised`` holds human source indices."""
    train, window = cfg["train"], cfg["window"]
    flags = []
    if train.get("value_lambda", 1.0) != 1.0:
        flags += ["--value-lambda", repr(float(train["value_lambda"]))]
        if "min_outcome_weight" in train:
            flags += ["--min-outcome-weight", repr(float(train["min_outcome_weight"]))]
    weight = float(window.get("supervised_value_weight", 1.0))
    active = [i for i, (paths, w) in enumerate(sources) if paths and w > 0]
    if weight != 1.0 and supervised & set(active):
        flags += ["--source-value-weights",
                  ",".join(repr(weight if i in supervised else 1.0) for i in active)]
    priority = train.get("priority")
    selfplay = [position for position, i in enumerate(active) if i not in supervised]
    if priority and priority["alpha"] > 0 and selfplay:
        flags += ["--priority-alpha", repr(float(priority["alpha"])),
                  "--priority-mix", repr(float(priority.get("mix", 0.5))),
                  "--priority-beta", repr(float(priority.get("beta", 1.0))),
                  "--priority-sources", ",".join(map(str, selfplay))]
    return flags


def valid_games(info, expected):
    n = expected["games"]
    sizes = info.get("game_samples")
    if "game_samples" in info or "opening_book" in expected:
        if (not isinstance(sizes, list) or len(sizes) != n
                or any(type(s) is not int or not 0 < s <= expected["max_plies"] for s in sizes)
                or sum(sizes) != info.get("samples")):
            return False
    if "opening_book" not in expected:
        return not any(k in info for k in (*OPENING_KEYS, "opening_games"))
    count, fraction = info.get("opening_games"), expected["opening_fraction"]
    return (type(count) is int and 0 <= count <= n and (fraction != 0 or count == 0)
            and (fraction != 1 or count == n))
