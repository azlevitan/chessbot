#!/usr/bin/env python3
"""Opt an existing 400-game run into the 200-game cap between generations."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from loop import validate_state
from loop_lock import LoopLockError, run_lock
from run_layout import generation_dir, read_run_json, write_run_json


def update(run: Path, backup: Path | None) -> str:
    run = run.resolve()
    with run_lock(run):
        state = read_run_json(run)
        validate_state(state)
        gen = state["current_gen"]
        candidate = generation_dir(run, gen)
        if (state["stage"] != "selfplay" or state["best_gen"] >= gen
                or candidate.is_symlink() or (candidate.exists() and any(candidate.iterdir()))):
            raise ValueError("only update between generations, before self-play starts")
        cap = state["config"].get("match", {}).get("max_games")
        if cap == 200:
            return "Already using the 200-game cap."
        if cap != 400:
            raise ValueError("expected an explicit 400-game cap, leaving custom settings alone")
        change = f"Generation {gen} onward, match.max_games 400 -> 200"
        if backup is None:
            return f"Preview only. {change}. Supply --backup PATH to apply."
        if run in backup.resolve().parents or backup.resolve() == run:
            raise ValueError("choose a new backup file outside the run")
        if (run / "run.json").is_symlink() or os.path.lexists(run / "run.json.tmp"):
            raise ValueError("unexpected run.json link or pending checkpoint")
        state["config"]["match"]["max_games"] = 200
        validate_state(state)
        backup.parent.mkdir(parents=True, exist_ok=True)
        with backup.open("xb") as stream:
            stream.write((run / "run.json").read_bytes())
            stream.flush()
            os.fsync(stream.fileno())
        write_run_json(run, state)
        return f"Applied. {change}. Backup at {backup}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--backup", type=Path, help="apply and save original run.json here")
    args = parser.parse_args(argv)
    try:
        print(update(args.run, args.backup))
    except (OSError, ValueError, LoopLockError) as error:
        print(f"Cannot update match cap: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
