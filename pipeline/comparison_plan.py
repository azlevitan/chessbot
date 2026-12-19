"""Freeze shared inputs for candidate training, including optional trial budgets."""
import math
from pathlib import Path
import re

import gen6
from config import normalize_config
from elite import corpus, fingerprints, sha, verified_extra
from run_layout import generation_dir, read_json
from shards import require, revision, verify_import
from window import select_window, training_seed
import learning

TRIALS = {"A": (6, .30), "B": (6, .10), "C": (8, .10), "D": (6, .10)}
RECIPE_KEYS = {"blocks", "q_ratio", "human", "steps", "value_lambda", "min_outcome_weight",
               "supervised_value_weight", "recency_decay", "priority"}


def normalize_recipes(recipes, cfg, extra):
    """Keep names distinct on case-insensitive filesystems."""
    require(isinstance(recipes, dict) and recipes, "recipes must map names to settings")
    result, seen = {}, {"race", "confirmation"}
    for name, recipe in recipes.items():
        require(isinstance(name, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", name)
                and name.casefold() not in seen, f"invalid or conflicting recipe name {name!r}")
        seen.add(name.casefold())
        require(isinstance(recipe, dict) and set(recipe) <= RECIPE_KEYS, f"{name}: unknown recipe fields")
        full = {"blocks": 6, "human": "base", "steps": cfg["train"]["steps"], **recipe}
        require(type(full["blocks"]) is int and full["blocks"] in (6, 8), f"recipe {name}: blocks must be 6 or 8")
        require(full["human"] in ("base", "extra"), f"recipe {name}: human must be base or extra")
        require(full["human"] == "base" or extra, f"recipe {name} requires the extra human pool")
        require(type(full["steps"]) is int and full["steps"] >= 1, f"recipe {name}: steps must be positive")
        ratio = full.get("q_ratio")
        require(type(ratio) in (int, float) and math.isfinite(ratio) and 0 <= ratio <= 1,
                f"recipe {name}: q_ratio in [0, 1] is required")
        probe = {"selfplay": {}, "train": {k: full[k] for k in ("value_lambda", "min_outcome_weight",
                                                                 "priority") if k in full},
                 "window": {k: full[k] for k in ("recency_decay", "supervised_value_weight") if k in full}}
        learning.validate(probe)
        result[name] = full
    return result


def recipe(plan, name):
    """Recipe for a trial, including legacy A-D plans without recipes."""
    if "recipes" in plan:
        return plan["recipes"][name]
    blocks, ratio = plan["trials"][name]
    return {"blocks": blocks, "q_ratio": ratio, "human": "extra" if name == "D" else "base",
            "steps": plan["config"]["train"]["steps"]}


FILES = ("model.pt", "model.onnx", "train_history.jsonl", "train.json")


def freeze(run, state, pool, recipe="gen5", *, recipes=None, selected=False):
    """Require a fully verified distributed import. Never regenerate self-play."""
    gen, best = state["current_gen"], state["best_gen"]
    require(state["stage"] in (("selfplay", "train") if selected else ("selfplay",)) and best < gen,
            "expected a fresh import before running loop.py")
    target, champion = generation_dir(run, gen), generation_dir(run, best)
    if not selected:
        require(not any((target / p).exists() for p in (*FILES, "selection.json", "decision.json",
                                                        "match", "anchors", "remote.json")),
                "generation already started or selected")
    require(recipe in ("gen5", "gen6"), "unknown comparison recipe")
    if recipe == "gen6":
        require(recipes is None, "Gen 6 uses fixed budgets")
        require(pool, "Gen 6 requires the expanded Elite pool")
        previous = gen6.champion(run, state)
    cfg = normalize_config(state["config"])
    report = read_json(target / "distributed.json")
    plan = report["plan"]
    require(plan.get("comparison", recipe) == recipe, "wrong recipe for distributed job")
    verify_import(target, champion / "model.onnx", cfg, gen)
    indices = [c["index"] for w in report["workers"] for c in w["chunks"]]
    sp = cfg["selfplay"]
    n = (sp["games"] + sp["games_per_chunk"] - 1) // sp["games_per_chunk"]
    require(plan["incumbent"] == best and not report["local_fill"] and sorted(indices) == list(range(n)),
            "complete distributed results required")
    current = target / "selfplay"
    require(set(current.glob("*.bin")) == {current / f"chunk_{i:06d}.bin" for i in range(n)},
            "unexpected current self-play chunks")
    sampling = dict(cfg, window=dict(cfg["window"], supervised_weight=[.5], recency_decay=1))
    sources = select_window(run, gen, sampling if recipes is not None else cfg)
    require(len(sources) == 2 and [w for _, w in sources] == [.5, .5],
            "comparison requires 50/50 sampling at collection")
    replay = sources[0][0]
    train, count = corpus(run / "supervised")
    val, _ = corpus(run / "supervised_val")
    require(train == sources[1][0], "inconsistent supervised source")
    # Each distributed chunk contains complete games. Reserve one from this
    # generation before handing any training source list to the trainer.
    holdout = current / f"chunk_{n-1:06d}.bin"
    require(len(replay)>1 and holdout in replay, "need a whole held-out chunk plus training games")
    replay.remove(holdout)
    require(all(not p.samefile(holdout) for p in replay), "holdout aliases replay")
    base_hashes, val_hashes = fingerprints(train), fingerprints(val)
    extra = verified_extra(pool, base_hashes, val_hashes) if pool else []
    if recipes is not None:
        recipes = normalize_recipes(recipes, cfg, extra)
        trials = {name: [r["blocks"], r["q_ratio"]] for name, r in recipes.items()}
    else:
        trials = {k: list(v) for k, v in TRIALS.items() if k != "D" or extra}
    frozen = dict(format="chessbot-comparison-v1", revision=revision(), run=str(run),
                generation=gen, incumbent=best, checkpoint=sha(champion / "model.pt"),
                config=cfg, seed=training_seed(cfg, gen), holdout=str(holdout),
                replay=list(map(str, replay)), replay_hashes=fingerprints(replay+[holdout]),
                human=list(map(str, train)), original_count=count, validation=val_hashes,
                original=base_hashes, extra=list(map(str, extra)),
                pool=str(pool) if pool else None, pool_hash=sha(pool/"manifest.json") if pool else None,
                trials=trials)
    if recipes is not None:
        frozen["recipes"] = recipes  # absent from legacy plans, preserving their signatures
    return gen6.comparison(frozen, report, previous) if recipe == "gen6" else frozen


def configure(plan, *, training_seed=None, validation_steps=None, compute_seconds=None):
    """Bind experiment settings without changing the imported run's config."""
    if "recipes" not in plan and all(v is None for v in (training_seed, validation_steps, compute_seconds)):
        return plan
    require(plan.get("format") != gen6.FORMAT, "Gen 6 has a fixed training protocol")
    if training_seed is None:
        training_seed = plan["seed"]
    require(type(training_seed) is int and 0 <= training_seed < 2**64, "training seed must be uint64")
    if validation_steps is None:
        validation_steps = plan["config"]["train"]["steps_per_epoch"]
    require(type(validation_steps) is int and validation_steps > 0, "validation steps must be positive")
    settings = dict(training_seed=training_seed, validation_steps=validation_steps)
    if compute_seconds is not None:
        require(type(compute_seconds) in (int, float) and math.isfinite(compute_seconds)
                and compute_seconds > 0, "compute seconds must be finite and positive")
        settings["compute_seconds"] = compute_seconds
    return dict(plan, seed=training_seed, experiment=settings)


def validate_training(plan, cfg, summary):
    cap = plan.get("experiment", {}).get("compute_seconds")
    if cap is None:
        require(summary["steps"] == cfg["steps"], "training did not complete")
    else:
        steps, limit = summary["steps"], cfg["steps"]
        require(0 < steps <= limit and summary["compute_seconds"] == cap and summary["step_limit"] == limit
                and ((steps == limit and summary["stop_reason"] == "steps") or
                     (steps < limit and summary["stop_reason"] == "time" and summary["elapsed_seconds"] >= cap)),
                "training did not reach time or step limit")
    if "experiment" in plan:
        require(summary["intermediate_selfplay"] and summary["selfplay_val"] and summary["val"]
                and summary["elapsed_seconds"] >= summary["setup_seconds"] >= 0
                and summary["samples_seen"] == summary["steps"] * cfg["batch_size"]
                == sum(row["draws"] for row in summary["draw_counts"]), "incomplete trial measurements")
