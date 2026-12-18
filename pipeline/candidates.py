"""Freeze comparable training inputs and seal candidate artifacts outside the run."""
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import gen6
from config import normalize_config
from elite import corpus, fingerprints, sha, verified_extra
from run_layout import generation_dir, read_json, write_json_atomic
from shards import canonical, digest, require, revision, verify_import
from stage_support import flags, training_process
from window import select_window, train_args, training_seed
import learning

TRIALS = {"A": (6, .30), "B": (6, .10), "C": (8, .10), "D": (6, .10)}
RECIPE_KEYS = {"blocks", "q_ratio", "human", "steps", "value_lambda", "min_outcome_weight",
               "supervised_value_weight", "recency_decay", "priority"}


def normalize_recipes(recipes, cfg, extra):
    """Keep names distinct on case-insensitive filesystems."""
    require(isinstance(recipes, dict) and recipes, "recipes must map names to settings")
    result, seen = {}, {"race"}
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


def signature(plan):
    return digest(canonical(plan))


def artifacts(folder):
    return {name:sha(folder / name) for name in FILES}


def receipt(folder, plan, name, files=FILES):
    record = dict(candidate=name, plan=signature(plan), files={f: sha(folder/f) for f in files})
    if plan.get("format") == gen6.FORMAT:
        record["recipe"] = plan["trials"][name]
        gen6.validate_summary(plan, name, read_json(folder/"train.json"))
    return record


def checked(work, plan, name):
    require(name in plan["trials"] and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", name), f"candidate {name} unavailable in this plan")
    folder = work / name
    record = read_json(folder / "receipt.json")
    require(canonical(record) == canonical(receipt(folder, plan, name)),
            f"candidate {name} changed or belongs to another comparison")
    return record


TRAINED = ("model.pt", "train_history.jsonl", "train.json")


def training_record(folder, plan, name):
    return receipt(folder, plan, name, TRAINED)


def train_pending(work, pending, plan, name):
    run, cfg = Path(plan["run"]), plan["config"]["train"]
    init = generation_dir(run, plan["incumbent"]) / "model.pt"
    budget = plan.get("format") == gen6.FORMAT
    if budget:
        cfg = plan["trials"][name]
        spec = dict(cfg, human="extra")
    else:
        spec = recipe(plan, name)
    human = plan["human"] + (plan["extra"] if spec["human"] == "extra" else [])
    blocks, ratio = spec["blocks"], spec["q_ratio"]
    cfg = dict(cfg, steps=spec["steps"])
    print(f"Training {name}, {blocks} blocks, q_ratio={ratio}, {spec['steps']} steps", flush=True)
    sources = trial_sources(plan, spec, human)
    options = learning.train_flags(
        {"train": {k: spec[k] for k in ("value_lambda", "min_outcome_weight", "priority") if k in spec},
         "window": {k: spec[k] for k in ("supervised_value_weight",) if k in spec}},
        sources, {len(sources) - 1})
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        stage = Path(tmp) / name
        stage.mkdir()
        training_process("train.py", *train_args(sources), *options,
                         "--init", init, "--out", stage / "model.pt",
                         "--val", run / "supervised_val", "--selfplay-val", plan["holdout"],
                         "--seed", plan["seed"], "--q-ratio", ratio,
                         *(["--prefix-steps", *cfg["prefix_steps"]] if budget else []),
                         *(["--deepen"] if blocks == 8 else []),
                         *flags(cfg, ("steps", "batch_size", "lr", "weight_decay", "warmup_steps",
                                      "steps_per_epoch", "device", "val_samples", "drift_tolerance")))
        summary = read_json(stage/"train.json")
        require(summary["blocks"] == blocks, "unexpected network depth for trial")
        summary.update(history_file="train_history.jsonl", candidate=name,
                       q_ratio=ratio, seed=plan["seed"])
        if budget:
            summary["recipe"] = cfg
        elif "recipes" in plan:
            summary["recipe"] = spec
        write_json_atomic(stage/"train.json", summary)
        require(summary["steps"] == cfg["steps"], "training did not complete")
        write_json_atomic(stage/"trained.json", training_record(stage, plan, name))
        stage.rename(pending)
    print(f"Saved {name} before export in {pending}", flush=True)


def trial_sources(plan, spec, human):
    """50/50 replay and human sources; optional recency split of the frozen replay list."""
    replay = [Path(p) for p in plan["replay"]]
    decay = spec.get("recency_decay", 1.0)
    if decay < 1:
        counts = [read_json(p.with_suffix(".json"))["samples"] for p in replay]
        return [*learning.recency_sources(replay, counts, .5, decay), (human, .5)]
    return [(plan["replay"], .5), (human, .5)]


def export_pending(work, pending, plan, name):
    # Never give an unsuccessful export a candidate receipt or a published path.
    record = read_json(pending / "trained.json")
    require(canonical(record) == canonical(training_record(pending, plan, name)),
            f"{name} pending checkpoint changed")
    source = Path(plan["run"]) / "supervised_val"
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        stage = Path(tmp) / name
        stage.mkdir()
        for file in TRAINED:
            shutil.copyfile(pending/file, stage/file)
        require(record == training_record(stage, plan, name), "checkpoint copy changed")
        try:
            training_process("export_onnx.py", "--checkpoint", stage/"model.pt",
                             "--out", stage/"model.onnx", "--parity-source", source)
        except subprocess.CalledProcessError:
            print(f"Export failed. Retry train --candidates {name} to reuse {pending}.",
                  file=sys.stderr, flush=True)
            if (stage/"model.onnx").is_file():
                with tempfile.TemporaryDirectory(dir=pending) as probe:
                    try:
                        training_process("trial_diagnostics.py", "--checkpoint", stage/"model.pt",
                                         "--onnx", stage/"model.onnx", "--source", source,
                                         "--out", Path(probe)/"parity.json")
                        (Path(probe)/"parity.json").replace(pending/"parity.json")
                        print(f"Diagnostic report: {pending / 'parity.json'}", flush=True)
                    except (OSError, subprocess.CalledProcessError) as error:
                        print(f"Could not run diagnostics: {error}", file=sys.stderr)
            raise
        require(record == training_record(stage, plan, name), "checkpoint changed during export")
        write_json_atomic(stage/"receipt.json", receipt(stage, plan, name))
        stage.rename(work/name)
    # Delete only known files after the published candidate passes verification.
    checked(work, plan, name)
    for file in (*TRAINED, "trained.json", "parity.json"):
        (pending / file).unlink(missing_ok=True)
    if not any(pending.iterdir()):
        pending.rmdir()


def train_one(work, plan, name):
    require(name in plan["trials"], f"candidate {name} unavailable in this plan")
    folder = work / name
    if not folder.exists():
        pending = work / f"{name}.pending"
        require(not pending.is_symlink(), "unexpected pending directory link")
        if pending.exists():
            print(f"Reusing {name} training, retrying export only", flush=True)
        else:
            train_pending(work, pending, plan, name)
        export_pending(work, pending, plan, name)
    checked(work, plan, name)
    return read_json(folder/"train.json")


def select(work, plan, name, apply):
    record = checked(work, plan, name)
    gen6.compare_draws(work, plan, {"A", name})
    run = Path(plan["run"])
    target = generation_dir(run, plan["generation"])
    if not apply:
        print(f"Preview only. {name} would challenge generation {plan['incumbent']}. Pass --apply to select.")
        return
    # Publish only a pointer. The locked training stage installs this exact
    # candidate and the existing loop owns the independent promotion decision.
    write_json_atomic(target/"selection.json", dict(work=str(work), **record))
    print(f"Selected {name}. Keep the comparison directory until loop.py finishes.")


def verified_selection(run, target, state):
    selection = read_json(target/"selection.json")
    work, name = Path(selection["work"]), selection["candidate"]
    plan = read_json(work/"plan.json")
    champion = generation_dir(run, state["best_gen"])
    require(plan["run"] == str(run) and plan["generation"] == state["current_gen"]
            and plan["incumbent"] == state["best_gen"] and plan["checkpoint"] == sha(champion/"model.pt")
            and plan["config"] == normalize_config(state["config"]) and name in plan["trials"],
            "run changed after selection")
    require(canonical(selection) == canonical(dict(work=str(work), **checked(work, plan, name))),
            "selection receipt changed")
    if plan.get("format") == gen6.FORMAT:
        fresh = freeze(run, state, Path(plan["pool"]), "gen6", selected=True)
        require(signature(plan) == signature(fresh), "comparison inputs changed after selection")
        gen6.compare_draws(work, plan, {"A", name})
    return selection


def install_selection(run, target, state):
    selection = verified_selection(run, target, state)
    work, name = Path(selection["work"]), selection["candidate"]
    with tempfile.TemporaryDirectory(dir=target) as tmp:
        for file in FILES:
            pending = Path(tmp)/file
            shutil.copyfile(work/name/file, pending)
            require(sha(pending) == selection["files"][file], "candidate copy changed")
            pending.replace(target/file)
