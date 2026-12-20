"""Freeze comparable training inputs and seal candidate artifacts outside the run."""
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import gen6
from config import normalize_config
from elite import sha
from run_layout import generation_dir, read_json, write_json_atomic
from shards import canonical, digest, require
from stage_support import flags, training_process
from window import train_args
from comparison_plan import FILES, TRIALS, freeze, normalize_recipes, recipe, validate_training
import learning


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
    if "experiment" in plan:
        settings = plan["experiment"]
        cfg["steps_per_epoch"] = settings["validation_steps"]
        options += ["--intermediate-selfplay", *flags(settings, ("compute_seconds",))]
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
        validate_training(plan, cfg, summary)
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


class ExportFailure(subprocess.CalledProcessError):
    """Only the exporter failed. Training and receipt errors remain fatal."""


def checked_pending(pending, plan, name):
    require(not pending.is_symlink(), "unexpected pending directory link")
    # Never give an unsuccessful export a candidate receipt or a published path.
    record = read_json(pending / "trained.json")
    require(canonical(record) == canonical(training_record(pending, plan, name)),
            f"{name} pending checkpoint changed")
    return record


def export_pending(work, pending, plan, name):
    record = checked_pending(pending, plan, name)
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
        except subprocess.CalledProcessError as failure:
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
            raise ExportFailure(failure.returncode, failure.cmd, failure.output, failure.stderr) from failure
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
            try:
                train_pending(work, pending, plan, name)
            except subprocess.CalledProcessError as error:
                write_json_atomic(work/f"{name}.failed.json",
                                  dict(plan=signature(plan), candidate=name, exit_code=error.returncode))
                raise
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
