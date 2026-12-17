"""Freeze comparable training inputs and seal candidate artifacts outside the run."""
from pathlib import Path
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

TRIALS = {"A": (6, .30), "B": (6, .10), "C": (8, .10), "D": (6, .10)}
FILES = ("model.pt", "model.onnx", "train_history.jsonl", "train.json")


def freeze(run, state, pool, recipe="gen5", *, selected=False):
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
    sources = select_window(run, gen, cfg)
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
    frozen = dict(format="chessbot-comparison-v1", revision=revision(), run=str(run),
                generation=gen, incumbent=best, checkpoint=sha(champion / "model.pt"),
                config=cfg, seed=training_seed(cfg, gen), holdout=str(holdout),
                replay=list(map(str, replay)), replay_hashes=fingerprints(replay+[holdout]),
                human=list(map(str, train)), original_count=count, validation=val_hashes,
                original=base_hashes, extra=list(map(str, extra)),
                pool=str(pool) if pool else None, pool_hash=sha(pool/"manifest.json") if pool else None,
                trials={k:list(v) for k, v in TRIALS.items() if k != "D" or extra})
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
    require(name in TRIALS and name in plan["trials"], f"candidate {name} unavailable in this plan")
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
    human = plan["human"] + (plan["extra"] if budget or name == "D" else [])
    if budget:
        cfg = plan["trials"][name]
        blocks, ratio = cfg["blocks"], cfg["q_ratio"]
    else:
        blocks, ratio = plan["trials"][name]
    print(f"Training {name}, {cfg['steps']} steps, {blocks} blocks, q_ratio={ratio}", flush=True)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        stage = Path(tmp) / name
        stage.mkdir()
        training_process("train.py", *train_args([(plan["replay"], .5), (human, .5)]),
                         "--init", init, "--out", stage / "model.pt",
                         "--val", run / "supervised_val", "--selfplay-val", plan["holdout"],
                         "--seed", plan["seed"], "--q-ratio", ratio,
                         *(["--prefix-steps", *cfg["prefix_steps"]] if budget else []),
                         *(["--deepen"] if blocks == 8 else []),
                         *flags(cfg, ("steps", "batch_size", "lr", "weight_decay", "warmup_steps",
                                      "steps_per_epoch", "device", "val_samples")))
        summary = read_json(stage/"train.json")
        require(summary["blocks"] == blocks, "unexpected network depth for trial")
        summary.update(history_file="train_history.jsonl", candidate=name,
                       q_ratio=ratio, seed=plan["seed"])
        if budget:
            summary["recipe"] = cfg
        write_json_atomic(stage/"train.json", summary)
        require(summary["steps"] == cfg["steps"], "training did not complete")
        write_json_atomic(stage/"trained.json", training_record(stage, plan, name))
        stage.rename(pending)
    print(f"Saved {name} before export in {pending}", flush=True)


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
            and plan["config"] == normalize_config(state["config"]) and name in TRIALS,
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
