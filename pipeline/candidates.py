"""Freeze comparable training inputs and seal candidate artifacts outside the run."""
from pathlib import Path
import shutil
import tempfile

from config import normalize_config
from elite import corpus, fingerprints, sha, verified_extra
from run_layout import generation_dir, read_json, write_json_atomic
from shards import canonical, digest, require, revision, verify_import
from stage_support import flags, training_process
from window import select_window, train_args, training_seed

TRIALS = {"A": (6, .30), "B": (6, .10), "C": (8, .10), "D": (6, .10)}
FILES = ("model.pt", "model.onnx", "train_history.jsonl", "train.json")


def freeze(run, state, pool):
    """Require a fully verified distributed import. Never regenerate self-play."""
    gen, best = state["current_gen"], state["best_gen"]
    require(state["stage"] == "selfplay" and best < gen, "expected a fresh import before running loop.py")
    target, champion = generation_dir(run, gen), generation_dir(run, best)
    require(not any((target / p).exists() for p in (*FILES, "selection.json", "decision.json", "match")),
            "generation already started or selected")
    cfg = normalize_config(state["config"])
    report = read_json(target / "distributed.json")
    plan = report["plan"]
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
    return dict(format="chessbot-comparison-v1", revision=revision(), run=str(run),
                generation=gen, incumbent=best, checkpoint=sha(champion / "model.pt"),
                config=cfg, seed=training_seed(cfg, gen), holdout=str(holdout),
                replay=list(map(str, replay)), replay_hashes=fingerprints(replay+[holdout]),
                human=list(map(str, train)), original_count=count, validation=val_hashes,
                original=base_hashes, extra=list(map(str, extra)),
                pool=str(pool) if pool else None, pool_hash=sha(pool/"manifest.json") if pool else None,
                trials={k:list(v) for k, v in TRIALS.items() if k != "D" or extra})


def signature(plan):
    return digest(canonical(plan))


def artifacts(folder):
    return {name:sha(folder / name) for name in FILES}


def checked(work, plan, name):
    require(name in plan["trials"], "D requires the extra human pool when creating the comparison")
    folder = work / name
    record = read_json(folder / "receipt.json")
    require(record == dict(candidate=name, plan=signature(plan), files=artifacts(folder)),
            f"candidate {name} changed or belongs to another comparison")
    return record


def train_one(work, plan, name):
    require(name in plan["trials"], f"candidate {name} unavailable in this plan")
    folder = work / name
    if not folder.exists():
        run, cfg = Path(plan["run"]), plan["config"]["train"]
        init = generation_dir(run, plan["incumbent"]) / "model.pt"
        human = plan["human"] + (plan["extra"] if name == "D" else [])
        blocks, ratio = plan["trials"][name]
        print(f"Training {name}, {blocks} blocks, q_ratio={ratio}", flush=True)
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            stage = Path(tmp) / name
            stage.mkdir()
            training_process("train.py", *train_args([(plan["replay"], .5), (human, .5)]),
                             "--init", init, "--out", stage / "model.pt",
                             "--val", run / "supervised_val", "--selfplay-val", plan["holdout"],
                             "--seed", plan["seed"], "--q-ratio", ratio,
                             *(["--deepen"] if blocks == 8 else []),
                             *flags(cfg, ("steps", "batch_size", "lr", "weight_decay", "warmup_steps",
                                          "steps_per_epoch", "device", "val_samples")))
            summary = read_json(stage/"train.json")
            require(summary["blocks"] == blocks, "unexpected network depth for trial")
            summary.update(history_file="train_history.jsonl", candidate=name,
                           q_ratio=ratio, seed=plan["seed"])
            write_json_atomic(stage/"train.json", summary)
            training_process("export_onnx.py", "--checkpoint", stage/"model.pt",
                             "--out", stage/"model.onnx", "--parity-source", run/"supervised_val")
            write_json_atomic(stage/"receipt.json", dict(candidate=name, plan=signature(plan),
                                                         files=artifacts(stage)))
            stage.rename(folder)
    checked(work, plan, name)
    return read_json(folder/"train.json")


def select(work, plan, name, apply):
    record = checked(work, plan, name)
    run = Path(plan["run"])
    target = generation_dir(run, plan["generation"])
    if not apply:
        print(f"Preview only. {name} would challenge generation {plan['incumbent']}. Pass --apply to select.")
        return
    # Publish only a pointer. The locked training stage installs this exact
    # candidate and the existing loop owns the independent promotion decision.
    write_json_atomic(target/"selection.json", dict(work=str(work), **record))
    print(f"Selected {name}. Keep the comparison directory until loop.py finishes.")


def install_selection(run, target, state):
    selection = read_json(target/"selection.json")
    work, name = Path(selection["work"]), selection["candidate"]
    plan = read_json(work/"plan.json")
    champion = generation_dir(run, state["best_gen"])
    require(plan["run"] == str(run) and plan["generation"] == state["current_gen"]
            and plan["incumbent"] == state["best_gen"] and plan["checkpoint"] == sha(champion/"model.pt")
            and plan["config"] == normalize_config(state["config"]) and name in TRIALS,
            "run changed after selection")
    require(selection == dict(work=str(work), **checked(work, plan, name)), "selection receipt changed")
    with tempfile.TemporaryDirectory(dir=target) as tmp:
        for file in FILES:
            pending = Path(tmp)/file
            shutil.copyfile(work/name/file, pending)
            require(sha(pending) == selection["files"][file], "candidate copy changed")
            pending.replace(target/file)
