"""The Gen 6 training-budget comparison, independent of legacy A–D plans."""
import csv
import json
import math
from pathlib import Path

from config import DEFAULTS, normalize_config
from elite import sha
from run_layout import REPO_ROOT, generation_dir, read_json
from shards import canonical, digest, implementation, require
from stage_support import decision_ready

FORMAT = "chessbot-comparison-v2"
BUDGETS = {"A": 4000, "B": 8000, "C": 12000}
OPTIMIZER = ("batch_size", "lr", "weight_decay", "warmup_steps", "steps_per_epoch")


def champion(run, state):
    """Check the saved D publication and its original signed training settings."""
    import candidates

    require((state["current_gen"], state["best_gen"]) == (6, 5), "expected Gen 6 from Gen 5")
    directory = generation_dir(run, 5)
    selection = read_json(directory / "selection.json")
    work = Path(selection["work"])
    plan = read_json(work / "plan.json")
    require(plan["run"] == str(run) and plan["generation"] == 5 and plan["incumbent"] == 4
            and plan["trials"]["D"] == [6, .1]
            and selection == dict(work=str(work), **candidates.checked(work, plan, "D"))
            and selection["files"] == candidates.artifacts(directory), "installed D or its receipt changed")
    train = read_json(directory / "train.json")
    require([train[k] for k in ("candidate", "blocks", "q_ratio", "steps")] == ["D", 6, .1, 4000],
            "unexpected incumbent training")
    decision = decision_ready(directory / "decision.json")
    require(decision and decision["promoted"] is True and decision["reason"] == "sprt_accept"
            and decision["games"] == 80 and decision["score"] == .73125
            and decision["pair_counts"] == [1, 2, 11, 11, 15], "unexpected Gen 5 decision")
    ladder = json.loads((run / "ladder.json").read_text())
    with (run / "report.tsv").open(newline="") as stream:
        row = next((r for r in csv.DictReader(stream, delimiter="\t") if r["gen"] == "5"), None)
    require(row and len(ladder) >= 2 and ladder[-2]["gen"] == 4 and ladder[-1]["gen"] == 5
            and math.isclose(ladder[-1]["elo"], ladder[-2]["elo"] + decision["elo"])
            and float(row["ladder_elo"]) == ladder[-1]["elo"] and row["promoted"] == "True"
            and row["reason"] == decision["reason"] and float(row["score"]) == decision["score"],
            "inconsistent Gen 5 ladder or report")
    for player in ("random", "material"):
        key = f"vs_{player}"
        anchor = read_json(directory / "anchors" / f"{key}.json")
        require(anchor["games"] == 20 and anchor["a_score"] == ladder[-1][key] == float(row[key]) == 1,
                f"unexpected Gen 5 {player} anchor")

    check_settings(normalize_config(state["config"]), plan)
    return plan


def check_settings(cfg, plan):
    require(all(cfg["train"][k] == plan["config"]["train"][k] == DEFAULTS["train"][k]
                for k in OPTIMIZER), "optimizer settings differ from D")
    sp = cfg["selfplay"]
    require((sp["games"], sp["games_per_chunk"], sp["sims"]) == (1200, 50, 400)
            and cfg["window"]["generations"] == 4, "expected 24 x 50 games at 400 sims, four generations")
    require(all(cfg["match"][k] == v for k, v in DEFAULTS["match"].items())
            and cfg["anchors"]["games"] == 20 and sp.get("infer_batch") == 32
            and cfg["match"].get("infer_batch", 32) == 32, "unexpected promotion or batch settings")


def check_data(plan, meta):
    require(plan["original_count"] + meta["added"] == 16_000_075 and meta["test_games"] == 1000,
            "wrong Elite training or test pool")
    replay = [Path(p) for p in plan["replay"]] + [Path(plan["holdout"])]
    for gen in range(3, 7):
        directory = generation_dir(plan["run"], gen) / "selfplay"
        chunks = [p for p in replay if p.parent == directory]
        require(set(chunks) == set(directory.glob("chunk_*.bin"))
                and sum(read_json(p.with_suffix(".json"))["games"] for p in chunks) == 1200,
                f"expected a complete replay window, check generation {gen}")
    require(read_json(Path(plan["holdout"]).with_suffix(".json"))["games"] == 50,
            "expected a whole 50-game holdout")


def comparison(plan, report, previous):
    """Bind shared inputs once, then sign the exact schedule for each independent trial."""
    require(plan["extra"] and plan["pool_hash"] == previous["pool_hash"],
            "use D's original expanded Elite pool")
    meta = read_json(Path(plan["pool"]) / "manifest.json")
    check_data(plan, meta)
    source = report["plan"]
    require(source["revision"] == plan["revision"] and source["source_sha256"] == implementation(),
            "distributed revision or source changed")
    trainer = {str(p.relative_to(REPO_ROOT)): sha(p) for folder in ("training", "training/data", "training/models")
               for p in (REPO_ROOT / folder).glob("*.py")}
    shared = dict(plan, format=FORMAT, recipe="gen6", distributed_sha256=digest(canonical(report)),
                  source_sha256=source["source_sha256"], extra_hashes=meta["extra"],
                  trainer_sha256=digest(canonical(trainer)),
                  benchmark_sha256=sha(REPO_ROOT / "engine/data/benchmark.txt"))
    del shared["trials"]
    return dict(shared, trials=recipes(shared))


def recipes(shared):
    cfg = shared["config"]["train"]
    common = dict(format="chessbot-budget-v1", inputs_sha256=digest(canonical(shared)),
                  blocks=6, channels=64, q_ratio=.1, seed=shared["seed"],
                  human="original+extra", weights=[.5, .5], sampler="independent-streams-v1",
                  val_samples=cfg.get("val_samples", 4096), device=cfg["device"],
                  optimizer="fresh-adamw", schedule="linear-warmup-cosine-per-budget",
                  lr_floor=cfg["lr"] * .1, **{k: cfg[k] for k in OPTIMIZER})
    return {name: dict(common, steps=steps,
                       prefix_steps=[n for n in BUDGETS.values() if n <= steps])
            for name, steps in BUDGETS.items()}


def validate_summary(plan, name, row):
    trial = plan["trials"][name]
    steps, batch = trial["steps"], trial["batch_size"]
    require(row["recipe"] == trial and row["steps"] == steps and row["blocks"] == 6
            and row["seed"] == trial["seed"] and row["q_ratio"] == .1
            and row["samples_seen"] == steps * batch and row["selfplay_val_path"] == plan["holdout"]
            and [s["paths"] for s in row["sources"]] == [plan["replay"], plan["human"] + plan["extra"]]
            and [s["weight"] for s in row["sources"]] == trial["weights"],
            "training summary differs from recipe")
    require(set(row["draw_hashes"]) == {str(s * batch) for s in trial["prefix_steps"]}
            and all(len(h) == 64 for h in row["draw_hashes"].values()), "missing sample prefixes")


def compare_draws(work, plan, names):
    """Compare all shared prefixes, including B's full stream against C."""
    if plan.get("format") != FORMAT:
        return
    import candidates

    seen = {}
    for name in names:
        candidates.checked(work, plan, name)
        for count, checksum in read_json(work/name/"train.json")["draw_hashes"].items():
            require(seen.setdefault(count, checksum) == checksum, f"sample prefix differs at {count} draws")
