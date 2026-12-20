"""Independent training draws on the same frozen import, one signed plan per seed."""
from pathlib import Path
import tempfile

import candidates
from comparison_plan import configure
from run_layout import read_json, write_json_atomic
from shards import require


def load_plan(work):
    plan = read_json(work / "plan.json")
    checksum = work / "plan.sha256"
    if "recipes" in plan or "experiment" in plan or checksum.exists():
        require(checksum.read_text().strip() == candidates.signature(plan), "plan changed")
    return plan


def publish(work, plan):
    require(not work.exists(), "use a fresh comparison directory")
    work.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work.parent) as tmp:
        staged = Path(tmp) / "plan"
        staged.mkdir()
        if "recipes" in plan or "experiment" in plan:
            (staged / "plan.sha256").write_text(candidates.signature(plan) + "\n")
        write_json_atomic(staged / "plan.json", plan)
        staged.rename(work)
    print(f"Generation {plan['generation']}, incumbent {plan['incumbent']}, "
          f"training seed {plan['seed']}, candidates {list(plan['trials'])}, "
          f"held out {plan['holdout']}. No training started.", flush=True)


def prepare(root, base, seeds, *, validation_steps=None, compute_seconds=None, existing=False):
    require(len(seeds) == len(set(seeds)) and seeds, "training seeds must be distinct")
    plans = {root / f"seed-{seed}": configure(base, training_seed=seed,
             validation_steps=validation_steps, compute_seconds=compute_seconds) for seed in seeds}
    manifest = {"format": "chessbot-replicates-v1", "seeds": seeds,
                "plans": {p.name: candidates.signature(plan) for p, plan in plans.items()}}
    if existing:
        require((root / "replicates.json").is_file() and all((p/"plan.sha256").is_file() for p in plans),
                "recovery needs all original plans and the manifest")
    if root.exists():
        require(read_json(root / "replicates.json") == manifest, "replicate inputs changed")
    else:
        root.mkdir(parents=True)
        write_json_atomic(root / "replicates.json", manifest)
    for work, plan in plans.items():
        require(not work.is_symlink(), "unexpected replicate directory link")
        if work.exists():
            require(candidates.signature(load_plan(work)) == candidates.signature(plan),
                    "replicate plan changed")
        else:
            publish(work, plan)
    return plans


def expand(roots):
    """A group denotes all planned seeds. Never silently drop an unfinished seed."""
    for root in roots:
        root = root.resolve()
        if not (root / "replicates.json").exists():
            yield root, load_plan(root)
            continue
        manifest = read_json(root / "replicates.json")
        for seed in manifest["seeds"]:
            require(type(seed) is int and 0 <= seed < 2**64, "invalid replicate seed")
            work = root / f"seed-{seed}"
            plan = load_plan(work)
            require(plan["seed"] == seed and candidates.signature(plan) == manifest["plans"][work.name],
                    "replicate plan changed")
            yield work, plan
