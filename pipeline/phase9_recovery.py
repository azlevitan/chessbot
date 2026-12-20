"""Compatibility limited to the frozen Gen 7 Phase 9 import and reviewed code."""
from pathlib import Path
import subprocess
import tempfile

import candidates
from run_layout import REPO_ROOT, read_json, write_json_atomic
from shards import digest, require
from stage_support import training_process

BASE = "23e8d550f3d1ecf4c661b4c05acf67f607919861"
RELEASE = REPO_ROOT / "docs/phase9_recovery.json"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO_ROOT)


def source_digest(revision):
    tree = git("ls-tree", "-rz", revision, "--", "training", "pipeline", "engine", "docs/phase9_recipes.json")
    return digest(tree)


def compatible(base):
    require(base["generation"] == 7 and base["incumbent"] == 6 and
            base.get("recipes") == read_json(REPO_ROOT/"docs/phase9_recipes.json"),
            "recovery requires Gen 7 Phase 9 recipes")
    revision = base["revision"]
    require(git("rev-parse", "HEAD").decode().strip() == revision
            and git("merge-base", BASE, revision).decode().strip() == BASE
            and source_digest(revision) == read_json(RELEASE)["source_sha256"], "use the reviewed Phase 9.1 recovery revision")
    require(not git("status", "--porcelain", "--untracked-files=all", "--",
                    "training", "pipeline", "engine", "docs/phase9_recipes.json", "docs/phase9_recovery.json"),
            "recovery requires clean sources")
    # Only the revision is mapped. Callers must compare the full generated
    # plan with the existing one before reusing its original signature.
    return dict(base, revision=BASE)


def inventory(plans):
    """Verify all checkpoints before exporting anything, including prior successes."""
    items = []
    for work, plan in plans.items():
        for name in plan["trials"]:
            folder = work / name
            pending = work / f"{name}.pending"
            require(not folder.is_symlink() and not pending.is_symlink(), "unexpected candidate link")
            if folder.exists():
                record = candidates.checked(work, plan, name)
                require(not (pending / "trained.json").exists(), f"ambiguous published trial {folder}")
                status = "published"
            elif pending.exists():
                folder = pending
                record = candidates.checked_pending(pending, plan, name)
                status = "pending"
            else:
                continue
            items.append((work, plan, name, folder, status, record))
    return items


def exports(plans, publish):
    items = inventory(plans)
    require(items, "no trained checkpoints found")
    count = 0
    for work, plan, name, folder, status, record in items:
        if publish and status == "published":
            continue
        print(f"{work.name} {name} ({status})", flush=True)
        if publish:
            candidates.export_pending(work, folder, plan, name)
            require(candidates.checked(work, plan, name)["files"]["model.pt"] == record["files"]["model.pt"],
                    "recovered checkpoint changed")
        else:
            with tempfile.TemporaryDirectory() as tmp:
                training_process("export_onnx.py", "--checkpoint", folder/"model.pt",
                                 "--out", Path(tmp)/"probe.onnx",
                                 "--parity-source", Path(plan["run"])/"supervised_val",
                                 "--parity-source", plan["holdout"])
        count += 1
    print(f"{'Published' if publish else 'Checked'} {count} exports. No training started.")


def record_recovery(plans, revision):
    items = inventory(plans)
    for work, plan in plans.items():
        path = work / "phase9-recovery.json"
        current = {name: dict(status=status, files=record["files"])
                   for directory, _, name, _, status, record in items if directory == work}
        identity = dict(plan=candidates.signature(plan), original=BASE, recovery=revision)
        if path.exists():
            saved = read_json(path)
            require(all(saved.get(k) == v for k, v in identity.items()), "different recovery record")
            for name, previous in saved["before"].items():
                require(name in current and previous["files"].items() <= current[name]["files"].items(),
                        f"original checkpoint changed or missing: {work}/{name}")
        else:
            write_json_atomic(path, dict(identity, before=current))
