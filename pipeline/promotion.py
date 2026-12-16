"""Portable promotion jobs. Reconstruct the schedule and stopping point from games."""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import candidates
from config import DEFAULTS, normalize_config
from elite import sha
from run_layout import generation_dir, read_json
import evaluate
import paired
import pairing
from shard_worker import validate_parity
from shards import canonical, digest, implementation, require, revision
from stages import _inference

FORMAT = "chessbot-promotion-v1"
A, B = "challenger.onnx", "incumbent.onnx"
ANCHORS = ("random", "material")


def make_job(cfg, generation, incumbent, selection, incumbent_hash, distributed):
    # Allow-list only engine arguments. Neither absolute paths nor checkpoints travel.
    opts = {k: cfg["match"][k] for k in DEFAULTS["match"]}
    opts.update(_inference(cfg), ep="cuda", seed_base=generation * 1_000_000)
    size = max(opts["max_games"], cfg["anchors"]["games"]) // 2
    return dict(format=FORMAT, revision=revision(), source_sha256=implementation(),
                generation=generation, incumbent=incumbent, selection_sha256=digest(canonical(selection)),
                distributed_sha256=digest(canonical(distributed)), config_sha256=digest(canonical(cfg)),
                models={A: selection["files"]["model.onnx"], B: incumbent_hash},
                opts=opts, anchors=cfg["anchors"]["games"], book_sha256=pairing.BOOK_SHA256,
                openings=list(pairing.opening_order(opts["seed_base"])[:size]))


def validate_job(job):
    opts, anchors = job["opts"], job["anchors"]
    require(job["format"] == FORMAT and job["revision"] == revision()
            and job["source_sha256"] == implementation(), "wrong promotion revision or worker source")
    require(set(job["models"]) == {A, B} and job["book_sha256"] == pairing.BOOK_SHA256
            and opts.get("infer_batch") and opts["ep"] == "cuda"
            and opts["seed_base"] == job["generation"] * 1_000_000
            and type(anchors) is int and 2 <= anchors <= pairing.CAPACITY and anchors % 2 == 0,
            "invalid promotion job or book")
    args = SimpleNamespace(**opts, a=A, b=B, engine="engine")
    evaluate._validate(args)
    pairs = max(opts["max_games"], anchors) // 2
    order = list(pairing.opening_order(opts["seed_base"])[:pairs])
    require(canonical(job["openings"]) == canonical(order)
            and all(pairing.LENGTHS[i] <= args.max_plies for i in order), "wrong opening schedule")


def verify_models(job, verified):
    require(isinstance(verified, dict) and set(verified) == {A, B}, "need both CUDA checks")
    for player in (A, B):
        proof = verified[player]
        rows, width = proof["rows"], job["opts"]["infer_batch"]
        require(proof["sha256"] == job["models"][player], "wrong model verification")
        validate_parity(rows, width)
        require(rows[0]["requested_ep"] == rows[0]["selected_ep"] == "cuda"
                and rows[0]["threads"] == job["opts"]["threads"]
                and all(row["fixed_batch"] == width for row in rows)
                and rows[-1]["batches_checked"] == 7
                and all(r["raw_close"] is True and r["probabilities_close"] is True
                        for r in rows[1:-1]), "incomplete CUDA parity evidence")


def seal(job, verified, reports):
    body = dict(job=job, verified=verified, reports=reports)
    return dict(body, sha256=digest(canonical(body)))


def replay(job, result, *, partial=False):
    """Validate every report in order. Only the worker may continue a partial return."""
    reports = result["reports"]
    require(isinstance(reports, list) and canonical(result) == canonical(seal(job, result["verified"], reports)),
            "stale job or corrupt promotion result")
    verify_models(job, result["verified"])
    args = SimpleNamespace(**job["opts"])
    scores, decision, anchors = [], None, []
    for index, entry in enumerate(reports):
        require(isinstance(entry, dict) and set(entry) == {"report", "seconds", "started_unix"}
                and all(type(t) in (int, float) and math.isfinite(t) and t >= 0
                        for t in (entry["seconds"], entry["started_unix"])), "bad report timing")
        block = entry["report"]
        require(isinstance(block, dict), "expected a match report")
        if decision is None:
            opponent, offset = B, index * args.block_games // 2
            games = min(args.block_games, args.max_games - 2 * offset)
        else:
            require(decision["promoted"] and len(anchors) < len(ANCHORS),
                    "extra report after the first stopping decision")
            opponent, offset, games = ANCHORS[len(anchors)], 0, job["anchors"]
            anchors.append(opponent)
        pairs = pairing.validate(block, games=games, offset=offset, seed=args.seed_base, a=A, b=opponent,
                                 sims=args.sims, batch=args.batch, max_plies=args.max_plies)
        if opponent == B:
            scores.extend(pairs)
            decision = paired.decide(scores, args)

    pending = None
    if decision is None:
        pending = (B, len(reports), min(args.block_games, args.max_games - len(scores) * 2))
    elif decision["promoted"] and len(anchors) < len(ANCHORS):
        pending = (ANCHORS[len(anchors)], 0, job["anchors"])
    require(partial or pending is None, "incomplete match or anchors, resume the GPU worker")
    return decision, pending


def local_reports(target, result):
    """Translate only the two model paths after replaying the remote schedule."""
    incumbent = generation_dir(target.parent.parent, result["job"]["incumbent"])
    reports = {}
    for index, entry in enumerate(result["reports"]):
        row = entry["report"]
        opponent = row["b"]
        if opponent == B:
            name = f"match/block_{index:02d}.json"
            opponent = str(incumbent/"model.onnx")
        else:
            name = f"anchors/vs_{opponent}.json"
        reports[name] = dict(row, a=str(target/"model.onnx"), b=opponent)
    return reports


def check_cache(target, result, *, complete=False):
    """Only our identical receipt can claim already published directories."""
    receipt = target/"remote.json"
    require(not receipt.is_symlink(), "unexpected receipt link")
    saved = receipt.exists()
    if saved:
        require(canonical(read_json(receipt)) == canonical(result), "conflicting promotion receipt")
    require(saved or not complete, "missing promotion receipt")
    reports = local_reports(target, result)
    missing = []
    for sub in ("anchors", "match"):
        folder = target / sub
        require(not folder.is_symlink(), f"unexpected {sub} link")
        names = {Path(k).name for k in reports if Path(k).parent.name == sub}
        if folder.exists():
            require(saved and names and {p.name for p in folder.iterdir()} == names,
                    f"conflicting {sub} directory")
            for name in names:
                path = folder/name
                require(not path.is_symlink() and canonical(read_json(path)) == canonical(reports[f"{sub}/{name}"]),
                        f"conflicting {sub} report")
        elif names:
            missing.append(sub)
    require(not complete or not missing, "incomplete promotion cache, repeat collect --apply before loop.py")
    return reports, missing

def guard_loop(run, state):
    """Fail before local work on an unfinished comparison or damaged remote cache."""
    gen = state["current_gen"]
    target = generation_dir(run, gen)
    path = target/"remote.json"
    if not path.exists():
        distributed, selection = target/"distributed.json", target/"selection.json"
        tagged = distributed.is_file() and read_json(distributed)["plan"].get("comparison") == "gen6"
        budget = selection.is_file() and "recipe" in read_json(selection)
        require(not (tagged or budget or path.is_symlink()),
                "finish Gen 6 selection and remote promotion import before running loop.py")
        return
    result = read_json(path)
    selection = read_json(target/"selection.json")
    best = result["job"]["incumbent"]
    incumbent = generation_dir(run, best)/"model.onnx"
    cfg = normalize_config(state["config"])
    job = make_job(cfg, gen, best, selection, sha(incumbent), read_json(target/"distributed.json"))
    decision, _ = replay(job, result)
    check_cache(target, result, complete=True)
    decided = state["stage"] in ("anchors", "prune", "done")
    require(state["best_gen"] == (gen if decided and decision["promoted"] else best),
            "promotion incumbent changed")
    if state["stage"] not in ("selfplay", "train"):
        require(candidates.artifacts(target) == selection["files"], "installed candidate changed")
    if decided or state["stage"] == "decide":
        require(read_json(target/"decision.json") == decision, "cached promotion decision changed")
