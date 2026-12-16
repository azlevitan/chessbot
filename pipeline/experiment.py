"""Compare candidates on a single distributed import before running loop.py."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import candidates
import elo
import gen6
from loop import validate_state
from loop_lock import LoopLockError, run_lock
import paired
import pairing
from run_layout import ENGINE_BIN, ENGINE_DIR, REPO_ROOT, read_json, read_run_json, write_json_atomic
from shards import require
from stage_support import flags
from stages import _inference

BOOK = ENGINE_DIR / "data/benchmark.txt"


def screen(engine, work, plan, match, games, *, diagnostic=None, results=None):
    a, b = match
    book = BOOK.read_bytes()
    require(book != pairing.BOOK and 2 <= games <= len(book.splitlines())*2 and games % 2 == 0,
            "choose an even game count within the separate benchmark book")
    cfg = plan["config"]
    settings = cfg["match"]
    if diagnostic is None:
        results = work
        models = [str(work/name/"model.onnx") for name in match]
        hashes = [candidates.checked(work, plan, name)["files"]["model.onnx"] for name in match]
    else:
        models = [str(diagnostic[name][0]) for name in match]
        hashes = [diagnostic[name][1] for name in match]
    seed = plan["generation"] * 1_000_000 + 500_000
    output = results / f"{match}-{games}.json"
    if output.exists():
        record = read_json(output)
        require(record["models"] == hashes, "screened candidates changed")
    else:
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            result = Path(tmp) / "match.json"
            started = time.monotonic()
            subprocess.run([engine, "match", "--a", models[0], "--b", models[1], "--out", result,
                            "--openings", BOOK, "--games", str(games), "--seed", str(seed),
                            *flags(settings, ("sims", "batch", "max_plies")),
                            *flags(_inference(cfg), ("ep", "threads", "infer_batch"))], check=True)
            record = dict(models=hashes, match=read_json(result), seconds=time.monotonic()-started)
    if diagnostic is not None:
        record["diagnostic_only"] = True
    scores = pairing.validate(record["match"], games=games, offset=0, seed=seed,
                              max_plies=settings["max_plies"], a=models[0], b=models[1],
                              sims=settings["sims"], batch=settings["batch"], book=book)
    score = sum(scores)/(2*games)
    record.update(score=score, elo=elo.score_to_elo(score, games), elo_ci95=list(paired.elo_ci95(scores)),
                  pair_counts=paired.histogram(scores))
    if not output.exists():
        write_json_atomic(output, record)
    print(f"{a} vs {b}: {score:.1%}, {record['elo']:+.1f} Elo, 95% CI {record['elo_ci95']}. "
          "Screen only. No promotion decision.")


def verify_plan(plan, fresh):
    if candidates.signature(fresh) == candidates.signature(plan):
        return
    # Existing Gen 5 receipts sign the original plan including the Git revision.
    # Only the two reviewed descendants are compatible with the legacy plan.
    base = "a19b4a04ef21c606e1ad68602d0069a292cf08aa"
    recovery = "e92bd70234d905766b89525482e0a5a5ac61974f"
    require(plan.get("format") != gen6.FORMAT and plan["revision"] in (base, recovery)
            and fresh == dict(plan, revision=fresh["revision"]),
            "comparison inputs changed")
    parents = subprocess.check_output(["git", "show", "-s", "--format=%P", fresh["revision"]],
                                      cwd=REPO_ROOT, text=True).strip()
    require((parents == base and plan["revision"] == base) or parents == recovery,
            "unexpected revision after comparison freeze")
    paths = subprocess.check_output(
        ["git", "diff", "--name-only", "--no-renames", "-z", parents, fresh["revision"]],
        cwd=REPO_ROOT, text=True)
    allowed = {"pipeline/candidates.py", "pipeline/experiment.py", "training/trial_diagnostics.py",
               "pipeline/tests/test_trial_recovery.py", "docs/GEN5.md"}
    if parents == recovery:
        allowed = {"pipeline/experiment.py", "pipeline/screen_only.py", "training/screen_probe.py",
                   "pipeline/tests/test_screen_only.py", "training/tests/test_screen_probe.py",
                   "docs/GEN5.md"}
    require(set(paths.strip("\0").split("\0")) <= allowed, "comparison source changed")
    print("Resuming original plan with export recovery. All frozen inputs verified.", flush=True)


def compare(args):
    run, work = args.run.resolve(), args.work.resolve()
    require(not work.is_relative_to(run), "use a comparison directory outside the run")
    state = read_run_json(run)
    validate_state(state)
    path = work/"plan.json"
    if args.action == "plan":
        require(not work.exists(), "use a fresh comparison directory")
        pool = args.pool.resolve() if args.pool else None
        plan = candidates.freeze(run, state, pool, args.recipe)
        work.mkdir(parents=True)
        write_json_atomic(path, plan)
        print(f"Generation {plan['generation']}, incumbent {plan['incumbent']}, "
              f"training seed {plan['seed']}, candidates {list(plan['trials'])}, "
              f"held out {plan['holdout']}. No training started.")
        return
    plan = read_json(path)
    pool = Path(plan["pool"]) if plan["pool"] else None
    verify_plan(plan, candidates.freeze(run, state, pool, plan.get("recipe", "gen5")))
    budget = plan.get("format") == gen6.FORMAT
    if args.action == "train":
        for name in args.candidates or plan["trials"]:
            row = candidates.train_one(work, plan, name)
            if budget:
                gen6.compare_draws(work, plan, [k for k in plan["trials"] if (work/k).exists()])
            replay, human = row["draw_counts"]
            print(f"{name}: {row['sources'][1]['samples']:,} human, "
                  f"{row['sources'][0]['samples']:,} self-play records. "
                  f"Distinct records drawn: {human['distinct']:,} human, "
                  f"{replay['distinct']:,} self-play. "
                  f"Holdout Brier human {row['val']['wdl_brier']:.4f}, "
                  f"self-play {row['selfplay_val']['wdl_brier']:.4f}", flush=True)
    elif args.action == "screen":
        pairs = args.pairs or (["BA", "CA"] if budget else ["BA","CB","DB"] if pool else ["BA","CB"])
        if budget:
            require(not args.diagnostic and set(pairs) <= {"BA", "CA"},
                    "Gen 6 screens require eligible challengers against control A")
            gen6.compare_draws(work, plan, set("".join(pairs)))
        if args.diagnostic:
            import screen_only
            return screen_only.run(screen, args.engine.resolve(), work, plan, pairs, args.games)
        for match in pairs:
            screen(args.engine.resolve(), work, plan, match, args.games)
    else:
        candidates.select(work, plan, args.candidate, args.apply)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("plan", "train", "screen", "select"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--run", type=Path, required=True)
        cmd.add_argument("--work", type=Path, required=True)
        if action == "plan":
            cmd.add_argument("--recipe", choices=("gen5", "gen6"), default="gen5")
            cmd.add_argument("--pool", type=Path, help="expanded Elite pool for D or all Gen 6 trials")
        elif action == "train":
            cmd.add_argument("--candidates", nargs="+", choices=list(candidates.TRIALS))
        elif action == "screen":
            cmd.add_argument("--engine", type=Path, default=ENGINE_BIN)
            cmd.add_argument("--pairs", nargs="+", choices=["BA", "CB", "DB", "DC", "CA", "DA"])
            cmd.add_argument("--games", type=int, default=40)
            cmd.add_argument("--diagnostic", action="store_true",
                             help="allow bounded synthetic drift for isolated matches only")
        else:
            cmd.add_argument("--candidate", required=True, choices=list(candidates.TRIALS))
            cmd.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    try:
        with run_lock(args.run.resolve()):
            compare(args)
        return 0
    except (ValueError, KeyError, OSError, LoopLockError, subprocess.SubprocessError) as e:
        print(f"experiment: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
