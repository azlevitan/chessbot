"""Compare candidates on a single distributed import before running loop.py."""
import argparse
from pathlib import Path
import re
import subprocess
import sys

import candidates
from comparison_plan import configure
import gen6
from loop import validate_state
from loop_lock import LoopLockError, run_lock
import replication
import phase9_recovery as recovery
from run_layout import ENGINE_BIN, REPO_ROOT, read_json, read_run_json
from shards import require
from trial_matches import BOOK, race, screen, confirm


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


def train(work, plan, names):
    budget = plan.get("format") == gen6.FORMAT
    for name in names or plan["trials"]:
        row = candidates.train_one(work, plan, name)
        if budget:
            gen6.compare_draws(work, plan, [k for k in plan["trials"] if (work/k).exists()])
        *replay, human = row["draw_counts"]
        print(f"{name}: {row['sources'][-1]['samples']:,} human, "
              f"{sum(s['samples'] for s in row['sources'][:-1]):,} self-play records. "
              f"Distinct records drawn: {human['distinct']:,} human, "
              f"{sum(r['distinct'] for r in replay):,} self-play. "
              f"Holdout Brier human {row['val']['wdl_brier']:.4f}, "
              f"self-play {row['selfplay_val']['wdl_brier']:.4f}", flush=True)
        if row.get("value_drift", {}).get("alarm"):
            print(f"WARNING: {name} value-head drift {row['value_drift']}", flush=True)


def compare(args):
    run, work = args.run.resolve(), args.work.resolve()
    require(not work.is_relative_to(run), "use a comparison directory outside the run")
    state = read_run_json(run)
    validate_state(state)
    if args.action in ("plan", "replicate"):
        pool = args.pool.resolve() if args.pool else None
        recipes = read_json(args.recipes) if args.recipes else None
        base = candidates.freeze(run, state, pool, args.recipe, recipes=recipes)
        options = dict(validation_steps=args.validation_steps, compute_seconds=args.compute_seconds)
        if args.action == "plan":
            replication.publish(work, configure(base, training_seed=args.training_seed, **options))
            return
        names = args.candidates or list(base["trials"])
        require(set(names) <= set(base["trials"]) and len(set(names)) == len(names),
                "unknown or duplicate candidate")
        revision = base["revision"]
        if args.recover_phase9:
            require(args.seeds == [7, 8, 9] and args.validation_steps == 500
                    and args.compute_seconds in (None, 1200), "expected original Phase 9 budgets and seeds")
            base = recovery.compatible(base)
        if args.check_exports or args.export_only:
            require(not args.candidates, "export operations check the entire arm")
        existing = args.recover_phase9 or args.check_exports or args.export_only
        plans = replication.prepare(work, base, args.seeds, existing=existing, **options)
        if args.plan_only:
            return
        if args.recover_phase9 and not args.check_exports:
            recovery.record_recovery(plans, revision)
        if args.check_exports or args.export_only:
            return recovery.exports(plans, args.export_only)
        failed = []
        for index, (directory, plan) in enumerate(plans.items()):
            print(f"Training seed {plan['seed']}", flush=True)
            shift = index % len(names)
            for name in names[shift:] + names[:shift]:
                try:
                    train(directory, plan, [name])
                except candidates.ExportFailure:
                    if not args.continue_on_export_error:
                        raise
                    candidates.checked_pending(directory/f"{name}.pending", plan, name)
                    failed.append(f"{directory.name}/{name}")
        require(not failed, f"exports still pending: {', '.join(failed)}")
        return
    plan = replication.load_plan(work)
    pool = Path(plan["pool"]) if plan["pool"] else None
    fresh = candidates.freeze(run, state, pool, plan.get("recipe", "gen5"), recipes=plan.get("recipes"))
    if "experiment" in plan:
        fresh = configure(fresh, **plan["experiment"])
    if args.recover_phase9:
        require(plan["revision"] == recovery.BASE and "experiment" in plan,
                "expected frozen Phase 9 trial")
        fresh = recovery.compatible(fresh)
    verify_plan(plan, fresh)
    budget = plan.get("format") == gen6.FORMAT
    if args.action == "train":
        train(work, plan, args.candidates)
    elif args.action == "race":
        race(args.engine.resolve(), work, plan, args.control, args.candidates,
             block_pairs=args.block_pairs, max_pairs=args.max_pairs, confidence=args.confidence,
             control_first=not args.challengers_first)
    elif args.action == "screen":
        pairs = args.pairs or (["BA", "CA"] if budget else ["BA","CB","DB"] if pool else ["BA","CB"])
        if budget:
            require(not args.diagnostic and set(pairs) <= {"BA", "CA"},
                    "Gen 6 screens require eligible challengers against control A")
            gen6.compare_draws(work, plan, set("".join(pairs)))
        for match in pairs:
            require(re.fullmatch(r"[A-Z]{2}", match) and match[0] != match[1]
                    and set(match) <= set(plan["trials"]), f"invalid screening pair {match}")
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
    for action in ("plan", "replicate", "train", "screen", "race", "select"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--run", type=Path, required=True)
        cmd.add_argument("--work", type=Path, required=True)
        cmd.set_defaults(recover_phase9=False)
        if action in ("replicate", "race", "select", "screen"):
            cmd.add_argument("--recover-phase9", action="store_true", help="verify and reuse frozen Gen 7 plans")
        if action in ("plan", "replicate"):
            if action == "replicate":
                cmd.set_defaults(recipe="gen5")
                cmd.add_argument("--seeds", type=int, nargs="+", required=True)
                mode = cmd.add_mutually_exclusive_group()
                mode.add_argument("--plan-only", action="store_true")
                mode.add_argument("--check-exports", action="store_true", help="temporary re-export of all checkpoints")
                mode.add_argument("--export-only", action="store_true", help="publish pending checkpoints only")
                mode.add_argument("--continue-on-export-error", action="store_true")
                cmd.add_argument("--candidates", nargs="+")
            else:
                cmd.add_argument("--recipe", choices=("gen5", "gen6"), default="gen5")
                cmd.add_argument("--training-seed", type=int)
            cmd.add_argument("--compute-seconds", type=float)
            cmd.add_argument("--validation-steps", type=int)
            cmd.add_argument("--pool", type=Path, help="expanded Elite pool for D or all Gen 6 trials")
            cmd.add_argument("--recipes", type=Path, required=action == "replicate",
                             help="JSON object of named trial recipes (default: legacy A-D)")
        elif action == "train":
            cmd.add_argument("--candidates", nargs="+", help="trial names (default: all)")
        elif action == "race":
            cmd.add_argument("--engine", type=Path, default=ENGINE_BIN)
            cmd.add_argument("--control", required=True)
            cmd.add_argument("--candidates", nargs="+", required=True,
                             help="challengers, cheapest first: earlier wins unclear races")
            cmd.add_argument("--block-pairs", type=int, default=10)
            cmd.add_argument("--max-pairs", type=int, default=50)
            cmd.add_argument("--challengers-first", action="store_true")
            cmd.add_argument("--confidence", type=float, default=0.95)
        elif action == "screen":
            cmd.add_argument("--engine", type=Path, default=ENGINE_BIN)
            cmd.add_argument("--pairs", nargs="+", help="two-letter pairs, scoring side first")
            cmd.add_argument("--games", type=int, default=40)
            cmd.add_argument("--diagnostic", action="store_true",
                             help="allow bounded synthetic drift for isolated matches only")
        else:
            cmd.add_argument("--candidate", required=True)
            cmd.add_argument("--apply", action="store_true")
    cmd = sub.add_parser("confirm", help="fixed paired match on the confirmation book")
    cmd.add_argument("--work", type=Path, required=True)
    cmd.add_argument("--engine", type=Path, default=ENGINE_BIN)
    cmd.add_argument("--control", default="A")
    cmd.add_argument("--candidate", required=True)
    cmd.add_argument("--games", type=int, default=400)
    cmd.add_argument("--block-games", type=int, default=20)
    cmd.add_argument("--opening-offset", type=int, default=0)
    cmd = sub.add_parser("scorecard", help="summarize verified completed trials")
    cmd.add_argument("--work", type=Path, nargs="+", required=True)
    cmd.add_argument("--out", type=Path, required=True)
    cmd.add_argument("--control", default="A")
    cmd.add_argument("--candidates", nargs="+")
    cmd.add_argument("--partial", action="store_true", help="training inventory only, no comparisons")
    cmd.add_argument("--factorial", nargs=4, metavar=("BASE", "LAMBDA", "PRIORITY", "BOTH"))
    args = parser.parse_args(argv)
    try:
        if args.action == "scorecard":
            import scorecard
            scorecard.generate(args.work, args.out, args.control, args.candidates, args.factorial, partial=args.partial)
        elif args.action == "confirm":
            work = args.work.resolve()
            with run_lock(work):
                confirm(args.engine.resolve(), work, replication.load_plan(work), args.candidate,
                        args.control, args.games, args.block_games, args.opening_offset)
        else:
            with run_lock(args.run.resolve()):
                compare(args)
        return 0
    except (ValueError, KeyError, OSError, LoopLockError, subprocess.SubprocessError) as e:
        print(f"experiment: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
