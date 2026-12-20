"""Paired, per-training-seed comparisons and two-factor learning experiments."""
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev

import candidates
import gen6
from replication import expand
from shards import require
from run_layout import read_json
from trial_metrics import HOLDOUTS, METRICS, matches, trial

COMPARE = [f"{label}_{key}" for label in HOLDOUTS for key in (
    *METRICS, "brier_gain", "brier_gain_per_hour", "brier_gain_per_million", "coverage", "max_drift"
)] + ["steps", "elapsed_seconds", "priority_seconds", "samples_per_second", "peak_rss_bytes"]


def design(plan):
    """Everything except the training RNG seed must match across replicates."""
    base = {k: v for k, v in plan.items() if k != "seed"}
    if "experiment" in base:
        base["experiment"] = {k: v for k, v in base["experiment"].items() if k != "training_seed"}
    return candidates.signature(base)


def validate_factorial(recipes, names, control):
    require(len(set(names)) == 4 and names[0] == control and set(names) <= set(recipes),
            "factorial needs the control, lambda, priority and combined trials")
    base, lam, priority, both = (recipes[n] for n in names)
    common = [{k: v for k, v in spec.items() if k not in ("value_lambda", "priority")}
              for spec in (base, lam, priority, both)]
    pri = priority.get("priority", {})
    require(all(c == common[0] for c in common)
            and base.get("value_lambda", 1) == priority.get("value_lambda", 1) == 1
            and lam.get("value_lambda", 1) == both.get("value_lambda", 1) < 1
            and "priority" not in base and "priority" not in lam
            and pri.get("alpha", 0) > 0 and pri.get("mix", .5) > 0 and pri == both.get("priority"),
            "factorial cells must differ only by lambda and priority")


def effects(a, e, h, i):
    return {"lambda": ((e-a) + (i-h))/2, "priority": ((h-a) + (i-e))/2,
            "interaction": (i-h) - (e-a)}


def summarize(groups, metrics=COMPARE, *, contrast=False):
    summary = []
    for label, rows in groups.items():
        for metric in metrics:
            values = [r[metric] for r in rows]
            row = dict(label=label, metric=metric, n=len(values), mean=fmean(values),
                       sd=stdev(values) if len(values) > 1 else None,
                       minimum=min(values), maximum=max(values))
            if contrast:
                row["positive"] = sum(v > 0 for v in values)
            summary.append(row)
    return summary


def status(work, plan, name):
    folder, pending = work/name, work/f"{name}.pending"
    require(not folder.is_symlink() and not pending.is_symlink(), "unexpected candidate link")
    if folder.exists():
        return "published"
    if pending.exists():
        return "pending"
    failed = work/f"{name}.failed.json"
    if failed.exists():
        record = read_json(failed)
        require(record["plan"] == candidates.signature(plan) and record["candidate"] == name,
                "training failure record changed")
        return "training failed"
    return "unstarted"


def analyze(roots, control="A", names=None, factorial=None, *, partial=False):
    require(not (partial and factorial), "partial reports cannot include factorial comparisons")
    plans = list(expand(roots))
    require(plans and len({p["seed"] for _, p in plans}) == len(plans), "duplicate or missing training seed")
    require(len({design(p) for _, p in plans}) == 1, "unmatched comparison inputs or budgets")
    plan = plans[0][1]
    require(plan.get("format") != gen6.FORMAT, "use the Gen 6 budget analysis for fixed Gen 6 plans")
    names = names or list(plan["trials"])
    require(control in names and set(names) <= set(plan["trials"]) and len(set(names)) == len(names),
            "choose unique candidates including the control")
    if factorial:
        validate_factorial({n: candidates.recipe(plan, n) for n in names}, factorial, control)
    trials, deltas, contrasts = defaultdict(list), defaultdict(list), defaultdict(list)
    warnings, curves, inputs, inventory = [], [], [], []
    if partial:
        warnings.append("Partial training inventory. Pending models cannot enter matches or selection.")
    for work, frozen in plans:
        seed = frozen["seed"]
        inputs.append(dict(work=str(work), seed=seed, plan=candidates.signature(frozen)))
        by_name = {}
        for name in names:
            if partial:
                state = status(work, frozen, name)
                inventory.append(dict(seed=seed, candidate=name, status=state))
                if state not in ("published", "pending"):
                    continue
                row, points = trial(work, frozen, name, pending=state == "pending")
                row["status"] = state
            else:
                row, points = trial(work, frozen, name)
            by_name[name] = row
            trials[name].append(row)
            curves.extend(points)
            if row["timing"] == "estimated":
                warnings.append(f"{name} seed {seed} uses loop plus priority time. Other setup is unavailable.")
            if row["compute_seconds"] is not None:
                if row["stop_reason"] == "steps":
                    warnings.append(f"{name} seed {seed} reached the step ceiling. Check actual times.")
                elif row["elapsed_seconds"] > 1.05 * row["compute_seconds"]:
                    warnings.append(f"{name} seed {seed} exceeded its soft time limit by more than 5%.")
            if row["drift_alarm"]:
                warnings.append(f"{name} seed {seed} exceeded the final Brier drift tolerance.")
            elif any(row[label + "_max_drift"] > row["drift_tolerance"] for label in HOLDOUTS):
                warnings.append(f"{name} seed {seed} exceeded the Brier tolerance during training.")
        if partial:
            continue
        matches(work, frozen, control, by_name, warnings)
        for name, row in by_name.items():
            if name != control:
                delta = {key: row[key] - by_name[control][key] for key in COMPARE}
                deltas[name].append(dict(candidate=name, seed=seed, control=control, **delta))
        if factorial:
            terms = defaultdict(dict)
            for key in COMPARE:
                for term, value in effects(*(by_name[n][key] for n in factorial)).items():
                    terms[term][key] = value
            for term, values in terms.items():
                contrasts[term].append(dict(term=term, seed=seed, **values))
    rows = [row for group in trials.values() for row in group]
    if len({row["device"] for row in rows}) > 1:
        warnings.append("Devices differ. Timing and efficiency comparisons may be confounded.")
    if len({row["step_limit"] for row in rows}) > 1:
        warnings.append("Step ceilings differ. Check optimizer schedule lengths before comparing results.")
    # Reuse of openings across seeds makes a pooled game interval misleading.
    confirmed = {}
    for name, group in trials.items():
        played = [r for r in group if "confirmation_games" in r]
        if not played:
            continue
        schedules = {(r["confirmation_games"], r["confirmation_opening_offset"],
                      r["confirmation_engine_sha256"]) for r in played}
        if len(played) != len(group) or len(schedules) != 1:
            warnings.append(f"{name} lacks matching confirmation runs across all seeds. No mean reported.")
        else:
            confirmed[name] = played
    return dict(format="chessbot-inventory-v1" if partial else "chessbot-scorecard-v1",
                control=control, inputs=inputs, warnings=warnings, inventory=inventory,
                design=design(plan), generation=plan["generation"], revision=plan["revision"],
                recipes={n: candidates.recipe(plan, n) for n in names}, factorial=factorial,
                trials=rows, curves=curves, summary=[] if partial else summarize(trials),
                paired_deltas=[r for group in deltas.values() for r in group],
                paired_summary=summarize(deltas, contrast=True),
                confirmation_summary=summarize(confirmed, ["confirmation_score", "confirmation_elo"]),
                effects=[r for group in contrasts.values() for r in group],
                effect_summary=summarize(contrasts, contrast=True))


def generate(roots, out, control, names, factorial, *, partial=False):
    from scorecard_output import write
    report = analyze(roots, control, names, factorial, partial=partial)
    for work, plan in expand(roots):
        require(not out.resolve().is_relative_to(Path(plan["run"]).resolve()),
                "write the scorecard outside the run")
        require(all(not out.resolve().is_relative_to(work / (name + suffix))
                    for name in plan["trials"] for suffix in ("", ".pending")),
                "write the scorecard outside the candidate directories")
    write(out, report)
    print(f"Verified {len(report['trials'])} trials across {len(report['inputs'])} seed(s). "
          f"Scorecard saved in {out}.")
    for message in report["warnings"]:
        print(f"WARNING: {message}")
