"""Read one receipt-verified trial and its completed training attempt."""
import json

import candidates
import elo
from comparison_plan import validate_training
from run_layout import read_json
from shards import require
from trial_matches import confirm, saved_race

HOLDOUTS = {"human": "val", "selfplay": "selfplay_val"}
METRICS = ("wdl_brier", "wdl_loss", "wdl_accuracy", "policy_kl", "policy_top1", "policy_loss")


def measurements(folder, row):
    with (folder / "train_history.jsonl").open() as stream:
        events = [r for line in stream if (r := json.loads(line))["attempt_id"] == row["attempt_id"]]
    require(len(events) >= 4 and events[0]["event"] == "start" and events[-1]["event"] == "complete"
            and events[-1]["steps"] == row["steps"], f"{folder}: missing completed training attempt")
    metadata = events[0]["metadata"]
    points = events[1:-1]
    require(all(r["event"] == "metrics" for r in points)
            and points[0]["steps"] == 0 and points[-1]["steps"] == row["steps"]
            and all(a["steps"] < b["steps"] for a, b in zip(points, points[1:])),
            f"{folder}: invalid learning curve")
    if row.get("intermediate_selfplay"):
        stride = metadata["steps_per_epoch"]
        require([p["steps"] for p in points] == [*range(0, row["steps"], stride), row["steps"]]
                and all(p.get("val") and p.get("selfplay_val") for p in points),
                f"{folder}: incomplete holdout history")
    for key in HOLDOUTS.values():
        require(points[0][key] == row["baseline_" + key] and points[-1][key] == row[key],
                f"{folder}: history disagrees with {key} summary")
    return metadata, points


def trial(work, plan, name, *, pending=False):
    folder = work / (f"{name}.pending" if pending else name)
    receipt = (candidates.checked_pending(folder, plan, name) if pending
               else candidates.checked(work, plan, name))
    row = read_json(folder / "train.json")
    spec = candidates.recipe(plan, name)
    require(row["seed"] == plan["seed"] and row["candidate"] == name and row.get("recipe", spec) == spec,
            f"{folder}: inconsistent recipe or seed")
    cfg = dict(plan["config"]["train"], steps=spec["steps"])
    validate_training(plan, cfg, row)
    meta, points = measurements(folder, row)
    require(meta["seed"] == plan["seed"] and meta["steps"] == spec["steps"]
            and meta["steps_per_epoch"] == plan.get("experiment", {}).get("validation_steps", cfg["steps_per_epoch"]),
            f"{folder}: inconsistent training settings")
    priority = row.get("priority_summary", {}).get("seconds", 0.)
    elapsed = row.get("elapsed_seconds", row["seconds"] + priority)
    require(elapsed >= row["seconds"] > 0 and priority >= 0, "invalid trial timing")
    identity = dict(seed=plan["seed"], candidate=name)
    cap = row.get("compute_seconds")
    result = dict(identity, attempt_id=row["attempt_id"], model_sha256=receipt["files"].get("model.onnx"),
                  device=meta["device"], steps=row["steps"], step_limit=spec["steps"], compute_seconds=cap,
                  stop_reason=row.get("stop_reason", "steps"), samples_seen=row["samples_seen"],
                  steps_per_second=row["steps"] / elapsed, samples_per_second=row["samples_seen"] / elapsed,
                  elapsed_seconds=elapsed, setup_seconds=row.get("setup_seconds"), priority_seconds=priority,
                  loop_seconds=row["seconds"], timing="measured" if "elapsed_seconds" in row else "estimated",
                  peak_rss_bytes=row["peak_rss_bytes"], drift_alarm=row["value_drift"]["alarm"],
                  outcome_weight=row.get("outcome_weight"), drift_tolerance=row["value_drift"]["tolerance"],
                  blocks=row["blocks"], q_ratio=row["q_ratio"], value_lambda=spec.get("value_lambda", 1.),
                  priority_alpha=spec.get("priority", {}).get("alpha", 0.))
    if cap is not None:
        result["budget_difference_seconds"] = elapsed - cap
    curve = []
    for point in points:
        item = dict(identity, steps=point["steps"], samples_seen=point["samples_seen"], lr=point["lr"],
                    elapsed_seconds=point.get("elapsed_seconds", point["seconds"] + priority))
        for label, field in HOLDOUTS.items():
            for key in METRICS:
                item[f"{label}_{key}"] = (point.get(field) or {}).get(key)
        curve.append(item)
    for label, field in HOLDOUTS.items():
        result[f"{label}_samples"] = row[field]["samples"]
        for key in METRICS:
            column = f"{label}_{key}"
            result["baseline_" + column] = curve[0][column]
            result[column] = curve[-1][column]
            result[column + "_change"] = curve[-1][column] - curve[0][column]
        brier = label + "_wdl_brier"
        gain = -result[brier + "_change"]
        result[label + "_brier_gain"] = gain
        result[label + "_brier_gain_per_hour"] = 3600 * gain / elapsed
        result[label + "_brier_gain_per_million"] = 1e6 * gain / row["samples_seen"]
        measured = [r for r in curve if r[brier] is not None]
        best = min(measured, key=lambda r: r[brier])
        result[label + "_best_brier"] = best[brier]
        result[label + "_best_step"] = best["steps"]
        result[label + "_max_drift"] = max(r[brier] for r in measured) - curve[0][brier]
        # The trainer passes all replay sources first and exactly one human source last.
        group = slice(-1, None) if label == "human" else slice(None, -1)
        counts = row["draw_counts"][group]
        distinct = sum(c["distinct"] for c in counts)
        result[label + "_draws"] = sum(c["draws"] for c in counts)
        result[label + "_distinct"] = distinct
        result[label + "_coverage"] = distinct / sum(s["samples"] for s in row["sources"][group])
    return result, curve


def matches(work, plan, control, rows, warnings):
    if (work / "race.json").exists():
        report = saved_race(work, plan)
        if report["control"] != control:
            warnings.append(f"{work}: omitted screening against a different control.")
        else:
            for name, row in rows.items():
                if name != control and name in report["arms"]:
                    arm = report["arms"][name]
                    games = 2 * arm["pairs"]
                    row.update(screen_pairs=arm["pairs"], screen_score=arm["score"],
                               screen_elo=elo.score_to_elo(arm["score"], games),
                               screen_elo_lower=elo.score_to_elo(arm["lower"], games),
                               screen_elo_upper=elo.score_to_elo(arm["upper"], games),
                               screen_lower=arm["lower"], screen_upper=arm["upper"],
                               screen_confidence=report["confidence"])
    for name, row in rows.items():
        folder = work / "confirmation" / f"{name}.{control}"
        if not (folder / "summary.json").exists():
            if folder.exists():
                warnings.append(f"{folder}: incomplete confirmation excluded.")
            continue
        spec = read_json(folder / "schedule.json")
        report = confirm(None, work, plan, name, control, spec["games"], spec["block_games"],
                         spec["opening_offset"])
        for key in ("games", "wins", "draws", "losses", "score", "elo", "opening_offset",
                    "engine_sha256", "seed", "book_sha256"):
            row["confirmation_" + key] = report[key]
        for key in ("score", "elo"):
            low, high = report[key + "_ci95"]
            row["confirmation_" + key + "_lower"] = low
            row["confirmation_" + key + "_upper"] = high
