"""Portable HTML and machine-readable copies of the same verified results."""
import csv
from html import escape
import tempfile
from pathlib import Path

from analysis_plot import _chart
from run_layout import read_json, write_json_atomic
from shards import require

TABLES = ("inventory", "trials", "curves", "summary", "paired_deltas", "paired_summary",
          "effects", "effect_summary", "confirmation_summary")
STYLE = """
body{background:#f7f9fc;color:#1b3046;font:15px/1.55 system-ui;margin:0 auto;max-width:1120px;padding:32px 4vw}
h1,h2{letter-spacing:-.03em;line-height:1.15}h1{font-size:35px;margin:8px 0}h2{font-size:21px}
section{background:white;border:1px solid #dce3eb;border-radius:12px;padding:12px 22px;margin:18px 0}
nav,.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:13px}a{color:#135c82}
.legend i{display:inline-block;width:12px;height:3px;margin:0 6px 3px 0}svg{width:100%}
svg text{font:13px system-ui;fill:#475569}summary{cursor:pointer;font-weight:bold;color:#885309}
div.scroll{overflow:auto}table{font-size:14px;width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse}
td,th{text-align:right;padding:7px 10px;border-bottom:1px solid #e2e8f0;white-space:nowrap}
td:first-child,th:first-child{text-align:left}th{font-weight:600;color:#37566e}tr:hover{background:#eff6ff}
small{color:#315973;font-weight:600;letter-spacing:.05em}p{max-width:90ch}
"""


def table(title, rows, fields):
    if not rows:
        return ""

    def display(value):
        if value is None:
            return "—"
        return f"{value:.5g}" if type(value) is float else escape(str(value))

    head = "".join(f"<th>{escape(label)}</th>" for label in fields.values())
    body = "".join("<tr>" + "".join(f"<td>{display(r.get(k))}</td>" for k in fields) + "</tr>" for r in rows)
    return (f'<section><h2>{escape(title)}</h2><div class="scroll"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{body}</tbody></table></div></section>')


def render(report):
    rows = report["trials"]
    control = escape(report["control"])
    links = ['<a href="scorecard.json">Full JSON</a>']
    links.extend(f'<a href="{name}.csv">{name.replace("_", " ")} CSV</a>' for name in TABLES if report[name])
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8">'
             '<meta name="viewport" content="width=device-width,initial-scale=1">'
             '<title>Learning experiment</title>', f'<style>{STYLE}</style><body>',
             f'<small>GENERATION {report["generation"]} · {len(report["inputs"])} TRAINING SEED(S)</small>',
             '<h1>Learning experiment</h1>',
             f'<p>Control <strong>{control}</strong> · {len(rows)} verified trials. '
             'Brier gain is baseline minus final Brier. Higher gains and lower policy KL are better. '
             'Time includes priority scoring once. A dash marks unavailable data.</p>',
             '<nav>' + "".join(links) + '</nav>']
    if report["warnings"]:
        warnings = "".join(f"<li>{escape(w)}</li>" for w in report["warnings"])
        parts.append(f'<details open><summary>Review before interpreting</summary><ul>{warnings}</ul></details>')
    who = {"candidate": "Trial", "seed": "Seed"}
    if report["inventory"]:
        who["status"] = "Status"
        parts.append(table("Partial training inventory", report["inventory"], who))
    parts.append(table("Held-out outcomes", rows, dict(who, selfplay_wdl_brier="Self-play Brier",
                       selfplay_brier_gain="Gain", human_wdl_brier="Human Brier", human_brier_gain="Gain",
                       selfplay_policy_kl="Self-play KL", human_policy_top1="Human top 1",
                       outcome_weight="Outcome weight", drift_alarm="Drift alarm")))
    parts.append(table("Training cost", rows, dict(who, steps="Steps", stop_reason="Stop", compute_seconds="Cap (s)",
                       elapsed_seconds="Total (s)", priority_seconds="Priority (s)", samples_per_second="Samples/s",
                       selfplay_brier_gain_per_hour="Self-play gain/h", human_brier_gain_per_hour="Human gain/h")))
    parts.append(f"<p>Paired differences subtract {control} within each training seed. SD describes variation "
                 "across seeds on one shared dataset. Positive effects on gain indicate improvement. "
                 "Effects on KL and time favor lower values.</p>")
    for title, key in (("Paired differences", "paired_summary"), ("Factorial effects", "effect_summary")):
        selected = [r for r in report[key] if r["metric"] in (
            "human_brier_gain", "selfplay_brier_gain", "selfplay_policy_kl",
            "selfplay_brier_gain_per_hour", "elapsed_seconds")]
        parts.append(table(title, selected, dict(label="Contrast", metric="Metric", n="Seeds", mean="Mean",
                                                sd="SD", minimum="Min", maximum="Max", positive="Above zero")))
    screened = [r for r in rows if "screen_pairs" in r]
    confirmed = [r for r in rows if "confirmation_games" in r]
    if screened or confirmed:
        parts.append("<p>Scores are for the challenger. Screening is exploratory. Confirmation intervals are "
                     "pointwise estimates across opening pairs. Repeated openings across seeds share uncertainty.</p>")
    parts.append(table("Benchmark screening", screened, dict(who, screen_pairs="Pairs", screen_score="Score",
                       screen_lower="Lower", screen_upper="Upper", screen_confidence="Confidence", screen_elo="Elo")))
    parts.append(table("Fixed-budget confirmation", confirmed, dict(who, confirmation_games="Games",
                       confirmation_wins="W", confirmation_draws="D", confirmation_losses="L",
                       confirmation_score="Score", confirmation_elo="Elo", confirmation_elo_lower="95% low",
                       confirmation_elo_upper="95% high")))
    parts.append(table("Confirmation across matched seeds", report["confirmation_summary"],
                       dict(label="Trial", metric="Metric", n="Seeds", mean="Mean", sd="SD",
                            minimum="Min", maximum="Max")))
    for entry in report["inputs"]:
        seed = entry["seed"]
        parts.append(f'<h2>Training seed {seed}</h2>')
        curves = {name: [r for r in report["curves"] if r["seed"] == seed and r["candidate"] == name]
                  for name in report["recipes"]}
        for axis, label in (("steps", "Optimizer steps"), ("elapsed_seconds", "Elapsed seconds")):
            for source, title in (("selfplay", "Self-play"), ("human", "Human")):
                metric = source + "_wdl_brier"
                series = [(name, [(p[axis], p[metric]) for p in values]) for name, values in curves.items()]
                parts.append(_chart(f"{title} holdout by {label.lower()}", label, "WDL Brier", series))
    return "".join(parts) + "</body></html>"


def write(out, report):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        previous = out / "scorecard.json"
        require(previous.is_file() and read_json(previous).get("format") == report["format"],
                "use an empty directory or a previous scorecard for --out")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        staging = Path(tmp)
        write_json_atomic(staging / "scorecard.json", report)
        for name in TABLES:
            rows = report[name]
            fields = dict.fromkeys(k for row in rows for k in row)
            with (staging / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(fields))
                writer.writeheader()
                writer.writerows(rows)
        (staging / "index.html").write_text(render(report), encoding="utf-8")
        for file in staging.iterdir():
            file.replace(out / file.name)
