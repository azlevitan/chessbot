#!/bin/bash
# Run from the Phase 9.1 checkout. The original Mac engine stays in phase9/code.
set -euo pipefail
cd "$(dirname "$0")/.."
EXP=${EXP:-"$HOME/ChessbotData/gen7-experiments"}
P9=${P9:-"$EXP/phase9"}
RUN=${RUN:-"$EXP/run"}
PY=${PY:-"$HOME/.venvs/chessbot/bin/python"}
POOL=${POOL:-"$HOME/ChessbotData/elite-16m"}
ENGINE=${ENGINE:-"$P9/code/engine/target/release/engine"}

phase9_replicate() {
    local arm=$1 mode=$2
    local args=(--run "$RUN" --pool "$POOL" --work "$P9/$arm"
        --recipes docs/phase9_recipes.json --seeds 7 8 9 --validation-steps 500 --recover-phase9)
    if [[ "$arm" == time ]]; then
        args+=(--compute-seconds 1200)
    fi
    echo "Phase 9 $arm $mode"
    "$PY" -u pipeline/experiment.py replicate "${args[@]}" "$mode"
}

phase9_inventory() {
    local arm
    for arm in updates time; do
        "$PY" pipeline/experiment.py scorecard --partial --work "$P9/$arm" --out "$P9/$arm-inventory"
        cat "$P9/$arm-inventory/inventory.csv"
    done
}

phase9_scorecard() {
    "$PY" pipeline/experiment.py scorecard --work "$P9/$1" --out "$P9/$1-report" --control A --factorial A E H I
}

case "${1:-}" in
    check)
        phase9_replicate updates --check-exports
        phase9_replicate time --check-exports
        echo "Both export checks passed. No candidates published."
        ;;
    inventory) phase9_inventory ;;
    publish)
        phase9_replicate updates --export-only
        phase9_replicate time --export-only
        phase9_inventory
        ;;
    updates|time)
        phase9_replicate "$1" --continue-on-export-error
        phase9_scorecard "$1"
        ;;
    confirm)
        phase9_scorecard updates
        for seed in 7 8 9; do
            "$PY" pipeline/experiment.py confirm --engine "$ENGINE" --work "$P9/updates/seed-$seed" \
                --candidate H --control A --games 400 --block-games 20
        done
        phase9_scorecard updates
        ;;
    *) echo "Usage: bash docs/phase9_mac.sh {check|inventory|publish|updates|time|confirm}" >&2; exit 2 ;;
esac
