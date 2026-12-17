# Training results through Generation 6

[Resume the Mac run](HANDOFF.md) · [Gen 5 protocol](GEN5.md) · [Gen 6 protocol](GEN6.md) · [Next experiment](../ROADMAP.md#generation-7-proposal)

These are observations from the owner's Mac reports, private distributed
receipts, trial logs and Kaggle result. The repository contains the
[bootstrap summary](../training/GENERATION_0_RESULTS.json). Later raw data
stays with the owner. **Gen 6 B is the saved champion.** The Mac's
selection, decision and report agree with the run state of `7 / 6 / selfplay`.

## Champion history

Human share is the probability of drawing a supervised **position** during
training. The reported `sources_json` weights for G1–4 take precedence over
the default schedule. G5 used a 0.5 collection override and a frozen trial.

| Gen | Opponent | Human share | Games | Score | Match Elo and approximate 95% interval | Outcome | Ladder Elo |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: |
| 0 | — | 100% | — | — | — | Bootstrap | 0.00 |
| 1 | 0 | 50% | 400 | 53.00% | +20.87 [−9.92, +52.00] | Promoted at cap | +20.87 |
| 2 | 1 | 70% | 400 | 54.50% | +31.35 [+0.78, +62.42] | Promoted at cap | +52.23 |
| 3 | 2 | 20% | 160 | 45.00% | −34.86 [−82.89, +13.17] | SPRT reject | — |
| 4 | 2 | 50% | 200 | 53.25% | +22.62 [−21.24, +66.76] | Promoted at cap | +74.84 |
| 5 (D) | 4 | 50% | 80 | 73.125% | +173.89 [+103.18, +247.70] | SPRT accept | +248.73 |
| 6 (B) | 5 | 50% | 200 | 55.75% | +40.13 [−2.16, +81.72] | Promoted at cap | +288.86 |

G1 and G2 used legacy v1 evaluation with only 50 unique openings in 400
games. Phase 2b introduced a 500-position book, a separate 100-position
benchmark book, unique colour-swapped pairs within each match, a paired
likelihood calculation and a 200-game cap from G3. The four-game plumbing
check with seed 24681357 used openings 385 and 277 in both colours and had
no ladder effect. The migration changed only `match.max_games` in the saved
configuration. The backup was `~/Library/Logs/chessbot/phase-2b.BtJTLi/run-before-phase-2b.json`.

G3's LLR was −3.549 and G4's was +0.212. The latter promoted on the sign of
the LLR at the cap. G3's human validation WDL Brier score worsened to 0.5948
from G2's 0.5531 and G4 recovered to 0.5589. That motivated retaining 50/50
as a control. Different replay windows and random samples prevent attributing
G3's loss solely to the human weight. Rejected candidates contribute no
ladder increment, but their self-play can remain in the replay window.

The ladder adds **unrounded** promotion estimates from each incumbent.
Intervals describe individual matches, conditional on the opponent, and
are approximate under sequential stopping. No direct Gen 6 vs Gen 0 match
or external Elo calibration has been reported. [Evaluation details](EVALUATION.md)

## Generation 6 budget comparison

**B earned promotion against Gen 5 D.** Its LLR of +1.733 was positive
at the 200-game cap (`max_games`) and below the +2.944 early acceptance
threshold. The match interval includes zero. Both anchors scored 1.0.
The run reported 115,597 new self-play positions.

Each trial started from D with fresh AdamW, six 64-channel blocks, batch
512, Q weight 0.10 and 50/50 human and replay sampling. Each budget had
its own cosine decay after 100 warmup steps. The two validation sets
each contained 4,096 positions. Times include validation and exclude export.

| Trial | Updates | Train time | Final train loss | Human loss | Human top-1 | Self-play loss | Self-play top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 4,000 | 13m 38s | 2.5348 | 2.7572 | 43.38% | 2.7425 | 53.64% |
| B | 8,000 | 27m 58s | 2.4991 | 2.7460 | 44.26% | 2.7463 | 53.15% |
| C | 12,000 | 41m 19s | 2.4648 | 2.7521 | 43.99% | 2.7569 | 53.39% |

| Trial | Human WDL accuracy | Human Brier | Self-play WDL accuracy | Self-play Brier |
| --- | ---: | ---: | ---: | ---: |
| A | 54.22% | 0.5537 | 66.97% | 0.4186 |
| B | 53.49% | 0.5601 | 66.80% | 0.4181 |
| C | 53.78% | 0.5627 | 66.58% | 0.4224 |

B had the best human top-1 and lowest human validation loss. A led on
self-play top-1 and loss. C reduced training loss further while both
validation losses rose relative to B. Lower Brier scores are better.

The Mac listed `BA-40.json`, but the screen score was unavailable for
this summary. C remained in `C.pending` without a published ONNX model
or a recorded C–A screen. Use 8,000 updates as a provisional control.
The promotion match compared B with D and cannot rank A, B and C.

## Why the workload moved off the Mac

The 8 GB M1 uses CoreML with possible CPU fallback and MPS training. The
main time costs were generating games and evaluating candidates. Durations
below are stage seconds from `stage_summary.csv`, including recorded retries.
Each of G1–4 produced 1,200 games and trained for 4,000 updates.

| Gen | New self-play rows | Self-play s | Train s | Match s |
| --- | ---: | ---: | ---: | ---: |
| 1 | 105,188 | 53,164 | 775 | 8,211 |
| 2 | 118,247 | 27,737 | 795 | 8,953 |
| 3 | 116,996 | 26,165 | 799 | 3,162 |
| 4 | 116,813 | Imported | 839 | 4,110 |

G3 took about 8 h 22 min across those stages, with 1.25 GB peak stage RSS.
Remote work and keeping the laptop available took priority over the eight-hour
local target. In G4 the owner assignments were 12 Mac, 6 Colab and 6 Kaggle.
Five Mac chunks averaged 1,078 s each. Colab finished the other seven under
the Mac worker name at 311 s each on average. Its own six averaged 299 s.
Kaggle's six averaged 254 s. The receipt's `provider` matters when workers
move. The corresponding G5 assignments were **2 Mac, 10 Colab, 12 Kaggle**.
All 24 were verified and imported without local fill. The G5 report records
116,501 self-play rows. Stage times are NA in that row. Use its own
`distributed.json` for worker timings.

Both distributed runs used 50 games per chunk, 400 simulations per move,
32 parallel games, one leaf per tree, fixed physical batch 32, one thread,
512 maximum plies and 30 sampling plies. The saved run differs from the
[200-simulation self-play preset](../pipeline/configs/m1_overnight.json).
One Colab chunk completed 50 games in 316 s with 4,976 moves, 1,912,921
evaluated positions and 154,200 calls. That is **12.4 real rows per call**
and about 6,054 positions/s. The observed 0.3/15 GB GPU RAM only
measures allocation. Measure GPU utilization, batch occupancy, game lengths,
CPU work and actual throughput before increasing concurrency.

## Human data and common trial design

The [Elite converter](GEN5.md#2-build-the-extra-pool-once) streamed April–July
2024 Lichess Elite PGNs directly from monthly ZIPs. Both players needed at
least 2200 Elo and base time plus 40 increments of at least 180 seconds.
Filtering and whole-game deduplication included the original training and
validation sets. The legacy first training chunk had 47,193 nonempty games
and nine additional game counts without starts. The converter now checks
move continuity while tolerating those zero-move counts.

| Month | Added training games | Added training positions | Separate test games |
| --- | ---: | ---: | ---: |
| April | 38,139 | 2,951,424 | 250 |
| May | 37,933 | 2,951,452 | 250 |
| June | 37,952 | 2,951,408 | 250 |
| July | 37,718 | 2,951,389 | 250 |
| Total | 151,742 | 11,805,673 | 1,000 |

The original 4,194,402 rows plus these additions give **16,000,075** training
positions. Completing the last game accounts for the 75-row overshoot.
The expanded pool combines original files and external `extra/` files.
Preserve `manifest.json` and `test/` separately. The 1,000 test games have
no role in selection. The original `supervised_val` remains the human probe.

All four trials started from Gen 4 with seed 4 and a fresh optimizer. The
four-generation replay window included G2–5. Holding out all 50 games in
`gen_0005/selfplay/chunk_000023.bin` left 464,389 eligible replay rows.
The holdout is specific to this comparison. At 4,000 × 512, each trial made
2,048,000 draws with replacement. Separate random streams kept the replay
sequence fixed while the human pool changed. A drew 1,024,635 replay and
1,023,365 human rows. A, C and D each saw 413,360 distinct replay rows.
A and C saw 907,879 distinct human rows. D saw 991,429, about 6.2% of the
larger pool. Distinct rows may represent the same position in different games.

## Candidate results

The following results, screens and promotion evidence cover **Gen 5**.

Each human validation summary used 4,096 positions. WDL is the outcome head.
Lower loss and Brier are better. `q_ratio` weights the search-derived part of
the WDL target independently of how often a human row is sampled.

| Trial | Blocks × channels | Human rows | Q weight | Train s | Human top-1 | Human loss | Human WDL Brier | Self-play holdout Brier | Export |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A | 6 × 64 | 4.2M | 0.30 | 823 | 42.94% | 2.8402 | 0.5584 | 0.5095 | Passed |
| B (earlier run) | 6 × 64 | 4.2M | 0.10 | 778 | 42.11% | 2.8400 | 0.5599 | Unknown | Failed |
| C | 8 × 64 | 4.2M | 0.10 | 923 | 42.53% | 2.8406 | 0.5609 | 0.5232 | Passed |
| D | 6 × 64 | 16M | 0.10 | 785 | 43.04% | 2.7754 | 0.5503 | 0.5093 | Passed |

B's metrics come from the earlier completed training log. Check
`$WORK/B.pending/train.json` for the exact retry used in the diagnostic
screen. C added two identity-initialized residual blocks and cost about
19% more training time than that B attempt. D kept the small network
and improved the human validation metrics at similar training cost.

### Why B was diagnostic only

- G2's real batch-32 export failure reached 0.000110626 against the 0.0001
  limit. In the two 32-position probes, disabling NNPACK removed all 15
  violations. This alone still failed a G1 synthetic check. The export CLI
  uses a single-threaded CPU reference with NNPACK disabled during comparison,
  explicit batch normalization and ConvBNFusion disabled in both the ORT
  comparison and Rust engine. See [export contract](../SPEC.md#4-neural-network--onnx-contract).
- B completed training but failed seeded random batch 7 on PyTorch 2.15.0
  and CPU ORT 1.31.1. The diagnostic found 1,844 raw discrepancies, maximum
  0.000412 and worst error 2.332 times its bound. No probability violations
  or top-choice flips occurred. Random batch 1 and real batches 1, 7 and 32
  passed. Against FP64 both FP32 implementations contributed error. Disabling
  ORT optimizations left the count unchanged. Folding batch normalization
  increased it to 3,454.
- After the first temporary checkpoint was lost, recovery was added to
  preserve completed training as `<letter>.pending` with `trained.json`
  and, on export failure, `parity.json`. [Diagnostic screening](GEN5.md#optional-diagnostic-matches)
  checks extra held-out data and allows bounded synthetic drift only in its
  temporary graph. **B has no promotion receipt.** Keep production tolerances.

### Screening and selection

The Mac ran `screen --diagnostic` with 20 colour-swapped benchmark openings
per comparison, seed 5,500,000 and 200 simulations. In each row the first
letter is the scoring side. Check `$WORK/screen-only-prwn369o/` for
`inputs.json`, `B-checks.json`, `BA-40.json`, `CB-40.json` and `DB-40.json`.

| Pair | W / D / L | Score | Approximate Elo and 95% interval |
| --- | --- | ---: | --- |
| B vs A | 21 / 5 / 14 | 58.75% | +61.4 [−45.1, +167.0] |
| C vs B | 16 / 11 / 13 | 53.75% | +26.1 [−49.5, +108.9] |
| D vs B | 23 / 6 / 11 | 65.00% | +107.5 [+8.4, +215.5] |

D combined the strongest observed screen against B with a passing export,
good validation and the six-block inference cost. The screens shared one
training seed, used few openings and had no multiple-comparison adjustment.
They provide no direct D vs A or D vs C estimate. D vs B changed the human
pool's size **and** composition. D vs Gen 4 also changed Q weighting, replay
and training history. The gain cannot be assigned to any single change.

## Promotion evidence

The [Kaggle experiment](gen5-promotion/README.md) used the separate promotion
book, seed 5,000,000, logical batch 8, physical batch 32, 200 simulations and
a 300-ply cap. Two 40-game blocks gave 40 paired observations. The histogram
`[1, 2, 11, 11, 15]` yields 58.5 points out of 80. LLR **3.812000693** exceeded
the +2.94444 acceptance boundary for 0 vs +40 Elo at α = β = 0.05. This was
the first positive early stop. A pair histogram alone cannot recover W/D/L.

The saved match estimate is +173.887 Elo. The Gen 5 ladder entry was
+248.7274 with a conditional 95% interval of [+178.0183, +322.5397].
The 20-game random and material anchors each scored 1.0. Installed D
trained for 4,000 steps with six blocks and Q weight 0.10. The report
shows final training loss 2.61424 and validation top-1 of 43.042%.

Kaggle measured **330.987920658 seconds** for the match alone, 4.14 s/game
versus 19.76 s/game in G3 on the Mac. The observed ratio of about 4.8 varies
with game length, hardware and workload. It excludes setup, parity, file
transfer and anchors. Preserve the raw result for timing and game-level audits.
