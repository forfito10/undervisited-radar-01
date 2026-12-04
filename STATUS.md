# Undervisited Radar — STATUS

## Model
- Ridge regression on log(final 30-day visits), 11 features, lambda 0.3,
  fitted on all 12 public practice snapshots. Weights embedded as literals
  in main.ts.
- Features: despiked log-slopes (full + recent 7d), despiked 30-day
  exponential projection (growth capped 0.25/day, halved after day 14),
  need/level ratio, favorites share, session length, age, spike ratio,
  level, history length, launch flag.
- Week-kind detector: median log-slope of established games (25,000+
  visits) + last-week/first-week ratio. Empty list when both signals say
  "nothing broke out" (platLog < -0.017 and platL7F7 < 0.90). List length:
  quiet 3, normal 6, viral 10.

## Validation (leave-one-snapshot-out, bar 0.4)
- 88/96 dev points: p01 0.47 PASS, p02 0.47 PASS, p03 0.47 PASS,
  p04 0.42 PASS, p05 0.45 PASS, p06 0.29 fail, p07 0.54 PASS,
  p08 0.80 PASS, p09 0.61 PASS, p10 1.00 PASS, p11 1.00 PASS,
  p12 1.00 PASS. ex1: [g114] only (score 1.00).
- Baselines on the same set: last-day top-10 24/96, total-visits top-10
  24/96, empty-always 24/96.
- Lambda plateau 0.1–0.5 all give 88/96; extended features (R², slope
  diff, second projection) overfit (64/96) and were dropped.
- Known weak spot: normal weeks (p06). Two of its three missed breakouts
  are flat-then-rise / single-day games that nothing in the snapshot
  predicts; the third is a low-level steady grower the model underrates.
  Further tuning only chases that one snapshot — stopped here.

## Files
- main.ts — entrypoint (Node 22, stdlib only)
- README.md, LICENSE (MIT), STATUS.md
