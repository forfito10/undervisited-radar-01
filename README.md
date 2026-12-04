# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/forfito10/undervisited-radar-01/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/forfito10/undervisited-radar-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Offline forecaster that reads a snapshot of Roblox game records and ranks the
under-25,000-visit games most likely to pass 100,000 visits in the next 30 days.

## How it works

1. **Despike.** Each game's daily series is cleaned first: a day more than 3x
   the median of the previous 5 days is capped at 1.5x that median. The
   one-day spike that fades is the main trap in this data; genuine growers
   rise over many days.
2. **Project.** A despiked exponential projection of the next 30 days
   (level = median of the last 3 days, growth = recent log-slope capped at
   0.25/day, halved after day 14), plus staying-power signals (favorites
   share, session length), age, history length and spike ratio.
3. **Rank.** A ridge regression on log(final 30-day visits), fitted on the 12
   public practice snapshots, scores every eligible game; the highest
   predicted finals go first.
4. **Week kind.** The platform drift is read off the established games
   (25,000+ visits): their median log-slope. A week where nothing broke out
   drifts down hard (about −0.023) and is answered with an **empty list** —
   the only answer that scores there. Otherwise the list length follows the
   expected breakout count: quiet 3, normal 6, viral 10, because picks past
   the breakout count only grow the score's denominator.
5. **Deterministic.** No wall clock, no randomness, no network.

## Verification (dev)

Leave-one-snapshot-out validation of this exact model on the 12 practice
snapshots: **88/96 points** — 11 of 12 cases pass at bar 0.4 (the one miss
is a normal week at 0.29). The three no-breakout weeks are all caught by
the empty-list detector. Baselines on the same set: top-10 by last-day
visits 24/96, top-10 by total visits 24/96, empty list always 24/96.

## Run

```sh
node main.ts   # reads $MAKEFUN_INPUT_DIR (default /input), writes $MAKEFUN_OUTPUT_DIR (default /output)
```
