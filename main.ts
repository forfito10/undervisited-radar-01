// Undervisited Radar — Rank the Next Roblox Breakout.
//
// Reads every snapshot in MAKEFUN_INPUT_DIR (default /input): one JSON object
// {"snapshot_date", "games": [...]} per <id>.in file. Writes one answer per
// <id>.out in MAKEFUN_OUTPUT_DIR (default /output): {"ranked": [ids]}.
//
// Method (fitted on the 12 public practice snapshots):
//   1. Despike each game's daily series: a day more than 3x the median of the
//      previous 5 days is capped at 1.5x that median. One-day spikes that fade
//      are the main trap; genuine growers rise over many days, not in one jump.
//   2. Per game, compute a despiked exponential projection of its next-30-day
//      visits (level = median of the last 3 days, growth = recent log-slope
//      capped at 0.25/day, halved after day 14) plus staying-power signals
//      (favorites share, session length), age, history length and spike ratio.
//   3. A ridge regression on log(final 30-day visits), fitted on the practice
//      snapshots, turns those features into a predicted final total. Games are
//      ranked by that prediction, likeliest breakout first.
//   4. The week kind is read off the platform itself: the median log-slope of
//      the established games (25,000+ visits). A week where nothing broke out
//      drifts down hard (median slope about -0.023) and is answered with an
//      empty list — the only answer that scores there. Otherwise the list
//      length follows the expected breakout count: quiet 3, normal 6, viral 10,
//      because extra picks past the breakout count only grow the denominator.
//   5. No wall clock, no randomness, no network: two runs write identical bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Ridge weights fitted on the 12 public practice snapshots (lambda 0.3,
// target log of the game's visits 30 days after the snapshot). Leave-one-
// snapshot-out validation of this exact model: 88/96 dev points (11 of 12
// practice cases pass at bar 0.4; the one miss is a normal week at 0.29).
const FEATURES = [
  'logSlopeNz', 'logSlopeRec', 'logProj', 'logNeedOverLvl', 'favR',
  'logSess', 'logAge', 'spike', 'logLvl', 'nz', 'launch',
] as const;
const W: Record<string, number> = {
  logSlopeNz: 0.1048,
  logSlopeRec: -0.0254,
  logProj: 0.4943,
  logNeedOverLvl: -0.3229,
  favR: 0.0343,
  logSess: 0.0457,
  logAge: 0.1508,
  spike: 0.0503,
  logLvl: 0.3044,
  nz: 0.0673,
  launch: 0.0119,
};
const B = 9.0496;
const MU: Record<string, number> = {
  logSlopeNz: 0.0075,
  logSlopeRec: 0.011,
  logProj: 9.2499,
  logNeedOverLvl: 3.456,
  favR: 0.0525,
  logSess: 2.4599,
  logAge: 3.5728,
  spike: 1.6575,
  logLvl: 4.5898,
  nz: 11.9316,
  launch: 0.1273,
};
const SD: Record<string, number> = {
  logSlopeNz: 0.0923,
  logSlopeRec: 0.101,
  logProj: 1.3406,
  logNeedOverLvl: 1.543,
  favR: 0.0298,
  logSess: 0.6201,
  logAge: 1.5817,
  spike: 3.84,
  logLvl: 1.5146,
  nz: 4.0278,
  launch: 0.3333,
};

const LIST_LEN: Record<string, number> = { none: 0, quiet: 3, normal: 6, viral: 10 };

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

// Cap one-day spikes: a day over 3x the median of the previous 5 days is
// replaced by 1.5x that median. Days before a game's release are 0 and are
// left alone (a launch is not a spike).
function despike(daily: number[]): number[] {
  const out = [...daily];
  for (let i = 0; i < daily.length; i++) {
    const prev = out.slice(Math.max(0, i - 5), i).filter((v) => v > 0);
    if (prev.length === 0) continue;
    const med = median(prev);
    if (med > 0 && out[i] > 3 * med) out[i] = Math.round(med * 1.5);
  }
  return out;
}

// Ordinary-least-squares slope of log daily visits against day index.
function logSlope(values: number[]): number {
  const n = values.length;
  if (n <= 1) return 0;
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (let i = 0; i < n; i++) {
    const v = Math.log(Math.max(values[i], 1));
    sx += i; sy += v; sxx += i * i; sxy += i * v;
  }
  const den = n * sxx - sx * sx;
  return den === 0 ? 0 : (n * sxy - sx * sy) / den;
}

type Feats = Record<string, number>;

function gameFeatures(g: Game): Feats {
  const d = g.daily_visits;
  const ds = despike(d);
  const firstNz = ds.findIndex((v) => v > 0);
  const eff = firstNz < 0 ? [] : ds.slice(firstNz);
  const nz = eff.length;
  const logSlopeNz = logSlope(eff);
  const logSlopeRec = logSlope(eff.slice(-7));
  const last3 = [...ds.slice(-3)].sort((a, b) => a - b);
  const lvl = nz <= 1 ? d[d.length - 1] : last3[1];
  const prev = d.slice(0, d.length - 1);
  const prevMed = median(prev);
  const spike = prevMed > 0 ? d[d.length - 1] / prevMed : 0;
  const need = (100000 - g.visits) / 30;
  // Despiked exponential projection of the next 30 days: recent growth,
  // capped at 0.25/day, halved after day 14 (growth does not run forever).
  const gr = Math.max(0, Math.min(logSlopeRec, 0.25));
  let proj = 0;
  for (let t = 1; t <= 30; t++) {
    const g2 = t <= 14 ? gr : gr * 0.5;
    proj += lvl * Math.pow(Math.exp(g2), t);
  }
  const projTotal = g.visits + proj;
  return {
    logSlopeNz,
    logSlopeRec,
    logProj: Math.log(Math.max(projTotal, 1)),
    logNeedOverLvl: Math.log(Math.max(need, 1) / Math.max(lvl, 1)),
    favR: g.favorites / Math.max(g.visits, 1),
    logSess: Math.log(Math.max(g.avg_session_min, 0.1)),
    logAge: Math.log(Math.max(g.days_since_release, 1)),
    spike,
    logLvl: Math.log(Math.max(lvl, 1)),
    nz,
    launch: nz <= 4 ? 1 : 0,
  };
}

function predict(f: Feats): number {
  let z = B;
  for (const name of FEATURES) z += W[name] * ((f[name] - MU[name]) / SD[name]);
  return z;
}

// Week kind from the platform drift: median log-slope and median
// last-week / first-week ratio over the established games (25,000+ visits).
function weekKind(games: Game[]): string {
  const est = games.filter((g) => g.visits >= 25000);
  if (est.length === 0) return 'normal';
  const platLog = median(est.map((g) => logSlope(g.daily_visits)));
  const ratios = est.map((g) => {
    const d = g.daily_visits;
    const first = d.slice(0, 7).reduce((a, b) => a + b, 0) / 7;
    const last = d.slice(-7).reduce((a, b) => a + b, 0) / 7;
    return first > 0 ? last / first : 1;
  });
  const platL7F7 = median(ratios);
  if (platLog < -0.017 && platL7F7 < 0.9) return 'none';
  if (platLog < -0.002) return 'quiet';
  if (platLog < 0.015) return 'normal';
  return 'viral';
}

function rankSnapshot(snapshot: { games: Game[] }): string[] {
  const games = snapshot.games ?? [];
  const kind = weekKind(games);
  const limit = LIST_LEN[kind] ?? 6;
  if (limit === 0) return [];
  const scored = games
    .filter((g) => typeof g.id === 'string' && g.visits < 25000)
    .map((g) => ({ id: String(g.id), score: predict(gameFeatures(g)) }));
  scored.sort((a, b) => (b.score - a.score) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  return scored.slice(0, limit).map((s) => s.id);
}

function main(): void {
  let names: string[];
  try {
    names = readdirSync(INPUT_DIR);
  } catch {
    return;
  }
  mkdirSync(OUTPUT_DIR, { recursive: true });
  for (const name of names) {
    if (!name.endsWith('.in')) continue;
    const id = name.slice(0, -3);
    const inPath = join(INPUT_DIR, name);
    const outPath = join(OUTPUT_DIR, `${id}.out`);
    let ranked: string[] = [];
    try {
      const snapshot = JSON.parse(readFileSync(inPath, 'utf8'));
      ranked = rankSnapshot(snapshot);
    } catch {
      ranked = [];
    }
    writeFileSync(outPath, `${JSON.stringify({ ranked })}\n`);
  }
}

main();
