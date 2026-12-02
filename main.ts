// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026".
// Deterministic exact solver: per-line DP constraint propagation to a fixed
// point, then backtracking that branches on the whole line with the fewest
// consistent placements. No randomness, no wall clock, no network, no I/O
// outside /input and /output. Node 22, erasable TypeScript only.
//
// Input:  /input/<id>/puzzle.txt  ("W H", then H row clues, then W column
//         clues, one line each; an empty clue is "0").
// Output: /output/<id>/solution.txt ('#' filled, '.' empty, one line a row).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic per-puzzle search budget, counted in branch nodes (never by
// wall clock, so two runs always agree). Big puzzles get a smaller budget:
// their trees are far larger, so they must fail fast and leave wall time
// for the other instances of the set.
const NODE_BUDGET_SMALL = 4000;
const NODE_BUDGET_BIG = 200;
const BIG_CELLS = 2500;const COUNT_CAP = 128;
// Lines with at most this many placements get full lookahead: every
// placement is tried with propagation, and the cells all survivors agree
// on are forced before any branching happens.
const LOOKAHEAD_MAX = 8;
// How many unknown cells of the picked line one probing round tries.
const PROBE_LIMIT = 16;
// Deterministic work cap for one trial propagation (probing / lookahead).
const TRIAL_ANALYSES = 80;
// Cap for placement-count arithmetic used by the branching heuristic.
const FILL_CAP = 100000;

const DEBUG = process.env.MAKEFUN_DEBUG === '1';
let statAnalyse = 0;
let statCount = 0;
let statEnumRec = 0;
let statEnumOut = 0;
let statLook = 0;
let statLookSingle = 0;
let statLookForced = 0;
let statLookBranch = 0;
const statPickBuckets = new Int32Array(6); // <=2, <=4, <=8, <=16, <=32, >32

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (s: string | undefined): number[] => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < height!; r++) rows.push(clue(lines[1 + r]));
  for (let c = 0; c < width!; c++) cols.push(clue(lines[1 + height! + c]));
  return { width: width!, height: height!, rows, cols };
}

// ---- Line analysis -------------------------------------------------------
// All DP tables are flat scratch buffers, reused across calls (single
// threaded, never re-entrant). Prefix sums make every "can this span be
// filled / must it be empty" test O(1).

const MAXN = 128;
const MAXK = 64;
const fwd = new Uint8Array((MAXN + 1) * (MAXK + 1));
const bwd = new Uint8Array((MAXN + 1) * (MAXK + 1));
const cnt = new Int32Array((MAXN + 1) * (MAXK + 1));
const scnt = new Int32Array((MAXN + 1) * (MAXK + 1));
const diffArr = new Int32Array(MAXN + 1);
const preFill = new Int32Array(MAXN + 1); // preFill[i] = # cells in [0,i) that may be filled
const preFilled = new Int32Array(MAXN + 1); // preFilled[i] = # cells in [0,i) known FILLED

function linePrefix(cells: Int8Array, n: number): void {
  preFill[0] = 0;
  preFilled[0] = 0;
  for (let i = 0; i < n; i++) {
    preFill[i + 1] = preFill[i] + (cells[i] !== EMPTY ? 1 : 0);
    preFilled[i + 1] = preFilled[i] + (cells[i] === FILLED ? 1 : 0);
  }
}
// Can cells [a, b) all be filled? (none known EMPTY)
function canFillSpan(a: number, b: number): boolean {
  return preFill[b]! - preFill[a]! === b - a;
}
// Must cells [a, b) all be empty? (none known FILLED)
function mustEmptySpan(a: number, b: number): boolean {
  return preFilled[b]! - preFilled[a]! === 0;
}

/** Count consistent placements of one line, capped at COUNT_CAP + 1.
 *  Cheap O(n*k) DP, used to pick the branching line. */
function countPlacements(cells: Int8Array, clue: number[]): number {
  statCount++;
  const n = cells.length;
  const k = clue.length;
  const W = MAXK + 1;
  linePrefix(cells, n);
  cnt.fill(0, 0, (n + 1) * W);
  cnt[0] = 1;
  for (let i = 1; i <= n; i++) cnt[i * W] = cells[i - 1] !== FILLED ? cnt[(i - 1) * W]! : 0;
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= k; j++) {
      let c = 0;
      if (cells[i - 1] !== FILLED) c += cnt[(i - 1) * W + j]!;
      const len = clue[j - 1]!;
      const s = i - len;
      if (s >= 0 && canFillSpan(s, i)) {
        if (s === 0) {
          if (j === 1) c += 1;
        } else if (cells[s - 1] !== FILLED) {
          c += cnt[(s - 1) * W + j - 1]!;
        }
      }
      cnt[i * W + j] = c > COUNT_CAP ? COUNT_CAP + 1 : c;
    }
  }
  return cnt[n * W + k]!;
}

/** Analyse one line against its clue.
 *  Returns null on contradiction, else the forced cells ([pos, value]) and
 *  the number of consistent placements (capped at COUNT_CAP + 1). */
function analyseLine(cells: Int8Array, clue: number[]): { forced: Array<[number, number]>; count: number } | null {
  statAnalyse++;
  const n = cells.length;
  const k = clue.length;
  const W = MAXK + 1;
  linePrefix(cells, n);
  fwd.fill(0, 0, (n + 1) * W);
  bwd.fill(0, 0, (n + 1) * W);
  cnt.fill(0, 0, (n + 1) * W);
  fwd[0] = 1;
  cnt[0] = 1;
  for (let i = 1; i <= n; i++) {
    fwd[i * W] = (fwd[(i - 1) * W]! === 1 && cells[i - 1] !== FILLED) ? 1 : 0;
    cnt[i * W] = fwd[i * W]! === 1 ? 1 : 0;
  }
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      let ok = 0;
      let c = 0;
      if (cells[i - 1] !== FILLED && fwd[(i - 1) * W + j] === 1) { ok = 1; c += cnt[(i - 1) * W + j]!; }
      const s = i - len;
      if (s >= 0 && canFillSpan(s, i)) {
        if (s === 0) {
          if (j === 1) { ok = 1; c += 1; }
        } else if (cells[s - 1] !== FILLED && fwd[(s - 1) * W + j - 1] === 1) { ok = 1; c += cnt[(s - 1) * W + j - 1]!; }
      }
      fwd[i * W + j] = ok;
      cnt[i * W + j] = c > COUNT_CAP ? COUNT_CAP + 1 : c;
    }
  }
  if (fwd[n * W + k] !== 1) return null;
  bwd[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    bwd[i * W + k] = (bwd[(i + 1) * W + k] === 1 && cells[i] !== FILLED) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      let ok = 0;
      if (cells[i] !== FILLED && bwd[(i + 1) * W + j] === 1) ok = 1;
      const e = i + len;
      if (e <= n && canFillSpan(i, e)) {
        if (e === n) {
          if (j === k - 1) ok = 1;
        } else if (cells[e] !== FILLED && bwd[(e + 1) * W + j + 1] === 1) ok = 1;
      }
      bwd[i * W + j] = ok;
    }
  }
  const forced: Array<[number, number]> = [];
  // A placement (block j at [s, e)) is viable when its span can be filled,
  // its separators can be empty, and the blocks before/after it fit. Mark
  // every viable placement's span in a difference array: a cell covered by
  // at least one viable placement can be filled.
  diffArr.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= n; s++) {
      const e = s + len;
      if (!canFillSpan(s, e)) continue;
      if (s > 0 && cells[s - 1] === FILLED) continue;
      if (e < n && cells[e] === FILLED) continue;
      const pre = s === 0 ? (j === 0 ? 1 : 0) : fwd[(s - 1) * W + j];
      const post = e === n ? (j === k - 1 ? 1 : 0) : bwd[(e + 1) * W + j + 1];
      if (pre === 1 && post === 1) { diffArr[s]!++; diffArr[e]!--; }
    }
  }
  let cover = 0;
  for (let p = 0; p < n; p++) {
    cover += diffArr[p]!;
    const canFill = cover > 0;
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (fwd[p * W + j] === 1 && bwd[(p + 1) * W + j] === 1) { canEmpty = true; break; }
    }
    if (!canFill && !canEmpty) return null;
    if (canFill && !canEmpty) forced.push([p, FILLED]);
    else if (!canFill && canEmpty) forced.push([p, EMPTY]);
  }
  return { forced, count: cnt[n * W + k]! };
}

/** For one line, how many consistent placements fill each cell.
 *  Returns the total placement count and fill[p] per cell (capped). */
function lineFillCounts(cells: Int8Array, clue: number[]): { total: number; fill: Int32Array } {
  const n = cells.length;
  const k = clue.length;
  const W = MAXK + 1;
  const cap = FILL_CAP;
  linePrefix(cells, n);
  cnt.fill(0, 0, (n + 1) * W);
  scnt.fill(0, 0, (n + 1) * W);
  cnt[0] = 1;
  for (let i = 1; i <= n; i++) cnt[i * W] = cells[i - 1] !== FILLED ? cnt[(i - 1) * W]! : 0;
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= k; j++) {
      let c = 0;
      if (cells[i - 1] !== FILLED) c += cnt[(i - 1) * W + j]!;
      const len = clue[j - 1]!;
      const s = i - len;
      if (s >= 0 && canFillSpan(s, i)) {
        if (s === 0) {
          if (j === 1) c += 1;
        } else if (cells[s - 1] !== FILLED) {
          c += cnt[(s - 1) * W + j - 1]!;
        }
      }
      cnt[i * W + j] = c > cap ? cap : c;
    }
  }
  scnt[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    scnt[i * W + k] = cells[i] !== FILLED ? scnt[(i + 1) * W + k]! : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      let c = 0;
      if (cells[i] !== FILLED) c += scnt[(i + 1) * W + j]!;
      const e = i + len;
      if (e <= n && canFillSpan(i, e)) {
        if (e === n) {
          if (j === k - 1) c += 1;
        } else if (cells[e] !== FILLED) {
          c += scnt[(e + 1) * W + j + 1]!;
        }
      }
      scnt[i * W + j] = c > cap ? cap : c;
    }
  }
  const fill = new Int32Array(n);
  for (let p = 0; p < n; p++) {
    let f = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = p - len + 1; s <= p; s++) {
        const e = s + len;
        if (s < 0 || e > n) continue;
        if (!canFillSpan(s, e)) continue;
        if (s > 0 && cells[s - 1] === FILLED) continue;
        if (e < n && cells[e] === FILLED) continue;
        const pre = s === 0 ? (j === 0 ? 1 : 0) : cnt[(s - 1) * W + j]!;
        const post = e === n ? (j === k - 1 ? 1 : 0) : scnt[(e + 1) * W + j + 1]!;
        f += pre * post;
        if (f > cap) { f = cap; break; }
      }
      if (f >= cap) break;
    }
    fill[p] = f;
  }
  return { total: cnt[n * W + k]!, fill };
}

/** Enumerate every placement of one line consistent with its known cells.
 *  Each placement is an Int8Array of FILLED/EMPTY for the whole line. */
function enumeratePlacements(cells: Int8Array, clue: number[], out: Int8Array[]): void {
  const n = cells.length;
  const k = clue.length;
  const cur = new Int8Array(n).fill(EMPTY);
  const rec = (pos: number, b: number): void => {
    statEnumRec++;
    if (b === k) {
      for (let t = pos; t < n; t++) if (cells[t] === FILLED) return;
      out.push(cur.slice());
      statEnumOut++;
      return;
    }
    const len = clue[b]!;
    let rest = 0;
    for (let j = b; j < k; j++) rest += clue[j]! + 1;
    rest -= 1;
    for (let s = pos; s + rest <= n; s++) {
      let ok = true;
      for (let t = pos; t < s; t++) if (cells[t] === FILLED) { ok = false; break; }
      if (!ok) break; // further s only moves past a filled cell that must stay empty
      for (let t = s; t < s + len; t++) if (cells[t] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      if (s > 0 && cells[s - 1] === FILLED) continue;
      if (s + len < n && cells[s + len] === FILLED) continue;
      for (let t = s; t < s + len; t++) cur[t] = FILLED;
      rec(s + len + 1, b + 1);
      for (let t = s; t < s + len; t++) cur[t] = EMPTY;
      if (cells[s] === FILLED) break; // block must cover this filled cell
    }
  };
  rec(0, 0);
}

class Solver {
  p: Puzzle;
  grid: Int8Array;
  nodes = 0;
  probeMs = 0;
  // Deterministic node budget for this puzzle (small vs big, by size).
  budget: number;
  // How deep full probing runs inside the search (deeper = stronger but
  // costlier per node; big puzzles keep it shallow to fail fast).
  probeDepth: number;
  line = new Int8Array(0);

  constructor(p: Puzzle) {
    this.p = p;
    this.grid = new Int8Array(p.width * p.height);
    this.line = new Int8Array(Math.max(p.width, p.height));
    const big = p.width * p.height > BIG_CELLS;
    this.budget = big ? NODE_BUDGET_BIG : NODE_BUDGET_SMALL;
    // Big puzzles skip in-search probing: a probeAll over ~4000 cells
    // costs more than the search nodes it saves, and the set's wall budget
    // (60 s for all ten) must hold on a slower sandbox too.
    this.probeDepth = big ? 0 : 3;
  }

  get(r: number, c: number): number { return this.grid[r * this.p.width + c]!; }
  set(r: number, c: number, v: number): void { this.grid[r * this.p.width + c] = v; }

  readRow(r: number): Int8Array {
    const w = this.p.width;
    for (let c = 0; c < w; c++) this.line[c] = this.grid[r * w + c]!;
    return this.line.subarray(0, w);
  }
  readCol(c: number): Int8Array {
    const { width, height } = this.p;
    for (let r = 0; r < height; r++) this.line[r] = this.grid[r * width + c]!;
    return this.line.subarray(0, height);
  }
  writeRow(r: number, vals: Int8Array): void {
    const w = this.p.width;
    for (let c = 0; c < w; c++) this.grid[r * w + c] = vals[c]!;
  }
  writeCol(c: number, vals: Int8Array): void {
    const { width, height } = this.p;
    for (let r = 0; r < height; r++) this.grid[r * width + c] = vals[r]!;
  }

  /** Propagate constraints to a fixed point, starting from the given dirty
   *  lines (null = all lines). Returns false on contradiction. maxAnalyses
   *  caps the line analyses (deterministic work bound): stopping early
   *  leaves a sound partial assignment, just less propagated. Trials pass
   *  a cap so one cascading trial cannot eat the whole budget. */
  propagate(seedRows: Uint8Array | null, seedCols: Uint8Array | null, maxAnalyses = Infinity): boolean {
    const { width, height, rows, cols } = this.p;
    let analyses = 0;
    const queue: number[] = [];
    const inQueue = new Uint8Array(height + width);
    const push = (id: number): void => {
      if (!inQueue[id]) { queue.push(id); inQueue[id] = 1; }
    };
    if (seedRows === null || seedCols === null) {
      for (let r = 0; r < height; r++) push(r);
      for (let c = 0; c < width; c++) push(height + c);
    } else {
      for (let r = 0; r < height; r++) if (seedRows[r]) push(r);
      for (let c = 0; c < width; c++) if (seedCols[c]) push(height + c);
    }
    let head = 0;
    while (head < queue.length) {
      if (analyses >= maxAnalyses) break; // work cap: sound partial state
      const id = queue[head++]!;
      inQueue[id] = 0;
      analyses++;
      let cells: Int8Array;
      let clue: number[];
      let isRow: boolean;
      let idx: number;
      if (id < height) { isRow = true; idx = id; cells = this.readRow(id); clue = rows[id]!; }
      else { isRow = false; idx = id - height; cells = this.readCol(idx); clue = cols[idx]!; }
      const res = analyseLine(cells, clue);
      if (res === null) return false;
      for (const [pos, v] of res.forced) {
        if (cells[pos] !== UNKNOWN) continue;
        if (isRow) {
          this.set(idx, pos, v);
          push(height + pos);
        } else {
          this.set(pos, idx, v);
          push(pos);
        }
      }
    }
    return true;
  }

  isSolved(): boolean {
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) return false;
    return true;
  }

  /** Pick the undecided line with the fewest consistent placements.
   *  Returns null when every line is decided, count 0 on contradiction. */
  pickLine(): { isRow: boolean; idx: number; count: number } | null {
    const { width, height, rows, cols } = this.p;
    let best: { isRow: boolean; idx: number; count: number } | null = null;
    for (let r = 0; r < height; r++) {
      const cells = this.readRow(r);
      let unknown = false;
      for (let c = 0; c < width; c++) if (cells[c] === UNKNOWN) { unknown = true; break; }
      if (!unknown) continue;
      const count = countPlacements(cells, rows[r]!);
      if (count === 0) return { isRow: true, idx: r, count: 0 };
      if (best === null || count < best.count) best = { isRow: true, idx: r, count };
      if (best.count <= 2) return best;
    }
    for (let c = 0; c < width; c++) {
      const cells = this.readCol(c);
      let unknown = false;
      for (let r = 0; r < height; r++) if (cells[r] === UNKNOWN) { unknown = true; break; }
      if (!unknown) continue;
      const count = countPlacements(cells, cols[c]!);
      if (count === 0) return { isRow: false, idx: c, count: 0 };
      if (best === null || count < best.count) best = { isRow: false, idx: c, count };
      if (best.count <= 2) return best;
    }
    return best;
  }

  /** Probe a list of [r, c] positions: try both values with propagation.
   *  A contradiction forces the other value. Also records the best cell to
   *  branch on (largest minimum propagation over its two trials) and which
   *  value to try first there. Deterministic order: the list's own order. */
  probePositions(positions: Array<[number, number]>, limit: number): {
    forced: Array<[number, number, number]>;
    best: [number, number] | null;
    bestFirst: number;
  } {
    const forced: Array<[number, number, number]> = [];
    let best: [number, number] | null = null;
    let bestScore = -1;
    let bestFirst = FILLED;
    const tried = Math.min(limit, positions.length);
    for (let t = 0; t < tried; t++) {
      const [r, c] = positions[t]!;
      if (this.get(r, c) !== UNKNOWN) continue;
      let forcedVal = -1;
      const forcedBy: Record<number, number> = {};
      for (const v of [FILLED, EMPTY]) {
        const trial = new Solver(this.p);
        trial.grid = this.grid.slice();
        trial.set(r, c, v);
        const tr = new Uint8Array(this.p.height);
        const tc = new Uint8Array(this.p.width);
        tr[r] = 1;
        tc[c] = 1;
        if (!trial.propagate(tr, tc, TRIAL_ANALYSES)) { forcedVal = v === FILLED ? EMPTY : FILLED; break; }
        let gained = 0;
        for (let i = 0; i < this.grid.length; i++) {
          if (this.grid[i] === UNKNOWN && trial.grid[i] !== UNKNOWN) gained++;
        }
        forcedBy[v] = gained;
      }
      if (forcedVal >= 0) { forced.push([r, c, forcedVal]); continue; }
      const score = Math.min(forcedBy[FILLED] ?? 0, forcedBy[EMPTY] ?? 0);
      if (score > bestScore) {
        bestScore = score;
        best = [r, c];
        bestFirst = (forcedBy[FILLED] ?? 0) >= (forcedBy[EMPTY] ?? 0) ? FILLED : EMPTY;
      }
    }
    return { forced, best, bestFirst };
  }

  /** Apply forced cells to this grid and arm the loop to propagate from
   *  their crossing lines. Returns the seed arrays. */
  applyForced(forcedCells: Array<[number, number, number]>): { sr: Uint8Array; sc: Uint8Array } {
    const fr = new Uint8Array(this.p.height);
    const fc = new Uint8Array(this.p.width);
    for (const [r, c, v] of forcedCells) {
      if (this.grid[r * this.p.width + c] === UNKNOWN) {
        this.set(r, c, v);
        fr[r] = 1;
        fc[c] = 1;
      }
    }
    return { sr: fr, sc: fc };
  }

  /** Lookahead on one line: try every placement, propagate each trial, and
   *  keep the grids that survive. Returns null when every placement fails. */
  lookahead(pick: { isRow: boolean; idx: number; count: number }, placements: Int8Array[]): Int8Array[] | null {
    const survivors: Int8Array[] = [];
    for (const pl of placements) {
      const child = new Solver(this.p);
      child.grid = this.grid.slice();
      child.nodes = this.nodes;
      if (pick.isRow) child.writeRow(pick.idx, pl); else child.writeCol(pick.idx, pl);
      const sr = new Uint8Array(this.p.height);
      const sc = new Uint8Array(this.p.width);
      if (pick.isRow) { for (let c = 0; c < this.p.width; c++) sc[c] = 1; }
      else { for (let r = 0; r < this.p.height; r++) sr[r] = 1; }
      if (child.propagate(sr, sc, TRIAL_ANALYSES)) survivors.push(child.grid);
      this.nodes = child.nodes;
      // A trial budget is shared across the whole puzzle: stop the
      // lookahead once this puzzle's node budget is spent.
      if (this.nodes > this.budget) return null;
    }
    return survivors.length > 0 ? survivors : null;
  }

  /** Depth-first search with propagation and placement lookahead.
   *  Returns a solved grid or null. seedRows/seedCols are the lines to
   *  propagate from (null = all). At shallow depth, one full probing round
   *  runs per call: it prunes whole subtrees before they are branched on. */
  search(seedRows: Uint8Array | null, seedCols: Uint8Array | null, depth = 0): Int8Array | null {
    let needPropagate = true;
    let sr = seedRows;
    let sc = seedCols;
    let probedThisCall = false;
    for (;;) {
      if (needPropagate) {
        if (!this.propagate(sr, sc)) return null;
        needPropagate = false;
      }
      if (this.isSolved()) return this.grid.slice();
      if (depth >= 1 && depth <= this.probeDepth && !probedThisCall) {
        probedThisCall = true;
        if (this.probeAll() > 0) {
          needPropagate = true;
          sr = null;
          sc = null;
          continue;
        }
      }
      // One counted step per loop turn: branching, lookahead and probing
      // all share this puzzle's deterministic node budget.
      if (++this.nodes > this.budget) return null;
      const pick = this.pickLine();
      if (pick === null) return this.isSolved() ? this.grid.slice() : null;
      if (pick.count === 0) return null;
      statPickBuckets[pick.count <= 2 ? 0 : pick.count <= 4 ? 1 : pick.count <= 8 ? 2 : pick.count <= 16 ? 3 : pick.count <= 32 ? 4 : 5]++;
      const cells = pick.isRow ? this.readRow(pick.idx).slice() : this.readCol(pick.idx).slice();
      const clue = pick.isRow ? this.p.rows[pick.idx]! : this.p.cols[pick.idx]!;
      if (pick.count <= LOOKAHEAD_MAX) {
        statLook++;
        // Try every placement with propagation; the cells all survivors
        // agree on are globally forced.
        const placements: Int8Array[] = [];
        enumeratePlacements(cells, clue, placements);
        const survivors = this.lookahead(pick, placements);
        if (survivors === null) return null;
        if (survivors.length === 1) {
          statLookSingle++;
          // Only one placement survives: adopt its fully propagated grid.
          this.grid = survivors[0]!;
          needPropagate = false;
          sr = null;
          sc = null;
          continue;
        }
        // Intersection of the survivors: cells decided the same everywhere.
        const first = survivors[0]!;
        let forcedAny = false;
        const fr = new Uint8Array(this.p.height);
        const fc = new Uint8Array(this.p.width);
        for (let i = 0; i < this.grid.length; i++) {
          if (this.grid[i] !== UNKNOWN) continue;
          const v = first[i]!;
          if (v === UNKNOWN) continue;
          let same = true;
          for (let s = 1; s < survivors.length; s++) {
            if (survivors[s]![i] !== v) { same = false; break; }
          }
          if (same) {
            this.grid[i] = v;
            forcedAny = true;
            statLookForced++;
            const r = (i / this.p.width) | 0;
            const c = i % this.p.width;
            fr[r] = 1;
            fc[c] = 1;
          }
        }
        if (forcedAny) {
          needPropagate = true;
          sr = fr;
          sc = fc;
          continue;
        }
        // No new forced cell from the intersection: probe the cells the
        // survivors disagree on. A contradiction there forces a value the
        // placement trials could not see.
        const seen = new Set<number>();
        const diffCells: Array<[number, number]> = [];
        const pushDiff = (r: number, c: number): void => {
          const i = r * this.p.width + c;
          if (!seen.has(i)) { seen.add(i); diffCells.push([r, c]); }
        };
        if (pick.isRow) {
          for (let c = 0; c < this.p.width; c++) {
            if (this.grid[pick.idx * this.p.width + c] === UNKNOWN) pushDiff(pick.idx, c);
          }
        } else {
          for (let r = 0; r < this.p.height; r++) {
            if (this.grid[r * this.p.width + pick.idx] === UNKNOWN) pushDiff(r, pick.idx);
          }
        }
        for (let i = 0; i < this.grid.length; i++) {
          if (this.grid[i] !== UNKNOWN) continue;
          const v = first[i]!;
          let differs = false;
          for (let s = 1; s < survivors.length; s++) {
            if (survivors[s]![i] !== v) { differs = true; break; }
          }
          if (differs) pushDiff((i / this.p.width) | 0, i % this.p.width);
        }
        const probed = this.probePositions(diffCells, PROBE_LIMIT);
        if (probed.forced.length > 0) {
          const seeds = this.applyForced(probed.forced);
          needPropagate = true;
          sr = seeds.sr;
          sc = seeds.sc;
          continue;
        }
        // Still nothing forced: branch over the surviving placements,
        // most likely first by the picked line's fill-count prior. Each
        // survivor grid is already propagated to a fixed point, so the
        // child starts with no lines seeded.
        statLookBranch++;
        const { total: tot, fill: fl } = lineFillCounts(cells, clue);
        const scoreOf = (g: Int8Array): number => {
          let s = 0;
          for (let p = 0; p < cells.length; p++) {
            if (cells[p] !== UNKNOWN) continue;
            const prob = (fl[p]! / Math.max(1, tot));
            const v = pick.isRow ? g[pick.idx * this.p.width + p]! : g[p * this.p.width + pick.idx]!;
            s += v === FILLED ? Math.log(Math.max(1e-9, prob)) : Math.log(Math.max(1e-9, 1 - prob));
          }
          return s;
        };
        const ordered = survivors
          .map((g, i) => ({ g, i, s: scoreOf(g) }))
          .sort((a, b) => (b.s !== a.s ? b.s - a.s : a.i - b.i));
        for (const { g } of ordered) {
          const child = new Solver(this.p);
          child.grid = g.slice();
          child.nodes = this.nodes;
          const solved = child.search(new Uint8Array(this.p.height), new Uint8Array(this.p.width), depth + 1);
          this.nodes = child.nodes;
          if (solved !== null) return solved;
          // Stop branching over survivors once the budget is spent.
          if (this.nodes > this.budget) return null;
        }
        return null;
      }
      // Many placements left: probe the picked line's unknown cells. Trying
      // one value with propagation and hitting a contradiction forces the
      // other value; when nothing is forced, branch on the cell whose two
      // trials propagate the most (the most balanced cell by fill count).
      const { total, fill } = lineFillCounts(cells, clue);
      const unknownPos: number[] = [];
      for (let i = 0; i < cells.length; i++) if (cells[i] === UNKNOWN) unknownPos.push(i);
      // Most balanced cells first: |2*fill - total| ascending, index order
      // breaks ties, so the order is deterministic.
      unknownPos.sort((a, b) => {
        const da = Math.abs(2 * fill[a]! - total);
        const db = Math.abs(2 * fill[b]! - total);
        return da !== db ? da - db : a - b;
      });
      const positions: Array<[number, number]> = unknownPos.map((pos) =>
        pick.isRow ? [pick.idx, pos] : [pos, pick.idx],
      );
      const probed = this.probePositions(positions, PROBE_LIMIT);
      if (probed.forced.length > 0) {
        const seeds = this.applyForced(probed.forced);
        needPropagate = true;
        sr = seeds.sr;
        sc = seeds.sc;
        continue;
      }
      // Nothing forced by probing: branch on the most balanced unknown cell
      // (unknownPos is sorted most-balanced first), trying the majority
      // value first: with many solutions, the likeliest value finds one
      // fastest, while probing above already did the fail-first work.
      const bestCell = positions[0] ?? null;
      if (bestCell === null) return null;
      const [br, bc] = bestCell;
      const pos0 = pick.isRow ? bc : br;
      const order = fill[pos0]! * 2 >= total ? [FILLED, EMPTY] : [EMPTY, FILLED];
      for (const v of order) {
        const child = new Solver(this.p);
        child.grid = this.grid.slice();
        child.nodes = this.nodes;
        child.set(br, bc, v);
        const cr = new Uint8Array(this.p.height);
        const cc = new Uint8Array(this.p.width);
        cr[br] = 1;
        cc[bc] = 1;
        const solved = child.search(cr, cc, depth + 1);
        this.nodes = child.nodes;
        if (solved !== null) return solved;
        // Stop the cell branch once the budget is spent.
        if (this.nodes > this.budget) return null;
      }
      return null;
    }
  }

  /** One probing round over every unknown cell: try both values with
   *  propagation; a contradiction forces the other value. Applies every
   *  forced cell it finds and returns how many it forced. */
  probeAll(): number {
    const { width, height } = this.p;
    let forcedCount = 0;
    for (let r = 0; r < height; r++) {
      for (let c = 0; c < width; c++) {
        if (this.get(r, c) !== UNKNOWN) continue;
        for (const v of [FILLED, EMPTY]) {
          const trial = new Solver(this.p);
          trial.grid = this.grid.slice();
          trial.set(r, c, v);
          const tr = new Uint8Array(height);
          const tc = new Uint8Array(width);
          tr[r] = 1;
          tc[c] = 1;
          if (!trial.propagate(tr, tc, TRIAL_ANALYSES)) {
            this.set(r, c, v === FILLED ? EMPTY : FILLED);
            forcedCount++;
            break;
          }
        }
      }
    }
    return forcedCount;
  }

  solve(): Int8Array {
    // Root probing rounds: cheap, strong inference that often collapses
    // the puzzle before any branching. Deterministic round cap.
    const tProbe0 = Date.now();
    for (let round = 0; round < 4; round++) {
      if (!this.propagate(null, null)) break;
      if (this.isSolved()) return this.grid.slice();
      if (this.probeAll() === 0) break;
    }
    if (DEBUG) this.probeMs = Date.now() - tProbe0;
    const solved = this.search(null, null);
    return solved ?? this.grid;
  }
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let r = 0; r < p.height; r++) {
    let line = '';
    for (let c = 0; c < p.width; c++) line += grid[r * p.width + c] === FILLED ? '#' : '.';
    out.push(line);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle);
  const t0 = Date.now();
  const grid = solver.solve();
  if (DEBUG) {
    const unknown = grid.reduce((a, v) => a + (v === UNKNOWN ? 1 : 0), 0);
    process.stderr.write(`${id}: ${puzzle.width}x${puzzle.height} nodes=${solver.nodes} unknown=${unknown} ms=${Date.now() - t0} probeMs=${solver.probeMs} analyse=${statAnalyse} count=${statCount} enumRec=${statEnumRec} enumOut=${statEnumOut} look=${statLook} lookSingle=${statLookSingle} lookForced=${statLookForced} lookBranch=${statLookBranch} pickBuckets<=2,4,8,16,32,>32=[${[...statPickBuckets].join(',')}]\n`);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
