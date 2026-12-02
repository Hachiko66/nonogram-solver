// SPDX-License-Identifier: MIT
// Nonogram solver — original implementation written for the make.fun
// nonogram-solver-01 bounty.
//
// Approach:
//   1. Exact line solving: for every row/column, a forward/backward dynamic
//      program over the clue blocks computes which cells can be filled and
//      which can be empty in some completion consistent with the cells
//      already known. Cells forced one way are set; a line with no valid
//      completion is a contradiction.
//   2. Constraint propagation: solved lines dirty their perpendicular lines;
//      a work queue drives the whole grid to a fixed point.
//   3. Probing: every unknown cell is tried both ways on a copy; a value
//      that contradicts is ruled out, and cells both trials agree on are
//      kept. Probing runs at the root (and, for small puzzles, shallow
//      nodes) within a counted budget.
//   4. Depth-first search: branch on the line with the fewest valid block
//      placements, trying placements in majority-agreement order. Each
//      placement is propagated once and the surviving copies ARE the
//      children, so trial work is never repeated; a line with a single
//      surviving placement is forced without branching. Falls back to
//      single-cell branching when every line has too many placements.
//
// Determinism: the search is budgeted purely by counted work (search nodes
// and probing trials), never by the wall clock, and every ordering is fixed,
// so two executions of the program write byte-identical outputs.
//
// Grid cells: 0 = unknown, 1 = filled, 2 = empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const DEBUG = process.env.NONO_DEBUG === '1';

type Clue = number[];

export interface Puzzle {
  W: number;
  H: number;
  rows: Clue[];
  cols: Clue[];
}

export function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): Clue => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    W: W!,
    H: H!,
    rows: lines.slice(1, 1 + H!).map(clue),
    cols: lines.slice(1 + H!, 1 + H! + W!).map(clue),
  };
}

/** The blocks a fully known line holds, in order. */
function lineClueOf(line: Int8Array, L: number): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < L; i++) {
    if (line[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: number[], b: Clue): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

/**
 * Exact line solver with reusable scratch buffers. solve(line, L, clue, out)
 * writes the forced value of every cell into `out` (UNKNOWN when a cell can
 * go either way) and returns false when no completion of the line fits.
 */
class LineWork {
  private fwd: Uint8Array;
  private bwd: Uint8Array;
  private preE: Int32Array;
  private preF: Int32Array;
  private canE: Uint8Array;
  private fillDiff: Int32Array;

  constructor(maxL: number, maxK: number) {
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 2));
    this.preE = new Int32Array(maxL + 1);
    this.preF = new Int32Array(maxL + 1);
    this.canE = new Uint8Array(maxL);
    this.fillDiff = new Int32Array(maxL + 1);
  }

  solve(line: Int8Array, L: number, clue: Clue, out: Int8Array): boolean {
    const k = clue.length;
    const { fwd, bwd, preE, preF, canE, fillDiff } = this;
    const W1 = L + 1;
    const W2 = L + 2;
    preE[0] = 0;
    preF[0] = 0;
    for (let i = 0; i < L; i++) {
      preE[i + 1] = preE[i]! + (line[i] === EMPTY ? 1 : 0);
      preF[i + 1] = preF[i]! + (line[i] === FILLED ? 1 : 0);
    }

    // fwd[j][i]: the first j blocks fit inside cells [0, i).
    // (The scratch buffers are reused across calls, so every cell the loops
    // below do not write must be zeroed explicitly: fwd[j][0] is 0 for j>=1,
    // and bwd[j][L] is 0 for j<k.)
    for (let i = 0; i <= L; i++) fwd[i] = preF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) {
          ok = 1; // cell i-1 stays empty, first j blocks already placed
        } else {
          const s = i - len; // block j-1 ends exactly at i
          if (s >= 0 && preE[i]! - preE[s]! === 0) {
            if (j === 1) ok = fwd[s] === 1 ? 1 : 0;
            else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) ok = 1;
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;

    // bwd[j][i]: blocks j..k-1 fit inside cells [i, L).
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = preF[L]! - preF[i]! === 0 ? 1 : 0;
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[base + i + 1] === 1) {
          ok = 1; // cell i stays empty, blocks j.. placed after it
        } else {
          const e = i + len; // block j starts exactly at i
          if (e <= L && preE[e]! - preE[i]! === 0) {
            if (j === k - 1) ok = bwd[k * W2 + e] === 1 ? 1 : 0;
            else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) ok = 1;
          }
        }
        bwd[base + i] = ok;
      }
    }

    // A cell can be empty when some split of the blocks fits around it.
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) {
        canE[c] = 0;
        continue;
      }
      let e = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          e = 1;
          break;
        }
      }
      canE[c] = e;
    }

    // A cell can be filled when some block covers it in a valid placement.
    // Sweep a difference array over all valid block placements.
    fillDiff.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      const fbase = j * W1;
      const bbase = (j + 1) * W2;
      for (let s = 0; s + len <= L; s++) {
        if (preE[s + len]! - preE[s]! !== 0) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[fbase + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[bbase + e + 1] === 1;
        if (!right) continue;
        fillDiff[s]!++;
        fillDiff[e]!--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillDiff[c]!;
      const f = run > 0;
      const e = canE[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }
}

const SOLVED = 1;
const STUCK = 0;
const CONTRADICTION = -1;
const BUDGET = 2;

export interface SolverOptions {
  /** Full probing runs at nodes of depth <= probeDepth; -1 means every node, <= -2 means never. */
  probeDepth: number;
  /** Max placements a line may have to be a branch candidate. */
  placementCap: number;
  maxNodes: number;
  maxTrials: number;
  /** Max line solves; exceeding it aborts the search (BUDGET status). */
  maxLineSolves: number;
}

/** Per-puzzle solver: propagation, probing and DFS over one grid. */
export class Solver {
  private p: Puzzle;
  private W: number;
  private H: number;
  private lw: LineWork;
  private rowBuf: Int8Array;
  private rowOut: Int8Array;
  private colBuf: Int8Array;
  private colOut: Int8Array;
  private rDirty: Uint8Array;
  private cDirty: Uint8Array;
  private queue: Int32Array;
  private enumPreE: Int32Array;
  private enumPreF: Int32Array;
  private opts: SolverOptions;
  lineSolves = 0;
  nodes = 0;
  trials = 0;
  budgetOut = false;

  constructor(p: Puzzle, opts: Partial<SolverOptions> = {}) {
    this.p = p;
    this.W = p.W;
    this.H = p.H;
    const maxL = Math.max(p.W, p.H);
    let maxK = 0;
    for (const c of [...p.rows, ...p.cols]) if (c.length > maxK) maxK = c.length;
    this.lw = new LineWork(maxL, maxK);
    this.rowBuf = new Int8Array(p.W);
    this.rowOut = new Int8Array(p.W);
    this.colBuf = new Int8Array(p.H);
    this.colOut = new Int8Array(p.H);
    this.rDirty = new Uint8Array(p.H);
    this.cDirty = new Uint8Array(p.W);
    this.queue = new Int32Array(p.W + p.H);
    this.enumPreE = new Int32Array(maxL + 1);
    this.enumPreF = new Int32Array(maxL + 1);
    const cells = p.W * p.H;
    this.opts = {
      probeDepth: opts.probeDepth ?? 0,
      placementCap: opts.placementCap ?? 64,
      maxNodes: opts.maxNodes ?? 3000 + 2 * cells,
      maxTrials: opts.maxTrials ?? 100000 + 100 * cells,
      maxLineSolves: opts.maxLineSolves ?? 2000000,
    };
  }

  /**
   * Propagate `grid` to a fixed point. seedRows/seedCols name the lines to
   * start from (null = all of them). A line whose cells were just set from
   * outside MUST have its perpendicular lines seeded too: its own solve
   * sees no change in them, so it would never dirty them, and the columns
   * (or rows) that just received their final cells would never be checked.
   */
  propagate(grid: Int8Array, seedRows: number[] | null = null, seedCols: number[] | null = null): number {
    const { W, H, p } = this;
    this.rDirty.fill(0);
    this.cDirty.fill(0);
    let qLen = 0;
    const pushRow = (y: number): void => {
      if (!this.rDirty[y]) {
        this.rDirty[y] = 1;
        this.queue[qLen++] = y;
      }
    };
    const pushCol = (x: number): void => {
      if (!this.cDirty[x]) {
        this.cDirty[x] = 1;
        this.queue[qLen++] = H + x;
      }
    };
    if (seedRows === null) {
      for (let y = 0; y < H; y++) pushRow(y);
    } else {
      for (const y of seedRows) pushRow(y);
    }
    if (seedCols === null) {
      for (let x = 0; x < W; x++) pushCol(x);
    } else {
      for (const x of seedCols) pushCol(x);
    }
    while (qLen > 0) {
      const id = this.queue[--qLen]!;
      if (id < H) {
        const y = id;
        this.rDirty[y] = 0;
        const base = y * W;
        let unk = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[base + x]!;
          if (this.rowBuf[x] === UNKNOWN) unk++;
        }
        if (unk === 0) {
          if (!sameClue(lineClueOf(this.rowBuf, W), p.rows[y]!)) return CONTRADICTION;
          continue;
        }
        if (this.lineSolves >= this.opts.maxLineSolves) return BUDGET;
        this.lineSolves++;
        if (!this.lw.solve(this.rowBuf, W, p.rows[y]!, this.rowOut)) return CONTRADICTION;
        for (let x = 0; x < W; x++) {
          const v = this.rowOut[x]!;
          if (v !== this.rowBuf[x]) {
            grid[base + x] = v;
            pushCol(x);
          }
        }
      } else {
        const x = id - H;
        this.cDirty[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x]!;
          if (this.colBuf[y] === UNKNOWN) unk++;
        }
        if (unk === 0) {
          if (!sameClue(lineClueOf(this.colBuf, H), p.cols[x]!)) return CONTRADICTION;
          continue;
        }
        if (this.lineSolves >= this.opts.maxLineSolves) return BUDGET;
        this.lineSolves++;
        if (!this.lw.solve(this.colBuf, H, p.cols[x]!, this.colOut)) return CONTRADICTION;
        for (let y = 0; y < H; y++) {
          const v = this.colOut[y]!;
          if (v !== this.colBuf[y]) {
            grid[y * W + x] = v;
            pushRow(y);
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return STUCK;
    return SOLVED;
  }

  /** One trial: set cell `c` to `v` on a copy and propagate. */
  private trial(grid: Int8Array, c: number, v: number): { status: number; grid: Int8Array } {
    const g = grid.slice();
    g[c] = v;
    const y = (c / this.W) | 0;
    const x = c % this.W;
    const status = this.propagate(g, [y], [x]);
    this.trials++;
    return { status, grid: g };
  }

  /**
   * Probing: try every unknown cell both ways. A value that contradicts is
   * ruled out (the surviving trial's whole propagated grid is adopted);
   * cells both trials agree on are kept. Passes repeat while one moves
   * something. The grid must already be propagated to a fixed point.
   */
  probe(grid: Int8Array): number {
    const N = grid.length;
    for (let moved = true; moved; ) {
      moved = false;
      for (let c = 0; c < N; c++) {
        if (grid[c] !== UNKNOWN) continue;
        if (this.trials >= this.opts.maxTrials) return STUCK;
        const a = this.trial(grid, c, FILLED);
        if (a.status === BUDGET) return BUDGET;
        if (a.status === SOLVED) {
          grid.set(a.grid);
          return SOLVED;
        }
        const b = this.trial(grid, c, EMPTY);
        if (b.status === BUDGET) return BUDGET;
        if (b.status === SOLVED) {
          grid.set(b.grid);
          return SOLVED;
        }
        if (a.status === CONTRADICTION && b.status === CONTRADICTION) return CONTRADICTION;
        if (a.status === CONTRADICTION) {
          grid.set(b.grid);
          moved = true;
        } else if (b.status === CONTRADICTION) {
          grid.set(a.grid);
          moved = true;
        } else {
          let changed = false;
          for (let i = 0; i < N; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i]!;
              changed = true;
            }
          }
          if (changed) {
            const st = this.propagate(grid);
            if (st !== STUCK) return st;
            moved = true;
          }
        }
      }
    }
    return STUCK;
  }

  /**
   * Enumerate the valid completions of one line (as full Int8Array lines of
   * FILLED/EMPTY), up to `cap`. Returns null when there are more than cap.
   */
  enumPlacements(line: Int8Array, L: number, clue: Clue, cap: number): Int8Array[] | null {
    const k = clue.length;
    const { enumPreE, enumPreF } = this;
    enumPreE[0] = 0;
    enumPreF[0] = 0;
    for (let i = 0; i < L; i++) {
      enumPreE[i + 1] = enumPreE[i]! + (line[i] === EMPTY ? 1 : 0);
      enumPreF[i + 1] = enumPreF[i]! + (line[i] === FILLED ? 1 : 0);
    }
    const suffixLen = new Int32Array(k + 1);
    for (let j = k - 1; j >= 0; j--) suffixLen[j] = suffixLen[j + 1]! + clue[j]! + (j + 1 < k ? 1 : 0);
    const out: Int8Array[] = [];
    const cur = new Int8Array(L).fill(EMPTY);
    let over = false;
    const place = (j: number, pos: number): void => {
      if (over) return;
      if (j === k) {
        // No filled cell may remain uncovered past the last block. (pos can
        // run past L when the last block ends at the line's end.)
        if (pos >= L || enumPreF[L]! - enumPreF[pos]! === 0) {
          out.push(cur.slice());
          if (out.length > cap) over = true;
        }
        return;
      }
      const len = clue[j]!;
      const last = L - suffixLen[j]!;
      for (let s = pos; s <= last; s++) {
        if (enumPreF[s]! - enumPreF[pos]! !== 0) break; // a filled cell before s can never be covered
        if (enumPreE[s + len]! - enumPreE[s]! !== 0) continue;
        for (let i = s; i < s + len; i++) cur[i] = FILLED;
        place(j + 1, s + len + 1);
        for (let i = s; i < s + len; i++) cur[i] = EMPTY;
        if (over) return;
      }
    };
    place(0, 0);
    return over ? null : out;
  }

  /** Lines ordered by unknown count (fewest first), as branch candidates. */
  private candidateLines(grid: Int8Array): { isRow: boolean; idx: number; unknowns: number }[] {
    const { W, H } = this;
    const out: { isRow: boolean; idx: number; unknowns: number }[] = [];
    for (let y = 0; y < H; y++) {
      let n = 0;
      const base = y * W;
      for (let x = 0; x < W; x++) if (grid[base + x] === UNKNOWN) n++;
      if (n > 0) out.push({ isRow: true, idx: y, unknowns: n });
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) out.push({ isRow: false, idx: x, unknowns: n });
    }
    out.sort((a, b) => a.unknowns - b.unknowns || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
    return out;
  }

  private readLine(grid: Int8Array, isRow: boolean, idx: number): Int8Array {
    const { W, H } = this;
    const line = new Int8Array(isRow ? W : H);
    if (isRow) {
      const base = idx * W;
      for (let x = 0; x < W; x++) line[x] = grid[base + x]!;
    } else {
      for (let y = 0; y < H; y++) line[y] = grid[y * W + idx]!;
    }
    return line;
  }

  /** Apply a placement to a line, returning the perpendicular indices whose cells changed. */
  private applyPlacement(g: Int8Array, isRow: boolean, idx: number, pl: Int8Array): number[] {
    const { W, H } = this;
    const changed: number[] = [];
    if (isRow) {
      const base = idx * W;
      for (let x = 0; x < W; x++) {
        if (g[base + x] === UNKNOWN) {
          g[base + x] = pl[x]!;
          changed.push(x);
        }
      }
    } else {
      for (let y = 0; y < H; y++) {
        if (g[y * W + idx] === UNKNOWN) {
          g[y * W + idx] = pl[y]!;
          changed.push(y);
        }
      }
    }
    return changed;
  }

  private dfs(grid: Int8Array, depth: number, prePropagated = false): Int8Array | null {
    if (++this.nodes > this.opts.maxNodes) {
      this.budgetOut = true;
      return null;
    }
    let st: number;
    if (prePropagated) {
      // The grid is already at a fixed point (a trial's propagated copy):
      // just check whether anything is still unknown.
      st = SOLVED;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN) {
          st = STUCK;
          break;
        }
      }
    } else {
      st = this.propagate(grid);
    }
    if (st === BUDGET) {
      this.budgetOut = true;
      return null;
    }
    if (st === CONTRADICTION) return null;
    if (st === SOLVED) return grid;
    const pd = this.opts.probeDepth;
    if (pd >= -1 && (pd < 0 || depth <= pd)) {
      const ps = this.probe(grid);
      if (ps === BUDGET) {
        this.budgetOut = true;
        return null;
      }
      if (ps === CONTRADICTION) return null;
      if (ps === SOLVED) return grid;
    }
    const { W, H } = this;
    // Branch on the line with the fewest valid block placements. Every
    // placement is tried on a copy (seeded propagation); the surviving
    // copies ARE the children, so no trial work is ever repeated.
    const cands = this.candidateLines(grid);
    let best: { isRow: boolean; idx: number; placements: Int8Array[] } | null = null;
    for (const cand of cands.slice(0, 6)) {
      const line = this.readLine(grid, cand.isRow, cand.idx);
      const clue = cand.isRow ? this.p.rows[cand.idx]! : this.p.cols[cand.idx]!;
      const placements = this.enumPlacements(line, line.length, clue, this.opts.placementCap);
      if (placements === null || placements.length === 0) continue;
      if (best === null || placements.length < best.placements.length) {
        best = { isRow: cand.isRow, idx: cand.idx, placements };
        if (placements.length <= 1) break;
      }
    }
    if (best !== null) {
      const ordered = orderPlacements(best.placements);
      // Depth-first over the placements in order: propagate one placement
      // and recurse into it at once, instead of propagating every
      // placement first and only then recursing. When the ordering is
      // right (the usual case on a narrowed line) this dives straight to
      // the solution instead of paying a full propagate for every other
      // placement at this node first; when the node fails, the total work
      // is the same as before.
      for (const pl of ordered) {
        const g = grid.slice();
        // Seed the branch line AND the perpendicular lines of the cells the
        // placement just set, so those lines are solved and verified.
        const changed = this.applyPlacement(g, best.isRow, best.idx, pl);
        const s = best.isRow
          ? this.propagate(g, [best.idx], changed)
          : this.propagate(g, changed, [best.idx]);
        if (s === BUDGET) {
          this.budgetOut = true;
          return null;
        }
        if (s === SOLVED) return g;
        if (s === CONTRADICTION) continue;
        const r = this.dfs(g, depth + 1, true);
        if (r !== null) return r;
        if (this.budgetOut) return null;
      }
      return null;
    }
    // Fallback: branch on the first unknown cell of the line with the
    // fewest unknowns, FILLED first.
    const first = cands[0]!;
    let cell = -1;
    if (first.isRow) {
      const base = first.idx * W;
      for (let x = 0; x < W; x++) if (grid[base + x] === UNKNOWN) { cell = base + x; break; }
    } else {
      for (let y = 0; y < H; y++) if (grid[y * W + first.idx] === UNKNOWN) { cell = y * W + first.idx; break; }
    }
    const y = (cell / W) | 0;
    const x = cell % W;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const s = this.propagate(g, [y], [x]);
      if (s === BUDGET) {
        this.budgetOut = true;
        return null;
      }
      if (s === SOLVED) return g;
      if (s === CONTRADICTION) continue;
      const r = this.dfs(g, depth + 1, true);
      if (r !== null) return r;
      if (this.budgetOut) return null;
    }
    return null;
  }

  solve(): { grid: Int8Array; solved: boolean } {
    const grid = new Int8Array(this.W * this.H);
    const r = this.dfs(grid, 0);
    if (r !== null) return { grid: r, solved: true };
    // Unsolved: return the line-solved partial grid (unknowns as empty).
    const g = new Int8Array(this.W * this.H);
    this.propagate(g);
    for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) g[i] = EMPTY;
    return { grid: g, solved: false };
  }
}

/**
 * Order placements by agreement with the per-cell majority across all of
 * them (most agreement first): the majority placement is the likeliest to
 * belong to a solution. Deterministic; ties keep generation order.
 */
function orderPlacements(placements: Int8Array[]): Int8Array[] {
  const L = placements[0]!.length;
  const fillCount = new Int32Array(L);
  for (const pl of placements) for (let i = 0; i < L; i++) if (pl[i] === FILLED) fillCount[i]!++;
  const scored = placements.map((pl, i) => {
    let score = 0;
    for (let c = 0; c < L; c++) {
      const majorityFilled = fillCount[c]! * 2 >= placements.length;
      if ((pl[c] === FILLED) === majorityFilled) score++;
    }
    return { pl, score, i };
  });
  scored.sort((a, b) => b.score - a.score || a.i - b.i);
  return scored.map((s) => s.pl);
}

const COUNT_CAP = 1e15;

/**
 * Counting line DP: how many completions of a line exist, and the marginal
 * probability of each cell being filled over all of them (counts capped, so
 * the marginals are approximate where completions are astronomically many —
 * exactly where the line is unconstrained and any value is fine).
 */
export class LineCounter {
  private fwd: Float64Array;
  private bwd: Float64Array;
  private preE: Int32Array;
  private preF: Int32Array;

  constructor(maxL: number, maxK: number) {
    this.fwd = new Float64Array((maxK + 1) * (maxL + 1));
    this.bwd = new Float64Array((maxK + 1) * (maxL + 2));
    this.preE = new Int32Array(maxL + 1);
    this.preF = new Int32Array(maxL + 1);
  }

  /** Per-cell marginal P(filled) over all completions consistent with `line`. */
  marginals(line: Int8Array, L: number, clue: Clue): Float64Array {
    const k = clue.length;
    const { fwd, bwd, preE, preF } = this;
    const W1 = L + 1;
    const W2 = L + 2;
    preE[0] = 0;
    preF[0] = 0;
    for (let i = 0; i < L; i++) {
      preE[i + 1] = preE[i]! + (line[i] === EMPTY ? 1 : 0);
      preF[i + 1] = preF[i]! + (line[i] === FILLED ? 1 : 0);
    }
    const cap = (v: number): number => (v > COUNT_CAP ? COUNT_CAP : v);
    // fwd[j][i]: completions of the first j blocks inside [0, i).
    for (let i = 0; i <= L; i++) fwd[i] = preF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      fwd[base] = 0;
      for (let i = 1; i <= L; i++) {
        let v = line[i - 1] !== FILLED ? fwd[base + i - 1]! : 0;
        const s = i - len;
        if (s >= 0 && preE[i]! - preE[s]! === 0) {
          const left = j === 1 ? fwd[s]! : s >= 1 && line[s - 1] !== FILLED ? fwd[prev + s - 1]! : 0;
          v += left;
        }
        fwd[base + i] = cap(v);
      }
    }
    const total = fwd[k * W1 + L]!;
    // bwd[j][i]: completions of blocks j..k-1 inside [i, L).
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = preF[L]! - preF[i]! === 0 ? 1 : 0;
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let v = line[i] !== FILLED ? bwd[base + i + 1]! : 0;
        const e = i + len;
        if (e <= L && preE[e]! - preE[i]! === 0) {
          const right = j === k - 1 ? bwd[k * W2 + e]! : e < L && line[e] !== FILLED ? bwd[next + e + 1]! : 0;
          v += right;
        }
        bwd[base + i] = cap(v);
      }
    }
    const out = new Float64Array(L);
    if (total === 0) {
      out.fill(0.5);
      return out;
    }
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) {
        out[c] = 1;
        continue;
      }
      if (line[c] === EMPTY) {
        out[c] = 0;
        continue;
      }
      let emptyWays = 0;
      for (let j = 0; j <= k; j++) emptyWays += fwd[j * W1 + c]! * bwd[j * W2 + c + 1]!;
      let filledWays = 0;
      for (let j = 0; j < k; j++) {
        const len = clue[j]!;
        for (let s = Math.max(0, c - len + 1); s <= c && s + len <= L; s++) {
          const e = s + len;
          if (preE[e]! - preE[s]! !== 0) continue;
          const left = j === 0 ? fwd[s]! : s >= 1 && line[s - 1] !== FILLED ? fwd[j * W1 + s - 1]! : 0;
          if (left === 0) continue;
          const right = j === k - 1 ? bwd[k * W2 + e]! : e < L && line[e] !== FILLED ? bwd[(j + 1) * W2 + e + 1]! : 0;
          filledWays += left * right;
        }
      }
      const tot = filledWays + emptyWays;
      out[c] = tot === 0 ? 0.5 : filledWays / tot;
    }
    return out;
  }
}

export interface GreedyOptions {
  maxRowNodes: number;
  maxPlacementsPerRow: number;
  maxLineSolves: number;
}

/**
 * Greedy row-by-row construction with backtracking. Rows are placed top to
 * bottom; each placement must keep every column feasible (checked by seeded
 * propagation), and placements are tried in order of agreement with the
 * columns' marginals — the fraction of each column's completions that fill
 * the cell. With many solutions available, the marginal-best placement is
 * usually right, so backtracking stays shallow. Deterministic: all budgets
 * are counted, orderings fixed, no clock or randomness.
 */
export function greedySolve(p: Puzzle, opts: Partial<GreedyOptions> = {}): { grid: Int8Array | null; rowNodes: number; budgetOut: boolean; lineSolves: number } {
  const maxRowNodes = opts.maxRowNodes ?? 5000;
  const maxPlacementsPerRow = opts.maxPlacementsPerRow ?? 200;
  const maxLineSolves = opts.maxLineSolves ?? 300000;
  // Place along the shorter side: transpose when the puzzle is taller than wide.
  const transposed = p.H > p.W;
  const q: Puzzle = transposed
    ? { W: p.H, H: p.W, rows: p.cols, cols: p.rows }
    : p;
  const W = q.W;
  const H = q.H;
  const solver = new Solver(q, { maxTrials: 10 ** 9, maxNodes: 10 ** 9, maxLineSolves });
  const maxL = Math.max(W, H);
  let maxK = 0;
  for (const c of [...q.rows, ...q.cols]) if (c.length > maxK) maxK = c.length;
  const counter = new LineCounter(maxL, maxK);
  let rowNodes = 0;
  let budgetOut = false;

  // Enumerate a row's placements in decreasing marginal-agreement order.
  // Calls cb(placement) per placement; stops when cb returns false or the
  // per-row cap is hit. Returns how many placements were tried.
  const forEachPlacement = (
    line: Int8Array,
    clue: Clue,
    filledScore: Float64Array,
    emptyScore: Float64Array,
    cb: (pl: Int8Array) => boolean,
  ): number => {
    const L = line.length;
    const k = clue.length;
    const preE = new Int32Array(L + 1);
    const preF = new Int32Array(L + 1);
    const preFill = new Float64Array(L + 1);
    const preEmpty = new Float64Array(L + 1);
    for (let i = 0; i < L; i++) {
      preE[i + 1] = preE[i]! + (line[i] === EMPTY ? 1 : 0);
      preF[i + 1] = preF[i]! + (line[i] === FILLED ? 1 : 0);
      preFill[i + 1] = preFill[i]! + filledScore[i]!;
      preEmpty[i + 1] = preEmpty[i]! + emptyScore[i]!;
    }
    const suffixLen = new Int32Array(k + 1);
    for (let j = k - 1; j >= 0; j--) suffixLen[j] = suffixLen[j + 1]! + clue[j]! + (j + 1 < k ? 1 : 0);
    const cur = new Int8Array(L).fill(EMPTY);
    let count = 0;
    let stop = false;
    const place = (j: number, pos: number): void => {
      if (stop) return;
      if (j === k) {
        if (pos < L && preF[L]! - preF[pos]! !== 0) return;
        count++;
        if (cb(cur) === false || count >= maxPlacementsPerRow) stop = true;
        return;
      }
      const len = clue[j]!;
      const last = L - suffixLen[j]!;
      // Candidate starts, best incremental weight first.
      const cands: { s: number; w: number }[] = [];
      for (let s = pos; s <= last; s++) {
        if (preF[s]! - preF[pos]! !== 0) break;
        if (preE[s + len]! - preE[s]! !== 0) continue;
        const w = preEmpty[s]! - preEmpty[pos]! + (preFill[s + len]! - preFill[s]!);
        cands.push({ s, w });
      }
      cands.sort((a, b) => b.w - a.w || a.s - b.s);
      for (const { s } of cands) {
        for (let i = s; i < s + len; i++) cur[i] = FILLED;
        place(j + 1, s + len + 1);
        for (let i = s; i < s + len; i++) cur[i] = EMPTY;
        if (stop) return;
      }
    };
    place(0, 0);
    return count;
  };

  const rec = (grid: Int8Array, y: number): Int8Array | null => {
    if (++rowNodes > maxRowNodes) {
      budgetOut = true;
      return null;
    }
    if (y === H) {
      const st = solver.propagate(grid);
      return st === SOLVED ? grid : null;
    }
    // Column marginals for this row's cells, from the columns' completions.
    const filledScore = new Float64Array(W);
    const emptyScore = new Float64Array(W);
    const colLine = new Int8Array(H);
    for (let x = 0; x < W; x++) {
      for (let yy = 0; yy < H; yy++) colLine[yy] = grid[yy * W + x]!;
      const m = counter.marginals(colLine, H, q.cols[x]!)[y]!;
      const mc = m < 0.02 ? 0.02 : m > 0.98 ? 0.98 : m;
      filledScore[x] = Math.log(mc);
      emptyScore[x] = Math.log(1 - mc);
    }
    const line = new Int8Array(W);
    const base = y * W;
    for (let x = 0; x < W; x++) line[x] = grid[base + x]!;
    let found: Int8Array | null = null;
    let tried = 0;
    let nContra = 0;
    let nStuck = 0;
    forEachPlacement(line, q.rows[y]!, filledScore, emptyScore, (pl) => {
      const g = grid.slice();
      const changedCols: number[] = [];
      for (let x = 0; x < W; x++) {
        if (g[base + x] === UNKNOWN) {
          g[base + x] = pl[x]!;
          changedCols.push(x);
        }
      }
      tried++;
      const st = solver.propagate(g, [y], changedCols);
      if (st === BUDGET) {
        budgetOut = true;
        return false;
      }
      if (st === SOLVED) {
        found = g;
        return false;
      }
      if (st === CONTRADICTION) {
        nContra++;
        return true;
      }
      nStuck++;
      const r = rec(g, y + 1);
      if (r !== null) {
        found = r;
        return false;
      }
      if (budgetOut) return false;
      return true;
    });
    if (DEBUG && y <= 1) console.error(`  greedy y=${y} tried=${tried} contra=${nContra} stuck=${nStuck} found=${found !== null}`);
    return found;
  };

  const grid = new Int8Array(W * H);
  solver.propagate(grid);
  const r = rec(grid, 0);
  if (r === null) return { grid: null, rowNodes, budgetOut, lineSolves: solver.lineSolves };
  // Transpose back when the puzzle was transposed.
  if (!transposed) return { grid: r, rowNodes, budgetOut, lineSolves: solver.lineSolves };
  const out = new Int8Array(p.W * p.H);
  for (let yy = 0; yy < p.H; yy++) {
    for (let xx = 0; xx < p.W; xx++) out[yy * p.W + xx] = r[xx * p.W + yy]!;
  }
  return { grid: out, rowNodes, budgetOut, lineSolves: solver.lineSolves };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.H; y++) {
    let s = '';
    for (let x = 0; x < p.W; x++) s += grid[y * p.W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

export function solvePuzzle(p: Puzzle, opts: Partial<SolverOptions> = {}): { grid: Int8Array; solved: boolean; solver: Solver } {
  const solver = new Solver(p, opts);
  const { grid, solved } = solver.solve();
  return { grid, solved, solver };
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(I).sort()) {
    const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const cells = p.W * p.H;
    // Diagnosis (2 Des): on 60-70 puzzles the greedy's row-0 placement
    // must be exactly right (one wrong cell contradicts via propagation)
    // yet column marginals rank the true placement beyond 200.000, so the
    // greedy burns its whole placement cap and always fails there — skip
    // it and spend the work on the DFS instead. Root probing is also
    // useless on these puzzles (it settles ~0 cells), so it stays off.
    const big = cells > 2500;
    const g = big ? { grid: null, rowNodes: 0, budgetOut: false, lineSolves: 0 } : greedySolve(p);
    let grid: Int8Array;
    let solved: boolean;
    let stats: string;
    if (g.grid !== null) {
      grid = g.grid;
      solved = true;
      stats = `greedy rowNodes=${g.rowNodes} lineSolves=${g.lineSolves}`;
    } else {
      // Fallback: probing + placement-branching DFS. Depth-first over
      // placements (recurse at once) keeps each node cheap, so the big
      // puzzles get a real search budget instead of a lottery ticket.
      const fbOpts: Partial<SolverOptions> = big
        ? { probeDepth: -2, maxNodes: 1500, maxTrials: 0, maxLineSolves: 50000 }
        : {};
      const { grid: g2, solved: s2, solver } = solvePuzzle(p, fbOpts);
      grid = g2;
      solved = s2;
      stats =
        `dfs nodes=${solver.nodes} trials=${solver.trials} ` +
        `lineSolves=${solver.lineSolves} budgetOut=${solver.budgetOut} (greedy rowNodes=${g.rowNodes} budgetOut=${g.budgetOut})`;
    }
    if (DEBUG) console.error(`${id} ${p.W}x${p.H} solved=${solved} ${stats}`);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
  }
}

const isMain = process.argv[1] !== undefined && /[/\\]main\.(ts|js)$/.test(process.argv[1]);
if (isMain) main();
