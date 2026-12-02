// Nonogram solver: exact line solving (forward/backward DP) + propagation,
// probing, and marginal-guided depth-first search. Deterministic: all budgets
// are counted in work (line solves / nodes), never in wall-clock time.
// Reads /input/<id>/puzzle.txt (or $MAKEFUN_INPUT_DIR), writes
// /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

function readPuzzle(text: string): { width: number; height: number; rows: number[][]; cols: number[][] } {
  const lines = text.trim().split('\n');
  const parts = lines[0].split(' ');
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const parse = (s: string): number[] => (s === '0' ? [] : s.split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(parse),
    cols: lines.slice(1 + height, 1 + height + width).map(parse),
  };
}

// ---- shared scratch buffers for the line DP ----
const S = {
  fwd: new Uint8Array(0),
  bwd: new Uint8Array(0),
  eP: new Int32Array(0),
  fP: new Int32Array(0),
  fwdC: new Float64Array(0),
  bwdC: new Float64Array(0),
  fillM: new Float64Array(0),
};
function ensure(n: number): void {
  if (S.fwd.length < n) {
    S.fwd = new Uint8Array(n);
    S.bwd = new Uint8Array(n);
    S.eP = new Int32Array(n);
    S.fP = new Int32Array(n);
    S.fwdC = new Float64Array(n);
    S.bwdC = new Float64Array(n);
    S.fillM = new Float64Array(n);
  }
}

// Exact line solve: writes forced cells (0 unknown, 1 filled, 2 empty) into
// out. Returns false on contradiction. line: 0 unknown, 1 filled, 2 empty.
function solveLine(line: Int8Array, L: number, clue: number[], out: Int8Array): boolean {
  const k = clue.length;
  ensure((k + 1) * (L + 2) + 2);
  const fwd = S.fwd, bwd = S.bwd, eP = S.eP, fP = S.fP;
  for (let i = 0; i < L; i++) {
    eP[i + 1] = eP[i] + (line[i] === 2 ? 1 : 0);
    fP[i + 1] = fP[i] + (line[i] === 1 ? 1 : 0);
  }
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = fP[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
    for (let i = 0; i <= L; i++) {
      let ok = 0;
      if (i > 0 && fwd[base + i - 1] && line[i - 1] !== 1) ok = 1;
      const s = i - len;
      if (!ok && s >= 0 && eP[i] - eP[s] === 0) {
        if (j === 1) ok = fwd[s] ? 1 : 0;
        else ok = s >= 1 && line[s - 1] !== 1 && fwd[prev + s - 1] ? 1 : 0;
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W1 + L]) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = fP[L] - fP[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2, next = (j + 1) * W2;
    for (let i = L; i >= 0; i--) {
      let ok = 0;
      if (i < L && line[i] !== 1 && bwd[base + i + 1]) ok = 1;
      const e = i + len;
      if (!ok && e <= L && eP[e] - eP[i] === 0) {
        if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
        else ok = e < L && line[e] !== 1 && bwd[next + e + 1] ? 1 : 0;
      }
      bwd[base + i] = ok;
    }
  }
  const canE = S.fillM;
  for (let c = 0; c < L; c++) {
    canE[c] = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] && bwd[j * W2 + c + 1]) { canE[c] = 1; break; }
    }
  }
  const fillMark = S.fwdC;
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (eP[s + len] - eP[s] !== 0) continue;
      const left = j === 0 ? fwd[s] : s >= 1 && line[s - 1] !== 1 && fwd[j * W1 + s - 1];
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] : e < L && line[e] !== 1 && bwd[(j + 1) * W2 + e + 1];
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0, e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? 0 : f ? 1 : 2;
  }
  return true;
}

// Full line analysis with placement count (capped) + per-cell fill marginals.
// Returns null on contradiction.
function analyzeLine(line: Int8Array, L: number, clue: number[], cap: number): { placements: number; marg: Float64Array } | null {
  const k = clue.length;
  ensure((k + 1) * (L + 2) + 2);
  const fwd = S.fwd, bwd = S.bwd, eP = S.eP, fP = S.fP, fwdC = S.fwdC, bwdC = S.bwdC;
  for (let i = 0; i < L; i++) {
    eP[i + 1] = eP[i] + (line[i] === 2 ? 1 : 0);
    fP[i + 1] = fP[i] + (line[i] === 1 ? 1 : 0);
  }
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = fP[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
    for (let i = 0; i <= L; i++) {
      let ok = 0;
      if (i > 0 && fwd[base + i - 1] && line[i - 1] !== 1) ok = 1;
      const s = i - len;
      if (!ok && s >= 0 && eP[i] - eP[s] === 0) {
        if (j === 1) ok = fwd[s] ? 1 : 0;
        else ok = s >= 1 && line[s - 1] !== 1 && fwd[prev + s - 1] ? 1 : 0;
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W1 + L]) return null;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = fP[L] - fP[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2, next = (j + 1) * W2;
    for (let i = L; i >= 0; i--) {
      let ok = 0;
      if (i < L && line[i] !== 1 && bwd[base + i + 1]) ok = 1;
      const e = i + len;
      if (!ok && e <= L && eP[e] - eP[i] === 0) {
        if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
        else ok = e < L && line[e] !== 1 && bwd[next + e + 1] ? 1 : 0;
      }
      bwd[base + i] = ok;
    }
  }
  const CW = L + 1;
  for (let i = 0; i <= L; i++) fwdC[i] = fP[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * CW, prev = (j - 1) * CW;
    for (let i = 0; i <= L; i++) {
      let c = 0;
      if (i > 0 && line[i - 1] !== 1) c += fwdC[base + i - 1];
      const s = i - len;
      if (s >= 0 && eP[i] - eP[s] === 0) {
        if (j === 1) c += fwdC[s];
        else if (s >= 1 && line[s - 1] !== 1) c += fwdC[prev + s - 1];
      }
      fwdC[base + i] = c > cap ? cap : c;
    }
  }
  const placements = fwdC[k * CW + L];
  for (let i = 0; i <= L; i++) bwdC[k * CW + i] = fP[L] - fP[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * CW, next = (j + 1) * CW;
    for (let i = L; i >= 0; i--) {
      let c = 0;
      if (i < L && line[i] !== 1) c += bwdC[base + i + 1];
      const e = i + len;
      if (e <= L && eP[e] - eP[i] === 0) {
        if (j === k - 1) c += bwdC[k * CW + e];
        else if (e < L && line[e] !== 1) c += bwdC[next + e + 1];
      }
      bwdC[base + i] = c > cap ? cap : c;
    }
  }
  const marg = new Float64Array(L);
  const fm = new Float64Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (eP[s + len] - eP[s] !== 0) continue;
      const left = j === 0 ? fwdC[s] : s >= 1 && line[s - 1] !== 1 ? fwdC[(j - 1) * CW + s - 1] : 0;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwdC[k * CW + e] : e < L && line[e] !== 1 ? bwdC[(j + 1) * CW + e + 1] : 0;
      if (!right) continue;
      const w = Math.min(left * right, cap);
      fm[s] += w;
      fm[e] -= w;
    }
  }
  let r = 0;
  for (let c = 0; c < L; c++) {
    r += fm[c];
    marg[c] = placements > 0 ? Math.min(r, cap) / placements : 0;
  }
  return { placements, marg };
}

const CAP = 1e9;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function makeSolver(p: Puzzle): {
  stats: { lineSolves: number; nodes: number };
  propagate: (grid: Int8Array, rD: Uint8Array, cD: Uint8Array) => string;
  dfs: (grid: Int8Array, nodeBudget: number, lineBudget: number, rD: Uint8Array, cD: Uint8Array) => Int8Array | null;
  probe: (grid: Int8Array, lineBudget: number) => string;
} {
  const W = p.width, H = p.height;
  const line = new Int8Array(Math.max(W, H));
  const out = new Int8Array(Math.max(W, H));
  const rowDirty = new Uint8Array(H), colDirty = new Uint8Array(W);
  const stats = { lineSolves: 0, nodes: 0 };

  // Propagate from dirty sets; grid mutated. 'solved' | 'stuck' | 'contradiction'.
  function propagate(grid: Int8Array, rD: Uint8Array, cD: Uint8Array): string {
    for (let y = 0; y < H; y++) rowDirty[y] = rD[y];
    for (let x = 0; x < W; x++) colDirty[x] = cD[x];
    for (;;) {
      let any = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
        let unk = 0;
        for (let x = 0; x < W; x++) if (line[x] === 0) unk++;
        if (!unk) continue;
        stats.lineSolves++;
        if (!solveLine(line, W, p.rows[y], out)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (out[x] !== 0 && out[x] !== line[x]) {
            grid[y * W + x] = out[x];
            colDirty[x] = 1;
            any = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
        let unk = 0;
        for (let y = 0; y < H; y++) if (line[y] === 0) unk++;
        if (!unk) continue;
        stats.lineSolves++;
        if (!solveLine(line, H, p.cols[x], out)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (out[y] !== 0 && out[y] !== line[y]) {
            grid[y * W + x] = out[y];
            rowDirty[y] = 1;
            any = true;
          }
        }
      }
      if (!any) break;
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === 0) return 'stuck';
    return 'solved';
  }

  // Probing: trial both values for each unknown cell; contradictions force the
  // other value; cells both trials agree on are set. Repeats until a full pass
  // moves nothing. Mutates grid. lineBudget caps line solves spent inside.
  function probe(grid: Int8Array, lineBudget: number): string {
    const startSolves = stats.lineSolves;
    const allR = new Uint8Array(H).fill(1), allC = new Uint8Array(W).fill(1);
    const st = propagate(grid, allR, allC);
    if (st !== 'stuck') return st;
    for (;;) {
      let moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (stats.lineSolves - startSolves > lineBudget) return 'stuck';
        if (grid[cell] !== 0) continue;
        const y = (cell / W) | 0, x = cell % W;
        const rA = new Uint8Array(H);
        rA[y] = 1;
        const cA = new Uint8Array(W);
        cA[x] = 1;
        const gA = grid.slice();
        gA[cell] = 1;
        const sA = propagate(gA, rA, cA);
        if (sA === 'solved') {
          grid.set(gA);
          return 'solved';
        }
        const gB = grid.slice();
        gB[cell] = 2;
        const sB = propagate(gB, rA, cA);
        if (sB === 'solved') {
          grid.set(gB);
          return 'solved';
        }
        if (sA === 'contradiction' && sB === 'contradiction') return 'contradiction';
        if (sA === 'contradiction') {
          grid.set(gB);
          moved = true;
          continue;
        }
        if (sB === 'contradiction') {
          grid.set(gA);
          moved = true;
          continue;
        }
        let changed = false;
        const dR = new Uint8Array(H), dC = new Uint8Array(W);
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === 0 && gA[i] !== 0 && gA[i] === gB[i]) {
            grid[i] = gA[i];
            dR[(i / W) | 0] = 1;
            dC[i % W] = 1;
            changed = true;
          }
        }
        if (changed) {
          const s = propagate(grid, dR, dC);
          if (s !== 'stuck') return s;
          moved = true;
        }
      }
      if (!moved) break;
    }
    return 'stuck';
  }

  // Depth-first search. A child starts with only its branch cell's row and
  // column dirty (incremental propagation); only the root starts all-dirty.
  // nodeBudget caps nodes, lineBudget caps line solves (both counted in work).
  function dfs(grid: Int8Array, nodeBudget: number, lineBudget: number, rD: Uint8Array, cD: Uint8Array): Int8Array | null {
    if (stats.nodes >= nodeBudget || stats.lineSolves >= lineBudget) return null;
    stats.nodes++;
    const st = propagate(grid, rD, cD);
    if (st === 'contradiction') return null;
    if (st === 'solved') return grid;
    if (stats.nodes >= nodeBudget || stats.lineSolves >= lineBudget) return null;
    // Branch: minimum-slack line with unknowns; cell in it whose fill
    // marginal is closest to 0.5; try the likelier value first.
    let bestLine = -1, bestSlack = Infinity, bestIsRow = true;
    for (let y = 0; y < H; y++) {
      let unk = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === 0) unk++;
      if (!unk) continue;
      const cl = p.rows[y];
      let sum = 0;
      for (const b of cl) sum += b;
      const slack = W - sum - (cl.length ? cl.length - 1 : 0);
      if (slack < bestSlack) {
        bestSlack = slack;
        bestLine = y;
        bestIsRow = true;
      }
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === 0) unk++;
      if (!unk) continue;
      const cl = p.cols[x];
      let sum = 0;
      for (const b of cl) sum += b;
      const slack = H - sum - (cl.length ? cl.length - 1 : 0);
      if (slack < bestSlack) {
        bestSlack = slack;
        bestLine = x;
        bestIsRow = false;
      }
    }
    let cell = -1, cellMarg = 0.5, bestDist = Infinity;
    if (bestIsRow) {
      const y = bestLine;
      for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
      const a = analyzeLine(line, W, p.rows[y], CAP);
      if (!a) return null;
      for (let x = 0; x < W; x++) {
        if (line[x] !== 0) continue;
        const d = Math.abs(a.marg[x] - 0.5);
        if (d < bestDist) {
          bestDist = d;
          cell = y * W + x;
          cellMarg = a.marg[x];
        }
      }
    } else {
      const x = bestLine;
      for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
      const a = analyzeLine(line, H, p.cols[x], CAP);
      if (!a) return null;
      for (let y = 0; y < H; y++) {
        if (line[y] !== 0) continue;
        const d = Math.abs(a.marg[y] - 0.5);
        if (d < bestDist) {
          bestDist = d;
          cell = y * W + x;
          cellMarg = a.marg[y];
        }
      }
    }
    if (cell < 0) return null;
    const cy = (cell / W) | 0, cx = cell % W;
    const order = cellMarg >= 0.5 ? [1, 2] : [2, 1];
    for (const v of order) {
      const g = grid.slice();
      g[cell] = v;
      const rD2 = new Uint8Array(H);
      rD2[cy] = 1;
      const cD2 = new Uint8Array(W);
      cD2[cx] = 1;
      const r = dfs(g, nodeBudget, lineBudget, rD2, cD2);
      if (r) return r;
      if (stats.nodes >= nodeBudget || stats.lineSolves >= lineBudget) return null;
    }
    return null;
  }

  return { stats, propagate, dfs, probe };
}

// Solve one puzzle. Returns the grid (1 filled, 2 empty, 0 unknown) and
// whether it is a verified solution. Budgets are work-based and deterministic.
function solveOne(p: Puzzle): { grid: Int8Array; solved: boolean } {
  const side = Math.max(p.width, p.height);
  const solver = makeSolver(p);
  const grid = new Int8Array(p.width * p.height);
  const allR = new Uint8Array(p.height).fill(1);
  const allC = new Uint8Array(p.width).fill(1);
  if (side <= 50) {
    // Probe collapses the medium puzzles; DFS finishes the rest.
    const probeBudget = side <= 30 ? 200000 : 450000;
    const pst = solver.probe(grid, probeBudget);
    if (pst === 'solved') return { grid, solved: true };
    if (pst !== 'contradiction') {
      const nodes = side <= 30 ? 50000 : 150000;
      const lineBudget = solver.stats.lineSolves + (side <= 30 ? 300000 : 450000);
      const sol = solver.dfs(grid, nodes, lineBudget, allR, allC);
      if (sol) return { grid: sol, solved: true };
    }
    // Best effort: the probed grid (forced cells kept, unknowns empty).
    return { grid, solved: false };
  }
  // Large puzzles: line solving alone leaves ~all cells unknown; spend only a
  // small lottery ticket of DFS, then best effort.
  const st = solver.propagate(grid, allR, allC);
  if (st === 'solved') return { grid, solved: true };
  const sol = solver.dfs(grid, 1000, solver.stats.lineSolves + 30000, allR, allC);
  if (sol) return { grid: sol, solved: true };
  return { grid, solved: false };
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const puzzles: { id: string; p: Puzzle }[] = ids.map((id) => ({
    id,
    p: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
  }));
  // Smallest first: cheap, near-certain solves banked before the hard ones.
  puzzles.sort((a, b) => Math.max(a.p.width, a.p.height) - Math.max(b.p.width, b.p.height) || (a.id < b.id ? -1 : 1));
  for (const { id, p } of puzzles) {
    const { grid } = solveOne(p);
    const rows: string[] = [];
    for (let y = 0; y < p.height; y++) {
      let s = '';
      for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === 1 ? '#' : '.';
      rows.push(s);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}

main();
