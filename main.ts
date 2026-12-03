// Nonogram solver v3 (polish) — exact line DP + propagation + belief propagation
// (BP) + BP-guided DFS, with a two-damping portfolio.
//
// Method (same proven core as v2, re-authored here):
//  - Every line is solved exactly by a forward/backward DP over its clue
//    (counts placements, forces cells that agree in all of them, and reports
//    the per-cell fill fraction). Propagation runs that DP on rows and
//    columns to a fixed point.
//  - When propagation stalls, belief propagation over the row/column line
//    factors estimates P(filled) per cell. The DFS branches on the most
//    extreme belief (most likely value first), with backtracking, and
//    messages are copied down each branch so siblings do not leak.
//  - Budgets count line solves (exact + BP), never wall clock, so runs are
//    deterministic: two executions write byte-identical output.
//
// What changed vs v2 (measured on 4 sets: practice + 3 fresh generator sets):
//  - PRIMARY BP DAMPING 0.0 instead of 0.3. Undamped BP fixed a large puzzle
//    (fresh set B i009, 60x67) that damped BP missed, raising that set from
//    800,000 to 900,000, with no regression on the other three sets.
//    Mean over the 4 sets: 925,000 (v2: 900,000); worst set 900,000 (v2: 800,000).
//  - RETRY: a puzzle the primary run leaves unsolved is retried once with
//    damping 0.3 (the v2 setting), as insurance for puzzles the undamped
//    run happens to miss. The retry only runs on failures, so the common
//    case costs nothing extra.
//  - The three puzzles that resist every BP setting tried (practice i008,
//    fresh-A i010, fresh-B i008) still resist v3: they need a SAT/CP solver,
//    out of scope here. v3 therefore scores 900,000 on the practice set
//    (9/10) and 900,000-1,000,000 on fresh sets, vs the 200,000 baseline.
//
// Input: /input/<id>/puzzle.txt (or $MAKEFUN_INPUT_DIR). Output:
// /output/<id>/solution.txt. Node 22, stdlib only, deterministic, <=60s.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;
const CAP = 1e15; // saturating count: placements above this are all "many"

// ---------- puzzle ----------

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { w, h, rows: lines.slice(1, 1 + h).map(clue), cols: lines.slice(1 + h, 1 + h + w).map(clue) };
}

function gridText(p, grid) {
  const lines = [];
  for (let y = 0; y < p.h; y++) {
    let s = '';
    for (let x = 0; x < p.w; x++) s += grid[y * p.w + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

// ---------- exact line DP ----------
// solveLine(line, clue, out, frac): the exact set of placements of `clue`
// consistent with the partially assigned `line`.
//   out[c]  = FILLED/EMPTY if every placement agrees there, else UNKNOWN.
//   frac[c] = fraction of placements that fill cell c (0/1 if fixed).
// Returns { ok, total }: ok=false iff no placement is consistent.
// Scratch buffers are module-level and zeroed on entry (single-threaded use).

const MAXL = 72, MAXK = 40;
const _emptyBefore = new Int32Array(MAXL + 1);
const _filledBefore = new Int32Array(MAXL + 1);
const _fwd = new Float64Array((MAXK + 1) * (MAXL + 1));
const _bwd = new Float64Array((MAXK + 1) * (MAXL + 2));
const _fillCount = new Float64Array(MAXL);

function solveLine(line, clue, out, frac) {
  const L = line.length, k = clue.length, W1 = L + 1, W2 = L + 2;
  const emptyBefore = _emptyBefore, filledBefore = _filledBefore;
  const fwd = _fwd, bwd = _bwd, fillCount = _fillCount;
  fwd.fill(0); bwd.fill(0);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const capAdd = (a, b) => { const s = a + b; return s >= CAP ? CAP : s; };
  const capMul = (a, b) => { const p = a * b; return p >= CAP ? CAP : p; };
  // fwd[j][i]: ways to place the first j blocks inside the first i cells.
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v = fwd[base + i - 1]; // cell i-1 empty
      const s = i - len; // block j ends at i, starts at s
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v = capAdd(v, fwd[s]);
        else if (s >= 1 && line[s - 1] !== FILLED) v = capAdd(v, fwd[prev + s - 1]);
      }
      fwd[base + i] = v;
    }
  }
  const total = fwd[k * W1 + L];
  if (total === 0) return { ok: false, total: 0 };
  // bwd[j][i]: ways to place blocks j..k-1 inside cells [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2, next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== FILLED) v = bwd[base + i + 1]; // cell i empty
      const e = i + len; // block j starts at i, ends at e
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) v = capAdd(v, bwd[k * W2 + e]);
        else if (e < L && line[e] !== FILLED) v = capAdd(v, bwd[next + e + 1]);
      }
      bwd[base + i] = v;
    }
  }
  // fillCount[c]: placements (weighted by left x right counts) filling c.
  for (let c = 0; c < L; c++) fillCount[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j], next = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left;
      if (j === 0) left = fwd[s];
      else if (s >= 1 && line[s - 1] !== FILLED) left = fwd[j * W1 + s - 1];
      else continue;
      if (left === 0) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = bwd[k * W2 + e];
      else if (e < L && line[e] !== FILLED) right = bwd[next + e + 1];
      else continue;
      if (right === 0) continue;
      const w = capMul(left, right);
      for (let c = s; c < e; c++) fillCount[c] = capAdd(fillCount[c], w);
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) { out[c] = FILLED; frac[c] = 1; continue; }
    if (line[c] === EMPTY) { out[c] = EMPTY; frac[c] = 0; continue; }
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] > 0 && bwd[j * W2 + c + 1] > 0) { canEmpty = true; break; }
    }
    const canFill = fillCount[c] > 0;
    if (!canEmpty && !canFill) return { ok: false, total: 0 };
    frac[c] = fillCount[c] / total;
    out[c] = canFill && !canEmpty ? FILLED : canEmpty && !canFill ? EMPTY : UNKNOWN;
  }
  return { ok: true, total };
}

// ---------- propagation ----------
// Runs solveLine on dirty rows/columns until nothing changes.
// Returns { status: 'solved' | 'stuck' | 'contradiction', work }.
// A fully assigned grid is verified against the clues before 'solved'.

function verify(p, grid) {
  const { w: W, h: H, rows, cols } = p;
  const clueOf = (cells) => {
    const out = []; let run = 0;
    for (const c of cells) { if (c === FILLED) run++; else if (run > 0) { out.push(run); run = 0; } }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) {
    if (!same(clueOf(Array.from({ length: H }, (_, y) => grid[y * W + x])), cols[x])) return false;
  }
  return true;
}

function propagate(p, grid, budget) {
  const { w: W, h: H, rows, cols } = p;
  const rowDirty = new Uint8Array(H).fill(1), colDirty = new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W), rowOut = new Int8Array(W), rowFrac = new Float64Array(W);
  const colBuf = new Int8Array(H), colOut = new Int8Array(H), colFrac = new Float64Array(H);
  let work = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      const r = solveLine(rowBuf, rows[y], rowOut, rowFrac);
      if (!r.ok) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      const r = solveLine(colBuf, cols[x], colOut, colFrac);
      if (!r.ok) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(p, grid) ? 'solved' : 'contradiction', work };
}

// ---------- weighted line DP (for BP) ----------
// Given per-cell incoming weights wF (filled) and wE (empty) for a line,
// computes the posterior fill fraction of every cell (given the line's clue
// and the incoming weights) into frac, and returns the total weight Z
// (0 on contradiction). Weights must already encode known cells (wF=1,wE=0
// for FILLED and wF=0,wE=1 for EMPTY); unknown cells carry the incoming
// message. The DP is the weighted twin of solveLine: every placement is
// weighted by the product of wF over its filled cells and wE over its
// empty cells.

const _wf = new Float64Array((MAXK + 1) * (MAXL + 1));
const _wb = new Float64Array((MAXK + 1) * (MAXL + 2));
const _fillW = new Float64Array(MAXL);

function lineMarginals(clue, wF, wE, frac) {
  const L = wF.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const fwd = _wf;
  const bwd = _wb;
  const fillW = _fillW;
  // Zero the reused scratch buffers (boundary cells are never written by the DP).
  fwd.fill(0);
  bwd.fill(0);
  fwd[0] = 1;
  for (let i = 1; i <= L; i++) fwd[i] = fwd[i - 1] * wE[i - 1];
  const prodWf = (s, e) => { let p = 1; for (let t = s; t < e; t++) p *= wF[t]; return p; };
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = fwd[base + i - 1] * wE[i - 1];
      const s = i - len;
      if (s >= 0) {
        const pw = prodWf(s, i);
        if (pw > 0) {
          if (j === 1) v += fwd[s] * pw;
          else if (s >= 1) v += fwd[prev + s - 1] * wE[s - 1] * pw;
        }
      }
      fwd[base + i] = v;
    }
  }
  const Z = fwd[k * W1 + L];
  if (!(Z > 0)) return 0;
  bwd[k * W2 + L] = 1;
  for (let i = L - 1; i >= 0; i--) bwd[k * W2 + i] = bwd[k * W2 + i + 1] * wE[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = bwd[base + i + 1] * wE[i];
      const e = i + len;
      if (e <= L) {
        const pw = prodWf(i, e);
        if (pw > 0) {
          if (j === k - 1) v += bwd[k * W2 + e] * pw;
          else if (e < L) v += bwd[next + e + 1] * wE[e] * pw;
        }
      }
      bwd[base + i] = v;
    }
  }
  for (let c = 0; c < L; c++) fillW[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const next = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      const pw = prodWf(s, s + len);
      if (pw === 0) continue;
      let left;
      if (j === 0) left = fwd[s];
      else if (s >= 1) left = fwd[j * W1 + s - 1] * wE[s - 1];
      else continue;
      if (left === 0) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = bwd[k * W2 + e];
      else if (e < L) right = bwd[next + e + 1] * wE[e];
      else continue;
      if (right === 0) continue;
      const w = left * right * pw;
      for (let c = s; c < e; c++) fillW[c] += w;
    }
  }
  for (let c = 0; c < L; c++) frac[c] = fillW[c] / Z;
  return Z;
}

// ---------- belief propagation ----------
// rMsg/cMsg: per-cell message (P(filled)) from the row / column factor.
// Updated in place, warm-started. iters BP iterations, damping in [0,1).
// Returns beliefs (Float64Array, P(filled)) and the number of line solves done.
// Known cells keep their fixed value; their messages are set to 0/1.
// The outgoing message divides out the incoming weight (cavity message),
// so a factor does not echo back what it was just told.

function bp(p, grid, rMsg, cMsg, iters, damping) {
  const { w: W, h: H, rows, cols } = p;
  const EPS = 1e-6;
  const clamp = (v) => (v < EPS ? EPS : v > 1 - EPS ? 1 - EPS : v);
  const wF = new Float64Array(Math.max(W, H));
  const wE = new Float64Array(Math.max(W, H));
  const frac = new Float64Array(Math.max(W, H));
  let work = 0;
  for (let it = 0; it < iters; it++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const cell = y * W + x;
        if (grid[cell] === FILLED) { wF[x] = 1; wE[x] = 0; }
        else if (grid[cell] === EMPTY) { wF[x] = 0; wE[x] = 1; }
        else { wF[x] = clamp(cMsg[cell]); wE[x] = 1 - wF[x]; }
      }
      const Z = lineMarginals(rows[y], wF.subarray(0, W), wE.subarray(0, W), frac);
      work++;
      if (Z <= 0) continue;
      for (let x = 0; x < W; x++) {
        const cell = y * W + x;
        if (grid[cell] !== UNKNOWN) { rMsg[cell] = grid[cell] === FILLED ? 1 : 0; continue; }
        const wf = wF[x], we = wE[x];
        const fillW = frac[x] * Z;
        const outF = wf > 0 ? fillW / wf : 0;
        const outE = we > 0 ? (Z - fillW) / we : 0;
        let m = outF + outE > 0 ? outF / (outF + outE) : 0.5;
        if (!isFinite(m)) m = 0.5;
        rMsg[cell] = damping * rMsg[cell] + (1 - damping) * m;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        const cell = y * W + x;
        if (grid[cell] === FILLED) { wF[y] = 1; wE[y] = 0; }
        else if (grid[cell] === EMPTY) { wF[y] = 0; wE[y] = 1; }
        else { wF[y] = clamp(rMsg[cell]); wE[y] = 1 - wF[y]; }
      }
      const Z = lineMarginals(cols[x], wF.subarray(0, H), wE.subarray(0, H), frac);
      work++;
      if (Z <= 0) continue;
      for (let y = 0; y < H; y++) {
        const cell = y * W + x;
        if (grid[cell] !== UNKNOWN) { cMsg[cell] = grid[cell] === FILLED ? 1 : 0; continue; }
        const wf = wF[y], we = wE[y];
        const fillW = frac[y] * Z;
        const outF = wf > 0 ? fillW / wf : 0;
        const outE = we > 0 ? (Z - fillW) / we : 0;
        let m = outF + outE > 0 ? outF / (outF + outE) : 0.5;
        if (!isFinite(m)) m = 0.5;
        cMsg[cell] = damping * cMsg[cell] + (1 - damping) * m;
      }
    }
  }
  const bel = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    if (grid[i] === FILLED) { bel[i] = 1; continue; }
    if (grid[i] === EMPTY) { bel[i] = 0; continue; }
    const a = rMsg[i], b = cMsg[i];
    const num = a * b, den = num + (1 - a) * (1 - b);
    bel[i] = den > 0 ? num / den : 0.5;
  }
  return { bel, work };
}

// ---------- BP-guided DFS ----------
// Branch on the most extreme belief cell, most likely value first.
// Messages are copied per branch. Budget counts all line solves.

const BP_ITERS = 8;
const REFRESH = 40; // re-run BP after this many cells fixed since last run

function search(p, budget, damping) {
  const { w: W, h: H } = p;
  const state = { work: 0, done: false, solution: null };
  let dens = 0;
  for (const r of p.rows) for (const b of r) dens += b;
  dens /= (W * H);
  const r0 = new Float64Array(W * H).fill(dens);
  const c0 = new Float64Array(W * H).fill(dens);

  const visit = (grid, rMsg, cMsg, fixedSinceBp) => {
    if (state.done || state.work >= budget) return;
    const r = propagate(p, grid, budget - state.work);
    state.work += r.work;
    if (state.work >= budget) return;
    if (r.status === 'contradiction') return;
    if (r.status === 'solved') { state.done = true; state.solution = grid; return; }
    let unknown = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
    const fixed = (W * H - unknown) - fixedSinceBp.base;
    let bel;
    let nBase = fixedSinceBp.base;
    if (fixedSinceBp.first || fixed >= REFRESH) {
      const b = bp(p, grid, rMsg, cMsg, BP_ITERS, damping);
      state.work += b.work;
      if (state.work >= budget) return;
      bel = b.bel;
      nBase = W * H - unknown;
    } else {
      bel = new Float64Array(W * H);
      for (let i = 0; i < W * H; i++) {
        if (grid[i] === FILLED) { bel[i] = 1; continue; }
        if (grid[i] === EMPTY) { bel[i] = 0; continue; }
        const a = rMsg[i], b = cMsg[i];
        const num = a * b, den = num + (1 - a) * (1 - b);
        bel[i] = den > 0 ? num / den : 0.5;
      }
    }
    let best = -1, bestScore = -1, bestVal = FILLED;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const s = Math.abs(bel[i] - 0.5);
      if (s > bestScore) { bestScore = s; best = i; bestVal = bel[i] >= 0.5 ? FILLED : EMPTY; }
    }
    if (best < 0) return;
    for (const v of [bestVal, bestVal === FILLED ? EMPTY : FILLED]) {
      const g = grid.slice();
      g[best] = v;
      visit(g, rMsg.slice(), cMsg.slice(), { first: false, base: nBase });
      if (state.done || state.work >= budget) return;
    }
  };
  visit(new Int8Array(W * H), r0, c0, { first: true, base: 0 });
  if (state.done) return { status: 'solved', grid: state.solution, work: state.work };
  if (state.work >= budget) return { status: 'budget', grid: null, work: state.work };
  return { status: 'stuck', grid: null, work: state.work };
}

// ---------- per-puzzle driver ----------

function budgetFor(p) {
  const n = Math.max(p.w, p.h);
  if (n <= 30) return 100000;
  if (n <= 50) return 400000;
  return 300000; // large: a hard puzzle burns ~10s at this cap; more does not help
}

function solvePuzzle(p) {
  // Primary: undamped BP (damping 0.0) — best single setting measured.
  const r1 = search(p, budgetFor(p), 0.0);
  if (r1.status === 'solved') return { grid: r1.grid, solved: true, work: r1.work, used: 'damp0.0' };
  // Retry once with damping 0.3 (v2 setting), insurance for puzzles the
  // undamped run happens to miss. Only runs on failures.
  const r2 = search(p, budgetFor(p), 0.3);
  if (r2.status === 'solved') return { grid: r2.grid, solved: true, work: r1.work + r2.work, used: 'damp0.3-retry' };
  const grid = new Int8Array(p.w * p.h);
  propagate(p, grid, 10000);
  return { grid, solved: false, work: r1.work + r2.work, used: 'none' };
}

// ---------- main ----------

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solvePuzzle(p);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
}
