// Nonogram solver v2 — exact line DP + belief propagation (BP) + BP-guided DFS.
// Node 22, stdlib only. Deterministic: all budgets are counts of line solves,
// never the wall clock, so two runs write identical bytes.
// Input: /input/<id>/puzzle.txt (or $MAKEFUN_INPUT_DIR). Output: /output/<id>/solution.txt.
// puzzle.txt: "<width> <height>", then one clue line per row (top to bottom),
// then one per column (left to right); an empty clue is "0".
// solution.txt: one line per row, '#' filled, '.' empty, newline after each line.
//
// Method: exact line solving (forward/backward DP) propagates forced cells.
// When propagation stalls, belief propagation over the row/column line factors
// computes per-cell marginals; the search branches on the most extreme marginal
// (most certain cell), most likely value first, with backtracking. BP messages
// are warm-started down the search tree and refreshed lazily, so the marginals
// stay fresh without a full BP run at every node.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
const CAP = 1e15; // saturating cap for placement counts

// ---------- puzzle parsing ----------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    w, h,
    rows: lines.slice(1, 1 + h).map(clue),
    cols: lines.slice(1 + h, 1 + h + w).map(clue),
  };
}

// ---------- scratch buffers (reused; single-threaded) ----------
// Max line length 70, max blocks ~35. Buffers sized generously.
const MAXL = 72;
const MAXK = 40;
const _emptyBefore = new Int32Array(MAXL + 1);
const _filledBefore = new Int32Array(MAXL + 1);
const _fwd = new Float64Array((MAXK + 1) * (MAXL + 1));
const _bwd = new Float64Array((MAXK + 1) * (MAXL + 2));
const _canEmpty = new Uint8Array(MAXL);
const _fillCount = new Float64Array(MAXL);
const _frac = new Float64Array(MAXL);

// ---------- exact line solver ----------
// Solves one line (cells: array-like of UNKNOWN/FILLED/EMPTY, length L) against
// clue (array of block lengths). Writes forced cells into out (length L; cells
// already known keep their value, forced cells get their value, the rest UNKNOWN)
// and per-cell fill fractions into frac (fraction of consistent placements that
// fill the cell; 1 for known FILLED, 0 for known EMPTY).
// Returns { ok, total } (ok=false on contradiction).
function solveLine(line, clue, out, frac) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const emptyBefore = _emptyBefore;
  const filledBefore = _filledBefore;
  const fwd = _fwd;
  const bwd = _bwd;
  const canEmpty = _canEmpty;
  const fillCount = _fillCount;
  // Scratch buffers are reused across calls: zero them, because the DP never
  // writes the boundary cells fwd[j][0] (j>=1) and bwd[j][L] (j<k), and stale
  // values there corrupt the counts.
  fwd.fill(0);
  bwd.fill(0);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const capAdd = (a, b) => { const s = a + b; return s >= CAP ? CAP : s; };
  const capMul = (a, b) => { const p = a * b; return p >= CAP ? CAP : p; };
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v = fwd[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v = capAdd(v, fwd[s]);
        else if (s >= 1 && line[s - 1] !== FILLED) v = capAdd(v, fwd[prev + s - 1]);
      }
      fwd[base + i] = v;
    }
  }
  const total = fwd[k * W1 + L];
  if (total === 0) return { ok: false, total: 0 };
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== FILLED) v = bwd[base + i + 1];
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) v = capAdd(v, bwd[k * W2 + e]);
        else if (e < L && line[e] !== FILLED) v = capAdd(v, bwd[next + e + 1]);
      }
      bwd[base + i] = v;
    }
  }
  for (let c = 0; c < L; c++) fillCount[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const next = (j + 1) * W2;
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
    let ce = false;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] > 0 && bwd[j * W2 + c + 1] > 0) { ce = true; break; }
    }
    const cf = fillCount[c] > 0;
    if (!ce && !cf) return { ok: false, total: 0 };
    frac[c] = fillCount[c] / total;
    out[c] = cf && !ce ? FILLED : ce && !cf ? EMPTY : UNKNOWN;
  }
  return { ok: true, total };
}

// ---------- propagation ----------
function propagate(p, grid, budget, dirtyRows, dirtyCols) {
  const { w: W, h: H, rows, cols } = p;
  const rowDirty = dirtyRows || new Uint8Array(H).fill(1);
  const colDirty = dirtyCols || new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const rowFrac = new Float64Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  const colFrac = new Float64Array(H);
  let work = 0;
  for (let more = true; more; ) {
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

function verify(p, grid) {
  const { w: W, h: H, rows, cols } = p;
  const clueOf = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) if (!same(clueOf(Array.from({ length: H }, (_, y) => grid[y * W + x])), cols[x])) return false;
  return true;
}

// ---------- weighted line DP (for BP) ----------
// Given per-cell incoming weights wF (filled) and wE (empty) for a line,
// computes the posterior fill fraction of every cell (given the line's clue and
// the incoming weights) into frac, and returns the total weight Z (0 on
// contradiction). Weights must already encode known cells (wF=1,wE=0 for FILLED
// and wF=0,wE=1 for EMPTY); unknown cells carry the incoming message.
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
function bp(p, grid, rMsg, cMsg, iters, damping) {
  const { w: W, h: H, rows, cols } = p;
  const EPS = 1e-6;
  const clamp = (v) => (v < EPS ? EPS : v > 1 - EPS ? 1 - EPS : v);
  const wF = new Float64Array(Math.max(W, H));
  const wE = new Float64Array(Math.max(W, H));
  const frac = new Float64Array(Math.max(W, H));
  const line = new Int8Array(Math.max(W, H));
  let work = 0;
  for (let it = 0; it < iters; it++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const cell = y * W + x;
        line[x] = grid[cell];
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
        line[y] = grid[cell];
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
// state: { work, done, solution }. budget counts all line solves (exact + BP).
// At each node: propagate; if stuck, refresh BP beliefs lazily (when the belief
// is stale: more than REFRESH cells fixed since the last BP run, or at the root),
// then branch on the most extreme belief cell, most likely value first.
// Messages are copied down each branch so backtracking restores them.
const BP_ITERS = 8;
const BP_DAMP = 0.3;
const REFRESH = 40; // re-run BP after this many cells fixed since last run

function search(p, budget) {
  const { w: W, h: H } = p;
  const state = { work: 0, done: false, solution: null };
  let dens = 0;
  for (const r of p.rows) for (const b of r) dens += b;
  dens /= (W * H);
  const r0 = new Float64Array(W * H).fill(dens);
  const c0 = new Float64Array(W * H).fill(dens);

  const visit = (grid, rMsg, cMsg, fixedSinceBp) => {
    if (state.done || state.work >= budget) return;
    const r = propagate(p, grid, budget - state.work, null, null);
    state.work += r.work;
    if (state.work >= budget) return;
    if (r.status === 'contradiction') return;
    if (r.status === 'solved') { state.done = true; state.solution = grid; return; }
    // count unknown cells to know how many were fixed since last BP
    let unknown = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
    const fixed = (W * H - unknown) - fixedSinceBp.base;
    let bel;
    let nR = rMsg, nC = cMsg, nBase = fixedSinceBp.base;
    if (fixedSinceBp.first || fixed >= REFRESH) {
      const b = bp(p, grid, rMsg, cMsg, BP_ITERS, BP_DAMP);
      state.work += b.work;
      if (state.work >= budget) return;
      bel = b.bel;
      nBase = W * H - unknown;
    } else {
      // reuse stale beliefs from parent (recomputed cheaply from messages)
      bel = new Float64Array(W * H);
      for (let i = 0; i < W * H; i++) {
        if (grid[i] === FILLED) { bel[i] = 1; continue; }
        if (grid[i] === EMPTY) { bel[i] = 0; continue; }
        const a = rMsg[i], b = cMsg[i];
        const num = a * b, den = num + (1 - a) * (1 - b);
        bel[i] = den > 0 ? num / den : 0.5;
      }
    }
    // branch on the most extreme belief cell
    let best = -1, bestScore = -1, bestVal = FILLED;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const s = Math.abs(bel[i] - 0.5);
      if (s > bestScore) { bestScore = s; best = i; bestVal = bel[i] >= 0.5 ? FILLED : EMPTY; }
    }
    if (best < 0) return;
    const rNext = rMsg;
    const cNext = cMsg;
    for (const v of [bestVal, bestVal === FILLED ? EMPTY : FILLED]) {
      const g = grid.slice();
      g[best] = v;
      // fresh message copies per branch: a sibling's BP must not leak in
      visit(g, rNext.slice(), cNext.slice(), { first: false, base: nBase });
      if (state.done || state.work >= budget) return;
    }
  };
  visit(new Int8Array(W * H), r0, c0, { first: true, base: 0 });
  if (state.done) return { status: 'solved', grid: state.solution, work: state.work };
  if (state.work >= budget) return { status: 'budget', grid: null, work: state.work };
  return { status: 'stuck', grid: null, work: state.work };
}

// ---------- per-puzzle driver ----------
function solvePuzzle(p, budget) {
  const r = search(p, budget);
  if (r.status === 'solved') return { grid: r.grid, solved: true, work: r.work };
  const grid = new Int8Array(p.w * p.h);
  propagate(p, grid, 10000, null, null);
  return { grid, solved: false, work: r.work };
}

function budgetFor(p) {
  const n = Math.max(p.w, p.h);
  if (n <= 30) return 100000;
  if (n <= 50) return 400000;
  // Large puzzles: capped so the whole set stays well inside the 60s wall.
  // i007/i009/i010 solve in ~66k-118k work; i008 does not solve even at 1.5M,
  // so a larger cap only burns wall time. 300k gives a hard puzzle ~10s.
  return 300000;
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

// ---------- main ----------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solvePuzzle(p, budgetFor(p));
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
}
