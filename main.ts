// Nonogram solver v1 — deterministic line-DP propagation + backtracking.
// Written from first principles in this session (no copied solver code).
// Run: node /bot/main.ts  (Node 22, plain JS in a .ts file, erasable syntax only)
// Env: MAKEFUN_INPUT_DIR (default /input), MAKEFUN_OUTPUT_DIR (default /output)
// Determinism: no wall clock, no randomness; search is cut off by node count only.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---- scratch buffers, reused across line solves (single-threaded, no reentrancy) ----
const MAXN = 71; // max line length + 1 (puzzles are at most 70 a side)
const MAXK = 71; // max blocks in a line + 1
const ST = 72; // state stride: positions 0..n+1 (a block may end exactly at n)
const F = new Uint8Array(MAXK * ST); // forward reachable states F[b][i]
const B = new Uint8Array(MAXK * ST); // backward completable states B[b][i]
const fillPre = new Int32Array(73);
const empPre = new Int32Array(73);
const ffwd = new Int32Array(73); // first fixed-filled cell at or after i, else n
const prefMax = new Int32Array(73); // prefix max helper
const nextTrue = new Int32Array(74); // next position >= m with V true
const prevTrue = new Int32Array(74); // last position <= x with V true
const diffArr = new Int32Array(73); // difference array for possible-filled
const emptyDiff = new Int32Array(73); // difference array for possible-empty
const possFill = new Uint8Array(MAXN);
const possEmpty = new Uint8Array(MAXN);
const startsCnt = new Int32Array(MAXK); // feasible start count per block (this line)
const startsPos = new Int32Array(MAXK * MAXN); // feasible start positions, block-major
const lineBuf = new Int8Array(MAXN); // one line's cells, copied in/out

// Solve one line in place: buf holds current cell states (length n), clue is the
// block-length array. Writes forced cells back into buf and returns:
//   { ok, nChanged, changed[] }  (changed = positions whose value changed)
// Also fills startsCnt / startsPos with the feasible start positions per block
// (only meaningful when ok is true).
// A line is consistent iff some placement of the blocks covers every fixed-filled
// cell and avoids every fixed-empty cell. States (b, i): b blocks placed, next
// block may start at >= i, cells [0, i) decided. Forward F and backward B are
// computed with prefix-max / next-true tricks so the whole solve is O(k*n).
function solveLine(n, clue, buf) {
  const k = clue.length;
  const S = ST; // stride
  fillPre[0] = 0;
  empPre[0] = 0;
  for (let i = 0; i < n; i++) {
    fillPre[i + 1] = fillPre[i] + (buf[i] === FILLED ? 1 : 0);
    empPre[i + 1] = empPre[i] + (buf[i] === EMPTY ? 1 : 0);
  }
  fillPre[n + 1] = fillPre[n]; // empty range [n+1, n) must read as "no filled"
  empPre[n + 1] = empPre[n];
  let nxt = n;
  for (let i = n - 1; i >= 0; i--) {
    if (buf[i] === FILLED) nxt = i;
    ffwd[i] = nxt;
  }
  ffwd[n] = n;
  ffwd[n + 1] = n;
  const noFill = (a, b) => fillPre[b] - fillPre[a] === 0;
  const noEmp = (a, b) => empPre[b] - empPre[a] === 0;

  // okStart[s] for block b: block fits at s and its following separator (if any)
  // is not a fixed-filled cell.
  const okStart = (b, s) => {
    const L = clue[b];
    if (s + L > n) return false;
    if (!noEmp(s, s + L)) return false;
    if (s + L < n && buf[s + L] === FILLED) return false;
    return true;
  };

  // ---- forward reachable states ----
  F.fill(0, 0, (k + 1) * S);
  F[0 * S + 0] = 1;
  for (let b = 0; b < k; b++) {
    const L = clue[b];
    // prefMax[s] = max_{i<=s} (F[b][i] ? ffwd[i] : -1)
    let best = -1;
    for (let s = 0; s <= n; s++) {
      const v = F[b * S + s] ? ffwd[s] : -1;
      if (v > best) best = v;
      prefMax[s] = best;
    }
    const rowNext = (b + 1) * S;
    for (let m = L + 1; m <= n + 1; m++) {
      const s = m - L - 1;
      if (s < 0 || s > n - L) continue;
      if (!okStart(b, s)) continue;
      if (prefMax[s] >= s) F[rowNext + m] = 1;
    }
  }

  // ---- backward completable states ----
  for (let i = 0; i <= n + 1; i++) B[k * S + i] = noFill(i, n) ? 1 : 0;
  for (let b = k - 1; b >= 0; b--) {
    const L = clue[b];
    // V[m] (m = s+L+1) is true when okStart(b, m-L-1) and B[b+1][m]; build nextTrue.
    nextTrue[n + 2] = n + 2;
    for (let m = n + 1; m >= L + 1; m--) {
      const s = m - L - 1;
      const v = okStart(b, s) && B[(b + 1) * S + m] ? 1 : 0;
      nextTrue[m] = v ? m : nextTrue[m + 1];
    }
    for (let m = 0; m <= L; m++) nextTrue[m] = nextTrue[L + 1];
    const rowB = b * S;
    for (let i = 0; i <= n + 1; i++) {
      const sMax = Math.min(n - L, ffwd[i]);
      if (sMax < i) {
        B[rowB + i] = 0;
        continue;
      }
      const mMax = sMax + L + 1;
      B[rowB + i] = nextTrue[i + L + 1] <= mMax ? 1 : 0;
    }
  }

  if (!B[0 * S + 0]) return { ok: false, nChanged: 0, changed: null };

  // ---- feasible starts per block ----
  for (let b = 0; b < k; b++) {
    const L = clue[b];
    // prefMax over on-path states: prefMax[s] = max_{i<=s} (on[b][i] ? ffwd[i] : -1)
    let best = -1;
    for (let s = 0; s <= n; s++) {
      const on = F[b * S + s] && B[b * S + s] ? ffwd[s] : -1;
      if (on > best) best = on;
      prefMax[s] = best;
    }
    let cnt = 0;
    for (let s = 0; s + L <= n; s++) {
      if (!okStart(b, s)) continue;
      if (prefMax[s] < s) continue;
      if (!B[(b + 1) * S + s + L + 1]) continue;
      startsPos[b * MAXN + cnt] = s;
      cnt++;
    }
    startsCnt[b] = cnt;
  }

  // ---- possible filled / possible empty per cell ----
  possFill.fill(0, 0, n);
  possEmpty.fill(0, 0, n);
  diffArr.fill(0, 0, n + 1);
  for (let b = 0; b < k; b++) {
    const L = clue[b];
    for (let t = 0; t < startsCnt[b]; t++) {
      const s = startsPos[b * MAXN + t];
      diffArr[s]++;
      diffArr[s + L]--;
    }
  }
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += diffArr[c];
    if (run > 0) possFill[c] = 1;
  }
  // possible empty, via a difference array: for each block b and each on-path
  // state (b, i), every cell in [i-1, maxS) can be empty, where maxS is the
  // largest valid next start from i (cell i-1 is the separator after the
  // previous block, cells [i, maxS) lie before that start). Tail: after all
  // blocks are placed, cells [i-1, n) can be empty.
  emptyDiff.fill(0, 0, n + 1);
  for (let b = 0; b < k; b++) {
    const L = clue[b];
    // prevTrue[x] = largest s <= x with okStart(b, s) && B[b+1][s+L+1]
    let last = -1;
    for (let x = 0; x <= n; x++) {
      const s = x;
      if (s + L <= n && okStart(b, s) && B[(b + 1) * S + s + L + 1]) last = s;
      prevTrue[x] = last;
    }
    for (let i = 0; i <= n; i++) {
      if (!(F[b * S + i] && B[b * S + i])) continue;
      const sMax = Math.min(n - L, ffwd[i]);
      if (sMax < i) continue;
      const ms = prevTrue[sMax];
      if (ms < i) continue;
      const lo = i - 1 < 0 ? 0 : i - 1;
      emptyDiff[lo]++;
      emptyDiff[ms]--;
    }
  }
  for (let i = 0; i <= n + 1; i++) {
    if (F[k * S + i] && B[k * S + i]) {
      const lo = i - 1 < 0 ? 0 : i - 1;
      emptyDiff[lo]++;
      emptyDiff[n]--;
    }
  }
  let erun = 0;
  for (let c = 0; c < n; c++) {
    erun += emptyDiff[c];
    if (erun > 0) possEmpty[c] = 1;
  }

  // ---- apply forced cells ----
  let nChanged = 0;
  const changed = [];
  for (let c = 0; c < n; c++) {
    if (buf[c] !== UNKNOWN) continue;
    if (possFill[c] && !possEmpty[c]) {
      buf[c] = FILLED;
      changed.push(c);
      nChanged++;
    } else if (possEmpty[c] && !possFill[c]) {
      buf[c] = EMPTY;
      changed.push(c);
      nChanged++;
    } else if (!possFill[c] && !possEmpty[c]) {
      return { ok: false, nChanged: 0, changed: null };
    }
  }
  return { ok: true, nChanged, changed };
}

// ---- puzzle solver: propagation queue + probing + backtracking search ----

// Per-line cache of the most-constrained branchable block, refreshed on every
// line solve during propagation; at a fixpoint it is current for every line.
// Module-level (shared): a child puzzle only re-solves the lines its branch
// changed, so the other lines must keep the parent's cached values.
const cacheMin = new Int32Array(512);
const cacheBlock = new Int32Array(512);

// Check whether a fully determined line matches its clue exactly (O(n)).
function lineMatches(n, clue, buf) {
  let b = 0;
  let i = 0;
  while (i < n) {
    if (buf[i] !== FILLED) {
      i++;
      continue;
    }
    let len = 0;
    while (i < n && buf[i] === FILLED) {
      len++;
      i++;
    }
    if (b >= clue.length || clue[b] !== len) return false;
    b++;
  }
  return b === clue.length;
}

class Puzzle {
  constructor(W, H, rowClues, colClues) {
    this.W = W;
    this.H = H;
    this.rowClues = rowClues;
    this.colClues = colClues;
    this.nLines = W + H;
    this.grid = new Int8Array(W * H); // 0 unknown, 1 filled, 2 empty
    this.queue = []; // plain array: propagation can enqueue a line many times
    this.qHead = 0;
    this.inQ = new Uint8Array(W + H);
    this.nodes = 0;
    this.exhausted = false;
  }

  enqueue(id) {
    if (!this.inQ[id]) {
      this.inQ[id] = 1;
      this.queue.push(id);
    }
  }

  // Solve one line, write forced cells back, enqueue crossing lines.
  // Returns false on contradiction.
  solveRow(r) {
    const W = this.W;
    const base = r * W;
    for (let c = 0; c < W; c++) lineBuf[c] = this.grid[base + c];
    // Fast path: a fully determined line needs only an O(n) clue check.
    let hasUnknown = false;
    for (let c = 0; c < W; c++) {
      if (lineBuf[c] === UNKNOWN) {
        hasUnknown = true;
        break;
      }
    }
    if (!hasUnknown) {
      if (!lineMatches(W, this.rowClues[r], lineBuf)) return false;
      cacheMin[r] = 1 << 30;
      cacheBlock[r] = -1;
      return true;
    }
    const res = solveLine(W, this.rowClues[r], lineBuf);
    if (!res.ok) return false;
    this.cacheLine(r, this.rowClues[r]);
    for (let t = 0; t < res.nChanged; t++) {
      const c = res.changed[t];
      this.grid[base + c] = lineBuf[c];
      this.enqueue(this.H + c);
    }
    return true;
  }

  solveCol(c) {
    const W = this.W;
    const H = this.H;
    for (let r = 0; r < H; r++) lineBuf[r] = this.grid[r * W + c];
    let hasUnknown = false;
    for (let r = 0; r < H; r++) {
      if (lineBuf[r] === UNKNOWN) {
        hasUnknown = true;
        break;
      }
    }
    if (!hasUnknown) {
      if (!lineMatches(H, this.colClues[c], lineBuf)) return false;
      cacheMin[this.H + c] = 1 << 30;
      cacheBlock[this.H + c] = -1;
      return true;
    }
    const res = solveLine(H, this.colClues[c], lineBuf);
    if (!res.ok) return false;
    this.cacheLine(this.H + c, this.colClues[c]);
    for (let t = 0; t < res.nChanged; t++) {
      const r = res.changed[t];
      this.grid[r * W + c] = lineBuf[r];
      this.enqueue(r);
    }
    return true;
  }

  // Record this line's most-constrained BRANCHABLE block: the smallest
  // feasible-start count strictly above 1 (a count of 1 means that block is
  // already fixed). Infinity (a huge number) when the line is fully fixed.
  cacheLine(id, clue) {
    let best = 1 << 30;
    let bestB = -1;
    for (let b = 0; b < clue.length; b++) {
      const cnt = startsCnt[b];
      if (cnt > 1 && cnt < best) {
        best = cnt;
        bestB = b;
      }
    }
    cacheMin[id] = best;
    cacheBlock[id] = bestB;
  }

  propagate() {
    while (this.qHead < this.queue.length) {
      const id = this.queue[this.qHead++];
      this.inQ[id] = 0;
      if (id < this.H) {
        if (!this.solveRow(id)) return false;
      } else {
        if (!this.solveCol(id - this.H)) return false;
      }
    }
    return true;
  }

  unknowns() {
    let n = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) n++;
    return n;
  }

  // Depth-first search with a deterministic node budget (shared across puzzles).
  // Returns true when this.grid holds a complete solution.
  search(budget, depth) {
    this.nodes++;
    budget.used++;
    if (budget.used > budget.limit || depth > 2000) {
      this.exhausted = true;
      return false;
    }
    if (!this.propagate()) return false;
    if (this.unknowns() === 0) return true;

    // Pick the line whose most-constrained block has the fewest feasible starts.
    let bestId = -1;
    let bestCnt = 1 << 30;
    for (let id = 0; id < this.nLines; id++) {
      const cnt = cacheMin[id];
      if (cnt > 1 && cnt < bestCnt) {
        bestCnt = cnt;
        bestId = id;
      }
    }
    if (bestId < 0) return false; // no branchable line but unknowns remain: stuck

    // Re-solve the chosen line to recover its feasible starts for that block.
    const isRow = bestId < this.H;
    const idx = isRow ? bestId : bestId - this.H;
    const clue = isRow ? this.rowClues[idx] : this.colClues[idx];
    const n = isRow ? this.W : this.H;
    const b = cacheBlock[bestId];
    const L = clue[b];
    if (isRow) {
      const base = idx * this.W;
      for (let c = 0; c < n; c++) lineBuf[c] = this.grid[base + c];
    } else {
      for (let r = 0; r < n; r++) lineBuf[r] = this.grid[r * this.W + idx];
    }
    const res = solveLine(n, clue, lineBuf);
    if (!res.ok) return false;
    const cnt = startsCnt[b];
    const starts = new Int32Array(cnt);
    for (let t = 0; t < cnt; t++) starts[t] = startsPos[b * MAXN + t];

    for (let t = 0; t < cnt; t++) {
      const s = starts[t];
      const saved = this.grid;
      const next = new Puzzle(this.W, this.H, this.rowClues, this.colClues);
      next.grid = saved.slice();
      next.nodes = this.nodes;
      next.exhausted = this.exhausted;
      // Apply "block b starts at s": block cells filled, neighbours empty.
      if (isRow) {
        const base = idx * this.W;
        for (let c = s; c < s + L; c++) next.grid[base + c] = FILLED;
        if (s > 0) next.grid[base + s - 1] = EMPTY;
        if (s + L < this.W) next.grid[base + s + L] = EMPTY;
      } else {
        for (let r = s; r < s + L; r++) next.grid[r * this.W + idx] = FILLED;
        if (s > 0) next.grid[(s - 1) * this.W + idx] = EMPTY;
        if (s + L < this.H) next.grid[(s + L) * this.W + idx] = EMPTY;
      }
      // The parent grid was already at a fixpoint: only the branched line and
      // the crossing lines of its changed cells can be affected, so enqueue
      // just those (re-solving every line at each node was far too slow).
      if (isRow) {
        next.enqueue(idx);
        for (let c = s; c < s + L; c++) next.enqueue(this.H + c);
        if (s > 0) next.enqueue(this.H + s - 1);
        if (s + L < this.W) next.enqueue(this.H + s + L);
      } else {
        next.enqueue(this.H + idx);
        for (let r = s; r < s + L; r++) next.enqueue(r);
        if (s > 0) next.enqueue(s - 1);
        if (s + L < this.H) next.enqueue(s + L);
      }
      if (next.search(budget, depth + 1)) {
        this.grid = next.grid;
        this.nodes = next.nodes;
        this.exhausted = next.exhausted;
        return true;
      }
      this.nodes = next.nodes;
      this.exhausted = this.exhausted || next.exhausted;
      if (this.exhausted && budget.used > budget.limit) return false;
    }
    return false;
  }

  solve(budget) {
    for (let id = 0; id < this.nLines; id++) this.enqueue(id);
    const ok = this.search(budget, 0);
    return ok;
  }

  toText() {
    const lines = [];
    for (let r = 0; r < this.H; r++) {
      let s = '';
      const base = r * this.W;
      for (let c = 0; c < this.W; c++) s += this.grid[base + c] === FILLED ? '#' : '.';
      lines.push(s);
    }
    return lines.join('\n') + '\n';
  }
}

// ---- main: read every instance, solve it, write its answer ----
function parseClue(line) {
  const t = (line ?? '').trim();
  if (t === '' || t === '0') return [];
  return t.split(/\s+/).map(Number);
}

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  // Deterministic work budgets, counted in search nodes (never wall-clock).
  // Global cap keeps the whole set well inside the 60 s wall budget on a
  // slower grader; the per-puzzle cap stops one hard puzzle from starving
  // the rest (i006 needs ~12k nodes, so the per-puzzle cap must exceed that).
  const budget = { limit: 32000, used: 0 };
  const PER_PUZZLE = 15000;
  const GLOBAL = 32000;
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
    const lines = text.split('\n');
    const [W, H] = lines[0].split(' ').map(Number);
    const rowClues = [];
    const colClues = [];
    for (let r = 0; r < H; r++) rowClues.push(parseClue(lines[1 + r]));
    for (let c = 0; c < W; c++) colClues.push(parseClue(lines[1 + H + c]));
    const puzzle = new Puzzle(W, H, rowClues, colClues);
    budget.limit = Math.min(GLOBAL, budget.used + PER_PUZZLE);
    const solved = puzzle.solve(budget);
    const outDir = join(outputDir, id);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(join(outDir, 'solution.txt'), puzzle.toText());
    console.error(
      `${id} ${W}x${H} solved=${solved} nodes=${puzzle.nodes} ` +
        `exhausted=${puzzle.exhausted} budgetUsed=${budget.used}`,
    );
  }
}

main();
