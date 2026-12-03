import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
// Nonogram solver: exact line DP propagation + probing + DFS, deterministic work budgets (line-solve counts).
const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

// ---- allocation-free exact line solver (scratch buffers shared by all calls) ----
const _eb = new Int32Array(256), _fb = new Int32Array(256);
const _fwd = new Uint8Array(65 * 256), _bwd = new Uint8Array(65 * 256);
const _canE = new Uint8Array(256), _fillMark = new Int32Array(256);

function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length, k = clue.length;
  _eb[0] = 0; _fb[0] = 0;
  for (let i = 0; i < L; i++) {
    _eb[i + 1] = _eb[i] + (line[i] === EMPTY ? 1 : 0);
    _fb[i + 1] = _fb[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noE = (a: number, b: number) => _eb[b] - _eb[a] === 0;
  const noF = (a: number, b: number) => _fb[b] - _fb[a] === 0;
  const W1 = L + 1, W2 = L + 2;
  for (let i = 0; i <= L; i++) _fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!, base = j * W1;
    _fwd[base + 0] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = _fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noE(s, i)) {
        if (j === 1) ok = _fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && _fwd[(j - 1) * W1 + s - 1] === 1;
      }
      _fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (_fwd[k * W1 + L] !== 1) return false;
  for (let i = 0; i <= L; i++) _bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!, base = j * W2;
    _bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && _bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noE(i, e)) {
        if (j === k - 1) ok = _bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && _bwd[(j + 1) * W2 + e + 1] === 1;
      }
      _bwd[base + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) { _canE[c] = 0; _fillMark[c] = 0; }
  _fillMark[L] = 0;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (_fwd[j * W1 + c] === 1 && _bwd[j * W2 + c + 1] === 1) { _canE[c] = 1; break; }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? _fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && _fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? _bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && _bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      _fillMark[s]++; _fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += _fillMark[c];
    const f = run > 0, e = _canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

interface Puzzle { width: number; height: number; rows: number[][]; cols: number[][] }

class Solver {
  p: Puzzle; W: number; H: number;
  grid: Int8Array; trail: Int32Array; trailLen = 0;
  rowDirty: Uint8Array; colDirty: Uint8Array;
  rowBuf: Int8Array; rowOut: Int8Array;
  work = 0; nodes = 0;
  constructor(p: Puzzle) {
    this.p = p; this.W = p.width; this.H = p.height;
    this.grid = new Int8Array(this.W * this.H);
    this.trail = new Int32Array(this.W * this.H + 8);
    this.rowDirty = new Uint8Array(this.H); this.colDirty = new Uint8Array(this.W);
    this.rowBuf = new Int8Array(Math.max(this.W, this.H));
    this.rowOut = new Int8Array(Math.max(this.W, this.H));
  }
  setCell(i: number, v: number) {
    if (this.grid[i] === UNKNOWN) { this.grid[i] = v; this.trail[this.trailLen++] = i; }
    this.rowDirty[(i / this.W) | 0] = 1;
    this.colDirty[i % this.W] = 1;
  }
  undo(mark: number) { while (this.trailLen > mark) { const i = this.trail[--this.trailLen]!; this.grid[i] = UNKNOWN; } }
  propagate(budget: number): string {
    const { W, H, p } = this;
    const grid = this.grid, rb = this.rowBuf, ro = this.rowOut;
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!this.rowDirty[y]) continue;
        this.rowDirty[y] = 0;
        let unk = 0;
        for (let x = 0; x < W; x++) { rb[x] = grid[y * W + x]!; if (rb[x] === UNKNOWN) unk++; }
        if (unk === 0) continue;
        if (++this.work > budget) return 'stuck';
        if (!solveLine(rb.subarray(0, W), p.rows[y]!, ro)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (ro[x] !== rb[x]) {
            const i = y * W + x;
            if (grid[i] === UNKNOWN) { grid[i] = ro[x]!; this.trail[this.trailLen++] = i; }
            this.colDirty[x] = 1; more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!this.colDirty[x]) continue;
        this.colDirty[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) { rb[y] = grid[y * W + x]!; if (rb[y] === UNKNOWN) unk++; }
        if (unk === 0) continue;
        if (++this.work > budget) return 'stuck';
        if (!solveLine(rb.subarray(0, H), p.cols[x]!, ro)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (ro[y] !== rb[y]) {
            const i = y * W + x;
            if (grid[i] === UNKNOWN) { grid[i] = ro[y]!; this.trail[this.trailLen++] = i; }
            this.rowDirty[y] = 1; more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify() ? 'solved' : 'contradiction';
  }
  verify(): boolean {
    const { W, H, p } = this;
    const same = (a: number[], b: number[]) => a.length === b.length && a.every((v, i) => v === b[i]);
    const clueOf = (cells: Int8Array) => { const o: number[] = []; let r = 0; for (const c of cells) { if (c === FILLED) r++; else if (r) { o.push(r); r = 0; } } if (r) o.push(r); return o; };
    for (let y = 0; y < H; y++) if (!same(clueOf(this.grid.subarray(y * W, (y + 1) * W)), p.rows[y]!)) return false;
    for (let x = 0; x < W; x++) { const col = new Int8Array(H); for (let y = 0; y < H; y++) col[y] = this.grid[y * W + x]!; if (!same(clueOf(col), p.cols[x]!)) return false; }
    return true;
  }
  unknowns(): number { let n = 0; for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) n++; return n; }
  trial(cell: number, v: number, budget: number) {
    const mark = this.trailLen;
    const sRD = this.rowDirty.slice(), sCD = this.colDirty.slice();
    this.setCell(cell, v);
    const st = this.propagate(budget);
    const cells: number[] = [], vals: number[] = [];
    for (let t = mark; t < this.trailLen; t++) { const i = this.trail[t]!; cells.push(i); vals.push(this.grid[i]!); }
    this.undo(mark);
    this.rowDirty.set(sRD); this.colDirty.set(sCD);
    return { status: st, cells, vals };
  }
  probe(budget: number): string {
    let st = this.propagate(budget);
    if (st !== 'stuck') return st;
    for (let moved = true; moved;) {
      moved = false;
      const snapshot: number[] = [];
      for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) snapshot.push(i);
      for (const cell of snapshot) {
        if (this.grid[cell] !== UNKNOWN) continue;
        if (this.work > budget) return 'stuck';
        const a = this.trial(cell, FILLED, budget);
        if (a.status === 'solved') { this.setCell(cell, FILLED); return this.propagate(budget); }
        const b = this.trial(cell, EMPTY, budget);
        if (b.status === 'solved' && a.status === 'contradiction') { this.setCell(cell, EMPTY); return this.propagate(budget); }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.status === 'contradiction') {
          this.setCell(cell, EMPTY);
          for (let t = 0; t < b.cells.length; t++) if (this.grid[b.cells[t]!] === UNKNOWN) this.setCell(b.cells[t]!, b.vals[t]!);
          changed = true;
        } else if (b.status === 'contradiction') {
          this.setCell(cell, FILLED);
          for (let t = 0; t < a.cells.length; t++) if (this.grid[a.cells[t]!] === UNKNOWN) this.setCell(a.cells[t]!, a.vals[t]!);
          changed = true;
        } else {
          const mapB = new Map<number, number>();
          for (let t = 0; t < b.cells.length; t++) mapB.set(b.cells[t]!, b.vals[t]!);
          for (let t = 0; t < a.cells.length; t++) {
            const bv = mapB.get(a.cells[t]!);
            if (bv !== undefined && bv === a.vals[t] && this.grid[a.cells[t]!] === UNKNOWN) { this.setCell(a.cells[t]!, bv); changed = true; }
          }
        }
        if (changed) {
          moved = true;
          st = this.propagate(budget);
          if (st !== 'stuck') return st;
        }
      }
    }
    return 'stuck';
  }
  branchCell(): number {
    const { W, H } = this;
    let best = -1, bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0, first = -1;
      for (let x = 0; x < W; x++) if (this.grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0, first = -1;
      for (let y = 0; y < H; y++) if (this.grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    return best;
  }
  dfs(budget: number, nodeCap: number): boolean {
    if (this.work > budget || this.nodes > nodeCap) return false;
    const cell = this.branchCell();
    if (cell < 0) return this.verify();
    for (const v of [FILLED, EMPTY]) {
      const mark = this.trailLen;
      const sRD = this.rowDirty.slice(), sCD = this.colDirty.slice();
      this.nodes++;
      this.setCell(cell, v);
      const st = this.propagate(budget);
      if (st === 'solved') return true;
      if (st === 'stuck' && this.dfs(budget, nodeCap)) return true;
      this.undo(mark);
      this.rowDirty.set(sRD); this.colDirty.set(sCD);
      if (this.work > budget || this.nodes > nodeCap) return false;
    }
    return false;
  }
  // full cascade; returns true if grid holds a verified solution
  solve(workBudget: number, nodeCap: number): boolean {
    this.rowDirty.fill(1); this.colDirty.fill(1);
    let st = this.propagate(workBudget);
    if (st === 'stuck') st = this.probe(workBudget);
    if (st === 'solved') return true;
    if (st !== 'stuck') return false;
    return this.dfs(workBudget, nodeCap);
  }
}

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number) as [number, number];
  const clue = (l: string) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width, height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// Deterministic budgets, counted in line solves (never the clock): the whole set stays far inside the
// 60 s wall limit, and two runs of this program on the same input are byte-identical.
const PER_PUZZLE_WORK = 280_000;
const PER_PUZZLE_NODES = 120_000;
const GLOBAL_WORK = 1_300_000;

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
let globalWork = 0;
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle);
  const budget = Math.min(PER_PUZZLE_WORK, Math.max(0, GLOBAL_WORK - globalWork));
  const solved = budget > 0 ? solver.solve(budget, PER_PUZZLE_NODES) : false;
  globalWork += solver.work;
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += solver.grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
  if (!solved && solver.work === 0) { /* still wrote a format-valid grid */ }
}
