import { mkdirSync, readdirSync, readFileSync, renameSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNK = 0;
const FIL = 1;
const EMP = 2;

interface LineMeta {
  len: number;
  clues: Int32Array;
  k: number;
  minPref: Int32Array;
  slack: number;
}

interface Puzzle {
  id: string;
  w: number;
  h: number;
  rows: LineMeta[];
  cols: LineMeta[];
}

interface LineGe {
  bases: Int32Array;
  lo: Int32Array;
  hi: Int32Array;
}

interface Ledger {
  dUsed: number;
  dCap: number;
}

function makeLineMeta(len: number, raw: number[]): LineMeta {
  const k = raw.length;
  const clues = Int32Array.from(raw);
  const minPref = new Int32Array(k + 1);
  for (let j = 0; j < k; j++) minPref[j + 1] = minPref[j] + clues[j] + 1;
  const slack = k === 0 ? len : len + 1 - minPref[k];
  return { len, clues, k, minPref, slack };
}

function parsePuzzle(id: string, text: string): { puzzle: Puzzle | null; w: number; h: number } {
  const lines = text.trim().split(/\r?\n/);
  if (lines.length === 0) return { puzzle: null, w: 0, h: 0 };
  const dims = lines[0].trim().split(/\s+/).map(Number);
  const w = dims[0];
  const h = dims[1];
  if (!(w > 0 && h > 0) || !Number.isInteger(w) || !Number.isInteger(h)) return { puzzle: null, w: 0, h: 0 };
  if (lines.length < 1 + h + w) return { puzzle: null, w, h };
  const parseClue = (s: string): number[] => {
    const t = s.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: LineMeta[] = [];
  for (let y = 0; y < h; y++) rows.push(makeLineMeta(w, parseClue(lines[1 + y])));
  const cols: LineMeta[] = [];
  for (let x = 0; x < w; x++) cols.push(makeLineMeta(h, parseClue(lines[1 + h + x])));
  return { puzzle: { id, w, h, rows, cols }, w, h };
}

class DPEngine {
  p: Puzzle;
  w: number;
  h: number;
  n: number;
  numLines: number;
  grid: Uint8Array;
  trail: Int32Array;
  trailLen: number;
  lineUnk: Int32Array;
  lineBuf: Uint8Array;
  outBuf: Uint8Array;
  empPref: Int32Array;
  filPref: Int32Array;
  canE: Uint8Array;
  diffF: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  q: Int32Array;
  qMask: number;
  inQ: Uint8Array;
  p1Idx: Int32Array;
  p1Val: Uint8Array;
  need: Uint8Array;
  hadGain: Uint8Array;
  work: number;
  ledger: Ledger;
  dCap: number;
  dHit: boolean;
  rowLo: Int32Array[];
  rowHi: Int32Array[];
  colLo: Int32Array[];
  colHi: Int32Array[];

  constructor(p: Puzzle, ledger: Ledger, dCap: number) {
    this.p = p;
    this.w = p.w;
    this.h = p.h;
    this.n = p.w * p.h;
    this.numLines = p.h + p.w;
    this.grid = new Uint8Array(this.n);
    this.trail = new Int32Array(this.n + 8);
    this.trailLen = 0;
    this.lineUnk = new Int32Array(this.numLines);
    for (let y = 0; y < p.h; y++) this.lineUnk[y] = p.w;
    for (let x = 0; x < p.w; x++) this.lineUnk[p.h + x] = p.h;

    const maxL = Math.max(p.w, p.h);
    let maxS = 16;
    for (let i = 0; i < p.h; i++) {
      const m = p.rows[i];
      const sz = (m.k + 1) * (m.slack + 1);
      if (sz > maxS) maxS = sz;
    }
    for (let i = 0; i < p.w; i++) {
      const m = p.cols[i];
      const sz = (m.k + 1) * (m.slack + 1);
      if (sz > maxS) maxS = sz;
    }

    this.lineBuf = new Uint8Array(maxL + 2);
    this.outBuf = new Uint8Array(maxL + 1);
    this.empPref = new Int32Array(maxL + 2);
    this.filPref = new Int32Array(maxL + 2);
    this.canE = new Uint8Array(maxL + 1);
    this.diffF = new Int32Array(maxL + 2);
    this.fwd = new Uint8Array(maxS);
    this.bwd = new Uint8Array(maxS);

    let qCap = 256;
    while (qCap <= this.numLines + 1) qCap <<= 1;
    this.q = new Int32Array(qCap);
    this.qMask = qCap - 1;
    this.inQ = new Uint8Array(this.numLines);

    this.p1Idx = new Int32Array(this.n);
    this.p1Val = new Uint8Array(this.n);
    this.need = new Uint8Array(this.n).fill(1);
    this.hadGain = new Uint8Array(this.n);
    this.work = 0;
    this.ledger = ledger;
    this.dCap = dCap;
    this.dHit = false;
    this.rowLo = p.rows.map((m) => new Int32Array(m.k));
    this.rowHi = p.rows.map((m) => new Int32Array(m.k));
    this.colLo = p.cols.map((m) => new Int32Array(m.k));
    this.colHi = p.cols.map((m) => new Int32Array(m.k));
  }

  assign(idx: number, v: number): boolean {
    if (this.grid[idx] !== UNK) return this.grid[idx] === v;
    this.grid[idx] = v;
    this.trail[this.trailLen++] = idx;
    const y = (idx / this.w) | 0;
    this.lineUnk[y]--;
    this.lineUnk[this.h + idx - y * this.w]--;
    return true;
  }

  undo(mark: number): void {
    const g = this.grid;
    const tr = this.trail;
    const w = this.w;
    const h = this.h;
    const lu = this.lineUnk;
    while (this.trailLen > mark) {
      const idx = tr[--this.trailLen];
      g[idx] = UNK;
      const y = (idx / w) | 0;
      lu[y]++;
      lu[h + idx - y * w]++;
    }
  }

  loadLine(lid: number): void {
    const buf = this.lineBuf;
    const g = this.grid;
    const w = this.w;
    const h = this.h;
    if (lid < h) {
      const b = lid * w;
      for (let x = 0; x < w; x++) buf[x] = g[b + x];
    } else {
      const x = lid - h;
      for (let y = 0; y < h; y++) buf[y] = g[y * w + x];
    }
  }

  verifyLine(m: LineMeta): boolean {
    const lb = this.lineBuf;
    let j = 0;
    let run = 0;
    for (let i = 0; i < m.len; i++) {
      if (lb[i] === FIL) run++;
      else if (run > 0) {
        if (j >= m.k || m.clues[j++] !== run) return false;
        run = 0;
      }
    }
    if (run > 0 && (j >= m.k || m.clues[j++] !== run)) return false;
    return j === m.k;
  }

  dExhausted(): boolean {
    return this.work >= this.dCap || this.ledger.dUsed >= this.ledger.dCap;
  }

  solveLine(m: LineMeta, outLo: Int32Array | null = null, outHi: Int32Array | null = null): boolean {
    this.work++;
    this.ledger.dUsed++;
    const { len: L, clues, k, minPref, slack } = m;
    const lineBuf = this.lineBuf;
    const outBuf = this.outBuf;
    const empPref = this.empPref;
    const filPref = this.filPref;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const canE = this.canE;
    const diffF = this.diffF;

    if (k === 0) {
      for (let i = 0; i < L; i++) {
        if (lineBuf[i] === FIL) return false;
        outBuf[i] = EMP;
      }
      return true;
    }

    lineBuf[L] = EMP;
    empPref[0] = 0;
    filPref[0] = 0;
    for (let i = 0; i < L; i++) {
      empPref[i + 1] = empPref[i] + (lineBuf[i] === EMP ? 1 : 0);
      filPref[i + 1] = filPref[i] + (lineBuf[i] === FIL ? 1 : 0);
    }

    const S = slack + 1;
    for (let s = 0; s < S; s++) fwd[s] = filPref[s] === 0 ? 1 : 0;

    for (let j = 1; j <= k; j++) {
      const len = clues[j - 1];
      const pC = minPref[j];
      const pP = minPref[j - 1];
      const rO = j * S;
      const pO = (j - 1) * S;
      let po = 0;
      for (let s = 0; s < S; s++) {
        const i = pC + s;
        let ok = po && lineBuf[i - 1] !== FIL ? 1 : 0;
        if (!ok && fwd[pO + s]) {
          const st = pP + s;
          const en = st + len;
          if (lineBuf[en] !== FIL && empPref[en] === empPref[st]) ok = 1;
        }
        fwd[rO + s] = ok;
        po = ok;
      }
    }
    if (!fwd[k * S + slack]) return false;

    for (let i = 0; i < L; i++) {
      canE[i] = 0;
      diffF[i] = 0;
    }
    diffF[L] = 0;

    const lO = k * S;
    const pL = minPref[k];
    for (let s = slack; s >= 0; s--) {
      const i = pL + s;
      bwd[lO + s] = i >= L || filPref[L] === filPref[i] ? 1 : 0;
      if (s < slack && i < L && lineBuf[i] !== FIL && fwd[lO + s] && bwd[lO + s + 1]) canE[i] = 1;
    }

    for (let j = k - 1; j >= 0; j--) {
      const len = clues[j];
      const pC = minPref[j];
      const rO = j * S;
      const nO = (j + 1) * S;
      let ro = 0;
      let lo = slack;
      let hi = 0;
      for (let s = slack; s >= 0; s--) {
        const i = pC + s;
        const cs = ro && lineBuf[i] !== FIL ? 1 : 0;
        const en = i + len;
        const cb = bwd[nO + s] && lineBuf[en] !== FIL && empPref[en] === empPref[i] ? 1 : 0;
        const ok = cs | cb;
        bwd[rO + s] = ok;
        ro = ok;
        if (ok && fwd[rO + s]) {
          if (cs && i < L) canE[i] = 1;
          if (cb) {
            diffF[i]++;
            diffF[en]--;
            if (en < L) canE[en] = 1;
            if (s < lo) lo = s;
            if (s > hi) hi = s;
          }
        }
      }
      if (outLo !== null && outHi !== null) {
        outLo[j] = lo;
        outHi[j] = hi;
      }
    }

    let cov = 0;
    for (let i = 0; i < L; i++) {
      cov += diffF[i];
      const f = cov > 0;
      const e = canE[i] !== 0;
      if (!f && !e) return false;
      outBuf[i] = f && e ? UNK : f ? FIL : EMP;
    }
    return true;
  }

  propagate(seeds: number[] | null, maxWork: number): number {
    const q = this.q;
    const mask = this.qMask;
    const inQ = this.inQ;
    const w = this.w;
    const h = this.h;
    const g = this.grid;
    const outBuf = this.outBuf;
    let hd = 0;
    let tl = 0;

    if (seeds === null) {
      for (let i = 0; i < this.numLines; i++) {
        q[tl++] = i;
        inQ[i] = 1;
      }
    } else {
      for (let k = 0; k < seeds.length; k++) {
        const lid = seeds[k];
        if (!inQ[lid]) {
          q[tl] = lid;
          tl = (tl + 1) & mask;
          inQ[lid] = 1;
        }
      }
    }

    while (hd !== tl) {
      const lid = q[hd];
      hd = (hd + 1) & mask;
      inQ[lid] = 0;
      const m = lid < h ? this.p.rows[lid] : this.p.cols[lid - h];
      this.loadLine(lid);
      if (this.lineUnk[lid] === 0) {
        if (!this.verifyLine(m)) {
          while (hd !== tl) {
            inQ[q[hd]] = 0;
            hd = (hd + 1) & mask;
          }
          return -1;
        }
        continue;
      }
      if (this.work >= maxWork || this.work >= this.dCap || this.ledger.dUsed >= this.ledger.dCap) {
        if (this.work >= this.dCap || this.ledger.dUsed >= this.ledger.dCap) this.dHit = true;
        while (hd !== tl) {
          inQ[q[hd]] = 0;
          hd = (hd + 1) & mask;
        }
        return -2;
      }
      if (!this.solveLine(m)) {
        while (hd !== tl) {
          inQ[q[hd]] = 0;
          hd = (hd + 1) & mask;
        }
        return -1;
      }
      if (lid < h) {
        const b = lid * w;
        for (let x = 0; x < w; x++) {
          if (outBuf[x] !== UNK && g[b + x] === UNK) {
            this.assign(b + x, outBuf[x]);
            const cl = h + x;
            if (!inQ[cl]) {
              q[tl] = cl;
              tl = (tl + 1) & mask;
              inQ[cl] = 1;
            }
          }
        }
      } else {
        const x = lid - h;
        for (let y = 0; y < h; y++) {
          if (outBuf[y] !== UNK && g[y * w + x] === UNK) {
            this.assign(y * w + x, outBuf[y]);
            if (!inQ[y]) {
              q[tl] = y;
              tl = (tl + 1) & mask;
              inQ[y] = 1;
            }
          }
        }
      }
    }
    return this.trailLen === this.n ? 1 : 0;
  }

  markFrom(mk: number): void {
    const w = this.w;
    const h = this.h;
    const g = this.grid;
    const need = this.need;
    const tr = this.trail;
    for (let t = mk; t < this.trailLen; t++) {
      const idx = tr[t];
      const y = (idx / w) | 0;
      const x = idx - y * w;
      const b = y * w;
      for (let xx = 0; xx < w; xx++) if (g[b + xx] === UNK) need[b + xx] = 1;
      for (let yy = 0; yy < h; yy++) if (g[yy * w + x] === UNK) need[yy * w + x] = 1;
    }
    for (let i = 0; i < this.n; i++) if (this.hadGain[i] && g[i] === UNK) need[i] = 1;
  }

  runFP1(budgetAdd: number): number {
    const remGlobal = this.ledger.dCap - this.ledger.dUsed;
    const remTask = this.dCap - this.work;
    const allow = Math.min(budgetAdd, remGlobal, remTask);
    if (allow <= 0) {
      if (remGlobal <= 0 || remTask <= 0) this.dHit = true;
      return this.dHit ? -2 : 0;
    }
    const maxWork = this.work + allow;
    const r0 = this.propagate(null, maxWork);
    if (r0 === 1 || r0 === -1) return r0;
    if (r0 === -2) return this.dHit ? -2 : 0;
    const n = this.n;
    const w = this.w;
    const h = this.h;
    const g = this.grid;
    const need = this.need;
    const p1Idx = this.p1Idx;
    const p1Val = this.p1Val;

    while (this.work < maxWork && this.trailLen < n) {
      let moved = false;
      for (let cell = 0; cell < n && this.work < maxWork; cell++) {
        if (!need[cell] || g[cell] !== UNK) {
          need[cell] = 0;
          continue;
        }
        need[cell] = 0;
        const y = (cell / w) | 0;
        const x = cell - y * w;
        const seed = [y, h + x];
        const mk = this.trailLen;

        this.assign(cell, FIL);
        const r1 = this.propagate(seed, maxWork);
        if (r1 === 1) return 1;
        if (r1 === -2) {
          this.undo(mk);
          return this.dHit ? -2 : 0;
        }
        if (r1 === -1) {
          this.undo(mk);
          this.assign(cell, EMP);
          const rf = this.propagate(seed, maxWork);
          if (rf === 1 || rf === -1) return rf;
          if (rf === -2) return this.dHit ? -2 : 0;
          this.markFrom(mk);
          moved = true;
          continue;
        }
        const n1 = this.trailLen - mk - 1;
        for (let i = 0; i < n1; i++) {
          const id = this.trail[mk + 1 + i];
          p1Idx[i] = id;
          p1Val[i] = g[id];
        }
        this.undo(mk);

        this.assign(cell, EMP);
        const r2 = this.propagate(seed, maxWork);
        if (r2 === 1) return 1;
        if (r2 === -2) {
          this.undo(mk);
          return this.dHit ? -2 : 0;
        }
        if (r2 === -1) {
          this.undo(mk);
          this.assign(cell, FIL);
          const rf = this.propagate(seed, maxWork);
          if (rf === 1 || rf === -1) return rf;
          if (rf === -2) return this.dHit ? -2 : 0;
          this.markFrom(mk);
          moved = true;
          continue;
        }
        const n2 = this.trailLen - mk - 1;
        const com: number[] = [];
        for (let i = 0; i < n1; i++) {
          if (g[p1Idx[i]] === p1Val[i]) com.push(p1Idx[i], p1Val[i]);
        }
        this.undo(mk);

        if (com.length > 0) {
          const sd: number[] = [];
          for (let i = 0; i < com.length; i += 2) {
            const ci = com[i];
            if (g[ci] === UNK) {
              this.assign(ci, com[i + 1]);
              const cy = (ci / w) | 0;
              sd.push(cy, h + ci - cy * w);
            }
          }
          const rc = this.propagate(sd, maxWork);
          if (rc === 1 || rc === -1) return rc;
          if (rc === -2) return this.dHit ? -2 : 0;
          this.markFrom(mk);
          moved = true;
        } else if (n1 > 0 || n2 > 0) {
          this.hadGain[cell] = 1;
        }
      }
      if (!moved) break;
    }
    if (this.trailLen === n) return 1;
    if (this.dExhausted()) {
      this.dHit = true;
      return -2;
    }
    return 0;
  }

  extractBounds(): number {
    for (let y = 0; y < this.h; y++) {
      if (this.dExhausted()) {
        this.dHit = true;
        return -2;
      }
      this.loadLine(y);
      if (!this.solveLine(this.p.rows[y], this.rowLo[y], this.rowHi[y])) return -1;
    }
    for (let x = 0; x < this.w; x++) {
      if (this.dExhausted()) {
        this.dHit = true;
        return -2;
      }
      this.loadLine(this.h + x);
      if (!this.solveLine(this.p.cols[x], this.colLo[x], this.colHi[x])) return -1;
    }
    return 0;
  }
}

class CDCL {
  nVars: number;
  nLits: number;
  assigns: Int8Array;
  level: Int32Array;
  reason: Int32Array;
  reasonLit: Int32Array;
  savedPhase: Int8Array;
  trail: Int32Array;
  trailHead: number;
  qHead: number;
  trailLim: Int32Array;
  decLevel: number;
  arena: Int32Array;
  arenaPos: number;
  learntRefs: number[];
  bin: number[][];
  watches: number[][];
  activity: Float64Array;
  varInc: number;
  heap: Int32Array;
  heapPos: Int32Array;
  heapSize: number;
  seen: Uint8Array;
  toClear: Int32Array;
  learntBuf: Int32Array;
  redStack: Int32Array;
  redSeen: Int32Array;
  lbdMark: Int32Array;
  lbdStamp: number;
  ok: boolean;
  conflicts: number;
  learntCount: number;
  conflCid: number;
  conflA: number;
  conflB: number;
  nextReduce: number;
  fastLbd: number;
  slowLbd: number;
  confSinceRest: number;
  lastInprocTrail: number;

  constructor(numVars: number) {
    this.nVars = numVars;
    this.nLits = numVars * 2;
    this.assigns = new Int8Array(numVars);
    this.level = new Int32Array(numVars);
    this.reason = new Int32Array(numVars).fill(-1);
    this.reasonLit = new Int32Array(numVars);
    this.savedPhase = new Int8Array(numVars);
    this.trail = new Int32Array(numVars);
    this.trailHead = 0;
    this.qHead = 0;
    this.trailLim = new Int32Array(numVars + 1);
    this.decLevel = 0;
    this.arena = new Int32Array(1 << 19);
    this.arenaPos = 0;
    this.learntRefs = [];
    this.bin = Array.from({ length: this.nLits }, () => []);
    this.watches = Array.from({ length: this.nLits }, () => []);
    this.activity = new Float64Array(numVars);
    this.varInc = 1.0;
    this.heap = new Int32Array(numVars);
    this.heapPos = new Int32Array(numVars);
    this.heapSize = numVars;
    for (let v = 0; v < numVars; v++) {
      this.heap[v] = v;
      this.heapPos[v] = v;
    }
    this.seen = new Uint8Array(numVars);
    this.toClear = new Int32Array(numVars);
    this.learntBuf = new Int32Array(numVars);
    this.redStack = new Int32Array(numVars);
    this.redSeen = new Int32Array(numVars);
    this.lbdMark = new Int32Array(numVars + 2);
    this.lbdStamp = 0;
    this.ok = true;
    this.conflicts = 0;
    this.learntCount = 0;
    this.conflCid = -1;
    this.conflA = 0;
    this.conflB = 0;
    this.nextReduce = 4000;
    this.fastLbd = 0;
    this.slowLbd = 0;
    this.confSinceRest = 0;
    this.lastInprocTrail = 0;
  }

  ensureArena(need: number): void {
    if (this.arenaPos + need <= this.arena.length) return;
    let nl = this.arena.length;
    while (nl < this.arenaPos + need) nl <<= 1;
    const na = new Int32Array(nl);
    na.set(this.arena);
    this.arena = na;
  }

  allocClause(lits: ArrayLike<number>, len: number, lbd: number, isLearnt: boolean): number {
    this.ensureArena(len + 3);
    const ref = this.arenaPos;
    const a = this.arena;
    a[ref] = len;
    a[ref + 1] = lbd;
    a[ref + 2] = isLearnt ? 1 : 0;
    for (let i = 0; i < len; i++) a[ref + 3 + i] = lits[i];
    this.arenaPos += len + 3;
    return ref;
  }

  enqueue(lit: number, rRef: number, rLit: number): boolean {
    const v = lit >> 1;
    const val = (lit & 1) ? -1 : 1;
    const cur = this.assigns[v];
    if (cur !== 0) return cur === val;
    this.assigns[v] = val;
    this.savedPhase[v] = val;
    this.level[v] = this.decLevel;
    this.reason[v] = rRef;
    this.reasonLit[v] = rLit;
    this.trail[this.trailHead++] = lit;
    return true;
  }

  addClause(lits: number[]): void {
    if (!this.ok) return;
    const len = lits.length;
    if (len === 0) {
      this.ok = false;
      return;
    }
    if (len === 1) {
      if (!this.enqueue(lits[0], -1, 0)) this.ok = false;
      return;
    }
    if (len === 2) {
      const a = lits[0];
      const b = lits[1];
      if (a === b) {
        if (!this.enqueue(a, -1, 0)) this.ok = false;
        return;
      }
      if (a === (b ^ 1)) return;
      this.bin[a ^ 1].push(b);
      this.bin[b ^ 1].push(a);
      return;
    }
    const ref = this.allocClause(lits, len, 0, false);
    this.watches[lits[0] ^ 1].push(lits[1], ref);
    this.watches[lits[1] ^ 1].push(lits[0], ref);
  }

  siftUp(i: number): void {
    const h = this.heap;
    const pos = this.heapPos;
    const act = this.activity;
    const v = h[i];
    const av = act[v];
    while (i > 0) {
      const p = (i - 1) >> 1;
      const pv = h[p];
      const ap = act[pv];
      if (av < ap || (av === ap && v > pv)) break;
      h[i] = pv;
      pos[pv] = i;
      i = p;
    }
    h[i] = v;
    pos[v] = i;
  }

  siftDown(i: number): void {
    const h = this.heap;
    const pos = this.heapPos;
    const act = this.activity;
    const sz = this.heapSize;
    const v = h[i];
    const av = act[v];
    while (true) {
      let c = (i << 1) + 1;
      if (c >= sz) break;
      let cv = h[c];
      let ac = act[cv];
      if (c + 1 < sz) {
        const rv = h[c + 1];
        const ar = act[rv];
        if (ar > ac || (ar === ac && rv < cv)) {
          c++;
          cv = rv;
          ac = ar;
        }
      }
      if (ac < av || (ac === av && cv > v)) break;
      h[i] = cv;
      pos[cv] = i;
      i = c;
    }
    h[i] = v;
    pos[v] = i;
  }

  heapInsert(v: number): void {
    if (this.heapPos[v] >= 0) return;
    const i = this.heapSize++;
    this.heap[i] = v;
    this.heapPos[v] = i;
    this.siftUp(i);
  }

  heapPop(): number {
    const v = this.heap[0];
    this.heapPos[v] = -1;
    const last = this.heap[--this.heapSize];
    if (this.heapSize > 0) {
      this.heap[0] = last;
      this.heapPos[last] = 0;
      this.siftDown(0);
    }
    return v;
  }

  bumpVar(v: number, mult = 1): void {
    const act = this.activity;
    const na = act[v] + this.varInc * mult;
    act[v] = na;
    if (na > 1e100) {
      for (let i = 0; i < this.nVars; i++) act[i] *= 1e-100;
      this.varInc *= 1e-100;
    }
    const p = this.heapPos[v];
    if (p >= 0) this.siftUp(p);
  }

  propagate(): boolean {
    const assigns = this.assigns;
    const level = this.level;
    const reason = this.reason;
    const reasonLit = this.reasonLit;
    const savedPhase = this.savedPhase;
    const trail = this.trail;
    const bin = this.bin;
    const watches = this.watches;
    const arena = this.arena;
    const dl = this.decLevel;
    let th = this.trailHead;
    let qh = this.qHead;
    let bqh = this.qHead;

    while (qh < th) {
      while (bqh < th) {
        const bp = trail[bqh++];
        const bl = bin[bp];
        for (let i = 0, n = bl.length; i < n; i++) {
          const q = bl[i];
          const qv = q >> 1;
          const a = assigns[qv];
          const qval = (q & 1) ? -1 : 1;
          if (a === -qval) {
            this.trailHead = th;
            this.qHead = qh;
            this.conflCid = -2;
            this.conflA = bp ^ 1;
            this.conflB = q;
            return true;
          }
          if (a === 0) {
            assigns[qv] = qval;
            savedPhase[qv] = qval;
            level[qv] = dl;
            reason[qv] = -2;
            reasonLit[qv] = bp ^ 1;
            trail[th++] = q;
          }
        }
      }
      const p = trail[qh++];
      const ws = watches[p];
      let j = 0;
      const falseLit = p ^ 1;
      for (let i = 0, n = ws.length; i < n; i += 2) {
        const blocker = ws[i];
        const ba = assigns[blocker >> 1];
        if (((blocker & 1) ? -ba : ba) === 1) {
          ws[j++] = blocker;
          ws[j++] = ws[i + 1];
          continue;
        }
        const ref = ws[i + 1];
        if (arena[ref + 2] & 2) continue;
        const clen = arena[ref];
        const base = ref + 3;
        if (arena[base] === falseLit) {
          arena[base] = arena[base + 1];
          arena[base + 1] = falseLit;
        }
        const first = arena[base];
        const fv = first >> 1;
        const fa = assigns[fv];
        const fval = (first & 1) ? -fa : fa;
        if (fval === 1) {
          ws[j++] = first;
          ws[j++] = ref;
          continue;
        }
        let found = false;
        for (let k = 2; k < clen; k++) {
          const lit = arena[base + k];
          const la = assigns[lit >> 1];
          if (((lit & 1) ? -la : la) !== -1) {
            arena[base + 1] = lit;
            arena[base + k] = falseLit;
            watches[lit ^ 1].push(first, ref);
            found = true;
            break;
          }
        }
        if (found) continue;
        ws[j++] = first;
        ws[j++] = ref;
        if (fval === -1) {
          for (let r = i + 2; r < n; r++) ws[j++] = ws[r];
          ws.length = j;
          this.trailHead = th;
          this.qHead = qh;
          this.conflCid = ref;
          return true;
        }
        const fsign = (first & 1) ? -1 : 1;
        assigns[fv] = fsign;
        savedPhase[fv] = fsign;
        level[fv] = dl;
        reason[fv] = ref;
        trail[th++] = first;
      }
      ws.length = j;
    }
    this.trailHead = th;
    this.qHead = qh;
    return false;
  }

  cancelUntil(lvl: number): void {
    if (this.decLevel <= lvl) return;
    const target = this.trailLim[lvl];
    const assigns = this.assigns;
    const reason = this.reason;
    const trail = this.trail;
    for (let i = this.trailHead - 1; i >= target; i--) {
      const v = trail[i] >> 1;
      assigns[v] = 0;
      reason[v] = -1;
      this.heapInsert(v);
    }
    this.trailHead = target;
    this.qHead = target;
    this.decLevel = lvl;
  }

  litRedundant(lit: number, absLvls: number): boolean {
    const stack = this.redStack;
    const rSeen = this.redSeen;
    const seen = this.seen;
    const reason = this.reason;
    const reasonLit = this.reasonLit;
    const level = this.level;
    const arena = this.arena;
    let sp = 0;
    let rTop = 0;
    stack[sp++] = lit;
    while (sp > 0) {
      const v = stack[--sp] >> 1;
      const ref = reason[v];
      if (ref === -1) {
        for (let i = 0; i < rTop; i++) seen[rSeen[i]] = 0;
        return false;
      }
      if (ref === -2) {
        const q = reasonLit[v];
        const qv = q >> 1;
        if (!seen[qv] && level[qv] > 0) {
          if (reason[qv] !== -1 && (absLvls & (1 << (level[qv] & 31)))) {
            seen[qv] = 1;
            rSeen[rTop++] = qv;
            stack[sp++] = q;
          } else {
            for (let i = 0; i < rTop; i++) seen[rSeen[i]] = 0;
            return false;
          }
        }
      } else {
        const clen = arena[ref];
        const base = ref + 3;
        for (let i = 1; i < clen; i++) {
          const q = arena[base + i];
          const qv = q >> 1;
          if (!seen[qv] && level[qv] > 0) {
            if (reason[qv] !== -1 && (absLvls & (1 << (level[qv] & 31)))) {
              seen[qv] = 1;
              rSeen[rTop++] = qv;
              stack[sp++] = q;
            } else {
              for (let i = 0; i < rTop; i++) seen[rSeen[i]] = 0;
              return false;
            }
          }
        }
      }
    }
    for (let i = 0; i < rTop; i++) seen[rSeen[i]] = 0;
    return true;
  }

  analyze(): { lLen: number; btLvl: number; lbd: number } {
    const curLvl = this.decLevel;
    const seen = this.seen;
    const learnt = this.learntBuf;
    const toClear = this.toClear;
    const level = this.level;
    const reason = this.reason;
    const reasonLit = this.reasonLit;
    const arena = this.arena;
    let lLen = 1;
    let tcLen = 0;
    let pathC = 0;
    let p = -1;
    let idx = this.trailHead - 1;
    let ref = this.conflCid;
    let binA = this.conflA;
    const binB = this.conflB;

    while (true) {
      if (ref === -2) {
        let v = binA >> 1;
        if (!seen[v] && level[v] > 0) {
          seen[v] = 1;
          toClear[tcLen++] = v;
          this.bumpVar(v, 1);
          if (level[v] >= curLvl) pathC++;
          else learnt[lLen++] = binA;
        }
        if (p === -1) {
          v = binB >> 1;
          if (!seen[v] && level[v] > 0) {
            seen[v] = 1;
            toClear[tcLen++] = v;
            this.bumpVar(v, 1);
            if (level[v] >= curLvl) pathC++;
            else learnt[lLen++] = binB;
          }
        }
      } else {
        const clen = arena[ref];
        const base = ref + 3;
        if ((arena[ref + 2] & 1) && arena[ref + 1] > 2) {
          const st = ++this.lbdStamp;
          let nlbd = 0;
          for (let i = 0; i < clen; i++) {
            const lv = level[arena[base + i] >> 1];
            if (this.lbdMark[lv] !== st) {
              this.lbdMark[lv] = st;
              nlbd++;
            }
          }
          if (nlbd < arena[ref + 1]) arena[ref + 1] = nlbd;
        }
        for (let i = p === -1 ? 0 : 1; i < clen; i++) {
          const q = arena[base + i];
          const v = q >> 1;
          if (!seen[v] && level[v] > 0) {
            seen[v] = 1;
            toClear[tcLen++] = v;
            this.bumpVar(v, 1);
            if (level[v] >= curLvl) pathC++;
            else learnt[lLen++] = q;
          }
        }
      }
      while (!seen[this.trail[idx] >> 1]) idx--;
      p = this.trail[idx--];
      const pv = p >> 1;
      seen[pv] = 0;
      pathC--;
      if (pathC <= 0) break;
      ref = reason[pv];
      binA = reasonLit[pv];
    }

    learnt[0] = p ^ 1;
    let absLvls = 0;
    for (let i = 1; i < lLen; i++) absLvls |= 1 << (level[learnt[i] >> 1] & 31);
    let j = 1;
    for (let i = 1; i < lLen; i++) {
      const q = learnt[i];
      if (reason[q >> 1] === -1 || !this.litRedundant(q, absLvls)) learnt[j++] = q;
    }
    lLen = j;

    for (let i = 1; i < lLen; i++) {
      const v = learnt[i] >> 1;
      const r = reason[v];
      if (r >= 0) {
        const clen = arena[r];
        const base = r + 3;
        for (let k = 1; k < clen; k++) {
          const rv = arena[base + k] >> 1;
          if (!seen[rv] && level[rv] > 0) {
            seen[rv] = 1;
            toClear[tcLen++] = rv;
            this.bumpVar(rv, 0.5);
          }
        }
      } else if (r === -2) {
        const rv = reasonLit[v] >> 1;
        if (!seen[rv] && level[rv] > 0) {
          seen[rv] = 1;
          toClear[tcLen++] = rv;
          this.bumpVar(rv, 0.5);
        }
      }
    }
    for (let i = 0; i < tcLen; i++) seen[toClear[i]] = 0;

    let btLvl = 0;
    let maxIdx = 1;
    const st = ++this.lbdStamp;
    let lbd = 1;
    for (let i = 1; i < lLen; i++) {
      const lv = level[learnt[i] >> 1];
      if (this.lbdMark[lv] !== st) {
        this.lbdMark[lv] = st;
        lbd++;
      }
      if (lv > btLvl) {
        btLvl = lv;
        maxIdx = i;
      }
    }
    if (lLen > 1 && maxIdx !== 1) {
      const tmp = learnt[1];
      learnt[1] = learnt[maxIdx];
      learnt[maxIdx] = tmp;
    }
    return { lLen, btLvl, lbd };
  }

  reduceDB(): void {
    const arena = this.arena;
    for (let i = 0; i < this.trailHead; i++) {
      const r = this.reason[this.trail[i] >> 1];
      if (r >= 0) arena[r + 2] |= 4;
    }
    const cands: number[] = [];
    const lr = this.learntRefs;
    let keep = 0;
    for (let i = 0; i < lr.length; i++) {
      const ref = lr[i];
      const fl = arena[ref + 2];
      if (fl & 2) continue;
      if (!(fl & 4) && arena[ref + 1] > 3) cands.push(ref);
      lr[keep++] = ref;
    }
    lr.length = keep;
    for (let i = 0; i < this.trailHead; i++) {
      const r = this.reason[this.trail[i] >> 1];
      if (r >= 0) arena[r + 2] &= ~4;
    }
    cands.sort((a, b) => arena[b + 1] - arena[a + 1] || arena[b] - arena[a] || b - a);
    const delN = cands.length >> 1;
    for (let i = 0; i < delN; i++) {
      arena[cands[i] + 2] |= 2;
      this.learntCount--;
    }
  }

  solveSlice(budgetAdd: number, inprocFn: (s: CDCL) => number): boolean | null {
    if (!this.ok) return false;
    const stopAt = this.conflicts + budgetAdd;
    const decay = 0.65;
    const minRest = 10;
    const lbdK = 0.80;

    while (true) {
      if (this.propagate()) {
        this.conflicts++;
        this.confSinceRest++;
        if (this.decLevel === 0) {
          this.ok = false;
          return false;
        }
        const { lLen, btLvl, lbd } = this.analyze();
        this.fastLbd = this.fastLbd === 0 ? lbd : this.fastLbd * (32 / 33) + lbd / 33;
        this.slowLbd = this.slowLbd === 0 ? lbd : this.slowLbd * (9999 / 10000) + lbd / 10000;
        this.cancelUntil(btLvl);

        const lb = this.learntBuf;
        if (lLen === 1) {
          this.enqueue(lb[0], -1, 0);
        } else if (lLen === 2) {
          const a = lb[0];
          const b = lb[1];
          this.bin[a ^ 1].push(b);
          this.bin[b ^ 1].push(a);
          this.enqueue(a, -2, b);
        } else {
          const ref = this.allocClause(lb, lLen, lbd, true);
          this.learntRefs.push(ref);
          this.learntCount++;
          this.watches[lb[0] ^ 1].push(lb[1], ref);
          this.watches[lb[1] ^ 1].push(lb[0], ref);
          this.enqueue(lb[0], ref, 0);
        }

        if (this.conflicts >= stopAt) {
          this.cancelUntil(0);
          return null;
        }
        this.varInc /= decay;

        if (this.confSinceRest >= minRest && this.fastLbd * lbdK > this.slowLbd) {
          this.cancelUntil(0);
          this.confSinceRest = 0;
          if (this.trailHead - this.lastInprocTrail >= 250) {
            const st = inprocFn(this);
            if (st === 1) return true;
            if (st === -1) {
              this.ok = false;
              return false;
            }
            if (st === -2) return null;
            this.lastInprocTrail = this.trailHead;
          }
        }
        if (this.learntCount >= this.nextReduce) {
          this.reduceDB();
          this.nextReduce = Math.max(4000, this.learntCount + 3000);
        }
      } else {
        let next = -1;
        while (this.heapSize > 0) {
          const v = this.heapPop();
          if (this.assigns[v] === 0) {
            next = v;
            break;
          }
        }
        if (next === -1) return true;
        this.trailLim[this.decLevel++] = this.trailHead;
        const phase = this.savedPhase[next] !== 0 ? this.savedPhase[next] : 1;
        this.enqueue(phase === 1 ? (next << 1) : ((next << 1) | 1), -1, 0);
      }
    }
  }
}

interface ActiveTask {
  puzzle: Puzzle;
  dp: DPEngine;
  sat: CDCL;
  cellVar: Int32Array;
  inprocFn: (s: CDCL) => number;
  solved: boolean;
}

function buildSatTask(p: Puzzle, dp: DPEngine): ActiveTask | null {
  const { w, h, rows, cols } = p;
  const n = w * h;
  if (dp.extractBounds() !== 0) return null;

  const cellVar = new Int32Array(n).fill(-1);
  let nextVar = 0;
  for (let i = 0; i < n; i++) if (dp.grid[i] === UNK) cellVar[i] = nextVar++;
  const numCellVars = nextVar;

  const allocLineGe = (lines: LineMeta[], los: Int32Array[], his: Int32Array[]): LineGe[] =>
    lines.map((m, idx) => {
      const lo = los[idx].slice();
      const hi = his[idx].slice();
      const bases = new Int32Array(m.k);
      for (let j = 0; j < m.k; j++) {
        bases[j] = nextVar;
        nextVar += Math.max(0, hi[j] - lo[j]);
      }
      return { bases, lo, hi };
    });

  const rGe = allocLineGe(rows, dp.rowLo, dp.rowHi);
  const cGe = allocLineGe(cols, dp.colLo, dp.colHi);

  const sat = new CDCL(nextVar);
  for (let v = 0; v < numCellVars; v++) sat.savedPhase[v] = 1;

  const initGeVars = (lines: LineMeta[], geArr: LineGe[]): void => {
    for (let i = 0; i < lines.length; i++) {
      const { bases, lo, hi } = geArr[i];
      const m = lines[i];
      for (let j = 0; j < m.k; j++) {
        const span = hi[j] - lo[j];
        if (span <= 0) continue;
        const thr = lo[j] + (span >> 1);
        const sc = (1 + m.clues[j] * 0.2) / span;
        for (let s = lo[j] + 1; s <= hi[j]; s++) {
          const v = bases[j] + (s - lo[j] - 1);
          sat.savedPhase[v] = s <= thr ? 1 : -1;
          sat.activity[v] = sc;
        }
      }
    }
  };
  initGeVars(rows, rGe);
  initGeVars(cols, cGe);
  for (let i = (sat.heapSize >> 1) - 1; i >= 0; i--) sat.siftDown(i);

  const posLit = (v: number): number => v << 1;
  const negLit = (v: number): number => (v << 1) | 1;
  const getGeLit = (ge: LineGe, j: number, s: number, neg: boolean): number => {
    const lo = ge.lo[j];
    const hi = ge.hi[j];
    if (s <= lo) return neg ? -1 : -2;
    if (s > hi) return neg ? -2 : -1;
    const v = ge.bases[j] + (s - lo - 1);
    return neg ? negLit(v) : posLit(v);
  };
  const addSimplified = (lits: number[]): void => {
    const out: number[] = [];
    for (let i = 0; i < lits.length; i++) {
      const l = lits[i];
      if (l === -2) return;
      if (l !== -1) out.push(l);
    }
    sat.addClause(out);
  };

  const encodeLine = (m: LineMeta, ge: LineGe, cellIdxOf: (pos: number) => number): void => {
    const { len: L, clues, k, minPref, slack } = m;
    if (k === 0) return;
    const { lo, hi } = ge;

    for (let j = 0; j < k; j++) {
      for (let s = lo[j] + 1; s < hi[j]; s++) {
        addSimplified([getGeLit(ge, j, s + 1, true), getGeLit(ge, j, s, false)]);
      }
    }
    for (let j = 0; j < k - 1; j++) {
      const sS = Math.max(lo[j] + 1, lo[j + 1] + 1);
      const sE = Math.min(hi[j], hi[j + 1]);
      for (let s = sS; s <= sE; s++) {
        addSimplified([getGeLit(ge, j, s, true), getGeLit(ge, j + 1, s, false)]);
      }
    }

    const getCellLit = (pos: number, neg: boolean): number => {
      const ci = cellIdxOf(pos);
      const val = dp.grid[ci];
      if (val === FIL) return neg ? -1 : -2;
      if (val === EMP) return neg ? -2 : -1;
      return neg ? negLit(cellVar[ci]) : posLit(cellVar[ci]);
    };

    for (let j = 0; j < k; j++) {
      const len = clues[j];
      const mp = minPref[j];
      for (let pos = mp + lo[j]; pos <= mp + hi[j] + len - 1; pos++) {
        const sMin = Math.max(lo[j], pos - mp - len + 1);
        const sMax = Math.min(hi[j], pos - mp);
        if (sMin > sMax) continue;
        addSimplified([getCellLit(pos, false), getGeLit(ge, j, sMin, true), getGeLit(ge, j, sMax + 1, false)]);
      }
    }

    for (let j = 0; j <= k; j++) {
      const mp = minPref[j];
      const tLo = j > 0 ? lo[j - 1] : 0;
      const tHi = j < k ? hi[j] : slack;
      const pS = Math.max(0, mp - 1 + tLo);
      const pE = Math.min(L - 1, mp - 1 + tHi);
      for (let pos = pS; pos <= pE; pos++) {
        const t = pos - mp + 1;
        const lits = [getCellLit(pos, true)];
        if (j > 0) lits.push(getGeLit(ge, j - 1, t + 1, false));
        if (j < k) lits.push(getGeLit(ge, j, t, true));
        addSimplified(lits);
      }
    }
  };

  for (let y = 0; y < h; y++) encodeLine(rows[y], rGe[y], (pos) => y * w + pos);
  for (let x = 0; x < w; x++) encodeLine(cols[x], cGe[x], (pos) => pos * w + x);
  sat.lastInprocTrail = sat.trailHead;

  const inprocFn = (s: CDCL): number => {
    const mkBefore = dp.trailLen;
    let added = 0;
    for (let i = 0; i < n; i++) {
      const cv = cellVar[i];
      if (cv >= 0 && dp.grid[i] === UNK && s.assigns[cv] !== 0) {
        if (!dp.assign(i, s.assigns[cv] === 1 ? FIL : EMP)) return -1;
        added++;
      }
    }
    if (added === 0) return 0;
    dp.markFrom(mkBefore);
    if (dp.dExhausted()) {
      dp.dHit = true;
      return -2;
    }
    const st = dp.runFP1(40000);
    if (st === -1) return -1;
    if (st === 1) return 1;
    if (st === -2) return -2;
    for (let t = mkBefore; t < dp.trailLen; t++) {
      const i = dp.trail[t];
      const cv = cellVar[i];
      if (cv >= 0 && s.assigns[cv] === 0) {
        if (!s.enqueue(dp.grid[i] === FIL ? posLit(cv) : negLit(cv), -1, 0)) return -1;
      }
    }
    const eb = dp.extractBounds();
    if (eb === -1) return -1;
    if (eb === -2) return -2;
    const injectGe = (lines: LineMeta[], geArr: LineGe[], los: Int32Array[], his: Int32Array[]): boolean => {
      for (let idx = 0; idx < lines.length; idx++) {
        const { bases, lo: oLo, hi: oHi } = geArr[idx];
        const m = lines[idx];
        const nLo = los[idx];
        const nHi = his[idx];
        for (let j = 0; j < m.k; j++) {
          for (let sv = oLo[j] + 1; sv <= nLo[j]; sv++) {
            const v = bases[j] + (sv - oLo[j] - 1);
            if (s.assigns[v] === 0 && !s.enqueue(posLit(v), -1, 0)) return false;
          }
          for (let sv = nHi[j] + 1; sv <= oHi[j]; sv++) {
            const v = bases[j] + (sv - oLo[j] - 1);
            if (s.assigns[v] === 0 && !s.enqueue(negLit(v), -1, 0)) return false;
          }
        }
      }
      return true;
    };
    if (!injectGe(rows, rGe, dp.rowLo, dp.rowHi) || !injectGe(cols, cGe, dp.colLo, dp.colHi)) return -1;
    if (s.propagate()) return -1;
    return 0;
  };

  return { puzzle: p, dp, sat, cellVar, inprocFn, solved: false };
}

function writeGrid(id: string, w: number, h: number, grid: Uint8Array): void {
  const dir = join(OUTPUT_DIR, id);
  mkdirSync(dir, { recursive: true });
  const lines: string[] = [];
  for (let y = 0; y < h; y++) {
    let row = '';
    const base = y * w;
    for (let x = 0; x < w; x++) row += grid[base + x] === FIL ? '#' : '.';
    lines.push(row);
  }
  const tmp = join(dir, 'solution.txt.tmp');
  writeFileSync(tmp, lines.join('\n') + '\n', 'utf8');
  renameSync(tmp, join(dir, 'solution.txt'));
}

function writeSolution(p: Puzzle, grid: Uint8Array): void {
  writeGrid(p.id, p.w, p.h, grid);
}

function extractFinalGrid(task: ActiveTask): Uint8Array {
  const { dp, sat, cellVar } = task;
  const out = dp.grid.slice();
  if (dp.trailLen < dp.n) {
    for (let i = 0; i < dp.n; i++) {
      const cv = cellVar[i];
      if (cv >= 0 && sat.assigns[cv] !== 0) out[i] = sat.assigns[cv] === 1 ? FIL : EMP;
    }
  }
  return out;
}

function main(): void {
  const ids = readdirSync(INPUT_DIR)
    .filter((name) => statSync(join(INPUT_DIR, name)).isDirectory())
    .sort();

  // P0-a: Pre-write format-valid baseline grids for all readable puzzles before any heavy search
  const puzzles: Puzzle[] = [];
  for (const id of ids) {
    let text: string;
    try {
      text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
    } catch {
      continue;
    }
    const { puzzle, w, h } = parsePuzzle(id, text);
    if (w > 0 && h > 0) writeGrid(id, w, h, new Uint8Array(w * h));
    if (puzzle !== null) puzzles.push(puzzle);
  }

  // P0-b: Unified deterministic solveLine ledger D (covers Stage 0 FP1, feedback FP1, and all extractBounds)
  const ledger: Ledger = { dUsed: 0, dCap: 1700000 };
  const maxDPuzzle = 600000;
  const pendingDP: { puzzle: Puzzle; dp: DPEngine }[] = [];
  let largeCount = 0;

  // Stage 0: Fast slack-compressed DP-FP1 across all puzzles (45k / 75k / 90k initial D slices)
  for (const p of puzzles) {
    const n = p.w * p.h;
    const dp = new DPEngine(p, ledger, maxDPuzzle);
    const fp1Budget = n <= 1000 ? 45000 : n <= 2600 ? 75000 : 90000;
    const st = dp.runFP1(fp1Budget);
    if (st === 1) {
      writeSolution(p, dp.grid);
      continue;
    }
    if (st === -1 || st === -2) {
      writeSolution(p, dp.grid);
      continue;
    }
    if (n > 2600) largeCount++;
    pendingDP.push({ puzzle: p, dp });
  }

  if (pendingDP.length === 0) return;

  // Deterministic dual-ledger CDCL conflict caps (tightened <= Stage 1)
  const s1Cap = Math.min(72000, Math.max(36000, largeCount * 18000 + (pendingDP.length - largeCount) * 8000));
  const globalCap = Math.min(s1Cap, 54000);
  const maxPerPuzzle = 20000;
  let globalUsed = 0;

  // Pass 1: Fair guaranteed conflict slice per remaining puzzle (5k / 8k / 14k)
  const stillPending: (ActiveTask | null)[] = [];
  for (let i = 0; i < pendingDP.length; i++) {
    const { puzzle, dp } = pendingDP[i];
    const remGlobal = globalCap - globalUsed;
    const remCount = pendingDP.length - i;
    const baseCap = dp.n <= 1000 ? 5000 : dp.n <= 2600 ? 8000 : 14000;
    const slice = Math.min(baseCap, Math.floor(remGlobal / remCount));
    if (slice <= 0 || dp.dExhausted()) {
      writeSolution(puzzle, dp.grid);
      continue;
    }
    const task = buildSatTask(puzzle, dp);
    if (task === null) {
      writeSolution(puzzle, dp.grid);
      continue;
    }
    const before = task.sat.conflicts;
    const res = task.sat.solveSlice(slice, task.inprocFn);
    globalUsed += task.sat.conflicts - before;
    if (res === true) {
      task.solved = true;
      writeSolution(task.puzzle, extractFinalGrid(task));
    } else if (res === false || task.dp.dHit) {
      writeSolution(task.puzzle, task.dp.grid);
    } else {
      stillPending.push(task);
    }
  }

  // Pass 2: Deterministic surplus rescue in the same C & D ledgers (no ledger reset)
  for (let i = 0; i < stillPending.length; i++) {
    const task = stillPending[i];
    if (task === null) continue;
    const remGlobal = globalCap - globalUsed;
    const remCount = stillPending.length - i;
    const perRemain = maxPerPuzzle - task.sat.conflicts;
    const slice = Math.min(perRemain, Math.floor(remGlobal / remCount));
    let res: boolean | null = null;
    if (slice > 0 && !task.dp.dExhausted()) {
      const before = task.sat.conflicts;
      res = task.sat.solveSlice(slice, task.inprocFn);
      globalUsed += task.sat.conflicts - before;
    }
    if (res === true) {
      writeSolution(task.puzzle, extractFinalGrid(task));
    } else {
      writeSolution(task.puzzle, task.dp.grid);
    }
    stillPending[i] = null;
  }
}

main();
