// Rubik's Cube solver v2: Kociemba's two-phase algorithm, implemented from
// its published description (cubie coordinates, phase-1 IDA* into the
// subgroup <U, D, R2, F2, L2, B2>, phase-2 finish), searched across cube
// orientations (identity, inverse, and the two other views about the URF
// corner axis). v2 changes over v1: a third phase-1 pruning table
// (twist x flip), a commutation-aware solution simplifier, persistent
// per-variant phase-2 memoisation, and a deterministic multi-pass node
// scheduler that first gives every variant a small slice, then funds the
// most promising variants from a per-cube pool, and finally spends a
// reserved pool on stubborn cubes with the phase-1 length cap raised.
// Every lookup table is computed at startup in memory. The search never
// reads the clock: budgets are node counts, so two runs write
// byte-identical outputs.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const FACES = 'URFDLB';

/* ---------------- facelet geometry ----------------
 * A facelet is the 3D position of its sticker centre (axes: x toward R,
 * y toward U, z toward F) plus its outward normal. Facelets are numbered
 * face by face (U, R, F, D, L, B), row by row as the face is seen from
 * outside, U seen with F at the bottom and D with F at the top: exactly the
 * cube.txt string order. The six quarter turns are derived from this
 * geometry, not copied from any solver. */
const FACE_NORMALS = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
const FACE_POS = [
  (r, c) => [c - 1, 1, r - 1],   // U
  (r, c) => [1, 1 - r, 1 - c],   // R
  (r, c) => [c - 1, 1 - r, 1],   // F
  (r, c) => [c - 1, -1, 1 - r],  // D
  (r, c) => [-1, 1 - r, c - 1],  // L
  (r, c) => [1 - c, 1 - r, -1],  // B
];
const FACELET_POS = [];
const FACELET_NRM = [];
const faceletIndex = new Map();
for (let f = 0; f < 6; f++) for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
  const p = FACE_POS[f](r, c);
  FACELET_POS.push(p);
  FACELET_NRM.push(FACE_NORMALS[f]);
  faceletIndex.set(p.join(',') + '|' + FACE_NORMALS[f].join(','), f * 9 + r * 3 + c);
}
// Rotation by -90 degrees about a unit axis n: with the right-hand rule a
// positive turn looks counter-clockwise from the tip of n, and a face turn
// is clockwise seen from outside (from the tip of the face's normal).
function rotNeg90(v, n) {
  const cx = n[1] * v[2] - n[2] * v[1];
  const cy = n[2] * v[0] - n[0] * v[2];
  const cz = n[0] * v[1] - n[1] * v[0];
  const d = n[0] * v[0] + n[1] * v[1] + n[2] * v[2];
  return [-cx + n[0] * d, -cy + n[1] * d, -cz + n[2] * d];
}
// dest[i] = the index facelet i moves to under face f's clockwise quarter turn.
function faceTurnDest(f) {
  const n = FACE_NORMALS[f];
  const dest = new Array(54);
  for (let i = 0; i < 54; i++) {
    const p = FACELET_POS[i];
    if (p[0] * n[0] + p[1] * n[1] + p[2] * n[2] !== 1) { dest[i] = i; continue; }
    const p2 = rotNeg90(p, n);
    const n2 = rotNeg90(FACELET_NRM[i], n);
    dest[i] = faceletIndex.get(p2.join(',') + '|' + n2.join(','));
  }
  return dest;
}

/* ---------------- cubie form ----------------
 * Corners URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB and edges UR, UF, UL, UB,
 * DR, DF, DL, DB, FR, FL, BL, BR, numbered so; the facelet tables below are
 * the definition of the string order drawn in the header above. */
const fl = (face, n) => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [fl('U', 9), fl('R', 1), fl('F', 3)], [fl('U', 7), fl('F', 1), fl('L', 3)],
  [fl('U', 1), fl('L', 1), fl('B', 3)], [fl('U', 3), fl('B', 1), fl('R', 3)],
  [fl('D', 3), fl('F', 9), fl('R', 7)], [fl('D', 1), fl('L', 9), fl('F', 7)],
  [fl('D', 7), fl('B', 9), fl('L', 7)], [fl('D', 9), fl('R', 9), fl('B', 7)],
];
const EDGE_FACELET = [
  [fl('U', 6), fl('R', 2)], [fl('U', 8), fl('F', 2)], [fl('U', 4), fl('L', 2)], [fl('U', 2), fl('B', 2)],
  [fl('D', 6), fl('R', 8)], [fl('D', 2), fl('F', 8)], [fl('D', 4), fl('L', 8)], [fl('D', 8), fl('B', 8)],
  [fl('F', 6), fl('R', 4)], [fl('F', 4), fl('L', 6)], [fl('B', 6), fl('L', 4)], [fl('B', 4), fl('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function fromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  const seenC = new Set(), seenE = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const c1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const c2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === c1 && cc[2] === c2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    cp[i] = j; co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    ep[i] = j; eo[i] = o;
  }
  return { cp, co, ep, eo };
}

function toFacelets(c) {
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + c.co[i]) % 3]] = CORNER_COLOR[c.cp[i]][n];
  for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + c.eo[i]) % 2]] = EDGE_COLOR[c.ep[i]][n];
  return out.join('');
}

// state ∘ m: apply transform m to cubie state (cp, co, ep, eo) in place-ish.
function applyTransform(cp, co, ep, eo, m) {
  const ncp = new Array(8), nco = new Array(8), nep = new Array(12), neo = new Array(12);
  for (let i = 0; i < 8; i++) { const s = m.cp[i]; ncp[i] = cp[s]; nco[i] = (co[s] + m.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { const s = m.ep[i]; nep[i] = ep[s]; neo[i] = (eo[s] + m.eo[i]) % 2; }
  return { cp: ncp, co: nco, ep: nep, eo: neo };
}
// The transform of "first a, then b".
function composeTransforms(a, b) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { const s = b.cp[i]; cp[i] = a.cp[s]; co[i] = (a.co[s] + b.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { const s = b.ep[i]; ep[i] = a.ep[s]; eo[i] = (a.eo[s] + b.eo[i]) % 2; }
  return { cp, co, ep, eo };
}

/* The 18 moves: move number = face * 3 + power (0 quarter, 1 half, 2 counter). */
const SOLVED_STR = 'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB';
const MOVES = [];
for (let f = 0; f < 6; f++) {
  const dest = faceTurnDest(f);
  const turned = new Array(54);
  for (let i = 0; i < 54; i++) turned[dest[i]] = SOLVED_STR[i];
  const q = fromFacelets(turned.join(''));
  MOVES.push(q, composeTransforms(q, q), composeTransforms(composeTransforms(q, q), q));
}
const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

/* ---------------- coordinates ----------------
 * Phase 1: twist (corner orientation, 3^7), flip (edge orientation, 2^11)
 * and slice (the position set of the four middle-slice edges FR, FL, BL, BR
 * among the 12 edge positions, C(12,4) = 495). Phase 2: corner permutation
 * (8!), permutation of the eight U/D edges (8!) and slice2 (the permutation
 * of the four slice edges inside the slice, 4!). */
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800, 479001600];
const CNK = [];
for (let n = 0; n <= 12; n++) { CNK.push([]); for (let k = 0; k <= 12; k++) CNK[n].push(k > n ? 0 : FACT[n] / (FACT[k] * FACT[n - k])); }

function twistOf(co) { let t = 0; for (let i = 0; i < 7; i++) t = t * 3 + co[i]; return t; }
function twistDecode(t) {
  const co = new Array(8).fill(0);
  let sum = 0;
  for (let i = 6; i >= 0; i--) { co[i] = t % 3; sum += co[i]; t = (t - co[i]) / 3; }
  co[7] = (3 - (sum % 3)) % 3;
  return co;
}
function flipOf(eo) { let t = 0; for (let i = 0; i < 11; i++) t = t * 2 + eo[i]; return t; }
function flipDecode(t) {
  const eo = new Array(12).fill(0);
  let sum = 0;
  for (let i = 10; i >= 0; i--) { eo[i] = t % 2; sum += eo[i]; t = (t - eo[i]) / 2; }
  eo[11] = sum % 2;
  return eo;
}
function sliceOf(ep) {
  const pos = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) pos.push(i);
  return CNK[pos[0]][1] + CNK[pos[1]][2] + CNK[pos[2]][3] + CNK[pos[3]][4];
}
const SLICE_POS = new Array(495);
for (let a = 0; a < 9; a++) for (let b = a + 1; b < 10; b++) for (let c = b + 1; c < 11; c++) for (let d = c + 1; d < 12; d++)
  SLICE_POS[CNK[a][1] + CNK[b][2] + CNK[c][3] + CNK[d][4]] = [a, b, c, d];
const SLICE_GOAL = 494; // slice edges on their own four positions

function permEncode(p, n) {
  let idx = 0;
  for (let i = 0; i < n; i++) {
    let cnt = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) cnt++;
    idx = idx * (n - i) + cnt;
  }
  return idx;
}
function permDecode(idx, n, base) {
  const avail = base.slice();
  const p = new Array(n);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const k = (idx / f) | 0;
    idx -= k * f;
    p[i] = avail.splice(k, 1)[0];
  }
  return p;
}

/* ---------------- move tables on coordinates ---------------- */
const twistMove = new Uint16Array(2187 * 18);
const flipMove = new Uint16Array(2048 * 18);
const sliceMove = new Uint16Array(495 * 18);
{
  const co = new Array(8), eo = new Array(12), ep = new Array(12);
  for (let t = 0; t < 2187; t++) {
    const dec = twistDecode(t);
    for (let m = 0; m < 18; m++) {
      const M = MOVES[m];
      for (let i = 0; i < 8; i++) co[i] = (dec[M.cp[i]] + M.co[i]) % 3;
      twistMove[t * 18 + m] = twistOf(co);
    }
  }
  for (let t = 0; t < 2048; t++) {
    const dec = flipDecode(t);
    for (let m = 0; m < 18; m++) {
      const M = MOVES[m];
      for (let i = 0; i < 12; i++) eo[i] = (dec[M.ep[i]] + M.eo[i]) % 2;
      flipMove[t * 18 + m] = flipOf(eo);
    }
  }
  for (let s = 0; s < 495; s++) {
    const pos = SLICE_POS[s];
    const rep = new Array(12).fill(-1);
    pos.forEach((p, j) => { rep[p] = 8 + j; });
    let nxt = 0;
    for (let i = 0; i < 12; i++) if (rep[i] < 0) rep[i] = nxt++;
    for (let m = 0; m < 18; m++) {
      const M = MOVES[m];
      for (let i = 0; i < 12; i++) ep[i] = rep[M.ep[i]];
      sliceMove[s * 18 + m] = sliceOf(ep);
    }
  }
}

/* Phase-2 moves: U, U2, U', D, D2, D', R2, F2, L2, B2. */
const P2 = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16];
const P2FACE = [0, 0, 0, 3, 3, 3, 1, 2, 4, 5];
const cornerMove = new Uint16Array(40320 * 10);
const edgeMove = new Uint16Array(40320 * 10);
const slice2Move = new Uint16Array(24 * 10);
{
  const ID8 = [0, 1, 2, 3, 4, 5, 6, 7];
  const SL = [8, 9, 10, 11];
  const nc = new Array(8), ne = new Array(12);
  for (let idx = 0; idx < 40320; idx++) {
    const cp = permDecode(idx, 8, ID8);
    const ep = permDecode(idx, 8, ID8).concat(SL);
    for (let s = 0; s < 10; s++) {
      const M = MOVES[P2[s]];
      for (let i = 0; i < 8; i++) nc[i] = cp[M.cp[i]];
      cornerMove[idx * 10 + s] = permEncode(nc, 8);
      for (let i = 0; i < 12; i++) ne[i] = ep[M.ep[i]];
      edgeMove[idx * 10 + s] = permEncode(ne.slice(0, 8), 8);
    }
  }
  for (let idx = 0; idx < 24; idx++) {
    const ep = ID8.concat(permDecode(idx, 4, SL));
    for (let s = 0; s < 10; s++) {
      const M = MOVES[P2[s]];
      for (let i = 0; i < 12; i++) ne[i] = ep[M.ep[i]];
      slice2Move[idx * 10 + s] = permEncode(ne.slice(8).map((x) => x - 8), 4);
    }
  }
}

/* ---------------- pruning tables (breadth-first, built at startup) -------- */
function bfs18(size, start, moveA, moveB, strideB) {
  const dist = new Int8Array(size).fill(-1);
  const q = new Int32Array(size);
  let qh = 0, qt = 0;
  dist[start] = 0; q[qt++] = start;
  while (qh < qt) {
    const cur = q[qh++];
    const a = (cur / strideB) | 0, b = cur % strideB;
    const d = dist[cur] + 1;
    const aBase = a * 18, bBase = b * 18;
    for (let m = 0; m < 18; m++) {
      const nxt = moveA[aBase + m] * strideB + moveB[bBase + m];
      if (dist[nxt] < 0) { dist[nxt] = d; q[qt++] = nxt; }
    }
  }
  return dist;
}
function bfs10(size, start, moveA, moveB) {
  const dist = new Int8Array(size).fill(-1);
  const q = new Int32Array(size);
  let qh = 0, qt = 0;
  dist[start] = 0; q[qt++] = start;
  while (qh < qt) {
    const cur = q[qh++];
    const a = (cur / 24) | 0, b = cur % 24;
    const d = dist[cur] + 1;
    const aBase = a * 10, bBase = b * 10;
    for (let s = 0; s < 10; s++) {
      const nxt = moveA[aBase + s] * 24 + moveB[bBase + s];
      if (dist[nxt] < 0) { dist[nxt] = d; q[qt++] = nxt; }
    }
  }
  return dist;
}
const prunTS = bfs18(2187 * 495, SLICE_GOAL, twistMove, sliceMove, 495);
const prunFS = bfs18(2048 * 495, SLICE_GOAL, flipMove, sliceMove, 495);
const prunCS = bfs10(40320 * 24, 0, cornerMove, slice2Move);
const prunES = bfs10(40320 * 24, 0, edgeMove, slice2Move);
const prunTF = bfs18(2187 * 2048, 0, twistMove, flipMove, 2048);

/* ---------------- search ---------------- */
const p1Stack = new Int32Array(32);
const p2Stack = new Int32Array(32);

// Merge adjacent turns of one face (U U -> U2, U U' -> nothing, ...).
function simplify(moves) {
  let arr = moves.slice();
  for (;;) {
    const out = [];
    let changed = false;
    for (const m of arr) {
      const f = (m / 3) | 0;
      const last = out[out.length - 1];
      if (last !== undefined && ((last / 3) | 0) === f) {
        const sum = [1, 2, 3][last % 3] + [1, 2, 3][m % 3];
        out.pop();
        if (sum % 4 !== 0) out.push(f * 3 + (sum % 4 === 1 ? 0 : sum % 4 === 2 ? 1 : 2));
        changed = true;
      } else out.push(m);
    }
    arr = out;
    if (!changed) return arr;
  }
}

// Opposite faces commute, so two turns of one face separated only by turns
// of the opposite face can be merged (or cancelled). This never changes the
// cube state and never lengthens the sequence.
const TURNVAL = [1, 2, 3];
function simplifyCommute(moves) {
  let arr = simplify(moves);
  for (;;) {
    let merged = false;
    outer:
    for (let i = 0; i < arr.length; i++) {
      const f = (arr[i] / 3) | 0, opp = (f + 3) % 6;
      for (let j = i + 1; j < arr.length; j++) {
        const fj = (arr[j] / 3) | 0;
        if (fj === f) {
          const sum = (TURNVAL[arr[i] % 3] + TURNVAL[arr[j] % 3]) % 4;
          arr.splice(j, 1);
          if (sum === 0) arr.splice(i, 1);
          else arr[i] = f * 3 + (sum === 1 ? 0 : sum === 2 ? 1 : 2);
          merged = true;
          break outer;
        }
        if (fj !== opp) break;
      }
    }
    if (!merged) return simplify(arr);
    arr = simplify(arr);
  }
}

function phase2(cpI, epI, s2I, depthLeft, len2Total, lastFace, lastLastFace, len1used, ctx) {
  if (ctx.budget-- <= 0) { ctx.budget = 0; return false; }
  if (cpI === 0 && epI === 0 && s2I === 0) {
    const used = len2Total - depthLeft;
    const full = simplifyCommute(
      Array.from(p1Stack.slice(0, len1used)).concat(Array.from(p2Stack.slice(0, used))));
    if (!ctx.best || full.length < ctx.best.length) { ctx.best = full; ctx.cap = full.length - 1; }
    return true;
  }
  if (depthLeft === 0) return false;
  const h = Math.max(prunCS[cpI * 24 + s2I], prunES[epI * 24 + s2I]);
  if (h > depthLeft) return false;
  const at = len2Total - depthLeft;
  for (let s = 0; s < 10; s++) {
    const f = P2FACE[s];
    if (f === lastFace) continue;
    if (f === lastLastFace && lastFace === (f + 3) % 6) continue;
    p2Stack[at] = P2[s];
    if (phase2(cornerMove[cpI * 10 + s], edgeMove[epI * 10 + s], slice2Move[s2I * 10 + s],
      depthLeft - 1, len2Total, f, lastFace, len1used, ctx)) return true;
    if (ctx.budget <= 0) return false;
  }
  return false;
}

function tryPhase2(cubie0, len1used, ctx) {
  let st = { cp: cubie0.cp.slice(), co: cubie0.co.slice(), ep: cubie0.ep.slice(), eo: cubie0.eo.slice() };
  for (let i = 0; i < len1used; i++) st = applyTransform(st.cp, st.co, st.ep, st.eo, MOVES[p1Stack[i]]);
  const cpI = permEncode(st.cp, 8);
  const epI = permEncode(st.ep.slice(0, 8), 8);
  const s2I = permEncode(st.ep.slice(8).map((x) => x - 8), 4);
  const maxLen2 = ctx.cap - len1used;
  // Many phase-1 sequences end on the same phase-2 state; remember the
  // largest phase-2 length already proved to fail for it and skip repeats.
  const key = (cpI * 40320 + epI) * 24 + s2I;
  if ((ctx.memo.get(key) ?? -1) >= maxLen2) return;
  const lb2 = Math.max(prunCS[cpI * 24 + s2I], prunES[epI * 24 + s2I]);
  for (let len2 = lb2; len2 <= maxLen2; len2++) {
    if (ctx.budget <= 0) return;
    if (phase2(cpI, epI, s2I, len2, len2, -1, -1, len1used, ctx)) return;
  }
  if (ctx.budget > 0) ctx.memo.set(key, maxLen2);
}

function phase1(cubie0, twist, flip, slice, depthLeft, len1Total, lastFace, lastLastFace, ctx) {
  if (ctx.budget-- <= 0) { ctx.budget = 0; return; }
  if (depthLeft === 0) {
    if (twist === 0 && flip === 0 && slice === SLICE_GOAL) tryPhase2(cubie0, len1Total, ctx);
    return;
  }
  const h = Math.max(prunTS[twist * 495 + slice], prunFS[flip * 495 + slice], prunTF[twist * 2048 + flip]);
  if (h > depthLeft) return;
  const at = len1Total - depthLeft;
  for (let m = 0; m < 18; m++) {
    const f = (m / 3) | 0;
    if (f === lastFace) continue;
    if (f === lastLastFace && lastFace === (f + 3) % 6) continue;
    p1Stack[at] = m;
    phase1(cubie0, twistMove[twist * 18 + m], flipMove[flip * 18 + m], sliceMove[slice * 18 + m],
      depthLeft - 1, len1Total, f, lastFace, ctx);
    if (ctx.budget <= 0) return;
  }
}

function solveVariant(cubie, cap, budgetNodes, memo, len1Cap, len1Min) {
  const ctx = { cap, best: null, budget: budgetNodes, memo };
  const tw = twistOf(cubie.co), fl = flipOf(cubie.eo), sl = sliceOf(cubie.ep);
  const lb = Math.max(prunTS[tw * 495 + sl], prunFS[fl * 495 + sl], prunTF[tw * 2048 + fl]);
  for (let len1 = Math.max(lb, len1Min ?? lb); len1 <= Math.min(ctx.cap, len1Cap); len1++) {
    if (ctx.budget <= 0) break;
    phase1(cubie, tw, fl, sl, len1, len1, -1, -1, ctx);
  }
  return ctx;
}

/* ---------------- orientations ---------------- */
function invertCubie(c) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) cp[c.cp[i]] = i;
  for (let i = 0; i < 8; i++) co[c.cp[i]] = (3 - c.co[i]) % 3;
  for (let i = 0; i < 12; i++) ep[c.ep[i]] = i;
  for (let i = 0; i < 12; i++) eo[c.ep[i]] = c.eo[i];
  return { cp, co, ep, eo };
}
function invertMoves(moves) {
  const out = [];
  for (let i = moves.length - 1; i >= 0; i--) {
    const m = moves[i];
    out.push(((m / 3) | 0) * 3 + (m % 3 === 1 ? 1 : m % 3 === 0 ? 2 : 0));
  }
  return out;
}
// Rotate the whole cube in space about the URF-DLB axis, (x, y, z) ->
// (z, x, y), then rename colours so the centres are home again. faceBack[q]
// is the original face whose centre sits at position q after the rotation:
// a turn of face q in the rotated view is a turn of faceBack[q] at home.
function rotateString(str) {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) {
    const p = FACELET_POS[i], n = FACELET_NRM[i];
    const p2 = [p[2], p[0], p[1]], n2 = [n[2], n[0], n[1]];
    out[faceletIndex.get(p2.join(',') + '|' + n2.join(','))] = str[i];
  }
  const s1 = out.join('');
  const centerAt = [];
  for (let q = 0; q < 6; q++) centerAt.push(s1[q * 9 + 4]);
  const rename = {};
  for (let q = 0; q < 6; q++) rename[centerAt[q]] = FACES[q];
  return {
    str: s1.split('').map((ch) => rename[ch]).join(''),
    faceBack: centerAt.map((ch) => FACES.indexOf(ch)),
  };
}
function mapBackMoves(moves, faceBack) {
  return moves.map((m) => faceBack[(m / 3) | 0] * 3 + (m % 3));
}

function isSolvedCubie(c) {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

/* ---------------- per-cube solver + deterministic scheduler -------------
 * Each cube keeps six variant states (identity / inverse / two rotated
 * views, each with its own persistent phase-2 memo). A variant whose
 * enumeration completes is marked done and never re-run: it has already
 * proved its own minimum. Pass 1 gives every variant a small slice.
 * Pass 2 funds cubes worst-first from a per-cube pool in variant priority
 * order. Pass 3 spends a reserved pool on stubborn cubes (best >= 19),
 * raising the phase-1 length cap from 12 to 13 on the identity and
 * inverse variants. All budgets are node counts: fully deterministic. */
const PASS1_NODES = 3500000;
const PASS2_POOL = 30000000;
const PASS3_POOL = 15000000;
const LEN1_CAP = 12;
const LEN1_CAP_STUBBORN = 13;
const STUBBORN_LEN = 19;
const GOOD_ENOUGH = 15;

function makeState(str) {
  const cubie = fromFacelets(str);
  if (cubie === null || isSolvedCubie(cubie)) return null;
  const variants = [
    { cubie, inv: false, faceBack: null },
    { cubie: invertCubie(cubie), inv: true, faceBack: null },
  ];
  let curStr = str, back = null;
  for (let r = 0; r < 2; r++) {
    const step = rotateString(curStr);
    curStr = step.str;
    back = back === null ? step.faceBack : step.faceBack.map((q1) => back[q1]);
    const rc = fromFacelets(curStr);
    variants.push({ cubie: rc, inv: false, faceBack: back });
    variants.push({ cubie: invertCubie(rc), inv: true, faceBack: back });
  }
  for (const v of variants) { v.memo = new Map(); v.done12 = false; v.done13 = false; }
  return { variants, best: null };
}

function runVariant(st, v, budget, len1Cap) {
  const doneKey = len1Cap <= LEN1_CAP ? 'done12' : 'done13';
  if (v[doneKey] || budget <= 0) return 0;
  const cap = st.best ? st.best.length - 1 : 22;
  const len1Min = len1Cap > LEN1_CAP && v.done12 ? LEN1_CAP + 1 : null;
  const ctx = solveVariant(v.cubie, cap, budget, v.memo, len1Cap, len1Min);
  if (ctx.best) {
    let mapped = v.inv ? invertMoves(ctx.best) : ctx.best;
    if (v.faceBack) mapped = mapBackMoves(mapped, v.faceBack);
    mapped = simplifyCommute(mapped);
    if (!st.best || mapped.length < st.best.length) st.best = mapped;
  }
  if (ctx.budget > 0) {
    v[doneKey] = true;
    if (len1Cap > LEN1_CAP) v.done12 = true;
  }
  return budget - ctx.budget;
}

/* ---------------- main ---------------- */
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const cubes = ids.map((id) => {
  const str = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  return { id, st: makeState(str) };
});
for (const c of cubes) {
  if (!c.st) continue;
  for (const v of c.st.variants) {
    if (c.st.best && c.st.best.length <= 14) break;
    runVariant(c.st, v, PASS1_NODES, LEN1_CAP);
  }
}
const worstFirst = cubes.filter((c) => c.st)
  .sort((a, b) => ((b.st.best?.length ?? 99) - (a.st.best?.length ?? 99)) || (a.id < b.id ? -1 : 1));
for (const c of worstFirst) {
  let pool = PASS2_POOL;
  for (const v of c.st.variants) {
    if (pool <= 0 || (c.st.best && c.st.best.length <= GOOD_ENOUGH)) break;
    pool -= runVariant(c.st, v, pool, LEN1_CAP);
  }
}
for (const c of worstFirst) {
  if (!c.st.best || c.st.best.length < STUBBORN_LEN) continue;
  let pool = PASS3_POOL;
  for (const v of [c.st.variants[0], c.st.variants[1]]) {
    if (pool <= 0) break;
    pool -= runVariant(c.st, v, pool, LEN1_CAP_STUBBORN);
  }
}
for (const c of cubes) {
  const sol = c.st ? (c.st.best ?? []) : [];
  mkdirSync(join(O, c.id), { recursive: true });
  writeFileSync(join(O, c.id, 'solution.txt'), sol.map(moveName).join(' ') + '\n');
}
