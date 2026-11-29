/**
 * Small dense linear algebra for the vb3d fitter: 3-vectors, 3x3 rotations,
 * least squares by Householder QR, symmetric solves and eigenvalues. The
 * problems here are tiny (at most a few dozen unknowns), so plain arrays and
 * O(n^3) routines are fast enough and keep the code free of dependencies.
 */

export type Vec3 = [number, number, number];
export type Mat3 = [Vec3, Vec3, Vec3];
export type Matrix = number[][];

export const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scale = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const norm = (a: Vec3): number => Math.hypot(a[0], a[1], a[2]);
export const normalize = (a: Vec3): Vec3 => scale(a, 1 / norm(a));
export const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];

export const matVec = (M: Mat3, v: Vec3): Vec3 => [dot(M[0], v), dot(M[1], v), dot(M[2], v)];
export const transpose3 = (M: Mat3): Mat3 => [
  [M[0][0], M[1][0], M[2][0]],
  [M[0][1], M[1][1], M[2][1]],
  [M[0][2], M[1][2], M[2][2]],
];

/** Rotation matrix from an axis-angle vector (Rodrigues). */
export function rodrigues(r: Vec3): Mat3 {
  const th = norm(r);
  if (th < 1e-12) {
    // First order: I + [r]x, accurate to O(th^2) and smooth through zero.
    return [
      [1, -r[2], r[1]],
      [r[2], 1, -r[0]],
      [-r[1], r[0], 1],
    ];
  }
  const [x, y, z] = scale(r, 1 / th);
  const c = Math.cos(th), s = Math.sin(th), C = 1 - c;
  return [
    [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
    [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
    [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
  ];
}

/** Axis-angle vector of a rotation matrix (inverse of rodrigues). */
export function rotationToAxisAngle(R: Mat3): Vec3 {
  const tr = R[0][0] + R[1][1] + R[2][2];
  const cos = Math.min(1, Math.max(-1, (tr - 1) / 2));
  const th = Math.acos(cos);
  const w: Vec3 = [R[2][1] - R[1][2], R[0][2] - R[2][0], R[1][0] - R[0][1]];
  if (th < 1e-9) return scale(w, 0.5);
  if (Math.PI - th < 1e-6) {
    // Near 180 degrees the antisymmetric part vanishes: take the axis from
    // the largest diagonal entry of (R + I) / 2 = a a^T.
    const i = R[0][0] >= R[1][1] && R[0][0] >= R[2][2] ? 0 : R[1][1] >= R[2][2] ? 1 : 2;
    const a: Vec3 = [0, 0, 0];
    a[i] = Math.sqrt(Math.max(0, (R[i][i] + 1) / 2));
    for (let j = 0; j < 3; j++) if (j !== i) a[j] = (R[i][j] + R[j][i]) / (4 * a[i]);
    return scale(normalize(a), th);
  }
  return scale(w, th / (2 * Math.sin(th)));
}

/** Nearest rotation to a roughly orthonormal matrix (Gram-Schmidt on rows 0 and 1). */
export function orthonormalize(M: Mat3): Mat3 {
  const r0 = normalize(M[0]);
  const r1 = normalize(sub(M[1], scale(r0, dot(M[1], r0))));
  return [r0, r1, cross(r0, r1)];
}

/**
 * Least squares min |A x - b| by Householder QR (no normal equations, so the
 * conditioning is that of A, not A^T A). Returns null if A is rank deficient.
 */
export function lstsq(A: Matrix, b: number[]): number[] | null {
  const m = A.length, n = A[0]?.length ?? 0;
  if (m < n || n === 0) return null;
  const R = A.map((r) => r.slice());
  const y = b.slice();
  for (let k = 0; k < n; k++) {
    let s = 0;
    for (let i = k; i < m; i++) s += R[i][k] * R[i][k];
    const alpha = R[k][k] > 0 ? -Math.sqrt(s) : Math.sqrt(s);
    if (Math.abs(alpha) < 1e-300) return null;
    const v = new Array<number>(m).fill(0);
    v[k] = R[k][k] - alpha;
    for (let i = k + 1; i < m; i++) v[i] = R[i][k];
    const vv = v.reduce((acc, x) => acc + x * x, 0);
    if (vv < 1e-300) continue;
    for (let j = k; j < n; j++) {
      let d = 0;
      for (let i = k; i < m; i++) d += v[i] * R[i][j];
      const f = (2 * d) / vv;
      for (let i = k; i < m; i++) R[i][j] -= f * v[i];
    }
    let d = 0;
    for (let i = k; i < m; i++) d += v[i] * y[i];
    const f = (2 * d) / vv;
    for (let i = k; i < m; i++) y[i] -= f * v[i];
  }
  const x = new Array<number>(n).fill(0);
  for (let k = n - 1; k >= 0; k--) {
    let s = y[k];
    for (let j = k + 1; j < n; j++) s -= R[k][j] * x[j];
    if (Math.abs(R[k][k]) < 1e-14 * Math.abs(R[0][0])) return null;
    x[k] = s / R[k][k];
  }
  return x;
}

/** Solve A x = b for square A (Gaussian elimination, partial pivoting). Null if singular. */
export function solve(A: Matrix, b: number[]): number[] | null {
  const n = A.length;
  const M = A.map((r, i) => [...r, b[i]]);
  for (let k = 0; k < n; k++) {
    let p = k;
    for (let i = k + 1; i < n; i++) if (Math.abs(M[i][k]) > Math.abs(M[p][k])) p = i;
    if (Math.abs(M[p][k]) < 1e-300) return null;
    [M[k], M[p]] = [M[p], M[k]];
    for (let i = k + 1; i < n; i++) {
      const f = M[i][k] / M[k][k];
      if (f === 0) continue;
      for (let j = k; j <= n; j++) M[i][j] -= f * M[k][j];
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let k = n - 1; k >= 0; k--) {
    let s = M[k][n];
    for (let j = k + 1; j < n; j++) s -= M[k][j] * x[j];
    x[k] = s / M[k][k];
  }
  return x;
}

/** Inverse of a square matrix, or null if singular. */
export function inverse(A: Matrix): Matrix | null {
  const n = A.length;
  const cols: number[][] = [];
  for (let j = 0; j < n; j++) {
    const e = new Array<number>(n).fill(0);
    e[j] = 1;
    const c = solve(A, e);
    if (!c) return null;
    cols.push(c);
  }
  return A.map((_, i) => cols.map((c) => c[i]));
}

/** Eigenvalues of a symmetric matrix (cyclic Jacobi), ascending. */
export function symmetricEigenvalues(S: Matrix): number[] {
  const n = S.length;
  const A = S.map((r) => r.slice());
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += A[i][j] * A[i][j];
    if (off < 1e-30) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(A[p][q]) < 1e-300) continue;
        const theta = (A[q][q] - A[p][p]) / (2 * A[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = A[k][p], akq = A[k][q];
          A[k][p] = c * akp - s * akq;
          A[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = A[p][k], aqk = A[q][k];
          A[p][k] = c * apk - s * aqk;
          A[q][k] = s * apk + c * aqk;
        }
      }
    }
  }
  return A.map((r, i) => r[i]).sort((a, b) => a - b);
}

/**
 * Condition number of A (ratio of its largest to smallest singular value)
 * after scaling each column to unit length, so that unknowns in different
 * units (metres, metres per second) do not count as ill conditioning.
 */
export function scaledConditionNumber(A: Matrix): number {
  const n = A[0].length;
  const s = Array.from({ length: n }, (_, j) => Math.hypot(...A.map((r) => r[j])) || 1);
  const AtA: Matrix = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => A.reduce((acc, r) => acc + (r[i] / s[i]) * (r[j] / s[j]), 0)),
  );
  const ev = symmetricEigenvalues(AtA);
  return ev[0] > 0 ? Math.sqrt(ev[n - 1] / ev[0]) : Infinity;
}
