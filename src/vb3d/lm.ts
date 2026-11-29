/**
 * Levenberg-Marquardt least squares with a Huber loss on chosen residual
 * blocks, the same objective as scipy.optimize.least_squares(loss="huber")
 * but with the loss applied to the norm of a block (one observation's u and v
 * error together) rather than to each number alone. Jacobians are by forward
 * differences: the problems are small and the residuals cheap.
 */
import { inverse, solve, type Matrix } from "./linalg";

export interface LsqProblem {
  /** Residuals at p. The length and meaning of each entry must not depend on p. */
  residuals(p: number[]): number[];
  /**
   * Blocks [start, length] of the residual vector that take the Huber loss
   * on their norm, with this scale (in residual units, e.g. px). Every other
   * residual is a plain square.
   */
  robust?: { blocks: [number, number][]; scale: number };
  /** Finite-difference step per parameter. Default 1e-6 * max(1, |p_j|). */
  step?: number[];
}

export interface LsqResult {
  p: number[];
  /** Final value of the objective: sum of squares, Huber on the robust blocks. */
  cost: number;
  residuals: number[];
  /** Huber weight of each residual at the solution (1 for plain squares). */
  weights: number[];
  /** Jacobian of the residuals at the solution (unweighted). */
  J: Matrix;
  iterations: number;
}

/** Huber weights (IRLS form: rho(n) = n^2 inside the scale, 2sn - s^2 beyond). */
function huberWeights(r: number[], robust: LsqProblem["robust"]): number[] {
  const w = new Array<number>(r.length).fill(1);
  if (!robust) return w;
  for (const [start, len] of robust.blocks) {
    let n2 = 0;
    for (let i = start; i < start + len; i++) n2 += r[i] * r[i];
    const n = Math.sqrt(n2);
    if (n > robust.scale) for (let i = start; i < start + len; i++) w[i] = robust.scale / n;
  }
  return w;
}

/** The objective: squares, with Huber on the robust blocks. */
export function robustCost(r: number[], robust: LsqProblem["robust"]): number {
  let c = 0;
  const inBlock = new Uint8Array(r.length);
  if (robust) {
    for (const [start, len] of robust.blocks) {
      let n2 = 0;
      for (let i = start; i < start + len; i++) { n2 += r[i] * r[i]; inBlock[i] = 1; }
      const n = Math.sqrt(n2);
      c += n <= robust.scale ? n2 : 2 * robust.scale * n - robust.scale * robust.scale;
    }
  }
  for (let i = 0; i < r.length; i++) if (!inBlock[i]) c += r[i] * r[i];
  return c;
}

function jacobian(prob: LsqProblem, p: number[], r0: number[]): Matrix {
  const m = r0.length, n = p.length;
  const J: Matrix = Array.from({ length: m }, () => new Array<number>(n).fill(0));
  for (let j = 0; j < n; j++) {
    const h = prob.step?.[j] ?? 1e-6 * Math.max(1, Math.abs(p[j]));
    const q = p.slice();
    q[j] += h;
    const r1 = prob.residuals(q);
    for (let i = 0; i < m; i++) J[i][j] = (r1[i] - r0[i]) / h;
  }
  return J;
}

/** Minimise the problem's objective from p0. */
export function levenbergMarquardt(prob: LsqProblem, p0: number[], maxIter = 100): LsqResult {
  let p = p0.slice();
  let r = prob.residuals(p);
  let cost = robustCost(r, prob.robust);
  let lambda = 1e-3;
  let J = jacobian(prob, p, r);
  let it = 0;
  for (; it < maxIter; it++) {
    const w = huberWeights(r, prob.robust);
    const n = p.length;
    const A: Matrix = Array.from({ length: n }, () => new Array<number>(n).fill(0));
    const g = new Array<number>(n).fill(0);
    for (let i = 0; i < r.length; i++) {
      const Ji = J[i], wi = w[i];
      if (wi === 0) continue;
      for (let a = 0; a < n; a++) {
        if (Ji[a] === 0) continue;
        g[a] += wi * Ji[a] * r[i];
        for (let b = a; b < n; b++) A[a][b] += wi * Ji[a] * Ji[b];
      }
    }
    for (let a = 0; a < n; a++) for (let b = 0; b < a; b++) A[a][b] = A[b][a];

    let improved = false;
    for (let tries = 0; tries < 12; tries++) {
      const M = A.map((row, a) => row.map((v, b) => (a === b ? v + lambda * (v + 1e-9) : v)));
      const d = solve(M, g.map((x) => -x));
      if (!d) { lambda *= 10; continue; }
      const q = p.map((v, k) => v + d[k]);
      const rq = prob.residuals(q);
      const cq = robustCost(rq, prob.robust);
      if (Number.isFinite(cq) && cq < cost) {
        const rel = (cost - cq) / Math.max(cost, 1e-30);
        const step = Math.hypot(...d) / Math.max(1e-12, Math.hypot(...p));
        p = q; r = rq; cost = cq;
        lambda = Math.max(1e-12, lambda / 3);
        improved = true;
        J = jacobian(prob, p, r);
        if (rel < 1e-12 || step < 1e-12) return finish();
        break;
      }
      lambda *= 4;
    }
    if (!improved) break;
  }
  return finish();

  function finish(): LsqResult {
    return { p, cost, residuals: r, weights: huberWeights(r, prob.robust), J, iterations: it };
  }
}

/**
 * Parameter covariance (J^T W J)^-1 * sigma^2 at a solution, with sigma^2
 * estimated from the residuals in `sigmaRows` (the observation residuals,
 * not priors or penalties): their weighted sum of squares over the degrees
 * of freedom left. Null if J^T W J is singular.
 */
export function covariance(res: LsqResult, sigmaRows: number[]): { cov: Matrix; sigma2: number } | null {
  const n = res.p.length;
  const A: Matrix = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < res.J.length; i++) {
    const Ji = res.J[i], wi = res.weights[i];
    for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) A[a][b] += wi * Ji[a] * Ji[b];
  }
  const inv = inverse(A);
  if (!inv) return null;
  let ss = 0;
  for (const i of sigmaRows) ss += res.weights[i] * res.residuals[i] * res.residuals[i];
  const dof = Math.max(1, sigmaRows.length - n);
  const sigma2 = ss / dof;
  return { cov: inv.map((row) => row.map((v) => v * sigma2)), sigma2 };
}
