/**
 * Drag-free linear solve for one flight's start state (p0, v0).
 *
 * With P = K [R | t], a world point X projects to u = P1.X / P3.X,
 * v = P2.X / P3.X. Cross-multiplied, u (P3.X) - P1.X = 0 and
 * v (P3.X) - P2.X = 0. Substituting X(tau) = p0 + v0 tau + g tau^2 / 2 makes
 * both equations linear in (p0, v0); the known gravity term moves to the
 * right-hand side, so the system is non-homogeneous and its least-squares
 * solution is metric (depth comes from gravity).
 *
 * Each row's residual is the pixel error times the point's depth, so the
 * solve is repeated with rows divided by the depth of the previous solution
 * (two passes), which brings the cost close to plain pixel error.
 */
import { cameraDepth, projectionMatrix, undistortPixel, type Camera } from "./camera";
import { GRAVITY, positionNoDrag } from "./dynamics";
import { lstsq, scaledConditionNumber, type Matrix, type Vec3 } from "./linalg";
import type { Obs } from "./types";

export interface LinearInit {
  p0: Vec3;
  v0: Vec3;
  /** Condition number of the (column-scaled) final system. */
  cond: number;
  /** Well posed: finite, conditioned under the limit and in front of the camera throughout. */
  ok: boolean;
}

/** Above this the drag-free system is treated as ill conditioned. */
export const MAX_LINEAR_COND = 1e5;
/** A solution passing this close to the camera (m) is the DLT degeneracy (X = camera centre satisfies the equations), not a flight. */
const MIN_DEPTH_M = 1.5;

export function linearInit(cam: Camera, obs: Obs[], t0: number): LinearInit | null {
  if (obs.length < 3) return null;
  const P = projectionMatrix(cam);
  const rows = obs.map((o) => {
    const [u, v] = undistortPixel(cam, o.u, o.v);
    const tau = o.t - t0;
    const w = Math.sqrt(Math.max(0.05, o.conf));
    const eq = (img: number, Pi: number[]) => {
      const a = [0, 1, 2, 3].map((j) => img * P[2][j] - Pi[j]);
      return {
        row: [a[0], a[1], a[2], a[0] * tau, a[1] * tau, a[2] * tau],
        rhs: -(a[3] - 0.5 * GRAVITY * tau * tau * a[2]),
      };
    };
    return { tau, w, eqs: [eq(u, P[0]), eq(v, P[1])] };
  });

  let sol: number[] | null = null;
  let A: Matrix = [];
  for (let pass = 0; pass < 3; pass++) {
    A = [];
    const b: number[] = [];
    for (const r of rows) {
      let s = r.w;
      if (sol) {
        const d = cameraDepth(cam, positionNoDrag([sol[0], sol[1], sol[2]], [sol[3], sol[4], sol[5]], r.tau));
        if (d > 0.5) s /= d;
      }
      for (const e of r.eqs) {
        A.push(e.row.map((x) => x * s));
        b.push(e.rhs * s);
      }
    }
    const next = lstsq(A, b);
    if (!next) return null;
    sol = next;
  }
  const s = sol!;
  const p0: Vec3 = [s[0], s[1], s[2]], v0: Vec3 = [s[3], s[4], s[5]];
  const cond = scaledConditionNumber(A);
  const inFront = rows.every((r) => cameraDepth(cam, positionNoDrag(p0, v0, r.tau)) > MIN_DEPTH_M);
  return { p0, v0, cond, ok: Number.isFinite(cond) && cond < MAX_LINEAR_COND && inFront };
}
