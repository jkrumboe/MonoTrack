/**
 * Fit one flight on its own: drag-free linear start, then the robust
 * refinement (with drag if enabled). When the linear system is ill
 * conditioned (a flight seen nearly end-on, or very short), the start is
 * instead searched over depth hypotheses along the first detection's ray.
 */
import { pixelRay, type Camera } from "./camera";
import { GRAVITY } from "./dynamics";
import { fitJoint, type FitOptions, type FlightFit, type FlightInput } from "./fit";
import { add, scale, sub, type Vec3 } from "./linalg";
import { linearInit } from "./linearInit";

export interface SingleFlightFit extends FlightFit {
  init: "linear" | "depth-hypotheses";
  linearCond: number | null;
  k: number;
  cost: number;
}

/** Depth hypotheses (m) along the first ray, log-spaced 3 to 30 m. */
export const DEPTH_HYPOTHESES_M = Array.from({ length: 10 }, (_, i) => 3 * Math.pow(10, i / 9));

/** Start states from depth hypotheses: both end detections at the same depth, drag-free between. */
export function depthHypothesisSeeds(cam: Camera, f: FlightInput): { p0: Vec3; v0: Vec3 }[] {
  const a = f.obs[0], b = f.obs[f.obs.length - 1];
  const ra = pixelRay(cam, a.u, a.v), rb = pixelRay(cam, b.u, b.v);
  const T = Math.max(1e-3, b.t - a.t);
  const ta = a.t - f.tStart;
  return DEPTH_HYPOTHESES_M.map((d) => {
    const pa = add(ra.origin, scale(ra.dir, d));
    const pb = add(rb.origin, scale(rb.dir, d));
    // Drag-free: pb = pa + v T - g T^2 / 2 (z), so v = (pb - pa) / T + g T / 2 in z.
    const va = add(scale(sub(pb, pa), 1 / T), [0, 0, 0.5 * GRAVITY * T]);
    // Carry back from the first detection to the flight start.
    const v0: Vec3 = [va[0], va[1], va[2] + GRAVITY * ta];
    const p0: Vec3 = [pa[0] - v0[0] * ta, pa[1] - v0[1] * ta, pa[2] - v0[2] * ta - 0.5 * GRAVITY * ta * ta];
    return { p0, v0 };
  });
}

export function fitFlight(cam: Camera, f: FlightInput, opts: FitOptions): SingleFlightFit {
  if (f.obs.length < 3) throw new Error(`flight ${f.startFrame}-${f.endFrame}: needs at least 3 detections, has ${f.obs.length}`);
  const one = { ...opts, continuity: false };
  const lin = linearInit(cam, f.obs, f.tStart);
  if (lin?.ok) {
    const fit = fitJoint(cam, [f], [lin], one);
    return { ...fit.flights[0], init: "linear", linearCond: lin.cond, k: fit.k, cost: fit.lsq.cost };
  }
  let best: SingleFlightFit | null = null;
  const seeds = [...(lin ? [lin] : []), ...depthHypothesisSeeds(cam, f)];
  for (const s of seeds) {
    const fit = fitJoint(cam, [f], [s], one);
    if (!best || fit.lsq.cost < best.cost) {
      best = { ...fit.flights[0], init: "depth-hypotheses", linearCond: lin?.cond ?? null, k: fit.k, cost: fit.lsq.cost };
    }
  }
  return best!;
}
