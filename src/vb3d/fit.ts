/**
 * The physics fit shared by single flights and whole rallies.
 *
 * Unknowns: each flight's start state (p0, v0) at its start time, plus the
 * drag k when it is fitted (one k shared by every flight). Residuals:
 *  - reprojection error of each detection (px), weighted by sqrt(confidence),
 *    under a Huber loss on the 2D error (scale ~2 px), so a stray detection
 *    pulls linearly, not quadratically;
 *  - soft walls: the ball stays above the floor, inside the hall and away
 *    from the camera;
 *  - apparent ball size: the radius a detection measured gives its depth
 *    (f R / r), as a log-depth residual; the one cue that fixes depth
 *    without gravity, so short and end-on flights are no longer guesses;
 *  - the drag prior, when k is fitted;
 *  - (rallies) continuity: flight j ends where flight j+1 starts, at the
 *    contact time; a floor contact holds the ball at its radius above the floor.
 */
import { cameraCenter, cameraDepth, project, undistortNormalized, type Camera } from "./camera";
import { BALL_RADIUS_M } from "./court";
import { simulate } from "./dynamics";
import { covariance, levenbergMarquardt, type LsqResult } from "./lm";
import { norm, sub, type Matrix, type Vec3 } from "./linalg";
import { DEFAULT_HALL, type DragMode, type HallBounds, type Obs } from "./types";

/** One flight to fit: the ball between two contacts. */
export interface FlightInput {
  /** Contact times (s) bounding the flight; p0 is the state at tStart. */
  tStart: number;
  tEnd: number;
  startFrame: number;
  endFrame: number;
  startContact?: string;
  endContact?: string;
  obs: Obs[];
}

export interface FitOptions {
  drag: DragMode;
  /** Huber scale on the reprojection error (px). Default 2. */
  huberPx?: number;
  hall?: HallBounds;
  /** Continuity stiffness (px of cost per metre of gap at a contact). Default 75: ~2 cm per 1.5 px. */
  continuityPxPerM?: number;
  /** Wall stiffness (px per metre outside the hall). Default 50. */
  wallPxPerM?: number;
  /** Join consecutive flights at their contacts (rally fit). */
  continuity?: boolean;
  /**
   * After the robust fit, drop detections more than OUTLIER_PX off it and
   * fit again (default true). Huber bounds an outlier's pull but does not
   * remove it, and on a short flight two stray detections in ten still bend
   * the path by metres.
   */
  rejectOutliers?: boolean;
  /**
   * The apparent-size depth cue (default on; used where a detection has
   * radiusPx). false turns it off. Same form and numbers as the app solver's
   * size prior (ballReconstruction.ts sizeDepthWeight / sizeDepthOutlier).
   */
  size?: false | SizeCueOptions;
}

export interface SizeCueOptions {
  /**
   * Residual px per unit of log-depth error. Default 10: a size reading
   * ~15% noisy is worth about one 1.5 px position.
   */
  weightPx?: number;
  /**
   * Fit one scale on the size-implied depths, shared by the flights fitted
   * together (default true), with a prior of this width (log units, 0.15).
   * Measured size is biased (motion blur, the colour mask bleeding into the
   * crowd), and at 20 m a 1% bias is 20 cm. Flights whose depth gravity
   * already fixes calibrate the scale; short and end-on ones then use it.
   * 0 holds the scale at 1.
   */
  scalePrior?: number;
  /** Size measurements off the fit by more than this in log depth (~35%) are dropped in the outlier pass. */
  outlierLog?: number;
}

export const SIZE_WEIGHT_PX = 10;
export const SIZE_SCALE_PRIOR = 0.15;
export const SIZE_OUTLIER_LOG = 0.35;

export interface FlightFit {
  t0: number;
  tEnd: number;
  p0: Vec3;
  v0: Vec3;
  /** Reprojection RMSE over the inlier detections (px). */
  rmsePx: number;
  /** Detections more than OUTLIER_PX off the fit (rejected ones included). */
  outliers: number;
  /** Detections the final fit used. */
  nObs: number;
  /** Of those, how many contributed their apparent size. */
  nSize: number;
  usedFrames: number[];
  /** Detections dropped as outliers. */
  rejectedFrames: number[];
  /** Standard deviation of the distance from the camera mid-flight (m). */
  depthSigmaM: number;
  flagged: boolean;
  flags: string[];
  /** Fitted time (s) of the contact ending this flight, when flights are joined. */
  endContactT?: number;
}

/** A detection this far off the fitted path (px) counts as an outlier in the RMSE. */
export const OUTLIER_PX = 10;
/** Flags: depth uncertainty and reprojection error above these. */
export const FLAG_DEPTH_SIGMA_M = 0.5;
export const FLAG_RMSE_PX = 4;
/** The ball keeps at least this far from the camera centre (m). */
export const CAMERA_KEEPOUT_M = 2;

export interface JointFit {
  flights: FlightFit[];
  k: number;
  /** Fitted scale on the size-implied depths (1 when not fitted). */
  sizeScale: number;
  lsq: LsqResult;
}

const dragK = (drag: DragMode, p: number[]) =>
  drag.mode === "off" ? 0 : drag.mode === "fixed" ? drag.k : p[p.length - 1];

/**
 * Parameter layout: 6 per flight (p0, v0); then, when flights are joined,
 * one contact-time offset per contact between them; then k when fitted.
 * A cut gives a contact only to the nearest frame, and at 20 m/s half a
 * frame is 30 cm of gap between the two paths, so the time they meet is
 * fitted (both sides have detections, so it is well determined), held near
 * the cut by a prior of half a frame.
 */
const nContactParams = (flights: FlightInput[], opts: FitOptions) => (opts.continuity ? Math.max(0, flights.length - 1) : 0);

/** Prior width of the size scale, 0 when it is not fitted. */
const sizeScalePrior = (opts: FitOptions) => (opts.size === false ? 0 : opts.size?.scalePrior ?? SIZE_SCALE_PRIOR);
/** Index of the log size scale parameter (after the contact offsets, before k), or -1. */
const sizeScaleIdx = (flights: FlightInput[], opts: FitOptions) =>
  sizeScalePrior(opts) > 0 ? 6 * flights.length + nContactParams(flights, opts) : -1;
const logScaleOf = (p: number[], idx: number) => (idx >= 0 ? p[idx] : 0);

function medianFrameInterval(flights: FlightInput[]): number {
  const gaps: number[] = [];
  for (const f of flights) for (let i = 1; i < f.obs.length; i++) gaps.push(f.obs[i].t - f.obs[i - 1].t);
  gaps.sort((a, b) => a - b);
  return gaps.length ? gaps[Math.floor(gaps.length / 2)] : 1 / 30;
}

/**
 * Depth (m, along the camera axis) the detection's apparent radius implies:
 * f R / r, with r taken back through the k1 distortion at that point.
 */
export function sizeDepth(cam: Camera, o: Obs): number | null {
  if (!(o.radiusPx && o.radiusPx > 0)) return null;
  const [x, y] = undistortNormalized(cam, o.u, o.v);
  const r = o.radiusPx / (1 + cam.k1 * (x * x + y * y));
  return (cam.f * BALL_RADIUS_M) / r;
}

/** Times (relative to the flight start) at which the walls are checked: each detection and the mid-point. */
const wallTimes = (f: FlightInput) => [...f.obs.map((o) => o.t - f.tStart), 0.5 * (f.tEnd - f.tStart)];

/** Build the least-squares problem for the flights; returns it with the rows that are observations. */
function buildProblem(cam: Camera, flights: FlightInput[], opts: FitOptions) {
  const hall = opts.hall ?? DEFAULT_HALL;
  const W = opts.wallPxPerM ?? 50;
  const Wc = opts.continuityPxPerM ?? 75;
  const C = cameraCenter(cam);
  const nF = flights.length;
  const joined = nContactParams(flights, opts) > 0;
  const halfFrame = 0.5 * medianFrameInterval(flights);
  const blocks: [number, number][] = [];
  const obsRows: number[] = [];
  let nRes = 0;
  // Layout pass (fixed across evaluations): robust blocks and observation rows.
  for (const f of flights) {
    for (let i = 0; i < f.obs.length; i++) {
      blocks.push([nRes, 2]);
      obsRows.push(nRes, nRes + 1);
      nRes += 2;
    }
  }

  const sizeW = opts.size === false ? 0 : opts.size?.weightPx ?? SIZE_WEIGHT_PX;
  const iScale = sizeScaleIdx(flights, opts);
  // Per flight: (index of the detection, depth its size implies).
  const sizeTerms = flights.map((f) =>
    sizeW > 0 ? f.obs.flatMap((o, i) => { const d = sizeDepth(cam, o); return d ? [[i, d] as [number, number]] : []; }) : [],
  );

  const residuals = (p: number[]): number[] => {
    const k = dragK(opts.drag, p);
    const r: number[] = [];
    const ends: { pos: Vec3; meetEnd?: Vec3; meetStart?: Vec3 }[] = [];
    const walls: number[] = [];
    const sizePos: Vec3[][] = [];
    flights.forEach((f, j) => {
      const p0: Vec3 = [p[6 * j], p[6 * j + 1], p[6 * j + 2]];
      const v0: Vec3 = [p[6 * j + 3], p[6 * j + 4], p[6 * j + 5]];
      const wt = wallTimes(f);
      const times = [...f.obs.map((o) => o.t - f.tStart), ...wt.slice(f.obs.length), f.tEnd - f.tStart];
      // Where this flight is at the fitted contact times either side.
      const hasNext = joined && j + 1 < nF, hasPrev = joined && j > 0;
      if (hasNext) times.push(f.tEnd - f.tStart + p[6 * nF + j]);
      if (hasPrev) times.push(p[6 * nF + j - 1]);
      const { pos } = simulate(p0, v0, k, times);
      sizePos[j] = pos;
      f.obs.forEach((o, i) => {
        const q = project(cam, pos[i]);
        const s = Math.sqrt(Math.max(0.05, o.conf));
        if (!q) r.push(1e3, 1e3);
        else r.push(s * (q[0] - o.u), s * (q[1] - o.v));
      });
      // Walls at the detections and the mid-point.
      for (let i = 0; i < wt.length; i++) {
        const X = pos[i];
        walls.push(
          Math.max(0, BALL_RADIUS_M - X[2]) * W,
          Math.max(0, X[2] - hall.maxZ) * W,
          Math.max(0, Math.abs(X[0]) - hall.maxAbsX) * W,
          Math.max(0, Math.abs(X[1]) - hall.maxAbsY) * W,
          // Not at the camera: X = camera centre satisfies the projection
          // trivially, and an end-on flight can slide there.
          Math.max(0, CAMERA_KEEPOUT_M - norm(sub(X, C))) * W,
        );
      }
      const nEnd = wt.length;
      ends.push({
        pos: pos[nEnd],
        meetEnd: hasNext ? pos[nEnd + 1] : undefined,
        meetStart: hasPrev ? pos[nEnd + 1 + (hasNext ? 1 : 0)] : undefined,
      });
    });
    r.push(...walls);
    if (joined) {
      for (let j = 0; j + 1 < nF; j++) {
        const gap = sub(ends[j].meetEnd!, ends[j + 1].meetStart!);
        r.push(gap[0] * Wc, gap[1] * Wc, gap[2] * Wc, p[6 * nF + j] / halfFrame);
      }
    }
    // Floor contacts hold the ball at its radius above the floor.
    flights.forEach((f, j) => {
      if (f.endContact === "floor") r.push((ends[j].pos[2] - BALL_RADIUS_M) * Wc);
      if (f.startContact === "floor") r.push((p[6 * j + 2] - BALL_RADIUS_M) * Wc);
    });
    if (opts.drag.mode === "fit") r.push((k - opts.drag.prior) / opts.drag.sigma);
    // Apparent size, last (its rows are robust blocks of one).
    sizePos.forEach((pos, j) => {
      for (const [i, dSize] of sizeTerms[j]) {
        const d = cameraDepth(cam, pos[i]);
        r.push(d > 0.5 ? sizeW * (Math.log(d) - Math.log(dSize) - logScaleOf(p, iScale)) : sizeW * 5);
      }
    });
    if (iScale >= 0) r.push(p[iScale] / sizeScalePrior(opts));
    return r;
  };
  // Wall rows follow the observation rows: 5 per wall time, flight by flight.
  const wallRows: [number, number][] = [];
  let w0 = nRes;
  for (const f of flights) {
    const n = 5 * (f.obs.length + 1);
    wallRows.push([w0, n]);
    w0 += n;
  }
  // Size rows close the vector: count everything before them.
  let nBefore = w0 + (joined ? 4 * (nF - 1) : 0) + (opts.drag.mode === "fit" ? 1 : 0);
  for (const f of flights) nBefore += (f.endContact === "floor" ? 1 : 0) + (f.startContact === "floor" ? 1 : 0);
  for (const t of sizeTerms) for (let i = 0; i < t.length; i++) blocks.push([nBefore++, 1]);
  return { problem: { residuals, robust: { blocks, scale: opts.huberPx ?? 2 } }, obsRows, wallRows };
}

/** Fit the flights jointly from a starting state per flight (and k). */
export function fitJoint(cam: Camera, input: FlightInput[], seeds: { p0: Vec3; v0: Vec3 }[], opts: FitOptions): JointFit {
  const x0 = seeds.flatMap((s) => [...s.p0, ...s.v0]);
  x0.push(...new Array<number>(nContactParams(input, opts)).fill(0));
  if (sizeScaleIdx(input, opts) >= 0) x0.push(0);
  if (opts.drag.mode === "fit") x0.push(opts.drag.prior);
  let flights = input;
  let { problem, obsRows, wallRows } = buildProblem(cam, flights, opts);
  let lsq = levenbergMarquardt(problem, x0, 200);
  if (opts.rejectOutliers !== false) {
    const outLog = opts.size === false ? Infinity : opts.size?.outlierLog ?? SIZE_OUTLIER_LOG;
    let sizeDropped = false;
    const kept = flights.map((f, j) => f.obs
      .filter((_, i) => obsError(cam, lsq.p, opts.drag, j, f, i) <= OUTLIER_PX)
      // A bad size reading (ball merged with a shirt) loses its size, not its position.
      .map((o, _i, arr) => {
        if (sizeLogError(cam, lsq.p, opts.drag, j, f, o, logScaleOf(lsq.p, sizeScaleIdx(flights, opts))) <= outLog) return o;
        // As with detections: when the fit disowns more than a quarter of the
        // sizes, the fit is wrong, not the sizes.
        const sized = arr.filter((x) => x.radiusPx);
        const bad = sized.filter((x) => sizeLogError(cam, lsq.p, opts.drag, j, f, x, logScaleOf(lsq.p, sizeScaleIdx(flights, opts))) > outLog).length;
        if (bad > 0.25 * sized.length) return o;
        sizeDropped = true;
        return { ...o, radiusPx: undefined };
      }));
    // A flight keeps all its detections when the fit disowns more than a
    // quarter of them (the fit is wrong, not the detections), and a lone
    // flight rather than fall under three.
    const keep = (j: number) =>
      kept[j].length >= 0.75 * flights[j].obs.length && (opts.continuity || kept[j].length >= 3);
    if (sizeDropped || kept.some((o, j) => keep(j) && o.length < flights[j].obs.length)) {
      // A flight that keeps all its detections still loses its bad sizes.
      flights = flights.map((f, j) => ({ ...f, obs: keep(j) ? kept[j] : f.obs.map((o) => kept[j].find((x) => x.frame === o.frame) ?? o) }));
      ({ problem, obsRows, wallRows } = buildProblem(cam, flights, opts));
      lsq = levenbergMarquardt(problem, lsq.p, 200);
    }
  }
  const k = dragK(opts.drag, lsq.p);
  // The walls are limits, not measurements: a flight pressed against one
  // would otherwise borrow the wall's stiffness as certainty. Leave them out
  // of the covariance and flag the flight instead.
  const noWalls = { ...lsq, weights: lsq.weights.slice() };
  for (const [a, n] of wallRows) for (let i = a; i < a + n; i++) noWalls.weights[i] = 0;
  const cov = covariance(noWalls, obsRows);
  const C = cameraCenter(cam);
  const result = flights.map((f, j): FlightFit => {
    const p0: Vec3 = [lsq.p[6 * j], lsq.p[6 * j + 1], lsq.p[6 * j + 2]];
    const v0: Vec3 = [lsq.p[6 * j + 3], lsq.p[6 * j + 4], lsq.p[6 * j + 5]];
    const { pos } = simulate(p0, v0, k, f.obs.map((o) => o.t - f.tStart));
    const errs = f.obs.map((o, i) => {
      const q = project(cam, pos[i]);
      return q ? Math.hypot(q[0] - o.u, q[1] - o.v) : Infinity;
    });
    const inl = errs.filter((e) => e <= OUTLIER_PX);
    const rmsePx = inl.length ? Math.sqrt(inl.reduce((a, e) => a + e * e, 0) / inl.length) : NaN;
    const depthSigmaM = cov ? depthSigma(lsq.p, cov.cov, j, f, C, opts.drag) : Infinity;
    const flags: string[] = [];
    if (!(depthSigmaM <= FLAG_DEPTH_SIGMA_M)) flags.push(`depth sigma ${depthSigmaM.toFixed(2)} m > ${FLAG_DEPTH_SIGMA_M} m`);
    if (rmsePx > FLAG_RMSE_PX) flags.push(`rmse ${rmsePx.toFixed(2)} px > ${FLAG_RMSE_PX} px`);
    const [wa, wn] = wallRows[j];
    if (lsq.residuals.slice(wa, wa + wn).some((v) => v > 0.5)) flags.push("held in by the hall walls (depth not fixed by the data)");
    const nC = nContactParams(flights, opts);
    const endContactT = nC > 0 && j + 1 < flights.length ? f.tEnd + lsq.p[6 * flights.length + j] : undefined;
    const used = new Set(f.obs.map((o) => o.frame));
    const rejectedFrames = input[j].obs.filter((o) => !used.has(o.frame)).map((o) => o.frame);
    return {
      t0: f.tStart, tEnd: f.tEnd, p0, v0, rmsePx, outliers: errs.length - inl.length + rejectedFrames.length,
      nObs: f.obs.length, nSize: f.obs.filter((o) => sizeDepth(cam, o) != null).length * (opts.size === false ? 0 : 1), usedFrames: [...used], rejectedFrames, depthSigmaM, flagged: flags.length > 0, flags,
      ...(endContactT !== undefined ? { endContactT } : {}),
    };
  });
  return { flights: result, k, lsq, sizeScale: Math.exp(logScaleOf(lsq.p, sizeScaleIdx(flights, opts))) };
}

/** |log depth error| of a detection's size reading under parameters p (0 without one). */
function sizeLogError(cam: Camera, p: number[], drag: DragMode, j: number, f: FlightInput, o: Obs, logScale = 0): number {
  const dSize = sizeDepth(cam, o);
  if (!dSize) return 0;
  const X = simulate([p[6 * j], p[6 * j + 1], p[6 * j + 2]], [p[6 * j + 3], p[6 * j + 4], p[6 * j + 5]], dragK(drag, p), [o.t - f.tStart]).pos[0];
  const d = cameraDepth(cam, X);
  return d > 0.5 ? Math.abs(Math.log(d) - Math.log(dSize) - logScale) : Infinity;
}

/** Pixel error of detection i of flight j under parameters p. */
function obsError(cam: Camera, p: number[], drag: DragMode, j: number, f: FlightInput, i: number): number {
  const X = simulate([p[6 * j], p[6 * j + 1], p[6 * j + 2]], [p[6 * j + 3], p[6 * j + 4], p[6 * j + 5]], dragK(drag, p), [f.obs[i].t - f.tStart]).pos[0];
  const q = project(cam, X);
  return q ? Math.hypot(q[0] - f.obs[i].u, q[1] - f.obs[i].v) : Infinity;
}

/**
 * Standard deviation of the ball's distance from the camera at the middle
 * of flight j, by first-order propagation of the parameter covariance.
 */
function depthSigma(p: number[], cov: Matrix, j: number, f: FlightInput, C: Vec3, drag: DragMode): number {
  const tMid = f.obs.length ? 0.5 * (f.obs[0].t + f.obs[f.obs.length - 1].t) - f.tStart : 0.5 * (f.tEnd - f.tStart);
  const idx = [0, 1, 2, 3, 4, 5].map((i) => 6 * j + i);
  if (drag.mode === "fit") idx.push(p.length - 1);
  const depth = (q: number[]) => {
    const k = dragK(drag, q);
    const X = simulate([q[6 * j], q[6 * j + 1], q[6 * j + 2]], [q[6 * j + 3], q[6 * j + 4], q[6 * j + 5]], k, [tMid]).pos[0];
    return norm(sub(X, C));
  };
  const d0 = depth(p);
  const g = idx.map((i) => {
    const h = 1e-6 * Math.max(1, Math.abs(p[i]));
    const q = p.slice();
    q[i] += h;
    return (depth(q) - d0) / h;
  });
  let v = 0;
  for (let a = 0; a < idx.length; a++) for (let b = 0; b < idx.length; b++) v += g[a] * cov[idx[a]][idx[b]] * g[b];
  return Math.sqrt(Math.max(0, v));
}
