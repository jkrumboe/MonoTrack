/**
 * The analyzer's ball track (TrackNet-family output, FrameData) as vb3d
 * detections, and the filters that keep only what looks like the ball in
 * flight. Precision over recall: a missing frame costs little, a false
 * detection bends a flight.
 */
import type { FrameData } from "../hooks/useAnalysis";
import { pixelRay, type Camera } from "./camera";
import { frameScale } from "./rally";
import type { Obs } from "./types";

export interface AdapterOptions {
  width: number;
  height: number;
  /**
   * Use the reference-image positions (ball_ref_pos) the analyzer writes for
   * a moving camera, so a static camera model of the reference frame applies
   * ("virtual static camera"). Default: when present.
   */
  useRef?: boolean;
}

/**
 * Detections from the analyzer's frames. Interpolated positions (filled in
 * by the analyzer between detections) are dropped: only measured ones count.
 */
export function detectionsFromFrames(frames: FrameData[], opts: AdapterOptions): Obs[] {
  const out: Obs[] = [];
  for (const f of frames) {
    if (!f.ball_img_pos || f.ball_interpolated) continue;
    const useRef = opts.useRef ?? f.ball_ref_pos != null;
    const pos = useRef ? f.ball_ref_pos : f.ball_img_pos;
    if (!pos) continue; // camera motion not trusted on this frame
    const d = useRef ? f.ball_ref_diameter_px ?? f.ball_diameter_px : f.ball_diameter_px;
    out.push({
      frame: f.frame,
      t: f.timestamp,
      u: pos[0] * opts.width,
      v: pos[1] * opts.height,
      conf: f.ball_conf ?? 1,
      ...(d != null ? { radiusPx: d / 2 } : {}),
    });
  }
  return out.sort((a, b) => a.t - b.t);
}

export interface VolumeBox {
  x: [number, number];
  y: [number, number];
  z: [number, number];
}
/** The volume a rally's ball stays in (vb3d frame, m): beyond the court by 3 m each end and 2.5 m each side, 10 m up. */
export const PLAY_VOLUME: VolumeBox = { x: [-12, 12], y: [-7, 7], z: [0, 10] };

/** Does the pixel's viewing ray pass through the box? (slab test) */
export function rayHitsBox(cam: Camera, u: number, v: number, box: VolumeBox = PLAY_VOLUME): boolean {
  const { origin, dir } = pixelRay(cam, u, v);
  let lo = 0, hi = Infinity;
  for (const [axis, [a, b]] of [[0, box.x], [1, box.y], [2, box.z]] as const) {
    if (Math.abs(dir[axis]) < 1e-12) {
      if (origin[axis] < a || origin[axis] > b) return false;
      continue;
    }
    let t1 = (a - origin[axis]) / dir[axis], t2 = (b - origin[axis]) / dir[axis];
    if (t1 > t2) [t1, t2] = [t2, t1];
    lo = Math.max(lo, t1);
    hi = Math.min(hi, t2);
    if (lo > hi) return false;
  }
  return true;
}

/** (1) Drop detections whose ray misses the play volume (crowd, scoreboard, the far stands). */
export const filterPlayVolume = (cam: Camera, obs: Obs[], box: VolumeBox = PLAY_VOLUME) =>
  obs.filter((o) => rayHitsBox(cam, o.u, o.v, box));

/**
 * (2) Drop runs of detections that stay put: at least `minFrames`
 * consecutive detections (10 at 30 fps, scaled above 45 fps) all within
 * `radiusPx` of their mean. A ball on the floor, in a hand or in a ball cart
 * is not in flight.
 */
export function filterStatic(obs: Obs[], opts: { fps?: number; minFrames?: number; radiusPx?: number } = {}): Obs[] {
  const n = opts.minFrames ?? Math.round(10 * frameScale(opts.fps));
  const r = opts.radiusPx ?? 3;
  const drop = new Uint8Array(obs.length);
  for (let i = 0; i + n <= obs.length; i++) {
    const win = obs.slice(i, i + n);
    if (win[n - 1].frame - win[0].frame !== n - 1) continue; // consecutive frames only
    const mu = win.reduce((a, o) => a + o.u, 0) / n, mv = win.reduce((a, o) => a + o.v, 0) / n;
    if (win.every((o) => Math.hypot(o.u - mu, o.v - mv) <= r)) for (let k = i; k < i + n; k++) drop[k] = 1;
  }
  return obs.filter((_, i) => !drop[i]);
}

export interface LinkOptions {
  /** Measurement noise (px). Default 2. */
  sigmaPx?: number;
  /** Jerk noise (px/s^3) of the constant-acceleration model. Default 3e4. */
  jerkPx?: number;
  /** Mahalanobis gate (chi-square, 2 dof). Default 13.8 (99.9%). */
  gate?: number;
  /** A tracklet stays open for this long without a detection (s). Default 0.3. */
  maxGapS?: number;
  /** Tracklets with fewer detections are dropped. Default 3. */
  minLength?: number;
}

export interface Tracklet {
  obs: Obs[];
}

/**
 * (3) Link detections into tracklets with a constant-acceleration Kalman
 * filter in image space (state u, v and their rates and accelerations, dt
 * from the timestamps). Each detection joins the open tracklet it gates best
 * with, or starts a new one; a large jump therefore breaks the track (a new
 * tracklet starts, often at a contact). Short tracklets (lone false
 * detections) are dropped.
 */
export function linkTracks(obs: Obs[], opts: LinkOptions = {}): Tracklet[] {
  const sig = opts.sigmaPx ?? 2, q = opts.jerkPx ?? 3e4, gate = opts.gate ?? 13.8;
  const maxGap = opts.maxGapS ?? 0.3, minLen = opts.minLength ?? 3;
  const tracks: { kf: [Kalman1D, Kalman1D]; t: number; obs: Obs[] }[] = [];
  for (const o of obs) {
    let best = -1, bestD = gate;
    tracks.forEach((tr, i) => {
      const dt = o.t - tr.t;
      if (dt <= 0 || dt > maxGap) return;
      const [pu, pv] = tr.kf.map((k) => k.predict(dt, q));
      const d = (o.u - pu.x) ** 2 / (pu.var + sig * sig) + (o.v - pv.x) ** 2 / (pv.var + sig * sig);
      if (d < bestD) { bestD = d; best = i; }
    });
    if (best >= 0) {
      const tr = tracks[best];
      const dt = o.t - tr.t;
      tr.kf[0].update(dt, q, o.u, sig);
      tr.kf[1].update(dt, q, o.v, sig);
      tr.t = o.t;
      tr.obs.push(o);
    } else {
      tracks.push({ kf: [new Kalman1D(o.u), new Kalman1D(o.v)], t: o.t, obs: [o] });
    }
  }
  return tracks.filter((t) => t.obs.length >= minLen).map((t) => ({ obs: t.obs }));
}

/** One image axis of the constant-acceleration filter: state [x, x', x'']. */
class Kalman1D {
  x: number[];
  P: number[][];
  constructor(x0: number) {
    this.x = [x0, 0, 0];
    // Unknown start: rate up to ~3000 px/s (a spike), acceleration ~3000 px/s^2.
    this.P = [[4, 0, 0], [0, 3000 ** 2, 0], [0, 0, 3000 ** 2]];
  }
  private propagate(dt: number, q: number) {
    const F = [[1, dt, 0.5 * dt * dt], [0, 1, dt], [0, 0, 1]];
    const x = F.map((r) => r[0] * this.x[0] + r[1] * this.x[1] + r[2] * this.x[2]);
    const FP = F.map((r) => [0, 1, 2].map((j) => r[0] * this.P[0][j] + r[1] * this.P[1][j] + r[2] * this.P[2][j]));
    const P = FP.map((r) => [0, 1, 2].map((j) => r[0] * F[j][0] + r[1] * F[j][1] + r[2] * F[j][2]));
    // White-jerk process noise.
    const d2 = dt * dt, d3 = d2 * dt, d4 = d3 * dt, d5 = d4 * dt;
    const Q = [[d5 / 20, d4 / 8, d3 / 6], [d4 / 8, d3 / 3, d2 / 2], [d3 / 6, d2 / 2, dt]];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) P[i][j] += q * q * Q[i][j];
    return { x, P };
  }
  predict(dt: number, q: number): { x: number; var: number } {
    const { x, P } = this.propagate(dt, q);
    return { x: x[0], var: P[0][0] };
  }
  update(dt: number, q: number, z: number, sig: number) {
    const { x, P } = this.propagate(dt, q);
    const S = P[0][0] + sig * sig;
    const K = [P[0][0] / S, P[1][0] / S, P[2][0] / S];
    const y = z - x[0];
    this.x = x.map((v, i) => v + K[i] * y);
    this.P = P.map((r, i) => r.map((v, j) => v - K[i] * P[0][j]));
  }
}

export interface FilterReport {
  input: number;
  outsideVolume: number;
  static: number;
  unlinked: number;
  kept: number;
  tracklets: number;
  /** First frame of each tracklet: candidate contacts. */
  trackStarts: number[];
}

/** All three filters in order. */
export function filterDetections(cam: Camera, obs: Obs[], opts: { fps?: number; link?: LinkOptions; box?: VolumeBox } = {}): { obs: Obs[]; report: FilterReport } {
  const inVol = filterPlayVolume(cam, obs, opts.box);
  const moving = filterStatic(inVol, { fps: opts.fps });
  const tracks = linkTracks(moving, opts.link);
  const kept = tracks.flatMap((t) => t.obs).sort((a, b) => a.t - b.t);
  return {
    obs: kept,
    report: {
      input: obs.length,
      outsideVolume: obs.length - inVol.length,
      static: inVol.length - moving.length,
      unlinked: moving.length - kept.length,
      kept: kept.length,
      tracklets: tracks.length,
      trackStarts: tracks.map((t) => t.obs[0].frame).sort((a, b) => a - b),
    },
  };
}
