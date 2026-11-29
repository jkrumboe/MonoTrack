/**
 * Synthetic cameras, flights and observations for testing the vb3d fitter.
 * Everything is seeded, so a test sees the same noise on every run.
 */
import { cameraDepth, lookAtCamera, project, type Camera } from "./camera";
import { BALL_RADIUS_M, courtKeypoints, DEFAULT_COURT, DEFAULT_DRAG_K, type CourtSpec } from "./court";
import { simulate } from "./dynamics";
import type { Click } from "./calibrate";
import type { Vec3 } from "./linalg";
import type { Obs } from "./types";

/** Deterministic uniform [0, 1) generator (mulberry32). */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard normal sample (Box-Muller) from a uniform generator. */
export function gaussian(rand: () => number): number {
  const u = Math.max(1e-12, rand()), v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/** The test camera: 6 m behind the x = -9 baseline, 4 m up, f = 1500 px, 1920x1080. */
export function behindBaselineCamera(k1 = 0): Camera {
  return lookAtCamera([-15, 0, 4], [-1, 0, 0.5], 1500, 1920, 1080, k1);
}

/** A broadcast-style side camera: 15 m off the sideline, 6 m up. */
export function sideCamera(): Camera {
  return lookAtCamera([0, -19.5, 6], [0, 0, 1], 1700, 1920, 1080);
}

/** Court keypoints the camera sees, clicked with Gaussian noise (px). */
export function noisyClicks(cam: Camera, sigmaPx: number, seed: number, court: CourtSpec = DEFAULT_COURT): Click[] {
  const rand = rng(seed);
  const out: Click[] = [];
  for (const [name, world] of Object.entries(courtKeypoints(court))) {
    const q = project(cam, world);
    if (!q || q[0] < 0 || q[1] < 0 || q[0] >= cam.width || q[1] >= cam.height) continue;
    out.push({ name, world, px: [q[0] + sigmaPx * gaussian(rand), q[1] + sigmaPx * gaussian(rand)] });
  }
  return out;
}

export interface Shot {
  name: string;
  p0: Vec3;
  v0: Vec3;
  /** Flight time (s) if it does not end on the floor first. */
  maxT: number;
}

/** Typical shots, vb3d frame (camera end is x < 0). */
export const SHOTS: Record<"serve" | "pass" | "set" | "spike", Shot> = {
  // Jump-float serve from behind the near baseline into the far court.
  serve: { name: "serve", p0: [-10, 1, 2.9], v0: [17, -0.6, 3.2], maxT: 3 },
  // Reception in the far court up to the setter near the net.
  pass: { name: "pass", p0: [6.5, -1.5, 0.8], v0: [-4.2, 1.6, 7.5], maxT: 1.6 },
  // Outside set along the net.
  set: { name: "set", p0: [0.8, 0.5, 2.6], v0: [0.1, 3.4, 4.8], maxT: 1.2 },
  // Spike from the far side down into the near court, towards the camera.
  spike: { name: "spike", p0: [1.2, 3.4, 3.2], v0: [-17, -3.5, -5.5], maxT: 1 },
};

/** Timestamps (s) at fps from t0 over `duration`; jitter (s) makes them uneven like a phone's VFR. */
export function frameTimes(t0: number, duration: number, fps: number, jitterS = 0, seed = 1): number[] {
  const rand = rng(seed);
  const n = Math.floor(duration * fps + 1e-9) + 1;
  return Array.from({ length: n }, (_, i) => t0 + i / fps + (i > 0 && i < n - 1 ? jitterS * (rand() * 2 - 1) : 0));
}

/** When (s after the start) and where the ball reaches the floor, or null within maxT. */
export function landing(p0: Vec3, v0: Vec3, k: number, maxT: number): { t: number; pos: Vec3 } | null {
  const dt = 1e-3;
  const ts = Array.from({ length: Math.ceil(maxT / dt) + 1 }, (_, i) => i * dt);
  const { pos } = simulate(p0, v0, k, ts);
  for (let i = 1; i < pos.length; i++) {
    if (pos[i][2] <= BALL_RADIUS_M && pos[i - 1][2] > BALL_RADIUS_M) {
      const a = (pos[i - 1][2] - BALL_RADIUS_M) / (pos[i - 1][2] - pos[i][2]);
      const P: Vec3 = [0, 1, 2].map((j) => pos[i - 1][j] + a * (pos[i][j] - pos[i - 1][j])) as Vec3;
      return { t: ts[i - 1] + a * dt, pos: P };
    }
  }
  return null;
}

export interface ObserveOptions {
  sigmaPx: number;
  /** Detections replaced by a false one 30-80 px off. */
  outliers?: number;
  /** Fraction of frames with no detection. */
  missing?: number;
  seed?: number;
  /** First frame number. */
  frame0?: number;
  /** Frame-time jitter (s), like a phone's variable frame rate. */
  jitterS?: number;
  /** Measure the ball's apparent radius with this relative noise (e.g. 0.15); none when unset. */
  sizeNoise?: number;
  /** Added to every measured radius (px): the colour mask bleeding into the crowd. */
  sizeBiasPx?: number;
}

export interface SimFlight {
  times: number[];
  truth: Vec3[];
  obs: Obs[];
  /** Duration until landing (or maxT). */
  duration: number;
}

/** Fly a shot with drag, sample it at `fps` and observe it through `cam` with noise. */
export function simulateShot(cam: Camera, shot: Shot, fps: number, opts: ObserveOptions, k = DEFAULT_DRAG_K, t0 = 0): SimFlight {
  const land = landing(shot.p0, shot.v0, k, shot.maxT);
  const duration = land ? land.t : shot.maxT;
  const times = frameTimes(t0, duration, fps);
  const { pos } = simulate(shot.p0, shot.v0, k, times.map((t) => t - t0));
  return { times, truth: pos, obs: observe(cam, times, pos, opts), duration };
}

/** The ball's apparent radius (px): f R / depth, scaled by the lens distortion across the ray (1 + k1 r^2). */
export function apparentRadius(cam: Camera, X: Vec3): number {
  const d = cameraDepth(cam, X);
  const Xc = [0, 1].map((k) => cam.R[k][0] * X[0] + cam.R[k][1] * X[1] + cam.R[k][2] * X[2] + cam.t[k]);
  const x = Xc[0] / d, y = Xc[1] / d;
  return ((cam.f * BALL_RADIUS_M) / d) * (1 + cam.k1 * (x * x + y * y));
}

/** Project true positions to noisy detections (some missing, some false). */
export function observe(cam: Camera, times: number[], truth: Vec3[], opts: ObserveOptions): Obs[] {
  const rand = rng(opts.seed ?? 7);
  const out: Obs[] = [];
  const nOut = opts.outliers ?? 0;
  const outlierAt = new Set<number>();
  while (outlierAt.size < Math.min(nOut, times.length - 4)) outlierAt.add(2 + Math.floor(rand() * (times.length - 4)));
  times.forEach((t, i) => {
    const q = project(cam, truth[i]);
    const miss = rand() < (opts.missing ?? 0);
    if (!q || miss) return;
    let u = q[0] + opts.sigmaPx * gaussian(rand), v = q[1] + opts.sigmaPx * gaussian(rand);
    if (outlierAt.has(i)) {
      const a = rand() * 2 * Math.PI, d = 30 + 50 * rand();
      u += d * Math.cos(a);
      v += d * Math.sin(a);
    }
    if (u < 0 || v < 0 || u >= cam.width || v >= cam.height) return;
    const size = opts.sizeNoise != null
      ? { radiusPx: Math.max(0.5, apparentRadius(cam, truth[i]) * (1 + opts.sizeNoise * gaussian(rand)) + (opts.sizeBiasPx ?? 0)) }
      : {};
    out.push({ frame: (opts.frame0 ?? 0) + i, t, u, v, conf: 0.9, ...size });
  });
  return out;
}

export interface RallyLeg {
  /** Contact that starts this leg. */
  contact: string;
  /** Velocity right after the contact. */
  v0: Vec3;
  /** The leg ends when this holds (or after maxT): e.g. falling through a height. */
  until: (pos: Vec3, vel: Vec3) => boolean;
  maxT: number;
}

export interface SimRally {
  times: number[];
  truth: Vec3[];
  obs: Obs[];
  /** Contacts as cut by hand: the nearest frame to each true contact. */
  cuts: { frame: number; t: number; type: string }[];
  /** True contact times (s). */
  contactTimes: number[];
}

/** Fly a scripted rally from p0 (contacts at arbitrary times) and observe it at fps. */
export function simulateRally(cam: Camera, p0: Vec3, legs: RallyLeg[], fps: number, opts: ObserveOptions, k = DEFAULT_DRAG_K): SimRally {
  // Integrate each leg finely to find its end, keeping a dense path.
  const dt = 1e-3;
  const knots: { t: number; p: Vec3; v: Vec3 }[] = [];
  let p = p0, t = 0;
  const contactTimes: number[] = [];
  for (const leg of legs) {
    contactTimes.push(t);
    knots.push({ t, p, v: leg.v0 });
    const ts = Array.from({ length: Math.ceil(leg.maxT / dt) + 1 }, (_, i) => i * dt);
    const { pos, vel } = simulate(p, leg.v0, k, ts);
    let end = ts.length - 1;
    for (let i = 1; i < ts.length; i++) if (leg.until(pos[i], vel[i])) { end = i; break; }
    p = pos[end];
    t += ts[end];
  }
  const tEnd = t;
  contactTimes.push(tEnd);
  const times = frameTimes(0, tEnd, fps, opts.jitterS ?? 0, (opts.seed ?? 7) + 1);
  const truth = times.map((ti) => {
    let j = knots.length - 1;
    while (j > 0 && knots[j].t > ti) j--;
    return simulate(knots[j].p, knots[j].v, k, [ti - knots[j].t]).pos[0];
  });
  const nearest = (tc: number) => {
    let best = 0;
    times.forEach((t, i) => { if (Math.abs(t - tc) < Math.abs(times[best] - tc)) best = i; });
    return best;
  };
  const cuts = contactTimes.map((tc, i) => ({ frame: nearest(tc), t: times[nearest(tc)], type: i < legs.length ? legs[i].contact : "floor" }));
  return { times, truth, obs: observe(cam, times, truth, opts), cuts, contactTimes };
}

/** A four-touch rally: serve, reception, a deliberately short (8-frame at 30 fps) set, spike to the floor. */
export function quickSetRally(): { p0: Vec3; legs: RallyLeg[] } {
  return {
    p0: [-10, 1, 2.9],
    legs: [
      { contact: "serve", v0: [16, -0.6, 3.6], until: (p, v) => v[2] < 0 && p[2] < 0.9, maxT: 2 },
      { contact: "reception", v0: [-4.4, 1.4, 7.6], until: (p, v) => v[2] < 0 && p[2] < 2.7, maxT: 2.5 },
      { contact: "set", v0: [-0.4, 2.2, 1.6], until: (_p, _v) => false, maxT: 8 / 30 },
      { contact: "attack", v0: [-16, -2.5, -6], until: (p) => p[2] <= BALL_RADIUS_M, maxT: 1.5 },
    ],
  };
}
