/**
 * Ball flight between two contacts: p'' = g - k |p'| p', vb3d frame (z up).
 * k = 0 is the drag-free parabola, evaluated in closed form; otherwise the
 * ODE is integrated with RK4 straight to the observation times (real
 * timestamps, never resampled), with sub-steps no longer than MAX_STEP_S.
 */
import type { Vec3 } from "./linalg";

export const GRAVITY = 9.81;
export const G_VEC: Vec3 = [0, 0, -GRAVITY];
/** Longest RK4 step (s). At 30 m/s and k = 0.012 the error is far under 1 mm. */
const MAX_STEP_S = 1 / 240;

/** Drag-free position at time t after the start. */
export function positionNoDrag(p0: Vec3, v0: Vec3, t: number): Vec3 {
  return [p0[0] + v0[0] * t, p0[1] + v0[1] * t, p0[2] + v0[2] * t - 0.5 * GRAVITY * t * t];
}

type State = [number, number, number, number, number, number];

function deriv(s: State, k: number): State {
  const sp = Math.hypot(s[3], s[4], s[5]);
  return [s[3], s[4], s[5], -k * sp * s[3], -k * sp * s[4], -GRAVITY - k * sp * s[5]];
}

function rk4(s: State, h: number, k: number): State {
  const k1 = deriv(s, k);
  const a = s.map((v, i) => v + 0.5 * h * k1[i]) as State;
  const k2 = deriv(a, k);
  const b = s.map((v, i) => v + 0.5 * h * k2[i]) as State;
  const k3 = deriv(b, k);
  const c = s.map((v, i) => v + h * k3[i]) as State;
  const k4 = deriv(c, k);
  return s.map((v, i) => v + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i])) as State;
}

/**
 * Positions (and velocities) at the given times after the start. Times may
 * be in any order and may be negative (integrated backwards); each is
 * reached exactly, not rounded to a step.
 */
export function simulate(p0: Vec3, v0: Vec3, k: number, times: number[]): { pos: Vec3[]; vel: Vec3[] } {
  const pos: Vec3[] = new Array(times.length);
  const vel: Vec3[] = new Array(times.length);
  if (k === 0) {
    times.forEach((t, i) => {
      pos[i] = positionNoDrag(p0, v0, t);
      vel[i] = [v0[0], v0[1], v0[2] - GRAVITY * t];
    });
    return { pos, vel };
  }
  const order = times.map((_, i) => i);
  // Forward from 0 for t >= 0 (ascending), backward for t < 0 (descending).
  for (const dir of [1, -1]) {
    const idx = order.filter((i) => (dir > 0 ? times[i] >= 0 : times[i] < 0)).sort((a, b) => dir * (times[a] - times[b]));
    let s: State = [...p0, ...v0];
    let tNow = 0;
    for (const i of idx) {
      const span = times[i] - tNow;
      const n = Math.max(1, Math.ceil(Math.abs(span) / MAX_STEP_S));
      const h = span / n;
      for (let j = 0; j < n; j++) s = rk4(s, h, k);
      tNow = times[i];
      pos[i] = [s[0], s[1], s[2]];
      vel[i] = [s[3], s[4], s[5]];
    }
  }
  return { pos, vel };
}

/** Position at one time. */
export const positionAt = (p0: Vec3, v0: Vec3, k: number, t: number): Vec3 => simulate(p0, v0, k, [t]).pos[0];
