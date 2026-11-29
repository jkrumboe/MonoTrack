/**
 * The court in vb3d's world frame, and conversion from the app's frame.
 *
 * vb3d frame (the export's): origin on the floor at the court centre under
 * the net, x along the sidelines (-9 to +9 m), y along the net (-4.5 to
 * +4.5 m), z up. The net plane is x = 0.
 *
 * The app (three.js, cameraSolver.ts, rallyEdits pins) uses x along the net,
 * y up, z along the sidelines. The map between the two is a cyclic swap of
 * the axes, a proper rotation, so handedness is kept:
 *   vb3d (x, y, z) = app (z, x, y).
 */
import type { Vec3 } from "./linalg";

export const BALL_RADIUS_M = 0.105;
export const BALL_MASS_KG = 0.27;
/** Default air drag k = rho * Cd * A / (2 m), 1/m: 1.2 * 0.3 * 0.035 / 0.54. */
export const DEFAULT_DRAG_K = 0.012;

export type CourtKind = "indoor" | "beach";

export interface CourtSpec {
  kind: CourtKind;
  /** Height of the top of the net (m): 2.43 men, 2.24 women. */
  netTopM: number;
}

export const DEFAULT_COURT: CourtSpec = { kind: "indoor", netTopM: 2.43 };
/** The net band is 1.0 m tall; the antennas rise 0.80 m above its top. */
export const NET_HEIGHT_M = 1.0;
export const ANTENNA_ABOVE_NET_M = 0.8;

export function courtSize(spec: CourtSpec): { halfLength: number; halfWidth: number } {
  return spec.kind === "beach" ? { halfLength: 8, halfWidth: 4 } : { halfLength: 9, halfWidth: 4.5 };
}

/**
 * Named calibration keypoints. "Left" and "right" are as seen from behind the
 * x = -9 baseline: left is y = +4.5. Floor points have z = 0; the net and
 * antenna points sit above the sidelines at y = +-4.5, x = 0.
 */
export function courtKeypoints(spec: CourtSpec = DEFAULT_COURT): Record<string, Vec3> {
  const { halfLength: L, halfWidth: W } = courtSize(spec);
  const pts: Record<string, Vec3> = {
    "near-left corner": [-L, W, 0],
    "near-right corner": [-L, -W, 0],
    "far-left corner": [L, W, 0],
    "far-right corner": [L, -W, 0],
    "centre line left": [0, W, 0],
    "centre line right": [0, -W, 0],
  };
  if (spec.kind === "indoor") {
    pts["near attack line left"] = [-3, W, 0];
    pts["near attack line right"] = [-3, -W, 0];
    pts["far attack line left"] = [3, W, 0];
    pts["far attack line right"] = [3, -W, 0];
  }
  const top = spec.netTopM;
  for (const [side, y] of [["left", W], ["right", -W]] as const) {
    pts[`net top ${side}`] = [0, y, top];
    pts[`net bottom ${side}`] = [0, y, top - NET_HEIGHT_M];
    pts[`antenna top ${side}`] = [0, y, top + ANTENNA_ABOVE_NET_M];
  }
  return pts;
}

/** App frame (x across, y up, z along) -> vb3d frame. */
export const fromAppFrame = ([x, y, z]: Vec3): Vec3 => [z, x, y];
/** vb3d frame -> app frame (x across, y up, z along). */
export const toAppFrame = ([x, y, z]: Vec3): Vec3 => [y, z, x];

/**
 * A court point as the labeller stores it (eval/labels court.points[].world:
 * x across, z along, then the height for points off the floor) -> vb3d frame.
 */
export const fromLabelWorld = (w: number[]): Vec3 => [w[1], w[0], w[2] ?? 0];
