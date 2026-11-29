/**
 * Static-camera calibration from clicked court keypoints.
 *
 * Unknowns: focal length f (square pixels, principal point at the image
 * centre), rotation R, translation t and, optionally, radial k1. Seeded from
 * the floor homography (points with z = 0); refined by least squares over
 * every point's reprojection error, so the points off the floor (net top and
 * bottom, antenna tops) pin the focal length and camera height that floor
 * points alone leave weak.
 */
import { cameraCenter, project, type Camera } from "./camera";
import { courtSize, DEFAULT_COURT, type CourtSpec } from "./court";
import { levenbergMarquardt } from "./lm";
import { cross, lstsq, orthonormalize, rodrigues, rotationToAxisAngle, transpose3, type Mat3, type Matrix, type Vec3 } from "./linalg";

export interface Click {
  name?: string;
  /** Court point, vb3d frame (m). */
  world: Vec3;
  /** Where it was clicked (px). */
  px: [number, number];
}

export interface CalibrationQuality {
  /** Mean reprojection error over the points (px). */
  meanPx: number;
  rmsePx: number;
  maxPx: number;
  perPoint: { name: string; errPx: number }[];
  /** Camera centre, vb3d frame (m). */
  center: Vec3;
  /** Passed the gate: mean error under the limit and a plausible camera centre. */
  ok: boolean;
  warnings: string[];
}

export interface CalibrationOutput {
  camera: Camera;
  quality: CalibrationQuality;
}

export interface CalibrateOptions {
  /**
   * Fit radial k1 (default true). Broadcast lenses need it (0.07-0.20 on the
   * eval clips, halving the reprojection error); on an ideal lens it costs
   * some accuracy in the camera centre, as k1 trades against its distance.
   */
  fitK1?: boolean;
  /** Gate: mean reprojection error limit at 1080p, scaled with image height. Default 2 px. */
  maxMeanPx1080?: number;
  /** Gate: plausible camera height range (m). Default 1 to 10. */
  heightRange?: [number, number];
  court?: CourtSpec;
}

/** k1 prior: a residual of 1 (px-equivalent) per this much k1, to keep it sane on few points. */
const K1_PRIOR_SIGMA = 0.2;

/** Least-squares homography from n >= 4 point pairs (dst ~ H src), with Hartley normalisation. */
export function fitHomography(src: [number, number][], dst: [number, number][]): Matrix | null {
  if (src.length < 4 || src.length !== dst.length) return null;
  const norm = (pts: [number, number][]) => {
    const mx = pts.reduce((a, p) => a + p[0], 0) / pts.length;
    const my = pts.reduce((a, p) => a + p[1], 0) / pts.length;
    const d = pts.reduce((a, p) => a + Math.hypot(p[0] - mx, p[1] - my), 0) / pts.length || 1;
    const s = Math.SQRT2 / d;
    return { T: [[s, 0, -s * mx], [0, s, -s * my], [0, 0, 1]], pts: pts.map(([x, y]) => [s * (x - mx), s * (y - my)] as [number, number]) };
  };
  const a = norm(src), b = norm(dst);
  const A: Matrix = [], rhs: number[] = [];
  for (let i = 0; i < src.length; i++) {
    const [x, y] = a.pts[i], [u, v] = b.pts[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); rhs.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); rhs.push(v);
  }
  const h = lstsq(A, rhs);
  if (!h) return null;
  const Hn = [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]];
  // H = Tb^-1 Hn Ta
  const s = b.T[0][0], mx = -b.T[0][2] / s, my = -b.T[1][2] / s;
  const TbInv = [[1 / s, 0, mx], [0, 1 / s, my], [0, 0, 1]];
  return mul3(mul3(TbInv, Hn), a.T);
}

function mul3(A: Matrix, B: Matrix): Matrix {
  return A.map((r) => [0, 1, 2].map((j) => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j]));
}

/** Focal length from a floor homography (orthonormal r1, r2 of equal length), or null. */
export function focalFromHomography(H: Matrix, cx: number, cy: number): number | null {
  const c = (j: number): Vec3 => [H[0][j] - cx * H[2][j], H[1][j] - cy * H[2][j], H[2][j]];
  const h1 = c(0), h2 = c(1);
  const a1 = h1[0] * h2[0] + h1[1] * h2[1], b1 = h1[2] * h2[2];
  const a2 = h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2, b2 = h1[2] ** 2 - h2[2] ** 2;
  const w = -(a1 * b1 + a2 * b2) / (a1 * a1 + a2 * a2);
  return w > 0 && Number.isFinite(w) ? 1 / Math.sqrt(w) : null;
}

/** R, t of a camera with focal f seeing the floor through homography H. */
export function poseFromHomography(H: Matrix, f: number, cx: number, cy: number): { R: Mat3; t: Vec3 } | null {
  const col = (j: number): Vec3 => [(H[0][j] - cx * H[2][j]) / f, (H[1][j] - cy * H[2][j]) / f, H[2][j]];
  let m1 = col(0), m2 = col(1), m3 = col(2);
  const n1 = Math.hypot(...m1), n2 = Math.hypot(...m2);
  if (!(n1 > 0 && n2 > 0)) return null;
  let lam = 2 / (n1 + n2);
  if (m3[2] * lam < 0) lam = -lam; // court in front of the camera
  m1 = m1.map((v) => v * lam) as Vec3;
  m2 = m2.map((v) => v * lam) as Vec3;
  m3 = m3.map((v) => v * lam) as Vec3;
  const Rt = orthonormalize([m1, m2, cross(m1, m2)]);
  return { R: transpose3(Rt), t: m3 };
}

interface Params { f: number; r: Vec3; t: Vec3; k1: number }

const unpack = (p: number[], fitK1: boolean): Params => ({
  f: p[0], r: [p[1], p[2], p[3]], t: [p[4], p[5], p[6]], k1: fitK1 ? p[7] : 0,
});

function cameraOf(p: Params, width: number, height: number): Camera {
  return { width, height, f: p.f, cx: width / 2, cy: height / 2, R: rodrigues(p.r), t: p.t, k1: p.k1 };
}

/** Calibrate from clicked keypoints. Throws if there are fewer than 4 floor points. */
export function calibrate(clicks: Click[], width: number, height: number, opts: CalibrateOptions = {}): CalibrationOutput {
  const floor = clicks.filter((c) => Math.abs(c.world[2]) < 1e-6);
  if (floor.length < 4) throw new Error(`calibration needs at least 4 floor points, got ${floor.length}`);
  const H = fitHomography(floor.map((c) => [c.world[0], c.world[1]]), floor.map((c) => c.px));
  if (!H) throw new Error("floor points are degenerate (collinear?)");
  const fitK1 = opts.fitK1 ?? true;
  const cx = width / 2, cy = height / 2;

  const residuals = (p: number[]) => {
    const cam = cameraOf(unpack(p, fitK1), width, height);
    const r: number[] = [];
    for (const c of clicks) {
      const q = project(cam, c.world);
      if (!q) { r.push(1e4, 1e4); continue; }
      r.push(q[0] - c.px[0], q[1] - c.px[1]);
    }
    if (fitK1) r.push(p[7] / K1_PRIOR_SIGMA);
    return r;
  };

  // Seeds: the closed-form focal length, plus a spread of focal lengths for
  // views where it is ill-posed (e.g. a camera square to the court).
  const fClosed = focalFromHomography(H, cx, cy);
  const fSeeds = [...(fClosed ? [fClosed] : []), ...[0.5, 0.8, 1.2, 1.8, 2.7, 4].map((s) => s * width)];
  let best: { p: number[]; cost: number } | null = null;
  for (const f of fSeeds) {
    const pose = poseFromHomography(H, f, cx, cy);
    if (!pose) continue;
    const p0 = [f, ...rotationToAxisAngle(pose.R), ...pose.t, ...(fitK1 ? [0] : [])];
    const sol = levenbergMarquardt({ residuals }, p0, 200);
    if (sol.p[0] > 0 && (!best || sol.cost < best.cost)) best = { p: sol.p, cost: sol.cost };
  }
  if (!best) throw new Error("calibration failed: no camera fits the points");

  const camera = cameraOf(unpack(best.p, fitK1), width, height);
  return { camera, quality: assessCalibration(camera, clicks, opts) };
}

/** Reprojection errors and the plausibility gate for a calibrated camera. */
export function assessCalibration(camera: Camera, clicks: Click[], opts: CalibrateOptions = {}): CalibrationQuality {
  const perPoint = clicks.map((c, i) => {
    const q = project(camera, c.world);
    return { name: c.name ?? `point ${i}`, errPx: q ? Math.hypot(q[0] - c.px[0], q[1] - c.px[1]) : Infinity };
  });
  const errs = perPoint.map((p) => p.errPx);
  const meanPx = errs.reduce((a, b) => a + b, 0) / errs.length;
  const rmsePx = Math.sqrt(errs.reduce((a, b) => a + b * b, 0) / errs.length);
  const maxPx = Math.max(...errs);
  const center = cameraCenter(camera);
  const limit = (opts.maxMeanPx1080 ?? 2) * (camera.height / 1080);
  const [hLo, hHi] = opts.heightRange ?? [1, 10];
  const { halfLength, halfWidth } = courtSize(opts.court ?? DEFAULT_COURT);
  const warnings: string[] = [];
  if (!(meanPx < limit)) warnings.push(`mean reprojection error ${meanPx.toFixed(2)} px is over ${limit.toFixed(2)} px`);
  if (Math.abs(center[0]) < halfLength && Math.abs(center[1]) < halfWidth) warnings.push("camera centre is over the court");
  if (!(center[2] >= hLo && center[2] <= hHi)) warnings.push(`camera height ${center[2].toFixed(2)} m is outside ${hLo}-${hHi} m`);
  if (Math.abs(camera.k1) > 0.5) warnings.push(`k1 = ${camera.k1.toFixed(3)} is implausibly large`);
  return { meanPx, rmsePx, maxPx, perPoint, center, ok: warnings.length === 0, warnings };
}
