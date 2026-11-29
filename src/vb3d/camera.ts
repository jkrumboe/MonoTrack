/**
 * Pinhole camera with one radial distortion term, OpenCV conventions:
 * camera coords Xc = R X + t (x right, y down, z forward), normalised
 * x = Xc/Zc, distorted by (1 + k1 r^2), then u = f x + cx, v = f y + cy.
 * Square pixels; the principal point is the image centre unless set.
 */
import type { CalibrationResult } from "../utils/cameraSolver";
import { fromAppFrame, toAppFrame } from "./court";
import { add, cross, dot, matVec, normalize, scale, sub, transpose3, type Mat3, type Matrix, type Vec3 } from "./linalg";

export interface Camera {
  width: number;
  height: number;
  /** Focal length (px). */
  f: number;
  cx: number;
  cy: number;
  /** World -> camera rotation (rows are the camera axes in world coords). */
  R: Mat3;
  t: Vec3;
  /** Radial distortion on normalised coords. */
  k1: number;
}

/** Camera centre in world coords: -R^T t. */
export const cameraCenter = (cam: Camera): Vec3 => scale(matVec(transpose3(cam.R), cam.t), -1);

/** Depth of a world point along the camera's viewing axis (m). */
export const cameraDepth = (cam: Camera, X: Vec3): number => dot(cam.R[2], X) + cam.t[2];

/** Pixel of a world point, or null if it is not in front of the camera. */
export function project(cam: Camera, X: Vec3): [number, number] | null {
  const Xc = add(matVec(cam.R, X), cam.t);
  if (Xc[2] <= 1e-6) return null;
  const x = Xc[0] / Xc[2], y = Xc[1] / Xc[2];
  const d = 1 + cam.k1 * (x * x + y * y);
  return [cam.f * x * d + cam.cx, cam.f * y * d + cam.cy];
}

/** Undistorted normalised coords of a pixel (fixed-point inversion of the k1 term). */
export function undistortNormalized(cam: Camera, u: number, v: number): [number, number] {
  const xd = (u - cam.cx) / cam.f, yd = (v - cam.cy) / cam.f;
  let x = xd, y = yd;
  for (let i = 0; i < 20; i++) {
    const d = 1 + cam.k1 * (x * x + y * y);
    x = xd / d;
    y = yd / d;
  }
  return [x, y];
}

/** The pixel as it would be seen without distortion (same f and principal point). */
export function undistortPixel(cam: Camera, u: number, v: number): [number, number] {
  const [x, y] = undistortNormalized(cam, u, v);
  return [cam.f * x + cam.cx, cam.f * y + cam.cy];
}

/** World-space ray through a pixel: from the camera centre, unit direction. */
export function pixelRay(cam: Camera, u: number, v: number): { origin: Vec3; dir: Vec3 } {
  const [x, y] = undistortNormalized(cam, u, v);
  const dir = normalize(matVec(transpose3(cam.R), [x, y, 1]));
  return { origin: cameraCenter(cam), dir };
}

/** 3x4 projection matrix K [R | t] (distortion not included). */
export function projectionMatrix(cam: Camera): Matrix {
  const K = [[cam.f, 0, cam.cx], [0, cam.f, cam.cy], [0, 0, 1]];
  const Rt = cam.R.map((row, i) => [...row, cam.t[i]]);
  return K.map((k) => [0, 1, 2, 3].map((j) => k[0] * Rt[0][j] + k[1] * Rt[1][j] + k[2] * Rt[2][j]));
}

/**
 * The same camera as the app's CalibrationResult (three.js: position,
 * look-at, vertical FoV, roll; app world frame). The principal point is
 * taken as the image centre and k1 is dropped, as the app models neither.
 */
export function toCalibrationResult(cam: Camera): CalibrationResult {
  const C = cameraCenter(cam);
  const look = cam.R[2];
  const right = cam.R[0];
  const up: Vec3 = [0, 0, 1];
  const levelRight = normalize(cross(look, up));
  const levelUp = cross(levelRight, look);
  const roll = Math.atan2(dot(right, levelUp), dot(right, levelRight));
  const fov = (2 * Math.atan(cam.height / (2 * cam.f)) * 180) / Math.PI;
  return {
    position: toAppFrame(C),
    lookAt: toAppFrame(add(C, scale(look, 10))),
    fov,
    roll,
  };
}

/** A Camera from the app's CalibrationResult (e.g. the court confirmed in the editor). */
export function fromCalibrationResult(cal: CalibrationResult, width: number, height: number): Camera {
  const C = fromAppFrame(cal.position);
  const look = normalize(sub(fromAppFrame(cal.lookAt), C));
  const levelRight = normalize(cross(look, [0, 0, 1]));
  const levelUp = cross(levelRight, look);
  const roll = cal.roll ?? 0;
  const right = add(scale(levelRight, Math.cos(roll)), scale(levelUp, Math.sin(roll)));
  const imgUp = sub(scale(levelUp, Math.cos(roll)), scale(levelRight, Math.sin(roll)));
  const R: Mat3 = [right, scale(imgUp, -1), look];
  const f = height / (2 * Math.tan((cal.fov * Math.PI) / 360));
  return { width, height, f, cx: width / 2, cy: height / 2, R, t: scale(matVec(R, C), -1), k1: 0 };
}

/** Camera looking from `eye` at `target`, level horizon (for simulations and seeds). */
export function lookAtCamera(eye: Vec3, target: Vec3, f: number, width: number, height: number, k1 = 0): Camera {
  const look = normalize(sub(target, eye));
  const right = normalize(cross(look, [0, 0, 1]));
  const down = cross(look, right);
  const R: Mat3 = [right, down, look];
  return { width, height, f, cx: width / 2, cy: height / 2, R, t: scale(matVec(R, eye), -1), k1 };
}
