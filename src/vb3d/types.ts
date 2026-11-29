/** Shared vb3d data types. */
import type { Vec3 } from "./linalg";

/** One ball detection in the image the camera model describes. */
export interface Obs {
  frame: number;
  /** Seconds, from the video's PTS (FrameData.timestamp). */
  t: number;
  /** Pixel position (px, distorted, as detected). */
  u: number;
  v: number;
  /** Detector confidence, 0..1. */
  conf: number;
  /** Apparent ball radius (px), if measured. */
  radiusPx?: number;
}

/** Drag handling: off (k = 0), held at a value, or fitted around a prior. */
export type DragMode = { mode: "off" } | { mode: "fixed"; k: number } | { mode: "fit"; prior: number; sigma: number };

/** The indoor hall: soft walls the ball should stay inside (vb3d frame, m). */
export interface HallBounds {
  maxAbsX: number;
  maxAbsY: number;
  maxZ: number;
}
export const DEFAULT_HALL: HallBounds = { maxAbsX: 15, maxAbsY: 10, maxZ: 12 };

/** A fitted flight: state at its start time t0 (s, absolute). */
export interface FlightState {
  t0: number;
  p0: Vec3;
  v0: Vec3;
}
