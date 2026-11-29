/**
 * The vb3d result as JSON (the spec's schema, vb3d frame: z up), and the
 * adapter to what the app's editor loads: per-frame ball_3d_pos in the app
 * frame (x across, y up, z along) and a CalibrationResult.
 */
import type { FrameData } from "../hooks/useAnalysis";
import type { CalibrationResult } from "../utils/cameraSolver";
import { cameraCenter, toCalibrationResult, type Camera } from "./camera";
import { toAppFrame } from "./court";
import { simulate } from "./dynamics";
import type { FlightInput } from "./fit";
import type { Vec3 } from "./linalg";
import type { RallyFit } from "./rally";
import type { Obs } from "./types";

export interface ExportCamera {
  /** "static", or "virtual-static": a moving camera, everything in its reference frame's image. */
  mode: "static" | "virtual-static";
  ref_frame?: number;
  width: number;
  height: number;
  K: number[][];
  R: number[][];
  t: number[];
  k1: number;
  /** Mean reprojection error of the calibration points (px). */
  reproj_px: number;
  /** Camera centre, vb3d frame (m). */
  center: number[];
}

export interface ExportFlight {
  start_frame: number;
  end_frame: number;
  start_contact: string | null;
  end_contact: string | null;
  /** State at the start contact (m, m/s), vb3d frame. */
  p0: number[];
  v0: number[];
  /** Start time (s, video PTS). */
  t0: number;
  rmse_px: number;
  depth_sigma_m: number;
  flagged: boolean;
  flags: string[];
  n_obs: number;
  /** Detections whose apparent size was used as a depth cue. */
  n_size: number;
  outliers: number;
  /** Fitted alone first (false) or started from its neighbours (true). */
  bridged: boolean;
}

export interface ExportFrame {
  frame: number;
  t: number;
  /** Ball centre (m), vb3d frame. */
  xyz: number[];
  /** "fit": a detection on this frame was used; "interpolated": none was (missing, filtered or rejected). */
  source: "fit" | "interpolated";
  /** The detection used (px), for overlays. */
  uv?: number[];
}

export interface ExportRally {
  id: number;
  /** Fitted scale on the depths the ball's apparent size implies (1: sizes taken as measured). */
  size_scale: number;
  flights: ExportFlight[];
  /** Flights at the ends of the rally left out: too few detections to determine. */
  skipped: { start_frame: number; end_frame: number; n_obs: number }[];
  frames: ExportFrame[];
}

export interface Vb3dResult {
  version: 1;
  /** World frame: x along the sidelines, y along the net, z up (m); origin under the net at the court centre. */
  frame: "vb3d";
  camera: ExportCamera;
  drag_k: number;
  rallies: ExportRally[];
}

const round = (v: number, d = 4) => Math.round(v * 10 ** d) / 10 ** d;
const r3 = (v: Vec3 | number[]) => v.map((x) => round(x));

export function exportCamera(cam: Camera, reprojPx: number, refFrame?: number): ExportCamera {
  return {
    mode: refFrame != null ? "virtual-static" : "static",
    ...(refFrame != null ? { ref_frame: refFrame } : {}),
    width: cam.width,
    height: cam.height,
    K: [[round(cam.f, 3), 0, cam.cx], [0, round(cam.f, 3), cam.cy], [0, 0, 1]],
    R: cam.R.map((r) => r.map((x) => round(x, 8))),
    t: cam.t.map((x) => round(x, 6)),
    k1: round(cam.k1, 6),
    reproj_px: round(reprojPx, 3),
    center: r3(cameraCenter(cam)),
  };
}

/** One rally's flights and its ball position on every frame from the first contact to the last flight's end. */
export function exportRally(
  id: number,
  fit: RallyFit,
  frames: { frame: number; t: number }[],
  obs: Obs[],
): ExportRally {
  const flights: FlightInput[] = fit.inputs;
  const byFrame = new Map(obs.map((o) => [o.frame, o]));
  const used = new Set(fit.flights.flatMap((f) => f.usedFrames));
  const out: ExportFrame[] = [];
  if (flights.length) {
    const first = flights[0].tStart, last = flights[flights.length - 1].tEnd;
    for (const fr of frames) {
      if (fr.t < first - 1e-9 || fr.t > last + 1e-9) continue;
      let j = flights.length - 1;
      while (j > 0 && fr.t < flights[j].tStart - 1e-9) j--;
      const fl = fit.flights[j];
      const xyz = simulate(fl.p0, fl.v0, fit.k, [fr.t - fl.t0]).pos[0];
      const o = used.has(fr.frame) ? byFrame.get(fr.frame) : undefined;
      out.push({
        frame: fr.frame,
        t: round(fr.t),
        xyz: r3(xyz),
        source: o ? "fit" : "interpolated",
        ...(o ? { uv: [round(o.u, 2), round(o.v, 2)] } : {}),
      });
    }
  }
  return {
    id,
    size_scale: Math.round(fit.sizeScale * 1000) / 1000,
    flights: fit.flights.map((fl, j) => ({
      start_frame: flights[j].startFrame,
      end_frame: flights[j].endFrame,
      start_contact: flights[j].startContact ?? null,
      end_contact: flights[j].endContact ?? null,
      p0: r3(fl.p0),
      v0: r3(fl.v0),
      t0: round(fl.t0),
      rmse_px: round(fl.rmsePx, 3),
      depth_sigma_m: round(fl.depthSigmaM, 3),
      flagged: fl.flagged,
      flags: fl.flags,
      n_obs: fl.nObs,
      n_size: fl.nSize,
      outliers: fl.outliers,
      bridged: fl.bridged,
    })),
    skipped: fit.skipped.map((s) => ({ start_frame: s.startFrame, end_frame: s.endFrame, n_obs: s.nObs })),
    frames: out,
  };
}

/**
 * Adapter to the editor: the analyzer's frames with ball_3d_pos (app frame)
 * filled in from the result, plus the camera as a CalibrationResult. Frames
 * outside every rally keep no 3D position.
 */
export function toEditorFrames(result: Vb3dResult, frames: FrameData[], cam: Camera): { frames: FrameData[]; calibration: CalibrationResult } {
  const pos = new Map<number, number[]>();
  for (const r of result.rallies) for (const f of r.frames) pos.set(f.frame, f.xyz);
  return {
    frames: frames.map((f) => {
      const x = pos.get(f.frame);
      if (!x) {
        const { ball_3d_pos: _p, ball_3d_method: _m, ...rest } = f;
        return rest;
      }
      return { ...f, ball_3d_pos: toAppFrame(x as Vec3), ball_3d_method: "physics-reprojection" };
    }),
    calibration: toCalibrationResult(cam),
  };
}
