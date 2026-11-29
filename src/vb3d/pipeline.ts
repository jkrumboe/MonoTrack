/**
 * vb3d stages on parsed inputs. Each stage's output is plain JSON, so the
 * CLI can write it to disk and any stage can be rerun from the file before it:
 *
 *   analyzer fixture --calibrate--> camera --track--> detections --fit--> result
 *
 * Inputs are taken in the formats the repo already has: the analyzer's
 * output saved as an eval fixture (python/export_fixture.py), court clicks
 * from python/label_touches.py (eval/labels/*.json "court"), the editor's
 * saved rally edits (its confirmed court and its touches), or vb3d's own.
 */
import type { FrameData } from "../hooks/useAnalysis";
import type { CalibrationResult } from "../utils/cameraSolver";
import type { CourtLabel, Fixture } from "../eval/types";
import { assessCalibration, calibrate, type CalibrationQuality, type Click } from "./calibrate";
import { fromCalibrationResult, type Camera } from "./camera";
import { flightsFromCuts, loadContacts, suggestCuts, type CutSuggestion } from "./contacts";
import { courtKeypoints, DEFAULT_COURT, fromLabelWorld, type CourtSpec } from "./court";
import { exportCamera, exportRally, type ExportCamera, type Vb3dResult } from "./export";
import type { FitOptions } from "./fit";
import type { Mat3, Vec3 } from "./linalg";
import { fitRally } from "./rally";
import { detectionsFromFrames, filterDetections, type FilterReport } from "./track2d";
import type { DragMode, Obs } from "./types";

/** The analyzer's output for one video. */
export interface Source {
  clip: string;
  width: number;
  height: number;
  fps: number;
  frames: FrameData[];
  cameraMoving: boolean;
  /** Reference frame of the moving-camera coordinates. */
  courtFrame?: number;
}

export const sourceFromFixture = (fx: Fixture): Source => ({
  clip: fx.clip,
  width: fx.video.width,
  height: fx.video.height,
  fps: fx.video.fps,
  frames: fx.frames,
  cameraMoving: !!fx.cameraMoving,
  courtFrame: fx.courtFrame,
});

/** Frame -> time (s, PTS) from the analyzer's timestamps; between or beyond them, by the frame rate. */
export function frameClock(src: Source): (frame: number) => number {
  const byFrame = new Map(src.frames.map((f) => [f.frame, f.timestamp]));
  const first = src.frames[0];
  return (frame) => byFrame.get(frame) ?? (first ? first.timestamp + (frame - first.frame) / src.fps : frame / src.fps);
}

// ---------------------------------------------------------------- calibrate

export interface CalibrationStage {
  camera: ExportCamera;
  quality: CalibrationQuality | null;
  /** How it was obtained. */
  from: "clicks" | "app-calibration" | "camera";
  clicks?: Click[];
}

export function cameraFromExport(c: ExportCamera): Camera {
  return { width: c.width, height: c.height, f: c.K[0][0], cx: c.K[0][2], cy: c.K[1][2], R: c.R as Mat3, t: c.t as Vec3, k1: c.k1 };
}

/**
 * A labelled court's points in the reference image (normalised) with their
 * court coordinates: each point mapped from the frame it was clicked on with
 * that frame's camera-motion homography (identity for a static camera).
 * Same mapping as courtFromLabel in src/eval/pipeline.ts, which pulls in
 * three.js and the whole app solver (20 s of start-up for a CLI).
 */
function labelPoints(frames: FrameData[], court: CourtLabel): { img: [number, number][]; world: number[][]; names: string[] } {
  let points = court.points ?? [];
  if (!points.length && court.corners && court.frame != null) {
    // Old format: 4 corners on one frame, image order far-left, far-right, near-right, near-left.
    const world = court.view === "side" ? [[4.5, -9], [4.5, 9], [-4.5, 9], [-4.5, -9]] : [[-4.5, -9], [4.5, -9], [4.5, 9], [-4.5, 9]];
    points = court.corners.map((pt, i) => ({ id: i, name: `corner ${i}`, world: world[i] as [number, number], frame: court.frame!, pt: pt as [number, number] }));
  }
  const byFrame = new Map(frames.map((f) => [f.frame, f]));
  const applyH = (H: number[] | undefined, [x, y]: number[]): [number, number] => {
    if (!H) return [x, y];
    const w = H[6] * x + H[7] * y + H[8];
    return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w];
  };
  return {
    img: points.map((p) => applyH(byFrame.get(p.frame)?.ref_from_frame, p.pt)),
    world: points.map((p) => p.world),
    names: points.map((p) => p.name),
  };
}

/** Court clicks from any supported shape, as pixels in the image the ball positions are in. */
export function clicksFromJson(json: unknown, src: Source, court: CourtSpec = DEFAULT_COURT): Click[] | null {
  const j = json as Record<string, any>;
  // Label file (label_touches.py), or its "court" object alone.
  const label: CourtLabel | undefined = j.court?.points || j.court?.corners ? j.court : j.view && (j.points?.[0]?.pt || j.corners) ? j : undefined;
  if (label) {
    const { img, world, names } = labelPoints(src.frames, label);
    return img.map((pt, i) => ({ name: names[i], world: fromLabelWorld(world[i]), px: [pt[0] * src.width, pt[1] * src.height] }));
  }
  // vb3d clicks: { points: [{ name, px: [u, v], world?: [x, y, z] (vb3d frame) }] }
  if (Array.isArray(j.points) && j.points[0]?.px) {
    const model = courtKeypoints(court);
    return j.points.map((p: { name: string; px: [number, number]; world?: Vec3 }) => {
      const world = p.world ?? model[p.name];
      if (!world) throw new Error(`unknown keypoint "${p.name}"; known: ${Object.keys(model).join(", ")}`);
      return { name: p.name, world, px: p.px };
    });
  }
  return null;
}

/** The camera from clicks (solved), a saved vb3d camera, or the app's own calibration. */
/** k1 is fitted unless fitK1 is false. */
export function runCalibrate(json: unknown, src: Source, opts: { fitK1?: boolean; court?: CourtSpec } = {}): CalibrationStage {
  const j = json as Record<string, any>;
  const ref = src.cameraMoving ? src.courtFrame ?? 0 : undefined;
  if (j.camera?.K) {
    return { camera: j.camera as ExportCamera, quality: j.quality ?? null, from: "camera", ...(j.clicks ? { clicks: j.clicks } : {}) };
  }
  const clicks = clicksFromJson(json, src, opts.court);
  if (clicks) {
    const { camera, quality } = calibrate(clicks, src.width, src.height, { fitK1: opts.fitK1, court: opts.court });
    return { camera: exportCamera(camera, quality.meanPx, ref), quality, from: "clicks", clicks };
  }
  // The app's CalibrationResult: on its own, or as the court confirmed in saved rally edits.
  const cal: CalibrationResult | undefined = j.position && j.lookAt ? j : j.court?.position ? j.court : undefined;
  if (cal) {
    const camera = fromCalibrationResult(cal, src.width, src.height);
    return { camera: exportCamera(camera, NaN, ref), quality: null, from: "app-calibration" };
  }
  throw new Error("calibration: expected court clicks (label file or { points }), a vb3d camera, or an app calibration");
}

/** Recheck a calibration's clicks (e.g. after loading it from disk). */
export const recheckCalibration = (stage: CalibrationStage) =>
  stage.clicks ? assessCalibration(cameraFromExport(stage.camera), stage.clicks) : null;

// -------------------------------------------------------------------- track

export interface TrackStage {
  obs: Obs[];
  report: FilterReport;
  suggestions: CutSuggestion[];
}

export function runTrack(src: Source, camera: Camera, opts: { filter?: boolean } = {}): TrackStage {
  const raw = detectionsFromFrames(src.frames, { width: src.width, height: src.height, useRef: src.cameraMoving ? undefined : false });
  if (opts.filter === false) {
    const report: FilterReport = { input: raw.length, outsideVolume: 0, static: 0, unlinked: 0, kept: raw.length, tracklets: 0, trackStarts: [] };
    return { obs: raw, report, suggestions: suggestCuts(raw, { fps: src.fps }) };
  }
  const { obs, report } = filterDetections(camera, raw, { fps: src.fps });
  return { obs, report, suggestions: suggestCuts(obs, { fps: src.fps, trackStarts: report.trackStarts }) };
}

// ---------------------------------------------------------------------- fit

export interface FitStageOptions {
  drag: DragMode;
  /** The apparent-size depth cue (default on); false turns it off. */
  size?: FitOptions["size"];
  /** Mark each rally's last flight as ending on the floor. */
  lastIsFloor?: boolean;
}

export function runFit(src: Source, calib: CalibrationStage, track: TrackStage, contactsJson: unknown, opts: FitStageOptions): Vb3dResult {
  const camera = cameraFromExport(calib.camera);
  const clock = frameClock(src);
  const rallies = loadContacts(contactsJson, clock);
  const frames = src.frames.map((f) => ({ frame: f.frame, t: f.timestamp }));
  const flightsOf = rallies.map((r) => {
    const flights = flightsFromCuts(r, track.obs, clock);
    if (opts.lastIsFloor && flights.length) flights[flights.length - 1].endContact ??= "floor";
    return flights;
  });
  const fitAll = (drag: DragMode) => flightsOf.map((flights) => fitRally(camera, flights, { drag, fps: src.fps, size: opts.size }));
  let fits = fitAll(opts.drag);
  let k = fits.length ? fits[0].k : 0;
  if (opts.drag.mode === "fit" && fits.length > 1) {
    // One k per video: the median of the rallies' fits, then every rally again with it.
    const ks = fits.filter((f) => f.flights.length).map((f) => f.k).sort((a, b) => a - b);
    k = ks[Math.floor(ks.length / 2)] ?? opts.drag.prior;
    fits = fitAll({ mode: "fixed", k });
  }
  const out = rallies.map((r, i) => exportRally(r.id, fits[i], frames, track.obs));
  return { version: 1, frame: "vb3d", camera: calib.camera, drag_k: k, rallies: out };
}
