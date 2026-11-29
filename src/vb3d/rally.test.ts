import fs from "node:fs";
import { describe, expect, it } from "vitest";
import type { FrameData } from "../hooks/useAnalysis";
import { project } from "./camera";
import { flightsFromCuts, loadContacts, suggestCuts } from "./contacts";
import { fromAppFrame } from "./court";
import { simulate } from "./dynamics";
import { toEditorFrames } from "./export";
import type { FlightInput } from "./fit";
import { fitFlight } from "./flight";
import { norm, sub, type Vec3 } from "./linalg";
import { cameraFromExport, runCalibrate, runFit, runTrack, sourceFromFixture, type Source } from "./pipeline";
import { fitRally } from "./rally";
import { behindBaselineCamera, noisyClicks, quickSetRally, simulateRally, type SimRally } from "./sim";
import { filterStatic, linkTracks, rayHitsBox } from "./track2d";
import type { DragMode, Obs } from "./types";
import type { Fixture } from "../eval/types";

const FIT_DRAG: DragMode = { mode: "fit", prior: 0.012, sigma: 0.004 };
const median = (a: number[]) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];

/** The rally's flights cut at the nearest frames, the last one ending on the floor. */
function cutFlights(sim: SimRally): FlightInput[] {
  const contacts = sim.cuts.slice(0, -1).map((c) => ({ frame: c.frame, type: c.type }));
  const flights = flightsFromCuts({ id: 1, contacts, end: sim.cuts[sim.cuts.length - 1].frame }, sim.obs, (f) => sim.times[f]);
  flights[flights.length - 1].endContact = "floor";
  return flights;
}

/** 3D RMSE (m) of a fitted flight over its frames. */
function flightError(sim: SimRally, f: FlightInput, p0: Vec3, v0: Vec3, k: number): number {
  const idx = sim.times.map((_, i) => i).filter((i) => i >= f.startFrame && i <= f.endFrame);
  const { pos } = simulate(p0, v0, k, idx.map((i) => sim.times[i] - f.tStart));
  return Math.sqrt(pos.reduce((a, p, n) => a + norm(sub(p, sim.truth[idx[n]])) ** 2, 0) / pos.length);
}

describe("vb3d rally fit", () => {
  // Spec test 5: serve, reception, an 8-frame set, spike to the floor.
  it("continuity cuts the error of a short (8-frame) flight compared with fitting it alone", () => {
    const cam = behindBaselineCamera();
    const { p0, legs } = quickSetRally();
    const joint: number[] = [], alone: number[] = [];
    for (let seed = 30; seed < 40; seed++) {
      const sim = simulateRally(cam, p0, legs, 30, { sigmaPx: 1.5, outliers: 3, missing: 0.1, seed });
      const flights = cutFlights(sim);
      const set = flights.findIndex((f) => f.startContact === "set");
      const fit = fitRally(cam, flights, { drag: FIT_DRAG, fps: 30 });
      const j = fit.inputs.indexOf(flights[set]);
      joint.push(flightError(sim, flights[set], fit.flights[j].p0, fit.flights[j].v0, fit.k));
      const a = fitFlight(cam, flights[set], { drag: FIT_DRAG });
      alone.push(flightError(sim, flights[set], a.p0, a.v0, a.k));
    }
    console.log(`short set flight, 3D rmse cm: joint ${joint.map((e) => (e * 100).toFixed(0)).join(" ")} | alone ${alone.map((e) => (e * 100).toFixed(0)).join(" ")}`);
    joint.forEach((e, i) => expect(e).toBeLessThan(alone[i]));
    expect(median(joint)).toBeLessThan(0.35);
  });

  it("skips end flights too short to determine, rather than make the whole fit singular", () => {
    const cam = behindBaselineCamera();
    const { p0, legs } = quickSetRally();
    const sim = simulateRally(cam, p0, legs, 30, { sigmaPx: 1, seed: 3 });
    const flights = cutFlights(sim);
    const last = flights[flights.length - 1];
    flights.push({ ...last, startFrame: last.endFrame, endFrame: last.endFrame + 1, tStart: last.tEnd, tEnd: last.tEnd + 1 / 30, obs: last.obs.slice(-1) });
    const fit = fitRally(cam, flights, { drag: { mode: "off" }, fps: 30 });
    expect(fit.skipped).toHaveLength(1);
    expect(fit.flights.every((f) => Number.isFinite(f.depthSigmaM))).toBe(true);
  });
});

describe("vb3d 2D track filters", () => {
  const cam = behindBaselineCamera();
  const det = (frame: number, u: number, v: number): Obs => ({ frame, t: frame / 30, u, v, conf: 0.9 });

  it("keeps rays through the play volume and drops the stands beside the camera", () => {
    // From behind the baseline nearly every ray below the horizon crosses the
    // volume, so this filter only removes what is beside or above the camera.
    const inCourt = project(cam, [3, 1, 2])!;
    const stands = project(cam, [-13.5, 8, 5])!;
    const scoreboard = project(cam, [-13, 0, 11])!;
    expect(rayHitsBox(cam, ...inCourt)).toBe(true);
    expect(rayHitsBox(cam, ...stands)).toBe(false);
    expect(rayHitsBox(cam, ...scoreboard)).toBe(false);
  });

  it("drops a ball that stays put for 10 frames and keeps one in flight", () => {
    const still = Array.from({ length: 12 }, (_, i) => det(i, 500 + (i % 2), 600));
    const moving = Array.from({ length: 12 }, (_, i) => det(20 + i, 500 + 15 * i, 600 - 10 * i));
    const kept = filterStatic([...still, ...moving], { fps: 30 });
    expect(kept.map((o) => o.frame)).toEqual(moving.map((o) => o.frame));
  });

  it("links a track through a stray detection and starts a new tracklet at a jump", () => {
    const a = Array.from({ length: 10 }, (_, i) => det(i, 400 + 20 * i, 500 - 12 * i + 0.8 * i * i));
    const stray = det(10, 1500, 200);
    const b = Array.from({ length: 10 }, (_, i) => det(11 + i, 700 - 25 * i, 400 + 5 * i));
    const tracks = linkTracks([...a, stray, ...b]);
    expect(tracks).toHaveLength(2);
    expect(tracks.flatMap((t) => t.obs).some((o) => o.frame === 10)).toBe(false);
    expect(tracks[1].obs[0].frame).toBe(11);
  });
});

describe("vb3d contacts", () => {
  const ft = (f: number) => f / 25;
  it("reads cuts from the spec's lists, eval labels and the editor's rally edits", () => {
    expect(loadContacts({ rallies: [[10, 30], [200, 240]] }, ft).map((r) => r.contacts.map((c) => c.frame))).toEqual([[10, 30], [200, 240]]);
    const label = JSON.parse(fs.readFileSync("eval/labels/pol_ita_r1.json", "utf8"));
    expect(loadContacts(label, ft)[0].contacts.map((c) => c.type)).toEqual(["serve", "reception", "set", "attack"]);
    const edits = { version: 1, ball: {}, touches: { 40: "set", 12: "serve", 60: "none", 500: "serve" }, pins: {}, dismissed: [] };
    const r = loadContacts(edits, ft);
    expect(r.map((x) => x.contacts.map((c) => c.frame))).toEqual([[12, 40], [500]]); // "none" dropped; a 18 s gap splits rallies
  });

  it("suggests cuts within two frames of the true contacts", () => {
    const cam = behindBaselineCamera();
    const { p0, legs } = quickSetRally();
    const sim = simulateRally(cam, p0, legs, 30, { sigmaPx: 0.5, seed: 4 });
    const s = suggestCuts(sim.obs, { fps: 30 });
    // Reception and attack turn the ball hard; the serve is the track's start.
    for (const c of sim.cuts.filter((c) => c.type === "reception" || c.type === "attack")) {
      expect(s.some((x) => Math.abs(x.frame - c.frame) <= 2)).toBe(true);
    }
  });
});

describe("vb3d pipeline", () => {
  /** The analyzer's output for a simulated rally: normalised ball positions, PTS times with jitter. */
  function syntheticSource(sim: SimRally, cam: ReturnType<typeof behindBaselineCamera>): Source {
    const byFrame = new Map(sim.obs.map((o) => [o.frame, o]));
    const frames: FrameData[] = sim.times.map((t, i) => {
      const o = byFrame.get(i);
      return {
        action: "frame", frame: i, timestamp: t,
        ...(o ? { ball_img_pos: [o.u / cam.width, o.v / cam.height] as [number, number], ball_conf: o.conf, ball_interpolated: false } : {}),
      };
    });
    return { clip: "synthetic", width: cam.width, height: cam.height, fps: 30, frames, cameraMoving: false };
  }

  it("runs clicks -> camera -> filtered track -> rally fit -> export on variable-frame-rate video", () => {
    const cam = behindBaselineCamera();
    const { p0, legs } = quickSetRally();
    // +-8 ms jitter on every frame time: frame / fps would put the ball 15 cm off at 20 m/s.
    const sim = simulateRally(cam, p0, legs, 30, { sigmaPx: 1, outliers: 2, missing: 0.05, seed: 8, jitterS: 0.008 });
    const src = syntheticSource(sim, cam);
    const clicks = { points: noisyClicks(cam, 1, 2).map((c) => ({ name: c.name, px: c.px })) };
    const calib = runCalibrate(clicks, src);
    expect(calib.quality!.ok).toBe(true);
    const track = runTrack(src, cameraFromExport(calib.camera));
    expect(track.report.kept).toBeGreaterThan(sim.obs.length - 6);
    const contacts = { rallies: [{ contacts: sim.cuts.slice(0, -1).map((c) => ({ frame: c.frame, type: c.type })), end: sim.cuts[sim.cuts.length - 1].frame }] };
    const res = runFit(src, calib, track, contacts, { drag: FIT_DRAG, lastIsFloor: true });

    expect(res.camera.mode).toBe("static");
    const rally = res.rallies[0];
    expect(rally.flights.map((f) => f.start_contact)).toEqual(["serve", "reception", "set", "attack"]);
    const errs = rally.frames.map((f) => norm(sub(f.xyz as Vec3, sim.truth[f.frame])));
    const rmse = Math.sqrt(errs.reduce((a, e) => a + e * e, 0) / errs.length);
    console.log(`pipeline: ${rally.frames.length} frames, 3D rmse ${(rmse * 100).toFixed(1)} cm, k ${res.drag_k.toFixed(4)}, flights ${rally.flights.map((f) => `${f.start_contact} ${f.rmse_px.toFixed(2)}px s${f.depth_sigma_m.toFixed(2)}`).join(", ")}`);
    expect(rmse).toBeLessThan(0.3);
    expect(rally.frames.some((f) => f.source === "interpolated")).toBe(true);
    expect(rally.frames.filter((f) => f.source === "fit").every((f) => f.uv)).toBe(true);

    // The editor's form: app axes (x across, y up, z along).
    const { frames, calibration } = toEditorFrames(res, src.frames, cameraFromExport(res.camera));
    const f = rally.frames[10];
    expect(fromAppFrame(frames[f.frame].ball_3d_pos!)).toEqual(f.xyz);
    expect(calibration.fov).toBeGreaterThan(0);
  });

  it("runs on a real clip (pol_ita_r1, a tuning clip) with its labelled court and touches", () => {
    const fx = JSON.parse(fs.readFileSync("eval/fixtures/pol_ita_r1.json", "utf8")) as Fixture;
    const label = JSON.parse(fs.readFileSync("eval/labels/pol_ita_r1.json", "utf8"));
    const src = sourceFromFixture(fx);
    const calib = runCalibrate(label, src, { fitK1: true });
    const res = runFit(src, calib, runTrack(src, cameraFromExport(calib.camera)), label, { drag: { mode: "off" } });
    expect(res.camera.mode).toBe("virtual-static");
    const flights = res.rallies[0].flights;
    expect(flights).toHaveLength(4);
    for (const fl of flights) {
      expect(fl.rmse_px).toBeLessThan(10);
      expect(Number.isFinite(fl.depth_sigma_m)).toBe(true);
    }
  });
});
