/**
 * vb3d command line: single-camera video -> metric 3D ball path.
 *
 *   npm run vb3d -- run <video|fixture.json> --calib clicks.json --contacts cuts.json --out result.json
 *   npm run vb3d -- calibrate <video|fixture.json> --calib clicks.json --out calib.json
 *   npm run vb3d -- track <fixture.json> --calib calib.json --out track.json      (prints cut suggestions)
 *   npm run vb3d -- fit <fixture.json> --calib calib.json --track track.json --contacts cuts.json --out result.json
 *
 * Options: --drag off|fit|<k> (default off), --no-k1 (do not fit radial
 * distortion; fitted by default), --no-size (leave out the apparent-size
 * depth cue; used by default where the analyzer measured the ball),
 * --net-top <m> (2.43), --beach, --no-filter, --last-floor (each rally's last
 * flight ends on the floor), --editor-frames <path> (the analyzer frames
 * with ball_3d_pos filled in, app frame, for the editor).
 *
 * `run` writes every stage next to --out: <out>.calib.json, <out>.track.json.
 * A video is first run through the analyzer (python/export_fixture.py).
 */
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import type { Fixture } from "../eval/types";
import { DEFAULT_DRAG_K, type CourtSpec } from "./court";
import { toEditorFrames } from "./export";
import {
  cameraFromExport, recheckCalibration, runCalibrate, runFit, runTrack, sourceFromFixture,
  type CalibrationStage, type Source, type TrackStage,
} from "./pipeline";
import type { DragMode } from "./types";
import type { Vb3dResult } from "./export";

/** Options that take no value. */
const SWITCHES = new Set(["no-k1", "no-size", "beach", "no-filter", "last-floor"]);
const argv = process.argv.slice(2);
const cmd = argv[0];
const positional: string[] = [];
const options = new Map<string, string>();
for (let i = 1; i < argv.length; i++) {
  const a = argv[i];
  if (!a.startsWith("--")) { positional.push(a); continue; }
  const name = a.slice(2);
  if (SWITCHES.has(name)) options.set(name, "");
  else options.set(name, argv[++i]);
}
const opt = (name: string) => options.get(name);
const has = (name: string) => options.has(name);

const readJson = (p: string) => JSON.parse(fs.readFileSync(p, "utf8"));
const writeJson = (p: string, v: unknown) => {
  fs.mkdirSync(path.dirname(path.resolve(p)), { recursive: true });
  fs.writeFileSync(p, JSON.stringify(v, null, 1));
  console.log(`wrote ${p}`);
};

function need(name: string): string {
  const v = opt(name);
  if (!v) fail(`missing --${name}`);
  return v!;
}

function fail(msg: string): never {
  console.error(`vb3d: ${msg}`);
  process.exit(1);
}

function dragMode(): DragMode {
  const d = opt("drag") ?? "off";
  if (d === "off") return { mode: "off" };
  if (d === "fit") return { mode: "fit", prior: DEFAULT_DRAG_K, sigma: 0.004 };
  const k = Number(d);
  if (!Number.isFinite(k) || k < 0) fail(`--drag must be off, fit or a number, got ${d}`);
  return { mode: "fixed", k };
}

const fitOptions = () => ({ drag: dragMode(), lastIsFloor: has("last-floor"), size: has("no-size") ? (false as const) : undefined });

const court = (): CourtSpec => ({ kind: has("beach") ? "beach" : "indoor", netTopM: Number(opt("net-top") ?? 2.43) });

/** The analyzer's output for the input: a fixture as is, or a video run through the analyzer first. */
function loadSource(input: string, workDir: string): Source {
  if (input.toLowerCase().endsWith(".json")) return sourceFromFixture(readJson(input) as Fixture);
  const name = path.basename(input).replace(/\.[^.]+$/, "");
  const py = process.platform === "win32" ? ".venv/Scripts/python.exe" : ".venv/bin/python";
  console.log(`[stage 0] analysing ${input} (python/export_fixture.py) ...`);
  const r = spawnSync(fs.existsSync(py) ? py : "python", ["python/export_fixture.py", input, "--name", name, "--out-dir", workDir], { stdio: "inherit" });
  if (r.status !== 0) fail("the analyzer failed");
  return sourceFromFixture(readJson(path.join(workDir, `${name}.json`)) as Fixture);
}

function reportSource(src: Source) {
  const det = src.frames.filter((f) => f.ball_img_pos && !f.ball_interpolated).length;
  const ts = src.frames.map((f) => f.timestamp);
  const gaps = ts.slice(1).map((t, i) => t - ts[i]);
  const vfr = gaps.length > 1 && Math.max(...gaps) - Math.min(...gaps) > 0.25 / src.fps;
  console.log(
    `[stage 0] ${src.clip}: ${src.width}x${src.height}, ${src.frames.length} frames, ${src.fps} fps nominal` +
      `${vfr ? " (variable frame rate: times from PTS)" : ""}, ${det} detections; camera ${src.cameraMoving ? `moving (pan/zoom): solving in reference frame ${src.courtFrame ?? 0}` : "static"}`,
  );
}

function reportCalibration(c: CalibrationStage) {
  const q = c.quality ?? recheckCalibration(c);
  const cam = cameraFromExport(c.camera);
  const C = c.camera.center;
  console.log(`[calibrate] from ${c.from}: f ${cam.f.toFixed(1)} px, k1 ${cam.k1.toFixed(4)}, camera centre [${C.map((v) => v.toFixed(2)).join(", ")}] m`);
  if (q) {
    console.log(`[calibrate] reprojection: mean ${q.meanPx.toFixed(2)} px, rmse ${q.rmsePx.toFixed(2)} px, max ${q.maxPx.toFixed(2)} px over ${q.perPoint.length} points -> ${q.ok ? "PASS" : "FAIL"}`);
    for (const w of q.warnings) console.log(`[calibrate]   warning: ${w}`);
    const worst = [...q.perPoint].sort((a, b) => b.errPx - a.errPx).slice(0, 3);
    console.log(`[calibrate]   worst: ${worst.map((p) => `${p.name} ${p.errPx.toFixed(1)} px`).join(", ")}`);
  }
}

function reportTrack(t: TrackStage) {
  const r = t.report;
  console.log(`[track] ${r.input} detections: ${r.outsideVolume} outside the play volume, ${r.static} static, ${r.unlinked} unlinked -> ${r.kept} kept in ${r.tracklets} tracklets`);
  console.log(`[track] suggested cuts: ${t.suggestions.map((s) => `${s.frame} (${s.reason}${s.score ? ` ${s.score.toFixed(0)}` : ""})`).join(", ") || "none"}`);
}

function reportResult(res: Vb3dResult) {
  console.log(`[fit] drag k ${res.drag_k.toFixed(4)} 1/m`);
  for (const r of res.rallies) {
    console.log(`[fit] rally ${r.id}: ${r.flights.length} flights, ${r.frames.length} frames (${r.frames.filter((f) => f.source === "fit").length} with a detection), size scale ${r.size_scale.toFixed(3)}`);
    for (const f of r.flights) {
      const speed = Math.hypot(...f.v0);
      console.log(
        `[fit]   ${String(f.start_frame).padStart(5)}-${String(f.end_frame).padEnd(5)} ${(f.start_contact ?? "?").padEnd(10)} ` +
          `${String(f.n_obs).padStart(3)} obs (${String(f.n_size).padStart(3)} sized)  rmse ${f.rmse_px.toFixed(2).padStart(5)} px  depth sigma ${f.depth_sigma_m.toFixed(2).padStart(5)} m  ` +
          `${(speed * 3.6).toFixed(0).padStart(3)} km/h${f.bridged ? "  bridged" : ""}${f.flagged ? `  FLAGGED: ${f.flags.join("; ")}` : ""}`,
      );
    }
    for (const s of r.skipped) console.log(`[fit]   ${String(s.start_frame).padStart(5)}-${String(s.end_frame).padEnd(5)} skipped: ${s.n_obs} detections at the end of the rally`);
  }
}

function writeEditorFrames(src: Source, res: Vb3dResult) {
  const p = opt("editor-frames");
  if (!p) return;
  const { frames, calibration } = toEditorFrames(res, src.frames, cameraFromExport(res.camera));
  writeJson(p, { clip: src.clip, calibration, frames });
}

function main() {
  const input = positional[0];
  if (!cmd || !input || !["run", "calibrate", "track", "fit"].includes(cmd)) {
    console.log(fs.readFileSync(new URL(import.meta.url), "utf8").split("*/")[0]);
    process.exit(cmd ? 1 : 0);
  }
  const out = need("out");
  const base = out.replace(/\.json$/i, "");
  const src = loadSource(input, `${base}.stages`);
  reportSource(src);

  if (cmd === "calibrate" || cmd === "run") {
    const calib = runCalibrate(readJson(need("calib")), src, { fitK1: !has("no-k1"), court: court() });
    reportCalibration(calib);
    if (cmd === "calibrate") return writeJson(out, calib);
    writeJson(`${base}.calib.json`, calib);
    const track = runTrack(src, cameraFromExport(calib.camera), { filter: !has("no-filter") });
    reportTrack(track);
    writeJson(`${base}.track.json`, track);
    const res = runFit(src, calib, track, readJson(need("contacts")), fitOptions());
    reportResult(res);
    writeJson(out, res);
    return writeEditorFrames(src, res);
  }
  const calib = runCalibrate(readJson(need("calib")), src, { fitK1: !has("no-k1"), court: court() });
  reportCalibration(calib);
  if (cmd === "track") {
    const track = runTrack(src, cameraFromExport(calib.camera), { filter: !has("no-filter") });
    reportTrack(track);
    return writeJson(out, track);
  }
  const track = readJson(need("track")) as TrackStage;
  const res = runFit(src, calib, track, readJson(need("contacts")), fitOptions());
  reportResult(res);
  writeJson(out, res);
  writeEditorFrames(src, res);
}

main();
