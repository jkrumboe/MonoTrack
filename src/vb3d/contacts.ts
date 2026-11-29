/**
 * Contacts: where a rally is cut into flights.
 *
 * M2 takes the cuts by hand. They are read from any of the formats the repo
 * already has, plus the spec's own list per rally:
 *  - { rallies: [{ id?, contacts: [{ frame, type? }], end? }] } or { rallies: [[frame, ...]] }
 *  - an eval label file (eval/labels/*.json): { touches: [{ frame, type }] }
 *  - the editor's saved RallyEdits (rallyEdits.ts): { version: 1, touches: { frame: kind | "none" } }
 * suggestCuts() proposes cuts from turns in the 2D track for the user to confirm.
 */
import type { FlightInput } from "./fit";
import { frameScale } from "./rally";
import type { Obs } from "./types";

export interface Contact {
  frame: number;
  type?: string;
}

export interface RallyCuts {
  id: number;
  /** Contacts in frame order; each starts a flight. */
  contacts: Contact[];
  /** Frame the last flight ends at, if not the end of its track (or a floor contact). */
  end?: number;
}

/** A gap between labelled touches this long (s) starts a new rally. */
const RALLY_GAP_S = 4;

/** Read cuts from any supported JSON shape. `frameTime` maps a frame to its time (s). */
export function loadContacts(json: unknown, frameTime: (frame: number) => number): RallyCuts[] {
  const j = json as Record<string, unknown>;
  if (Array.isArray(j.rallies)) {
    return (j.rallies as unknown[]).map((r, i) => {
      if (Array.isArray(r)) return { id: i + 1, contacts: r.map((frame) => ({ frame: Number(frame) })) };
      const o = r as { id?: number; contacts: (number | Contact)[]; end?: number };
      return {
        id: o.id ?? i + 1,
        contacts: o.contacts.map((c) => (typeof c === "number" ? { frame: c } : { frame: c.frame, type: c.type })),
        ...(o.end != null ? { end: o.end } : {}),
      };
    });
  }
  let touches: Contact[] = [];
  if (Array.isArray(j.touches)) touches = (j.touches as Contact[]).map((t) => ({ frame: t.frame, type: t.type }));
  else if (j.version === 1 && j.touches && typeof j.touches === "object") {
    touches = Object.entries(j.touches as Record<string, string>)
      .filter(([, kind]) => kind !== "none")
      .map(([frame, kind]) => ({ frame: Number(frame), type: kind }));
  } else throw new Error("contacts: expected { rallies }, an eval label file, or saved rally edits");
  touches.sort((a, b) => a.frame - b.frame);
  // One rally per run of touches without a long gap.
  const out: RallyCuts[] = [];
  for (const t of touches) {
    const cur = out[out.length - 1];
    const last = cur?.contacts[cur.contacts.length - 1];
    if (!cur || frameTime(t.frame) - frameTime(last!.frame) > RALLY_GAP_S) out.push({ id: out.length + 1, contacts: [t] });
    else cur.contacts.push(t);
  }
  return out;
}

/**
 * Flights of a rally from its cuts and the (filtered) detections. Flight j
 * runs from contact j to contact j+1 and takes the detections in
 * [start, end); the last flight runs to `end`, else to the last detection
 * that follows without a gap longer than maxGapS.
 */
export function flightsFromCuts(rally: RallyCuts, obs: Obs[], frameTime: (frame: number) => number, maxGapS = 0.5): FlightInput[] {
  const c = rally.contacts;
  if (!c.length) return [];
  let endFrame = rally.end;
  if (endFrame == null) {
    const after = obs.filter((o) => o.frame >= c[c.length - 1].frame);
    let last = after[0];
    for (const o of after) {
      if (last && o.t - last.t > maxGapS) break;
      last = o;
    }
    endFrame = last ? last.frame : c[c.length - 1].frame;
  }
  const bounds = [...c.map((x) => x.frame), endFrame];
  const flights: FlightInput[] = [];
  for (let j = 0; j < c.length; j++) {
    const a = bounds[j], b = bounds[j + 1];
    if (b <= a) continue;
    const isLast = j === c.length - 1;
    flights.push({
      tStart: frameTime(a),
      tEnd: frameTime(b),
      startFrame: a,
      endFrame: b,
      startContact: c[j].type,
      endContact: isLast ? undefined : c[j + 1].type,
      obs: obs.filter((o) => o.frame >= a && (isLast ? o.frame <= b : o.frame < b)),
    });
  }
  return flights;
}

export interface CutSuggestion {
  frame: number;
  t: number;
  /** Turn of the 2D velocity (degrees) or the speed ratio, whichever triggered. */
  score: number;
  reason: "turn" | "speed" | "track start";
}

export interface SuggestOptions {
  fps?: number;
  /** Detections each side used to estimate the velocity. Default 4 (at 30 fps). */
  window?: number;
  /** Smallest turn (deg) to suggest. Default 25. */
  minTurnDeg?: number;
  /** Smallest speed change (ratio) to suggest. Default 1.8. */
  minSpeedRatio?: number;
  /** Track starts (from linkTracks) to add as suggestions. */
  trackStarts?: number[];
}

/**
 * Proposed cuts where the 2D velocity turns or jumps. Before and after each
 * detection, a quadratic in time is fitted to u and v over a few detections
 * (so gravity's curve is not read as a turn) and its velocity at the
 * detection compared. Local maxima above the thresholds are returned.
 */
export function suggestCuts(obs: Obs[], opts: SuggestOptions = {}): CutSuggestion[] {
  const w = opts.window ?? Math.round(4 * frameScale(opts.fps));
  const minTurn = opts.minTurnDeg ?? 25;
  const minRatio = opts.minSpeedRatio ?? 1.8;
  const scores = obs.map((o, i) => {
    if (i < w || i + w >= obs.length) return null;
    const before = velocityAt(obs.slice(i - w, i + 1), o.t);
    const after = velocityAt(obs.slice(i, i + w + 1), o.t);
    if (!before || !after) return null;
    const sb = Math.hypot(...before), sa = Math.hypot(...after);
    if (sb < 1e-6 || sa < 1e-6) return null;
    const cos = (before[0] * after[0] + before[1] * after[1]) / (sb * sa);
    const turn = (Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI;
    const ratio = Math.max(sa / sb, sb / sa);
    return { turn, ratio };
  });
  const out: CutSuggestion[] = [];
  const val = (i: number) => {
    const s = scores[i];
    return s ? Math.max(s.turn / minTurn, s.ratio / minRatio) : 0;
  };
  for (let i = 0; i < obs.length; i++) {
    const s = scores[i];
    if (!s || val(i) < 1) continue;
    // Local maximum within the window.
    let isMax = true;
    for (let d = -w; d <= w && isMax; d++) if (d !== 0 && val(i + d) > val(i)) isMax = false;
    if (!isMax) continue;
    const byTurn = s.turn / minTurn >= s.ratio / minRatio;
    out.push({ frame: obs[i].frame, t: obs[i].t, score: byTurn ? s.turn : s.ratio, reason: byTurn ? "turn" : "speed" });
  }
  for (const f of opts.trackStarts ?? []) {
    const o = obs.find((x) => x.frame === f);
    if (o && !out.some((x) => Math.abs(x.frame - f) <= w)) out.push({ frame: f, t: o.t, score: 0, reason: "track start" });
  }
  return out.sort((a, b) => a.frame - b.frame);
}

/** Velocity (px/s) at time t from a quadratic fit of u and v over the detections. */
function velocityAt(seg: Obs[], t: number): [number, number] | null {
  if (seg.length < 3) return null;
  const fit = (y: (o: Obs) => number) => {
    // Least squares y = a + b tau + c tau^2, tau = t_i - t.
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, y0 = 0, y1 = 0, y2 = 0;
    for (const o of seg) {
      const tau = o.t - t, v = y(o);
      s0 += 1; s1 += tau; s2 += tau * tau; s3 += tau ** 3; s4 += tau ** 4;
      y0 += v; y1 += v * tau; y2 += v * tau * tau;
    }
    const M = [[s0, s1, s2], [s1, s2, s3], [s2, s3, s4]], r = [y0, y1, y2];
    const det = (A: number[][]) =>
      A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
    const D = det(M);
    if (Math.abs(D) < 1e-18) return null;
    const Mb = M.map((row, i) => [row[0], r[i], row[2]]);
    return det(Mb) / D; // b: the slope at tau = 0
  };
  const bu = fit((o) => o.u), bv = fit((o) => o.v);
  return bu == null || bv == null ? null : [bu, bv];
}
