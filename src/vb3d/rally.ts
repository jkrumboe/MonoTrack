/**
 * Joint fit of a whole rally: each flight's (p0, v0), one shared drag k,
 * and continuity at every contact (flight j ends where flight j+1 starts).
 *
 * Flights with enough detections are first fitted on their own for a start.
 * A shorter one is not: it starts as the drag-free arc joining its
 * neighbours' ends, and the joint fit leaves it to continuity and whatever
 * detections it has.
 */
import type { Camera } from "./camera";
import { GRAVITY, simulate } from "./dynamics";
import { fitJoint, type FitOptions, type FlightFit, type FlightInput } from "./fit";
import { fitFlight } from "./flight";
import { add, scale, sub, type Vec3 } from "./linalg";
import { linearInit } from "./linearInit";

/** Flights with fewer detections than this are bridged by continuity, not fitted alone (at 30 fps). */
export const MIN_FLIGHT_OBS = 6;

export interface RallyFitOptions extends FitOptions {
  /** Detections a flight needs to be fitted alone. Default MIN_FLIGHT_OBS scaled with the frame rate above 45 fps. */
  minFlightObs?: number;
  /** Frame rate, for scaling minFlightObs. */
  fps?: number;
}

export interface RallyFlightFit extends FlightFit {
  /** Started from its neighbours rather than fitted alone first. */
  bridged: boolean;
}

export interface RallyFit {
  /** The flights fitted (the input less any skipped), in order; flights[i] is inputs[i]'s fit. */
  inputs: FlightInput[];
  flights: RallyFlightFit[];
  /** Flights at either end of the rally with too few detections to determine (no neighbour on one side). */
  skipped: { startFrame: number; endFrame: number; nObs: number }[];
  k: number;
  /** Fitted scale on the size-implied depths (1 when not fitted). */
  sizeScale: number;
  cost: number;
}

/** Frame-count limits scale with the frame rate above 45 fps (project convention). */
export const frameScale = (fps: number | undefined) => (fps && fps > 45 ? fps / 30 : 1);

/** An end flight needs this many detections: with a neighbour on one side only, continuity fixes p0 but not v0. */
const MIN_END_FLIGHT_OBS = 3;

export function fitRally(cam: Camera, input: FlightInput[], opts: RallyFitOptions): RallyFit {
  let a = 0, b = input.length;
  while (a < b && input[a].obs.length < MIN_END_FLIGHT_OBS) a++;
  while (b > a && input[b - 1].obs.length < MIN_END_FLIGHT_OBS) b--;
  const flights = input.slice(a, b);
  const skipped = [...input.slice(0, a), ...input.slice(b)].map((f) => ({ startFrame: f.startFrame, endFrame: f.endFrame, nObs: f.obs.length }));
  if (!flights.length) return { inputs: [], flights: [], skipped, k: 0, sizeScale: 1, cost: 0 };
  const minObs = opts.minFlightObs ?? Math.round(MIN_FLIGHT_OBS * frameScale(opts.fps));
  const alone = flights.map((f) => (f.obs.length >= minObs ? fitFlight(cam, f, { ...opts, continuity: false }) : null));
  const k0 = opts.drag.mode === "off" ? 0 : opts.drag.mode === "fixed" ? opts.drag.k : opts.drag.prior;

  const seeds: { p0: Vec3; v0: Vec3 }[] = [];
  flights.forEach((f, j) => {
    const a = alone[j];
    if (a) { seeds.push({ p0: a.p0, v0: a.v0 }); return; }
    seeds.push(bridgeSeed(cam, f, j > 0 ? { ...seeds[j - 1], f: flights[j - 1] } : null, alone[j + 1] ?? null, k0));
  });

  const joint = fitJoint(cam, flights, seeds, { ...opts, continuity: true });
  return {
    inputs: flights,
    skipped,
    flights: joint.flights.map((fl, j) => ({ ...fl, bridged: !alone[j] })),
    k: joint.k,
    sizeScale: joint.sizeScale,
    cost: joint.lsq.cost,
  };
}

/** Start for a short flight: the arc joining the previous flight's end to the next one's start. */
function bridgeSeed(
  cam: Camera,
  f: FlightInput,
  prev: { p0: Vec3; v0: Vec3; f: FlightInput } | null,
  next: { p0: Vec3 } | null,
  k: number,
): { p0: Vec3; v0: Vec3 } {
  const T = Math.max(1e-3, f.tEnd - f.tStart);
  const prevEnd = prev ? simulate(prev.p0, prev.v0, k, [prev.f.tEnd - prev.f.tStart]) : null;
  const pStart = prevEnd?.pos[0] ?? null;
  const pEnd = next?.p0 ?? null;
  if (pStart && pEnd) {
    // Drag-free: pEnd = pStart + v0 T - g T^2 / 2 (z).
    return { p0: pStart, v0: add(scale(sub(pEnd, pStart), 1 / T), [0, 0, 0.5 * GRAVITY * T]) };
  }
  const lin = f.obs.length >= 3 ? linearInit(cam, f.obs, f.tStart) : null;
  if (lin?.ok) return { p0: pStart ?? lin.p0, v0: lin.v0 };
  if (pStart) return { p0: pStart, v0: prevEnd!.vel[0] };
  if (pEnd) return { p0: pEnd, v0: [0, 0, 0.5 * GRAVITY * T] };
  return { p0: [0, 0, 2], v0: [0, 0, 0] };
}
