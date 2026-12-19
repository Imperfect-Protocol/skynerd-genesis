/**
 * M5 tests: MissionRequest validation and MissionTensor proposals;
 * IntuitionTensor proposal contract, perception-only input guard, and
 * unknown hazard/profile abstention.
 */
import { check, section, finish } from "./harness.js";
import { AircraftProfile, DEFAULT_PROFILE }
  from "../src/brain/config/profile.js";
import { LocationTensor } from "../src/brain/tensors/location.js";
import { FlightTensor } from "../src/brain/tensors/flight.js";
import { EnergyTensor } from "../src/brain/tensors/energy.js";
import { ControlsTensor } from "../src/brain/tensors/controls.js";
import { ManeuverTensor } from "../src/brain/tensors/maneuver.js";
import {
  MissionTensor, validateMissionRequest, type MissionRequest,
} from "../src/brain/tensors/mission.js";
import {
  IntuitionTensor, assertPerceptionOnly, type IntuitionObservation,
} from "../src/brain/tensors/intuition.js";
import { SensorFrame, UNITS, FRAMES, type ChannelReading }
  from "../src/brain/adapters/sensor-frame.js";
import { episodeId, frameId, sensorId } from "../src/brain/core/ids.js";

function makeFrame(tick: number, values: Record<string, number>):
  SensorFrame {
  const readings = new Map<string, ChannelReading>();
  for (const [name, value] of Object.entries(values)) {
    readings.set(name, {
      value, valid: true, unit: UNITS.metres, frame: FRAMES.world,
      confidence: 1.0, source: sensorId("test") });
  }
  return new SensorFrame(episodeId("m5"), frameId(`f-${tick}`), tick, 0.02,
    readings);
}

const baseValues: Record<string, number> = {
  altitude: 1500, airspeed: 38, vertical_speed: 0, throttle_position: 0.8,
  aoa: 0.05, sideslip: 0, roll_rate: 0, yaw_rate: 0, load_factor: 1,
  pitch: 0, bank: 0, heading: 0, ground_track: 0, turn_coordinator: 0,
};

const location = new LocationTensor(DEFAULT_PROFILE);
const flight = new FlightTensor(DEFAULT_PROFILE);
const energy = new EnergyTensor(DEFAULT_PROFILE);
const controls = new ControlsTensor(DEFAULT_PROFILE);
const maneuver = new ManeuverTensor(DEFAULT_PROFILE);
const intuition = new IntuitionTensor(DEFAULT_PROFILE);

function observation(tick: number, overrides: Record<string, number> = {},
                     energyOverrides: Record<string, number> = {}):
  IntuitionObservation {
  const frame = makeFrame(tick, { ...baseValues, ...overrides });
  const energyFrame = makeFrame(tick, {
    ...baseValues, ...overrides, ...energyOverrides });
  return {
    tick,
    location: location.observe(frame, frameId(`o-${tick}`)),
    flight: flight.observe(frame, frameId(`o-${tick}`)),
    energy: energy.observe(energyFrame, frameId(`e-${tick}`)),
    controls: controls.observe(frame, frameId(`o-${tick}`)),
    maneuver: maneuver.observe(frame, frameId(`o-${tick}`)),
  };
}

function request(overrides: Partial<MissionRequest> = {}): MissionRequest {
  return {
    requestId: "req-1",
    intent: "navigate",
    target: { waypointId: "wp-1", coordinateFrame: "world" },
    targetAltitude: { value: 2500, unit: "m", datum: "msl" },
    targetTrack: { value: Math.PI / 2, unit: "rad", reference: "true" },
    targetSpeed: { value: 40, unit: "m/s", speedType: "ias" },
    routeConstraints: [],
    allowedModes: ["navigate"],
    priority: "normal",
    validFrom: 0,
    expiresAt: 10000,
    issuer: "operator",
    operatorApproval: "approved",
    ...overrides,
  };
}

section("MissionRequest schema, expiry and authority");
{
  const now = 100;
  check("valid request accepted",
    validateMissionRequest(request(), now, DEFAULT_PROFILE).ok);
  const cases: Array<[string, unknown, string]> = [
    ["malformed (missing fields)", { requestId: "x" }, "malformed"],
    ["raw text cannot be a request", "fly north and climb", "malformed"],
    ["expired", request({ validFrom: 0, expiresAt: 50 }), "expired"],
    ["not yet valid", request({ validFrom: 500, expiresAt: 1000 }),
      "not-yet-valid"],
    ["unauthorised (pending approval)",
      request({ operatorApproval: "pending" }), "unauthorised"],
    ["unauthorised (rejected approval)",
      request({ operatorApproval: "rejected" }), "unauthorised"],
    ["infeasible altitude",
      request({ targetAltitude: { value: 99999, unit: "m", datum: "msl" } }),
      "infeasible"],
    ["infeasible speed",
      request({ targetSpeed: { value: 0.5, unit: "m/s", speedType: "ias" } }),
      "infeasible"],
    ["unsupported coordinate frame",
      request({ target: { waypointId: "wp", coordinateFrame: "local" as "world" } }),
      "unsupported-frame"],
  ];
  for (const [label, candidate, expected] of cases) {
    const result = validateMissionRequest(candidate, now, DEFAULT_PROFILE);
    check(`${label} rejected as ${expected}`,
      !result.ok && result.reason === expected,
      JSON.stringify(result));
  }
}

section("MissionTensor emits a typed reference proposal");
{
  const mission = new MissionTensor(DEFAULT_PROFILE);
  const frame = makeFrame(100, baseValues);
  const loc = location.observe(frame, frameId("m"));
  const flt = flight.observe(frame, frameId("m"));
  const proposal = mission.propose(request(), 100, loc, flt,
    { currentPosition: { x: 0, y: 0, z: 1500 } });
  check("proposal is valid with mode navigate",
    proposal.valid && proposal.mode === "navigate");
  check("desired track encoded from targetTrack",
    proposal.desiredTrackRad !== null
    && proposal.frame.activation(mission.desiredTrack.id).dominant === 4);
  check("desired altitude delta computed from current altitude",
    proposal.desiredAltitudeDeltaM === 1000
    && proposal.frame.activation(mission.desiredAltitudeDelta.id).dominant === 6);
  check("desired speed regime encoded (40 m/s -> nominal band)",
    proposal.frame.activation(mission.desiredSpeedRegime.id).dominant === 3);
  check("priority encoded", proposal.priority === "normal");
  check("proposal carries no servo/command fields",
    !Object.keys(proposal).some((key) =>
      /servo|command|surface|actuator/i.test(key)));
  check("shape notation names mission axes",
    proposal.frame.spec.shapeNotation.includes("-> MissionMode"));
  const rejected = mission.propose("climb now please", 100, loc, flt);
  check("raw text rejected as abstention, not acted on",
    !rejected.valid && rejected.rejectionReason === "malformed"
    && rejected.mode === "abstain");
}

section("IntuitionTensor emits proposals, never servo commands");
{
  const obs = observation(0);
  const nominal = intuition.propose(obs, frameId("i0"));
  check("nominal perception -> nominal hazard proposal",
    nominal.valid && nominal.hazardClass === "nominal"
    && nominal.severity === "none" && nominal.urgency === "monitor"
    && nominal.authorityRequest === "none");
  check("proposal has no servo/command fields",
    !Object.keys(nominal).some((key) =>
      /servo|command|surface|actuator/i.test(key)));
  check("hazard axis is multi-label with explicit unknown policy",
    intuition.hazardClass.kind === "MultiLabel"
    && intuition.hazardClass.unknownPolicy === "ExplicitUnknown");
}

section("Intuition input contract excludes Servo request");
{
  const obs = observation(1);
  assertPerceptionOnly(obs);
  check("perception-only observation accepted", true);
  let threw = false;
  try {
    assertPerceptionOnly({ ...obs, servoRequest: [0, 0, 0, 0.8] });
  } catch {
    threw = true;
  }
  check("servo request field rejected", threw);
  threw = false;
  try {
    assertPerceptionOnly({ ...obs, command: "elevator up" });
  } catch {
    threw = true;
  }
  check("command field rejected", threw);
}

section("hazards map to configured recovery profiles");
{
  // Stalled: AoA beyond critical with sideslip/rates calm.
  const stalledObs = observation(2, { aoa: 0.40 });
  const stalled = intuition.propose(stalledObs, frameId("i2"));
  check("stalled AoA -> stall hazard, critical, immediate",
    stalled.valid && stalled.hazardClass === "stall"
    && stalled.severity === "critical" && stalled.urgency === "immediate"
    && stalled.authorityRequest === "request protective override");
  check("stall proposes configured recovery profile",
    stalled.recoveryProfile === "synthetic:push-reduce-aoa");
  // Asymmetric stall: stall + asymmetric sideslip.
  const asymObs = observation(3, { aoa: 0.40, sideslip: -0.12 });
  const asym = intuition.propose(asymObs, frameId("i3"));
  check("stall with asymmetry -> asymmetric stall",
    asym.hazardClass === "asymmetric stall");
  // Unusual attitude: bank beyond regime threshold, calm energy.
  const unusualObs = observation(4, { bank: 1.2 });
  const unusual = intuition.propose(unusualObs, frameId("i4"));
  check("unusual attitude proposes wings-level recovery",
    unusual.valid && unusual.hazardClass === "unusual attitude"
    && unusual.recoveryProfile === "synthetic:wings-level-recover");
}

section("unknown hazard or unconfigured profile abstains");
{
  // All core energy inputs invalid -> energy confidence low, hazard unknown.
  const readings = new Map<string, ChannelReading>();
  readings.set("pitch", { value: 0, valid: true, unit: UNITS.rad,
    frame: FRAMES.body, confidence: 1, source: sensorId("test") });
  const emptyFrame = new SensorFrame(episodeId("m5"), frameId("bad"), 5, 0.02,
    readings);
  const badObs: IntuitionObservation = {
    tick: 5,
    location: location.observe(emptyFrame, frameId("bad")),
    flight: flight.observe(emptyFrame, frameId("bad")),
    energy: energy.observe(emptyFrame, frameId("bad")),
    controls: controls.observe(emptyFrame, frameId("bad")),
    maneuver: maneuver.observe(emptyFrame, frameId("bad")),
  };
  const unknown = intuition.propose(badObs, frameId("i5"));
  check("unavailable hazard evidence -> unknown hazard, invalid proposal",
    !unknown.valid && unknown.hazardClass === "unknown"
    && unknown.confidenceClass === 0);

  // A profile whose catalogue lacks the stall profile must abstain.
  const limitedProfile = new AircraftProfile({
    recoveryProfiles: ["synthetic:other", "synthetic:another"] });
  const limited = new IntuitionTensor(limitedProfile);
  const stallFrame = makeFrame(6, { ...baseValues, aoa: 0.40 });
  const limitedObs: IntuitionObservation = {
    tick: 6,
    location: location.observe(stallFrame, frameId("l6")),
    flight: flight.observe(stallFrame, frameId("l6")),
    energy: energy.observe(stallFrame, frameId("l6")),
    controls: controls.observe(stallFrame, frameId("l6")),
    maneuver: maneuver.observe(stallFrame, frameId("l6")),
  };
  const unconfigured = limited.propose(limitedObs, frameId("i6"));
  check("unconfigured recovery profile -> abstention, unknown profile",
    !unconfigured.valid && unconfigured.recoveryProfile === "synthetic:push-reduce-aoa"
    && unconfigured.reason === "recovery-profile-unconfigured");
}

finish("brain-mission-intuition.test");
