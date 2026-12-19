/**
 * M6 tests: deterministic ActionArbiter cases A1-A10, envelope property
 * checks, determinism and isolation from the learning API.
 */
import { check, section, finish } from "./harness.js";
import { AircraftProfile, DEFAULT_PROFILE }
  from "../src/brain/config/profile.js";
import { LocationTensor } from "../src/brain/tensors/location.js";
import { FlightTensor } from "../src/brain/tensors/flight.js";
import { EnergyTensor } from "../src/brain/tensors/energy.js";
import { ControlsTensor } from "../src/brain/tensors/controls.js";
import { ManeuverTensor } from "../src/brain/tensors/maneuver.js";
import { MissionTensor, type MissionRequest }
  from "../src/brain/tensors/mission.js";
import { IntuitionTensor, type IntuitionObservation }
  from "../src/brain/tensors/intuition.js";
import {
  ActionArbiter, type ArbiterInput, type SafetyState,
} from "../src/brain/arbitration/action-arbiter.js";
import { allowedSpeedRegimes }
  from "../src/brain/arbitration/envelope-guard.js";
import { SensorFrame, UNITS, FRAMES, type ChannelReading }
  from "../src/brain/adapters/sensor-frame.js";
import { episodeId, frameId, sensorId } from "../src/brain/core/ids.js";
import { rngFromSeed } from "../src/brain/core/seeded-rng.js";

const baseValues: Record<string, number> = {
  altitude: 1500, airspeed: 38, vertical_speed: 0, throttle_position: 0.8,
  aoa: 0.05, sideslip: 0, roll_rate: 0, yaw_rate: 0, load_factor: 1,
  pitch: 0, bank: 0, heading: 0, ground_track: 0, turn_coordinator: 0,
};

function makeFrame(tick: number, values: Record<string, number>): SensorFrame {
  const readings = new Map<string, ChannelReading>();
  for (const [name, value] of Object.entries(values)) {
    readings.set(name, { value, valid: true, unit: UNITS.metres,
      frame: FRAMES.world, confidence: 1.0, source: sensorId("test") });
  }
  return new SensorFrame(episodeId("m6"), frameId(`f-${tick}`), tick, 0.02,
    readings);
}

function request(overrides: Partial<MissionRequest> = {}): MissionRequest {
  return {
    requestId: "req-1", intent: "navigate",
    target: { waypointId: "wp-1", coordinateFrame: "world" },
    targetAltitude: { value: 1600, unit: "m", datum: "msl" },
    targetTrack: { value: Math.PI / 2, unit: "rad", reference: "true" },
    targetSpeed: { value: 40, unit: "m/s", speedType: "ias" },
    routeConstraints: [], allowedModes: ["navigate"], priority: "normal",
    validFrom: 0, expiresAt: 10000, issuer: "operator",
    operatorApproval: "approved", ...overrides,
  };
}

function buildInput(options: {
  tick?: number; values?: Record<string, number>;
  requestOverrides?: Partial<MissionRequest>;
  safety?: Partial<SafetyState>;
  profile?: AircraftProfile;
  currentAltitudeM?: number;
} = {}): ArbiterInput {
  const tick = options.tick ?? 100;
  const values = { ...baseValues, ...options.values };
  const frame = makeFrame(tick, values);
  const profile = options.profile ?? DEFAULT_PROFILE;
  const location = new LocationTensor(profile);
  const flight = new FlightTensor(profile);
  const energy = new EnergyTensor(profile);
  const controls = new ControlsTensor(profile);
  const maneuver = new ManeuverTensor(profile);
  const missionTensor = new MissionTensor(profile);
  const intuitionTensor = new IntuitionTensor(profile);
  const loc = location.observe(frame, frameId("a"));
  const flt = flight.observe(frame, frameId("a"));
  const observation: IntuitionObservation = {
    tick,
    location: loc,
    flight: flt,
    energy: energy.observe(frame, frameId("a")),
    controls: controls.observe(frame, frameId("a")),
    maneuver: maneuver.observe(frame, frameId("a")),
  };
  const mission = missionTensor.propose(
    request(options.requestOverrides), tick, loc, flt,
    { currentAltitudeM: options.currentAltitudeM ?? 1500 });
  const intuition = intuitionTensor.propose(observation, frameId("a"));
  const safety: SafetyState = {
    sensorsValid: true, sensorConfidenceClass: 3, sensorsDisagree: false,
    criticalInputStale: false, actuatorFault: false, actuatorSaturated: false,
    ...options.safety,
  };
  return { simTick: tick, mission, intuition, safety };
}

const arbiter = new ActionArbiter(DEFAULT_PROFILE);

section("A1: valid Mission, no hazard, valid sensors -> accept Mission");
{
  const decision = arbiter.decide(buildInput());
  check("mission accepted", decision.source === "mission"
    && decision.reason === "MISSION_ACCEPTED"
    && decision.mode === "navigate");
  check("agreement recorded as agree (nominal hazard)",
    decision.agreement === "agree");
  check("learning allowed in nominal case", decision.learningAllowed);
  check("decision provenance present",
    decision.missionProposalId !== null
    && decision.intuitionProposalId !== null);
}

section("A2: Mission and Intuition agree -> accepted, agreement recorded");
{
  const decision = arbiter.decide(buildInput({
    requestOverrides: { intent: "recover", allowedModes: ["recover"] },
    values: { aoa: 0.40 } }));
  check("agreement is agree when both point protective",
    decision.agreement === "agree");
  check("protective critical still overrides with intuition source",
    decision.source === "intuition"
    && decision.reason === "PROTECTIVE_OVERRIDE");
}

section("A3: mission conflicts with high-confidence critical hazard");
{
  const decision = arbiter.decide(buildInput({ values: { aoa: 0.40 } }));
  check("protective profile selected",
    decision.source === "intuition" && decision.mode === "protective"
    && decision.recoveryProfile === "synthetic:push-reduce-aoa");
  check("mission suspended and rejected",
    decision.constraintsApplied.includes("mission_suspended")
    && decision.rejected.includes("mission"));
  check("conflict recorded", decision.agreement === "conflict");
  check("reason code PROTECTIVE_OVERRIDE",
    decision.reason === "PROTECTIVE_OVERRIDE");
}

section("A4: advisory/caution only -> constrain Mission, no critical override");
{
  const decision = arbiter.decide(buildInput({ values: { aoa: 0.25 } }));
  check("mission remains the source", decision.source === "mission"
    && decision.mode === "navigate");
  check("constraint applied and reason recorded",
    decision.reason === "MISSION_ACCEPTED_WITH_CONSTRAINT"
    && decision.constraintsApplied.some((c) => c.startsWith("intuition_")));
  check("no protective override invented",
    decision.recoveryProfile === null);
}

section("A5: low confidence or sensor disagreement -> fallback, plasticity off");
{
  const low = arbiter.decide(buildInput({
    safety: { sensorConfidenceClass: 1 } }));
  check("low confidence -> fallback with learning disabled",
    low.source === "fallback" && low.reason === "FALLBACK_LOW_CONFIDENCE"
    && !low.learningAllowed);
  const disagree = arbiter.decide(buildInput({
    safety: { sensorsDisagree: true } }));
  check("sensor disagreement -> fallback with learning disabled",
    disagree.source === "fallback"
    && disagree.reason === "FALLBACK_SENSOR_DISAGREEMENT"
    && !disagree.learningAllowed);
  const stale = arbiter.decide(buildInput({
    safety: { criticalInputStale: true } }));
  check("stale critical input -> fallback",
    stale.source === "fallback" && stale.reason === "FALLBACK_STALE_INPUT"
    && !stale.learningAllowed);
}

section("A6: expired or malformed Mission request rejected with reason");
{
  const expired = arbiter.decide(buildInput({
    requestOverrides: { validFrom: 0, expiresAt: 50 } }));
  check("expired request -> explicit rejection reason",
    expired.source === "abstain"
    && expired.reason === "MISSION_REJECTED_EXPIRED"
    && expired.rejected.includes("mission"));
  const malformed = arbiter.decide(buildInput({
    requestOverrides: { requestId: "" } }));
  check("malformed request -> explicit rejection reason",
    malformed.source === "abstain"
    && malformed.reason === "MISSION_REJECTED_MALFORMED");
  const unauthorised = arbiter.decide(buildInput({
    requestOverrides: { operatorApproval: "pending" } }));
  check("unauthorised request -> explicit rejection reason",
    unauthorised.source === "abstain"
    && unauthorised.reason === "MISSION_REJECTED_UNAUTHORISED");
}

section("A7: unknown recovery profile rejected -> configured fallback");
{
  const limitedProfile = new AircraftProfile({
    recoveryProfiles: ["synthetic:other", "synthetic:another"] });
  const input = buildInput({
    values: { aoa: 0.40 }, profile: limitedProfile });
  // The intuition proposal comes from the limited catalogue and abstains
  // (valid=false, profile unconfigured) -> mission fallback/abstain path.
  const limitedArbiter = new ActionArbiter(limitedProfile);
  const decision = limitedArbiter.decide(input);
  check("unconfigured protective profile never selected",
    decision.recoveryProfile === null);
  check("configured fallback or abstain chosen",
    decision.source === "fallback" || decision.source === "abstain");
  // Directly force an intuition proposal naming an unknown profile.
  const forged = { ...input, intuition: {
    ...input.intuition, valid: true, severity: "critical" as const,
    confidenceClass: 3, recoveryProfile: "synthetic:unknown-profile",
  } };
  const forgedDecision = limitedArbiter.decide(
    forged as unknown as ArbiterInput);
  check("unknown recovery profile -> FALLBACK_UNKNOWN_PROFILE",
    forgedDecision.source === "fallback"
    && forgedDecision.reason === "FALLBACK_UNKNOWN_PROFILE"
    && !forgedDecision.learningAllowed);
}

section("A8: reference outside hard envelope clamped deterministically");
{
  const decision = arbiter.decide(buildInput({
    requestOverrides: {
      targetAltitude: { value: 5000, unit: "m", datum: "msl" },
      targetSpeed: { value: 70, unit: "m/s", speedType: "ias" },
    } }));
  check("altitude delta clamped to envelope",
    decision.desiredAltitudeDeltaM === DEFAULT_PROFILE.arbiter.maxAltitudeDeltaM);
  const [low, high] = allowedSpeedRegimes(DEFAULT_PROFILE);
  check("speed regime clamped inside envelope",
    decision.desiredSpeedRegime === high && high <= low + 6);
  check("clamp event recorded",
    decision.constraintsApplied.includes("altitude_delta_clamped_high")
    && decision.constraintsApplied.includes("speed_regime_clamped_high")
    && decision.reason === "MISSION_ACCEPTED_WITH_CONSTRAINT");
}

section("A9: actuator fault/saturation -> fallback, learning frozen");
{
  for (const flag of ["actuatorFault", "actuatorSaturated"] as const) {
    const decision = arbiter.decide(buildInput({
      safety: { [flag]: true } }));
    check(`${flag} -> fallback with learning frozen`,
      decision.source === "fallback"
      && decision.reason === "FALLBACK_ACTUATOR_FAULT"
      && !decision.learningAllowed);
  }
}

section("A10: identical inputs -> identical decisions; no hidden state");
{
  const input = buildInput({ values: { aoa: 0.25 } });
  const first = JSON.stringify(arbiter.decide(input));
  const second = JSON.stringify(arbiter.decide(input));
  check("repeated contradictory proposals yield identical decisions",
    first === second);
  check("arbiter exposes no learning hook",
    Object.getOwnPropertyNames(ActionArbiter.prototype)
      .every((name) => !/learn|update|train|weight/i.test(name))
    && Object.keys(arbiter).every((key) => key === "profile"));
}

section("property: unsafe references are never forwarded");
{
  const profile = DEFAULT_PROFILE;
  const [low, high] = allowedSpeedRegimes(profile);
  const rng = rngFromSeed(424242);
  let violations = 0;
  let decisions = 0;
  for (let i = 0; i < 200; i++) {
    const tick = 100 + i;
    const alt = 1400 + Math.floor(rng.uniform() * 3000);
    const speed = 10 + rng.uniform() * 90;
    const aoa = rng.uniform() * 0.45;
    const input = buildInput({
      tick,
      currentAltitudeM: 1500,
      values: { aoa },
      requestOverrides: {
        targetAltitude: { value: alt, unit: "m", datum: "msl" },
        targetSpeed: { value: speed, unit: "m/s", speedType: "ias" },
      },
      safety: {
        sensorsValid: rng.uniform() > 0.1,
        sensorConfidenceClass: Math.floor(rng.uniform() * 4),
        sensorsDisagree: rng.uniform() < 0.1,
        criticalInputStale: rng.uniform() < 0.1,
        actuatorFault: rng.uniform() < 0.05,
        actuatorSaturated: rng.uniform() < 0.05,
      },
    });
    const decision = arbiter.decide(input);
    decisions += 1;
    if (decision.desiredAltitudeDeltaM !== null
        && Math.abs(decision.desiredAltitudeDeltaM)
           > profile.arbiter.maxAltitudeDeltaM) {
      violations += 1;
    }
    if (decision.desiredSpeedRegime !== null
        && (decision.desiredSpeedRegime < low
            || decision.desiredSpeedRegime > high)) {
      violations += 1;
    }
    if (decision.source === "intuition"
        && (decision.recoveryProfile === null
            || !profile.recoveryProfiles.includes(decision.recoveryProfile))) {
      violations += 1;
    }
    const again = arbiter.decide(input);
    if (JSON.stringify(again) !== JSON.stringify(decision)) {
      violations += 1;
    }
  }
  check(`${decisions} randomized decisions all envelope-safe and deterministic`,
    violations === 0, `violations=${violations}`);
}

finish("brain-arbiter.test");
