/**
 * M8 tests: actuator feedback (saturation/mismatch/stuck/reversed),
 * ErrorTensor sign conventions, OutcomeEvaluator lexicographic safety
 * and PlasticityGate block reasons.
 */
import { check, section, finish } from "./harness.js";
import { DEFAULT_PROFILE } from "../src/brain/config/profile.js";
import {
  ActuatorFeedbackTensor,
} from "../src/brain/tensors/actuator-feedback.js";
import { ErrorTensor } from "../src/brain/tensors/error.js";
import {
  OutcomeEvaluator, type OutcomeInput,
} from "../src/brain/evaluation/outcome-evaluator.js";
import { evaluatePlasticityGate }
  from "../src/brain/learning/plasticity-gate.js";
import { SensorFrame, UNITS, FRAMES, type ChannelReading }
  from "../src/brain/adapters/sensor-frame.js";
import {
  episodeId, frameId, sensorId, decisionId, axisId,
} from "../src/brain/core/ids.js";
import { type AcceptedReference }
  from "../src/brain/arbitration/action-arbiter.js";

const base: Record<string, number> = {
  altitude: 1000, airspeed: 38, vertical_speed: 0, throttle_position: 0.8,
  pitch: 0, bank: 0, heading: 0, ground_track: 0, turn_coordinator: 0,
  aileron_position: 0, elevator_position: 0.025, rudder_position: 0,
  aoa: 0.05, sideslip: 0, roll_rate: 0, yaw_rate: 0, load_factor: 1,
};

function makeFrame(tick: number, overrides: Record<string, number> = {},
                   invalid: readonly string[] = []): SensorFrame {
  const readings = new Map<string, ChannelReading>();
  for (const [name, value] of Object.entries({ ...base, ...overrides })) {
    readings.set(name, { value, valid: !invalid.includes(name),
      unit: UNITS.metres, frame: FRAMES.world, confidence: 1.0,
      source: sensorId("test") });
  }
  return new SensorFrame(episodeId("m8"), frameId(`f-${tick}`), tick, 0.02,
    readings);
}

function reference(overrides: Partial<AcceptedReference> = {}):
  AcceptedReference {
  return {
    decisionId: decisionId("decision-1"), simTick: 0, source: "mission",
    mode: "navigate", desiredTrackRad: 0, desiredAltitudeDeltaM: 500,
    desiredSpeedRegime: 3, recoveryProfile: null, constraintsApplied: [],
    reason: "MISSION_ACCEPTED", missionProposalId: "req-1",
    intuitionProposalId: "int-1", agreement: "agree", rejected: [],
    learningAllowed: true, ...overrides,
  };
}

section("ActuatorFeedbackTensor: mismatch, saturation, fault classes");
{
  const feedback = new ActuatorFeedbackTensor(DEFAULT_PROFILE);
  const mismatch = feedback.observe({
    tick: 0, dt: 0.02,
    commanded: [0.3, 0.0, 0.0, 0.8],
    measured: [0.0, 0.0, 0.0, 0.8],
  }, frameId("af0"));
  check("command/measurement mismatch detected",
    mismatch.activation(axisId("CommandTracking")).dominant >= 3);

  const saturated = feedback.observe({
    tick: 1, dt: 0.02,
    commanded: [0.6, 0.0, 0.0, 0.8],
    measured: [0.35, 0.0, 0.0, 0.8],
  }, frameId("af1"));
  check("saturation flagged", saturated.activation(axisId("Saturation")).dominant === 2);
  check("saturated actuator is not successful execution",
    saturated.activation(axisId("CommandTracking")).dominant >= 3
    && saturated.activation(axisId("ControlAuthority")).dominant <= 2);

  const stuck = feedback.observe({
    tick: 2, dt: 0.02,
    commanded: [0.3, 0.0, 0.0, 0.8],
    measured: [0.0, 0.0, 0.0, 0.8],
    previousMeasured: [0.0, 0.0, 0.0, 0.8],
  }, frameId("af2"));
  check("stuck actuator detected",
    stuck.activation(axisId("FaultClass")).dominant === 1);

  const reversed = feedback.observe({
    tick: 3, dt: 0.02,
    commanded: [0.3, 0.0, 0.0, 0.8],
    measured: [-0.1, 0.0, 0.0, 0.8],
    previousMeasured: [0.0, 0.0, 0.0, 0.8],
  }, frameId("af3"));
  check("reversed actuator detected",
    reversed.activation(axisId("FaultClass")).dominant === 3);

  const good = feedback.observe({
    tick: 4, dt: 0.02,
    commanded: [0.1, 0.025, 0.0, 0.8],
    measured: [0.1, 0.025, 0.0, 0.8],
  }, frameId("af4"));
  check("matching response is on target with nominal authority",
    good.activation(axisId("CommandTracking")).dominant === 0
    && good.activation(axisId("ControlAuthority")).dominant === 4
    && good.activation(axisId("Saturation")).dominant === 0);
}

section("ErrorTensor sign conventions");
{
  const errorTensor = new ErrorTensor(DEFAULT_PROFILE);
  const before = makeFrame(0);
  // Below reference altitude, too slow, target to the right.
  const after = makeFrame(1, {
    altitude: 1200, airspeed: 30, heading: -0.3, pitch: 0, bank: 0 });
  const ref = reference({ desiredAltitudeDeltaM: 500,
    desiredTrackRad: 0, desiredSpeedRegime: 3 });
  const out = errorTensor.observe({ tick: 1, reference: ref, before, after },
    frameId("e1"));
  check("altitude below reference -> positive error class",
    out.activation(axisId("AltitudeError")).dominant > 3);
  check("slower than reference -> positive speed error class",
    out.activation(axisId("SpeedError")).dominant > 3);
  check("target track to the right -> positive track error class",
    out.activation(axisId("TrackError")).dominant > 3);
  check("attitude error is a non-negative magnitude",
    out.activation(axisId("AttitudeError")).dominant >= 3);

  // Above reference altitude and faster -> negative error classes.
  const over = makeFrame(2, { altitude: 1700, airspeed: 45, heading: 0.4 });
  const overOut = errorTensor.observe({ tick: 2, reference: ref,
    before, after: over }, frameId("e2"));
  check("altitude above reference -> negative error class",
    overOut.activation(axisId("AltitudeError")).dominant < 3);
  check("faster than reference -> negative speed error class",
    overOut.activation(axisId("SpeedError")).dominant < 3);
  check("target track to the left -> negative track error class",
    overOut.activation(axisId("TrackError")).dominant < 3);

  const invalidOut = errorTensor.observe({ tick: 3, reference: ref, before,
    after: makeFrame(3, {}, ["altitude", "airspeed"]) }, frameId("e3"));
  check("invalid inputs -> unknown errors and degraded confidence",
    invalidOut.activation(axisId("AltitudeError")).isUnknown()
    && invalidOut.activation(axisId("Confidence")).dominant < 3);
}

const evaluator = new OutcomeEvaluator(DEFAULT_PROFILE);
const errorTensor = new ErrorTensor(DEFAULT_PROFILE);

function outcomeInput(overrides: Partial<OutcomeInput> = {}):
  OutcomeInput {
  const ref = overrides.reference ?? reference();
  const before = overrides.before ?? makeFrame(0);
  const after = overrides.after ?? makeFrame(1, { altitude: 1500 });
  const errorFrame = errorTensor.observe({ tick: 1, reference: ref, before,
    after }, frameId("ev"));
  return {
    episodeId: episodeId("m8"),
    decisionId: ref.decisionId,
    windowStartTick: 0, windowEndTick: 10,
    before, after, reference: ref, errorFrame,
    learningMode: "shadow",
    ...overrides,
  };
}

section("OutcomeEvaluator: decision pairing and vector components");
{
  const outcome = evaluator.evaluate(outcomeInput());
  check("outcome points to the exact initiating decision id",
    outcome.decisionId === "decision-1"
    && outcome.outcomeId.startsWith("decision-1"));
  check("outcome vector carries all nine components separately",
    Object.keys(outcome.outcomeVector).length === 9
    && outcome.outcomeVector.safetyMarginDelta !== undefined);
  check("gate allowed in shadow mode with valid data",
    outcome.plasticityGateResult && outcome.gateReason === "allowed");
  check("positive modulator for good outcome",
    outcome.plasticityModulator > 0);
}

section("ambiguous overlapping actions suppress learning");
{
  const outcome = evaluator.evaluate(outcomeInput({
    ambiguousAttribution: true }));
  check("ambiguous attribution -> zero modulator",
    outcome.plasticityModulator === 0
    && outcome.modulatorReason === "ambiguous-attribution");
  check("gate blocked with explicit reason",
    !outcome.plasticityGateResult
    && outcome.gateReason === "ambiguous_attribution");
}

section("safety regression cannot be hidden by mission reward");
{
  // Climbs to the reference altitude (full mission progress) but tilts
  // the attitude toward the envelope edge (safety margin worse).
  const outcome = evaluator.evaluate(outcomeInput({
    after: makeFrame(1, { altitude: 1500, pitch: 0.25 }) }));
  check("mission progress is positive", outcome.outcomeVector.missionProgressDelta > 0.9);
  check("safety margin is negative", outcome.outcomeVector.safetyMarginDelta < 0);
  check("modulator is never positive despite mission progress",
    outcome.plasticityModulator < 0
    && outcome.modulatorReason === "safety-deteriorated");

  // Critical envelope event: frozen modulator, blocked gate.
  const critical = evaluator.evaluate(outcomeInput({
    after: makeFrame(1, { altitude: 1500, bank: 1.2 }) }));
  check("critical envelope event recorded",
    critical.outcomeVector.criticalEnvelopeEvent);
  check("critical event freezes modulator at zero",
    critical.plasticityModulator === 0
    && critical.modulatorReason === "critical-envelope-event-freeze");
  check("gate blocked by critical safety event",
    !critical.plasticityGateResult
    && critical.gateReason === "critical_safety_event");
}

section("invalid data -> zero modulator and blocked gate");
{
  const outcome = evaluator.evaluate(outcomeInput({
    after: makeFrame(1, {}, ["pitch", "bank"]) }));
  check("invalid data produces zero modulator",
    outcome.plasticityModulator === 0);
  check("gate blocks with low_sensor_confidence",
    !outcome.plasticityGateResult
    && outcome.gateReason === "low_sensor_confidence");
  const off = evaluatePlasticityGate({
    learningMode: "off", timestampsValid: true, sensorConfidenceClass: 3,
    sensorsDisagree: false, pairingValid: true, ambiguousAttribution: false,
    actuatorFault: false, criticalEnvelopeEvent: false,
    eligibilityWindowComplete: true, minSensorConfidenceClass: 2,
  });
  check("learning off always blocks", !off.allowed && off.reason === "learning_off");
  const badPair = evaluatePlasticityGate({
    learningMode: "sim_experiment", timestampsValid: true,
    sensorConfidenceClass: 3, sensorsDisagree: false, pairingValid: false,
    ambiguousAttribution: false, actuatorFault: false,
    criticalEnvelopeEvent: false, eligibilityWindowComplete: true,
    minSensorConfidenceClass: 2,
  });
  check("invalid pairing blocks", !badPair.allowed
    && badPair.reason === "invalid_pairing");
  const fault = evaluator.evaluate(outcomeInput({
    safetyFlags: { actuatorFault: true } }));
  check("actuator fault freezes plasticity",
    fault.plasticityModulator === 0
    && fault.gateReason === "actuator_fault");
}

finish("brain-outcome.test");
