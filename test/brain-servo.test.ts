/**
 * M7 tests: ServoTensor bounds/rate limits, determinism, invalid-input
 * fallback, and a closed-loop learning-off episode with complete
 * action/response logging and baseline metrics.
 */
import { check, section, finish } from "./harness.js";
import { DEFAULT_PROFILE } from "../src/brain/config/profile.js";
import { BrainFlight } from "../src/brain/adapters/brain-flight.js";
import { EpisodeReplay } from "../src/brain/adapters/recorder.js";
import { ServoTensor } from "../src/brain/tensors/servo.js";
import { FlightTensor } from "../src/brain/tensors/flight.js";
import { EnergyTensor } from "../src/brain/tensors/energy.js";
import { SensorFrame, UNITS, FRAMES, type ChannelReading }
  from "../src/brain/adapters/sensor-frame.js";
import { episodeId, frameId, sensorId, decisionId }
  from "../src/brain/core/ids.js";
import { SURFACE_LIMITS } from "../src/physics/surfaces.js";

section("Servo demand axes are explicit");
{
  const servo = new ServoTensor(DEFAULT_PROFILE);
  check("four bounded demand axes with units",
    servo.spec.outputAxes.slice(0, 4).every((axis) => axis.units === "1")
    && servo.pitchDemand.cardinality === 7
    && servo.rollDemand.cardinality === 7
    && servo.yawCoordinationDemand.cardinality === 5
    && servo.powerDemand.cardinality === 7);
  check("servo shape notation names inputs and outputs",
    servo.spec.shapeNotation.includes("-> PitchDemand x RollDemand"));
}

section("closed-loop learning-off episode: complete log and metrics");
let flightResult: ReturnType<BrainFlight["run"]> | null = null;
{
  const flight = new BrainFlight({
    episodeId: episodeId("m7-baseline"), seed: 77, ticks: 500,
    learningMode: "off" });
  flightResult = flight.run();
  const metrics = flightResult.metrics;
  console.log(`  baseline metrics: ticks=${metrics.ticks} `
    + `decisions=${metrics.decisions} `
    + `meanAbsVs=${metrics.meanAbsVerticalSpeed.toFixed(3)} `
    + `meanAbsBank=${metrics.meanAbsBank.toFixed(3)} `
    + `meanAbsPitch=${metrics.meanAbsPitch.toFixed(3)} `
    + `effort=${metrics.meanControlEffort.toFixed(3)} `
    + `outcome=${metrics.outcome}`);
  check("episode completed all ticks and stayed alive",
    metrics.ticks === 500 && metrics.outcome === "alive");
  check("one decision per 0.2 s window",
    metrics.decisions === 50
    && flightResult.decisions.length === 50
    && flightResult.servos.length === 50);
  check("every decision has a servo request and provenance",
    flightResult.decisions.every((decision, i) =>
      decision.decisionId.length > 0
      && flightResult!.servos[i].decisionId === decision.decisionId));
  const replay = new EpisodeReplay(flightResult.recorder.toJSONL());
  check("recorder holds every frame, decision and outcome",
    replay.frames.length === 500
    && replay.decisions.length === 50
    && replay.outcomes.length === 50);
  check("action/response log pairs command and measured response",
    replay.frames.every((frame) =>
      frame.get("aileron_position") !== undefined
      && frame.get("throttle_position") !== undefined));
}

section("demand bounds and rate limits always hold");
{
  let boundsOk = true;
  let rateOk = true;
  let prev = new Float64Array([0, 0.02485, 0, 0.8]);
  for (const servo of flightResult!.servos) {
    for (let channel = 0; channel < 4; channel++) {
      const [low, high] = SURFACE_LIMITS[channel];
      if (servo.leverTargets[channel] < low - 1e-12
          || servo.leverTargets[channel] > high + 1e-12) {
        boundsOk = false;
      }
      const maxStep = channel === 3
        ? DEFAULT_PROFILE.servo.maxThrottleRatePerS * 0.2
        : DEFAULT_PROFILE.servo.maxSurfaceRateRadS * 0.2;
      if (Math.abs(servo.leverTargets[channel] - prev[channel])
          > maxStep + 1e-9) {
        rateOk = false;
      }
    }
    prev = servo.leverTargets;
    if (Math.abs(servo.pitchDemand) > 1 || Math.abs(servo.rollDemand) > 1
        || Math.abs(servo.yawDemand) > 1 || servo.powerDemand < 0
        || servo.powerDemand > 1) {
      boundsOk = false;
    }
  }
  check("lever targets always inside hardware bounds", boundsOk);
  check("lever targets obey the independent rate limit", rateOk);
}

section("controller deterministic for identical state/config");
{
  const a = new BrainFlight({ episodeId: episodeId("m7-det-a"), seed: 123,
    ticks: 200, learningMode: "off" }).run();
  const b = new BrainFlight({ episodeId: episodeId("m7-det-b"), seed: 123,
    ticks: 200, learningMode: "off" }).run();
  // Episode ids differ in the meta/frame lines; compare decisions + servos.
  check("identical seeds yield identical decisions and servo requests",
    JSON.stringify(a.decisions.map((d) => ({ ...d, decisionId: "" })))
    === JSON.stringify(b.decisions.map((d) => ({ ...d, decisionId: "" })))
    && JSON.stringify(a.servos.map((s) => [...s.leverTargets]))
    === JSON.stringify(b.servos.map((s) => [...s.leverTargets])));
}

section("invalid input yields configured fallback, not undefined output");
{
  const servo = new ServoTensor(DEFAULT_PROFILE);
  const flight = new FlightTensor(DEFAULT_PROFILE);
  const energy = new EnergyTensor(DEFAULT_PROFILE);
  const empty = new SensorFrame(episodeId("m7-bad"), frameId("bad"), 0, 0.02,
    new Map<string, ChannelReading>());
  const flightFrame = flight.observe(empty, frameId("bad"));
  const energyFrame = energy.observe(empty, frameId("bad"));
  const request = servo.step({
    tick: 0,
    reference: {
      decisionId: decisionId("d-bad"), simTick: 0, source: "mission",
      mode: "navigate", desiredTrackRad: null,
      desiredAltitudeDeltaM: null, desiredSpeedRegime: null,
      recoveryProfile: null, constraintsApplied: [], reason: "MISSION_ACCEPTED",
      missionProposalId: null, intuitionProposalId: null, agreement: "neutral",
      rejected: [], learningAllowed: true,
    },
    flight: flightFrame,
    energy: energyFrame,
  }, frameId("bad:servo"), 0.2);
  check("fallback flagged and defined on unavailable flight state",
    request.fallbackApplied);
  check("fallback outputs are finite and bounded",
    Number.isFinite(request.pitchDemand) && Number.isFinite(request.rollDemand)
    && Number.isFinite(request.yawDemand) && Number.isFinite(request.powerDemand)
    && request.pitchDemand === 0 && request.rollDemand === 0
    && request.powerDemand === DEFAULT_PROFILE.servo.trimThrottle);
  check("fallback lever targets respect bounds",
    [...request.leverTargets].every((value, channel) =>
      value >= SURFACE_LIMITS[channel][0] - 1e-12
      && value <= SURFACE_LIMITS[channel][1] + 1e-12));
}

finish("brain-servo.test");
