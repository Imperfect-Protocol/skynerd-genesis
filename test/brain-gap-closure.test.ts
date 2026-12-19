/**
 * Gap-closure tests: fail-closed config loader, contract polish
 * (schema/config versions, stale/input validation), active-feature cap,
 * data fixtures, and the missing randomized property suite (§11.2).
 */
import { readFileSync } from "node:fs";
import { check, section, finish } from "./harness.js";
import { loadBrainConfig, ConfigError }
  from "../src/brain/config/loader.js";
import { AircraftProfile, DEFAULT_PROFILE }
  from "../src/brain/config/profile.js";
import { ActiveFeatureSet }
  from "../src/brain/mapping/active-feature-set.js";
import {
  SensorFrame, UNITS, FRAMES, type ChannelReading,
} from "../src/brain/adapters/sensor-frame.js";
import { SimulatorPlant } from "../src/brain/adapters/simulator-adapter.js";
import { BrainFlight } from "../src/brain/adapters/brain-flight.js";
import { EpisodeReplay } from "../src/brain/adapters/recorder.js";
import { FlightTensor } from "../src/brain/tensors/flight.js";
import { LocationTensor } from "../src/brain/tensors/location.js";
import { EnergyTensor } from "../src/brain/tensors/energy.js";
import { ControlsTensor } from "../src/brain/tensors/controls.js";
import { ManeuverTensor } from "../src/brain/tensors/maneuver.js";
import { IntuitionTensor, type IntuitionObservation }
  from "../src/brain/tensors/intuition.js";
import {
  MissionTensor, validateMissionRequest,
} from "../src/brain/tensors/mission.js";
import { ActionArbiter }
  from "../src/brain/arbitration/action-arbiter.js";
import { ServoTensor } from "../src/brain/tensors/servo.js";
import { FrameOrdering, SimTimeError }
  from "../src/brain/core/sim-time.js";
import { encodeSpec, decodeSpec }
  from "../src/brain/core/serialize.js";
import { RewardModulatedHebbian }
  from "../src/brain/learning/reward-modulated-hebbian.js";
import {
  episodeId, frameId, sensorId, axisId, decisionId,
} from "../src/brain/core/ids.js";
import { rngFromSeed } from "../src/brain/core/seeded-rng.js";
import { SURFACE_LIMITS } from "../src/physics/surfaces.js";

const baseValues: Record<string, number> = {
  altitude: 1500, airspeed: 38, vertical_speed: 0, throttle_position: 0.8,
  aoa: 0.05, sideslip: 0, roll_rate: 0, yaw_rate: 0, load_factor: 1,
  pitch: 0, bank: 0, heading: 0, ground_track: 0, turn_coordinator: 0,
  aileron_position: 0, elevator_position: 0.025, rudder_position: 0,
};

function makeFrame(tick: number, values: Record<string, number> = {},
                   invalid: readonly string[] = []): SensorFrame {
  const readings = new Map<string, ChannelReading>();
  for (const [name, value] of Object.entries({ ...baseValues, ...values })) {
    readings.set(name, { value, valid: !invalid.includes(name),
      unit: UNITS.metres, frame: FRAMES.world, confidence: 1.0,
      source: sensorId("test") });
  }
  return new SensorFrame(episodeId("gap"), frameId(`f-${tick}`), tick, 0.02,
    readings);
}

section("fail-closed brain config loader");
{
  const raw = JSON.parse(readFileSync(
    "config/learning/brain-default.json", "utf8")) as
    Record<string, unknown>;
  const config = loadBrainConfig(raw);
  check("default config loads with learning off and no hardware I/O",
    config.brain.learningMode === "off" && !config.brain.allowHardwareIo
    && config.safety.arbiterTrainable === false
    && config.hash.length === 16);
  const again = loadBrainConfig(raw);
  check("config hash stable for identical config",
    again.hash === config.hash);

  const profileJson = JSON.parse(readFileSync(
    "config/aircraft_profiles/battle-c172-synthetic-v1.json", "utf8"));
  const profile = new AircraftProfile(profileJson);
  check("aircraft profile JSON loads with expected envelope",
    profile.version === "battle-c172-synthetic-v1"
    && Math.abs(profile.envelope.maxBankRad
      - DEFAULT_PROFILE.envelope.maxBankRad) < 1e-12);

  const reject = (label: string, mutate: (copy: Record<string, any>) => void):
    void => {
    const copy = JSON.parse(JSON.stringify(raw));
    mutate(copy);
    let threw = false;
    try {
      loadBrainConfig(copy);
    } catch (error) {
      threw = error instanceof ConfigError;
    }
    check(`rejected: ${label}`, threw);
  };
  reject("allow_hardware_io true", (c) => {
    c.brain.allow_hardware_io = true;
  });
  reject("arbiter_trainable true", (c) => {
    c.safety.arbiter_trainable = true;
  });
  reject("learning_mode shadow without learning.enabled", (c) => {
    c.brain.learning_mode = "shadow";
  });
  reject("learning_mode shadow with placeholder learning rate", (c) => {
    c.brain.learning_mode = "shadow";
    c.learning.enabled = true;
    c.learning.hebbian.learning_rate = "configured_from_experiments";
  });
  reject("learning_mode shadow missing eligibility tau", (c) => {
    c.brain.learning_mode = "shadow";
    c.learning.enabled = true;
    delete c.learning.eligibility.short_tau_sim_seconds;
  });
  reject("anti_hebbian enabled without declared groups", (c) => {
    c.learning.anti_hebbian.enabled = true;
    c.learning.anti_hebbian.groups = [];
  });
  reject("unknown_state_policy not abstain_or_fallback", (c) => {
    c.safety.unknown_state_policy = "guess";
  });

  const shadow = JSON.parse(JSON.stringify(raw));
  shadow.brain.learning_mode = "shadow";
  shadow.learning.enabled = true;
  const shadowConfig = loadBrainConfig(shadow);
  check("valid shadow config with explicit values loads",
    shadowConfig.brain.learningMode === "shadow"
    && shadowConfig.learning.hebbian.learningRate === 0.1
    && shadowConfig.learning.eligibility.longTauS === 2.0);
}

section("contract polish: schema version, config version, freshness, inputs");
{
  const plant = new SimulatorPlant({ episodeId: episodeId("gap-sf"),
    seed: 2 });
  const frame = plant.step([0, 0.02485, 0, 0.8]).frame;
  const json = frame.toJSON() as Record<string, unknown>;
  check("SensorFrame JSON carries schemaVersion",
    json.schemaVersion === "sensor-frame/1");
  const restored = SensorFrame.fromJSON(
    json as Parameters<typeof SensorFrame.fromJSON>[0]);
  check("SensorFrame round-trips with schema version",
    restored.schemaVersion === "sensor-frame/1");
  let threw = false;
  try {
    SensorFrame.fromJSON({ ...(json as object),
      schemaVersion: "sensor-frame/99" } as
      Parameters<typeof SensorFrame.fromJSON>[0]);
  } catch {
    threw = true;
  }
  check("unsupported SensorFrame schema version rejected", threw);

  const flight = new FlightTensor(DEFAULT_PROFILE);
  check("TensorSpec carries profile config version",
    flight.spec.configVersion === DEFAULT_PROFILE.version);
  const decoded = decodeSpec(encodeSpec(flight.spec));
  check("config version survives spec serialization",
    decoded.configVersion === DEFAULT_PROFILE.version);
  const available = new Set(["SensorFrame.pitch", "SensorFrame.bank"]);
  const missing = flight.spec.missingInputs(available);
  check("declared runtime inputs validated against available set",
    missing.length === flight.spec.inputAxes.length - 2
    && missing.every((ref) => !available.has(ref.id)));

  let stale = false;
  try {
    FrameOrdering.assertFresh(0, 100, 0.5, 0.02);
  } catch (error) {
    stale = error instanceof SimTimeError;
  }
  check("stale frame fails closed via assertFresh", stale);
  FrameOrdering.assertFresh(90, 100, 0.5, 0.02);
  check("fresh frame accepted; frame.isStaleAt agrees",
    !frame.isStaleAt(frame.tick + 1, 0.5)
    && frame.isStaleAt(frame.tick + 100, 0.5));
}

section("active-feature selection caps and logs truncation");
{
  const set = new ActiveFeatureSet({ maxActive: 2, threshold: 0.2 });
  const selection = set.select([
    { key: "b", score: 0.9 }, { key: "a", score: 0.9 },
    { key: "c", score: 0.5 }, { key: "d", score: 0.1 },
  ]);
  check("top-K with deterministic key tie-break and threshold",
    selection.active.length === 2
    && selection.active[0].key === "a"
    && selection.active[1].key === "b"
    && selection.truncated === 1
    && selection.droppedKeys[0] === "c");
  check("truncation bookkeeping recorded",
    set.truncationLog.events === 1 && set.truncationLog.dropped === 1);

  const flight = new BrainFlight({
    episodeId: episodeId("gap-cap"), seed: 3, ticks: 40,
    learningMode: "shadow", maxActiveFeatures: 1,
    contextAssociations: true });
  flight.run();
  check("BrainFlight logs active-feature truncation",
    flight.recorder.toJSONL().includes("active-feature-truncation"));
}

section("data fixtures: mission requests and hazard catalogue");
{
  const requests = JSON.parse(readFileSync(
    "data/fixtures/mission-requests.json", "utf8")) as Array<{
      name: string; nowTick: number; request: unknown;
      expect: { valid: boolean; reason?: string };
    }>;
  let allOk = true;
  for (const fixture of requests) {
    const result = validateMissionRequest(fixture.request, fixture.nowTick,
      DEFAULT_PROFILE);
    if (result.ok !== fixture.expect.valid) {
      allOk = false;
    }
    if (!result.ok && result.reason !== fixture.expect.reason) {
      allOk = false;
    }
  }
  check(`all ${requests.length} mission-request fixtures behave as labelled`,
    allOk);

  const hazards = JSON.parse(readFileSync("data/fixtures/hazards.json",
    "utf8")) as Array<{
      name: string; sensor: Record<string, number>; repeatTicks?: number;
      altitudeSlopePerTick?: number; actuatorHealth?: { fault: boolean };
      emptySensors?: boolean;
      expect: { hazard: string; profile: string | null };
    }>;
  const location = new LocationTensor(DEFAULT_PROFILE);
  const flight = new FlightTensor(DEFAULT_PROFILE);
  const energy = new EnergyTensor(DEFAULT_PROFILE);
  const controls = new ControlsTensor(DEFAULT_PROFILE);
  const maneuver = new ManeuverTensor(DEFAULT_PROFILE);
  const intuition = new IntuitionTensor(DEFAULT_PROFILE);
  let hazardOk = true;
  for (const fixture of hazards) {
    const repeat = fixture.repeatTicks ?? 1;
    let lastObservation: IntuitionObservation | null = null;
    for (let tick = 0; tick < repeat; tick++) {
      const values: Record<string, number> = { ...fixture.sensor };
      if (fixture.altitudeSlopePerTick !== undefined) {
        values.altitude = (fixture.sensor.altitude ?? 1500)
          + fixture.altitudeSlopePerTick * tick;
      }
      const frame = fixture.emptySensors === true
        ? new SensorFrame(episodeId("gap-h"), frameId(`h-${tick}`), tick,
          0.02, new Map())
        : makeFrame(tick, values);
      const obs: IntuitionObservation = {
        tick,
        location: location.observe(frame, frameId(`h-${tick}`)),
        flight: flight.observe(frame, frameId(`h-${tick}`)),
        energy: energy.observe(frame, frameId(`h-${tick}`)),
        controls: controls.observe(frame, frameId(`h-${tick}`)),
        maneuver: maneuver.observe(frame, frameId(`h-${tick}`)),
        actuatorHealth: fixture.actuatorHealth,
      };
      lastObservation = obs;
    }
    const proposal = intuition.propose(lastObservation!,
      frameId(`h-${fixture.name}`));
    if (proposal.hazardClass !== fixture.expect.hazard
        || proposal.recoveryProfile !== fixture.expect.profile) {
      hazardOk = false;
      console.log(`  fixture mismatch ${fixture.name}: got `
        + `${proposal.hazardClass}/${proposal.recoveryProfile}, expected `
        + `${fixture.expect.hazard}/${fixture.expect.profile}`);
    }
  }
  check(`all ${hazards.length} hazard fixtures produce labelled proposals`,
    hazardOk);
}

section("property suite (§11.2)");
{
  const rng = rngFromSeed(987654321);
  const location = new LocationTensor(DEFAULT_PROFILE);
  const flight = new FlightTensor(DEFAULT_PROFILE);
  const energy = new EnergyTensor(DEFAULT_PROFILE);
  const controls = new ControlsTensor(DEFAULT_PROFILE);
  const maneuver = new ManeuverTensor(DEFAULT_PROFILE);
  let finite = true;
  let cardinality = true;
  let confidenceInRange = true;
  for (let i = 0; i < 60; i++) {
    const frame = makeFrame(i, {
      altitude: rng.uniform() * 4000,
      airspeed: 5 + rng.uniform() * 85,
      vertical_speed: (rng.uniform() - 0.5) * 30,
      pitch: (rng.uniform() - 0.5) * 1.2,
      bank: (rng.uniform() - 0.5) * 3.0,
      heading: (rng.uniform() - 0.5) * 12,
      turn_coordinator: rng.uniform() * 2 - 1,
      aoa: rng.uniform() * 0.6,
      sideslip: (rng.uniform() - 0.5) * 0.6,
      roll_rate: (rng.uniform() - 0.5) * 4,
      yaw_rate: (rng.uniform() - 0.5) * 4,
      load_factor: rng.uniform() * 4,
      throttle_position: rng.uniform(),
    });
    const outputs = [
      location.observe(frame, frameId(`p-${i}`)),
      flight.observe(frame, frameId(`p-${i}`)),
      energy.observe(frame, frameId(`p-${i}`)),
      controls.observe(frame, frameId(`p-${i}`)),
      maneuver.observe(frame, frameId(`p-${i}`)),
    ];
    for (const out of outputs) {
      for (const axisSpec of out.spec.outputAxes) {
        const activation = out.activation(axisSpec.id);
        if (activation.values.length !== axisSpec.cardinality) {
          cardinality = false;
        }
        if (activation.confidence < 0 || activation.confidence > 1
            || !Number.isFinite(activation.confidence)) {
          confidenceInRange = false;
        }
        for (const value of activation.values) {
          if (!Number.isFinite(value)) {
            finite = false;
          }
        }
      }
    }
  }
  check("no non-finite tensor output on 60 randomized frames", finite);
  check("no output cardinality mismatch", cardinality);
  check("confidence always in [0,1]", confidenceInRange);

  // Invalidating sensors cannot increase confidence.
  let confidenceMonotone = true;
  const validFrame = makeFrame(0, {
    pitch: 0.2, bank: 0.4, heading: 0.7, turn_coordinator: 0.3,
    vertical_speed: 2, airspeed: 42 });
  const baseOut = flight.observe(validFrame, frameId("c0"));
  const baseConfidence = baseOut.activation(axisId("Confidence")).dominant;
  for (const channel of ["pitch", "bank", "heading", "turn_coordinator",
    "vertical_speed", "airspeed"]) {
    const degraded = makeFrame(1, {
      pitch: 0.2, bank: 0.4, heading: 0.7, turn_coordinator: 0.3,
      vertical_speed: 2, airspeed: 42 }, [channel]);
    const out = flight.observe(degraded, frameId("c1"));
    if (out.activation(axisId("Confidence")).dominant > baseConfidence) {
      confidenceMonotone = false;
    }
  }
  check("invalid/stale sensor cannot increase confidence",
    confidenceMonotone);

  // No unsafe reference reaches Servo output; bounds and rate limits hold.
  const arbiter = new ActionArbiter(DEFAULT_PROFILE);
  const servo = new ServoTensor(DEFAULT_PROFILE);
  const missionTensor = new MissionTensor(DEFAULT_PROFILE);
  const intuitionTensor = new IntuitionTensor(DEFAULT_PROFILE);
  const rng2 = rngFromSeed(13579);
  let safe = true;
  let prev = new Float64Array([0, 0.02485, 0, 0.8]);
  for (let i = 0; i < 60; i++) {
    const tick = 100 + i * 10;
    const frame = makeFrame(tick, { aoa: rng2.uniform() * 0.45 });
    const loc = location.observe(frame, frameId(`q-${tick}`));
    const flt = flight.observe(frame, frameId(`q-${tick}`));
    const en = energy.observe(frame, frameId(`q-${tick}`));
    const ctrl = controls.observe(frame, frameId(`q-${tick}`));
    const man = maneuver.observe(frame, frameId(`q-${tick}`));
    const request = {
      requestId: `req-${i}`, intent: "navigate" as const,
      target: { waypointId: "wp", coordinateFrame: "world" as const },
      targetAltitude: { value: 1500 + (rng2.uniform() - 0.5) * 4000,
        unit: "m" as const, datum: "msl" as const },
      targetSpeed: { value: 10 + rng2.uniform() * 90, unit: "m/s" as const,
        speedType: "ias" as const },
      routeConstraints: [], allowedModes: ["navigate"],
      priority: "normal" as const, validFrom: 0, expiresAt: 1_000_000,
      issuer: "operator", operatorApproval: "approved" as const,
    };
    const mission = missionTensor.propose(request, tick, loc, flt,
      { currentAltitudeM: 1500 });
    const intuitionProposal = intuitionTensor.propose({
      tick, location: loc, flight: flt, energy: en, controls: ctrl,
      maneuver: man }, frameId(`q-${tick}`));
    const decision = arbiter.decide({
      simTick: tick, mission, intuition: intuitionProposal,
      safety: {
        sensorsValid: rng2.uniform() > 0.1,
        sensorConfidenceClass: Math.floor(rng2.uniform() * 4),
        sensorsDisagree: rng2.uniform() < 0.1,
        criticalInputStale: rng2.uniform() < 0.1,
        actuatorFault: rng2.uniform() < 0.05,
        actuatorSaturated: rng2.uniform() < 0.05,
      },
    });
    if (decision.desiredAltitudeDeltaM !== null
        && Math.abs(decision.desiredAltitudeDeltaM)
           > DEFAULT_PROFILE.arbiter.maxAltitudeDeltaM) {
      safe = false;
    }
    const servoOut = servo.step({
      tick, reference: decision, flight: flt, energy: en,
    }, frameId(`q-${tick}`), 0.2);
    for (let channel = 0; channel < 4; channel++) {
      const [low, high] = SURFACE_LIMITS[channel];
      if (servoOut.leverTargets[channel] < low - 1e-12
          || servoOut.leverTargets[channel] > high + 1e-12) {
        safe = false;
      }
      const maxStep = channel === 3
        ? DEFAULT_PROFILE.servo.maxThrottleRatePerS * 0.2
        : DEFAULT_PROFILE.servo.maxSurfaceRateRadS * 0.2;
      if (Math.abs(servoOut.leverTargets[channel] - prev[channel])
          > maxStep + 1e-9) {
        safe = false;
      }
    }
    prev = servoOut.leverTargets;
  }
  check("no unsafe reference reaches Servo output (bounds + rate limits)",
    safe);

  // Weights bounded; learning off never mutates; hard safety unaffected.
  const hebbianConfig = {
    learningRate: 0.2,
    eligibility: { shortTauS: 0.5, longTauS: 2.0 },
    bounds: { minWeight: -5.0, maxWeight: 5.0, initialWeight: 0.0 },
    dt: 0.02, tauSelect: "short" as const,
  };
  const off = new RewardModulatedHebbian(hebbianConfig, "off");
  const bounded = new RewardModulatedHebbian(hebbianConfig,
    "sim_experiment");
  const rng3 = rngFromSeed(24680);
  for (let i = 0; i < 100; i++) {
    const source = `s.${Math.floor(rng3.uniform() * 5)}`;
    const target = `t.${Math.floor(rng3.uniform() * 5)}`;
    off.coactivate(source, target, i, rng3.uniform());
    off.applyModulator(rng3.uniform() * 2 - 1, i);
    bounded.coactivate(source, target, i, rng3.uniform());
    bounded.applyModulator(rng3.uniform() * 2 - 1, i);
  }
  check("learning off cannot mutate any weight",
    off.store.keys().length === 0 && off.updates.length === 0);
  check("weights remain inside configured bounds",
    bounded.store.keys().every((key) => {
      const weight = bounded.store.get(key);
      return weight >= -5.0 && weight <= 5.0 && Number.isFinite(weight);
    }));

  const arbiterInput = {
    simTick: 10,
    mission: {
      proposalId: "p@10", requestId: "r", simTick: 10, valid: true,
      mode: "navigate" as const, desiredTrackRad: 0,
      desiredAltitudeDeltaM: 100, desiredSpeedRegime: 3,
      routePhase: "enroute" as const, priority: "normal" as const,
      confidenceClass: 3, frame: null as never,
    },
    intuition: {
      proposalId: "i@10", simTick: 10, valid: true,
      hazardClass: "nominal" as const, severity: "none" as const,
      recoveryProfile: null, urgency: "monitor" as const,
      confidenceClass: 3, authorityRequest: "none" as const,
      reason: "nominal", frame: null as never,
    },
    safety: {
      sensorsValid: true, sensorConfidenceClass: 3, sensorsDisagree: false,
      criticalInputStale: false, actuatorFault: false,
      actuatorSaturated: false,
    },
  };
  const before = JSON.stringify(arbiter.decide(arbiterInput));
  for (const key of bounded.store.keys()) {
    bounded.store.set(key, 5.0);
  }
  check("hard safety logic unchanged by weight updates",
    JSON.stringify(arbiter.decide(arbiterInput)) === before);
  check("identical inputs yield identical arbitration",
    JSON.stringify(arbiter.decide(arbiterInput))
    === JSON.stringify(arbiter.decide(arbiterInput)));

  // Shadow mode cannot modify control outputs.
  const offRun = new BrainFlight({
    episodeId: episodeId("prop-replay"), seed: 21, ticks: 120,
    learningMode: "off" }).run();
  const shadowRun = new BrainFlight({
    episodeId: episodeId("prop-replay"), seed: 21, ticks: 120,
    learningMode: "shadow" }).run();
  const offReplay = new EpisodeReplay(offRun.recorder.toJSONL());
  const shadowReplay = new EpisodeReplay(shadowRun.recorder.toJSONL());
  let identical = offReplay.frames.length === shadowReplay.frames.length;
  for (let i = 0; i < offReplay.frames.length && identical; i++) {
    if (JSON.stringify(offReplay.frames[i].toJSON())
        !== JSON.stringify(shadowReplay.frames[i].toJSON())) {
      identical = false;
    }
  }
  check("shadow mode cannot modify control outputs",
    identical && JSON.stringify(offRun.servos.map((s) => [...s.leverTargets]))
    === JSON.stringify(shadowRun.servos.map((s) => [...s.leverTargets])));
  void decisionId;
}

finish("brain-gap-closure.test");
