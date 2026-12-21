/** Unified fuzzy tensor network: ReLU classifications, one combined CSV,
 *  mission/waypoint/execution/intuition dimensions, anomaly expectation. */
import { check, section, finish } from "./harness.js";
import { readFileSync } from "node:fs";
import { DEFAULT_PROFILE } from "../src/brain/config/profile.js";
import {
  CONTROL_FUZZY_CENTRES,
  FuzzyControlsTensor, FuzzyEnergyTensor, FuzzyFlightTensor,
  FuzzyLocationTensor, relu, reluFuzzy, reluFuzzyCyclic,
} from "../src/brain/tensors/fuzzy.js";
import {
  FuzzyFeatureBuilder, UnifiedTensorNetwork, parseUnifiedNetworkCsv,
} from "../src/brain/learning/unified-network.js";
import {
  UNIFIED_NETWORK_FILE, getUnifiedNetwork,
} from "../src/app/weights-store.js";
import { makeLessonPatternBrain } from "../src/app/takeoff-pattern-brain.js";
import { UnifiedMissionBrain } from "../src/app/unified-brain.js";
import { SensorFrame } from "../src/brain/adapters/sensor-frame.js";
import { episodeId, frameId } from "../src/brain/core/ids.js";
import { FlightSchool, elementIdOf } from "../src/learning/school.js";
import { DRONE_ATTACK_MISSION } from "../src/learning/mission.js";
import { FlightInstruments } from "../src/learning/instruments.js";
import { TRIM_SPEED } from "../src/learning/flight.js";

function frameWith(readings: Record<string, number>): SensorFrame {
  const map = new Map();
  for (const [name, value] of Object.entries(readings)) {
    map.set(name, { value, valid: true, unit: "", frame: "world",
      confidence: 1, source: "test" });
  }
  return new SensorFrame(episodeId("unified-test"), frameId("unified-frame"),
    0, 0.01, map, undefined);
}

section("ReLU fuzzy input tensors");
{
  check("ReLU ramp is zero for negative and identity for positive",
    relu(-1) === 0 && relu(0) === 0 && relu(2.5) === 2.5);
  const speed = reluFuzzy(70 / 2.23694,
    DEFAULT_PROFILE.fuzzySpeedCentresMps);
  check("a reading between two classes splits across adjacent ReLU classes",
    speed.reduce((sum, value) => sum + value, 0) === 1
    && speed.filter((value) => value > 0).length === 2);
  const heading = reluFuzzyCyclic(-Math.PI * 2 + 0.01, 24);
  check("cyclic ReLU classification wraps around 360 degrees",
    heading.reduce((sum, value) => sum + value, 0) === 1
    && heading.filter((value) => value > 0).length === 2);

  const flight = new FuzzyFlightTensor(DEFAULT_PROFILE).encode(frameWith({
    airspeed: 35, vertical_speed: 2, heading: 0.2, pitch: 0.1,
    bank: -0.2, turn_coordinator: 0.1,
  }));
  check("FlightTensor exposes ASI/VSI/HEAD/PITCH/BANK/TURNCOORDINATOR classes",
    Object.keys(flight.channels).join("|")
      === "flight.asi|flight.vsi|flight.head|flight.pitch|flight.bank|flight.turn"
    && flight.vector.every((value) => Number.isFinite(value)));

  const location = new FuzzyLocationTensor(DEFAULT_PROFILE).encode(frameWith({
    altitude: 1500 / 3.28084, heading: Math.PI,
  }));
  const alt = location.channels["location.alt"];
  const at1000 = DEFAULT_PROFILE.fuzzyAltitudeCentresFt.indexOf(1000);
  const at2000 = DEFAULT_PROFILE.fuzzyAltitudeCentresFt.indexOf(2000);
  check("LocationTensor puts 1500 ft 50/50 between 1000 and 2000 ft",
    Math.abs((alt[at1000] ?? 0) - 0.5) < 1e-9
    && Math.abs((alt[at2000] ?? 0) - 0.5) < 1e-9
    && DEFAULT_PROFILE.fuzzyAltitudeCentresFt.includes(1000)
    && DEFAULT_PROFILE.fuzzyAltitudeCentresFt.includes(2000));

  const loadedSnapshot = getUnifiedNetwork();
  const energyWeights = loadedSnapshot === null ? null : {
    inputSize: loadedSnapshot.energyInputSize,
    outputCount: loadedSnapshot.energyOutputCount,
    weights: loadedSnapshot.energyWeights,
    biases: loadedSnapshot.energyBiases,
  };
  check("unified CSV contains trained EnergyTensor weights",
    loadedSnapshot !== null && loadedSnapshot.energyOutputCount === 5
    && loadedSnapshot.energyWeights.length === 5
    && loadedSnapshot.energyWeights.every((row) =>
      row.length === loadedSnapshot.energyInputSize
      && row.some((value) => Math.abs(value) > 1e-9)));
  const energyTensor = new FuzzyEnergyTensor(DEFAULT_PROFILE, energyWeights);
  const energy = energyTensor.encode(frameWith({
    airspeed: 20, bank: 0, vertical_speed: 3, turn_coordinator: 0,
  }));
  check("EnergyTensor emits learned CLIMB/DESCEND/STALL/SPIN classes",
    energy.vector.length === 5
    && energy.vector.every((value) => value >= 0 && value <= 1)
    && energy.channels["energy.stall"]![0]! > 0.5
    && energy.channels["energy.climb"]![0]! > 0.15
    && energy.channels["energy.climb"]![0]! < 0.5
    && energy.channels["energy.spin_left"]![0]! <= 0.5
    && energy.channels["energy.spin_right"]![0]! <= 0.5);
  const stallLow = energyTensor.encode(
    frameWith({ airspeed: 20, bank: 0, vertical_speed: 0 }));
  const stallHigh = energyTensor.encode(
    frameWith({ airspeed: 50, bank: 0, vertical_speed: 0 }));
  check("EnergyTensor STALL follows ASI below Vstall",
    stallLow.channels["energy.stall"]![0]! >
      stallHigh.channels["energy.stall"]![0]!);
  const stallBanked = energyTensor.encode(
    frameWith({ airspeed: 30, bank: 1.05, vertical_speed: 0 }));
  const stallLevel = energyTensor.encode(
    frameWith({ airspeed: 30, bank: 0, vertical_speed: 0 }));
  check("EnergyTensor STALL rises with bank because Vstall(bank) rises",
    stallBanked.channels["energy.stall"]![0]! >
      stallLevel.channels["energy.stall"]![0]!);
  const stallNoAoa = energyTensor.encode(
    frameWith({ airspeed: 30, bank: 0, vertical_speed: 0 }));
  const stallWithAoa = energyTensor.encode(
    frameWith({ aoa: 0.40, airspeed: 30, bank: 0, vertical_speed: 0 }));
  check("EnergyTensor STALL does not depend on AoA",
    stallNoAoa.channels["energy.stall"]![0]!
      === stallWithAoa.channels["energy.stall"]![0]!);
  const climbLow = energyTensor.encode(
    frameWith({ airspeed: 50, bank: 0, vertical_speed: 2 }));
  const climbHigh = energyTensor.encode(
    frameWith({ airspeed: 50, bank: 0, vertical_speed: 8 }));
  const descendLow = energyTensor.encode(
    frameWith({ airspeed: 50, bank: 0, vertical_speed: -2 }));
  const descendHigh = energyTensor.encode(
    frameWith({ airspeed: 50, bank: 0, vertical_speed: -8 }));
  const level = energyTensor.encode(
    frameWith({ airspeed: 50, bank: 0, vertical_speed: 0 }));
  check("EnergyTensor CLIMB/DESCEND scale with VSI toward C172 full-scale",
    climbHigh.channels["energy.climb"]![0]! >
      climbLow.channels["energy.climb"]![0]!
    && climbLow.channels["energy.climb"]![0]! > 0.05
    && climbHigh.channels["energy.descend"]![0]! < 0.05
    && descendHigh.channels["energy.descend"]![0]! >
      descendLow.channels["energy.descend"]![0]!
    && descendLow.channels["energy.descend"]![0]! > 0.05
    && descendHigh.channels["energy.climb"]![0]! < 0.05
    && level.channels["energy.climb"]![0]! < 0.05
    && level.channels["energy.descend"]![0]! < 0.05);
  const spinLeft = energyTensor.encode(frameWith({
    airspeed: 20, bank: 0, vertical_speed: 0,
    turn_coordinator: -0.8, sideslip: -0.15,
  }));
  const spinLeftSoft = energyTensor.encode(frameWith({
    airspeed: 20, bank: 0, vertical_speed: 0,
    turn_coordinator: -0.4, sideslip: -0.15,
  }));
  const spinRight = energyTensor.encode(frameWith({
    airspeed: 20, bank: 0, vertical_speed: 0,
    turn_coordinator: 0.8, sideslip: 0.15,
  }));
  check("EnergyTensor SPINLEFT/SPINRIGHT scale with TURNCOORD",
    spinLeft.channels["energy.spin_left"]![0]! > 0.5
    && spinLeft.channels["energy.spin_right"]![0]! <= 0.05
    && spinLeftSoft.channels["energy.spin_left"]![0]! > 0.1
    && spinLeftSoft.channels["energy.spin_left"]![0]!
      < spinLeft.channels["energy.spin_left"]![0]!
    && spinRight.channels["energy.spin_right"]![0]! > 0.5
    && spinRight.channels["energy.spin_left"]![0]! <= 0.05);

  const controls = new FuzzyControlsTensor(DEFAULT_PROFILE).encode(frameWith({
    aileron_position: -0.2, elevator_position: 0.05,
    rudder_position: 0.1, throttle_position: 0.6,
  }));
  check("ControlsTensor emits fuzzy STEER X/Y/RUDDER/THROTTLE classes",
    Object.keys(controls.channels).join("|")
      === "controls.steer_x|controls.steer_y|controls.rudder|controls.throttle"
    && controls.channels["controls.throttle"]!.length
      === DEFAULT_PROFILE.fuzzyThrottleCentres.length);

  const builder = new FuzzyFeatureBuilder(DEFAULT_PROFILE);
  check("feature builder exposes current, temporal delta and goal delta classes",
    builder.featureCount === builder.currentSize + builder.internalDeltaSize
      + builder.goalDeltaSize + builder.contextSize
    && builder.featureCount > 400);
}

section("one combined unified network CSV and weight dimensions");
{
  const raw = readFileSync(`weights/${UNIFIED_NETWORK_FILE}`, "utf8");
  check("all tensor weights live in one combined CSV",
    raw.includes("section,mission,phase,element,output,index,value")
    && raw.includes("execution_weight")
    && raw.includes("waypoint_element")
    && raw.includes("waypoint_anomaly")
    && raw.includes("intuition_weight")
    && raw.includes("energy_weight")
    && raw.includes("energy_bias")
    && raw.includes("mission,"));
  const parsed = parseUnifiedNetworkCsv(raw);
  const snapshot = getUnifiedNetwork();
  check("weights store preloads the unified network",
    snapshot !== null && snapshot.missionNames.join("|")
      === parsed.missionNames.join("|")
    && snapshot.elementNames.length === 21);
  const network = UnifiedTensorNetwork.fromSnapshot(snapshot!);
  check("mission one-hot selects the mission row",
    network.missionWeights(0)[0] === 1
    && network.missionWeights(0)[1] === 0
    && network.missionWeights(3)[3] === 1);
  const spinLeft = network.missionIndex("spin_recovery_left");
  const level = network.missionIndex("level_cruise");
  const stall = network.missionIndex("stall_recovery");
  const spinEntryPhase = schoolPhaseIndex("spin_recovery_left", "spin");
  const stallEntryPhase = schoolPhaseIndex("stall_recovery",
    "stall entry");
  const levelPhase = 0;
  check("only spin/stall entry waypoints expect an anomaly",
    network.waypoint(spinLeft, spinEntryPhase).expectedAnomaly === 1
    && network.waypoint(stall, stallEntryPhase).expectedAnomaly === 1
    && network.waypoint(level, levelPhase).expectedAnomaly === 0
    && network.waypoint(level, 0).elementWeights.some((w) => w === 1));
  check("waypoint emergency weights select recovery elements",
    network.waypoint(spinLeft, spinEntryPhase).emergencyWeights
      .some((weight) => weight > 0)
    && network.waypoint(spinLeft, spinEntryPhase).emergencyWeights
      .reduce((sum, weight) => sum + weight, 0) > 0.999);

  const droneAttack = network.missionIndex(DRONE_ATTACK_MISSION);
  check("Drone Attack is a trained mission with its waypoint chain",
    droneAttack >= 0
    && network.waypoint(droneAttack, 0).elementWeights[elementIdOf("roll")] === 1
    && network.waypoint(droneAttack, 22).elementWeights[elementIdOf("spin")] === 1
    && network.waypoint(droneAttack, 22).expectedAnomaly === 1);

  const takeoffBrain = makeLessonPatternBrain("takeoff");
  check("every lesson uses the same unified mission brain structure",
    takeoffBrain instanceof UnifiedMissionBrain
    && makeLessonPatternBrain("spin_recovery_left") instanceof UnifiedMissionBrain
    && makeLessonPatternBrain("comprehensive") instanceof UnifiedMissionBrain
    && makeLessonPatternBrain(DRONE_ATTACK_MISSION) instanceof UnifiedMissionBrain);

  const builder = new FuzzyFeatureBuilder(DEFAULT_PROFILE);
  const frame = frameWith({
    airspeed: 35, vertical_speed: 0, heading: 0, pitch: 0.05,
    bank: 0, turn_coordinator: 0, altitude: 3000 / 3.28084,
    aileron_position: 0, elevator_position: 0.025,
    rudder_position: 0, throttle_position: 0.8, aoa: 0.11,
  });
  const pattern = {
    bankError: 0, pitchError: 0, speedError: 0, vsError: 0,
    headingError: null, turnRemaining: null, pitchIntegral: 0,
    turned: 0, turnDirection: 1, rateP: 0, rateQ: 0, rateR: 0,
    alpha: 0.11, hasBankTarget: true, hasPitchTarget: true,
    hasSpeedTarget: true, hasVsTarget: true, hasHeadingTarget: false,
    captureDone: false, throttleBase: 0.8,
  };
  const features = builder.encode(frame, pattern);
  const wp = network.waypoint(level, 0);
  const urgency = network.intuition(level, builder.intuitionBase(features),
    wp.elementWeights, wp.expectedAnomaly);
  check("Intuition gate sends zero for nominal expected-anomaly-off state",
    urgency === 0);
  const rawControls = network.execution(level, features,
    wp.elementWeights);
  check("ExecutionTensor returns four finite control demands",
    rawControls.length === 4
    && [...rawControls].every((value) => Number.isFinite(value)));
}

function schoolPhaseIndex(lessonName: string, phaseName: string): number {
  const school = new FlightSchool(new FlightInstruments(TRIM_SPEED));
  return school.lessons.get(lessonName)!.phases
    .findIndex((phase) => phase.name === phaseName);
}

finish("brain-unified-network.test");
