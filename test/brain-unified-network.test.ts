/** Unified fuzzy tensor network: ReLU classifications, one combined CSV,
 *  mission/skills/execution/intuition dimensions, anomaly expectation. */
import { check, section, finish } from "./harness.js";
import { readFileSync } from "node:fs";
import { DEFAULT_PROFILE } from "../src/brain/config/profile.js";
import {
  CONTROL_FUZZY_CENTRES,
  FuzzyControlsTensor, FuzzyInteroceptiveTensor, FuzzyInertialTensor,
  FuzzyNavigationTensor, relu, reluFuzzy, reluFuzzyCyclic,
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

  const inertial = new FuzzyInertialTensor(DEFAULT_PROFILE).encode(frameWith({
    airspeed: 35, vertical_speed: 2, heading: 0.2, pitch: 0.1,
    bank: -0.2, turn_coordinator: 0.1,
  }));
  check("InertialTensor exposes ASI/VSI/PITCH/BANK/TURNCOORDINATOR classes",
    Object.keys(inertial.channels).join("|")
      === "inertial.asi|inertial.vsi|inertial.pitch|inertial.bank|inertial.turn"
    && inertial.vector.every((value) => Number.isFinite(value)));

  const location = new FuzzyNavigationTensor(DEFAULT_PROFILE).encode(frameWith({
    altitude: 1500 / 3.28084, heading: Math.PI,
  }));
  const alt = location.channels["navigation.alt"];
  const at1000 = DEFAULT_PROFILE.fuzzyAltitudeCentresFt.indexOf(1000);
  const at2000 = DEFAULT_PROFILE.fuzzyAltitudeCentresFt.indexOf(2000);
  check("NavigationTensor puts 1500 ft 50/50 between 1000 and 2000 ft",
    Math.abs((alt[at1000] ?? 0) - 0.5) < 1e-9
    && Math.abs((alt[at2000] ?? 0) - 0.5) < 1e-9
    && DEFAULT_PROFILE.fuzzyAltitudeCentresFt.includes(1000)
    && DEFAULT_PROFILE.fuzzyAltitudeCentresFt.includes(2000));

  const loadedSnapshot = getUnifiedNetwork();
  const interoceptiveWeights = loadedSnapshot === null ? null : {
    inputSize: loadedSnapshot.interoceptiveInputSize,
    outputCount: loadedSnapshot.interoceptiveOutputCount,
    weights: loadedSnapshot.interoceptiveWeights,
    biases: loadedSnapshot.interoceptiveBiases,
  };
  check("unified CSV contains trained InteroceptiveTensor weights",
    loadedSnapshot !== null && loadedSnapshot.interoceptiveOutputCount === 5
    && loadedSnapshot.interoceptiveWeights.length === 5
    && loadedSnapshot.interoceptiveWeights.every((row) =>
      row.length === loadedSnapshot.interoceptiveInputSize
      && row.some((value) => Math.abs(value) > 1e-9)));
  const energyTensor = new FuzzyInteroceptiveTensor(DEFAULT_PROFILE, interoceptiveWeights);
  const energy = energyTensor.encode(frameWith({
    airspeed: 20, bank: 0, vertical_speed: 3, turn_coordinator: 0,
  }));
  check("InteroceptiveTensor emits learned CLIMB/DESCEND/STALL/SPIN classes",
    energy.vector.length === 5
    && energy.vector.every((value) => value >= 0 && value <= 1)
    && energy.channels["interoceptive.stall"]![0]! > 0.5
    && energy.channels["interoceptive.climb"]![0]! > 0.15
    && energy.channels["interoceptive.climb"]![0]! < 0.5
    && energy.channels["interoceptive.spin_left"]![0]! <= 0.5
    && energy.channels["interoceptive.spin_right"]![0]! <= 0.5);
  const stallLow = energyTensor.encode(
    frameWith({ airspeed: 20, bank: 0, vertical_speed: 0 }));
  const stallHigh = energyTensor.encode(
    frameWith({ airspeed: 50, bank: 0, vertical_speed: 0 }));
  check("InteroceptiveTensor STALL follows ASI below Vstall",
    stallLow.channels["interoceptive.stall"]![0]! >
      stallHigh.channels["interoceptive.stall"]![0]!);
  const stallBanked = energyTensor.encode(
    frameWith({ airspeed: 30, bank: 1.05, vertical_speed: 0 }));
  const stallLevel = energyTensor.encode(
    frameWith({ airspeed: 30, bank: 0, vertical_speed: 0 }));
  check("InteroceptiveTensor STALL rises with bank because Vstall(bank) rises",
    stallBanked.channels["interoceptive.stall"]![0]! >
      stallLevel.channels["interoceptive.stall"]![0]!);
  const stallNoAoa = energyTensor.encode(
    frameWith({ airspeed: 30, bank: 0, vertical_speed: 0 }));
  const stallWithAoa = energyTensor.encode(
    frameWith({ aoa: 0.40, airspeed: 30, bank: 0, vertical_speed: 0 }));
  check("InteroceptiveTensor STALL does not depend on AoA",
    stallNoAoa.channels["interoceptive.stall"]![0]!
      === stallWithAoa.channels["interoceptive.stall"]![0]!);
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
  check("InteroceptiveTensor CLIMB/DESCEND scale with VSI toward C172 full-scale",
    climbHigh.channels["interoceptive.climb"]![0]! >
      climbLow.channels["interoceptive.climb"]![0]!
    && climbLow.channels["interoceptive.climb"]![0]! > 0.05
    && climbHigh.channels["interoceptive.descend"]![0]! < 0.05
    && descendHigh.channels["interoceptive.descend"]![0]! >
      descendLow.channels["interoceptive.descend"]![0]!
    && descendLow.channels["interoceptive.descend"]![0]! > 0.05
    && descendHigh.channels["interoceptive.climb"]![0]! < 0.05
    && level.channels["interoceptive.climb"]![0]! < 0.05
    && level.channels["interoceptive.descend"]![0]! < 0.05);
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
  check("InteroceptiveTensor SPINLEFT/SPINRIGHT scale with TURNCOORD",
    spinLeft.channels["interoceptive.spin_left"]![0]! > 0.5
    && spinLeft.channels["interoceptive.spin_right"]![0]! <= 0.05
    && spinLeftSoft.channels["interoceptive.spin_left"]![0]! > 0.1
    && spinLeftSoft.channels["interoceptive.spin_left"]![0]!
      < spinLeft.channels["interoceptive.spin_left"]![0]!
    && spinRight.channels["interoceptive.spin_right"]![0]! > 0.5
    && spinRight.channels["interoceptive.spin_left"]![0]! <= 0.05);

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
    && raw.includes("skills_element")
    && raw.includes("skills_anomaly")
    && raw.includes("intuition_weight")
    && raw.includes("interoceptive_weight")
    && raw.includes("interoceptive_bias")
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
  check("only spin/stall entry skills expect an anomaly",
    network.skills(spinLeft, spinEntryPhase).expectedAnomaly === 1
    && network.skills(stall, stallEntryPhase).expectedAnomaly === 1
    && network.skills(level, levelPhase).expectedAnomaly === 0
    && network.skills(level, 0).elementWeights.some((w) => w === 1));
  check("skills emergency weights select recovery elements",
    network.skills(spinLeft, spinEntryPhase).emergencyWeights
      .some((weight) => weight > 0)
    && network.skills(spinLeft, spinEntryPhase).emergencyWeights
      .reduce((sum, weight) => sum + weight, 0) > 0.999);

  const droneAttack = network.missionIndex(DRONE_ATTACK_MISSION);
  check("Drone Attack is a trained mission with its skills chain",
    droneAttack >= 0
    && network.skills(droneAttack, 0).elementWeights[elementIdOf("roll")] === 1
    && network.skills(droneAttack, 22).elementWeights[elementIdOf("spin")] === 1
    && network.skills(droneAttack, 22).expectedAnomaly === 1);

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
  const wp = network.skills(level, 0);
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
