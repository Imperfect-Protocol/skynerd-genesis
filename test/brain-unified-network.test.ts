/** Unified fuzzy tensor network: ReLU classifications, one combined CSV,
 *  manoeuvre/parameter/skills/executive/intuition dimensions, anomaly expectation. */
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
  ManoeuvreParameterSpace, ManoeuvreTensor,
} from "../src/brain/tensors/manoeuvre.js";
import {
  PlanExecutor, comprehensivePlan, droneAttackPlan, waypointMissionPlan,
  type PlanLeg,
} from "../src/brain/learning/plan-executor.js";
import {
  UNIFIED_NETWORK_FILE, getUnifiedNetwork,
} from "../src/app/weights-store.js";
import { makeLessonPatternBrain } from "../src/app/takeoff-pattern-brain.js";
import { UnifiedManoeuvreBrain } from "../src/app/unified-brain.js";
import { SensorFrame } from "../src/brain/adapters/sensor-frame.js";
import { episodeId, frameId } from "../src/brain/core/ids.js";
import {
  FlightSchool, InstructorTwin, SCHOOL_DT, LEVEL_FLIGHT_SPEED_MPS,
  LEVEL_FLIGHT_TOLERANCES, levelAttitudeRad,
} from "../src/learning/school.js";
import { EmergencyLatch } from "../src/brain/learning/emergency-latch.js";
import { observeAircraft } from "../src/brain/adapters/simulator-adapter.js";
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
    raw.includes("section,manoeuvre,phase,element,output,index,value")
    && raw.includes("executive_weight")
    && raw.includes("skills_element")
    && raw.includes("skills_anomaly")
    && raw.includes("intuition_weight")
    && raw.includes("interoceptive_weight")
    && raw.includes("interoceptive_bias")
    && raw.includes("manoeuvreParameterWidth=")
    && raw.includes("\nmanoeuvre,")
    && !raw.includes("\nmission,"));
  const parsed = parseUnifiedNetworkCsv(raw);
  const snapshot = getUnifiedNetwork();
  check("weights store preloads the unified network without plan missions",
    snapshot !== null && snapshot.manoeuvreNames.join("|")
      === parsed.manoeuvreNames.join("|")
    && snapshot.elementNames.length === 21
    && snapshot.manoeuvreNames.length === 21
    && snapshot.manoeuvreNames.includes("head_to")
    && !snapshot.manoeuvreNames.includes("comprehensive")
    && !snapshot.manoeuvreNames.includes("drone_attack"));
  const parameterSpace = new ManoeuvreParameterSpace(DEFAULT_PROFILE,
    snapshot!.manoeuvreNames);
  check("CSV records ManoeuvreTensor parameter width and executive input size",
    snapshot!.manoeuvreParameterWidth === parameterSpace.width
    && snapshot!.featureCount
      === new FuzzyFeatureBuilder(DEFAULT_PROFILE).featureCount
        + parameterSpace.width);
  const network = UnifiedTensorNetwork.fromSnapshot(snapshot!);
  check("manoeuvre one-hot selects the manoeuvre row",
    network.manoeuvreWeights(0)[0] === 1
    && network.manoeuvreWeights(0)[1] === 0
    && network.manoeuvreWeights(3)[3] === 1);
  const spinLeft = network.manoeuvreIndex("spin_recovery_left");
  const level = network.manoeuvreIndex("level_cruise");
  const stall = network.manoeuvreIndex("stall_recovery");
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

  check("Comprehensive and Drone Attack are deterministic mission plans",
    network.manoeuvreIndex("comprehensive") < 0
    && network.manoeuvreIndex(DRONE_ATTACK_MISSION) < 0
    && comprehensivePlan().length > 1
    && droneAttackPlan(-1).length > 1
    && comprehensivePlan().filter((leg) => leg.manoeuvre === "level_cruise").length === 4
    && comprehensivePlan().every((leg) =>
      snapshot!.manoeuvreNames.includes(leg.manoeuvre))
    && droneAttackPlan(-1).every((leg) =>
      snapshot!.manoeuvreNames.includes(leg.manoeuvre)));

  const manoeuvreTensor = new ManoeuvreTensor(DEFAULT_PROFILE,
    snapshot!.manoeuvreNames);
  const turn90 = manoeuvreTensor.encode(
    network.manoeuvreIndex("turn_left_180"), { heading_delta: Math.PI / 2 });
  const turn180 = manoeuvreTensor.encode(
    network.manoeuvreIndex("turn_left_180"), { heading_delta: Math.PI });
  const headingClass90 = Math.round(90 / 360 * DEFAULT_PROFILE.fuzzyHeadingSectors);
  const headingClass180 = Math.round(180 / 360 * DEFAULT_PROFILE.fuzzyHeadingSectors);
  check("ManoeuvreTensor is one-hot selection + N fuzzy parameter classes",
    manoeuvreTensor.rows === snapshot!.manoeuvreNames.length
    && manoeuvreTensor.columns === 1 + parameterSpace.width
    && turn90.vector.length
      === manoeuvreTensor.rows * manoeuvreTensor.columns
    && turn90.selection[turn90.selected] === 1
    && turn90.rows[turn90.selected]![0] === 1
    && turn90.parameterVector.length === parameterSpace.width
    && turn90.parameters["manoeuvre.heading_delta"]![headingClass90] === 1
    && turn180.parameters["manoeuvre.heading_delta"]![headingClass180] === 1);
  const baseFeatures = new Array(
    new FuzzyFeatureBuilder(DEFAULT_PROFILE).featureCount).fill(0.1);
  check("ExecutiveTensor consumes ManoeuvreTensor parameter classes",
    network.executiveInput(baseFeatures, turn90.parameterVector).length
      === snapshot!.featureCount
    && network.executiveInput(baseFeatures, turn90.parameterVector)
      .slice(-parameterSpace.width).some((value) => value > 0));
  const headTo = network.manoeuvreIndex("head_to");
  const headTo135 = manoeuvreTensor.encode(headTo, {
    waypoint_bearing: 135 * Math.PI / 180,
  });
  const headToClass135 = Math.round(
    135 / 360 * DEFAULT_PROFILE.fuzzyHeadingSectors);
  check("HEAD TO is a trained skill with an absolute waypoint_bearing parameter",
    headTo >= 0
    && headTo135.parameters["manoeuvre.waypoint_bearing"]![headToClass135] === 1
    && headTo135.parameters["manoeuvre.waypoint_bearing"]!.length
      === DEFAULT_PROFILE.fuzzyHeadingSectors);
  const stallEncoding = manoeuvreTensor.encode(stall);
  const spinRightEncoding = manoeuvreTensor.encode(
    network.manoeuvreIndex("spin_recovery_right"));
  check("ManoeuvreTensor carries expected interoceptive classes",
    stallEncoding.parameters["manoeuvre.expected_interoceptive"]![2] === 1
    && stallEncoding.parameters["manoeuvre.expected_interoceptive"]![3] === 0
    && stallEncoding.parameters["manoeuvre.expected_interoceptive"]![4] === 0
    && spinRightEncoding.parameters["manoeuvre.expected_interoceptive"]![2] === 1
    && spinRightEncoding.parameters["manoeuvre.expected_interoceptive"]![3] === 0
    && spinRightEncoding.parameters["manoeuvre.expected_interoceptive"]![4] === 1);

  const planLegs: readonly PlanLeg[] = [
    { label: "takeoff", manoeuvre: "takeoff",
      parameters: { altitude_target: 1000 },
      trigger: { kind: "altitude", altitudeFt: 1000, toleranceFt: 100 },
      phaseStart: 0 },
    { label: "turn to 090", manoeuvre: "turn_left_180",
      parameters: { heading_delta: Math.PI / 2 },
      trigger: { kind: "heading", headingRad: Math.PI / 2, toleranceRad: 0.2 },
      phaseStart: 0 },
    { label: "continue", manoeuvre: "level_cruise",
      parameters: { altitude_target: 1000 },
      trigger: { kind: "none" }, phaseStart: 0 },
  ];
  const planExecutor = new PlanExecutor(DEFAULT_PROFILE,
    snapshot!.manoeuvreNames, planLegs);
  const navTensor = new FuzzyNavigationTensor(DEFAULT_PROFILE);
  const planStart = planExecutor.step(navTensor.encode(frameWith({
    altitude: 0, heading: 0,
  })), 0);
  const planAltitude = planExecutor.step(navTensor.encode(frameWith({
    altitude: 1000 / 3.28084, heading: 0,
  })), 10);
  const planHeading = planExecutor.step(navTensor.encode(frameWith({
    altitude: 1000 / 3.28084, heading: Math.PI / 2,
  })), 20);
  check("PlanExecutor monitors NavigationTensor and emits ManoeuvreTensor",
    planStart.selected === network.manoeuvreIndex("takeoff")
    && planAltitude.selected === network.manoeuvreIndex("turn_left_180")
    && planAltitude.parameters["manoeuvre.heading_delta"]![headingClass90] === 1
    && planHeading.selected === network.manoeuvreIndex("level_cruise")
    && planExecutor.legIndex === 2);
  const emergencyExecutor = new PlanExecutor(DEFAULT_PROFILE,
    snapshot!.manoeuvreNames, [{
      label: "nominal", manoeuvre: "takeoff", trigger: { kind: "none" },
    }], {
      emergencyLegs: [{
        label: "intuition emergency", manoeuvre: "level_cruise",
        trigger: { kind: "none" },
      }],
      intuitionThreshold: 0.5,
    });
  const nominalEncoding = emergencyExecutor.step(navTensor.encode(frameWith({
    altitude: 0, heading: 0,
  })), 0, 0);
  const emergencyEncoding = emergencyExecutor.step(navTensor.encode(frameWith({
    altitude: 0, heading: 0,
  })), 10, 1);
  check("IntuitionTensor urgency can replan PlanExecutor to emergency legs",
    nominalEncoding.selected === network.manoeuvreIndex("takeoff")
    && emergencyEncoding.selected === network.manoeuvreIndex("level_cruise")
    && emergencyExecutor.activePlan === "emergency");
  const waypointLegs = waypointMissionPlan(DEFAULT_PROFILE);
  check("deterministic waypoint plan uses HEAD TO absolute heading skill",
    waypointLegs.length === 7
    && waypointLegs[0]!.manoeuvre === "takeoff"
    && waypointLegs[1]!.manoeuvre === "head_to"
    && waypointLegs[1]!.parameters?.waypoint_bearing === 90 * Math.PI / 180
    && waypointLegs[2]!.label.includes("waypoint B")
    && waypointLegs[3]!.manoeuvre === "head_to"
    && waypointLegs[5]!.manoeuvre === "steep_turn_right_180"
    && waypointLegs[6]!.label.includes("waypoint F")
    && typeof waypointLegs[5]!.parameters?.heading_delta === "number"
    && (waypointLegs[5]!.parameters!.heading_delta as number) > 2.0);

  const takeoffBrain = makeLessonPatternBrain("takeoff");
  check("every lesson uses the same unified manoeuvre brain structure",
    takeoffBrain instanceof UnifiedManoeuvreBrain
    && makeLessonPatternBrain("head_to") instanceof UnifiedManoeuvreBrain
    && makeLessonPatternBrain("spin_recovery_left") instanceof UnifiedManoeuvreBrain
    && makeLessonPatternBrain("comprehensive") instanceof UnifiedManoeuvreBrain
    && makeLessonPatternBrain(DRONE_ATTACK_MISSION) instanceof UnifiedManoeuvreBrain);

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
  const levelEncoding = manoeuvreTensor.encode(level);
  const urgency = network.intuition(level, builder.intuitionBase(features),
    wp.elementWeights, wp.expectedAnomaly, levelEncoding.parameterVector);
  check("Intuition gate sends zero for nominal expected-anomaly-off state",
    urgency === 0);
  check("IntuitionTensor receives ManoeuvreTensor parameters",
    network.intuitionFeatures(builder.intuitionBase(features),
      wp.elementWeights, wp.expectedAnomaly, levelEncoding.parameterVector)
        .length === snapshot!.intuitionInputSize
    && network.intuitionFeatures(builder.intuitionBase(features),
      wp.elementWeights, wp.expectedAnomaly, levelEncoding.parameterVector)
      .slice(-parameterSpace.width).some((value) => value > 0)
    && network.intuitionGate(level, builder.intuitionBase(features),
      wp.elementWeights, wp.expectedAnomaly, levelEncoding.parameterVector)
      .parameters.length === parameterSpace.width);
  const headingFrame = frameWith({
    airspeed: 35, vertical_speed: 0, heading: 270 * Math.PI / 180,
    pitch: 0.05, bank: 0, turn_coordinator: 0, altitude: 3000 / 3.28084,
    aileron_position: 0, elevator_position: 0.025,
    rudder_position: 0, throttle_position: 0.8, aoa: 0.11,
  });
  const headingBase = builder.intuitionBase(
    builder.encode(headingFrame, pattern));
  const headTo320 = manoeuvreTensor.encode(headTo, {
    waypoint_bearing: 320 * Math.PI / 180,
  });
  const resolvedHeadTo = network.resolveManoeuvre(headTo, headingBase,
    headTo320.parameterVector);
  const headToClass320 = Math.round(
    320 / 360 * DEFAULT_PROFILE.fuzzyHeadingSectors);
  check("HEAD TO remains a skill carrying the absolute heading parameter",
    resolvedHeadTo.headTo
    && resolvedHeadTo.manoeuvreIndex === headTo
    && (resolvedHeadTo.parameters[headToClass320] ?? 0) > 0.5);
  const rawControls = network.executive(level, features,
    wp.elementWeights, levelEncoding.parameterVector);
  check("ExecutiveTensor returns four finite control demands",
    rawControls.length === 4
    && [...rawControls].every((value) => Number.isFinite(value)));

  const interoceptiveWeights = {
    inputSize: snapshot!.interoceptiveInputSize,
    outputCount: snapshot!.interoceptiveOutputCount,
    weights: snapshot!.interoceptiveWeights,
    biases: snapshot!.interoceptiveBiases,
  };
  const interoceptive = new FuzzyInteroceptiveTensor(
    DEFAULT_PROFILE, interoceptiveWeights);
  const weightedBuilder = new FuzzyFeatureBuilder(
    DEFAULT_PROFILE, interoceptiveWeights);
  const developedStall = interoceptive.encode(frameWith({
    airspeed: 12, bank: 0, vertical_speed: 0, turn_coordinator: 0,
    sideslip: 0,
  }));
  const developedStallFeatures = weightedBuilder.encode(frameWith({
    airspeed: 12, bank: 0, vertical_speed: 0, turn_coordinator: 0,
    sideslip: 0, altitude: 3000 / 3.28084, aileron_position: 0,
    elevator_position: 0.025, rudder_position: 0, throttle_position: 0.8,
  }), pattern);
  const developedStallBase = weightedBuilder.intuitionBase(developedStallFeatures);
  const developedUrgency = network.intuition(stall, developedStallBase,
    wp.elementWeights, 1, stallEncoding.parameterVector);
  check("DEVELOPED STALL overrides EXPECTED in IntuitionTensor",
    developedStall.channels["interoceptive.stall"]![0]!
      >= snapshot!.interoceptiveDevelopedThreshold
    && developedUrgency === 1);
  const developedSpin = interoceptive.encode(frameWith({
    airspeed: 18, bank: 0, vertical_speed: 0,
    turn_coordinator: 1.0, sideslip: 0.15,
  }));
  const developedSpinFeatures = weightedBuilder.encode(frameWith({
    airspeed: 18, bank: 0, vertical_speed: 0, turn_coordinator: 1.0,
    sideslip: 0.15, altitude: 3000 / 3.28084,
    aileron_position: 0, elevator_position: 0.025,
    rudder_position: 0, throttle_position: 0.8,
  }), pattern);
  const developedSpinBase = weightedBuilder.intuitionBase(developedSpinFeatures);
  const spinUrgency = network.intuitionGate(stall, developedSpinBase,
    wp.elementWeights, 1, stallEncoding.parameterVector);
  check("DEVELOPED SPIN overrides EXPECTED and routes parameters",
    developedSpin.channels["interoceptive.spin_right"]![0]!
      >= snapshot!.interoceptiveDevelopedThreshold
    && spinUrgency.urgency === 1
    && spinUrgency.parameters.length === parameterSpace.width);
}

section("IntuitionTensor emergency latch stays engaged until level flight");
{
  const levelPitch = levelAttitudeRad(LEVEL_FLIGHT_SPEED_MPS, 0);
  const frameAt = (tick: number, readings: Record<string, number>):
    SensorFrame => {
    const map = new Map();
    for (const [name, value] of Object.entries(readings)) {
      map.set(name, { value, valid: true, unit: "", frame: "world",
        confidence: 1, source: "test" });
    }
    return new SensorFrame(episodeId("latch-test"),
      frameId(`latch-${tick}`), tick, 0.01, map, undefined);
  };
  const level = {
    airspeed: LEVEL_FLIGHT_SPEED_MPS, vertical_speed: 0, bank: 0,
    pitch: levelPitch, pitch_rate: 0, turn_coordinator: 0, altitude: 1000,
  };
  const hazard = { ...level, bank: 0.5 };
  const latch = new EmergencyLatch();
  const engaged = latch.update(0.8, frameAt(0, hazard));
  const held = latch.update(0, frameAt(10, hazard));
  let stillHeld = true;
  for (let tick = 20; tick <= 1000; tick += 10) {
    if (latch.update(0, frameAt(tick, level)) < 0.99) {
      stillHeld = false;
    }
  }
  const released = latch.update(0, frameAt(1010, level));
  check("emergency stays engaged through non-level and 10 s level hold",
    engaged === 1 && held === 1 && stillHeld
    && released === 0 && !latch.active);
}

section("simulator turn coordinator sign matches spin direction");
{
  const school = new FlightSchool(new FlightInstruments(TRIM_SPEED));
  const loaded = getUnifiedNetwork()!;
  const interoceptive = new FuzzyInteroceptiveTensor(DEFAULT_PROFILE, {
    inputSize: loaded.interoceptiveInputSize,
    outputCount: loaded.interoceptiveOutputCount,
    weights: loaded.interoceptiveWeights,
    biases: loaded.interoceptiveBiases,
  });
  const spinSign = (lessonName: string): { left: number; right: number } => {
    const lesson = school.lessons.get(lessonName)!;
    const twin = new InstructorTwin(lesson);
    let tick = 0;
    while (twin.flying && tick < 30000) {
      twin.observe();
      if (twin.cursor.current.name === "spin" && twin.cursor.ticks > 100) {
        const frame = observeAircraft(twin.aircraft, school.world,
          episodeId("spin-sign"), frameId(`spin-sign-${tick}`),
          tick, SCHOOL_DT, { syntheticAerodynamicChannels: true });
        const encoded = interoceptive.encode(frame);
        const left = encoded.channels["interoceptive.spin_left"]![0] ?? 0;
        const right = encoded.channels["interoceptive.spin_right"]![0] ?? 0;
        if (Math.max(left, right) > 0.5) {
          return { left, right };
        }
      }
      if (!twin.step(school)) break;
      tick += 1;
    }
    return { left: 0, right: 0 };
  };
  const leftSpin = spinSign("spin_recovery_left");
  const rightSpin = spinSign("spin_recovery_right");
  check("clockwise spin_recovery_right classifies as SPINRIGHT",
    rightSpin.right > 0.5 && rightSpin.left < 0.5
    && leftSpin.left > 0.5 && leftSpin.right < 0.5);
}

function schoolPhaseIndex(lessonName: string, phaseName: string): number {
  const school = new FlightSchool(new FlightInstruments(TRIM_SPEED));
  return school.lessons.get(lessonName)!.phases
    .findIndex((phase) => phase.name === phaseName);
}

finish("brain-unified-network.test");
