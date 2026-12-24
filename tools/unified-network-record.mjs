/** Train the one unified manoeuvre/parameters/skills/executive/intuition network.
 *
 * All instructor demonstrations are pooled by element for the shared
 * ExecutiveTensor. Mission/skills/anomaly weights are derived from the
 * demonstrated phase sequences, and the always-active Intuition gate is
 * trained from unexpected stall/spin states. On-policy self-run rounds
 * add the brain's own states with the instructor's expected raw controls
 * so the shared element banks learn to recover from deviations. One CSV
 * holds every weight: weights/unified-tensor-network.csv.
 *
 * Usage:
 *   node tools/unified-network-record.mjs
 */
import { register } from "node:module";
import { readFileSync, writeFileSync } from "node:fs";
register("./graphics-loader.mjs", import.meta.url);

const {
  FuzzyFeatureBuilder, UnifiedTensorNetwork, serializeUnifiedNetworkCsv,
  parseUnifiedNetworkCsv, UNIFIED_NETWORK_VERSION,
} = await import("../build/src/brain/learning/unified-network.js");
const { PatternPolicy } = await import("../build/src/brain/learning/pattern-policy.js");
const { ImpulseServo } = await import("../build/src/brain/learning/impulse-servo.js");
const { applyGentleControlLimits, GENTLE_CONTROL_RATES, gentleServoForce } = await import("../build/src/brain/learning/gentle-guard.js");
const {
  ELEMENT_VOCABULARY, FlightSchool, InstructorTwin, SCHOOL_DT, Lesson,
  DESIRE_LEVEL, HeadToElement, SettleElement,
  elementIdOf, startCommandsFor, stepMachine,
  PushElement, OppositeRudderElement,
} = await import("../build/src/learning/school.js");
const { PhaseCursor } = await import("../build/src/learning/school.js");
const { FlightInstruments } = await import("../build/src/learning/instruments.js");
const { TRIM_SPEED } = await import("../build/src/learning/flight.js");
const { Aircraft } = await import("../build/src/physics/aircraft.js");
const { observeAircraft } = await import("../build/src/brain/adapters/simulator-adapter.js");
const { episodeId, frameId } = await import("../build/src/brain/core/ids.js");
const { FuzzyInteroceptiveTensor } = await import("../build/src/brain/tensors/fuzzy.js");
const {
  ManoeuvreParameterSpace, defaultManoeuvreParameters,
  expectedInteroceptiveFor,
} = await import("../build/src/brain/tensors/manoeuvre.js");
const { trainInteroceptiveWeights } = await import("../build/src/brain/learning/interoceptive-training.js");
const { DEFAULT_PROFILE } = await import("../build/src/brain/config/profile.js");
const { DEFAULT_TENSOR_MAP } = await import("../build/src/brain/tensors/tensor-map.js");
const { unifiedExecutiveTarget } = await import("../build/src/brain/learning/unified-training-rules.js");
const {
  deriveGustSeed, nextTrainingSeed,
} = await import("../build/src/physics/gusts.js");
const {
  conditionsForLesson, windScenarioForCondition, scenarioGustSeed,
} = await import("../build/src/learning/training-scenarios.js");
const { INSTRUCTOR_DATA_FILE } = await import("../build/src/learning/instructor-data.js");
function roundsFor(lessonName) {
  if (SELF_RUN_ROUNDS !== null) return SELF_RUN_ROUNDS;
  if (lessonName === "turn_left_180" || lessonName === "turn_right_180") {
    return 3;
  }
  if (lessonName === "takeoff") return 4;
  return lessonName.includes("stall") || lessonName.includes("spin")
    ? 6 : 2;
}

function targetCapFor(lessonName) {
  if (process.env.TARGET_CAP !== undefined) {
    return Number(process.env.TARGET_CAP);
  }
  return lessonName.includes("stall") || lessonName.includes("spin")
    ? 1 : 2;
}
function executionTarget(raw, lessonName) {
  return unifiedExecutiveTarget(raw, lessonName, DEFAULT_TENSOR_MAP);
}
const { SURFACE_LIMITS } = await import("../build/src/physics/surfaces.js");

const EXEC_RIDGE = Number(process.env.EXEC_RIDGE ?? 0.01);
const INTUITION_RIDGE = Number(process.env.INTUITION_RIDGE ?? 10);
const SELF_RUN_ROUNDS = process.env.SELF_RUN_ROUNDS === undefined
  ? null : Number(process.env.SELF_RUN_ROUNDS);
const EXEC_MODE = process.env.EXEC_MODE ?? "pooled";
const SELF_RUN_LESSONS = process.env.SELF_RUN_LESSONS
  ? process.env.SELF_RUN_LESSONS.split(",") : null;
const CLI_LESSON = process.argv[2] && process.argv[2] !== "--all"
  ? process.argv[2] : null;
const ONLY_LESSON = CLI_LESSON ?? (process.env.LESSON ?? null);

const f32 = (values) => Float32Array.from(values);
const ENTRY_PHASES = new Set([
  "stall entry", "wait", "break", "drop wing", "spin",
]);
const RECOVERY_ELEMENTS = new Set([
  "push", "opposite rudder", "dive", "climb", "level off",
]);
const SPIN_LEFT_MISSION = "spin_left_mission";
const SPIN_LEFT_PHASES = [
  { name: "fly_north", element: "cruise", expectedAnomaly: 0 },
  { name: "cause_spin", element: "drop wing", expectedAnomaly: 1 },
  { name: "recover_spin", element: "opposite rudder", expectedAnomaly: 0 },
  { name: "reach_3000", element: "climb", expectedAnomaly: 0 },
  { name: "fly_west", element: "cruise", expectedAnomaly: 0 },
];

function anomalyExpectedFor(lessonName, phaseName) {
  const recoveryMission = lessonName.includes("spin")
    || lessonName.includes("stall");
  return recoveryMission && ENTRY_PHASES.has(phaseName) ? 1 : 0;
}

/** Urgency teacher: a real interoceptive hazard is unexpected only when
 *  the manoeuvre's expected-interoceptive parameter did not predict that
 *  class (for example STALL expected does not excuse SPINRIGHT). */
function urgencyTargetFor(manoeuvreName, energyFrame, frame) {
  const recoveryMission = manoeuvreName.includes("stall")
    || manoeuvreName.includes("spin");
  if (!recoveryMission) return 0.0;
  const expected = expectedInteroceptiveFor(manoeuvreName);
  const incipient = DEFAULT_PROFILE.interoceptiveIncipientThreshold;
  const developed = DEFAULT_PROFILE.interoceptiveDevelopedThreshold;
  const altitude = frame.get("altitude");
  if (altitude !== undefined && altitude.valid
      && Number.isFinite(altitude.value)
      && altitude.value * 3.28084 < 500) {
    return 0.0;
  }
  const stall = energyFrame.channels["interoceptive.stall"]?.[0] ?? 0;
  const actual = [
    stall,
    stall >= developed
      ? energyFrame.channels["interoceptive.spin_left"]?.[0] ?? 0 : 0,
    stall >= developed
      ? energyFrame.channels["interoceptive.spin_right"]?.[0] ?? 0 : 0,
  ];
  const expectedHazard = [expected[2] ?? 0, expected[3] ?? 0, expected[4] ?? 0];
  for (let index = 0; index < actual.length; index++) {
    const value = actual[index];
    // DEVELOPED STALL / SPINLEFT / SPINRIGHT always overrides EXPECTED.
    if (value >= developed) return 1.0;
    // EXPECTED only suppresses inside the INCIPIENT -> DEVELOPED window.
    if (value >= incipient && expectedHazard[index] < 0.5) return 1.0;
  }
  return 0.0;
}

let previousSnapshot = null;
try {
  previousSnapshot = parseUnifiedNetworkCsv(
    readFileSync("weights/unified-tensor-network.csv", "utf8"));
} catch {
  previousSnapshot = null;
}
const TRAIN_SEED = process.env.TRAIN_SEED !== undefined
  ? Number(process.env.TRAIN_SEED)
  : ONLY_LESSON !== null && previousSnapshot !== null
    ? previousSnapshot.trainingSeed
    : nextTrainingSeed(previousSnapshot?.trainingSeed ?? 0);
if (!Number.isSafeInteger(TRAIN_SEED) || TRAIN_SEED < 0) {
  throw new Error(`invalid TRAIN_SEED: ${process.env.TRAIN_SEED}`);
}
console.log("training seed", TRAIN_SEED,
  "(set TRAIN_SEED=<seed> to replay this exact run)");
const INSTRUCTOR_PATH = process.env.INSTRUCTOR_PATH
  ?? `weights/${INSTRUCTOR_DATA_FILE}`;
const school = new FlightSchool(new FlightInstruments(TRIM_SPEED), undefined,
  { gustSeed: TRAIN_SEED, instructorPath: INSTRUCTOR_PATH });
// Comprehensive and Drone Attack are deterministic PlanExecutor missions,
// not trained manoeuvre/skill rows in the unified network.
const lessonNames = [...school.lessons.keys()]
  .filter((name) => name !== "comprehensive");
const manoeuvreNames = [...lessonNames, SPIN_LEFT_MISSION];
const elementNames = [...ELEMENT_VOCABULARY];
const elementCount = elementNames.length;
const interoceptiveWeights = trainInteroceptiveWeights(DEFAULT_PROFILE);
const builder = new FuzzyFeatureBuilder(DEFAULT_PROFILE, interoceptiveWeights);
const parameterSpace = new ManoeuvreParameterSpace(DEFAULT_PROFILE,
  manoeuvreNames);
const parameterWidth = parameterSpace.width;
const manoeuvreCount = manoeuvreNames.length;
const baseFeatureCount = builder.featureCount;
const featureCount = baseFeatureCount + parameterWidth;
const outputCount = DEFAULT_TENSOR_MAP.outputs.length;

function parameterVectorFor(manoeuvreName, values = undefined) {
  return parameterSpace.encode(manoeuvreName,
    values ?? defaultManoeuvreParameters(manoeuvreName, DEFAULT_PROFILE)).vector;
}
function executiveFeaturesFor(manoeuvreName, features, values = undefined) {
  return [...features, ...parameterVectorFor(manoeuvreName, values)];
}

const samples = [];
const baseIntuitionSamples = [];
const globalEmergencyCounts = new Array(elementCount).fill(0);
const instructorTicks = new Map();

// Deterministic well-known C172-bounded conditions demonstrated by the
// instructor in addition to calm air: crosswind takeoff, steady winds,
// gusts, and air-gap downdrafts. All within 20 kt total / 9 kt gust.

function collectLessonSamples(lessonName, label = lessonName,
                              weight = 1, sampleStride = 1) {
  const lesson = school.lessons.get(lessonName);
  if (lesson === undefined) {
    throw new Error(`unknown lesson ${lessonName}`);
  }
  const twin = new InstructorTwin(lesson);
  const energy = new FuzzyInteroceptiveTensor(DEFAULT_PROFILE, interoceptiveWeights);
  const emergencyElement = lessonName.includes("spin")
    ? new OppositeRudderElement()
    : lessonName.includes("stall") ? new PushElement() : null;
  builder.reset();
  const spinLesson = lessonName.includes("spin");
  const recoveryMission = spinLesson || lessonName.includes("stall");
  let tick = 0;
  let count = 0;
  while (twin.flying && tick < 80000) {
    const phase = twin.cursor.current;
    twin.observe();
    const rawControls = Array.from(twin.rawTargets ?? twin.hand.commands);
    const frame = observeAircraft(twin.aircraft, school.world,
      episodeId(`unified-${label}`),
      frameId(`unified-${label}-${tick}`), tick, SCHOOL_DT,
      { syntheticAerodynamicChannels: true });
    const readings = twin.cursor.readings(twin.aircraft.body);
    const pattern = phase.pattern(readings, twin.cursor);
    const baseFeatures = builder.encode(frame, pattern);
    const features = executiveFeaturesFor(lessonName, baseFeatures);
    const energyFrame = energy.encode(frame);
    const expectedAnomaly = anomalyExpectedFor(lessonName, phase.name);
    const urgencyTarget = urgencyTargetFor(lessonName, energyFrame, frame);
    const mission = manoeuvreNames.indexOf(lessonName);
    const keepSample = tick % sampleStride === 0;
    const featureSample = keepSample ? f32(features) : null;
    const targetSample = keepSample
      ? executionTarget(rawControls, lessonName) : null;
    const intuitionSample = keepSample
      ? f32(builder.intuitionBase(baseFeatures)) : null;
    const parameterSample = keepSample
      ? f32(parameterVectorFor(lessonName)) : null;
    if (keepSample) {
      for (let copy = 0; copy < weight; copy++) {
        samples.push({
          mission,
          phaseIndex: twin.cursor.index,
          elementId: phase.elementId,
          features: featureSample,
          target: targetSample,
          expectedAnomaly,
          urgencyTarget,
        });
        baseIntuitionSamples.push({
          mission,
          elementId: phase.elementId,
          intuitionBase: intuitionSample,
          expectedAnomaly,
          parameters: parameterSample,
          urgencyTarget,
        });
      }
    }
    if (keepSample && emergencyElement !== null
        && ENTRY_PHASES.has(phase.name)
        && emergencyElement.elementId !== phase.elementId) {
      const emergencyRaw = emergencyElement.targets(
        readings, twin.cursor, false);
      const emergencyTarget = executionTarget(
        Array.from(emergencyRaw), lessonName);
      for (let copy = 0; copy < weight; copy++) {
        samples.push({
          mission,
          phaseIndex: twin.cursor.index,
          elementId: emergencyElement.elementId,
          features: featureSample,
          target: emergencyTarget,
          expectedAnomaly,
          urgencyTarget,
        });
      }
    }
    if (recoveryMission && RECOVERY_ELEMENTS.has(phase.name)) {
      globalEmergencyCounts[phase.elementId] += 1;
    }
    count += 1;
    if (!twin.step(school)) {
      break;
    }
    tick += 1;
  }
  instructorTicks.set(lessonName,
    Math.max(instructorTicks.get(lessonName) ?? 0, count));
  console.log(label, "samples", count, "finished", twin.cursor.finished,
    "phase", twin.cursor.index + "/" + lesson.phases.length);
  return { count, finished: twin.cursor.finished };
}

for (const lessonName of lessonNames) {
  const lesson = school.lessons.get(lessonName);
  if (lesson === undefined) {
    throw new Error(`unknown lesson ${lessonName}`);
  }
  const baseSeed = lesson.gustSeed;
  const baseScenario = lesson.windScenario;
  collectLessonSamples(lessonName);
  for (const condition of conditionsForLesson(lessonName)) {
    lesson.gustSeed = scenarioGustSeed(TRAIN_SEED, lessonName,
      condition.name);
    lesson.windScenario = windScenarioForCondition(condition);
    collectLessonSamples(lessonName,
      `${lessonName}[${condition.name}]`, 1, 8);
  }
  lesson.gustSeed = baseSeed;
  lesson.windScenario = baseScenario;
}

// --- TURN LEFT/RIGHT: train the relative heading-delta parameter across
// multiple target amounts so Intuition can resolve HEAD TO into e.g.
// TURN RIGHT 50 using the same trained skill banks. ---
{
  const turnSkills = [
    { name: "turn_right_180", sign: 1 },
    { name: "turn_left_180", sign: -1 },
  ];
  const deltasDeg = [45, 90, 135, 180];
  for (const skill of turnSkills) {
    const mission = manoeuvreNames.indexOf(skill.name);
    if (mission < 0) continue;
    for (const degrees of deltasDeg) {
      const target = skill.sign * degrees * Math.PI / 180;
      const lesson = new Lesson("head_to", DESIRE_LEVEL, [0.0, 0.0, 0.0], [
        new HeadToElement(target), new SettleElement(),
      ], { startKind: "cruise1000", targetBearing: target,
           gustSeed: deriveGustSeed(TRAIN_SEED, `${skill.name}-${degrees}`) });
      const twin = new InstructorTwin(lesson);
      const energy = new FuzzyInteroceptiveTensor(DEFAULT_PROFILE, interoceptiveWeights);
      const values = { heading_delta: degrees * Math.PI / 180 };
      const parameterVector = parameterVectorFor(skill.name, values);
      builder.reset();
      let tick = 0;
      let count = 0;
      while (twin.flying && tick < 30000) {
        const phase = twin.cursor.current;
        twin.observe();
        const rawControls = Array.from(twin.rawTargets ?? twin.hand.commands);
        const frame = observeAircraft(twin.aircraft, school.world,
          episodeId(`unified-${skill.name}-${degrees}`),
          frameId(`unified-${skill.name}-${degrees}-${tick}`), tick, SCHOOL_DT,
          { syntheticAerodynamicChannels: true });
        const readings = twin.cursor.readings(twin.aircraft.body);
        const pattern = phase.pattern(readings, twin.cursor);
        const baseFeatures = builder.encode(frame, pattern);
        const features = executiveFeaturesFor(skill.name, baseFeatures, values);
        const energyFrame = energy.encode(frame);
        const expectedAnomaly = 0;
        const urgencyTarget = 0.0;
        samples.push({
          mission,
          phaseIndex: twin.cursor.index,
          elementId: phase.elementId,
          features: f32(features),
          target: executionTarget(rawControls, skill.name),
          expectedAnomaly,
          urgencyTarget,
        });
        baseIntuitionSamples.push({
          mission,
          elementId: phase.elementId,
          intuitionBase: f32(builder.intuitionBase(baseFeatures)),
          expectedAnomaly,
          parameters: f32(parameterVector),
          urgencyTarget,
        });
        count += 1;
        if (!twin.step(school)) break;
        tick += 1;
      }
      console.log(skill.name, degrees, "samples", count);
    }
  }
}

// --- HEAD TO: absolute-heading skill demonstrations across target bearings ---
{
  const mission = manoeuvreNames.indexOf("head_to");
  if (mission >= 0) {
    const headingsDeg = [45, 135, 180, -45, -90, -135];
    for (const degrees of headingsDeg) {
      const target = degrees * Math.PI / 180;
      const lesson = new Lesson("head_to", DESIRE_LEVEL, [0.0, 0.0, 0.0], [
        new HeadToElement(target), new SettleElement(),
      ], { startKind: "cruise1000", targetBearing: target,
           gustSeed: deriveGustSeed(TRAIN_SEED, `head_to-${degrees}`) });
      const twin = new InstructorTwin(lesson);
      const energy = new FuzzyInteroceptiveTensor(DEFAULT_PROFILE, interoceptiveWeights);
      const values = { waypoint_bearing: target };
      const parameterVector = parameterVectorFor("head_to", values);
      builder.reset();
      let tick = 0;
      let count = 0;
      while (twin.flying && tick < 30000) {
        const phase = twin.cursor.current;
        twin.observe();
        const rawControls = Array.from(twin.rawTargets ?? twin.hand.commands);
        const frame = observeAircraft(twin.aircraft, school.world,
          episodeId(`unified-head_to-${degrees}`),
          frameId(`unified-head_to-${degrees}-${tick}`), tick, SCHOOL_DT,
          { syntheticAerodynamicChannels: true });
        const readings = twin.cursor.readings(twin.aircraft.body);
        const pattern = phase.pattern(readings, twin.cursor);
        const baseFeatures = builder.encode(frame, pattern);
        const features = executiveFeaturesFor("head_to", baseFeatures, values);
        const energyFrame = energy.encode(frame);
        const expectedAnomaly = 0;
        const urgencyTarget = 0.0;
        samples.push({
          mission,
          phaseIndex: twin.cursor.index,
          elementId: phase.elementId,
          features: f32(features),
          target: executionTarget(rawControls, "head_to"),
          expectedAnomaly,
          urgencyTarget,
        });
        baseIntuitionSamples.push({
          mission,
          elementId: phase.elementId,
          intuitionBase: f32(builder.intuitionBase(baseFeatures)),
          expectedAnomaly,
          parameters: f32(parameterVector),
          urgencyTarget,
        });
        count += 1;
        if (!twin.step(school)) break;
        tick += 1;
      }
      console.log("head_to", degrees, "samples", count);
    }
  }
}

const phaseCounts = manoeuvreNames.map((name) => {
  if (name === SPIN_LEFT_MISSION) {
    return SPIN_LEFT_PHASES.length;
  }
  return school.lessons.get(name)?.phases.length ?? 0;
});
const manoeuvreWeights = Array.from({ length: manoeuvreCount }, (_, mission) =>
  Array.from({ length: manoeuvreCount }, (_, column) =>
    mission === column ? 1.0 : 0.0));
const skillsElements = manoeuvreNames.map((name, mission) =>
  Array.from({ length: phaseCounts[mission] }, (_, phaseIndex) => {
    const row = new Array(elementCount).fill(0.0);
    if (name === SPIN_LEFT_MISSION) {
      row[elementIdOf(SPIN_LEFT_PHASES[phaseIndex].element)] = 1.0;
    } else {
      const lesson = school.lessons.get(name);
      const phase = lesson?.phases[phaseIndex];
      if (phase !== undefined) {
        row[phase.elementId] = 1.0;
      }
    }
    return row;
  }));
const skillsExpectedAnomaly = manoeuvreNames.map((name, mission) =>
  Array.from({ length: phaseCounts[mission] }, (_, phaseIndex) => {
    if (name === SPIN_LEFT_MISSION) {
      return SPIN_LEFT_PHASES[phaseIndex].expectedAnomaly;
    }
    const lesson = school.lessons.get(name);
    const phase = lesson?.phases[phaseIndex];
    return phase === undefined ? 0.0
      : anomalyExpectedFor(name, phase.name);
  }));

const globalEmergencyTotal = globalEmergencyCounts.reduce(
  (sum, value) => sum + value, 0);
const globalEmergency = globalEmergencyCounts.map((count) =>
  globalEmergencyTotal > 0 ? count / globalEmergencyTotal : 0.0);
const skillsEmergency = manoeuvreNames.map((name) => {
  const row = new Array(elementCount).fill(0.0);
  if (name.includes("spin")) {
    row[elementIdOf("opposite rudder")] = 1.0;
  } else {
    row[elementIdOf("push")] = 1.0;
  }
  return row;
});

const intuitionInputSize = builder.intuitionBaseSize + elementCount + 1
  + parameterWidth;

function buildSnapshot(executionData, intuitionPolicy) {
  const intuitionSnapshot = intuitionPolicy.snapshot();
  return {
    version: UNIFIED_NETWORK_VERSION,
    trainingSeed: TRAIN_SEED,
    manoeuvreNames,
    elementNames,
    phaseCounts,
    featureCount,
    manoeuvreParameterWidth: parameterWidth,
    outputCount,
    intuitionInputSize,
    intuitionInteroceptiveStart: builder.intuitionInteroceptiveStart,
    intuitionInteroceptiveSize: builder.intuitionInteroceptiveSize,
    intuitionNavigationStart: builder.intuitionNavigationStart,
    intuitionNavigationSize: builder.intuitionNavigationSize,
    intuitionNavigationAltitudeSize: builder.intuitionNavigationAltitudeSize,
    interoceptiveIncipientThreshold:
      DEFAULT_PROFILE.interoceptiveIncipientThreshold,
    interoceptiveDevelopedThreshold:
      DEFAULT_PROFILE.interoceptiveDevelopedThreshold,
    interoceptiveInputSize: interoceptiveWeights.inputSize,
    interoceptiveOutputCount: interoceptiveWeights.outputCount,
    interoceptiveWeights: interoceptiveWeights.weights,
    interoceptiveBiases: interoceptiveWeights.biases,
    executiveWeights: executionData.weights,
    executiveBiases: executionData.biases,
    manoeuvreWeights,
    skillsElements,
    skillsExpectedAnomaly,
    skillsEmergency,
    intuitionWeights: intuitionSnapshot.weights,
    intuitionBiases: intuitionSnapshot.biases.map((row) => row[0]),
  };
}

function intuitionEntriesFrom(source) {
  return source.map((sample) => {
    const elementWeights = new Array(elementCount).fill(0.0);
    elementWeights[sample.elementId] = 1.0;
    return {
      features: f32([
        ...sample.intuitionBase, ...elementWeights, sample.expectedAnomaly,
        ...sample.parameters,
      ]),
      elementId: sample.mission,
      target: [sample.urgencyTarget],
    };
  });
}

function calibrateIntuition(policy, entries) {
  const snap = policy.snapshot();
  let shiftTotal = 0;
  let maxNominalRaw = -Infinity;
  let minAnomalyRaw = Infinity;
  for (let mission = 0; mission < manoeuvreCount; mission++) {
    const weights = snap.weights[mission];
    const missionEntries = entries.filter((entry) =>
      entry.elementId === mission);
    let nominalMax = -Infinity;
    let anomalyMin = Infinity;
    let positiveCount = 0;
    for (const entry of missionEntries) {
      const raw = snap.biases[mission][0]
        + entry.features.reduce((sum, value, index) =>
          sum + value * (weights[index] ?? 0), 0);
      if (entry.target[0] >= 0.5) {
        positiveCount += 1;
        anomalyMin = Math.min(anomalyMin, raw);
      } else {
        nominalMax = Math.max(nominalMax, raw);
      }
    }
    const shift = Number.isFinite(nominalMax)
      ? Math.max(0, nominalMax + 0.001) : 0;
    snap.biases[mission][0] -= shift;
    shiftTotal += shift;
    maxNominalRaw = Math.max(maxNominalRaw, nominalMax);
    if (positiveCount > 0) {
      minAnomalyRaw = Math.min(minAnomalyRaw, anomalyMin - shift);
    }
  }
  policy.restore({
    version: "pattern-policy/1",
    inputSize: snap.inputSize,
    outputSize: snap.outputSize,
    elementCount: snap.elementCount,
    weights: snap.weights,
    biases: snap.biases,
  });
  let error = 0;
  let correct = 0;
  for (const entry of entries) {
    const weights = snap.weights[entry.elementId];
    const raw = snap.biases[entry.elementId][0]
      + entry.features.reduce((sum, value, index) =>
        sum + value * (weights[index] ?? 0), 0);
    const predicted = Math.max(0, Math.min(1, raw));
    error += Math.abs(predicted - entry.target[0]);
    if ((predicted >= 0.5 ? 1 : 0) === (entry.target[0] >= 0.5 ? 1 : 0)) {
      correct += 1;
    }
  }
  console.log("intuition calibration shift", +shiftTotal.toFixed(4),
    "maxNominalRaw", +maxNominalRaw.toFixed(4),
    "minAnomalyRaw", +minAnomalyRaw.toFixed(4),
    "meanAbs", +(error / entries.length).toFixed(5),
    "accuracy", +(correct / entries.length).toFixed(5));
}

function shapeMissionPolicy(policy, mission, usedElements) {
  const snap = policy.snapshot();
  const weights = Array.from({ length: manoeuvreCount }, () =>
    new Array(elementCount).fill(null));
  const biases = Array.from({ length: manoeuvreCount }, () =>
    new Array(elementCount).fill(null));
  for (const element of usedElements) {
    const bank = snap.weights[element];
    weights[mission][element] = Array.from({ length: outputCount },
      (_, output) => Array.from(bank.slice(output * featureCount,
        (output + 1) * featureCount)));
    biases[mission][element] = [...snap.biases[element]];
  }
  return { weights, biases };
}

function fitIntuition(entries) {
  const policy = new PatternPolicy(intuitionInputSize, 1,
    manoeuvreCount, 9101);
  policy.fitLeastSquares(entries, INTUITION_RIDGE);
  calibrateIntuition(policy, entries);
  return policy;
}

function metricScore(metrics) {
  return (metrics.finished ? 0 : 100) + (metrics.crashed ? 100 : 0)
    + metrics.errorFraction * 10 + metrics.maxAbsErrorRad;
}

function runMissionSelf(lessonName, mission, network, collect) {
  const lesson = school.lessons.get(lessonName);
  if (lesson === undefined) {
    throw new Error(`unknown lesson ${lessonName}`);
  }
  const aircraft = new Aircraft(lesson.spawn());
  const cursor = new PhaseCursor(lesson.phases, aircraft.body);
  const twin = new InstructorTwin(lesson);
  const runBuilder = new FuzzyFeatureBuilder(DEFAULT_PROFILE, interoceptiveWeights);
  const parameterVector = parameterVectorFor(lessonName);
  const servo = new ImpulseServo({
    limits: DEFAULT_TENSOR_MAP.outputs.map((output, channel) =>
      output.limit ?? SURFACE_LIMITS[channel]),
    maxSurfaceRateRadS: GENTLE_CONTROL_RATES.surfaceMax,
    maxThrottleRatePerS: DEFAULT_TENSOR_MAP.actuator.maxThrottleRatePerS,
    throttleChannel: 3,
  });
  let commands = Float64Array.from(startCommandsFor(lesson.startKind));
  servo.reset(commands);
  const maxTicks = Math.min(60000,
    Math.max(4000, (instructorTicks.get(lessonName) ?? 4000) * 2 + 500));
  const entries = [];
  let alive = true;
  let twinAlive = true;
  let ticks = 0;
  let twinTicks = 0;
  let errorSamples = 0;
  let sumError = 0;
  let maxError = 0;
  while (alive && twinAlive && ticks < maxTicks) {
    const frame = observeAircraft(aircraft, school.world,
      episodeId(`self-${lessonName}`),
      frameId(`self-${lessonName}-${ticks}`), ticks, SCHOOL_DT,
      { syntheticAerodynamicChannels: true });
    const expectedRaw = cursor.phaseTargets(aircraft.body, false);
    const readings = cursor.readings(aircraft.body);
    const phase = cursor.current;
    const pattern = phase.pattern(readings, cursor);
    const features = runBuilder.encode(frame, pattern);
    const wp = network.skills(mission, cursor.index);
    const urgency = network.intuition(mission,
      runBuilder.intuitionBase(features), wp.elementWeights,
      wp.expectedAnomaly, parameterVector);
    const elementWeights = new Float64Array(wp.elementWeights.length);
    for (let index = 0; index < elementWeights.length; index++) {
      elementWeights[index] = (wp.elementWeights[index] ?? 0.0)
        * (1.0 - urgency)
        + (wp.emergencyWeights[index] ?? 0.0) * urgency;
    }
    const normalized = network.executive(
      mission, features, elementWeights, parameterVector);
    const raw = new Float64Array(normalized.length);
    for (let channel = 0; channel < normalized.length; channel++) {
      const [low, high] = DEFAULT_TENSOR_MAP.outputs[channel].limit;
      const target = Math.max(-1.0, Math.min(1.0,
        normalized[channel] ?? 0.0));
      raw[channel] = low + (target + 1.0) / 2.0 * (high - low);
    }
    applyGentleControlLimits(raw, readings, cursor);
    const force = gentleServoForce(raw, servo, SCHOOL_DT);
    const next = servo.step(force, SCHOOL_DT);
    twin.observe();
    twinAlive = twin.step(school);
    if (twinAlive) {
      const error = Math.abs(next[1] - twin.hand.commands[1]);
      sumError += error;
      if (error > maxError) maxError = error;
      if (error > 0.001) errorSamples += 1;
      twinTicks += 1;
    }
    if (collect) {
      entries.push({
        mission,
        features: f32(executiveFeaturesFor(lessonName, features)),
        elementId: phase.elementId,
        target: executionTarget(expectedRaw, lessonName),
      });
    }
    commands = next;
    alive = stepMachine(school, aircraft, cursor, commands);
    ticks += 1;
  }
  const crashed = !alive && !cursor.finished;
  return {
    entries,
    metrics: {
      ticks,
      finished: cursor.finished,
      crashed,
      element: cursor.current.name,
      errorSamples,
      errorFraction: twinTicks === 0 ? 1 : errorSamples / twinTicks,
      meanAbsErrorRad: sumError / Math.max(1, twinTicks),
      maxAbsErrorRad: maxError,
    },
  };
}

const baseIntuitionEntries = intuitionEntriesFrom(baseIntuitionSamples);
const intuition = fitIntuition(baseIntuitionEntries);

const execution = {
  weights: Array.from({ length: manoeuvreCount }, () =>
    new Array(elementCount).fill(null)),
  biases: Array.from({ length: manoeuvreCount }, () =>
    new Array(elementCount).fill(null)),
};
if (ONLY_LESSON !== null) {
  if (!lessonNames.includes(ONLY_LESSON)) {
    throw new Error(`unknown scenario ${ONLY_LESSON}; known: ${lessonNames.join(", ")}`);
  }
  const existing = parseUnifiedNetworkCsv(
    readFileSync("weights/unified-tensor-network.csv", "utf8"));
  execution.weights = existing.executiveWeights.map((mission) =>
    mission.map((element) => element === null ? null : element.map((row) => [...row])));
  execution.biases = existing.executiveBiases.map((mission) =>
    mission.map((biases) => biases === null ? null : [...biases]));
}

for (const lessonName of lessonNames) {
  if (ONLY_LESSON !== null && lessonName !== ONLY_LESSON) continue;
  if (SELF_RUN_LESSONS !== null
      && !SELF_RUN_LESSONS.includes(lessonName)) continue;
  const mission = manoeuvreNames.indexOf(lessonName);
  const baseEntries = samples.filter((sample) => sample.mission === mission)
    .map((sample) => ({
      mission,
      features: sample.features,
      elementId: sample.elementId,
      target: sample.target,
    }));
  let trainingEntries = [...baseEntries];
  let usedElements = new Set(trainingEntries.map((entry) => entry.elementId));
  let policy = new PatternPolicy(featureCount, outputCount,
    elementCount, 5031 + mission);
  policy.fitLeastSquares(trainingEntries, EXEC_RIDGE);
  let current = shapeMissionPolicy(policy, mission, usedElements);
  let best = { data: current, metrics: null, score: Infinity };
  const maxRounds = roundsFor(lessonName);
  for (let round = 0; round <= maxRounds; round++) {
    const network = UnifiedTensorNetwork.fromSnapshot(
      buildSnapshot(current, intuition));
    const collect = round < maxRounds;
    const result = runMissionSelf(lessonName, mission, network, collect);
    const score = metricScore(result.metrics);
    if (score < best.score) {
      best = { data: current, metrics: result.metrics, score };
    }
    console.log(lessonName, `round ${round}`,
      JSON.stringify({
        ...result.metrics,
        meanAbsErrorRad: +result.metrics.meanAbsErrorRad.toFixed(6),
        maxAbsErrorRad: +result.metrics.maxAbsErrorRad.toFixed(6),
        errorFraction: +result.metrics.errorFraction.toFixed(5),
        score: +score.toFixed(3),
      }));
    if (!collect) break;
    trainingEntries = trainingEntries.concat(result.entries);
    usedElements = new Set(trainingEntries.map((entry) => entry.elementId));
    policy = new PatternPolicy(featureCount, outputCount,
      elementCount, 5031 + mission);
    policy.fitLeastSquares(trainingEntries, EXEC_RIDGE);
    current = shapeMissionPolicy(policy, mission, usedElements);
  }
  execution.weights[mission] = best.data.weights[mission];
  execution.biases[mission] = best.data.biases[mission];
  console.log(lessonName, "best", JSON.stringify({
    ...best.metrics,
    meanAbsErrorRad: +best.metrics.meanAbsErrorRad.toFixed(6),
    maxAbsErrorRad: +best.metrics.maxAbsErrorRad.toFixed(6),
    errorFraction: +best.metrics.errorFraction.toFixed(5),
  }));
}
// Synthetic spin-left mission shares the spin-left execution banks.
const spinLeftMission = manoeuvreNames.indexOf(SPIN_LEFT_MISSION);
const spinLeftSource = manoeuvreNames.indexOf("spin_recovery_left");
if (spinLeftMission >= 0 && spinLeftSource >= 0) {
  execution.weights[spinLeftMission] = execution.weights[spinLeftSource];
  execution.biases[spinLeftMission] = execution.biases[spinLeftSource];
}

const snapshot = buildSnapshot(execution, intuition);
writeFileSync("weights/unified-tensor-network.csv",
  serializeUnifiedNetworkCsv(snapshot));
console.log("wrote weights/unified-tensor-network.csv");
