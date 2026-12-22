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
const {
  ELEMENT_VOCABULARY, FlightSchool, InstructorTwin, SCHOOL_DT, SYLLABUS,
  elementIdOf, startCommandsFor, stepMachine,
} = await import("../build/src/learning/school.js");
const { PhaseCursor } = await import("../build/src/learning/school.js");
const {
  MissionFlight, missionPlan, HeadingMark, DRONE_ATTACK_MISSION,
} = await import("../build/src/learning/mission.js");
const { FlightInstruments } = await import("../build/src/learning/instruments.js");
const { TRIM_SPEED } = await import("../build/src/learning/flight.js");
const { RUNWAY } = await import("../build/src/app/land.js");
const { Vec3 } = await import("../build/src/core/vec.js");
const { NumpyPcg64 } = await import("../build/src/core/rng.js");
const { Aircraft } = await import("../build/src/physics/aircraft.js");
const { observeAircraft } = await import("../build/src/brain/adapters/simulator-adapter.js");
const { episodeId, frameId } = await import("../build/src/brain/core/ids.js");
const { FuzzyInteroceptiveTensor } = await import("../build/src/brain/tensors/fuzzy.js");
const {
  ManoeuvreParameterSpace, defaultManoeuvreParameters,
} = await import("../build/src/brain/tensors/manoeuvre.js");
const { trainInteroceptiveWeights } = await import("../build/src/brain/learning/interoceptive-training.js");
const { DEFAULT_PROFILE } = await import("../build/src/brain/config/profile.js");
const { DEFAULT_TENSOR_MAP } = await import("../build/src/brain/tensors/tensor-map.js");
const { unifiedExecutiveTarget } = await import("../build/src/brain/learning/unified-training-rules.js");
function roundsFor(lessonName) {
  if (SELF_RUN_ROUNDS !== null) return SELF_RUN_ROUNDS;
  if (lessonName === "turn_left_180" || lessonName === "turn_right_180") {
    return 3;
  }
  return lessonName.includes("stall") || lessonName.includes("spin")
    || lessonName === "comprehensive"
    || lessonName === DRONE_ATTACK_MISSION ? 3 : 2;
}

function targetCapFor(lessonName) {
  if (process.env.TARGET_CAP !== undefined) {
    return Number(process.env.TARGET_CAP);
  }
  return lessonName.includes("stall") || lessonName.includes("spin")
    || lessonName === "comprehensive"
    || lessonName === DRONE_ATTACK_MISSION ? 1 : 2;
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
const DRONE_ATTACK_PHASES = missionPlan(-1.0, new HeadingMark()).phases;
const SPIN_LEFT_PHASES = [
  { name: "fly_north", element: "cruise", expectedAnomaly: 0 },
  { name: "cause_spin", element: "drop wing", expectedAnomaly: 1 },
  { name: "recover_spin", element: "opposite rudder", expectedAnomaly: 0 },
  { name: "reach_3000", element: "climb", expectedAnomaly: 0 },
  { name: "fly_west", element: "cruise", expectedAnomaly: 0 },
];

function anomalyExpectedFor(lessonName, phaseName) {
  const recoveryMission = lessonName.includes("spin")
    || lessonName.includes("stall") || lessonName === "comprehensive"
    || lessonName === DRONE_ATTACK_MISSION;
  return recoveryMission && ENTRY_PHASES.has(phaseName) ? 1 : 0;
}

function anomalyActiveFor(lessonName, phaseName, stallDominant, rateR) {
  const spinLesson = lessonName.includes("spin")
    || lessonName === "comprehensive"
    || lessonName === DRONE_ATTACK_MISSION;
  const stallAnomaly = stallDominant === 5 && phaseName === "push";
  const spinAnomaly = spinLesson && (phaseName === "spin"
    || (phaseName === "opposite rudder" && Math.abs(rateR) > 0.1)
    || (phaseName === "drop wing" && Math.abs(rateR) > 0.6));
  return stallAnomaly || spinAnomaly;
}

const school = new FlightSchool(new FlightInstruments(TRIM_SPEED));
const lessonNames = [...school.lessons.keys()];
const manoeuvreNames = [...lessonNames, SPIN_LEFT_MISSION, DRONE_ATTACK_MISSION];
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

function parameterVectorFor(manoeuvreName) {
  return parameterSpace.encode(manoeuvreName,
    defaultManoeuvreParameters(manoeuvreName, DEFAULT_PROFILE)).vector;
}
function executiveFeaturesFor(manoeuvreName, features) {
  return [...features, ...parameterVectorFor(manoeuvreName)];
}

const samples = [];
const baseIntuitionSamples = [];
const globalEmergencyCounts = new Array(elementCount).fill(0);
const instructorTicks = new Map();

for (const lessonName of lessonNames) {
  const lesson = school.lessons.get(lessonName);
  if (lesson === undefined) {
    throw new Error(`unknown lesson ${lessonName}`);
  }
  const twin = new InstructorTwin(lesson);
  const energy = new FuzzyInteroceptiveTensor(DEFAULT_PROFILE, interoceptiveWeights);
  builder.reset();
  const spinLesson = lessonName.includes("spin")
    || lessonName === "comprehensive";
  const recoveryMission = spinLesson || lessonName.includes("stall");
  let tick = 0;
  let count = 0;
  while (twin.flying && tick < 80000) {
    const phase = twin.cursor.current;
    twin.observe();
    const rawControls = Array.from(twin.rawTargets ?? twin.hand.commands);
    const frame = observeAircraft(twin.aircraft, school.world,
      episodeId(`unified-${lessonName}`),
      frameId(`unified-${lessonName}-${tick}`), tick, SCHOOL_DT,
      { syntheticAerodynamicChannels: true });
    const readings = twin.cursor.readings(twin.aircraft.body);
    const pattern = phase.pattern(readings, twin.cursor);
    const baseFeatures = builder.encode(frame, pattern);
    const features = executiveFeaturesFor(lessonName, baseFeatures);
    const energyFrame = energy.encode(frame);
    const stallValue = energyFrame.channels["interoceptive.stall"]?.[0] ?? 0;
    const stallDominant = stallValue >= 0.5 ? 5 : -1;
    const expectedAnomaly = anomalyExpectedFor(lessonName, phase.name);
    const urgencyTarget = recoveryMission && expectedAnomaly < 0.5
      && anomalyActiveFor(lessonName, phase.name, stallDominant,
        readings.rateR) ? 1.0 : 0.0;
    const mission = lessonNames.indexOf(lessonName);
    samples.push({
      mission,
      phaseIndex: twin.cursor.index,
      elementId: phase.elementId,
      features: f32(features),
      target: executionTarget(rawControls, lessonName),
      expectedAnomaly,
      urgencyTarget,
    });
    baseIntuitionSamples.push({
      mission,
      elementId: phase.elementId,
      intuitionBase: f32(builder.intuitionBase(baseFeatures)),
      expectedAnomaly,
      urgencyTarget,
    });
    if (recoveryMission && RECOVERY_ELEMENTS.has(phase.name)) {
      globalEmergencyCounts[phase.elementId] += 1;
    }
    count += 1;
    if (!twin.step(school)) {
      break;
    }
    tick += 1;
  }
  instructorTicks.set(lessonName, count);
  console.log(lessonName, "samples", count, "phases", lesson.phases.length);
}

// --- Drone Attack: instructor demonstrations for both flank seats ------------
if ((ONLY_LESSON === null || ONLY_LESSON === DRONE_ATTACK_MISSION)
    && (SELF_RUN_LESSONS === null
      || SELF_RUN_LESSONS.includes(DRONE_ATTACK_MISSION))) {
  const mission = manoeuvreNames.indexOf(DRONE_ATTACK_MISSION);
  const attackBuilder = new FuzzyFeatureBuilder(DEFAULT_PROFILE, interoceptiveWeights);
  const instruments = new FlightInstruments(TRIM_SPEED);
  let maxTicks = 0;
  for (const flankSign of [-1.0, 1.0]) {
    const pilot = MissionFlight.pilot(
      new NumpyPcg64(1007n, 87136372517582989555478159403783844777n));
    const flight = new MissionFlight(pilot, instruments, 0, {
      flankSign,
      startPosition: new Vec3(RUNWAY.near + 50.0,
        flankSign * RUNWAY.half * 0.5, SYLLABUS.runwayM),
      mode: "instructor",
    });
    attackBuilder.reset();
    const energy = new FuzzyInteroceptiveTensor(DEFAULT_PROFILE, interoceptiveWeights);
    let tick = 0;
    let count = 0;
    while (!flight.missionFinished && tick < 80000) {
      const frame = observeAircraft(flight.aircraft, flight.world,
        episodeId(`unified-${DRONE_ATTACK_MISSION}-${flankSign}`),
        frameId(`unified-${DRONE_ATTACK_MISSION}-${flankSign}-${tick}`),
        tick, SCHOOL_DT, { syntheticAerodynamicChannels: true });
      const baseFeatures = attackBuilder.encode(frame, flight.phasePattern);
      const features = executiveFeaturesFor(DRONE_ATTACK_MISSION, baseFeatures);
      const rawControls = Array.from(flight.rawTargets);
      const energyFrame = energy.encode(frame);
      const stallValue = energyFrame.channels["interoceptive.stall"]?.[0] ?? 0;
      const stallDominant = stallValue >= 0.5 ? 5 : -1;
      const phaseName = flight.phaseName;
      const expectedAnomaly = anomalyExpectedFor(
        DRONE_ATTACK_MISSION, phaseName);
      const urgencyTarget = expectedAnomaly < 0.5
        && anomalyActiveFor(DRONE_ATTACK_MISSION, phaseName,
          stallDominant, flight.aircraft.body.rateR) ? 1.0 : 0.0;
      const elementId = flight.phaseElementId;
      samples.push({
        mission,
        phaseIndex: flight.phaseIndex,
        elementId,
        features: f32(features),
        target: executionTarget(rawControls, DRONE_ATTACK_MISSION),
        expectedAnomaly,
        urgencyTarget,
      });
      baseIntuitionSamples.push({
        mission,
        elementId,
        intuitionBase: f32(attackBuilder.intuitionBase(baseFeatures)),
        expectedAnomaly,
        urgencyTarget,
      });
      if (RECOVERY_ELEMENTS.has(phaseName)) {
        globalEmergencyCounts[elementId] += 1;
      }
      count += 1;
      if (!flight.step()) {
        break;
      }
      tick += 1;
    }
    maxTicks = Math.max(maxTicks, count);
    console.log(DRONE_ATTACK_MISSION, flankSign < 0.0 ? "left" : "right",
      "samples", count, "phases", DRONE_ATTACK_PHASES.length);
  }
  instructorTicks.set(DRONE_ATTACK_MISSION, maxTicks);
}


const phaseCounts = manoeuvreNames.map((name) => {
  if (name === SPIN_LEFT_MISSION) {
    return SPIN_LEFT_PHASES.length;
  }
  if (name === DRONE_ATTACK_MISSION) {
    return DRONE_ATTACK_PHASES.length;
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
    } else if (name === DRONE_ATTACK_MISSION) {
      const phase = DRONE_ATTACK_PHASES[phaseIndex];
      if (phase !== undefined) {
        row[phase.elementId] = 1.0;
      }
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
    if (name === DRONE_ATTACK_MISSION) {
      const phase = DRONE_ATTACK_PHASES[phaseIndex];
      return phase === undefined ? 0.0
        : anomalyExpectedFor(name, phase.name);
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
  if (name === SPIN_LEFT_MISSION) {
    return [...globalEmergency];
  }
  const phases = name === DRONE_ATTACK_MISSION
    ? DRONE_ATTACK_PHASES
    : school.lessons.get(name)?.phases;
  if (phases === undefined) {
    return [...globalEmergency];
  }
  const counts = new Array(elementCount).fill(0);
  for (const phase of phases) {
    if (RECOVERY_ELEMENTS.has(phase.name)
        && anomalyExpectedFor(name, phase.name) < 0.5) {
      counts[phase.elementId] += 1;
    }
  }
  const total = counts.reduce((sum, value) => sum + value, 0);
  return total > 0
    ? counts.map((count) => count / total)
    : [...globalEmergency];
});

const intuitionInputSize = builder.intuitionBaseSize + elementCount + 1;

function buildSnapshot(executionData, intuitionPolicy) {
  const intuitionSnapshot = intuitionPolicy.snapshot();
  return {
    version: UNIFIED_NETWORK_VERSION,
    manoeuvreNames,
    elementNames,
    phaseCounts,
    featureCount,
    manoeuvreParameterWidth: parameterWidth,
    outputCount,
    intuitionInputSize,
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
    maxSurfaceRateRadS: DEFAULT_TENSOR_MAP.actuator.maxSurfaceRateRadS,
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
      wp.expectedAnomaly);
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
    const force = new Float64Array(raw.length);
    for (let channel = 0; channel < raw.length; channel++) {
      const rate = channel === 3
        ? DEFAULT_TENSOR_MAP.actuator.maxThrottleRatePerS
        : DEFAULT_TENSOR_MAP.actuator.maxSurfaceRateRadS;
      force[channel] = (raw[channel] - servo.position(channel))
        / (rate * SCHOOL_DT);
    }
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
  if (!lessonNames.includes(ONLY_LESSON)
      && ONLY_LESSON !== DRONE_ATTACK_MISSION) {
    throw new Error(`unknown scenario ${ONLY_LESSON}; known: ${[...lessonNames, DRONE_ATTACK_MISSION].join(", ")}`);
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
// Drone Attack: fit the shared execution banks from the instructor's
// flank-mirrored demonstrations (both seats of the pair).
if ((ONLY_LESSON === null || ONLY_LESSON === DRONE_ATTACK_MISSION)
    && (SELF_RUN_LESSONS === null
      || SELF_RUN_LESSONS.includes(DRONE_ATTACK_MISSION))) {
  const mission = manoeuvreNames.indexOf(DRONE_ATTACK_MISSION);
  const baseEntries = samples.filter((sample) => sample.mission === mission)
    .map((sample) => ({
      mission,
      features: sample.features,
      elementId: sample.elementId,
      target: sample.target,
    }));
  const usedElements = new Set(baseEntries.map((entry) => entry.elementId));
  const policy = new PatternPolicy(featureCount, outputCount,
    elementCount, 5031 + mission);
  policy.fitLeastSquares(baseEntries, EXEC_RIDGE);
  const data = shapeMissionPolicy(policy, mission, usedElements);
  execution.weights[mission] = data.weights[mission];
  execution.biases[mission] = data.biases[mission];
  console.log(DRONE_ATTACK_MISSION, "best", JSON.stringify({
    samples: baseEntries.length,
    elements: usedElements.size,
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
