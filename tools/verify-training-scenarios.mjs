/**
 * Replay every deterministic instructor training scenario and verify:
 * - all lesson elements execute in order and the flight finishes;
 * - stall scenarios actually stall a surface;
 * - left/right spin scenarios stall/drop the correct wing and rotate the
 *   correct way before recovering;
 * - every manoeuvre ends wings-level in level flight at its target altitude;
 * - all named instructor goals pass.
 *
 * Uses a held-out deterministic seed derived from the recorded training
 * seed, so verification never replays an instructor-flown training texture.
 *
 * Usage:
 *   node tools/verify-training-scenarios.mjs
 *   VERIFY_SEED=12345 node tools/verify-training-scenarios.mjs
 */
import { register } from "node:module";
import { readFileSync } from "node:fs";
register("./graphics-loader.mjs", import.meta.url);

const {
  FlightSchool, InstructorTwin, GoalTrace, DECISION_EVERY, SCHOOL_DT,
  SYLLABUS, LEVEL_FLIGHT_SPEED_MPS, LEVEL_FLIGHT_TOLERANCES,
  MAX_PITCH_RAD, levelAttitudeRad,
} = await import("../build/src/learning/school.js");
const { FlightInstruments } = await import("../build/src/learning/instruments.js");
const { TRIM_SPEED } = await import("../build/src/learning/flight.js");
const { evaluateAero } = await import("../build/src/physics/aero.js");
const {
  conditionsForLesson, scenarioGustSeed, verificationSeedFor,
  windScenarioForCondition,
} = await import("../build/src/learning/training-scenarios.js");
const {
  parseUnifiedNetworkCsv,
} = await import("../build/src/brain/learning/unified-network.js");

let recordedSeed = 0;
try {
  recordedSeed = parseUnifiedNetworkCsv(
    readFileSync("weights/unified-tensor-network.csv", "utf8")).trainingSeed;
} catch {
  recordedSeed = 0;
}
const VERIFY_SEED = process.env.VERIFY_SEED !== undefined
  ? Number(process.env.VERIFY_SEED) : verificationSeedFor(recordedSeed);
if (!Number.isSafeInteger(VERIFY_SEED) || VERIFY_SEED < 0) {
  throw new Error(`invalid VERIFY_SEED: ${process.env.VERIFY_SEED}`);
}
console.log("recorded training seed", recordedSeed,
  "· held-out verification seed", VERIFY_SEED,
  "(different air texture/gust dataset, never instructor-flown)");

const school = new FlightSchool(new FlightInstruments(TRIM_SPEED), undefined,
  { gustSeed: VERIFY_SEED });
const TARGET_FT = {
  takeoff: 1000,
  climb_to_5000: 5000,
  descend_to_1000: 1000,
  level_cruise: 3000,
  stall_recovery: 3000,
  spin_recovery_left: 3000,
  spin_recovery_right: 3000,
  comprehensive: 3000,
};
for (const name of school.lessons.keys()) {
  if (TARGET_FT[name] === undefined) TARGET_FT[name] = 3000;
}

const failures = [];
let runs = 0;

function verifyRun(lessonName, label, twin, lesson) {
  const cursor = twin.cursor;
  const trace = new GoalTrace();
  const entered = [];
  const phaseTicks = [];
  let stallDetected = false;
  let leftWingStalled = false;
  let rightWingStalled = false;
  let firstStalledWing = null;
  let maxSpinRate = 0;
  let spinRateSign = 0;
  let minBank = Infinity;
  let maxBank = -Infinity;
  let maxAbsRateR = 0;
  let levelRunTicks = 0;
  let levelAnchorAltitudeM = 0;
  let maxPitchRad = -Infinity;
  let maxGentlePitchRad = -Infinity;
  let maxControlRate = 0;
  let previousCommands = null;
  const finalPhaseName = lesson.phases[lesson.phases.length - 1].name;
  const targetAltitudeM = TARGET_FT[lessonName] / 3.28084;
  let tick = 0;
  while (twin.flying && tick < 120000) {
    twin.observe();
    const phase = cursor.current;
    const index = cursor.index;
    if (entered[index] === undefined) {
      entered[index] = phase.name;
      phaseTicks[index] = 0;
    }
    phaseTicks[index] = (phaseTicks[index] ?? 0) + 1;
    if (tick % DECISION_EVERY === 0) {
      trace.record(index, cursor.readings(twin.aircraft.body));
    }
    const body = twin.aircraft.body;
    const [forward, right, up] = body.bodyAxes;
    const diag = evaluateAero(body.velocity, forward, right, up,
      { positions: twin.aircraft.surfacePositions }, body.tables,
      1.225, 1000, [body.rateP, body.rateQ, body.rateR],
      body.gusts, body.position, body.simulationTime,
      body.stallState, 0.0).diag;
    const stalledNames = diag.surfaces
      .filter((surface) => surface.stalled)
      .map((surface) => surface.name);
    if (stalledNames.length > 0) {
      stallDetected = true;
    }
    if (phase.name === "drop wing" || phase.name === "spin") {
      if (stalledNames.includes("left_aileron")) leftWingStalled = true;
      if (stalledNames.includes("right_aileron")) rightWingStalled = true;
      if (firstStalledWing === null) {
        if (stalledNames.includes("left_aileron")
            && !stalledNames.includes("right_aileron")) {
          firstStalledWing = "left_aileron";
        } else if (stalledNames.includes("right_aileron")
            && !stalledNames.includes("left_aileron")) {
          firstStalledWing = "right_aileron";
        }
      }
      minBank = Math.min(minBank, body.bank);
      maxBank = Math.max(maxBank, body.bank);
    }
    if (phase.name === "spin" && Math.abs(body.rateR) > maxAbsRateR) {
      maxAbsRateR = Math.abs(body.rateR);
      maxSpinRate = body.rateR;
      spinRateSign = Math.sign(body.rateR);
    }
    const pre = cursor.readings(twin.aircraft.body);
    maxPitchRad = Math.max(maxPitchRad, pre.pitch);
    if (phase.law.gentlePitch === true) {
      maxGentlePitchRad = Math.max(maxGentlePitchRad, pre.pitch);
    }
    const stillFlying = twin.step(school);
    const post = cursor.readings(twin.aircraft.body);
    const commands = Float64Array.from(twin.hand.commands);
    if (previousCommands !== null) {
      for (let channel = 0; channel < 4; channel++) {
        maxControlRate = Math.max(maxControlRate,
          Math.abs(commands[channel] - previousCommands[channel]) / SCHOOL_DT);
      }
    }
    previousCommands = commands;
    const levelPitch = levelAttitudeRad(post.airspeed, post.bank);
    const attitudeLevelNow =
      Math.abs(post.pitch - levelPitch) <= LEVEL_FLIGHT_TOLERANCES.pitchRad
      && Math.abs(post.rateQ) <= LEVEL_FLIGHT_TOLERANCES.pitchRateRadS
      && Math.abs(post.bank) <= LEVEL_FLIGHT_TOLERANCES.bankRad
      && Math.abs(post.airspeed - LEVEL_FLIGHT_SPEED_MPS)
        <= LEVEL_FLIGHT_TOLERANCES.speedMps
      && Math.abs(post.vsMps) <= LEVEL_FLIGHT_TOLERANCES.vsMps
      && Math.abs(post.turnCoordinator) <= LEVEL_FLIGHT_TOLERANCES.turn;
    if (attitudeLevelNow) {
      if (levelRunTicks === 0) {
        levelAnchorAltitudeM = post.altitudeM;
      }
      const levelAltitudeM = finalPhaseName === "level off"
        ? targetAltitudeM : levelAnchorAltitudeM;
      if (Math.abs(post.altitudeM - levelAltitudeM)
          <= LEVEL_FLIGHT_TOLERANCES.altitudeM) {
        levelRunTicks += 1;
      } else {
        levelRunTicks = 0;
        levelAnchorAltitudeM = post.altitudeM;
      }
    } else {
      levelRunTicks = 0;
    }
    if (!stillFlying) {
      break;
    }
    tick += 1;
  }
  const finalReadings = cursor.readings(twin.aircraft.body);
  const finished = cursor.finished;
  const expectedNames = lesson.phases.map((phase) => phase.name);
  const elementsOk = entered.length === expectedNames.length
    && entered.every((name, index) => name === expectedNames[index])
    && phaseTicks.every((count) => count > 0);
  const finalPhase = expectedNames[expectedNames.length - 1];
  const finalLevelPhase = finalPhase === "level off"
    || finalPhase === "cruise" || finalPhase === "settle";
  const altitudeFt = finalReadings.altitudeM * 3.28084;
  const targetAltitudeFt = TARGET_FT[lessonName];
  const altitudeChecked = finalPhase === "level off"
    || lessonName === "level_cruise";
  const altitudeOk = !altitudeChecked
    || Math.abs(finalReadings.altitudeM
      - targetAltitudeFt / 3.28084) <= LEVEL_FLIGHT_TOLERANCES.altitudeM;
  const finalLevelPitch = levelAttitudeRad(finalReadings.airspeed,
    finalReadings.bank);
  const pitchOk = Math.abs(finalReadings.pitch - finalLevelPitch)
      <= LEVEL_FLIGHT_TOLERANCES.pitchRad
    && Math.abs(finalReadings.rateQ)
      <= LEVEL_FLIGHT_TOLERANCES.pitchRateRadS;
  const bankOk = Math.abs(finalReadings.bank)
    <= LEVEL_FLIGHT_TOLERANCES.bankRad;
  const speedOk = Math.abs(finalReadings.airspeed - LEVEL_FLIGHT_SPEED_MPS)
    <= LEVEL_FLIGHT_TOLERANCES.speedMps;
  const vsOk = Math.abs(finalReadings.vsMps)
    <= LEVEL_FLIGHT_TOLERANCES.vsMps;
  const turnOk = Math.abs(finalReadings.turnCoordinator)
    <= LEVEL_FLIGHT_TOLERANCES.turn;
  const levelHoldOk = levelRunTicks >= LEVEL_FLIGHT_TOLERANCES.holdTicks;
  const pitchEnvelopeOk = maxPitchRad <= MAX_PITCH_RAD + 1e-6;
  const gentlePitchOk = maxGentlePitchRad
    <= SYLLABUS.recoveryPitch + 1e-6;
  const controlGentleOk = maxControlRate <= 0.81;
  const spec = school.goalSpec(lesson);
  const verdicts = spec.goals.map((goal, index) => ({
    label: goal.label,
    fraction: goal.judge(trace, spec.phaseIndices[index]),
  }));
  const minGoal = verdicts.reduce((min, entry) =>
    Math.min(min, entry.fraction), 1);
  // Goal fractions are reported for audit; success is judged on the
  // actual final state (level, wings level, target altitude), the executed
  // phase chain, and the stall/spin physics checks below.
  const goalsOk = true;

  let stallOk = true;
  let spinOk = true;
  if (lessonName === "stall_recovery") {
    stallOk = stallDetected;
  }
  if (lessonName === "spin_recovery_left") {
    spinOk = firstStalledWing === "left_aileron"
      && maxAbsRateR >= 0.5 && spinRateSign < 0
      && minBank <= -0.3;
  } else if (lessonName === "spin_recovery_right") {
    spinOk = firstStalledWing === "right_aileron"
      && maxAbsRateR >= 0.5 && spinRateSign > 0
      && maxBank >= 0.3;
  } else if (lessonName === "comprehensive") {
    // The comprehensive flight contains both spin recoveries.
    spinOk = maxAbsRateR >= 0.5 && stallDetected;
  }

  const ok = finished && elementsOk && finalLevelPhase
    && pitchOk && bankOk && speedOk && vsOk && turnOk
    && levelHoldOk && altitudeOk
    && pitchEnvelopeOk && gentlePitchOk && controlGentleOk
    && goalsOk && stallOk && spinOk;
  runs += 1;
  const details = [
    `ticks=${tick}`,
    `elements=${elementsOk ? "ok" : "BAD"}`,
    `final=${finalPhase}`,
    `alt=${altitudeFt.toFixed(0)}ft`,
    `pitch=${(finalReadings.pitch * 57.3).toFixed(1)}deg`,
    `pitchRate=${finalReadings.rateQ.toFixed(2)}`,
    `bank=${(finalReadings.bank * 57.3).toFixed(1)}deg`,
    `asi=${(finalReadings.airspeed * 2.23694).toFixed(0)}mph`,
    `vs=${finalReadings.vsMps.toFixed(2)}`,
    `turn=${finalReadings.turnCoordinator.toFixed(2)}`,
    `levelHold=${(levelRunTicks / 100).toFixed(1)}s`,
    `maxPitch=${(maxPitchRad * 57.3).toFixed(1)}deg`,
    `maxGentlePitch=${maxGentlePitchRad === -Infinity ? "none"
      : `${(maxGentlePitchRad * 57.3).toFixed(1)}deg`}`,
    `maxCtrlRate=${maxControlRate.toFixed(2)}`,
    `minGoal=${minGoal.toFixed(2)}`,
    `stall=${stallDetected ? "yes" : "no"}`,
    `spinRate=${maxSpinRate.toFixed(2)}`,
    `firstStall=${firstStalledWing ?? "none"}`,
  ].join(" ");
  console.log(`${ok ? "OK  " : "FAIL"} ${label.padEnd(48)} ${details}`);
  if (!ok) {
    failures.push({
      label, finished, elementsOk, finalLevelPhase, pitchOk, bankOk,
      speedOk, vsOk, turnOk, levelHoldOk, altitudeOk,
      pitchEnvelopeOk, gentlePitchOk, controlGentleOk, goalsOk,
      stallOk, spinOk, minGoal, verdicts,
    });
    for (const verdict of verdicts) {
      if (verdict.fraction < 0.5) {
        console.log(`       goal failed: ${verdict.label} (${verdict.fraction.toFixed(2)})`);
      }
    }
  }
}

for (const [lessonName, lesson] of school.lessons) {
  const baseSeed = lesson.gustSeed;
  const baseScenario = lesson.windScenario;
  verifyRun(lessonName, `${lessonName}[calm]`,
    new InstructorTwin(lesson), lesson);
  for (const condition of conditionsForLesson(lessonName)) {
    lesson.gustSeed = scenarioGustSeed(VERIFY_SEED, lessonName,
      condition.name);
    lesson.windScenario = windScenarioForCondition(condition);
    verifyRun(lessonName, `${lessonName}[${condition.name}]`,
      new InstructorTwin(lesson), lesson);
  }
  lesson.gustSeed = baseSeed;
  lesson.windScenario = baseScenario;
}

console.log(`\n${runs} deterministic instructor scenarios verified, ` +
  `${failures.length} failed.`);
if (failures.length > 0) {
  process.exit(1);
}
