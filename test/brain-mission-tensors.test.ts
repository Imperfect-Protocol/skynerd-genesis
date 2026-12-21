/** Mission -> waypoint -> execution tensor prototype on turn 180. */
import { check, section, finish } from "./harness.js";
import {
  MissionTensor, WaypointTensor, stackTurn180ExecutionTensor,
} from "../src/app/turn-180-mission.js";
import {
  IntuitionContextTensor, IntuitionGateTensor,
  INTUITION_GATE_CONTEXT_COUNT, INTUITION_GATE_INPUT_SIZE,
  INTUITION_GATE_OUTPUT_SIZE,
  MissionTensor as HoldMissionTensor, RecoveryIntuitionTensor,
  SpinLeftMissionWaypointTensor, TwoBrainArbiter,
} from "../src/app/recovery-mission.js";
import { getIntuitionGateWeights } from "../src/app/weights-store.js";
import { FlightSchoolShow } from "../src/app/school-show.js";
import { makeSchool } from "../src/app/boot-curriculum.js";
import {
  InstructorTwin, SCHOOL_DT, SYLLABUS, wrapPi,
} from "../src/learning/school.js";
import { EnergyTensor } from "../src/brain/tensors/energy.js";
import { DEFAULT_PROFILE } from "../src/brain/config/profile.js";
import { observeAircraft } from "../src/brain/adapters/simulator-adapter.js";
import { episodeId, frameId } from "../src/brain/core/ids.js";

section("mission -> waypoint -> execution tensors drive turn 180");
{
  const left = MissionTensor.turn180("left");
  const right = MissionTensor.turn180("right");
  check("mission tensor sets signed goal deltas, not a lesson one-hot",
    left.headingDelta === -Math.PI
    && right.headingDelta === Math.PI
    && left.bankTarget === -SYLLABUS.bankTurn
    && right.bankTarget === SYLLABUS.bankTurn
    && left.vsDelta === 0 && left.speedDelta === 0);

  const waypoint = new WaypointTensor();
  const start = waypoint.select(left, { remaining: Math.PI, bank: 0 });
  check("waypoint start selects only the left start slice",
    start.waypoint === 0 && start.weights.length === 8
    && start.weights[0] === 1
    && start.weights.every((weight, index) => index === 0 || weight === 0));
  const maintain = waypoint.select(left, {
    remaining: 1.0, bank: -0.95 * SYLLABUS.bankTurn,
  });
  check("waypoint maintain selects only the left maintain slice",
    maintain.waypoint === 1 && maintain.weights[1] === 1
    && maintain.weights.every((weight, index) => index === 1 || weight === 0));
  const stop = waypoint.select(left, { remaining: 0.1, bank: -0.3 });
  check("waypoint stop selects only the left stop slice",
    stop.waypoint === 2 && stop.weights[2] === 1
    && stop.weights.every((weight, index) => index === 2 || weight === 0));
  const settle = waypoint.select(left, { remaining: 0.01, bank: 0.01 });
  check("waypoint settle selects only the left settle slice",
    settle.waypoint === 3 && settle.weights[3] === 1
    && settle.weights.every((weight, index) => index === 3 || weight === 0));

  const rightWaypoint = new WaypointTensor();
  const rightStart = rightWaypoint.select(right, {
    remaining: -Math.PI, bank: 0,
  });
  check("right mission selects the right direction slice",
    rightStart.weights[4] === 1
    && rightStart.weights.every((weight, index) => index === 4 || weight === 0));

  const stacked = stackTurn180ExecutionTensor();
  check("execution tensor stacks 8 shared slices from the two policies",
    stacked !== null && stacked.inputSize === 94
    && stacked.outputSize === 4 && stacked.elementCount === 8);

  for (const lesson of ["turn_left_180", "turn_right_180"]) {
    for (const mode of ["both-suggest", "ai"] as const) {
      const show = FlightSchoolShow.withFreshPolicy();
      show.setControlsMode(mode);
      show.flyLesson(lesson);
      let ticks = 0, errors = 0, frames = 0, maxError = 0;
      while (ticks < 6000) {
        show.step();
        ticks += 1;
        const trace = show.controlTrace.frames;
        if (trace.length > 0) {
          const last = trace[trace.length - 1];
          const error = Math.abs(last.ai[1] - last.instructor[1]);
          if (error > 0.001) {
            errors += 1;
          }
          if (error > maxError) {
            maxError = error;
          }
          frames += 1;
        }
        if (show.moment.finished) {
          break;
        }
      }
      check(`${lesson} ${mode} flies with mission-stacked execution`,
        show.moment.finished && frames > 3000 && errors === 0
        && maxError < 0.001);
    }
  }
}

section("IntuitionTensor modifies recovery execution for unwanted anomalies");
{
  const mission = HoldMissionTensor.holdStraight();
  const waypoint = new IntuitionContextTensor();
  check("mission tensor is hold-straight, not a recovery mission",
    mission.headingDelta === 0 && mission.altitudeDelta === 0
    && mission.vsDelta === 0 && mission.speedDelta === 0);
  const spinAndNavigate = HoldMissionTensor.goal({
    headingDelta: -Math.PI / 2,
  });
  check("a mission can contain an intentional spin and a navigation goal",
    spinAndNavigate.headingDelta === -Math.PI / 2);
  check("execution context selects the phase slice only",
    waypoint.select(3, 15).weights[3] === 1
    && waypoint.select(3, 15).phaseId === 15);

  const gateWeights = getIntuitionGateWeights();
  check("trained intuition gate weights are loaded",
    gateWeights !== null
    && gateWeights.snapshot.inputSize === INTUITION_GATE_INPUT_SIZE
    && gateWeights.snapshot.outputSize === INTUITION_GATE_OUTPUT_SIZE
    && gateWeights.snapshot.elementCount === INTUITION_GATE_CONTEXT_COUNT);
  const gate = IntuitionGateTensor.fromWeights();
  check("trained intuition gate builds from weights", gate !== null);

  const intuition = new RecoveryIntuitionTensor(gate);
  const baseGateState = {
    expectedAnomalyProbability: 0, spinEstablished: false,
    spinEstablishedProbability: 0, spinCleared: false,
    spinClearedProbability: 0,
  };
  const stallState = {
    ...baseGateState,
    stall: true, spin: false, anomaly: true, expectedAnomaly: false,
    correctionWanted: true, danger: 1, overrideWeight: 1,
    stallClass: "stalled", departureClass: "no departure",
    energyTrend: "loss",
  };
  const stallRaw = Float64Array.of(0.0, 0.05, 0.0, 0.4);
  const stalled = intuition.modify(mission, stallState, "climb",
    { rateR: 0.0 }, stallRaw);
  check("full override pushes the yoke and adds power",
    stalled && stallRaw[1] <= -0.2 && stallRaw[3] === 1.0);

  const partialRaw = Float64Array.of(0.0, 0.05, 0.0, 0.4);
  intuition.modify(mission, { ...stallState, overrideWeight: 0.5 },
    "climb", { rateR: 0.0 }, partialRaw);
  check("intuition blends smoothly between mission and recovery demand",
    partialRaw[1] > -0.2 && partialRaw[1] < 0.05
    && partialRaw[3] > 0.4 && partialRaw[3] < 1.0);

  const safeRaw = Float64Array.of(0.0, 0.05, 0.0, 0.4);
  const safe = intuition.modify(mission, { ...stallState,
    overrideWeight: 0 }, "stall entry", { rateR: 0.0 }, safeRaw);
  check("expected mission anomalies leave execution untouched",
    !safe && safeRaw[1] === 0.05 && safeRaw[3] === 0.4);

  const missionPlan = Float64Array.of(0.0, 0.05, 0.0, 0.4);
  const survivalPlan = intuition.survivalDemand(missionPlan, stallState,
    "climb", { rateR: 0.0 });
  const arbitrated = TwoBrainArbiter.blend(missionPlan, survivalPlan, 0.25);
  check("two brains propose distinct demands and arbiter blends them",
    survivalPlan[1] <= -0.2 && survivalPlan[3] === 1.0
    && arbitrated[1] < missionPlan[1] && arbitrated[1] > survivalPlan[1]
    && arbitrated[3] > missionPlan[3] && arbitrated[3] < survivalPlan[3]);

  const spinState = {
    ...baseGateState,
    stall: false, spin: true, anomaly: true, expectedAnomaly: false,
    correctionWanted: true, danger: 1, overrideWeight: 1,
    stallClass: "comfortable",
    departureClass: "established autorotation left", energyTrend: "loss",
  };
  const spinRaw = Float64Array.of(0.1, 0.1, 0.0, 0.5);
  const spun = intuition.modify(mission, spinState, "dive",
    { rateR: -1.0 }, spinRaw);
  check("unwanted spin applies opposite rudder and unloads the wing",
    spun && spinRaw[0] === 0.0 && spinRaw[1] <= 0.0
    && spinRaw[2] > 0.3 && spinRaw[3] <= 0.1);
}

section("trained gate drives spin-left mission script");
{
  const school = makeSchool();
  const lesson = school.lessons.get("spin_recovery_left")!;
  const gate = IntuitionGateTensor.fromWeights()!;
  check("spin-left mission starts with gate-trained expected anomaly off",
    new SpinLeftMissionWaypointTensor(gate).waypoint === "fly_north");

  const absoluteScript = new SpinLeftMissionWaypointTensor(gate);
  absoluteScript.reset("fly_north");
  check("fly north corrects from current heading, not assumed heading",
    Math.abs(absoluteScript.goal(0).headingDelta - Math.PI / 2) < 1e-9);
  absoluteScript.reset("recover_spin");
  check("recover spin keeps north mission intent when nose points west",
    Math.abs(absoluteScript.goal(Math.PI).headingDelta
      - wrapPi(Math.PI / 2 - Math.PI)) < 1e-9);
  absoluteScript.reset("fly_west");
  check("fly west targets absolute west after recovery",
    absoluteScript.goal(Math.PI).headingDelta === 0
    && Math.abs(absoluteScript.goal(Math.PI / 2).headingDelta
      - Math.PI / 2) < 1e-9);

  // Probe the phase-context gate used by the recovery brain.
  const probeTwin = new InstructorTwin(lesson);
  const probeEnergy = new EnergyTensor(DEFAULT_PROFILE);
  let entryExpected: number | null = null;
  let climbExpected: number | null = null;
  for (let tick = 0; tick < 12000 && probeTwin.flying; tick++) {
    const frame = observeAircraft(probeTwin.aircraft, school.world,
      episodeId("gate-probe"), frameId(`gate-probe-${tick}`), tick,
      SCHOOL_DT, { syntheticAerodynamicChannels: true });
    const energyFrame = probeEnergy.observe(frame,
      frameId(`gate-probe-${tick}:energy`));
    const phase = probeTwin.cursor.current;
    if (phase.name === "stall entry" && entryExpected === null) {
      entryExpected = gate.predict({
        frame, energy: energyFrame,
        mission: HoldMissionTensor.holdStraight(),
        context: { phaseId: phase.elementId },
      }).expectedAnomaly;
    }
    if (phase.name === "climb" && climbExpected === null) {
      climbExpected = gate.predict({
        frame, energy: energyFrame,
        mission: HoldMissionTensor.holdStraight(),
        context: { phaseId: phase.elementId },
      }).expectedAnomaly;
    }
    if (entryExpected !== null && climbExpected !== null) {
      break;
    }
    probeTwin.observe();
    if (!probeTwin.step(school)) {
      break;
    }
  }
  check("trained phase gate expects stall entry, not climb recovery",
    entryExpected !== null && entryExpected > 0.5
    && climbExpected !== null && climbExpected < 0.5);

  // Drive the mission script with the real instructor spin trajectory.
  const script = new SpinLeftMissionWaypointTensor(gate);
  script.reset("cause_spin");
  const twin = new InstructorTwin(lesson);
  let causeCount = 0, causeExpectedSum = 0;
  let recoveryCount = 0, recoveryExpectedSum = 0;
  let sawCauseExpected = false, sawRecoveryUnexpected = false;
  let sawSpinEstablished = false, sawSpinCleared = false;
  let sawRecovery = false, sawReach = false, sawWest = false;
  for (let tick = 0; tick < 12000 && twin.flying; tick++) {
    const observation = script.advance(twin.aircraft, school.world,
      tick, SCHOOL_DT);
    sawSpinEstablished ||= observation.gate.spinEstablished >= 0.5;
    sawSpinCleared ||= observation.gate.spinCleared >= 0.5;
    if (observation.waypoint === "cause_spin") {
      causeCount += 1;
      causeExpectedSum += observation.gate.expectedAnomaly;
      sawCauseExpected ||= observation.gate.expectedAnomaly >= 0.5;
    } else if (observation.waypoint === "recover_spin") {
      sawRecovery = true;
      recoveryCount += 1;
      recoveryExpectedSum += observation.gate.expectedAnomaly;
      sawRecoveryUnexpected ||= observation.gate.expectedAnomaly < 0.5;
    } else if (observation.waypoint === "reach_3000") {
      sawReach = true;
    } else if (observation.waypoint === "fly_west") {
      sawWest = true;
      break;
    }
    twin.observe();
    if (!twin.step(school)) {
      break;
    }
  }
  check("trained gate marks cause_spin as expected anomaly",
    causeCount > 0 && sawCauseExpected
    && causeExpectedSum / causeCount > 0.8);
  check("trained gate releases expected anomaly on recover_spin",
    recoveryCount > 0 && sawRecoveryUnexpected
    && recoveryExpectedSum / recoveryCount < 0.2);
  check("trained gate detects spin established during cause_spin",
    sawSpinEstablished);
  check("trained gate detects spin cleared during recovery",
    sawRecovery && sawReach && sawSpinCleared);
  const finalForward = twin.aircraft.body.bodyAxes[0];
  const finalHeading = Math.atan2(finalForward.y, finalForward.x);
  check("mission script finishes at fly west goal",
    sawWest && script.waypoint === "fly_west"
    && Math.abs(script.goal(finalHeading).headingDelta
      - wrapPi(Math.PI - finalHeading)) < 1e-9);
}

section("recovery mission brains finish with IntuitionTensor");
{
  const stallShow = FlightSchoolShow.withFreshPolicy();
  stallShow.setControlsMode("both-suggest");
  stallShow.flyLesson("stall_recovery");
  let stallTicks = 0, stallMaxBank = 0;
  while (stallTicks < 9000) {
    stallShow.step();
    stallTicks += 1;
    stallMaxBank = Math.max(stallMaxBank,
      Math.abs(stallShow.aircraftEntry.aircraft.body.bank));
    if (stallShow.moment.finished) {
      break;
    }
  }
  const stallForward = stallShow.aircraftEntry.aircraft.body.bodyAxes[0];
  const stallHeading = Math.atan2(stallForward.y, stallForward.x);
  check("stall recovery stays wings-level and does not depart into a spin",
    stallShow.moment.finished && Math.abs(stallHeading) < 0.05
    && stallMaxBank < 0.05);

  for (const lesson of ["stall_recovery", "spin_recovery_left",
    "spin_recovery_right"]) {
    const show = FlightSchoolShow.withFreshPolicy();
    show.setControlsMode("ai");
    show.flyLesson(lesson);
    let ticks = 0;
    while (ticks < 9000) {
      show.step();
      ticks += 1;
      if (show.moment.finished) {
        break;
      }
    }
    check(`${lesson} completes its own recovery flight`,
      show.moment.finished && show.controlTrace.frames.length >= 500);
  }
}

finish("brain-mission-tensors.test");
