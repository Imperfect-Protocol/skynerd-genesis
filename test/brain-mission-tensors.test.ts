/** Mission -> waypoint -> execution tensor prototype on turn 180. */
import { check, section, finish } from "./harness.js";
import {
  MissionTensor, WaypointTensor, stackTurn180ExecutionTensor,
} from "../src/app/turn-180-mission.js";
import {
  RecoveryIntuitionTensor, RecoveryMissionTensor, RecoveryWaypointTensor,
} from "../src/app/recovery-mission.js";
import { FlightSchoolShow } from "../src/app/school-show.js";
import { SYLLABUS } from "../src/learning/school.js";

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
  const stall = RecoveryMissionTensor.recovery("stall");
  const spin = RecoveryMissionTensor.recovery("spin_left");
  const waypoint = new RecoveryWaypointTensor();
  check("waypoint marks stall entry as expected and push/climb as recovery",
    waypoint.select(stall, 0, "stall entry").expectedAnomaly === true
    && waypoint.select(stall, 3, "push").expectedAnomaly === false
    && waypoint.select(stall, 4, "climb").expectedAnomaly === false);
  check("waypoint marks spin as expected and recovery legs as unwanted",
    waypoint.select(spin, 3, "spin").expectedAnomaly === true
    && waypoint.select(spin, 4, "opposite rudder").expectedAnomaly === false
    && waypoint.select(spin, 5, "dive").expectedAnomaly === false);

  const intuition = new RecoveryIntuitionTensor();
  const stallState = {
    stall: true, spin: false, anomaly: true, expectedAnomaly: false,
    correctionWanted: true, stallClass: "stalled",
    departureClass: "no departure", energyTrend: "loss",
  };
  const stallRaw = Float64Array.of(0.0, 0.05, 0.0, 0.4);
  const stalled = intuition.modify(stall, stallState, "climb",
    { rateR: 0.0 }, stallRaw);
  check("unwanted stall pushes the yoke and adds power",
    stalled && stallRaw[1] <= -0.2 && stallRaw[3] === 1.0);

  const safeRaw = Float64Array.of(0.0, 0.05, 0.0, 0.4);
  const safe = intuition.modify(stall, { ...stallState,
    correctionWanted: false }, "stall entry", { rateR: 0.0 }, safeRaw);
  check("expected mission anomalies leave execution untouched",
    !safe && safeRaw[1] === 0.05 && safeRaw[3] === 0.4);

  const spinState = {
    stall: false, spin: true, anomaly: true, expectedAnomaly: false,
    correctionWanted: true, stallClass: "comfortable",
    departureClass: "established autorotation left", energyTrend: "loss",
  };
  const spinRaw = Float64Array.of(0.1, 0.1, 0.0, 0.5);
  const spun = intuition.modify(spin, spinState, "dive",
    { rateR: -1.0 }, spinRaw);
  check("unwanted spin applies opposite rudder and unloads the wing",
    spun && spinRaw[0] === 0.0 && spinRaw[1] <= 0.0
    && spinRaw[2] > 0.3 && spinRaw[3] <= 0.1);
}

section("recovery mission brains finish with IntuitionTensor");
{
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
