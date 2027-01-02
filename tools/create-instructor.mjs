/**
 * Precompute instructor demonstration `phaseTicks` for every FlightSchool
 * lesson and write them to a JSON file loaded by both the browser app and
 * offline training tools.
 *
 * Usage:
 *   node tools/create-instructor.mjs [outputPath] [--max-ticks N] [--gust-seed N]
 */
import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { register } from "node:module";

register("./graphics-loader.mjs", import.meta.url);

const {
  FlightSchool, DemoFlight, DECISION_EVERY,
} = await import("../build/src/learning/school.js");
const { FlightInstruments } = await import("../build/src/learning/instruments.js");
const { TRIM_SPEED } = await import("../build/src/learning/flight.js");
const { ServoPolicy } = await import("../build/src/learning/servo-tensor.js");
const {
  DEMO_MAX_TICKS, INSTRUCTOR_IDLE_LIMIT_S, hasInstructorMoved,
  INSTRUCTOR_DATA_FILE, INSTRUCTOR_DATA_VERSION,
} = await import("../build/src/learning/instructor-data.js");

function parseArgs(argv) {
  let outPath = `weights/${INSTRUCTOR_DATA_FILE}`;
  let maxTicks = DEMO_MAX_TICKS;
  let gustSeed = 0;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--max-ticks" && i + 1 < argv.length) {
      maxTicks = Number(argv[++i]);
    } else if (arg === "--gust-seed" && i + 1 < argv.length) {
      gustSeed = Number(argv[++i]);
    } else if (arg === "--out" && i + 1 < argv.length) {
      outPath = argv[++i];
    } else if (!arg.startsWith("--")) {
      outPath = arg;
    } else {
      throw new Error(`unknown argument: ${arg}`);
    }
  }
  if (!Number.isInteger(maxTicks) || maxTicks < 1) {
    throw new Error(`invalid --max-ticks: ${maxTicks}`);
  }
  if (!Number.isInteger(gustSeed) || gustSeed < 0) {
    throw new Error(`invalid --gust-seed: ${gustSeed}`);
  }
  return { outPath, maxTicks, gustSeed };
}

function measureLesson(school, lesson, maxTicks) {
  const flight = new DemoFlight(school, lesson, new ServoPolicy());
  const phaseTicks = lesson.phases.map(() => 0);
  const idleLimitTicks = Math.round(INSTRUCTOR_IDLE_LIMIT_S / school.dt);
  let prevCommands = null;
  let idleTicks = 0;
  let totalTicks = 0;
  let completed = true;
  let stopReason = "finished";
  while (flight.step()) {
    totalTicks += 1;
    const cmds = flight.hand.commands;
    if (hasInstructorMoved(prevCommands, cmds)) {
      prevCommands = Float64Array.from(cmds);
      idleTicks = 0;
    } else {
      idleTicks += 1;
    }
    if (flight.tick % DECISION_EVERY === 0) {
      const index = Math.min(flight.cursor.index, lesson.phases.length - 1);
      phaseTicks[index] += 1;
    }
    if (idleTicks >= idleLimitTicks) {
      completed = false;
      stopReason = `idle-${INSTRUCTOR_IDLE_LIMIT_S}s`;
      break;
    }
    if (totalTicks >= maxTicks) {
      completed = false;
      stopReason = "max-ticks";
      break;
    }
  }
  if (flight.failed) {
    completed = false;
    stopReason = `waypoint-timeout:${flight.failedWaypoint}`;
  } else if (!flight.cursor.finished) {
    completed = false;
    if (stopReason === "finished") stopReason = "ended";
  }
  return { phaseTicks, totalTicks, completed, stopReason, flight };
}

function main() {
  const { outPath, maxTicks, gustSeed } = parseArgs(process.argv.slice(2));
  const school = new FlightSchool(new FlightInstruments(TRIM_SPEED), undefined, {
    gustSeed,
    instructorData: null,
  });
  const lessons = {};
  let capped = 0;
  for (const [name, lesson] of school.lessons) {
    const { phaseTicks, totalTicks, completed, stopReason, flight } = measureLesson(
      school, lesson, maxTicks,
    );
    lessons[name] = { phaseTicks, totalTicks, completed };
    if (completed) {
      console.log(`OK     ${name} (${totalTicks} ticks)`);
    } else {
      capped += 1;
      const a = flight.aircraft;
      const phase = lesson.phases[Math.min(flight.cursor.index, lesson.phases.length - 1)];
      console.log(
        `STOP   ${name} [${stopReason}] at ${totalTicks} ticks — phase=${flight.cursor.index} (${phase.name}), `
        + `alt=${a.altitude.toFixed(1)}, asi=${a.asi.toFixed(1)}, throttle=${(a.handCommands[3] ?? 0).toFixed(2)}`,
      );
    }
  }
  const payload = {
    version: INSTRUCTOR_DATA_VERSION,
    maxTicks,
    gustSeed,
    lessons,
  };
  mkdirSync(path.dirname(path.resolve(outPath)), { recursive: true });
  writeFileSync(outPath, JSON.stringify(payload, null, 2) + "\n", "utf8");
  console.log(`\nWrote ${Object.keys(lessons).length} lessons (${capped} capped) to ${outPath}`);
}

main();
