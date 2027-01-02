/**
 * Fixed-command physics trajectories vs the TS-frozen C172 reference
 * (reference/c172-physics-frozen.json, tools/freeze-physics.mjs).
 * The Python flight-ref trajectories are invalidated by the C172 redesign
 * (1157 kg C172S airframe, body-rate quaternion propagation, ground effect); the
 * frozen file re-records the same scenarios on the corrected physics.
 * No policy, no RNG: the deterministic core. Exact reproduction expected
 * up to libm ulp differences; tolerance applied per sample.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

import { Vec3 } from "../src/core/vec.js";
import { RigidBody } from "../src/physics/rigid-body.js";
import {
  SURFACE_LIMITS, SurfacesState, TRIM_TAB_DOWN_RAD, TRIM_TAB_UP_RAD,
  TRIM_TAB_ELEVATOR_AUTHORITY, trimElevatorBiasRad,
  trimNormalizedFromElevatorBias,
} from "../src/physics/surfaces.js";
import { AeroTables, evaluateAero } from "../src/physics/aero.js";
import { PlayerInput, PlayerPilot } from "../src/learning/player-pilot.js";
import type { PilotSighting } from "../src/learning/pilot-contracts.js";
import { HeadingMark, missionPlan } from "../src/learning/mission.js";
import type { PhaseReadings } from "../src/learning/school.js";
import {
  densityAt, pressureAt, RHO_SEA_LEVEL, temperatureAt,
} from "../src/physics/atmosphere.js";
import {
  GustField, makeWindScenario, turbulenceProfileFactor,
  windProfileFactor,
} from "../src/physics/gusts.js";
import {
  allTrainingScenarios, scenarioGustSeed, verificationSeedFor,
  windScenarioForCondition,
} from "../src/learning/training-scenarios.js";
import { check, finish, section } from "./harness.js";

const refPath = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "reference", "c172-physics-frozen.json");
const ref = JSON.parse(readFileSync(refPath, "utf8"));

const TOL = 1e-9;

function close(a: number, b: number, tol: number): boolean {
  return Math.abs(a - b) <= tol + 1e-12 * Math.abs(b);
}

function vecClose(got: readonly number[], want: readonly number[], name: string,
                  tol: number, failures: string[]): boolean {
  let ok = true;
  for (let i = 0; i < want.length; i++) {
    if (!close(got[i], want[i], tol)) {
      ok = false;
      failures.push(`${name}[${i}]: got ${got[i]} want ${want[i]}`);
    }
  }
  return ok;
}

for (const run of ref.physics_runs) {
  section(`physics: ${run.name}`);
  {
    const commands = Float64Array.from(run.commands);
    const start = run.name === "stalled_drop"
      ? { pos: new Vec3(0.0, 0.0, 50.0), vel: new Vec3(10.5, 0.0, 0.0), stalled: true }
      : run.name === "knife_edge_slip"
        ? { pos: new Vec3(0.0, 0.0, 300.0), vel: new Vec3(15.0, 0.0, 0.0), stalled: false }
        : { pos: new Vec3(0.0, 0.0, 50.0), vel: new Vec3(10.5, 0.0, 0.0), stalled: false };
    const body = new RigidBody(start.pos, start.vel);
    if (start.stalled) {
      body.velocity = new Vec3(5.0, 0.0, -3.5);
    }
    const servos = new SurfacesState();
    const failures: string[] = [];
    let sampleCount = 0;
    for (let tick = 0; tick < run.ticks; tick++) {
      servos.command(commands, run.dt);
      const diag = body.step(servos, run.dt);
      if (tick % 5 === 0) {
        const want = run.samples[sampleCount];
        const q = body.attitude;
        vecClose([body.position.x, body.position.y, body.position.z], want.pos,
                 `t${tick}.pos`, TOL, failures);
        vecClose([body.velocity.x, body.velocity.y, body.velocity.z], want.vel,
                 `t${tick}.vel`, TOL, failures);
        vecClose([q.w, q.x, q.y, q.z], want.quat, `t${tick}.quat`, TOL, failures);
        vecClose([body.rateP, body.rateQ, body.rateR], want.rates, `t${tick}.rates`,
                 TOL, failures);
        vecClose(Array.from(servos.positions), want.surfaces, `t${tick}.surfaces`,
                 TOL, failures);
        vecClose([diag.airspeed, diag.alpha, diag.beta, diag.qDyn, diag.lift,
                  diag.drag, diag.thrust], want.diag, `t${tick}.diag`, TOL, failures);
        sampleCount++;
      }
    }
    check(`all ${sampleCount} samples match`, failures.length === 0,
          failures.slice(0, 3).join("; "));
  }
}

section("lifting-surface stall and deterministic procedural gusts");
{
  const tables = new AeroTables();
  const forward = new Vec3(1, 0, 0);
  const leftAxis = new Vec3(0, 1, 0);
  const up = new Vec3(0, 0, 1);
  const speed = 24.0;
  const alpha = 0.36;
  const velocity = new Vec3(speed * Math.cos(alpha), 0.0,
    -speed * Math.sin(alpha));
  const evaluation = evaluateAero(velocity, forward, leftAxis, up,
    { positions: [0.35, 0.1, 0.0, 0.1] }, tables);
  const leftWing = evaluation.diag.surfaces.find((s) => s.name === "left_wing")!;
  const left = evaluation.diag.surfaces.find((s) => s.name === "left_aileron")!;
  const rightPanel = evaluation.diag.surfaces.find((s) => s.name === "right_aileron")!;
  // Reference roll authority: the same aileron command on an attached
  // (unstalled) boundary layer at low alpha.
  const attachedAileronRollMx = evaluateAero(
    new Vec3(speed * Math.cos(0.1), 0.0, -speed * Math.sin(0.1)),
    forward, leftAxis, up, { positions: [0.2, 0.1, 0.0, 0.1] }, tables,
  ).moment.x;
  // Mirrored command reference for the right-aileron check.
  const attachedAileronRollMxMirror = evaluateAero(
    new Vec3(36.0 * Math.cos(0.05), 0.0, -36.0 * Math.sin(0.05)),
    forward, leftAxis, up, { positions: [-0.2618, 0.0, 0.0, 0.5] }, tables,
  ).moment.x;
  check("every wing/aileron/flap/elevator/stabiliser/fin has its own local AoA",
    evaluation.diag.surfaces.length === 10
    && evaluation.diag.surfaces.map((s) => s.name).join("|")
      === "left_wing|left_aileron|right_wing|right_aileron|stabilizer|elevator|fin|rudder|left_flap|right_flap"
    && left.alpha > rightPanel.alpha
    && Math.abs(left.criticalAlpha - tables.criticalAoa(speed)) < 1e-12);
  check("a stalled left aileron loses lift and kills roll authority",
    left.stalled && !rightPanel.stalled && left.lift < rightPanel.lift
    && Math.abs(evaluation.moment.x)
      < 0.1 * Math.abs(attachedAileronRollMx));
  check("wing and aileron are separate surfaces with separate AoA",
    left.aileronAlpha !== left.wingAlpha
    && Math.abs(left.aileronAlpha
      - (leftWing.alpha + tables.aileronAoaEffectiveness * 0.35)) < 0.03
    && left.wingAlpha === 0.0 && leftWing.alpha > 0.0);
  const stabilizer = evaluation.diag.surfaces.find(
    (s) => s.name === "stabilizer")!;
  const elevator = evaluation.diag.surfaces.find(
    (s) => s.name === "elevator")!;
  check("elevator local AoA includes hinge deflection while stall uses parent incidence",
    Math.abs((stabilizer.alpha - elevator.alpha) - 0.1) < 1e-3
    && Math.abs(elevator.stallEffectiveAlpha
      - stabilizer.effectiveAlpha) < 1e-3);
  check("a stalled right aileron loses lift and drops the right wing",
    (() => {
      const alphaR = 0.30;
      const speedR = 36.0;
      const e = evaluateAero(
        new Vec3(speedR * Math.cos(alphaR), 0.0, -speedR * Math.sin(alphaR)),
        forward, leftAxis, up, { positions: [-0.2618, 0.0, 0.0, 0.5] }, tables);
      const leftA = e.diag.surfaces.find((s) => s.name === "left_aileron")!;
      const rightA = e.diag.surfaces.find((s) => s.name === "right_aileron")!;
      return rightA.stalled && rightA.lift < leftA.lift && leftA.lift > 0.0
        && Math.abs(e.moment.x)
          < 0.1 * Math.abs(attachedAileronRollMxMirror);
    })());
  check("exceeding critical AoA progressively sheds the aileron's lift",
    (() => {
      const at = (a: number) => evaluateAero(
        new Vec3(speed * Math.cos(a), 0.0, -speed * Math.sin(a)),
        forward, leftAxis, up, { positions: [0.0, 0.1, 0.0, 0.1] }, tables);
      const below = at(0.2).diag.surfaces.find((s) => s.name === "left_aileron")!;
      const onset = at(0.36).diag.surfaces.find((s) => s.name === "left_aileron")!;
      const deep = at(0.45).diag.surfaces.find((s) => s.name === "left_aileron")!;
      return below.lift > 0.0 && onset.stalled && onset.lift > deep.lift
        && deep.drag > onset.drag;
    })());
  check("stall is determined by local airflow AoA (no hidden latch)",
    (() => {
      const servos = { positions: [0.35, 0.1, 0.0, 0.1] };
      const stalledEval = evaluateAero(velocity, forward, leftAxis, up, servos, tables,
        1.225, 1000, [0, 0, 0], null, Vec3.zero(), 0);
      const leftStalled = stalledEval.diag.surfaces.find((s) => s.name === "left_aileron")!;
      const recoveredAlpha = 0.15;
      const recovered = evaluateAero(
        new Vec3(speed * Math.cos(recoveredAlpha), 0.0,
          -speed * Math.sin(recoveredAlpha)),
        forward, leftAxis, up, { positions: [0.0, 0.1, 0.0, 0.1] },
        tables, 1.225, 1000, [0, 0, 0], null, Vec3.zero(), 0);
      const leftRecovered = recovered.diag.surfaces.find((s) => s.name === "left_aileron")!;
      return leftStalled.stalled
        && !leftRecovered.stalled && leftRecovered.lift > leftStalled.lift;
    })());
  check("stalled aileron loses orthogonal force and creates roll/yaw torque",
    (() => {
      // Wing below stall, left aileron deflection pushes local AoA past critical.
      const alphaNear = 0.27;
      const speedNear = 24.0;
      const e = evaluateAero(
        new Vec3(speedNear * Math.cos(alphaNear), 0.0, -speedNear * Math.sin(alphaNear)),
        forward, leftAxis, up, { positions: [0.35, 0.0, 0.0, 0.5] }, tables);
      const leftA = e.diag.surfaces.find((s) => s.name === "left_aileron")!;
      const rightA = e.diag.surfaces.find((s) => s.name === "right_aileron")!;
      const leftWingS = e.diag.surfaces.find((s) => s.name === "left_wing")!;
      // Positive servo rolls RIGHT in FLU (p > 0 is right roll); the stalled
      // left aileron weakens but does not reverse the commanded roll, and the
      // asymmetric drag produces adverse yaw.
      return leftA.stalled && !rightA.stalled && !leftWingS.stalled
        && e.moment.x > 0.0 && Math.abs(e.moment.z) > 0.0;
    })());
  check("critical AoA is a geometric property",
    Math.abs(tables.criticalAoa(40) - tables.criticalAoa(20)) < 1e-12
    && tables.criticalAoa(20) > 0.0);
  const stallSpeedKt = (clMax: number): number =>
    Math.sqrt(2.0 * tables.mass * 9.81
      / (1.225 * tables.wingArea * clMax)) / 0.514444;
  const aeroSource = readFileSync(
    new URL("../../src/physics/aero.ts", import.meta.url).pathname, "utf8");
  check("C172S wing CLmax/flap gain match POH 53/48 KCAS stall speeds",
    Math.abs(tables.clMax - 1.50) < 1e-12
    && Math.abs(tables.flapMaxClGain - 0.33) < 1e-12
    && !aeroSource.includes("wingLiftCurvature")
    && Math.abs(stallSpeedKt(tables.clMax) - 53.0) < 1.0
    && Math.abs(stallSpeedKt(tables.clMax + tables.flapMaxClGain) - 48.0)
      < 1.0);

  // Vertical stabiliser: yaw torque raises its local AoA even wings-level,
  // and in a steep bank its side force has a real world-vertical component.
  // A 3.5 rad/s yaw rate at 36 m/s puts the fin at ~0.36 rad incidence,
  // past the 0.297 critical AoA.
  const yawRate = 3.5;
  const levelYaw = evaluateAero(new Vec3(36, 0, 0), forward, leftAxis, up,
    { positions: [0, 0, 0, 0.6] }, tables, 1.225, 1000,
    [0, 0, yawRate], null, Vec3.zero(), 0);
  const levelFin = levelYaw.diag.surfaces
    .find((s) => s.name === "fin")!;
  const noYawFin = evaluateAero(new Vec3(36, 0, 0), forward, leftAxis, up,
    { positions: [0, 0, 0, 0.6] }, tables, 1.225, 1000,
    [0, 0, 0], null, Vec3.zero(), 0).diag.surfaces
    .find((s) => s.name === "fin")!;
  check("level yaw torque drives vertical stabiliser past critical AoA",
    Math.abs(levelFin.alpha) > levelFin.criticalAlpha && levelFin.stalled
    && !noYawFin.stalled);
  const bank = 60 * Math.PI / 180;
  const bankForward = new Vec3(1, 0, 0);
  // Positive right bank in FLU: the +Y (left) axis tips UP.
  const bankLeft = new Vec3(0, Math.cos(bank), Math.sin(bank));
  const bankUp = new Vec3(0, -Math.sin(bank), Math.cos(bank));
  const bankedYaw = evaluateAero(new Vec3(36, 0, 0), bankForward,
    bankLeft, bankUp, { positions: [0, 0, 0, 0.6] }, tables, 1.225, 1000,
    [0, 0, 0.35], null, Vec3.zero(), 0);
  const bankedFin = bankedYaw.diag.surfaces
    .find((s) => s.name === "fin")!;
  const levelBankFin = evaluateAero(new Vec3(36, 0, 0), forward, leftAxis, up,
    { positions: [0, 0, 0, 0.6] }, tables, 1.225, 1000,
    [0, 0, 0.35], null, Vec3.zero(), 0).diag.surfaces
    .find((s) => s.name === "fin")!;
  check("banked vertical stabiliser lift tilts into the vertical axis",
    Math.abs(bankedFin.lift) > 1
    && Math.abs(bankedFin.forceBody.y) > 1
    && Math.abs(bankLeft.z * bankedFin.forceBody.y) > 1
    && Math.abs(leftAxis.z * levelBankFin.forceBody.y) < 1e-9);

  const gustA = new GustField(77);
  const gustB = new GustField(77);
  const gustC = new GustField(78);
  const sampleA = gustA.sample(1.25);
  const sampleB = gustB.sample(1.25);
  const sampleC = gustC.sample(1.25);
  const leftAir = gustA.localAir(new Vec3(0, -2.75, 0), 1.25, "left_aileron");
  const rightAir = gustA.localAir(new Vec3(0, 2.75, 0), 1.25, "right_aileron");
  check("gusts are deterministic from their seed",
    sampleA.wind.x === sampleB.wind.x
    && sampleA.wind.y === sampleB.wind.y
    && sampleA.wind.z === sampleB.wind.z
    && (sampleA.wind.x !== sampleC.wind.x
      || sampleA.wind.y !== sampleC.wind.y
      || sampleA.wind.z !== sampleC.wind.z));
  check("procedural air texture varies across surfaces and slots",
    (leftAir.wind.x !== rightAir.wind.x
      || leftAir.wind.y !== rightAir.wind.y
      || leftAir.wind.z !== rightAir.wind.z)
    && Object.values(sampleA.surfaceAlpha).some((value) => value !== 0));
  check("ISA atmosphere pressure and density fall with altitude",
    Math.abs(RHO_SEA_LEVEL - 1.225) < 1e-12
    && Math.abs(temperatureAt(0) - 288.15) < 1e-9
    && Math.abs(pressureAt(0) - 101325) < 1e-6
    && Math.abs(densityAt(0) - 1.225) < 1e-6
    && Math.abs(pressureAt(3048) - 69681.64) < 0.1
    && Math.abs(densityAt(1524) - 1.05555) < 1e-4
    && densityAt(1524) < densityAt(914.4)
    && densityAt(914.4) < densityAt(0));
  const steadyWind = new GustField(5,
    makeWindScenario("steady-altitude", [-10, 0, 0], 0, 0));
  const lowWind = steadyWind.sample(0, 10).wind.length();
  const highWind = steadyWind.sample(0, 914.4).wind.length();
  const alphaSum = (sample: ReturnType<GustField["sample"]>): number =>
    Object.values(sample.surfaceAlpha)
      .reduce((sum, value) => sum + Math.abs(value), 0);
  const calmLow = gustA.sample(0.4, 10);
  const calmHigh = gustA.sample(0.4, 914.4);
  check("air texture wind rises and turbulence falls with altitude",
    Math.abs(windProfileFactor(10) - 1) < 1e-12
    && Math.abs(turbulenceProfileFactor(10) - 1) < 1e-12
    && windProfileFactor(914.4) > 1.5
    && turbulenceProfileFactor(914.4) < 0.7
    && highWind > lowWind * 1.5
    && alphaSum(calmLow) > alphaSum(calmHigh) * 1.5);
  const altAero = evaluateAero(
    new Vec3(30, 0, 0), forward, leftAxis, up,
    { positions: [0, 0.05, 0, 0.5] }, tables, densityAt(1524), 1000,
    [0, 0, 0], null, new Vec3(0, 0, 1524), 0);
  check("aero diagnostics carry local altitude density and pressure",
    Math.abs(altAero.diag.airDensity - densityAt(1524)) < 1e-12
    && Math.abs(altAero.diag.staticPressurePa - pressureAt(1524)) < 1e-9
    && altAero.diag.airDensity < RHO_SEA_LEVEL);
  const heldOut = verificationSeedFor(8);
  check("held-out verification seed is deterministic and differs from training",
    heldOut === verificationSeedFor(8) && heldOut !== 8
    && scenarioGustSeed(heldOut, "takeoff", "crosswind-left")
      !== scenarioGustSeed(8, "takeoff", "crosswind-left"));
  const scenarios = allTrainingScenarios();
  const bounded = scenarios.every(({ condition }) => {
    const scenario = windScenarioForCondition(condition);
    const baseKts = Math.hypot(scenario.baseWindKts[0],
      scenario.baseWindKts[1], scenario.baseWindKts[2]);
    return baseKts <= 20 + 1e-9 && scenario.gustKts <= 9 + 1e-9;
  });
  check("training conditions stay within C172 20 kt wind / 9 kt gust limits",
    scenarios.length >= 20 && bounded);
}

section("T23 physics closure: trim authority, aero damping, thrust/ISA, mission AGL");
{
  const tables = new AeroTables();
  const forward = new Vec3(1, 0, 0);
  const leftAxis = new Vec3(0, 1, 0);
  const up = new Vec3(0, 0, 1);
  const mg = tables.mass * 9.81;

  // Solve steady level-flight elevator deflection at a speed (alpha and
  // elevator satisfy lift = weight and pitch moment = 0).
  const trimElevatorForMph = (mph: number): number => {
    const speed = mph * 0.44704;
    const evalAt = (alpha: number, elevator: number) => evaluateAero(
      new Vec3(speed * Math.cos(alpha), 0, -speed * Math.sin(alpha)),
      forward, leftAxis, up, { positions: [0, elevator, 0, 0.8] }, tables,
      1.225, 1000, [0, 0, 0], null, new Vec3(0, 0, 1000), 0);
    const momentRoot = (alpha: number): number | null => {
      let lo = SURFACE_LIMITS[1]![0];
      let hi = SURFACE_LIMITS[1]![1];
      let mlo = evalAt(alpha, lo).moment.y;
      const mhi = evalAt(alpha, hi).moment.y;
      if (mlo * mhi > 0) return null;
      for (let i = 0; i < 50; i++) {
        const mid = (lo + hi) / 2;
        const mm = evalAt(alpha, mid).moment.y;
        if ((mm > 0) === (mlo > 0)) { lo = mid; mlo = mm; } else hi = mid;
      }
      return (lo + hi) / 2;
    };
    let best = { alpha: 0, elevator: 0, err: Infinity };
    for (let i = 0; i <= 120; i++) {
      const alpha = 0.29 * i / 120;
      const elevator = momentRoot(alpha);
      if (elevator === null) continue;
      const err = Math.abs(evalAt(alpha, elevator).diag.lift - mg);
      if (err < best.err) best = { alpha, elevator, err };
    }
    return best.elevator;
  };
  const lowSpeedElevator = trimElevatorForMph(70);
  const highSpeedElevator = trimElevatorForMph(125);
  // Positive trim (tab up) pushes the nose down (negative elevator bias);
  // negative trim (tab down) pushes the nose up (positive elevator bias).
  const maxNoseDown = trimElevatorBiasRad(1);
  const maxNoseUp = trimElevatorBiasRad(-1);
  check("trim tab effective authority covers 70-125 mph without full elevator travel",
    maxNoseUp > lowSpeedElevator && lowSpeedElevator > 0
    && maxNoseDown < highSpeedElevator && highSpeedElevator < 0
    && Math.abs(maxNoseDown + TRIM_TAB_ELEVATOR_AUTHORITY * TRIM_TAB_UP_RAD)
      < 1e-12
    && Math.abs(maxNoseUp - TRIM_TAB_ELEVATOR_AUTHORITY * TRIM_TAB_DOWN_RAD)
      < 1e-12
    && maxNoseUp < 0.25 * SURFACE_LIMITS[1]![1]
    && Math.abs(maxNoseDown) < 0.25 * Math.abs(SURFACE_LIMITS[1]![0])
    && Math.abs(trimNormalizedFromElevatorBias(trimElevatorBiasRad(0.6)) - 0.6)
      < 1e-12);

  // Positive trim pushes nose down; negative trim pulls nose up, each a
  // bounded effective bias rather than full tab travel added to the command.
  const trimInput = new PlayerInput();
  const trimPilot = new PlayerPilot(trimInput);
  const trimSighting = { dt: 0.01 } as PilotSighting;
  let trimCommands = Float64Array.of(0, 0, 0, 0.8);
  trimInput.setKey("KeyD", true);
  for (let i = 0; i < 1000; i++) {
    trimCommands = trimPilot.step(trimSighting, trimCommands);
  }
  const downInput = new PlayerInput();
  const downPilot = new PlayerPilot(downInput);
  let downCommands = Float64Array.of(0, 0, 0, 0.8);
  downInput.setKey("KeyE", true);
  for (let i = 0; i < 1000; i++) {
    downCommands = downPilot.step(trimSighting, downCommands);
  }
  check("positive trim pushes nose down and negative trim pulls nose up",
    Math.abs(trimCommands[1]! - maxNoseUp) < 1e-6
    && Math.abs(trimPilot.trim + TRIM_TAB_DOWN_RAD) < 1e-9
    && Math.abs(downCommands[1]! - maxNoseDown) < 1e-6
    && Math.abs(downPilot.trim - TRIM_TAB_UP_RAD) < 1e-9
    && maxNoseUp < 0.5 * SURFACE_LIMITS[1]![1]);

  const aeroSource = readFileSync(
    new URL("../../src/physics/aero.ts", import.meta.url).pathname, "utf8");
  check("aero uses per-surface separated damping and physical aileron section scaling",
    !aeroSource.includes("aileronWingAlphaCoupling")
    && !aeroSource.includes("wingCouplingRateScale")
    && !aeroSource.includes("separatedDampingScale")
    && aeroSource.includes("separatedDampingReduction")
    && aeroSource.includes("aileronLiftScale")
    && aeroSource.includes("AILERON_ATTACHED_STALL_LIMIT")
    && aeroSource.includes("NACA 2412"));

  // C172S 180 hp thrust/ISA closure: static thrust is in the plausible
  // 2-3 kN range, density scales thrust, and engine-off cuts it.
  const staticThrust = evaluateAero(
    Vec3.zero(), forward, leftAxis, up,
    { positions: [0, 0, 0, 1] }, tables).diag.thrust;
  const engineOff = evaluateAero(
    Vec3.zero(), forward, leftAxis, up,
    { positions: [0, 0, 0, 1] }, tables, RHO_SEA_LEVEL, 1000,
    [0, 0, 0], null, Vec3.zero(), 0, true, false).diag.thrust;
  const cruiseThrust = evaluateAero(
    new Vec3(38, 0, 0), forward, leftAxis, up,
    { positions: [0, 0, 0, 0.8] }, tables).diag.thrust;
  const highThrust = evaluateAero(
    new Vec3(38, 0, 0), forward, leftAxis, up,
    { positions: [0, 0, 0, 0.8] }, tables, densityAt(1524), 1000,
    [0, 0, 0], null, new Vec3(0, 0, 1524), 0).diag.thrust;
  check("C172S thrust/ISA closure: plausible static thrust, density scaling, engine-off",
    staticThrust >= 2000 && staticThrust <= 3000
    && engineOff === 0
    && cruiseThrust > 1000 && cruiseThrust < staticThrust
    && Math.abs(highThrust / cruiseThrust
      - densityAt(1524) / RHO_SEA_LEVEL) < 1e-9);

  // Drone Attack mission altitudes are height above terrain, not absolute
  // MSL: the 500 ft attack floor must stay clear of ~1000 ft hills.
  const plan = missionPlan(-1, new HeadingMark());
  const reading = (aglM: number, altitudeM: number, vsMps = 0,
                   levelTicks = 0): PhaseReadings => ({
    aglM, altitudeM, vsMps, levelTicks,
  } as unknown as PhaseReadings);
  const climb3000 = plan.phases[6]!;
  const level3000 = plan.phases[7]!;
  const descendAttack = plan.phases[13]!;
  check("mission altitudes are terrain-relative AGL (climb/level/attack)",
    climb3000.done(reading(600, 1000)) === false
    && climb3000.done(reading(3000 / 3.28084, 500)) === true
    && level3000.law.altitudeTargetAgl === 3000 / 3.28084
    && level3000.law.altitudeTarget === undefined
    && level3000.levelAltitudeOk(reading(3000 / 3.28084, 2000), 0) === true
    && level3000.levelAltitudeOk(reading(600, 3000 / 3.28084), 0) === false
    && descendAttack.done(reading(152.4, 800, -1)) === true
    && descendAttack.done(reading(400, 152.4, -1)) === false);
}

finish("physics.test");
