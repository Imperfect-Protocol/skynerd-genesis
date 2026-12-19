/**
 * M3 encoding + perception tensor tests: soft membership, cyclic
 * wraparound, force polarity, invalidity propagation, no truth leakage,
 * and a held-out synthetic dataset metric report.
 */
import { check, section, finish } from "./harness.js";
import { softScalar, cyclicSectors, multiLabel }
  from "../src/brain/tensors/encoding.js";
import { DEFAULT_PROFILE, AircraftProfile }
  from "../src/brain/config/profile.js";
import { FlightTensor } from "../src/brain/tensors/flight.js";
import { PITCH_LOAD_LABELS } from "../src/brain/tensors/controls.js";
import { LocationTensor } from "../src/brain/tensors/location.js";
import { ControlsTensor } from "../src/brain/tensors/controls.js";
import { SimulatorPlant } from "../src/brain/adapters/simulator-adapter.js";
import { withSyntheticForces } from "../src/brain/adapters/synthetic-force.js";
import { SensorFrame } from "../src/brain/adapters/sensor-frame.js";
import { episodeId, frameId, axisId } from "../src/brain/core/ids.js";
import { mToFt } from "../src/brain/adapters/units.js";

section("soft scalar membership: centres and between-centres");
{
  const centres = [0, 10, 20];
  const atCentre = softScalar(10, centres);
  check("at class centre activates that class only",
    atCentre[1] === 1.0 && atCentre[0] === 0 && atCentre[2] === 0);
  const between = softScalar(5, centres);
  check("between centres activates adjacent classes proportionally",
    Math.abs(between[0] - 0.5) < 1e-12 && Math.abs(between[1] - 0.5) < 1e-12
    && between[2] === 0);
  check("sums to 1", Math.abs(between[0] + between[1] - 1.0) < 1e-12);
  check("below range clamps to first class", softScalar(-99, centres)[0] === 1);
  check("above range clamps to last class", softScalar(99, centres)[2] === 1);
  const quarter = softScalar(2.5, centres);
  check("linear split at quarter point",
    Math.abs(quarter[0] - 0.75) < 1e-12 && Math.abs(quarter[1] - 0.25) < 1e-12);
  const multi = multiLabel([0.2, 1.5, -1]);
  check("multi-label clamps but does not normalize",
    multi[0] === 0.2 && multi[1] === 1.0 && multi[2] === 0.0);
}

section("cyclic sector encoding wraps at 0/360 degrees");
{
  const deg = Math.PI / 180.0;
  const north = cyclicSectors(0, 16);
  const near359 = cyclicSectors(359 * deg, 16);
  const near1 = cyclicSectors(1 * deg, 16);
  check("north is sector 0", north[0] === 1.0);
  check("359 deg is dominated by north (sector 0)",
    near359[0] > 0.9 && near359[15] < 0.1);
  check("1 deg is dominated by north (sector 0)",
    near1[0] > 0.9 && near1[1] < 0.1);
  let total = 0;
  for (const value of near359) total += value;
  check("cyclic activations sum to 1", Math.abs(total - 1.0) < 1e-12);
  const west = cyclicSectors(180 * deg, 16);
  check("180 deg is sector 8", west[8] === 1.0);
  const negative = cyclicSectors(-90 * deg, 16);
  check("-90 deg equals 270 deg (sector 12)", negative[12] === 1.0);
  // Continuity across the boundary: 359.9 and 0.1 differ by little.
  const a = cyclicSectors(359.9 * deg, 16);
  const b = cyclicSectors(0.1 * deg, 16);
  let maxDiff = 0;
  for (let i = 0; i < 16; i++) maxDiff = Math.max(maxDiff, Math.abs(a[i] - b[i]));
  check("encoding continuous across 0/360", maxDiff < 0.02);
}

function plantFrame(plant: SimulatorPlant, command?: ArrayLike<number>):
  SensorFrame {
  return plant.step(command ?? [0, 0.02485, 0, 0.8]).frame;
}

section("FlightTensor: class centres and validity propagation");
{
  const flight = new FlightTensor(DEFAULT_PROFILE);
  const plant = new SimulatorPlant({ episodeId: episodeId("m3-flight"),
    seed: 5 });
  const frame = plantFrame(plant);
  const out = flight.observe(frame, frameId("f1"));
  check("shape notation preserved", out.spec.shapeNotation.startsWith(
    "pitch x bank x heading x turn_coordinator"));
  check("level-ish trim cruise: pitch near level class",
    out.activation(flight.pitchClass.id).dominant === 3);
  check("bank near wings level", out.activation(flight.bankClass.id).dominant === 3);
  check("speed regime nominal at 38 m/s",
    out.activation(flight.speedRegime.id).dominant === 3);
  check("confidence high when all core channels valid",
    out.activation(flight.confidence.id).dominant === 3);

  // Invalid sensor: pitch channel marked invalid -> unknown axis + lower confidence.
  const readings = new Map(frame.readings);
  readings.set("pitch", { ...readings.get("pitch")!, valid: false });
  const degraded = new SensorFrame(frame.episodeId, frame.frameId, frame.tick,
    frame.dt, readings, frame.truth);
  const degradedOut = flight.observe(degraded, frameId("f2"));
  check("invalid pitch propagates to unknown",
    degradedOut.activation(flight.pitchClass.id).isUnknown());
  check("degraded confidence is medium (5/6 core valid)",
    degradedOut.activation(flight.confidence.id).dominant === 2);

  // Sideslip/load absent by default -> explicit unknown.
  check("coordination unknown without sideslip sensor",
    out.activation(flight.coordination.id).isUnknown());
  check("load state unknown without load sensor",
    out.activation(flight.loadState.id).isUnknown());

  // All core sensors invalid -> unavailable confidence.
  const allBad = new Map(frame.readings);
  for (const name of ["pitch", "bank", "heading", "turn_coordinator",
    "vertical_speed", "airspeed"]) {
    allBad.set(name, { ...allBad.get(name)!, valid: false });
  }
  const empty = new SensorFrame(frame.episodeId, frame.frameId, frame.tick,
    frame.dt, allBad, frame.truth);
  const emptyOut = flight.observe(empty, frameId("f3"));
  check("all sensors invalid -> unavailable confidence",
    emptyOut.activation(flight.confidence.id).dominant === 0);
  check("every axis unknown when all invalid",
    emptyOut.activation(flight.pitchClass.id).isUnknown()
    && emptyOut.activation(flight.headingSector.id).isUnknown());
}

section("no use of simulator truth as runtime input");
{
  const flight = new FlightTensor(DEFAULT_PROFILE);
  const plant = new SimulatorPlant({ episodeId: episodeId("m3-truth"),
    seed: 9 });
  const frame = plantFrame(plant);
  const withTruth = flight.observe(frame, frameId("t1"));
  const noTruth = new SensorFrame(frame.episodeId, frame.frameId, frame.tick,
    frame.dt, frame.readings, undefined);
  const withoutTruth = flight.observe(noTruth, frameId("t1"));
  let same = true;
  for (const axis of withTruth.axisOrder) {
    const a = withTruth.activation(axis).values;
    const b = withoutTruth.activation(axis).values;
    for (let i = 0; i < a.length; i++) {
      if (a[i] !== b[i]) same = false;
    }
  }
  check("removing truth frame leaves classifications identical", same);
  const altered = new SensorFrame(frame.episodeId, frame.frameId, frame.tick,
    frame.dt, frame.readings,
    { ...frame.truth!, alphaRad: 1.0, sideslipRad: 1.0 });
  const alteredOut = flight.observe(altered, frameId("t1"));
  check("altering truth does not change perception outputs",
    JSON.stringify([...alteredOut.axes.values()].map((a) => [...a.values]))
    === JSON.stringify([...withoutTruth.axes.values()].map((a) => [...a.values])));
}

section("LocationTensor: altitude bands, heading/track, honest unknowns");
{
  const location = new LocationTensor(DEFAULT_PROFILE);
  const plant = new SimulatorPlant({ episodeId: episodeId("m3-loc"),
    seed: 4 });
  const frame = plantFrame(plant);
  const out = location.observe(frame, frameId("l1"));
  const altFt = mToFt(frame.value("altitude"));
  const expectedBand = altFt < 500 ? 0 : altFt < 1000 ? 1 : altFt < 2000 ? 2
    : altFt < 3000 ? 3 : altFt < 4000 ? 4 : altFt < 5000 ? 5
    : altFt < 6000 ? 6 : 7;
  check("altitude band matches configured edges",
    out.activation(location.altitudeBand.id).dominant === expectedBand);
  check("heading sector is cyclic and valid",
    out.activation(location.headingSector.id).valid
    && !out.activation(location.headingSector.id).isUnknown());
  check("ground track kept separate from heading",
    out.activation(location.groundTrackSector.id).valid);
  check("bearing to target unknown without a target",
    out.activation(location.bearingToTarget.id).isUnknown());
  check("route relation unknown without a route",
    out.activation(location.routeRelation.id).isUnknown());
  check("fix confidence unavailable without fix channel",
    out.activation(location.fixConfidence.id).dominant === 0);
  const withContext = location.observe(frame, frameId("l2"), {
    targetBearingRad: frame.value("heading") + Math.PI / 4,
    crossTrackRad: 0.0, fixQuality: 3 });
  check("target bearing encodes relative to heading",
    withContext.activation(location.bearingToTarget.id).dominant === 2);
  check("on-route cross-track maps to 'on route' class",
    withContext.activation(location.routeRelation.id).dominant === 3);
  check("fix quality high when provided",
    withContext.activation(location.fixConfidence.id).dominant === 3);
}

section("ControlsTensor: force polarity/sign and unknown by default");
{
  const controls = new ControlsTensor(DEFAULT_PROFILE);
  const plant = new SimulatorPlant({ episodeId: episodeId("m3-ctrl"),
    seed: 6 });
  const base = plantFrame(plant);
  const absent = controls.observe(base, frameId("c0"));
  check("force axes unknown without force sensors",
    absent.activation(controls.pitchLoad.id).isUnknown()
    && absent.activation(controls.rollLoad.id).isUnknown()
    && absent.activation(controls.rudderLoad.id).isUnknown()
    && absent.activation(controls.confidence.id).dominant === 0);

  const pull = withSyntheticForces(base, {
    pitchForceN: 120, rollForceN: 80, rudderForceN: 100,
    vibrationCue: 2, source: 0 });
  const pullOut = controls.observe(pull, frameId("c1"));
  check("strong pull is the last PitchLoad class (polarity)",
    pullOut.activation(controls.pitchLoad.id).dominant === 6
    && PITCH_LOAD_LABELS[6] === "strong pull");
  check("strong right roll is the last RollLoad class",
    pullOut.activation(controls.rollLoad.id).dominant === 6);
  check("strong right rudder is the last RudderLoad class",
    pullOut.activation(controls.rudderLoad.id).dominant === 4);
  check("vibration cue encoded", pullOut.activation(controls.vibrationCue.id).dominant === 2);
  check("sensor source encoded", pullOut.activation(controls.sensorSource.id).dominant === 0);

  const baseNext = plantFrame(plant);   // next tick, for the force-rate law
  const push = withSyntheticForces(baseNext, {
    pitchForceN: -120, rollForceN: -80, rudderForceN: -100 });
  const pushOut = controls.observe(push, frameId("c2"));
  check("strong push is class 0 (opposite polarity)",
    pushOut.activation(controls.pitchLoad.id).dominant === 0);
  check("strong left roll is class 0",
    pushOut.activation(controls.rollLoad.id).dominant === 0);
  check("strong left rudder is class 0",
    pushOut.activation(controls.rudderLoad.id).dominant === 0);
  check("force rate computed from consecutive valid samples",
    !pushOut.activation(controls.forceRate.id).isUnknown());

  const neutral = withSyntheticForces(base, {
    pitchForceN: 0, rollForceN: 0, rudderForceN: 0 });
  const neutralOut = controls.observe(neutral, frameId("c3"));
  check("neutral forces are the middle classes",
    neutralOut.activation(controls.pitchLoad.id).dominant === 3
    && neutralOut.activation(controls.rollLoad.id).dominant === 3
    && neutralOut.activation(controls.rudderLoad.id).dominant === 2);
}

section("golden fixture and held-out synthetic dataset metrics");
{
  // Golden: fixed frame at known centre values -> deterministic classes.
  const flight = new FlightTensor(DEFAULT_PROFILE);
  const profile = DEFAULT_PROFILE;
  const centres = {
    pitch: profile.pitchCentresRad[5],
    bank: profile.bankCentresRad[2],
  };
  const frame = new SensorFrame(episodeId("golden"), frameId("g0"), 0, 0.02,
    new Map(Object.entries({
      pitch: { value: centres.pitch, valid: true, unit: "rad", frame: "body",
        confidence: 1, source: "test" as never },
      bank: { value: centres.bank, valid: true, unit: "rad", frame: "body",
        confidence: 1, source: "test" as never },
      heading: { value: Math.PI / 2, valid: true, unit: "rad",
        frame: "world", confidence: 1, source: "test" as never },
      turn_coordinator: { value: 0, valid: true, unit: "1", frame: "body",
        confidence: 1, source: "test" as never },
      vertical_speed: { value: 0, valid: true, unit: "m/s", frame: "world",
        confidence: 1, source: "test" as never },
      airspeed: { value: profile.speedCentresMps[3], valid: true, unit: "m/s",
        frame: "world", confidence: 1, source: "test" as never },
    })));
  const golden = flight.observe(frame, frameId("g0"));
  check("golden fixture: nose-up, shallow left, nominal speed",
    golden.activation(flight.pitchClass.id).dominant === 5
    && golden.activation(flight.bankClass.id).dominant === 2
    && golden.activation(flight.speedRegime.id).dominant === 3);

  // Held-out dataset: frames from unseen seeds, labels from an
  // independent nearest-centre teacher computed in the test.
  const classes = [0, 0, 0, 0, 0, 0, 0];
  const matrix: number[][] = Array.from({ length: 7 }, () => new Array(7).fill(0));
  let correct = 0;
  let total = 0;
  for (let episode = 0; episode < 12; episode++) {
    const plant = new SimulatorPlant({ episodeId: episodeId(`m3-ds-${episode}`),
      seed: 9000 + episode, perturb: true });
    for (let t = 0; t < 120; t++) {
      const command = new Float64Array([0.05 * Math.sin(t * 0.09 + episode),
        0.02485 + 0.04 * Math.cos(t * 0.07), 0, 0.8]);
      const sample = plant.step(command).frame;
      const out = flight.observe(sample, frameId(`ds-${episode}-${t}`));
      const predicted = out.activation(flight.pitchClass.id).dominant;
      // Independent teacher: nearest configured pitch centre.
      let truth = 0;
      let best = Infinity;
      for (let c = 0; c < profile.pitchCentresRad.length; c++) {
        const d = Math.abs(sample.value("pitch") - profile.pitchCentresRad[c]);
        if (d < best) { best = d; truth = c; }
      }
      classes[truth] += 1;
      matrix[truth][predicted] += 1;
      total += 1;
      if (predicted === truth) correct += 1;
    }
  }
  console.log(`  held-out FlightTensor PitchClass agreement: `
    + `${correct}/${total} = ${(100 * correct / total).toFixed(2)}%`);
  console.log(`  PitchClass class counts: ${classes.join(",")}`);
  check("held-out agreement with independent teacher >= 99%",
    correct / total >= 0.99);
  let offDiagonal = 0;
  for (let i = 0; i < 7; i++) {
    for (let j = 0; j < 7; j++) {
      if (i !== j) offDiagonal += matrix[i][j];
    }
  }
  check("confusion matrix nearly diagonal", offDiagonal <= total * 0.01);
}

finish("brain-perception.test");
