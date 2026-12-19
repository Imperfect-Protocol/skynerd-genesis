/**
 * M2 adapter/recording/replay tests: deterministic episode record and
 * replay, absent-sensor honesty, unit conversions, and command vs
 * measured actuator separation.
 */
import { check, section, finish } from "./harness.js";
import { SimulatorPlant, BRAIN_DT, TRIM_COMMAND } from "../src/brain/adapters/simulator-adapter.js";
import { EpisodeRecorder, EpisodeReplay, framesIdentical }
  from "../src/brain/adapters/recorder.js";
import { episodeId } from "../src/brain/core/ids.js";
import { mpsToMph, mphToMps, mpsToFpm, mToFt, ftToM, wrapPi }
  from "../src/brain/adapters/units.js";

section("unit and frame conversions");
{
  check("38 m/s is ~85 mph", Math.abs(mpsToMph(38.0) - 85.00372) < 1e-3);
  check("mph->mps round-trips", Math.abs(mphToMps(mpsToMph(41.5)) - 41.5) < 1e-9);
  check("fpm conversion", Math.abs(mpsToFpm(1.0) - 196.85) < 1e-9);
  check("feet round-trip", Math.abs(ftToM(mToFt(123.4)) - 123.4) < 1e-9);
  check("wrapPi wraps across +/-pi into (-pi, pi]",
    Math.abs(wrapPi(3.0 * Math.PI) - Math.PI) < 1e-12
    && Math.abs(wrapPi(-3.0 * Math.PI) - Math.PI) < 1e-12
    && Math.abs(wrapPi(-Math.PI + 0.1) - (-Math.PI + 0.1)) < 1e-12
    && Math.abs(wrapPi(0.25) - 0.25) < 1e-12);
}

function runEpisode(seed: number, ticks: number): EpisodeRecorder {
  const plant = new SimulatorPlant({
    episodeId: episodeId(`ep-${seed}`), seed, perturb: true });
  const recorder = new EpisodeRecorder();
  recorder.recordMeta({ seed, ticks, dt: BRAIN_DT });
  for (let i = 0; i < ticks; i++) {
    const command = Float64Array.from(TRIM_COMMAND);
    // Deterministic control dither around trim (no RNG needed).
    command[0] += 0.02 * Math.sin(i * 0.05);
    command[1] += 0.01 * Math.cos(i * 0.03);
    const result = plant.step(command);
    recorder.recordFrame(result.frame);
  }
  return recorder;
}

section("deterministic episode recording and exact replay");
{
  const jsonlA = runEpisode(7, 400).toJSONL();
  const jsonlB = runEpisode(7, 400).toJSONL();
  check("same seed yields byte-identical recording", jsonlA === jsonlB);
  const replay = new EpisodeReplay(jsonlA);
  check("replay yields all 400 frames", replay.frames.length === 400);
  check("frame ids and order preserved",
    replay.frames[0].frameId === "frame-0"
    && replay.frames[399].frameId === "frame-399");
  const original = new EpisodeReplay(jsonlA);
  let identical = true;
  for (let i = 0; i < original.frames.length; i++) {
    if (!framesIdentical(original.frames[i], replay.frames[i])) {
      identical = false;
      break;
    }
  }
  check("replayed frames are identical in values and ids", identical);
  check("replay values are finite",
    replay.frames.every((frame) => [...frame.readings.values()]
      .every((reading) => Number.isFinite(reading.value))));
}

section("absent sensor is invalid, not fabricated");
{
  const plant = new SimulatorPlant({ episodeId: episodeId("ep-quiet"),
    seed: 3 });
  const frame = plant.observe();
  check("AoA absent by default", frame.get("aoa") === undefined
    && !frame.isValid("aoa"));
  check("sideslip absent by default", frame.get("sideslip") === undefined);
  check("load factor absent by default", frame.get("load_factor") === undefined);
  check("control forces absent", frame.get("pitch_force") === undefined
    && frame.get("roll_force") === undefined
    && frame.get("vibration") === undefined);
  const synthetic = new SimulatorPlant({
    episodeId: episodeId("ep-synthetic"), seed: 1,
    syntheticAerodynamicChannels: true }).observe();
  const aoa = synthetic.get("aoa");
  check("synthetic AoA channel is labelled synthetic, not sim sensor",
    aoa !== undefined && aoa.source === "synthetic:physics-truth-aoa");
  check("RPM gauge labelled synthetic",
    frame.get("rpm")?.source === "synthetic:throttle-rpm");
  check("truth frame is separate from readings",
    frame.truth !== undefined && frame.truth.alphaRad !== undefined);
}

section("actuator command and measured response remain separate");
{
  const plant = new SimulatorPlant({
    episodeId: episodeId("ep-actuators"), seed: 11 });
  // Command a large step the slew-limited actuator cannot reach in one tick.
  const result = plant.step(new Float64Array([0.35, -0.35, 0.35, 1.0]));
  const measured = result.measuredActuators;
  check("command is preserved as requested",
    result.commanded[0] === 0.35 && result.commanded[1] === -0.35);
  check("measured response lags the command (slew-limited)",
    measured[0] < 0.35 && measured[1] > -0.35);
  check("measured response is in the SensorFrame separately",
    result.frame.value("aileron_position") === measured[0]);
  check("no commanded values leak into sensor channels",
    result.frame.get("commanded_aileron") === undefined);
  const maxStep = 6.0 * BRAIN_DT;
  check("slew step respects the actuator rate",
    Math.abs(measured[0] - 0.0) <= maxStep + 1e-12);
}

finish("brain-adapter.test");
