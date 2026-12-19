/**
 * M4 tests: EnergyTensor honesty (AoA-based stall margin, unknown AoA,
 * departure evidence) and ManeuverTensor temporal windows / hysteresis /
 * phase machine / frame loss.
 */
import { check, section, finish } from "./harness.js";
import { DEFAULT_PROFILE } from "../src/brain/config/profile.js";
import { EnergyTensor } from "../src/brain/tensors/energy.js";
import { ManeuverTensor } from "../src/brain/tensors/maneuver.js";
import { SensorFrame, UNITS, FRAMES, type ChannelReading }
  from "../src/brain/adapters/sensor-frame.js";
import { episodeId, frameId, sensorId } from "../src/brain/core/ids.js";

type ChannelValues = Record<string, number>;

function reading(value: number, unit = UNITS.metres, frame = FRAMES.world):
  ChannelReading {
  return { value, valid: true, unit, frame, confidence: 1.0,
    source: sensorId("test") };
}

function makeFrame(tick: number, values: ChannelValues, dt = 0.02):
  SensorFrame {
  const readings = new Map<string, ChannelReading>();
  for (const [name, value] of Object.entries(values)) {
    readings.set(name, reading(value));
  }
  return new SensorFrame(episodeId("m4"), frameId(`f-${tick}`), tick, dt,
    readings);
}

function energyInputs(overrides: ChannelValues = {}): ChannelValues {
  return {
    altitude: 1500, airspeed: 38, vertical_speed: 0, throttle_position: 0.8,
    ...overrides,
  };
}

section("EnergyTensor: AoA-based stall margin, not IAS alone");
{
  const energy = new EnergyTensor(DEFAULT_PROFILE);
  // Same airspeed, very different AoA -> different stall margin.
  const comfortable = energy.observe(
    makeFrame(0, energyInputs({ aoa: 0.05, sideslip: 0, yaw_rate: 0,
      roll_rate: 0 })), frameId("e1"));
  const critical = energy.observe(
    makeFrame(1, energyInputs({ aoa: 0.33, sideslip: 0, yaw_rate: 0,
      roll_rate: 0 })), frameId("e2"));
  const stalled = energy.observe(
    makeFrame(2, energyInputs({ aoa: 0.40, sideslip: 0, yaw_rate: 0,
      roll_rate: 0 })), frameId("e3"));
  check("comfortable AoA -> comfortable class",
    comfortable.activation(energy.stallMargin.id).dominant === 0);
  check("near-critical AoA -> critical/warning band",
    [3, 4].includes(critical.activation(energy.stallMargin.id).dominant));
  check("beyond critical AoA -> stalled class",
    stalled.activation(energy.stallMargin.id).dominant === 5);
  check("same IAS yields different stall margin classes",
    comfortable.activation(energy.stallMargin.id).dominant
    !== stalled.activation(energy.stallMargin.id).dominant);
  check("recovering detected when AoA falls out of critical band",
    stalled.activation(energy.stallMargin.id).dominant === 5
    && energy.observe(makeFrame(3, energyInputs({ aoa: 0.30,
      sideslip: 0, yaw_rate: 0, roll_rate: 0 })),
      frameId("e4")).activation(energy.stallMargin.id).value(6) > 0);
}

section("EnergyTensor: unknown AoA never yields a high-confidence stall");
{
  const energy = new EnergyTensor(DEFAULT_PROFILE);
  const noAoa = energy.observe(makeFrame(0, energyInputs()), frameId("u1"));
  check("stall margin is explicit unknown",
    noAoa.activation(energy.stallMargin.id).isUnknown());
  check("stall margin carries zero confidence",
    noAoa.activation(energy.stallMargin.id).confidence === 0.0);
  check("overall confidence is not high without AoA",
    noAoa.activation(energy.confidence.id).dominant < 3);
  check("departure state is unknown without AoA",
    noAoa.activation(energy.departureState.id).isUnknown());
}

section("EnergyTensor: asymmetry and departure require evidence");
{
  const energy = new EnergyTensor(DEFAULT_PROFILE);
  const base = energyInputs({ aoa: 0.36 });
  const noRates = energy.observe(makeFrame(0, base), frameId("d0"));
  check("missing sideslip -> wing asymmetry unknown",
    noRates.activation(energy.wingAsymmetry.id).isUnknown());
  check("missing roll/yaw evidence -> departure unknown",
    noRates.activation(energy.departureState.id).isUnknown());

  const calm = energy.observe(makeFrame(1, {
    ...base, sideslip: 0, roll_rate: 0.05, yaw_rate: 0.05 }),
    frameId("d1"));
  check("above critical AoA but calm rates -> no departure",
    calm.activation(energy.departureState.id).dominant === 0);
  check("balanced sideslip -> balanced asymmetry",
    calm.activation(energy.wingAsymmetry.id).dominant === 0);

  // Sustained left-yaw + roll rates: incipient then established left.
  const incipient = energy.observe(makeFrame(2, {
    ...base, sideslip: -0.12, roll_rate: -1.0, yaw_rate: -0.8 }),
    frameId("d2"));
  check("directional evidence produces incipient left departure",
    incipient.activation(energy.departureState.id).dominant === 1);
  check("pronounced left sideslip -> pronounced left asymmetry",
    incipient.activation(energy.wingAsymmetry.id).dominant === 2);
  let established = incipient;
  for (let tick = 3; tick <= 30; tick++) {
    established = energy.observe(makeFrame(tick, {
      ...base, sideslip: -0.12, roll_rate: -1.0, yaw_rate: -0.8 }),
      frameId(`d-${tick}`));
  }
  check("sustained evidence -> established left autorotation",
    established.activation(energy.departureState.id).dominant === 3);
  const right = energy.observe(makeFrame(31, {
    ...base, sideslip: 0.12, roll_rate: 1.0, yaw_rate: 0.8 }),
    frameId("d3"));
  check("opposite direction -> right departure family",
    [2, 4].includes(right.activation(energy.departureState.id).dominant));
}

section("EnergyTensor: reserves, trend, propulsive margin, confidence");
{
  const energy = new EnergyTensor(DEFAULT_PROFILE);
  const low = energy.observe(makeFrame(0, energyInputs({
    airspeed: 20, altitude: 100, throttle_position: 0.1 })), frameId("r0"));
  check("low airspeed -> very low kinetic reserve",
    low.activation(energy.kineticReserve.id).dominant === 0);
  check("low altitude -> very low potential reserve",
    low.activation(energy.potentialReserve.id).dominant === 0);
  check("idle throttle -> power deficit",
    low.activation(energy.propulsiveMargin.id).dominant === 0);
  check("energy trend unknown without history",
    low.activation(energy.energyTrend.id).isUnknown());
  let trendOut = low;
  for (let tick = 1; tick <= 40; tick++) {
    trendOut = energy.observe(makeFrame(tick, energyInputs({
      altitude: 100 + tick * 0.2, airspeed: 30 })), frameId(`t-${tick}`));
  }
  check("climbing energy trend is a gain class",
    [3, 4].includes(trendOut.activation(energy.energyTrend.id).dominant));
}

section("ManeuverTensor: sequence context, windows, hysteresis, phase");
{
  const maneuver = new ManeuverTensor(DEFAULT_PROFILE);
  const straight = (tick: number): SensorFrame => makeFrame(tick, {
    pitch: 0, bank: 0, heading: 0, turn_coordinator: 0, vertical_speed: 0,
    airspeed: 38, altitude: 1500, throttle_position: 0.8 });
  const turning = (tick: number): SensorFrame => makeFrame(tick, {
    pitch: 0, bank: 0.35, heading: tick * 0.03, turn_coordinator: 0.4,
    vertical_speed: 0, airspeed: 38, altitude: 1500, throttle_position: 0.8 });

  let out = maneuver.observe(straight(0), frameId("m0"));
  check("initial straight flight -> straight pattern",
    out.activation(maneuver.maneuverPattern.id).dominant === 0);
  check("entry phase on a new pattern",
    out.activation(maneuver.patternPhase.id).dominant === 0);
  check("upright attitude regime",
    out.activation(maneuver.attitudeRegime.id).dominant === 0);
  check("vertical mode level",
    out.activation(maneuver.verticalMode.id).dominant === 1);

  // A brief turn shorter than the hysteresis must NOT switch the label.
  for (let tick = 1; tick <= 10; tick++) {
    out = maneuver.observe(turning(tick), frameId(`m-${tick}`));
  }
  check("brief turn within hysteresis does not flicker the pattern",
    out.activation(maneuver.maneuverPattern.id).dominant === 0);

  // Sustained right turn: switches after hysteresis, then develops/peaks.
  for (let tick = 11; tick <= 200; tick++) {
    out = maneuver.observe(turning(tick), frameId(`m-${tick}`));
  }
  check("sustained turn -> level turn pattern",
    out.activation(maneuver.maneuverPattern.id).dominant === 3);
  check("turn direction right",
    out.activation(maneuver.turnDirection.id).dominant === 2);
  check("turn severity moderate (1.2 std rate)",
    out.activation(maneuver.turnSeverity.id).dominant === 2);
  check("sustained pattern reaches peak phase",
    out.activation(maneuver.patternPhase.id).dominant === 2);

  // Exit: back to straight -> exit then completed. (The short window
  // keeps averaging turn samples for 0.6 s, then hysteresis, then exit.)
  for (let tick = 201; tick <= 268; tick++) {
    out = maneuver.observe(straight(tick), frameId(`m-${tick}`));
  }
  check("returning to straight enters exit phase",
    out.activation(maneuver.patternPhase.id).dominant === 3);
  for (let tick = 269; tick <= 400; tick++) {
    out = maneuver.observe(straight(tick), frameId(`m-${tick}`));
  }
  check("after exit window -> completed phase",
    out.activation(maneuver.patternPhase.id).dominant === 4);
  check("pattern back to straight",
    out.activation(maneuver.maneuverPattern.id).dominant === 0);
}

section("ManeuverTensor: frame loss and unknown sensors do not corrupt state");
{
  const maneuver = new ManeuverTensor(DEFAULT_PROFILE);
  const turn = (tick: number): SensorFrame => makeFrame(tick, {
    pitch: 0, bank: 0.5, heading: tick * 0.05, turn_coordinator: 0.8,
    vertical_speed: -3.0, airspeed: 40, altitude: 1500,
    throttle_position: 0.7 });
  for (let tick = 0; tick <= 60; tick++) {
    maneuver.observe(turn(tick), frameId(`g-${tick}`));
  }
  // Drop 30 frames (a gap of 0.6 s) then continue.
  let out = maneuver.observe(turn(91), frameId("g-91"));
  check("frame gap keeps a valid pattern classification",
    !out.activation(maneuver.maneuverPattern.id).isUnknown());
  check("steep descending turn recognised as spiral",
    out.activation(maneuver.maneuverPattern.id).dominant === 7);
  // Invalid attitude: unknown axes, confidence unavailable, no crash.
  const bad = makeFrame(92, { pitch: 0, bank: 0, heading: 0,
    turn_coordinator: 0, vertical_speed: 0 }, 0.02);
  const readings = new Map(bad.readings);
  readings.set("pitch", { ...readings.get("pitch")!, valid: false });
  const invalid = new SensorFrame(bad.episodeId, bad.frameId, bad.tick, bad.dt,
    readings);
  out = maneuver.observe(invalid, frameId("g-92"));
  check("invalid pitch -> pattern and phase unknown",
    out.activation(maneuver.maneuverPattern.id).isUnknown()
    && out.activation(maneuver.patternPhase.id).isUnknown());
  check("confidence drops with missing sensor",
    out.activation(maneuver.confidence.id).dominant < 3);
}

finish("brain-energy-maneuver.test");
