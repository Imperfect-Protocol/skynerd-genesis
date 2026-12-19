/**
 * M1 contract tests: axis/cardinality/validity/normalization, sim-time
 * ordering, serialization round-trip and the `A x B -> C x D` notation.
 */
import { check, section, finish } from "./harness.js";
import { AxisSpec, AxisActivation, AxisSpecError } from "../src/brain/core/axis.js";
import { TensorSpec, AxisRef, TensorFrame } from "../src/brain/core/tensor.js";
import { axisId, tensorId, frameId, modelVersion } from "../src/brain/core/ids.js";
import { SimClock, FrameOrdering, SimTimeError } from "../src/brain/core/sim-time.js";
import { encodeSpec, decodeSpec, roundTrip, encodeFrame } from "../src/brain/core/serialize.js";

const pitchAxis = new AxisSpec(axisId("PitchClass"),
  ["strong nose-down", "nose-down", "slight down", "level", "slight up",
   "nose-up", "strong nose-up"],
  "Categorical", "ValidityMask", "rad");
const bankAxis = new AxisSpec(axisId("BankClass"),
  ["steep left", "moderate left", "shallow left", "wings level",
   "shallow right", "moderate right", "steep right"],
  "Categorical", "ValidityMask", "rad");
const headingAxis = new AxisSpec(axisId("HeadingSector"),
  Array.from({ length: 16 }, (_, i) => `sector ${i}`),
  "Cyclic", "ValidityMask", "rad", "world+north+X");
const hazardAxis = new AxisSpec(axisId("HazardClass"),
  ["nominal", "stall", "unknown"],
  "MultiLabel", "ExplicitUnknown");

section("axis cardinality and label order");
{
  check("cardinality equals label count",
    pitchAxis.cardinality === 7 && pitchAxis.label(3) === "level");
  let threw = false;
  try {
    new AxisSpec(axisId("Bad"), ["a", "a"], "Categorical", "ValidityMask");
  } catch (error) {
    threw = error instanceof AxisSpecError;
  }
  check("duplicate labels rejected", threw);
  check("categorical axes require normalization", pitchAxis.requiresNormalization);
  check("multi-label axes do not", !hazardAxis.requiresNormalization);
}

section("finite values, confidence range, normalization");
{
  const level = new Float64Array(7);
  level[3] = 1.0;
  const activation = AxisActivation.create(pitchAxis, level,
    { observedAtTick: 5 });
  check("valid one-hot accepted",
    activation.valid && activation.dominant === 3);
  let threw = false;
  try {
    AxisActivation.create(pitchAxis, [1, 2, 3, 4, 5, 6, NaN],
      { observedAtTick: 0 });
  } catch {
    threw = true;
  }
  check("NaN rejected", threw);
  threw = false;
  try {
    AxisActivation.create(pitchAxis, [1, 2, 3, 4, 5, 6, Infinity],
      { observedAtTick: 0 });
  } catch {
    threw = true;
  }
  check("Inf rejected", threw);
  threw = false;
  try {
    AxisActivation.create(pitchAxis, level, { observedAtTick: 0,
      confidence: 1.5 });
  } catch {
    threw = true;
  }
  check("out-of-range confidence rejected", threw);
  threw = false;
  try {
    AxisActivation.create(pitchAxis, [0.5, 0, 0, 0, 0, 0, 0],
      { observedAtTick: 0 });
  } catch {
    threw = true;
  }
  check("unnormalized categorical rejected", threw);
  const multi = AxisActivation.create(hazardAxis, [0.1, 0.9, 0.0],
    { observedAtTick: 0 });
  check("multi-label independent scores accepted without sum rule",
    multi.value(0) === 0.1 && multi.value(1) === 0.9);
}

section("unknown is distinct from zero");
{
  const zeroActivation = AxisActivation.create(hazardAxis, [0, 0, 0],
    { observedAtTick: 0, confidence: 0.9 });
  check("all-zero VALID multi-label activation is not unknown",
    zeroActivation.valid && !zeroActivation.isUnknown()
    && zeroActivation.dominant === -1);
  const unknown = AxisActivation.unknown(pitchAxis, 0, "unknown:sensor-drop");
  check("ValidityMask unknown is invalid with zero mass",
    !unknown.valid && unknown.isUnknown() && unknown.dominant === -1);
  const explicit = AxisActivation.unknown(hazardAxis, 0, "unknown:no-aoa");
  check("ExplicitUnknown carries full mass in the unknown slot",
    explicit.valid && explicit.isUnknown()
    && explicit.value(2) === 1.0 && explicit.dominant === 2);
  let threw = false;
  try {
    new AxisSpec(axisId("BadUnknown"), ["a", "b"], "Categorical",
      "ExplicitUnknown");
    AxisActivation.unknown(
      new AxisSpec(axisId("BadUnknown"), ["a", "b"], "Categorical",
        "ExplicitUnknown"), 0, "unknown:x");
  } catch {
    threw = true;
  }
  check("ExplicitUnknown policy requires an 'unknown' label", threw);
}

section("sim time: fixed dt, monotonic ticks, staleness");
{
  const clock = new SimClock(0.02);
  check("clock starts at tick 0", clock.tick === 0 && clock.simTime === 0.0);
  clock.advance();
  clock.advance(10);
  check("ticks advance and simTime follows (0.22 s)",
    clock.tick === 11 && Math.abs(clock.simTime - 0.22) < 1e-12);
  let threw = false;
  try {
    clock.advance(0);
  } catch (error) {
    threw = error instanceof SimTimeError;
  }
  check("non-positive advance rejected", threw);
  threw = false;
  try {
    new SimClock(-0.02);
  } catch {
    threw = true;
  }
  check("non-positive dt rejected", threw);

  const ordering = new FrameOrdering();
  ordering.accept(0);
  ordering.accept(5);
  threw = false;
  try {
    ordering.accept(3);
  } catch (error) {
    threw = error instanceof SimTimeError;
  }
  check("out-of-order frame rejected", threw);
  ordering.accept(5);
  check("duplicate tick accepted (non-decreasing)", true);
  check("staleness measured in sim seconds",
    FrameOrdering.isStale(0, 11, 0.2, 0.02)
    && !FrameOrdering.isStale(10, 11, 0.2, 0.02));
}

section("tensor spec: named axes, A x B -> C x D");
{
  const spec = new TensorSpec(tensorId("FlightTensor"),
    [new AxisRef(tensorId("SensorBus"), pitchAxis.id),
     new AxisRef(tensorId("SensorBus"), bankAxis.id)],
    [pitchAxis, bankAxis, headingAxis], "Encoder",
    modelVersion("flight-v1"));
  check("shape notation preserved",
    spec.shapeNotation === "PitchClass x BankClass -> PitchClass x BankClass x HeadingSector");
  check("spec round-trips with named axes",
    decodeSpec(encodeSpec(spec)).shapeNotation === spec.shapeNotation);

  const axes = new Map([
    [pitchAxis.id, AxisActivation.create(pitchAxis,
      [0, 0, 0, 1, 0, 0, 0], { observedAtTick: 4 })],
    [bankAxis.id, AxisActivation.create(bankAxis,
      [0, 0, 0, 1, 0, 0, 0], { observedAtTick: 4 })],
    [headingAxis.id, AxisActivation.create(headingAxis,
      (() => { const v = new Float64Array(16); v[0] = 1; return v; })(),
      { observedAtTick: 4 })],
  ]);
  const frame = TensorFrame.create(spec, frameId("f-1"), 4, axes);
  check("frame accepted with declared axes in order",
    frame.axisOrder.join(",") === "PitchClass,BankClass,HeadingSector");

  let threw = false;
  try {
    TensorFrame.create(spec, frameId("f-2"), 4,
      new Map([[pitchAxis.id, axes.get(pitchAxis.id)!]]));
  } catch {
    threw = true;
  }
  check("frame with missing axes rejected", threw);
  threw = false;
  try {
    TensorFrame.create(spec, frameId("f-3"), 4, new Map([
      [bankAxis.id, axes.get(bankAxis.id)!],
      [pitchAxis.id, axes.get(pitchAxis.id)!],
      [headingAxis.id, axes.get(headingAxis.id)!],
    ]));
  } catch {
    threw = true;
  }
  check("frame with permuted axis order rejected", threw);
  threw = false;
  try {
    TensorFrame.create(spec, frameId("f-4"), 4, new Map([
      [pitchAxis.id, AxisActivation.create(pitchAxis,
        [0, 0, 0, 1, 0, 0, 0], { observedAtTick: 9 })],
      [bankAxis.id, axes.get(bankAxis.id)!],
      [headingAxis.id, axes.get(headingAxis.id)!],
    ]));
  } catch {
    threw = true;
  }
  check("future-observed axis rejected", threw);
}

section("serialization round-trip without semantic loss");
{
  const spec = new TensorSpec(tensorId("EnergyTensor"),
    [new AxisRef(tensorId("FlightTensor"), pitchAxis.id)],
    [hazardAxis], "SparseAssociativeMap", modelVersion("energy-v1"));
  const activation = AxisActivation.unknown(hazardAxis, 7, "unknown:no-aoa");
  const frame = TensorFrame.create(spec, frameId("e-1"), 7,
    new Map([[hazardAxis.id, activation]]));
  const restored = roundTrip(frame);
  check("axis order preserved", restored.axisOrder.length === 1
    && restored.axisOrder[0] === hazardAxis.id);
  const restoredActivation = restored.activation(hazardAxis.id);
  check("values preserved", restoredActivation.value(2) === 1.0);
  check("validity preserved", restoredActivation.valid);
  check("explicit-unknown preserved", restoredActivation.isUnknown());
  check("confidence preserved", restoredActivation.confidence === 0.0);
  check("source ids preserved",
    restoredActivation.sourceIds[0] === "unknown:no-aoa");
  check("json is plain (no Float64Array leaks)",
    JSON.parse(JSON.stringify(encodeFrame(frame))).axes.length === 1);
}

finish("brain-contracts.test");
