/**
 * Deltifying tensor architecture: every learned input is a difference
 * A(t)-B(t), A(t)-A(t-1) or A(t)-B(t-1); a rule is `A-B > C -> K`.
 */
import { check, section, finish } from "./harness.js";
import {
  DeltaRuleTensor, Deltifier, crossChannelTerms, temporalTerms,
  temporalCrossTerms, temporalPairTerms, goalDeltaTerms,
  temporalGoalTerms,
} from "../src/brain/tensors/delta.js";
import { frameId } from "../src/brain/core/ids.js";

section("delta term construction covers all three relational forms");
{
  const cross = crossChannelTerms(["pitch", "bank", "alt"]);
  const temporal = temporalTerms(["pitch", "bank"], 1);
  const crossTime = temporalCrossTerms(["pitch"], ["bank"], 1);
  const pairs = temporalPairTerms([["pitch", "bank"]], 1);
  check("same-time cross-channel terms are unordered pairs A-B",
    cross.length === 3
    && cross.some((term) => term.id === "pitch-bank" && term.lagTicks === 0)
    && cross.some((term) => term.id === "pitch-alt")
    && cross.some((term) => term.id === "bank-alt"));
  check("temporal same-channel terms are A(t)-A(t-lag)",
    temporal.length === 2
    && temporal[0].id === "pitch-pitch@1"
    && temporal[0].left === "pitch" && temporal[0].right === "pitch"
    && temporal[0].lagTicks === 1);
  check("cross-time different-reading terms are A(t)-B(t-lag)",
    crossTime.length === 1
    && crossTime[0].id === "pitch-bank@1"
    && crossTime[0].left === "pitch" && crossTime[0].right === "bank"
    && crossTime[0].lagTicks === 1
    && pairs[0].id === crossTime[0].id);
}

section("deltifier computes differences and keeps unknown honest");
{
  const terms = [
    ...crossChannelTerms(["a", "b"]),
    ...temporalTerms(["a"], 1),
    ...temporalCrossTerms(["a"], ["b"], 1),
  ];
  const deltifier = new Deltifier(terms);
  const first = deltifier.observe(10, { a: 2.0, b: 0.5 });
  check("first sample has cross-channel deltas",
    first.value("a-b") === 1.5
    && first.value("a-a@1") === null
    && first.value("a-b@1") === null);
  const second = deltifier.observe(11, { a: 2.3, b: 0.4 });
  const secondSame = second.value("a-a@1") ?? NaN;
  const secondCross = second.value("a-b@1") ?? NaN;
  const secondNow = second.value("a-b") ?? NaN;
  check("next tick yields same-channel and cross-time deltas",
    Math.abs(secondSame - 0.3) < 1e-12
    && Math.abs(secondCross - (2.3 - 0.5)) < 1e-12
    && Math.abs(secondNow - 1.9) < 1e-12);
  const shifted = new Deltifier(terms);
  shifted.observe(10, { a: 12.0, b: 10.5 });
  const shiftedSecond = shifted.observe(11, { a: 12.3, b: 10.4 });
  const shiftedNow = shiftedSecond.value("a-b") ?? NaN;
  const shiftedSame = shiftedSecond.value("a-a@1") ?? NaN;
  const shiftedCross = shiftedSecond.value("a-b@1") ?? NaN;
  check("adding a constant to every channel leaves deltas invariant",
    Math.abs(shiftedNow - secondNow) < 1e-12
    && Math.abs(shiftedSame - secondSame) < 1e-12
    && Math.abs(shiftedCross - secondCross) < 1e-12);
  const gap = deltifier.observe(13, { a: 3.0, b: 0.5 });
  check("a tick gap makes temporal terms explicitly unknown",
    gap.value("a-a@1") === null && gap.value("a-b@1") === null
    && gap.value("a-b") === 2.5);
  const invalid = deltifier.observe(14, { a: null, b: 0.5 });
  check("a missing side produces an unknown delta, not zero",
    invalid.value("a-b") === null && invalid.has("a-b") === false);
}

section("goal deltas are distinct from internal system deltas");
{
  const goal = goalDeltaTerms(
    ["pitch", "control_throttle"], ["goal_pitch", "goal_throttle"]);
  const goalTemporal = temporalGoalTerms(["goal_pitch"], 1);
  const internal = crossChannelTerms(["pitch", "bank"]);
  check("goal delta terms compare actual with desired parameters",
    goal.length === 2
    && goal.every((term) => term.group === "goal")
    && goal[0].id === "pitch-goal_pitch"
    && goal[0].left === "pitch" && goal[0].right === "goal_pitch"
    && goal[1].id === "control_throttle-goal_throttle");
  check("goal temporal terms track changes of the desired parameters",
    goalTemporal.length === 1
    && goalTemporal[0].id === "goal_pitch-goal_pitch@1"
    && goalTemporal[0].group === "goal");
  check("internal deltas remain separate from goal deltas",
    internal.every((term) => term.group === undefined));
  const terms = [...goal, ...goalTemporal, ...internal];
  const deltifier = new Deltifier(terms);
  deltifier.observe(0, {
    pitch: 0.2, bank: 0.1, control_throttle: 0.3,
    goal_pitch: 0.5, goal_throttle: 0.6,
  });
  const second = deltifier.observe(1, {
    pitch: 0.25, bank: 0.1, control_throttle: 0.4,
    goal_pitch: 0.4, goal_throttle: 0.6,
  });
  check("deltifier evaluates actual-goal and goal-change deltas",
    Math.abs((second.value("pitch-goal_pitch") ?? NaN) - (0.25 - 0.4))
      < 1e-12
    && Math.abs((second.value("control_throttle-goal_throttle") ?? NaN)
      - (0.4 - 0.6)) < 1e-12
    && Math.abs((second.value("goal_pitch-goal_pitch@1") ?? NaN)
      - (0.4 - 0.5)) < 1e-12
    && Math.abs((second.value("pitch-bank") ?? NaN) - 0.15) < 1e-12);
}

section("delta rules implement `when A - B > C then output K`");
{
  const terms = crossChannelTerms(["pitch", "bank"]);
  const rules = [
    { id: "bank-right", termId: "pitch-bank", threshold: 0.2,
      output: "turn-right" },
    { id: "bank-left", termId: "pitch-bank", threshold: 0.0,
      output: "not-firing-when-negative" },
  ];
  const deltifier = new Deltifier(terms, rules);
  const fire = deltifier.observe(0, { pitch: 0.5, bank: 0.1 });
  check("delta above threshold fires the rule and emits K",
    fire.fires(rules[0]) === true && fire.output() === "turn-right");
  const quiet = deltifier.observe(1, { pitch: 0.1, bank: 0.5 });
  check("delta below threshold does not fire",
    quiet.fires(rules[0]) === false && quiet.output() === null);
  const unknown = deltifier.observe(2, { pitch: null, bank: 0.5 });
  check("unknown delta has no rule output",
    unknown.fires(rules[0]) === null && unknown.output() === null);

  const tensor = new DeltaRuleTensor(["pitch", "bank"], terms, rules,
    "TemporalTensor");
  const frame = tensor.observeValues(3, { pitch: 0.5, bank: 0.1 },
    frameId("delta-rule-test"));
  const axis = frame.activation(tensor.rulesAxis.id);
  check("DeltaRuleTensor emits a named-axis tensor frame",
    frame.spec.shapeNotation.includes("->")
    && tensor.rulesAxis.kind === "MultiLabel"
    && tensor.rulesAxis.cardinality === 2
    && axis.valid && !axis.isUnknown()
    && axis.value(0) > 0.9 && axis.value(1) > 0.9
    && axis.confidence === 1.0);
  const noEvidence = tensor.observeValues(4, { pitch: null, bank: 0.1 },
    frameId("delta-rule-unknown"));
  check("DeltaRuleTensor marks missing evidence as unknown confidence",
    noEvidence.activation(tensor.confidence.id).dominant === 0
    && noEvidence.activation(tensor.confidence.id).confidence === 0.0);
}

finish("brain-delta.test");
