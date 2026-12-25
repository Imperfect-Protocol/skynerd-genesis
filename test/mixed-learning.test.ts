/**
 * THE MIXED LEARNING — backpropagation + Hebbian across all eight
 * tensors: the fired trace records what each tensor had active, the
 * generalized reinforcement promotes it on a good outcome and cancels
 * it on a bad one (the anti-Hebbian noise cancellation), the error
 * wave's hops attenuate multiplicatively (the weighted negated
 * difference), and the solo AI learns from its twin instructor too.
 */
import { check, section, finish } from "./harness.js";
import { NumpyPcg64 } from "../src/core/rng.js";
import { RNG0_STATE, RNG0_INC } from "../src/learning/school.js";
import {
  ServoPolicy, TensorNetwork, GOAL_FREE_FLIGHT, ACTION_HOLD,
} from "../src/learning/servo-tensor.js";
import { AiPilot } from "../src/learning/ai-pilot.js";
import { FlightSchool } from "../src/learning/school.js";
import { FlightInstruments } from "../src/learning/instruments.js";
import { TRIM_SPEED } from "../src/learning/flight.js";
import type { PilotSighting } from "../src/learning/pilot-contracts.js";
import type { SenseReading } from "../src/learning/instruments.js";
import type { RigidBody } from "../src/physics/rigid-body.js";

section("the fired trace + the Hebbian reinforcement (all 8 tensors)");
{
  const school = new FlightSchool(new FlightInstruments(TRIM_SPEED));
  const lesson = school.lessons.get("level_cruise")
    ?? [...school.lessons.values()][0];
  const body = lesson.spawn();
  const sense = school.instruments.senseReading(
    body, Float64Array.of(0.0, 0.0, 0.0, 0.7));
  const rng = new NumpyPcg64(RNG0_STATE, RNG0_INC);
  const policy = new ServoPolicy();
  policy.installPriors(0, rng);
  const net = new TensorNetwork(policy, 0, rng);
  net.decide(GOAL_FREE_FLIGHT, sense, null, rng);   // the servo warms up
  const decision = net.decide(GOAL_FREE_FLIGHT, sense, null, rng);
  const trace = decision.trace;
  check("the trace carries all eight tensors' observations",
    decision.acted && trace.goalKey.length === 5
    && trace.servoKey.length === 6
    && trace.sensorKeys.length === 4
    && trace.sensorKeys.every((key) => key.length > 0)
    && trace.leftWireKeys.length > 1 && trace.rightWireKeys.length > 1);

  // The traced cells' masses before any reinforcement.
  const servoCell: number[] | null = (() => {
    if (trace.servoActions === null) {
      return null;
    }
    for (const [channel, level] of
         ServoPolicy.changedChannels(trace.servoActions)) {
      return [...trace.servoKey, channel, level];
    }
    return null;
  })();
  const before = {
    sensor: trace.sensorKeys.map((key, i) =>
      policy.sensorTensorOf(i).recall(key)),
    goal: policy.goalTensor.recall(trace.goalKey),
    left: policy.leftSkillTensor.recall(trace.leftWireKeys[0]),
    right: policy.rightSkillTensor.recall(trace.rightWireKeys[0]),
    servo: servoCell === null
      ? null : policy.servoTensor.recall(servoCell),
  };

  // THE HEBBIAN PROMOTE: a good outcome strengthens every traced cell.
  policy.reinforce([trace], 1.0, 3);
  const afterGood = {
    sensor: trace.sensorKeys.map((key, i) =>
      policy.sensorTensorOf(i).recall(key)),
    goal: policy.goalTensor.recall(trace.goalKey),
    left: policy.leftSkillTensor.recall(trace.leftWireKeys[0]),
    right: policy.rightSkillTensor.recall(trace.rightWireKeys[0]),
    servo: servoCell === null
      ? null : policy.servoTensor.recall(servoCell),
  };
  check("a positive reward strengthens the sensors, the goal, " +
      "both panels and the servo",
    before.sensor.every((v, i) => v < afterGood.sensor[i])
    && before.goal < afterGood.goal
    && before.left < afterGood.left
    && before.right < afterGood.right
    && (before.servo === null || before.servo < (afterGood.servo ?? 0.0)));

  // THE ANTI-HEBBIAN CANCEL: a bad outcome weakens the same cells.
  policy.reinforce([trace], -3.0, 4);
  const afterBad = {
    sensor: trace.sensorKeys.map((key, i) =>
      policy.sensorTensorOf(i).recall(key)),
    goal: policy.goalTensor.recall(trace.goalKey),
    left: policy.leftSkillTensor.recall(trace.leftWireKeys[0]),
  };
  check("a negative reward weakens what fired (the noise cancellation)",
    afterGood.sensor.every((v, i) => v > afterBad.sensor[i])
    && afterGood.goal > afterBad.goal
    && afterGood.left > afterBad.left);

  // The eligibility decay: within one reinforcement, the NEWER
  // decision's cell earns strictly more than the older one's (the
  // recall's fuzzy ±1-bin neighbors overlap here, so the honest
  // comparison is newer > older, both above the untouched baseline).
  const secondSense = school.instruments.senseReading(
    body, Float64Array.of(0.0, 0.0, 0.0, 0.8));
  const decayed = new ServoPolicy();
  decayed.installPriors(0, rng);
  const net2 = new TensorNetwork(decayed, 0, rng);
  const d1 = net2.decide(GOAL_FREE_FLIGHT, sense, null, rng);
  const d2 = net2.decide(GOAL_FREE_FLIGHT, secondSense, null, rng);
  check("two situations make two distinct traces",
    JSON.stringify(d1.trace.goalKey) !== JSON.stringify(d2.trace.goalKey));
  const fresh = decayed.goalTensor.recall(d1.trace.goalKey);
  decayed.reinforce([d1.trace, d2.trace], 1.0, 5);
  const older = decayed.goalTensor.recall(d1.trace.goalKey);
  const newer = decayed.goalTensor.recall(d2.trace.goalKey);
  check("an older decision's credit decays (the eligibility window)",
    newer > older && older > fresh);
}

section("the error wave's size + multiplicative attenuation");
{
  const rng = new NumpyPcg64(RNG0_STATE + 5n, RNG0_INC);
  const policy = new ServoPolicy();
  policy.installPriors(0, rng);
  const net = new TensorNetwork(policy, 0, rng);
  const sense: SenseReading = {
    location: [914.4, 0.0],
    energy: [914.4, 36.0, 0.0, 0.0, 2100.0],
    flight: [0.0, 36.0, 0.0, 0.0, 0.0],
    controls: [0.0, 0.0, 0.0, 0.7],
  };
  const decision = net.decide(GOAL_FREE_FLIGHT, sense, null, rng);
  // Teaching the student its own decision: zero error, nothing taught.
  const own = net.teach(decision.elementId, decision.actions, 1);
  check("teaching the student its own decision is a zero error",
    own === 0.0);
  // Teaching the OPPOSITE levers: a large error, returned.
  const far = Int32Array.from({ length: 4 }, (_, c) => {
    const held = decision.actions[c];
    return held === ACTION_HOLD ? 0 : (held === 0 ? 1 : 0);
  });
  const wrong = net.teach(decision.elementId, far, 2);
  check("a deviating instructor teaches a positive error",
    wrong > 0.0 && wrong <= 1.0);
}

section("the solo AI learns from its twin (mixed learning in flight)");
{
  const school = new FlightSchool(new FlightInstruments(TRIM_SPEED));
  const lesson = school.lessons.get("level_cruise")
    ?? [...school.lessons.values()][0];
  const body: RigidBody = lesson.spawn();
  const controls = Float64Array.of(0.0, 0.0, 0.0, 0.7);
  const sense = school.instruments.senseReading(body, controls);

  const fly = (teach: boolean): string => {
    const ai = new AiPilot({
      seedRng: new NumpyPcg64(RNG0_STATE + 7n, RNG0_INC),
      spring: (commands) => commands,
    });
    ai.installPriors(0, new NumpyPcg64(RNG0_STATE + 9n, RNG0_INC));
    const teaching = teach
      ? { elementId: 0, actions: Int32Array.of(-1, 1, -1, -1) }
      : null;
    for (let tick = 0; tick < 200; tick += 20) {
      const sighting: PilotSighting = {
        dt: 0.01, tick, body, groundM: 0.0, cursor: null,
        sense, teaching, epoch: 1, goalId: GOAL_FREE_FLIGHT,
        candidates: null,
      };
      ai.step(sighting, Float64Array.of(0.0, 0.0, 0.0, 0.7));
    }
    const snapshot = ai.extract();
    return JSON.stringify([...snapshot.servo.values.entries()]
      .map(([k, v]) => [k, [...v]]))
      + JSON.stringify([...snapshot.goal.values.entries()]
        .map(([k, v]) => [k, [...v]]));
  };
  const taught = fly(true);
  const untouched = fly(false);
  check("a solo AI taught by its twin ends with a different brain " +
      "than one nobody taught",
    taught !== untouched);
}

finish("mixed learning (backprop + Hebbian)");
