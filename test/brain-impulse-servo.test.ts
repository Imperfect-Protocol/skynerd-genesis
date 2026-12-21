/** Force-input / impulse servo: zero force holds, pull/push integrate,
 *  limits/rates hold, and external tactile disturbances are corrected. */
import { check, section, finish } from "./harness.js";
import { ImpulseServo } from "../src/brain/learning/impulse-servo.js";
import { DEFAULT_TENSOR_MAP } from "../src/brain/tensors/tensor-map.js";

section("force-input servo holds on zero and integrates impulses");
{
  const servo = new ImpulseServo({
    limits: [[-0.35, 0.35], [-0.35, 0.35], [-0.35, 0.35], [0, 1]],
    maxSurfaceRateRadS: 0.25,
    maxThrottleRatePerS: 0.25,
  });
  check("starts at neutral", servo.position(1) === 0);
  const held = servo.step([0, 0, 0, 0], 0.02);
  check("zero force is a hold, not a return to neutral",
    held[1] === 0 && servo.position(1) === 0);
  servo.step([0, 1, 0, 0], 0.02);
  const pulled = servo.position(1);
  check("pull force integrates the yoke up at the bounded rate",
    Math.abs(pulled - 0.005) < 1e-12);
  servo.step([0, 0, 0, 0], 0.02);
  servo.step([0, 0, 0, 0], 0.02);
  check("yoke stays pulled after the pull impulse stops",
    Math.abs(servo.position(1) - pulled) < 1e-12);
  servo.step([0, -1, 0, 0], 0.02);
  check("only an opposite (push) force moves the yoke back",
    Math.abs(servo.position(1) - (pulled - 0.005)) < 1e-12);
  check("the default tensor map declares force semantics",
    DEFAULT_TENSOR_MAP.actuator.outputSemantics === "force"
    && DEFAULT_TENSOR_MAP.actuator.holdOnZero === true
    && DEFAULT_TENSOR_MAP.actuator.tactileFeedback === "delta");
}

section("tactile disturbance creates a difference the brain must correct");
{
  const servo = new ImpulseServo({
    limits: [[-0.35, 0.35], [-0.35, 0.35], [-0.35, 0.35], [0, 1]],
    maxSurfaceRateRadS: 0.25,
    maxThrottleRatePerS: 0.25,
  });
  servo.step([0, 1, 0, 0], 0.02);
  const pulled = servo.position(1);
  // Wind pushes the yoke back: external disturbance, no servo force.
  servo.disturb([0, -0.05, 0, 0]);
  const disturbed = servo.position(1);
  check("external tactile disturbance moves the lever",
    Math.abs(disturbed - (pulled - 0.05)) < 1e-12);
  servo.step([0, 0, 0, 0], 0.02);
  check("without a correction the disturbed lever holds its new position",
    Math.abs(servo.position(1) - disturbed) < 1e-12);
  // The brain feels the push delta and sends a pull force back.
  servo.step([0, 1, 0, 0], 0.02);
  check("a corrective pull force moves the lever back toward the goal",
    servo.position(1) > disturbed);
  let limit = servo.levers;
  for (let index = 0; index < 200; index++) {
    limit = servo.step([0, 100, 0, 0], 0.02);
  }
  check("mechanical limits clamp the integrated lever",
    limit[1] === 0.35);
}

finish("brain-impulse-servo.test");
