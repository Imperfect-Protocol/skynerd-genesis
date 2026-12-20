/** Tensor-map fuzzing smoke test: deterministic variants ranked by
 *  headless servo-line alignment. */
import { check, section, finish } from "./harness.js";
import {
  evaluateTensorMap, fuzzTensorMaps,
} from "../src/app/tensor-map-fuzz.js";
import { DEFAULT_TENSOR_MAP }
  from "../src/brain/tensors/tensor-map.js";

section("tensor map fuzzing evaluates and ranks deltified variants");
{
  const options = {
    seed: 7, candidates: 3, lesson: "takeoff", ticks: 160,
    passes: 2, epochs: 5,
  };
  const report = fuzzTensorMaps(options);
  check("fuzzer produces validated candidates and a best map",
    report.candidates.length >= 1
    && report.best !== null
    && report.candidates.every((candidate) =>
      candidate.map.version === "tensor-map-v1"
      && candidate.evaluation.samples > 0
      && candidate.evaluation.featureCount > 0
      && candidate.evaluation.controlAccuracy.length === 4
      && Number.isFinite(candidate.evaluation.minAccuracy)
      && Number.isFinite(candidate.evaluation.meanAccuracy)));
  check("candidates are ranked by worst-channel then mean accuracy",
    report.candidates.every((candidate, index) => index === 0
      || report.candidates[index - 1].evaluation.minAccuracy
        >= candidate.evaluation.minAccuracy));
  const again = fuzzTensorMaps(options);
  check("fuzzing is deterministic for the same seed",
    again.candidates.map((candidate) => candidate.id).join("|")
      === report.candidates.map((candidate) => candidate.id).join("|"));
  const baseline = evaluateTensorMap(DEFAULT_TENSOR_MAP, {
    ...options, passes: 1,
  });
  check("evaluator reports per-channel alignment for any map",
    baseline.controlLabels.join("|")
      === "Steering X|Steering Y|Rudder|Throttle"
    && baseline.controlAccuracy.every((value) =>
      value >= 0 && value <= 1));
}

finish("brain-tensor-map-fuzz.test");
