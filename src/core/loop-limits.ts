/**
 * Explicit global loop bounds for physics, AI, collision and tooling.
 *
 * Every variable-length / retry / drain loop in these paths must carry one
 * of these guards directly in its loop header so malformed state can never
 * spin forever. The values are safety ceilings: normal execution stays far
 * below them, and the docs explain the normal maximum vs safety margin for
 * each bound (see docs/documentation/02-flight-physics-of-skynerd.md).
 */

/** TensorNetwork.pump() cascade sweep cap. */
export const MAX_TENSOR_PUMP_STEPS = 64;

/** PlanExecutor.step() leg-loop cap. */
export const MAX_PLAN_EXECUTOR_STEPS = 64;

/** Angle-wrap loop cap (guardian, HUD delta, cockpit heading tape). */
export const MAX_ANGLE_WRAP_STEPS = 4;

/** FlapActuator.command() notch-reduction cap (4 detents). */
export const MAX_FLAP_NOTCH_STEPS = 4;

/** Headless exam flight tick ceiling (10,000 simulated seconds at 100 Hz). */
export const MAX_HEADLESS_FLIGHT_TICKS = 1_000_000;

/** SchoolSession.runToCompletion() total flight ceiling. */
export const MAX_SESSION_FLIGHTS = 10_000;

/** SchoolSession.runToCompletion() per-flight tick ceiling. */
export const MAX_SESSION_FLIGHT_TICKS = 1_000_000;

/** GeneticClassroom.advanceChunk() iteration ceiling per wall-clock slice. */
export const MAX_GENETIC_CHUNK_STEPS = 100_000;

/** GeneticClassroom.breed() distinct-parent retry ceiling. */
export const MAX_GENETIC_PARENT_RETRIES = 64;

/** NumpyPcg64 rejection-sampling attempt ceiling. */
export const MAX_RNG_REJECTION_ATTEMPTS = 1024;

/** NumpyPcg64.permutation() masked-draw retry ceiling. */
export const MAX_RNG_PERMUTATION_RETRIES = 64;

/** NumpyPcg64.choice() linear-probe step ceiling. */
export const MAX_RNG_LINEAR_PROBE_STEPS = 4096;

/** GpuTensorEngine.drain() async-wait iteration ceiling. */
export const MAX_GPU_DRAIN_WAIT_STEPS = 100_000;

/** GpuTensorEngine.pump() queue-iteration ceiling. */
export const MAX_GPU_PUMP_ITERATIONS = 100_000;

/** GpuTensorEngine batch budget allocation iteration ceiling. */
export const MAX_GPU_BUDGET_ITERATIONS = 100_000;

/** GpuTensorEngine.takeFromClient() take-iteration ceiling. */
export const MAX_GPU_TAKE_ITERATIONS = 100_000;

/** Flora near-query grid row/cell dimension ceiling. */
export const MAX_FLORA_GRID_ROWS = 64;

/** Flora near-query total grid cell ceiling. */
export const MAX_FLORA_GRID_CELLS = 4096;

/** Ground renderer terrain ray-march step ceiling. */
export const MAX_GROUND_RAY_MARCH_STEPS = 100_000;

/** Ground renderer shadow visibility ray step ceiling. */
export const MAX_GROUND_VISIBILITY_RAY_STEPS = 256;

/** Lens-flare terrain ray-march step ceiling. */
export const MAX_LENS_FLARE_RAY_STEPS = 1024;

/** Pretraining worker chunk iteration ceiling. */
export const MAX_PRETRAIN_CHUNK_STEPS = 100_000;

/** PretrainOrchestrator parent-selection retry ceiling. */
export const MAX_PRETRAIN_PARENT_RETRIES = 64;

/** Main boot training loop iteration ceiling. */
export const MAX_BOOT_TRAINING_ITERATIONS = 100_000;
