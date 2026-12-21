/**
 * Fault injection layer (M11) — compatibility facade.
 *
 * Explicit, deterministic sensor and actuator faults for robustness
 * testing. This is a TEST/CAMPAIGN layer, never part of the nominal
 * runtime path.
 */
export {
  SensorFaultInjector,
  type SensorFaultConfig,
} from "./sensor-fault-injector.js";
export {
  ActuatorFaultInjector,
  type ActuatorFaultConfig,
} from "./actuator-fault-injector.js";
