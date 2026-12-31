/**
 * Unit tests for the panel's conversion laws (src/app/units.ts): the
 * cockpit's mph / x100 fpm / feet / RPM readings are fixed display law,
 * not up for drift.
 */
import { mphOf, vsHundredsOf, altFtOf, rpmOf, FULL_THROTTLE_RPM,
  IDLE_RPM, rpmBarLitCount,
} from "../src/app/units.js";
import { check, finish, section } from "./harness.js";

section("cockpit units (panel law)");
{
  check("cruise 38 m/s reads 85 mph", mphOf(38.0) === 85.00372);
  check("trim throttle 0.15 reads 1000 rpm", rpmOf(0.15) === 1000.0);
  check("cruise throttle 0.8 reads 2300 rpm", rpmOf(0.8) === 2300.0);
  check("closed throttle reads 700 rpm idle", rpmOf(0.0) === IDLE_RPM);
  check("idle throttle reads exactly 1 bar and full reads all 14",
    rpmOf(0.0) === 700 && rpmOf(0.8) === 2300
    && rpmOf(1.0) === FULL_THROTTLE_RPM);
  check("engine off reads 0 rpm", rpmOf(0.8, false) === 0.0);
  check("RPM bar lights exactly one bar at idle and all 14 at full",
    rpmBarLitCount(0.0) === 1
    && rpmBarLitCount(1.0) === 14
    && rpmBarLitCount(0.5) > 1 && rpmBarLitCount(0.5) < 14
    && rpmBarLitCount(0.0, false) === 0);
  check("full throttle reads 2700 rpm", rpmOf(1.0) === FULL_THROTTLE_RPM);
  check("1 m/s climb reads 1.9685 x100 fpm",
        Math.abs(vsHundredsOf(1.0) - 1.968504) < 1e-6);
  check("50 m altitude reads 164.042 ft", Math.abs(altFtOf(50.0) - 164.042) < 1e-3);
}

finish("units.test");
