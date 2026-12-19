# ADR-004: Configuration — profile objects reading frozen constants

**Status:** Accepted  
**Context:** Plan §4.6 requires aircraft/simulator profiles (class centres,
thresholds, envelope, windows, recovery profiles). Current thresholds are
hard-coded TS constants frozen for Python parity.

**Decision:** `src/brain/config/profile.ts` defines an `AircraftProfile`
with explicit values (documented as synthetic battle-C172 model constants,
never POH limits), defaulting to the same numbers the frozen code uses and
overridable per experiment. Generic tensor code never hard-codes physical
thresholds. The config loader fails closed when a value required by the
selected mode is missing.

**Consequence:** Experiments can vary profiles without touching frozen
modules; every profile carries a version hash for reproducible runs.
