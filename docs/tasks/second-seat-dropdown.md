# second-seat-dropdown

## Goal

Execute the revised plan's Second Seat wording and options:

- Rename the second dropdown to **Second Seat** with 8 options for N = 4:
  `None`, `Instructor`, `Passenger`, `AI`, `Student 1..4`.
- PIC alone remains Pilot In Command (`Player`/`Instructor`/`AI`/`Student i`);
  Second Seat never takes the levers.
- Second Seat `Instructor` plots the deterministic instructor hand as the
  orange comparison line; `Passenger` and `None` show no orange line/band;
  `AI`/`Student i` fine-tune their own whole-model copy without controlling.
- Keep whole-model brains, PIC invariant, Drone Attack copy rules, Free Flight
  bounds/state machine, and pre-training table/accounting intact.

## Files

- `index.html`, `src/app/seating.ts`, `src/app/main.ts`,
  `src/app/school-show.ts`, `src/learning/school.ts`,
  `test/nexus-medium.test.ts`, `tools/` probes.

## Verification

- Node and web TypeScript builds clean.
- Full suite passes 378 checks through `nexus-medium.test`, stopping only on
  the documented pre-existing `brain-control-chart.test` takeoff-tracking
  failure.
