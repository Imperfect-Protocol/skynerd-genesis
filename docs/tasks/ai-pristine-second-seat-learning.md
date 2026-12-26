# ai-pristine-second-seat-learning

## Goal

Clarify and enforce the final plan wording:

- `AI` (instance 0) is permanently pristine: no pre-training, GA, or live-flight
  weight updates even when selected as `PIC` or `Second Seat`.
- `Second Seat = AI` is comparison-only: it proposes controls for the orange
  plot from the pristine snapshot but never learns.
- `Second Seat = Student i` learns continuously from the PIC's actual lever
  commands while PIC remains in full control; its updates persist in
  `students[i - 1]`.
- `Instructor`/`Passenger`/`None` Second Seat update no weights.

## Files

- `src/app/school-show.ts` (`buildSecondSeat` AI comparison-only path)
- `src/learning/school.ts` (Student Second Seat learning signal from PIC
  commands)
- `test/nexus-medium.test.ts` (AI pristine check as Second Seat)

## Verification

- Node and web TypeScript builds clean.
- Full suite passes 386 checks through `nexus-medium.test`, stopping only on
  the documented pre-existing `brain-control-chart.test` takeoff-tracking
  failure.
