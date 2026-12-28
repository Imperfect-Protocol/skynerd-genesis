# corrections-csv-row-major-recorder

## Goal

Implement T14/T21: CSV-only correction download (all runs flattened, Student
whole-model snapshots + pristine AI metadata in documented CSV columns) and
fix the CorrectionRecorder hot path with fixed-size typed row arrays and an
O(1) active metadata accessor.

## Changes

- CorrectionRecorder stores each run's rows as a list of fixed-size
  `Float64Array` rows (`CORRECTION_ROW_LAYOUT`, stride 71) with ring
  eviction per run; `record()` fills one row O(1), no deep clone; active
  metadata is O(1) via `activeRunMetadata`.
- `runs`/`activeRun`/`snapshot`/`buildCorrectionExport` materialize
  `CorrectionRow` objects only on export/tests.
- CSV-only serializer `correctionsCsv`: run metadata columns + fixed row
  columns flattened across all runs; `studentSnapshots`, `aiSnapshot` and
  `pretraining` JSON columns populated on the first data row only.
- Filename `skynerd-corrections-<timestamp>.csv`; download does not clear.
- Updated school-show hot path to use `activeRunMetadata`, docs, and tests.

## Acceptance

- CSV header/columns/escaping/multi-run/student snapshot tests pass.
- Fixed row-array round-trip covers all fields incl. per-surface maps and
  nullable gustWind; capacity/eviction/dropped accounting works.
- Hot-path metadata access does not scan/clone rows.
