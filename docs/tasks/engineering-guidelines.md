# Engineering Guidelines Overhaul

## Goal

Bring `skynerd_genesis` into line with the repository engineering guidelines:
consistent task bookkeeping, README hygiene, and a documented verification
contract.

## Current Behaviour

- The repository had no root `AGENTS.md` or `CONTRIBUTING.md`.
- `skynerd_genesis` had no `docs/tasks/WORK.md` task log.
- `skynerd_genesis/README.md` referenced a sibling project for fixture
  regeneration and had no copyright footer.

## Expected Result

- Root `AGENTS.md` and `CONTRIBUTING.md` describe the shared engineering rules.
- `skynerd_genesis/docs/tasks/` records this task with a goal, affected areas,
  status, and completion summary.
- `skynerd_genesis/README.md` reflects only this folder and ends with the
  required copyright footer.

## Constraints

- Project changes stay inside `skynerd_genesis`; root guideline files are the
  only files created outside it.

## Affected Areas

- `AGENTS.md` (repository root)
- `CONTRIBUTING.md` (repository root)
- `skynerd_genesis/README.md`
- `skynerd_genesis/docs/tasks/WORK.md`
- `skynerd_genesis/docs/tasks/engineering-guidelines.md`
