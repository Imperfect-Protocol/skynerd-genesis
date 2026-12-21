# Targeted Module Refactor

## Goal

Apply the engineering guidelines to high-impact, tangled modules in
`skynerd_genesis` without changing runtime behaviour or public module APIs.

## Current Behaviour

Several focused domain modules bundle multiple classes:

- `src/learning/pilot.ts` owns `InstructorHand`, `InstructorPilot`, and
  `AiPilot` plus their shared pilot contracts.
- `src/app/land.ts` owns the land-use plan and the `Flora` planting domain.
- `src/brain/adapters/fault-injection.ts` owns both sensor and actuator fault
  injectors.
- `src/brain/adapters/recorder.ts` owns episode recording, replay, and replay
  errors.

## Expected Result

Each class lives in a file named for the concept it owns. Compatibility
facades keep existing imports working:

- `learning/pilot.ts` re-exports the split pilot classes and contracts.
- `app/land.ts` re-exports `Flora` from `app/flora.ts`.
- `brain/adapters/fault-injection.ts` re-exports both injectors.
- `brain/adapters/recorder.ts` re-exports recorder and replay classes.

## Constraints

- Preserve all public exports and runtime behaviour.
- Do not modify sibling projects or `imperfect-graphics`.
- Keep verification green (`npm run build:node`, `npm run build:web`, `npm test`).

## Affected Areas

- `src/learning/pilot.ts` and new pilot modules
- `src/app/land.ts` and `src/app/flora.ts`
- `src/brain/adapters/fault-injection.ts` and new injector modules
- `src/brain/adapters/recorder.ts` and new recorder modules

## Verification

- `tsc -p tsconfig.json`
- `tsc -p tsconfig.web.json`
- `node tools/fix-graphics-imports.mjs`
- `node tools/test-run.mjs` — 893 checks passed
