# Worklog

## engineering-guidelines

- **Who:** Nexus Auto
- **Started:** 2026-12-21
- **Status:** Done
- **Details:** [docs/tasks/engineering-guidelines.md](engineering-guidelines.md)
- **Completed:** 2026-12-21
- **Summary:** Added root engineering guidelines and applied task bookkeeping and README hygiene to `skynerd_genesis`.

## targeted-module-refactor

- **Who:** Nexus Auto
- **Started:** 2026-12-21
- **Status:** Done
- **Details:** [docs/tasks/targeted-module-refactor.md](targeted-module-refactor.md)
- **Completed:** 2026-12-21
- **Summary:** Split pilots, flora, fault injectors, and episode recorder/replay into focused one-class-per-file modules with compatibility facades; all 893 checks pass.

## contributing-and-agents

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-23
- **Status:** Done
- **Details:** [docs/tasks/contributing-and-agents.md](contributing-and-agents.md)
- **Completed:** 2026-12-23
- **Summary:** Added root CONTRIBUTING.md and AGENTS.md adapted to the standalone skynerd-genesis repository, its submodule, deterministic fixtures, task bookkeeping, and verification commands.

## correct-aileron-stall-and-spin

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-23
- **Status:** Done
- **Details:** [docs/tasks/correct-aileron-stall-and-spin.md](correct-aileron-stall-and-spin.md)
- **Completed:** 2026-12-23
- **Summary:** Corrected independent lifting-surface AoA/stall forces, Euler angular dynamics and rudder recovery; physics checks pass, one AI tracking check fails pending retraining.

## fix-pitch-teleport

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-23
- **Status:** Done
- **Details:** [docs/tasks/fix-pitch-teleport.md](fix-pitch-teleport.md)
- **Completed:** 2026-12-23
- **Summary:** Removed the quaternion snap and replaced it with a pitch-rate limiter; pitch is continuous through the ±30° envelope, 325 checks pass.

## player-trim-keys

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-23
- **Status:** Done
- **Details:** [docs/tasks/player-trim-keys.md](player-trim-keys.md)
- **Completed:** 2026-12-23
- **Summary:** Added D/E persistent elevator trim and a cockpit trim gauge; trim regression tests pass.

---

© 2026 Sadhbh Code, Imperfect Protocol, and contributors.

## pluggable-physics-models

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-23
- **Status:** In progress
- **Details:** [docs/tasks/pluggable-physics-models.md](pluggable-physics-models.md)

## no-ai-player-mode

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-23
- **Status:** Done
- **Details:** [docs/tasks/no-ai-player-mode.md](no-ai-player-mode.md)
- **Completed:** 2026-12-23
- **Summary:** Added `?no_ai=1` (player-only, no weights/training/tensors, plots kept); traced boot hang to `prepareLesson`'s unbounded takeoff demo loop under corrected rigid-sum physics.

## paused-gpu-rendering

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-23
- **Status:** In progress
- **Details:** [docs/tasks/paused-gpu-rendering.md](paused-gpu-rendering.md)

## paired-control-surface-aoa-plots

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-23
- **Status:** In progress
- **Details:** [docs/tasks/paired-control-surface-aoa-plots.md](paired-control-surface-aoa-plots.md)
