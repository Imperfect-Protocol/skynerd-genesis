# SKYNERD Genesis Engineering

> This file is to be read by AI coding agents and humans before contributing to this repository.

## Ethos

We are research engineers and systems architects. We try new things deliberately while keeping working systems stable. Code must be organised, clean, simple, and pleasant to read — a work of art.

## Architecture & Design

- Apply SOLID principles to every module, class, and boundary.
- Use Gang of Four patterns where they earn their place; name the pattern and avoid pattern theatre.
- One class per file, named for the concept it owns.
- Organise source directories by functional area and architectural layer:
  - Technical layers: `src/core/`, `src/brain/` (`core`, `tensors`, `learning`, `gpu`, `adapters`, `evaluation`, `config`).
  - Functional game domains: `src/app/`, `src/learning/`, `src/physics/`.
  - Tooling and verification: `tools/`, `test/`, `reference/`.
- Keep pure, deterministic simulation and tensor logic separate from rendering, UI, tooling, and I/O.
- Preserve public module APIs and compatibility facades when refactoring.
- `imperfect-graphics/` is a git submodule. Keep it pinned and leave it unchanged unless the task explicitly targets that submodule.

## Code Craft

- Prefer the smallest design that solves the problem well.
- Remove duplication, hidden coupling, and unnecessary cleverness.
- Target functions of roughly 11 lines. Longer functions need a clear reason; 100–500-line functions require explicit justification.
- Apply the aesthetic filter: consistent naming, clean formatting, readable flow, no noise.
- Never leave placeholder or dead code behind.

## Simulation & Fixtures

- The simulation is deterministic: same seed and inputs must produce the same outputs.
- Preserve the golden/reference behaviour in `reference/`; regenerate fixtures through the project tools instead of hand-editing them.
- Keep physics, tensor, learning, and pipeline tests aligned with the reference fixtures.

## Requirements & Ambiguity

- Clarify vague requirements before acting, especially when multiple files or directories could match.
- Surface assumptions, options, and trade-offs early.
- Do not guess when an ambiguity could cause the wrong change.

## Documentation

- `<folder>/README.md` reflects only things inside `<folder>` — never parent, sibling, or outside folders.
- Keep READMEs easy to digest: short briefs, short code snippets under one-line titles, one concept per snippet, no long explanations.
- Detailed documentation lives in `<folder>/docs`; architecture decisions live in `docs/adr/`, research papers in `docs/papers/`, and implementation notes in `docs/implementation/`.
- Worklog lives in `docs/tasks/WORK.md`.
- Task detail documents live in `docs/tasks/<task-name>.md`.
- End every `README.md` with a horizontal rule and a copyright/license line including contributors, Sadhbh Code, and Imperfect Protocol:
  ```md
  ---

  © 2026 Sadhbh Code, Imperfect Protocol, and contributors.
  ```
- Use descriptive placeholders such as `<your value>`, not `...`.
- This repository is standalone: do not reference or depend on sibling or parent projects in this repository's documentation.

## Task Bookkeeping

Before starting a task:

1. Choose a short kebab-case task name.
2. Append a chapter to `docs/tasks/WORK.md`:
   - `Who`, `Started`, `Status: In progress`, `Details` link.
3. Write `docs/tasks/<task-name>.md` with goal, current behaviour, expected result, constraints, affected areas, and verification.

While working, keep `Status` honest (`In progress`, `Blocked`, `Done`).

When complete, set `Status: Done`, add `Completed`, and add a `Summary` line. Never rewrite finished chapters.

## Verification

Keep these green before finishing:

```bash
npm run build:node     # tsc + graphics import fixups
npm run build:web      # tsc + graphics import fixups
npm test               # tsc + import fixups + node tools/test-run.mjs
```

- Build the browser bundle with `npm run build` and the Wasmer package with `npm run build:wasmer`.
- Report verification results and any pre-existing failures honestly.

---

© 2026 Sadhbh Code, Imperfect Protocol, and contributors.
