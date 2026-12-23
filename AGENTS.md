# SKYNERD Genesis — Engineering & Agent Guidelines

## Ethos

We are research engineers and systems architects. We like to try new things, but we also like when things aren't broken: experimentation should be deliberate, reversible, and never an excuse to damage a working system. We value organised, legible, well-crafted code. How the code reads matters as much as what it does.

## Architecture & Design

- **SOLID first.** Apply SOLID principles to every module, class, and boundary. Keep responsibilities singular, dependencies explicit, and extension points intentional.
- **Gang of Four patterns.** Use the classic design patterns where they earn their place — name the pattern, keep it honest, and avoid pattern theatre.
- **One class per file.** A class owns one concept; its file is named for that concept.
- **Organise by function and layer.**
  - Technical layers: `src/core/`, `src/brain/` (`core`, `tensors`, `learning`, `gpu`, `adapters`, `evaluation`, `config`).
  - Functional game domains: `src/app/`, `src/learning/`, `src/physics/`.
  - Tooling and verification: `tools/`, `test/`, `reference/`.
- Keep pure, deterministic simulation and tensor logic separate from rendering, UI, tooling, and I/O.
- Preserve public module APIs and compatibility facades when refactoring.
- `imperfect-graphics/` is a git submodule; keep it pinned and leave it unchanged unless the task explicitly targets that submodule.

## Code Craft

- **Clean code, simple code.** Prefer the smallest design that solves the problem well. Eliminate duplication, hidden coupling, and unnecessary cleverness.
- **Function size.** Aim for functions of roughly 11 lines. This is a target, not a dogma: a function may be longer when it has a clear reason. A function of 100–500 lines must carry an explicit justification (in the task document, a comment, or the review notes) explaining why it is not decomposed.
- **Aesthetic filter.** Always apply the artistic aesthetic filter. Code should be pretty and pleasant to look at — a work of art that a colleague enjoys reading.

## Simulation & Fixtures

- The simulation is deterministic: same seed and inputs must produce the same outputs.
- Preserve golden/reference behaviour in `reference/`; regenerate fixtures through the project tools instead of hand-editing them.
- Keep physics, tensor, learning, and pipeline tests aligned with the reference fixtures.

## Uncertainty & Clarification

- Always clarify vague requirements before acting, especially when two or more files or directories could match the request. Surface assumptions, options, and trade-offs early to reduce uncertainty during design and implementation.
- Ask focused questions instead of guessing when an ambiguity could lead to the wrong change.

## Task Bookkeeping

This project keeps a written trail of every task. Follow it for **every** task, before writing any code.

### Before starting a task

1. Choose a short kebab-case task name, e.g. `navbar-centre-button`.
2. Open `docs/tasks/WORK.md` and append a new chapter for the task:
   ```md
   ## <Task name>

   - **Who:** <agent or person doing the task>
   - **Started:** <YYYY-MM-DD>
   - **Status:** In progress
   - **Details:** [docs/tasks/<task-name>.md](<task-name>.md)
   ```
3. Write the detailed description of the task to `docs/tasks/<task-name>.md`. It must be specific enough to work from on its own: the goal, current behaviour, expected result, constraints, and any files or areas likely involved.
4. Point to that document from the `docs/tasks/WORK.md` chapter (the `Details` link above).

### While working

- Keep the chapter's `Status` honest: `In progress`, `Blocked` (with the reason), or `Done`.
- If the scope of the task changes materially, update the chapter and `docs/tasks/<task-name>.md` instead of starting a second chapter.

### When the task is complete

- Set the chapter's `Status` to `Done` and add a `Completed` date.
- Add a `Summary` line with what actually changed.
- Never delete or rewrite a finished chapter; later tasks get their own chapter below it.

## WORK.md Structure

`docs/tasks/WORK.md` is a flat, chronological list of chapters — one per task, newest last. Each chapter has the same fields (`Who`, `Started`, `Status`, `Details`, `Completed`, `Summary`), so the file reads as a simple project log.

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
