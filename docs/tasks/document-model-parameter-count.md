# document-model-parameter-count

## Goal

Document the canonical unified-network trainable parameter count in
`docs/documentation/**` so readers can see how many weights the checkpoint
contains and where they live.

## Changes

- `docs/documentation/08-machine-learning/README.md`: add exact checkpoint
  parameter breakdown (214,932 total = 214,538 weights + 394 biases) and
  correct the sparse executive/skills dimensions.
- `docs/documentation/01-what-is-skynerd.md`: mention the parameter count
  in the product map.
- `docs/documentation/04-artificial-intelligence.md`: add checkpoint-size
  summary with pointer to the ML breakdown.
- `docs/documentation/08-machine-learning/skills-tensor.md` and
  `docs/documentation/07-tensors-and-fuzzy-components/skills-tensor.md`:
  correct phase-table dimensions to the current 88 phase rows.

## Outcome

Completed 2026-12-27. Documented the canonical checkpoint's 214,932
trainable scalar parameters (214,538 weights + 394 biases) with a per-bank
breakdown in `docs/documentation/08-machine-learning/README.md`, plus
summaries in `01-what-is-skynerd.md` and `04-artificial-intelligence.md`.
Corrected the skills phase-row shapes to 88 active rows.
