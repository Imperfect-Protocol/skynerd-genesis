# Skynerd Genesis documentation

> **Abstract:** Deep-dive engineering documentation for the Skynerd flight-school brain, physics, tensor architecture, learning systems and genetic classroom.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** New users, engineers, reviewers and researchers.
>
> **Related:** Start with [Chapter 1](01-what-is-skynerd.md) or use the reading paths below.

## Documentation standards and governance

This documentation is docs-as-code: it lives with the source, is versioned in the same changes as the code it describes, and is reviewed with the same rigour as source changes. Ownership rests with the engineering maintainers of the touched subsystem; reviewers check accuracy, completeness, consistency with source symbols, links, accessibility, tone and the review checklist.

- **Change process:** update the relevant chapter or component page in the same change as behavioural code; keep dimensions, T10 taxonomy fields and training status aligned with `src/app/architecture-graph.ts`, `src/app/unified-tensor-view.ts` and `src/app/architecture-fields.ts`.
- **Definition of done:** builds and tests pass, documentation links resolve, markdown lint passes, spellcheck passes, and the review checklist in [REVIEW_CHECKLIST.md](REVIEW_CHECKLIST.md) is satisfied.
- **Style guide:** concise white-paper voice, one H1 per page, descriptive headings, defined symbols and units, alt text or captions for diagrams, and explicit limitations. No marketing claims without evidence.
- **Contribution guide:** [CONTRIBUTING.md](CONTRIBUTING.md).
- **Automated gates:** run `node tools/docs-check.mjs` (or its `--lint`, `--links` and `--spell` modes). The same checks are exercised by the Node test suite.

## Reading paths

- **New user:** [Chapter 1](01-what-is-skynerd.md) → [Chapter 2](02-flight-physics-of-skynerd.md) → [Chapter 11](11-summary.md).
- **Engineer:** [Chapter 5](05-tensors-vs-fuzzy-logic.md) → [Chapter 6](06-skynerd-brain-architecture.md) → [Chapter 7 component pages](07-tensors-and-fuzzy-components/README.md) → [Chapter 8 learning pages](08-machine-learning/README.md).
- **Reviewer or researcher:** [Chapter 3](03-aerodynamics.md) → [Chapter 4](04-artificial-intelligence.md) → [Chapter 9](09-genetic-algorithm.md) → [Chapter 10](10-hebbian-learning.md) → [Review checklist](REVIEW_CHECKLIST.md).
- **In-app reader:** hover or select any cube in the pre-training 3D diagram and follow `Read documentation →`; the header `Documentation` link opens this index.

## Table of contents

1. [What is Skynerd](01-what-is-skynerd.md)
2. [Flight physics of Skynerd](02-flight-physics-of-skynerd.md)
3. [Aerodynamics](03-aerodynamics.md)
4. [Artificial intelligence](04-artificial-intelligence.md)
5. [Tensors vs fuzzy logic](05-tensors-vs-fuzzy-logic.md)
6. [Skynerd brain architecture](06-skynerd-brain-architecture.md)
7. [Tensors and fuzzy components](07-tensors-and-fuzzy-components/README.md)
8. [Machine learning](08-machine-learning/README.md)
9. [Genetic algorithm](09-genetic-algorithm.md)
10. [Hebbian learning](10-hebbian-learning.md)
11. [Summary](11-summary.md)
- [Glossary and notation](glossary.md)
- [Review checklist](REVIEW_CHECKLIST.md)
- [Contributing](CONTRIBUTING.md)

## Version and canonical links

- **Documentation version:** 1.0 · **Last reviewed:** 2026-12-26.
- **Repository default branch:** `main`.
- **GitHub documentation base:** `https://github.com/Imperfect-Protocol/skynerd-genesis/blob/main/docs/documentation`.
- **In-app mapping module:** `src/app/documentation.ts` (`NODE_DOCUMENTATION_PATHS`, `documentationUrlForNode`, `documentationIndexUrl`).
- **Architecture source of truth:** `src/app/architecture-graph.ts` (`ARCHITECTURE_NODES`, `ARCHITECTURE_EDGES`), `src/app/unified-tensor-view.ts` (`UNIFIED_TENSOR_SPECS`), `src/app/architecture-fields.ts` (`nodeFieldRows`).

## Notation and dimensions

| Notation | Meaning | Example |
| --- | --- | --- |
| `A×B` | Tensor axes separated by `×`; first axis is rows, second is columns. | `21×372` |
| `A×1` | Rank-1 column vector; the `×1` is always kept. | `63×1` |
| `A×B -> C×D` | Genuine vector mapping from input shape to output shape; `->` separates input and output. | `596×1 -> 5×1` |
| Bare `A×B` | Stored tensor or table whose input is not a literal vector input; relay vectors show stored shape only. | `32×1`, `21×67` |
| `1×1` | Scalar or boolean item. | urgency scalar |
| `A×B` weight bank | Per-manoeuvre or per-element bank; see the component page for the active row mapping. | Intuition `21×372` |

The diagram uses exactly one dimensionality string per tensor. The T10 field taxonomy is ordered `READINGS`, `PARAMETERS`, `INPUTS`, `STORES`, `OUTPUTS`, `PASS-THROUGH`, `TRAINING`; empty rows are omitted and every listed item carries dimensions. See [Glossary and notation](glossary.md) for terms.

## Documentation verification

```bash
node tools/docs-check.mjs
node tools/docs-check.mjs --lint
node tools/docs-check.mjs --links
node tools/docs-check.mjs --spell
```

The checker validates front-matter metadata blocks, single H1 headings, forbidden placeholders, local links and anchors, GitHub base URLs, and spelling against the system dictionary plus `tools/docs-dictionary.txt`.
