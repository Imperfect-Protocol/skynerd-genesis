# deep-dive-documentation-and-links

## Goal

Deliver T11: a production-grade documentation set under `docs/documentation/`
plus stable in-app links from the pre-training architecture diagram and header.

## Delivered

- `docs/documentation/README.md` index with reading paths, notation table,
  docs-as-code governance and linked chapters 01–11.
- `glossary.md`, `CONTRIBUTING.md`, `REVIEW_CHECKLIST.md`.
- `07-tensors-and-fuzzy-components/`: index, 9 tensor pages, 10 fuzzy/feature
  builder pages, `plan-executor.md`, `manoeuvre-parameter-space.md`,
  `spec-providers.md` with anchored sections for every spec node.
- `08-machine-learning/`: index plus 9 per-tensor learning pages covering SGD,
  GA-evolved banks, deterministic relays and pipeline/AI-pristine rules.
- Chapters 01–11 covering product scope, physics, aerodynamics, AI, tensors vs
  fuzzy logic, brain architecture, genetic algorithm, honest Hebbian audit and
  summary.
- `src/app/documentation.ts`: mapping every `ARCHITECTURE_NODES` id to a doc
  path/anchor plus GitHub base URL (`main` branch) helpers.
- `src/app/boot-brain.ts`: info panel renders `Read documentation →` with
  `target="_blank" rel="noopener noreferrer"`.
- `index.html`: header `Documentation` link (`#bootDocs`) to the docs index.
- `web/style.css`: styles for `.bi-doc-link` and `.boot-doc-link`.
- `tools/docs-check.mjs` + `tools/docs-dictionary.txt`: markdown lint, local
  link/anchor validation and spellcheck; package scripts `docs:check`,
  `docs:lint`, `docs:links`, `docs:spell`.
- T11 tests in `test/nexus-medium.test.ts` covering mapping, anchors, chapter
  links, page inventory, in-app link markup and checker presence.

## Verification

- `node tools/docs-check.mjs`: lint, links and spell OK (46 files).
- Node and web TypeScript builds clean.
- Suite passes 402 checks through `nexus-medium.test`; only the documented
  pre-existing `brain-control-chart.test` takeoff-tracking failure remains.
