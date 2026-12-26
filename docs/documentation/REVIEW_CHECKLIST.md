# Documentation review checklist

> **Abstract:** Peer-review checklist for accuracy, completeness, consistency, links, accessibility and tone.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Reviewers and authors.
>
> **Related:** [Documentation index](README.md) · [Contributing](CONTRIBUTING.md)

## Accuracy and traceability

- [ ] Every behavioural claim maps to a source file and symbol.
- [ ] Dimensions match `UNIFIED_TENSOR_SPECS` and `ARCHITECTURE_NODES`.
- [ ] T10 rows use the exact ordered labels and include dimensions on every item.
- [ ] Deterministic versus GA-evolved versus online-SGD status is stated correctly.
- [ ] Safety guards and synthetic-model caveats are explicit.
- [ ] Implemented behaviour is separated from planned work.

## Completeness and structure

- [ ] Page has title, abstract, status/version/last-reviewed date, audience and related links.
- [ ] Purpose, definitions, explanation, implementation mapping, limitations, references and related pages are present where applicable.
- [ ] All diagrams have captions and alt text.
- [ ] Equations define symbols and units.

## Consistency and quality

- [ ] Single H1 and accessible heading hierarchy.
- [ ] Terminology matches [Glossary and notation](glossary.md).
- [ ] Concise white-paper tone with no marketing language.
- [ ] No placeholders, unresolved notes or broken anchors.
- [ ] Links resolve locally and GitHub URLs use `main` and `docs/documentation`.

## Verification

- [ ] `node tools/docs-check.mjs` passes.
- [ ] Node tests pass, with the documented pre-existing `brain-control-chart.test` failure reported honestly if still present.
- [ ] In-app documentation links open the matching page in a new tab.
