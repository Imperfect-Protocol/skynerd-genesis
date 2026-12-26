# Contributing to Skynerd documentation

> **Abstract:** Ownership, change process, style rules and definition of done for docs-as-code contributions.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Contributors and reviewers.
>
> **Related:** [Documentation index](README.md) · [Review checklist](REVIEW_CHECKLIST.md)

## Ownership and review

Each subsystem has an owning maintainer who reviews documentation changes alongside code. A documentation change requires at least one reviewer who checks factual traceability to source symbols and tests.

## Change process

1. Update the relevant chapter or component page in the same change as the code it describes.
2. Keep T10 taxonomy fields, dimensions and training status aligned with `src/app/architecture-graph.ts`, `src/app/unified-tensor-view.ts`, `src/app/architecture-fields.ts` and `src/app/documentation.ts`.
3. Update the in-app node mapping if nodes or pages change.
4. Run `node tools/docs-check.mjs` and the Node test suite.
5. Request review using [REVIEW_CHECKLIST.md](REVIEW_CHECKLIST.md).

## Style guide

- One H1 per page and a consistent metadata block (`Abstract`, `Status`, `Version`, `Last reviewed`, `Audience`, `Related`).
- Concise white-paper voice, present tense, defined symbols and units on first use.
- Equations in Markdown/LaTeX or fenced text with symbol definitions.
- Diagrams use Mermaid or ASCII with captions and alt text.
- No placeholders, marketing claims or unsupported behaviour claims.
- State synthetic-model caveats and known limitations explicitly.

## Definition of done

- Content is accurate, complete, consistent with code and traceable to files and symbols.
- Local links and anchors resolve; GitHub links use the canonical base URL and default branch `main`.
- Markdown lint, link check and spellcheck pass.
- Review checklist is satisfied.
