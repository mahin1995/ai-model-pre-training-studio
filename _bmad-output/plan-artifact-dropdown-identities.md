---
title: Clarify artifact selectors and source context
type: feature
ticket: ''
created: '2026-11-21'
status: built
baseline_revision: '5286b63bbd14876d464a5a5e577e8d58ea4691f4'
route: oneshot
route_source: auto
risk: low
review: quick
review_source: pinned
lenses_ran: [quick]
review_loop_iteration: 0
context: []
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Problem:** Artifact selectors do not clearly distinguish similar runs or explain their origin and version.

**Approach:** Display compact unique references derived from existing UUIDs, meaningful artifact types and versions, and selected-source context. Keep full lifecycle view for later user feedback. Preserve existing records and behavior.

</frozen-after-approval>

## Implementation Notes

A reversible 22-character URL-safe encoding retains all UUID bits, avoiding short-prefix collisions; invalid IDs fall back to the original. Dataset, tokenizer, sequence, config, training, checkpoint and prompt selectors carry type references where applicable. Current dataset names are resolved where available; snapshots remain unchanged. A collapsed ID guide explains the prefixes.

## Plan Change Log

## Review Triage Log

- Quick review identified two issues: name lookup failure blocking pre-training refresh and clipping of distinguishing references. Patched with snapshot fallback and earlier reference placement. A subsequent review attempt could not run due to the agent usage limit; existing independent findings were checked and addressed.

## Verification

- `npm test --prefix frontend`: 38 tests passed, including UUID identity tests.
- `npm run build --prefix frontend`: TypeScript and production build passed.
- Browser: Model Config, Evaluation and Pre-training source labels checked; 375px viewport had no horizontal page overflow in those checks. No training was started.
