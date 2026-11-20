---
title: Shorten artifact labels in selectors
type: bugfix
ticket: ''
created: '2026-11-21'
status: built
baseline_revision: '4dd137df709f18c12ec9e17a3b2611bc5c57027b'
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

**Problem:** Full encoded identifiers make dropdown labels too long.

**Approach:** Show short, selector-local references that expand to avoid collisions within each list, retain the underlying UUID as the actual value, and keep stable full references in details. Explain that short references can vary across lists.

</frozen-after-approval>

## Implementation Notes

Selectors shorten existing UUID-based references to six characters when unambiguous in their own list; colliding prefixes are extended. Non-UUID values remain intact. Source and selected-reference details preserve full references. Repeated dates were removed from the dropdown itself where other identifying details are available.

## Plan Change Log

## Review Triage Log

- The first review identified that list-local abbreviations can change between lists or when new IDs arrive. Updated the ID guide to state this and retained full selected references in source/details; added a regression test for the differing contexts.

## Verification

- `npm test --prefix frontend`: selector collision and existing tests.
- `npm run build --prefix frontend`: TypeScript and production build.
- Browser: inspected real Evaluation and Model Config labels; at 375px the page had no horizontal overflow. No training jobs launched.
