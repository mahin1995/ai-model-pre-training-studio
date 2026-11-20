---
title: Consistent artifact lists and filters
type: feature
ticket: ''
created: '2026-11-21'
status: built
baseline_revision: '582467002fb76cbb30e61885a0d8c9f93424fc76'
route: full
route_source: auto
risk: medium
review: quick
review_source: auto
lenses_ran: [quick]
review_loop_iteration: 0
context: []
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

Show matching artifact references where they originate and where they are selected, and add attractive, filterable lists of up to five saved items per page on screens with artifact collections. Preserve selection guards and available actions.

## Boundaries & Constraints

- Existing immutable artifact identity and API semantics remain unchanged; short labels extend on collision in the same project-wide type scope.
- List filtering and pagination never mutate artifacts or silently change the selected item.
- Screens without saved artifact collections are not populated with invented records.

</frozen-after-approval>

## Code Map

- `frontend/src/components/ArtifactList.tsx` and `frontend/src/utils/filterPage.ts` provide shared filter and page controls.
- `Datasets.tsx`, `DatasetReview.tsx`, `Tokenizer.tsx`, `SequencePanel.tsx`, `ModelConfig.tsx`, `PreTraining.tsx`, `Evaluation.tsx`, `Playground.tsx` and `InferenceResults.tsx` integrate existing actions, source identities and list selections.
- `frontend/src/styles.css` styles compact, responsive list controls.

## Tasks & Acceptance

- [x] Use five items per page and case-insensitive filtering for saved dataset, version, tokenizer, sequence, configuration, training, checkpoint, prompt and inference lists.
- [x] Use consistent peer sets for dataset version, sequence, configuration, training and checkpoint short references across source and destination screens.
- [x] Retain existing selection, unsaved-draft guards, downloads, edits, retry and delete actions.

## Implementation Notes

List state is local to each list; selection remains owned by the screen. Long-form UUID-derived references remain available. Dataset version references fall back to full references when the project-wide peer list is unavailable. Static page controls and settings without saved artifact collections are not artificially paginated.

## Plan Change Log

## Review Triage Log

- Quick review found inconsistent collision scopes in checkpoint and dataset-version labels and a missing matching tokenizer source reference; fixed using shared peer sets.
- Quick review found dataset versions hidden under a non-default tab; moved the versions list to the dataset workspace above the tabs, respecting existing unsaved-correction guard.
- Follow-up review reported no additional actionable regression.

## Verification

- `npm test --prefix frontend`: 41 passed, including filtering, five-item pagination, empty results and stale-page clamping.
- `npm run build --prefix frontend`: TypeScript and production build passed.
- Browser: verified actual training list page 1/page 2, filter by run ID, matching run in Evaluation, matching sequence in Tokenizer and Model Config, dataset-version labels and a narrow viewport. No training or data mutation performed.
