---
name: mpt-paper-writing
description: Draft or review the MPT rough-terrain global-planning paper from repository evidence. Use for abstracts, Method and notation, experiments and claims, related work, T-RL framing, and full manuscripts.
---

# MPT Paper Writing

Start with the [MPT authority and evidence rules](references/mpt-authority-and-boundaries.md)
and the current source for the requested passage. Resolve project paths from
the MPT repository root. An implemented training path alone does not establish
a paper contribution.

Use an ARIS workflow when its project-local `.agents/skills/<name>/SKILL.md`
is available. If it is missing, continue the requested draft or direct evidence
checks and identify any formal review or audit that remains pending.

## Focused writing and review

Keep a paragraph, section, equation, outline, or review request scoped to the
specified artifact. For review-only requests, return findings. For a
content-changing edit, obtain one fresh review of the revised passage against
the primary sources. Give the reviewer the artifact, source paths, venue, and
question, without earlier reviews, fix summaries, or an expected verdict.

- For the abstract or introduction, connect the planning problem to the
  strongest contribution the evidence supports. In Experiments, put each
  control next to the claim it tests and explain what the comparison resolves.
- For related work or novelty, use `research-lit` and `novelty-check` as
  applicable. Name the closest publication and the specific difference in
  task, information, method, or finding. Mark unread comparisons unverified.
- For a Method review, finish when the reviewer finds no issue that would
  change the mechanism, its interpretation, or how it is tested. If the user
  specified a score threshold, report separately whether it was met. A high
  score cannot clear an unresolved technical issue.

## Evidence and claims

- Use `experiment-audit` to establish that the underlying experiment is
  trustworthy, then `result-to-claim` to decide what the result supports.
- Use `paper-claim-audit` to check numerical statements in a complete paper.
  Use `citation-audit` once citation contexts and the bibliography stabilize.
  For a disputed author, venue, year, or DOI, compare the entry with the
  primary record. Check the cited passage separately for support.
- If a review asks for an extra metric, identify the unresolved question and
  what the answer would change. Use the saved per-task measurements when they
  suffice. Keep the frozen primary metric, controls, denominator, and selection
  rule even when a secondary metric looks better.

Judge semantic reviews by the actual model families and work completed. A
positive same-family review stays provisional. Cross-family acceptance
requires known different families and a completed, positive review of the
requested scope. If the selected reviewer is unavailable, mark the review
pending. A deterministic check establishes only the fact it tested.

## Full manuscript

Start ARIS `paper-writing` only for a full-paper request with editable
manuscript source or a sufficiently complete `NARRATIVE_REPORT.md`. Apply
the MPT defaults unless the user explicitly changes the corresponding setting.

```text
venue: IEEE_JOURNAL
assurance: submission
AUTO_PROCEED: false
human checkpoint: true
AUTO_WRITE: false
illustration: false
```

If the user selects an available writing model, give it the target files,
verified claims, equations, and citation keys. Use its existing session for
prose fixes and check the draft against those sources. Otherwise draft
directly. Select the reviewer independently and give each fresh manuscript
review the current version. For a supplied diagram, inspect the rendered
labels and arrows against the method. Pause the affected phase for missing
source, a required manual figure, an unsupported claim, or a disputed
contract assertion. Leave submission readiness pending while a required
audit is missing.

## Requests for new experiments

A writing review can identify missing evidence. When a new run is necessary,
propose the question, frozen split, controls, denominator, selection and stop
rules, expected resource use, and artifact path. Starting local training,
using SSH or remote or paid compute, and invoking `research-pipeline`,
`experiment-bridge`, `run-experiment`, or `experiment-queue` require the
user's approval of the experiment scope and resource use.

## Handoff

Identify the files supporting each material revision and distinguish established,
provisional, diagnostic, pending, and unsupported claims as applicable. Put
these working notes in the handoff. Update the audit artifacts for each
invoked workflow and keep new state and traces under `.aris/`. For legacy
context, read `.aris/migration/legacy-state.yaml` and
`.paper-review/memory/session.yaml` when present. Preserve `.paper-review/`
as read-only. See the [legacy state map](references/legacy-state-map.md) for
recovery and ownership.

The runtime pin lives in `AGENTS.md`. The writing guidance incorporates the
[ARIS Codex changes from e12e07c to b11b207](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/compare/e12e07c7b85ee1a4dc07e5463089aa16836af2bf...b11b2078ec7c7d8b44c27e1da227f73369fa3684),
including the [November 24 writing and review update](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/pull/504).
