# MPT Authority And Boundaries

## Authority order

Before changing technical prose, inspect the narrowest relevant current files.
Use this order when sources disagree:

1. Current code, data paths, frozen manifests, and produced result artifacts.
2. `docs/research/METHOD_NOMENCLATURE.md`.
3. `docs/research/STAGE2_RESEARCH_PROTOCOL.md` and associated trial history.
4. `README.md` and current writing notes under `writing/`.
5. Legacy review summaries as historical guidance, never as current proof.

## Paper semantics

- Lead with fixed-window rough-terrain global planning. UAV sensing is an
  incidental experimental context, not the system's central identity.
- Distinguish fixed input/window dimensions from variable observed or
  traversable terrain support.
- Keep the boundary-aligned trajectory prior separate from masked terrain
  conditioning.
- Use the symbolic dimensions in `METHOD_NOMENCLATURE.md`, including `r` for
  the number of free path coordinates. Put implementation counts in
  Experimental Setup. In a derivation, introduce each assumption at the step
  that uses it and state the range over which the result holds.
- Define probability paths, velocity objectives, endpoint terms, and
  `J_PMF` before later stages reuse them. Keep curvature regularization
  distinct.
- Preserve a causal narrative: planning problem and information boundary,
  trajectory representation, conditioning, learning, then deployment.

## Stage boundary

- Treat the path representation and established Stage 1 interface separately
  from validation-gated Stage 2 mechanisms.
- Do not promote an experimental entry point, diagnostic, failed
  configuration, or unapproved result into the formal method.
- Leave undecided generator or training mechanisms explicitly pending.
- Keep diagnostic, validation, strict OOD, and final-test evidence labels
  separate. Preserve frozen manifests, denominators, seeds, and selection
  rules.
- Never use a protected final test to select a configuration or improve prose.

## Deployment boundary

State the supported boundary positively: one planner replanning invocation,
with no full terrain map, online physical-cost evaluator, online optimizer,
candidate refinement, or candidate selection unless current code and the
frozen method explicitly establish otherwise.

Do not claim hard safety, mode preservation, route-distribution preservation,
runtime certification, or recovery of instance-specific unobserved terrain.

## Writing quality

State a supported claim directly. If it reaches beyond the data, narrow the
population, comparison, or outcome to what was measured. For example, when
only Oracle Safe@K is available, describe the fraction of tasks with at least
one passing path among K draws. For Safe@1, count tasks whose first draw
passes and report the frozen task denominator, as in `posterior_pipeline.py`.

Keep the condition that makes a statement true next to the statement, such
as hardware and timing boundaries for a latency result. Collect broader
limitations where they change the interpretation. Keep unfavorable results
in the comparison and explain them as tradeoffs only when the data establish
the tradeoff. One measured value can be given with its unit and source.

For tone edits, preserve the direction and strength of comparisons,
uncertainty, aggregation, numbers, equations, and citations. Use precise
subjects and verbs. Keep prompts, review history, and instructions about
omitted material out of the manuscript. For T-RL prose, consult
`writing/trl_writing_guide.md` and `writing/academic_english_style_guide.md`.
