# MoonNum

MoonNum is the shared numerical foundation for Moonphys and MoonRobo learning.
Keep dependencies directed toward portable numeric primitives; do not import
robot products, simulator SDKs, checkpoint/pickle readers, Python or LibTorch.

- Each package owns its public concrete types; compatibility facades re-export
  these types instead of duplicating their definitions.
- Use `///|` blocks and agent-authored `.mbtx` automation.
- Preserve parameter order and document rounding, alias, rank and solver rules.
- Keep BLAS explicitly selected; do not silently select devices or numerical
  backends. Hardware and simulator execution require a separate task scope.
- Run scoped `moon check`, `moon info` and `moon fmt` after code changes.
- Write meaningful regression contracts and run relevant tests when execution is
  permitted. During the current extraction the user has deferred all tests,
  numerical samples, training, simulation and benchmarks until machines are free.
- Never describe type checking or source generation as numerical/performance
  verification. Generate `.mbti` files with `moon info`; do not edit them manually.

## Working style

- Work from first principles: establish the real user goal, constraints, and
  success criteria before choosing an implementation. Use the existing task
  context to resolve routine choices and continue authorized work.
- Fix bugs at the root cause; do not cover symptoms with unrelated patches.
- Read `docs/project/HANDOFF.md` before each new task when it exists, and record
  newly discovered pitfalls there. Create it when there is a pitfall to record.
- Include performance cost in production design and acceptance, including
  startup, rendering, interaction latency, and build/link time where relevant.
- Use focused checks while iterating. Complete the required checks for the
  finished change; broaden or repeat testing when a failure, new change, or
  unresolved risk warrants it.

## UI/UX

- Avoid unnecessary secondary labels and descriptions; let the layout explain
  relationships and the next action.
- Every element must serve a clear user purpose. Remove slogans, decoration,
  duplicate information, and repeated status or counts.
- Show explanations for abnormal states or required actions. Put secondary
  details behind progressive disclosure, close to the work they explain.
  Keep errors, recovery actions, and consequential choices visible.
- Stay consistent with existing screens. Prefer removing or simplifying over
  adding; a local change should not trigger a whole-page redesign.
- A first-time user should understand what to click next and what will happen.
  Keep task, sources, and output connected; open related tools locally and
  provide a clear return path when navigation is necessary.
- Follow `../moonvis/docs/ICON_LANGUAGE.md`. Use this project's existing shared styles and icon
  helpers; refer to MoonDesk's
  `../moondesk/ui/rabbita-desk/styles/type-hierarchy.css` for the shared control
  hierarchy. Align typography, control heights, spacing, corners, and row/column
  baselines across pages, drawers, and dialogs.
- Use the established icon set for familiar, repeated actions, with localized
  accessible names and tooltips. Keep meaningful names and necessary form
  labels; do not make users guess an unfamiliar action from an icon.
- Localize system labels consistently in the selected language. Preserve
  actual filenames, paths, identifiers, and user-authored content.
- Give empty, loading, and error states distinct behavior with concise copy.
  Avoid duplicate empty messages, filters with nothing to filter, and actions
  that only open an empty surface.
- Verify changed layouts and interactions in the relevant UI states. When the
  task includes a packaged-app update, install the new resources and verify
  the actual app as well as the browser preview.
