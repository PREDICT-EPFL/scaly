---
name: cross-review
description: Get one independent review of a Scaly change from the model whose role fits it, then confirm the fixes with a short check on the fix alone, or collect a design-panel opinion on a decision that is hard to undo. Use only when a maintainer or another skill asks for it by name, never on your own initiative.
---

# Cross-review

A change gets one review and one check on its fixes. Repeating a full review finds little after
the first and costs the most.

This skill names roles: **the reviewer for taste**, **the second reviewer for taste**, **the
reviewer for prose**, **the reviewer for bugs** and **the big-picture reviewer**. Your
maintainer's private instructions say which model fills each and at which effort. High-risk
changes are those to the IR, differentiation and code generation.

## Review a change

1. **Run the checks first.** The [pre-merge command](../../../AGENTS.md#commands) must pass
   before a reviewer is asked. Reuse that result for the same revision. A review
   is never spent on lint, formatting or types. Commit and push all code and test changes, and note
   the head commit: the reviewer reads the committed diff for the change (plus any local review
   evidence paths the brief names).
2. **Choose the main reviewer by role.** It is never the model that wrote most of the change:
   - anything that needs taste (design, public interface, user-facing behaviour, the shape of
     generated C): the reviewer for taste, or the second one when the first wrote the change
   - prose: the reviewer for prose
   - purely technical changes where only correctness matters: the reviewer for bugs

   A high-risk change adds a second review by the reviewer for bugs, in a fresh task, that only
   hunts bugs and edge cases. It runs even on code that model wrote, unless it is already the main
   reviewer. A non-mechanical change in a high-risk area or a multi-issue milestone also adds a
   [big-picture review](#big-picture-review) by the big-picture reviewer, launched in parallel in
   its own fresh task (skip it for pure mechanical renames, small bug fixes, documentation,
   tooling and CI). Set the main reviewer's effort by risk: its default for code, one level higher
   for high-risk changes, where the reviewer reproduces each finding with a command or a test, and
   low for documentation, tooling, tracker and CI changes. A one-line change of that kind needs
   only CI.
3. **Write the brief:**
   - the issue: its goal and its examples with their **Pin** and **Leave free** lists, and where
     the decided design lives
   - the diff to read, `git diff origin/main...HEAD`. For a large change, the parts of the change
     and the files of each, so that it can be read part by part.
   - the questions to answer:
     1. Does the code meet every Pin item, and does a test assert it? Nothing under Leave free is
        a finding.
     2. Is each choice under *Decisions* sound, and does any contradict the design?
     3. Should any item under *Left out* have been done, because it serves the issue's goal?
     4. Does every new test check an example or a real bug? Name tests that only show that code
        exists.
     5. When the snapshots were regenerated, is every changed line explained by the change?
     6. Could the production code be smaller without losing behaviour: a helper used once, a
        function more general than its callers need, an internal check another one already
        guarantees? Boundary validation, IR invariants and verifier checks stay. Say "none" when
        there is nothing.
     7. For compiler changes, does the pipeline stay one-way: does each fact or decision have one
        owner that later stages consume instead of rediscovering stage structure, demand,
        invariants or other analysis? Cohesion matters more than line count.

     Include *Decisions* and *Left out* from the draft description in the brief.
   - the standards: `AGENTS.md`, `docs/dev/conventions.md` and `docs/dev/codebase.md`, and
     `.agents/skills/write-docs/brief.md` for prose
   - for a mechanical migration, whether the change serves each caller and does not merely
     type-check
   - "Do not edit files. Do not comment on the pull request or the issue. Do not report lint,
     formatting or type issues."
   - the output: each finding marked "act on" or "note", with a reproduction or a file and line
     and a reason, then one verdict line, "approve" or "changes needed"
4. **Fix** every "act on" finding, and the notes that are cheap.
5. **Confirm with a delta check, not a new review.** A new task for the same reviewer model, at
   low effort, receives the findings, the responses and `git diff <reviewed commit>..HEAD` only. It
   answers whether each finding is resolved and whether the fix broke anything next to it. It does
   not look for new problems elsewhere.
6. **Stop there.** If the delta check still finds something to act on, fix it and list it as an
   open point in the pull request description. Do not start a third round. A change that needs
   one rests on an unclear decision, and the maintainer should see that.

## Big-picture review

The taste and bug reviewers check the change inside the issue's frame. The big-picture reviewer
steps outside it to catch design mismatches, cross-issue boundary drift, benchmark overfits,
misattributed *Left out* diagnoses and whole-subsystem complexity growth.

1. **Give entry points, not a curated issue list.** Put only these pointers in the brief so the
   implementer's own blind spots do not filter what the reviewer sees:
   - the issue number and its milestone name
   - the diff, `git diff origin/main...HEAD`, and the draft description (*Decisions*, *Left out* with claimed
     owners and reasons, and any follow-up issues it intends to file)
   - the active design document path and paths to any local measurements, emitted C or
     snapshot audits under `benchmarks/results/<topic>_<date>/` or
     `internal/scratch/<topic>_<date>/`
2. **Require self-discovery and ground-truth checks.** Tell the reviewer to:
   - read the active design document and `internal/notes/core_compiler_roadmap.md` directly
   - query the tracker itself (via `inspect-issues` / `gh` / `read_issue`, respecting the API
     rate-limit note) for all open and recently closed issues in the same milestone, plus any
     `blockedBy` / `blocking` or cross-milestone issues named in the design doc or roadmap
   - inspect the emitted C, measurements and subsystem structure directly (from the brief's local
     paths or regenerated from the branch), verifying diagnoses against ground truth rather than
     taking the PR summary at face value
3. **Questions to answer:**
   1. **Domain fit vs. borrowed abstractions:** Are borrowed ideas adapted cleanly to Scaly's
      workload (CPU C, cache-resident small and medium blocks, nested horizon graphs, multistage
      Hessians), or are foreign assumptions leaking in — or load-bearing parts missing?
   2. **General rules vs. overfits:** Are any heuristics, thresholds, branches or test Pins tuned
      to one benchmark or a stale hardware assumption instead of a general principle?
   3. **Cross-issue boundaries:** Is this change bandaging something that belongs upstream, or
      pulling in policy that belongs to a later issue? Are the *Left out* items, their claimed
      owners and any proposed follow-up issues accurately scoped?
   4. **One-way pipeline:** Does each fact or decision have one owner so later stages consume it
      instead of rediscovering stage structure, demand, invariants or other analysis?
   5. **Ground-truth check on diagnoses and measurements:** Do the PR's claims, benchmark
      explanations and *Left out* root causes match the actual emitted C and raw numbers?
   6. **Whole-subsystem cohesion and complexity:** Looking across the whole package, is the
      conceptual surface staying cohesive and lean relative to the design target? Cohesion matters
      more than line count.
   7. **Design and Pin challenge:** Did implementing this expose a flaw in the decided design or
      an issue's Pin list that should be revised before the next issue starts?
4. **Scope and output:**
   - "Do not edit files. Do not comment on the pull request or the issue. Do not review code
     style, lint, types, test hygiene or local edge-case bugs — other reviewers cover those.
     Return at most 5 structural findings, each backed by concrete code, emitted C or measurement
     evidence (or `aligned` when there are none)."
   - Tag every finding with one action, and end with the highest-severity verdict (`aligned`,
     `fix-here`, `update-downstream` or `escalate`):
     - **`fix-here`** — in-scope removal of an overfit, hack or unnecessary complexity, or a
       corrected *Left out* diagnosis or owner. Fix before marking the pull request ready.
     - **`update-downstream`** — fine to merge as-is, but downstream issues, design notes or Pins
       should be adjusted before the next issue starts. Record under *Review* in the pull request
       description for the maintainer.
     - **`escalate`** — merging would lock in a broken abstraction, wrong pass boundary or
       misleading baseline. Keep the pull request in draft and surface the evidence to the
       maintainer; do not start an autonomous redesign loop.
5. **No delta check by default.** Only run a single short delta check if `fix-here` findings led
   to structural code changes, and stop after it.

## Collect a design panel

For a decision that is hard to undo, send the same brief to the reviewer for taste, the reviewer
for bugs and the big-picture reviewer, and to the second reviewer for taste for the hardest
decisions. Ask each for a recommendation and its main risks. Sort the findings into act on,
consider, noted and dismissed, and say where the models agree. Keep the brief and the model memos
in gitignored `internal/scratch/<topic>_<date>/` (never only in `/tmp`), and record the synthesis
in the issue or pull request. Commit a tracked note under `internal/notes/` only when the outcome
is a durable design document not covered by `core_compiler_roadmap.md`.

## Launch

A reviewer is a fresh agent that has none of your history. Call `orchestrator_capabilities` once
per thread to find the provider and model for the role, and start the reviewer with
`delegate_task`, `role: "review"`, in async mode. Follow the task's `next`
and do not poll it. Use a new `delegate_task` and a new `clientRequestId` for the delta check,
carrying the brief, the findings and the responses. Do not send it to the earlier child thread.

If the model for a role is unavailable, say so and ask. Do not switch to another model unasked.

## Record

The pull request shows the result, not the rounds. Post no review comments. Put one line in the
description, naming every reviewer that ran:

```text
Reviewed by <model> (<effort>) at <commit>; fixes confirmed at <commit>. Open: <point> | none.
```

When a big-picture review ran, include it on that line (with its verdict: `aligned`, `fix-here`,
`update-downstream` or `escalate`) and list any `update-downstream` or `escalate` items right
underneath under *Review*.

The findings and how each was handled go in the final report to whoever started the work. A
reviewer that failed, timed out, was cut short or hit a usage limit is reported as missing on that
line and in the report, never as a pass. Retry a missing review once. If it is still missing, the
pull request may be marked ready only with that stated first under *Review* in its description,
and the maintainer decides whether to merge without it.
