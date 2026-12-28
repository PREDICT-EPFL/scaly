---
name: cross-review
description: Get one independent review of a Scaly change from the model whose role fits it, then confirm the fixes with a short check on the fix alone, or run one of the optional reviews a maintainer asks for by name (design panel, design-bakeoff, fresh-eyes). Use only when a maintainer or another skill asks for it by name, never on your own initiative.
---

# Cross-review

A change gets one review and one check on its fixes. Repeating a full review finds little after
the first and costs the most.

This skill names roles: **the reviewer for taste**, **the second reviewer for taste**, **the
reviewer for prose**, **the reviewer for bugs** and **the big-picture reviewer**. Your
maintainer's private instructions say which model fills each and at which effort. A *high-risk*
change is one to semantics, code generation or differentiation. A compiler refactor that keeps
the generated C byte-identical is not one, as `AGENTS.md` says.

A reviewer is a fresh agent with none of your history, started with `delegate_task` and
`role: "review"`. If the model for a role is unavailable, say so and ask. Do not switch to another
model unasked, except as step 3 allows for a refused bug review.

## Review a change

1. **Run the checks first.** The [pre-merge command](../../../AGENTS.md#commands) must pass
   before a reviewer is asked, and its result is reused for the same revision. A review is never
   spent on lint, formatting or types. Commit and push everything and note the head commit: the
   reviewer reads the committed diff, plus any local evidence the brief names.
2. **Choose the main reviewer by role.** It is never the model that wrote most of the change:
   - anything that needs taste (design, public interface, user-facing behaviour, the shape of
     generated C): the reviewer for taste, or the second one when the first wrote the change
   - prose: the reviewer for prose
   - purely technical changes where only correctness matters: the reviewer for bugs

   Its effort is its default for code, one level higher for a high-risk change, where it
   reproduces each finding with a command or a test, and low for documentation, tooling, tracker
   and CI changes. A one-line change of that kind needs only CI.

   A high-risk change adds a second review by the reviewer for bugs, in a fresh task, that looks
   only for wrong results and edge cases. It runs even on code that model wrote, unless it is
   already the main reviewer. A high-risk change, or any change that is not mechanical in a
   milestone of several issues, also adds a [big-picture review](#big-picture-review), in
   parallel and in its own fresh task. Skip that one for small bug fixes, documentation, tooling
   and CI.
3. **Write the brief:**
   - the issue: its goal and its examples with their **Pin** and **Leave free** lists, and where
     the decided design lives
   - the diff to read, `git diff origin/main...HEAD`, and for a large change its parts with the
     files of each
   - *Decisions* and *Left out* from the draft description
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
     7. For compiler changes: does each fact or decision have one owner that later stages consume
        instead of working it out again, and does any pass recognize a node by its shape?
        Cohesion matters more than line count.
     8. For a mechanical migration: does the change serve each caller, or does it merely
        type-check?
   - the standards: `AGENTS.md`, `docs/dev/conventions.md` and `docs/dev/codebase.md`, and
     `.agents/skills/write-docs/brief.md` for prose
   - "Do not edit files. Do not comment on the pull request or the issue. Do not report lint,
     formatting or type issues."
   - the output: each finding marked "act on" or "note", with a reproduction or a file and line
     and a reason, then one verdict line, "approve" or "changes needed"

   **Word the brief for the reviewer for bugs neutrally.** Ask for "differential correctness
   verification" and for "counterexamples", meaning inputs on which the result differs from NumPy
   or from an unrolled reference. Leave out "attack", "hunt", "fuzzer", "exploit" and "sanitize",
   which have made a provider's safety filter refuse the review. If the filter refuses anyway,
   start the same brief on the fallback your maintainer's private instructions name for this
   role, without asking, and say so on the review line.
4. **Fix** every "act on" finding, and the notes that are cheap.
5. **Confirm each fix with a delta check, not a new review.** Only a reviewer whose finding led
   to a change gets one. A new task for that reviewer's model, at low effort, receives its own
   findings, the responses and `git diff <reviewed commit>..HEAD`, and nothing else. It answers
   whether each of its findings is resolved and whether the fix broke anything next to it, and
   does not look for new problems elsewhere. A reviewer that approved, or whose findings changed
   nothing, is not asked again. A change to logic that no finding asked for, such as a fix for
   CI, a maintainer's remark or a rebase that changes generated C, goes to the main reviewer. The
   delta check is a new `delegate_task`, never a message to the earlier child thread.
6. **Stop there.** If a delta check still finds something to act on, fix it and list it as an
   open point in the pull request description. Do not start a third round. A change that needs
   one rests on an unclear decision, and the maintainer should see that.

## Big-picture review

The taste and bug reviewers check the change inside the issue's frame. The big-picture reviewer
steps outside it to catch design mismatches, drift across issue boundaries, rules fitted to one
benchmark, misattributed *Left out* diagnoses and growth in the complexity of a whole subsystem.

Its brief gives entry points and no curated list, so that the implementer's blind spots do not
filter what the reviewer sees:

- the issue number and its milestone name
- the diff, `git diff origin/main...HEAD`, and the draft description (*Decisions*, *Left out* with
  claimed owners and reasons, and any follow-up issues it intends to file)
- the active design document, and the paths of local measurements, emitted C or snapshot audits
  under `benchmarks/results/<topic>_<date>/` or `internal/scratch/<topic>_<date>/`

It tells the reviewer to read the design document and `internal/notes/core_compiler_roadmap.md`
directly, to query the tracker itself for the open and recently closed issues of the milestone,
their `blockedBy` and `blocking` issues and the issues those documents name (within the shared
API allowance), and to inspect the
emitted C, the measurements and the subsystem's structure instead of taking the description at
its word. The questions:

1. **Domain fit.** Are borrowed ideas adapted to Scaly's workload (CPU C, small and medium blocks
   that fit in cache, nested horizon graphs, multistage Hessians), or do foreign assumptions leak
   in, or are load-bearing parts missing?
2. **General rules.** Is any heuristic, threshold, branch or test Pin tuned to one benchmark or
   to a stale hardware assumption, where a general step should do the work?
3. **Issue boundaries.** Does the change bandage something that belongs upstream, or pull in
   policy that belongs to a later issue? Are the *Left out* items, their owners and the proposed
   follow-ups scoped accurately?
4. **One-way pipeline.** Does each fact or decision have one owner that later stages consume?
5. **Ground truth.** Do the claims, the benchmark explanations and the *Left out* root causes
   match the emitted C and the raw numbers?
6. **The whole subsystem.** Across the package, does the conceptual surface stay cohesive and lean
   relative to the design target? Cohesion matters more than line count.
7. **The design and the Pins.** Did the work expose a flaw in the decided design or in an issue's
   Pin list that should be revised before the next issue starts?

Scope and output: "Do not edit files. Do not comment on the pull request or the issue. Do not
review code style, lint, types, test hygiene or local edge cases, which other reviewers cover.
Return at most 5 structural findings, each backed by code, emitted C or a measurement, or
`aligned` when there are none." Each finding carries one tag, and the most severe one is the
verdict:

- **`fix-here`**: an overfit, a hack or unneeded complexity to remove within the issue, or a
  *Left out* diagnosis or owner to correct. Fix before marking the pull request ready.
- **`update-downstream`**: fine to merge, but downstream issues, design notes or Pins should
  change before the next issue starts. Record it under *Review* in the description.
- **`escalate`**: merging would lock in a broken abstraction, a wrong pass boundary or a
  misleading baseline. Keep the pull request in draft and bring the evidence to the maintainer.
  Do not start a redesign on your own.

It gets a delta check only when a `fix-here` finding led to a structural change of the code.

## Optional reviews

Each runs only when a maintainer asks for it by name. Keep briefs and memos in gitignored
`internal/scratch/<topic>_<date>/`, never only in `/tmp`, and record the synthesis in the issue or
pull request. Commit a note under `internal/notes/` only when the outcome is a durable design
document that `core_compiler_roadmap.md` does not cover.

- **Design panel.** For a decision that is hard to undo, send the same brief to the reviewer for
  taste, the reviewer for bugs and the big-picture reviewer, and to the second reviewer for taste
  for the hardest decisions. Ask each for a recommendation and its main risks. Sort the findings
  into act on, consider, noted and dismissed, and say where the models agree.
- **`design-bakeoff`.** For an architecture question with several plausible answers. Two or three
  architects on different models each get the same question, the same evidence and a worktree,
  and each builds a small working slice of its own design with a measurement the others can
  check. Then each criticises the other proposals. Nobody reviews its own design, and the thread
  that asked proposes none. Report where they agree, what each withdrew and what each critique
  found, and let the maintainer choose. The slices are evidence and are never merged.
- **`fresh-eyes`.** For a compiler branch built from several parts, before its review. One
  reviewer for taste gets the diff, the standards and the mantra of `AGENTS.md`, and nothing
  else: no issue, no description, no decisions, no history. It answers one question: what here
  could be deleted, merged, or replaced by a general step that already exists? Its findings are
  "act on" or "note" like any other.

## Record

The pull request shows the result, not the rounds. Post no review comments. Put one line in the
description, naming every reviewer that ran:

```text
Reviewed by <model> (<effort>) at <commit>; fixes confirmed at <commit>. Open: <point> | none.
```

A big-picture review appears on that line with its verdict, and its `update-downstream` or
`escalate` items are listed right underneath under *Review*.

Report the findings and how you handled each one to the caller. If a reviewer failed, timed out,
was cut short or hit a usage limit, mark it missing on the review line and tell the caller. Retry
a missing review once. If it is still missing, the pull request may be marked ready only with
that stated first under *Review* in its description, and the maintainer decides whether to merge
without it.
