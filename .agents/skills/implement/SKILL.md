---
name: implement
description: Build one Scaly issue end to end in its own worktree, from its examples and failing tests through delegated parts, the finishing steps, one cross-review and the pull request a maintainer reviews, then address that review. Use only when a maintainer or another skill asks for it by name, never on your own initiative.
---

# Implement an issue

The input is a Scaly issue, large or small. One thread owns it from the first commit to the merge:
the branch, the pull request, its CI and every decision inside the agreed design. Without an issue,
the input is a small change the maintainer describes, and [Without an issue](#without-an-issue)
says what changes.

[Tracking work](../../../docs/dev/issue_tracking.md) defines the form of an issue, its status and
what assignment means. [Agent workflow](../../../internal/notes/agent_workflow.md) gives the
reasons behind this procedure. Read the tracker through `inspect-issues` and change it through
`update-issues`.

This skill names roles, not models: **the implementer**, who writes delegated parts, and the
reviewers that `cross-review` lists. Your maintainer's private instructions say which model fills
each, on which machine work runs, and when to stop starting agents because of usage limits. If
they name no model for a role you need, ask once.

Invoking this skill authorizes committing, pushing the issue's branch, opening and updating its
pull request, delegating parts, and updating the issue. It does not authorize merging or queueing
a pull request, pushing to main, creating tags or releases, running the deployment workflows,
closing issues by hand, changing an issue's examples, or taking an issue assigned to someone
other than the maintainer who started you.

## Talking to the maintainer

Assume the maintainer reads only the [review handoff](#review-handoff). On every turn,
including after a review, CI notification or message from another thread, answer direct
questions and raise blockers and decisions immediately. For a decision, use your question tool
with the evidence, the choice and your recommendation. If blocked without an answer, stop your
watches and end with **Needs you** and the exact action.

Otherwise work quietly. Keep results, decisions, measurements, test counts and review findings
in the pull request description. If an update is required, name only the current activity.
If the only reason to reply is a wait, the entire reply is one sentence such as “Waiting for CI on
PR 751.” or “Waiting for the review of the fixes.” No recap or announcement of readiness.

## Start

Read the issue with `inspect-issues`, link it with `link_issue`, and give the thread a short title
that names the result, without the issue number. Work only in a linked worktree
(`git rev-parse --git-dir` and `--git-common-dir` differ). In the main checkout, stop and ask for
one.

**An issue that already has a branch and a draft pull request** was started by an earlier thread.
Confirm with the maintainer who started you that it has stopped, then resume from its branch, its
`PLAN.md` and the last comment on the issue. Read the thread and branch of each subagent that
`PLAN.md` lists as running, and merge or discard its work before giving its files to anyone else.
Without a `PLAN.md`, a pull request that is ready for review is at
[Checks and feedback](#checks-and-feedback), and a draft shows its progress in its commits and
description. Never open a second pull request.

**Otherwise, stop and report** if any of these holds:

- a blocker is open. An issue depends on what is on main, never on another branch.
- the issue is assigned to someone else
- another open pull request, drafts included, edits code this issue will edit (`gh pr list`, then
  `gh pr diff <n> --name-only`). Name the file and the function where they meet.
- the issue carries a `needs:` label. Its *Needs* section says what a maintainer must settle.
- the issue has no examples and is more than a bug with a reproduction or a measurement with
  its numbers. Recommend `record-decisions` to write them.

Then assign the issue to the maintainer who started you. GitHub moves it to In progress when the
draft pull request opens, and to In review when you mark it ready.

## Read

The design section the issue links and the roadmap's *Rules for every item*. For compiler work,
`internal/notes/compiler_maintenance_context.md`, which says how to write a compiler change and
what its class must show, and *Where to add things* in `docs/dev/codebase.md`. The tests and
examples the issue names on the frozen experimental branch, through `port-from-devrush`.

The decided design and the alternatives it rejected are fixed.

- **Where the design is silent,** decide, prefer the choice that is easy to undo, and record it
  with its alternative. Ask the maintainer only when the choice changes a public interface,
  changes behaviour the documentation states, or contradicts the design.
- **Where the design cannot work as written,** stop that part, post the evidence on the issue, and
  continue with the parts that do not depend on it. The maintainer revises the design through
  `record-decisions`.

## Plan, and open the draft

`PLAN.md` at the root of the worktree lists the parts of the work, and for each part the examples
it serves, the files it owns and its state, plus the thread, branch and start time of a delegated
part. It also holds *Decisions* and *Left out*. Steps live here and never in the issue or the
pull request. A small issue that you write alone in a few commits needs no `PLAN.md`: its
decisions and left-out items go straight into the description.

Commit, push and open a draft pull request at once with `pull_request_create`. Its description
starts as the issue's examples in a checklist and `Closes #N`, and an example is ticked when its
test passes on the branch. Push when the set of files changes or another thread needs the commit,
and batch related edits, because each push cancels the CI run of the one before.

## Turn the examples into tests

Before any implementation, write one test per example, of the kind the area prescribes: a
differential test against NumPy or an unrolled reference for the IR, differentiation and code
generation, and a check on the lowered program for a statement about loops, buffers or counts.

- Each item under **Pin** becomes an assertion. Nothing under **Leave free** is asserted.
- See each test fail on main for the reason the issue gives. Once the implementation passes it,
  perturb the implementation and see it fail again.
- An example of behaviour main already has needs no new test when an existing one asserts it.
  Name that test. An example on a documentation page is checked by running it.
- Add no other test, with two exceptions: a regression test for a bug found on the way, and a
  test a reviewer asks for with a reason. A test that only shows that new code exists is not
  written.

Commit the failing tests before delegating: a delegated worktree starts from your last commit.

## Build

Write a small issue yourself. Delegate when the issue has two or more parts that own different
files, with `delegate_task`, `isolation: "worktree"`, `role: "implementation"` and the
implementer's model, two at a time to begin with. Parts that edit the same function stay with one
writer, and a part that needs another starts after the first is merged. The brief is all the
subagent knows. It states:

- the issue's goal, the part, the examples it serves with their Pin and Leave free lists, the
  failing tests already on the branch, and the design section with what `PLAN.md` decided
- the files it owns, the files it must not touch, and any contract it shares with another part (a
  layout, a signature, a generated symbol), in the same words in both briefs
- the checks to run: both Ruff commands, `uv run ty check` and the tests of its part
- where raw measurements, emitted C and temporary scripts go: gitignored
  `benchmarks/results/<topic>_<date>/` or `internal/scratch/<topic>_<date>/`, never `/tmp` and
  never `internal/notes/`
- what it must not do: open a pull request, push, touch the tracker, file issues, weaken an
  assertion, regenerate the C snapshots, or widen its part
- one report to the calling thread alone with its branch and head commit, what it did and
  decided, the test results, and anything it found outside its part

Answer a subagent's question yourself, with `t3_pending_request`, when the issue or `PLAN.md`
settles it, and pass a permission request on to the maintainer. Read each returned diff before
merging it and restore any assertion it weakened, then run the tests of the parts merged so far.
After merging two parts that share a contract, run an example that crosses it. If a part misses
its examples, keep what is usable and delegate the remainder as a new part with a new brief. When
a design assumption fails, stop the subagents whose parts depend on it with `task_cancel`.

Never edit a worktree while pytest or a build runs against it: the run then tests a mix of two
states and describes neither. To try a fix during a long run, work in a scratch copy and bring it
over when the run has finished.

You may edit code throughout: conflicts, CI failures and review remarks are yours. A fix that
changes logic in the IR, differentiation or code generation after the review gets the delta check
that `cross-review` defines, from the main reviewer when no reviewer's finding asked for it.

What you or a subagent finds on the way goes one of two ways:

- **It serves the issue's goal:** add it to `PLAN.md` and do it. The goal bounds the issue, and
  the examples illustrate it. Write an example for the new work in the issue's form, test it like
  the others, and mark it "added by the thread" in the description. The maintainer may refuse it.
- **It does not:** add it to *Left out* with the reason and its owner. There are two good
  reasons: doing it would widen the issue beyond its goal, or it waits on work outside the issue,
  which you name. "It was not listed", "it is hard" and "it can come later" are not reasons. The
  owner is the open issue whose goal covers the item: look among the issues of the same milestone
  and the ones this issue blocks, then search the tracker for the item's topic. Name the owner as
  "#N", "#N, which does not say so yet" when its goal covers the item but its text does not, or
  "no issue".

If the issue turns out much larger than its one to three days, say so on the issue with what is
done and what remains. The maintainer decides whether a part lands early or the issue is split.

## Finish

In this order:

1. **Catch up with main.** Fetch and rebase onto `origin/main`, and push with
   `--force-with-lease` if that rewrote published commits. Resolve a conflict earlier, as soon as
   the draft shows one. If the branch changes generated C, keep your pull request in draft
   while another one that regenerates the snapshots is ready for review or queued, or is the one
   your start message says lands first. Once that one has merged, fetch and rebase again.
2. **Simplify.** Read the production code in `git diff origin/main...HEAD` once more for changes
   that leave less code: helpers used once, functions more general than their callers need,
   internal checks that an earlier check or a type already guarantees. Keep boundary validation,
   IR invariants and verifier checks: a check missing in the compiler rarely fails cleanly
   downstream, it yields a wrong derivative or wrong C. Stay inside the diff, and rerun the
   affected tests.
3. **Prune.** Run `prune-tests` on the tests the branch added or changed, with the issue as
   context.
4. **Regenerate the C snapshots, once,** and read their diff line by line. Regenerate the node-ID
   baseline with the recipe in `docs/dev/contributing.md`, exactly as written: with `2>&1` in
   place of its `2>/dev/null`, pytest's messages land inside node IDs and corrupt the baseline.
5. **Prove it.** Do what the table asks, move decisions and left-out items to the draft
   description, and commit the last changes together with the removal of `PLAN.md` and temporary
   review notes. Run the [pre-merge command](../../../AGENTS.md#commands), fix any failure, and
   push once for review. Measurements that need a pushed revision run on that head.

   | Change | Also needed |
   |---|---|
   | A compiler refactor that keeps the generated C | Snapshots byte-identical |
   | A change to semantics, code generation or differentiation | The slow random programs, `uv run -m tests.fuzz.slice`. Snapshots byte-identical, unless the issue says to regenerate them. Then the reviewed diff and measurements of source size, generation time and run time. |
   | User-visible feature | Its guide page and API entries, written with `write-docs`, and the README and `examples/` still running |
   | Bug fix | The new test reproduces the reported failure before the fix |
   | Performance claim | A measurement with `benchmark-study`. A quick timing is never evidence. |
   | Tooling or CI | The changed command run locally where possible, and the pull request's own CI run |

   Raw measurements, emitted C, logs, profiles and snapshot audits stay in gitignored
   `benchmarks/results/<topic>_<date>/` or `internal/scratch/<topic>_<date>/`, and their summary
   tables, commands and conclusions go in the description. Commit a concise README or a reusable
   driver script under `internal/notes/<topic>_<date>/` only when an open downstream issue depends
   on it, and never raw CSV, provenance JSON, logs or generated C.
6. **Review.** Run `cross-review` with the issue, the diff, your decisions and left-out items, and
   for a big-picture review the milestone name, the active design document and the paths of local
   measurements and emitted C. Record the verdict in the draft description as soon as it arrives,
   and batch the review fixes in one push before their delta check. On an `escalate` verdict, keep
   the pull request in draft and bring the evidence to the maintainer instead of redesigning on
   your own.
7. **Mark ready on GitHub.** Check again that no other pull request that regenerates the
   snapshots has become ready. Update the description and mark the pull request ready without
   another push, unless an `escalate` verdict holds it in draft. Check that the issue's status
   is In review.
   Marking ready on GitHub does not trigger the review handoff.

## The description

A maintainer reviews from the description, so write it for that. The visible part holds, in this
order:

1. **What changed and why**, in a few sentences a reader can follow without opening the issue.
2. **Examples.** Each example from the issue with the same input, what main does and what the
   branch does, using real output, and the name of its test. A pull request with an unmet Pin
   item stays in draft: meet it, or ask the maintainer to change the example. For an internal
   change, show what happens inside the compiler even when the output stays the same.
3. **Decisions.** Each choice you made where the design was silent, with the alternative, or
   "None".
4. **Left out.** Each item with its reason and its owner, or "None". The maintainer may refuse
   any of them.
5. **Review.** The line from `cross-review`, any `update-downstream` or `escalate` items, the
   points left open, and anything a reviewer could not check.
6. **Measurements**, when the issue asked for them.
7. `Closes #N`, or `Part of #N` for a part that lands early.

Below it, a `<details>` block labelled with your model and effort in `<summary>`, followed
by a blank line, holds the validation run, which model built which part, the
commands behind each number, the pruning report, and each review finding with how you handled it.

The title states the result in plain words. It becomes the commit on main.

## Checks and feedback

Watch the pull request with `watch_pull_request` and `until: "checks"`. On a wake, check the
current head and any outstanding reviews instead of restarting the watch or announcing the
event. For a routine pause, [name only the wait](#talking-to-the-maintainer). Never merge or
queue. The maintainer does both.

- **CI fails:** fix and push. A failure the project lists as a known flake gets one rerun with
  `ci_rerun`.
- **The code changes after the review**, through a fix or a rebase: rerun the checks it affects.
  If generated C could change, regenerate the snapshots and compare the diff with the reviewed
  one. Any hunk that differs gets a delta check from the main reviewer.
- **The maintainer reviews:** read the summary and the unresolved threads with
  `pull_request_read`. Treat each comment as a rule: a remark on one example applies to every
  example and every page the pull request touched. Fix, run the checks for what changed, push, and
  reply to each comment with `pull_request_respond`. Resolve the comments applied as written and
  leave open the ones you interpreted or dispute. A refused *Left out* item is work to do now,
  and the description and its evidence are updated when it is done.
- **It merges:** file each remaining *Left out* item with no issue as an issue in one batch, with
  `update-issues` and the label `source:agent`, each with its goal and whatever example or
  reproduction you have. For an item whose owner does not say so yet, add a line to that issue's
  scope instead, leaving its examples unchanged. Then unwatch.

## Review handoff

Send one message when the pull request is ready for human review,
checks are green on the current head and all delegated work, reviews and delta checks are done.
Stop the watch with `unwatch_pull_request` before handing back to the maintainer.
If a coordinator was named at launch, send the first handoff only to that thread. The maintainer
gets one handoff when all pull requests are ready, unless one must land early.
Raise blockers that need a maintainer and `escalate` verdicts at once, even on a draft. Link the
pull request, state its review and CI status, then answer one question:

> If the maintainer had only two minutes to review my work, where would I want them to look,
> and why?

Lead with that point and what is at stake. Always flag a missing review or an unresolved
decision. Do not recap the description, and when nothing stands out, send the status line alone.
After a round of maintainer review, send a fresh handoff directly to the maintainer once every
comment is answered and the head meets the same conditions. Include the comments you interpreted
or dispute and anything from the earlier handoff that still applies. A push, a green rerun or
a message from another thread alone warrants none.

## Landing a part early

When the maintainer says that other work needs a part of this issue now, finish that part first.
Then make a second branch from `origin/main` that holds only that part's commits and tests, and
open a pull request for it that says `Part of #N`. The part must stand on its own on main. Run
[Finish](#finish) and [The description](#the-description) on that branch, for the examples of
that part only. The issue's own draft stays open with `PLAN.md` in it, its status stays In
progress, and a comment on the issue says which part is in review. After the merge, fetch, rebase the
issue's branch and continue. *Left out* items are filed only when the issue's last pull request
has merged.

## Without an issue

The pull request is the record. Before writing code, take the request's examples, or write them in
a few lines, for the draft description. Recommend an issue, with a draft in the form
`docs/dev/issue_tracking.md` gives, and wait for the maintainer when the change needs a design
decision or reopens one, regenerates the C snapshots, is unlikely to fit one thread, or reaches
beyond what was described. Check again whenever the work grows.

The rest of this skill then applies, except that nothing reads or updates an issue, the
description names the pull request this change follows up, if any, and a handoff comment goes on
the draft pull request.

## Running out of time or budget

Update `PLAN.md`, or the draft's description when there is no plan, with what is done, what
remains and the state of every running subagent. Commit, push, and post a short comment on the
issue: the branch, what was run with its result, and what blocks. Leave the draft open. The next
thread starts from the comment, the branch and `PLAN.md`.
