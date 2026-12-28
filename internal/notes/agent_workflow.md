> Maintained note on how Scaly's maintainers plan, dispatch and review work done by coding agents.
> In force since 2026-11-25. It replaces the design note of October 2026, which was kept outside
> the repository.

# Agent workflow

Issues become bigger. One issue describes one coherent result, one agent thread builds all of it
on one branch with the help of subagents, and it lands as one pull request that a maintainer
reviews from examples written when the feature was designed. That is the whole change. The rest
of this note says why, and how each step works.

[Tracking work](../../docs/dev/issue_tracking.md) stays the reference for the tracker itself:
labels, status, milestones and what an issue must state. It applies to every contributor, with or
without agents. This note covers only the part that involves agents, and the procedures themselves
are the skills in `.agents/skills/`.

## Contents

1. [The problems this answers](#the-problems-this-answers)
2. [The workflow in order](#the-workflow-in-order)
3. [What each thing is](#what-each-thing-is)
4. [Writing an issue](#writing-an-issue)
5. [Running an issue](#running-an-issue)
6. [Reviewing the pull request](#reviewing-the-pull-request)
7. [Optional reviews](#optional-reviews)
8. [Choosing what starts next](#choosing-what-starts-next)
9. [What needs a maintainer's word](#what-needs-a-maintainers-word)
10. [Rules that came from incidents](#rules-that-came-from-incidents)
11. [Skills and where things live](#skills-and-where-things-live)
12. [Decisions, and what they rejected](#decisions-and-what-they-rejected)

## The problems this answers

Until now an issue was sized to fit one agent thread and one small pull request, so that each
part could be reviewed thoroughly and poor code would be caught early. Measured on 2026-11-24, the
result was this:

- **Weak tests still merge.** The last 60 merged pull requests added 16,300 lines of tests for
  9,300 lines of source. The suite has needed two pruning passes (#260 and #460). The cause is a
  rule applied to small issues: the implementer writes one test per completion criterion, and the
  criterion of a small issue is often "this exists", so the test shows only that it exists.
- **Decisions are made without context.** An implementer reads one small issue. Anything that
  depends on the larger goal becomes either a question to the maintainer or a silent departure
  from the plan. #75 alone raised two such questions.
- **Follow-up issues pile up.** An implementer must not widen its issue, so whatever it finds
  becomes a new one. Between 2026-11-10 and 2026-11-24, 118 issues were opened and 106 closed.
  Of the 113 open issues, 43 were filed by agents. #75 produced three (#512, #513, #514).
- **Review is spread thin.** 120 pull requests merged in 13 days, with a median of 397 changed
  lines and 4 hours open. Each one is reviewed alone, so nobody checks that the parts fit.
- **Work that regenerates the C snapshots waits in line.** Such pull requests land one at a time,
  and a feature cut into six issues waits six times.

The opposite extreme failed too. The compiler run of 2026-11-10 started agents on the whole
roadmap at once. In 46 hours it merged about 95 pull requests, kept about 15 open at any time on
the same lowering code and snapshots, had 78 of 154 CI runs cancelled by a newer push in one day,
and stopped when the coordinating threads ran out of quota. Its mistakes were having no limit on
parallel work and letting pull requests collide, and small pull requests made the collisions
worse.

The workflow before both of these, described in the October note, also recorded problems that
still apply: decisions lost between threads, "done" meaning less than the maintainer's standard,
and repeated full reviews that find nothing after the first. Those answers stay: decisions are
written where the next planner looks, every change has checkable finish conditions, and a change
gets one review from another model and a short check on the fixes.

## The workflow in order

1. **A design discussion** between a maintainer and an agent ends with `record-decisions`. It
   presents one checklist: the decisions, and one issue per coherent result, each with its goal
   and the examples that must hold at the end. The maintainer approves the checklist, and only
   then are the design document and the issues written.
2. **`plan-next` proposes what to start.** It reads what is running, what is assigned and what
   would collide, and proposes an order. A maintainer approves.
3. **A maintainer starts one thread on the issue** with `implement`. The thread opens a draft pull
   request with its first commit, delegates parts to subagents when the issue is large, and
   integrates their work on its branch.
4. **The thread finishes** by pruning its tests, regenerating the snapshots once, getting one
   review from another model and writing the description the maintainer reviews from.
5. **A maintainer reviews** by comparing each example in the issue with what the description
   shows, reading the decisions the thread took, and merges.

A bug or a small task skips step 1. It is one issue, one thread and one pull request, as before.

## What each thing is

[Tracking work](../../docs/dev/issue_tracking.md) defines the milestone, the issue and the pull
request. An issue's thread adds two things that stay out of the tracker:

- **`PLAN.md` on the branch.** The thread's steps and their state. It lets a new thread resume the
  work until the thread moves decisions and remaining items to the draft before review.
  Steps never go into the issue.
- **Delegated task.** One part of an issue given to a subagent in its own worktree. It leaves no
  public record: no pull request, no issue, no tracker update.

## Writing an issue

An issue states:

- **The goal:** what a user or the compiler can do afterwards, and why it matters.
- **The examples:** what must be true at the end, each written as code.
- **What is out of scope**, when a reader could expect it to be included.
- **The design section** it implements.

An example pairs what goes in with what should come out: the Python a user writes and the C the
compiler should generate for it, or the error message, or the interface. Under it are two short
lists. **Pin** names what the review checks. **Leave free** names what the implementer decides.
This form was first used on 2026-11-19 for the linear-algebra and generated-solver issues, where
the maintainer agreed each target before any code was written. This example is from #496. Its
names are illustrative, and the two lists under it are from its draft:

```python
# lower triangle of an arrow matrix: (0,0) (1,1) (2,0) (2,1) (2,2)
K_type = sc.TensorType((3, 3), pattern=arrow)

@sc.function(sc.arg("K", K_type, layout="csc"), sc.arg("b", 3),
             outputs=sc.group(sc.arg("x", 3), sc.arg("status", status_type)))
def kkt_solve(K, b):
    return linalg.solve(K, b, assume="sym", ordering="natural")
```

```c
double d0  = K[0];
double l20 = K[1] / d0;
double d1  = K[2];
double l21 = K[3] / d1;
double d2  = K[4] - l20 * l20 * d0 - l21 * l21 * d1;
int32_t s  = unusable(d0, K[0]) ? 1 : unusable(d1, K[2]) ? 2 : unusable(d2, K[4]) ? 3 : 0;
double y2  = b[2] - l20 * b[0] - l21 * b[1];
x[2] = y2 / d2;
x[1] = b[1] / d1 - l21 * x[2];
x[0] = b[0] / d0 - l20 * x[2];
*status = s;
```

> **Pin:** no loop and no index table for a matrix under the budget. Each stored entry of `L` is
> computed once. The factor lives in C locals. The status never causes an early return.
>
> **Leave free:** the order of independent statements, the names, whether a division becomes a
> multiplication by a stored reciprocal.

A feature that touches several parts of the library gets one example per part. A change to the
generated entry point, for instance, would show the default entry, the CasADi export and a solver
bridge separately.

Not every issue needs target code. A measurement states its numbers as the gate, and a bug carries
its reproduction. Those are its examples.

`record-decisions` writes issues in this form, and checks the code and the existing issues when it
does, so that an issue is ready to start when it is created. Small existing issues that the new
one covers are closed as merged into it, with their content carried in its examples.

## Running an issue

`implement` is the only entry point, for a large issue and a small one alike.

- **One thread owns the issue.** It owns the branch, the pull request and its CI, and every
  decision inside the agreed design. A question reaches the maintainer only when it would change
  that design.
- **A draft pull request is open from the first commit.** Push when the files in scope change
  so other threads can spot overlaps. Batch edits within those files because each push cancels
  the previous CI run. Include plan cleanup in the push for review so approval alone costs no
  further CI run.
- **Each example becomes a test first**, of the kind the area prescribes, and fails on main for
  the reason the issue gives.
- **Large issues are delegated in parts.** The thread gives each subagent a part, a worktree and
  the files it owns, then merges the result into its branch and tests the affected parts. Whether to delegate
  is the thread's judgement. A small issue is written by the thread itself.
- **The thread may edit code.** It resolves conflicts, fixes CI failures and applies review
  remarks itself. When a fix made after the review changes logic in the intermediate
  representation (IR), differentiation or code generation, the reviewer checks that fix alone.
- **Work that serves the issue's goal is done in the issue.** It is added to `PLAN.md`, not filed
  as a new issue. The thread writes an example for it and marks it as added in the description,
  where the maintainer may refuse it.
- **Leaving something out needs a strong reason.** There are two: doing it would widen the issue
  beyond its goal, or it waits on work outside the issue. Each thing left out is named in the
  description with its reason, and the maintainer can refuse it. The thread files what remains in
  one batch once the pull request has merged.
- **If the design cannot work as written**, the thread stops that part and posts the evidence on
  the issue. The maintainer revises the design through `record-decisions`.

A part can land early when someone outside needs it. The thread finishes that part first, runs the
finishing steps on what exists, and opens a pull request that says `Part of #N`. After the merge
it rebases and continues, and the issue stays open. The part must stand on its own on main. Each
early landing costs a full review, so an issue that needs several was drawn wrong.

The finishing steps, in order:

1. Rebase onto main.
2. One pass over the branch's production code for changes that leave less code: helpers used once,
   functions more general than their callers, internal checks already guaranteed elsewhere. The
   rules against these bind agents while they write, yet such code still appears, most of all
   after delegated parts are merged, and it is only visible in the whole diff. The pass runs
   before pruning so that tests of deleted code go with it.
3. `prune-tests` on the tests the branch added or changed.
4. Regenerate the C snapshots, once. If another pull request that regenerates them is ready for
   review or queued, the thread waits for it to merge first.
5. The checks a merge needs, and the measurements the issue asks for, with raw data, profiles and
   emitted C kept in gitignored `benchmarks/results/<topic>_<date>/` (summarized in the pull
   request description; nothing one-off committed under `internal/notes/`). A change to semantics,
   code generation or differentiation also runs the slow random programs,
   `uv run -m tests.fuzz.slice`.
6. `cross-review`: one review from another model, then a short check on the fixes. Only a reviewer
   whose finding led to a change is asked for that check, and only about that change. A reviewer
   that approved, or whose findings changed nothing, has nothing to confirm.
7. The description, as the next section says.

## Reviewing the pull request

The description is what the maintainer reads, so it carries the review. It holds:

1. **Each example from the issue, with the real before and after.** The maintainer compares what
   was promised with what was delivered.
2. **The decisions the thread took** where the design was silent, each with the alternative.
3. **What was left out**, with the reason for each.
4. **The other model's verdict**, the points it left open, and anything it could not check.
5. **The measurements**, where the issue asked for them.

The maintainer reads the examples, the decisions and the test names, and relies on the other
model's review for the rest of the lines. Reading less per line is the accepted cost of this
workflow. It is acceptable for three reasons. Reviewing every small pull request did not stop
weak tests. The examples were agreed before the code existed. And correctness in the IR,
differentiation and code generation does not rest on a maintainer reading lines: each example is
a differential test against NumPy or an unrolled reference, and every change to what the compiler
computes or emits gets a second review that looks only for bugs. Such a change, unless it is a
small bug fix, and any non-mechanical change in a milestone of several issues also get a
big-picture review that checks the diff, emitted C and measurements against the roadmap and
sibling issues.

Compiler changes come in two classes, told apart by what the change does and not by the directory
it touches. A refactor that moves, renames or simplifies code in `ir/`, `ad/` or `passes/` cannot
change a value, a derivative or a line of C. The full suite with byte-identical C snapshots proves
that, and it gets the ordinary single review. A change to semantics, code generation or
differentiation is high risk: it gets the differential test, the slow random programs, the review
for bugs and, unless it is a small bug fix, the big-picture review. Until 2026-12-28 every edit
under those directories counted as high risk, so a rename paid for the review for bugs and a main
review at raised effort, and the label stopped saying which changes deserve them. A refactor that
changes a snapshot or what a test expects is high risk from then on.

## Optional modes

Two more procedures exist for the cases the ordinary workflow does not cover. Each has its own
skill and runs only when a maintainer asks for it by name.

- **`design-bakeoff`**, for an architecture question with several plausible answers. Two or three
  architects on different models each build a small working slice of their own design, with a
  measurement the others can check, and then criticise the other proposals. Nobody reviews its own
  design. The compiler rebuild of 2026-12-25 was chosen this way: of three proposals, one became
  the frame, one gave an operation and a correctness rule that were kept, and one was withdrawn
  by its author on its own evidence. A working slice settles what an argument on paper cannot.
  It costs several agents for the length of the trial, so it is for decisions that are hard to
  undo.
- **`fresh-eyes`**, for a compiler branch built from several parts. One reviewer gets the diff and
  the project's standards and nothing else: no issue, no description, no history. It answers one
  question, what here could be deleted, merged or replaced by a general step that already exists.
  A reviewer that has read the reasons for each part tends to accept each part, and the thread
  that built them has the same blind spot.

The maintainer who agreed the examples reviews the pull request. When the other one reviews, they
read and agree the examples before the work starts. Either may read the draft pull request and
the plan during implementation and object early.

Main takes squash merges, and GitHub's default commit message for them is the pull request's
title and description. With the review written in the description, that setting should become
"Pull request title". The commit then carries the title and the pull request number, which leads
to the description. What is lost is the summary in `git log` for someone reading offline.

## Choosing what starts next

`plan-next` answers one question: what do we start now? It does not reshape issues that a design
discussion wrote. It changes an issue's content only when the code has changed since the issue was
written. The one thing it creates is an issue that groups loose bug reports and agent follow-ups
in the same code, since those never had a design discussion.

It reads the draft pull requests to see what running work touches, and proposes issues that do not
collide with it or with each other. Two issues collide when they edit the same code. A claim that
they do names the file and the function.

**Assignment** tells the maintainers apart, and reads together with the status:

| On the issue | Meaning | To take it |
|---|---|---|
| Unassigned | Free | Take it |
| Assigned, Todo or Backlog | Someone wants to do it soon | Ask them |
| Assigned, In progress or In review | Being worked on now | Ask them, and expect a no |

Asking can happen anywhere, including in a chat between the maintainers. The outcome goes on the
issue, because agents only see the tracker. An agent never takes an assigned issue on its own. It
brings the question to whoever started it.

**How much runs at once** has no fixed number per person. Three things limit it:

- Issues running at the same time must not collide.
- Pull requests that regenerate the snapshots land one after another. Two such issues can be
  worked on together. The second rebases, regenerates and reruns its checks after the first merges.
- Every issue ends in a review by a maintainer. This is the limit to watch, since several large
  reviews arriving on the same day are worse than the same work arriving in sequence.

Each maintainer also keeps their own rule on usage limits, since every running issue is a long
thread.

**An issue that depends on another** depends on what is on main, never on a branch. If it needs
part of an issue that is still running, that part either moves into the issue that needs it, or
lands early as described above, or the second issue waits.

## What needs a maintainer's word

A question that starts with "what if" is brainstorming. The agent answers it and starts no thread,
no worktree and no subagent for it, however promising the idea looks. Agents are quick to turn a
question into a running experiment, and an experiment nobody asked for uses quota, leaves a
worktree behind and has to be read by someone.

Merging or queueing a pull request, pushing to the default branch, and running a release or
deployment workflow each need the maintainer's explicit consent, given for that action. Consent
for one merge does not cover the next. Nothing technical asks for that consent. The repository's
ruleset for `main` requires the merge queue and the `ci` check but no approval from a maintainer,
and no deny rule in an agent's settings blocks these actions. That is the maintainers' choice, so
the rule holds only because `AGENTS.md` states it and every agent follows it.

## Rules that came from incidents

- **Never edit a worktree while pytest or a build runs against it.** The suite takes minutes and
  its workers import the files at different moments, so an edit made during a run gives failures
  that belong to neither version of the code. Try a fix in a scratch copy of the worktree, or wait
  for the run to end.
- **Regenerate the node-ID baseline with the recipe exactly as `docs/dev/contributing.md` writes
  it.** The recipe discards pytest's error output. With `2>&1` in its place, a message can land in
  the middle of a node ID and corrupt `tests/baseline/pytest_nodeids.txt`.
- **Word the brief of the reviewer for bugs neutrally.** Ask for "differential correctness
  verification" and for "counterexamples". Leave out "attack", "hunt", "fuzzer", "exploit" and
  "sanitize". A provider's safety filter can read a request to find inputs that break a C code
  generator as a request to break into something: in #705 it stopped the usual reviewer for bugs
  twice, and another model took its place. When that happens again, the thread starts the same
  brief on the fallback named in the maintainer's private instructions, without asking, and names
  the model that ran on the review line.
- **Keep the note of an experiment before its worktree goes.** An experimental worktree that
  produced a design note worth keeping is not settled or snoozed until the note is committed under
  `internal/notes/` or its summary is attached to a GitHub issue. A note that lives only in a
  worktree's gitignored scratch directory disappears with the worktree, and the next discussion
  repeats the experiment.

## Skills and where things live

| Where | What it holds |
|---|---|
| This note | Why the workflow is what it is, the sequence, and each decision with what it rejected |
| `docs/dev/issue_tracking.md` | The tracker rules and the form of an issue, for every contributor |
| `.agents/skills/` | The procedures |
| Each maintainer's private instructions | Which model fills each role and which one replaces a reviewer that a provider refuses, their machines, their usage rule |

The skills that form this workflow move into the repository so that both maintainers run the same
ones: `implement`, `plan-next`, `record-decisions`, `cross-review`, `design-bakeoff`, `fresh-eyes`
and `prune-tests`.
They are written for Scaly: they name its checks and its tracker directly, and they name T3 Code's
tools directly, since both maintainers use it. They never name models, because the maintainers use
different ones.

A skill states the rules that are specific to Scaly, with the reason when the reason is not
obvious. It does not spell out steps that a current model takes unaided, such as how to call a
tool the harness already documents, and it does not repeat a rule that another skill owns.

They name six roles, and each maintainer's private instructions say which model fills each and
at which effort:

| Role | What it does |
|---|---|
| The implementer | Writes the delegated parts of an issue |
| The reviewer for taste | Reviews design, public interfaces, user-facing behaviour and the shape of generated C |
| The second reviewer for taste | Reviews what the first one wrote |
| The reviewer for prose | Reviews documentation |
| The reviewer for bugs | Looks for bugs and edge cases with their reproductions, and adds a review to every high-risk change |
| The big-picture reviewer | Audits high-risk changes other than small bug fixes, and non-mechanical changes in a milestone of several issues, against the roadmap, sibling issues, emitted C and complexity targets |

Each skill still says to use it only when a maintainer or another skill asks for it by name, so
that an outside contributor's agent never runs into them.

A maintainer who has a personal skill with the same name must remove or rename it. Claude Code
gives a personal skill priority over a project skill of the same name, and Codex lists both
without choosing.

## Decisions, and what they rejected

1. **An issue is one coherent result, not one small step.** Rejected: issues sized for one small
   pull request, for the problems listed at the top.
2. **Two levels only, milestone and issue.** Rejected: parent issues with planned sub-issues.
   Sub-issues written at design time were a guess about which parts someone else would wait for.
   They looked arbitrary to whoever did the work and could not be judged by anyone outside it, and
   the draft pull request already shows which parts are done. Also rejected: a third level for the
   sections of the compiler run. Milestones do that job and need no closing by hand.
3. **A design discussion writes issues that are ready to start.** Rejected: a second pass in
   `plan-next` that reshapes every issue. Design and planning are apart in time, not in kind, and
   a mandatory second pass could not be explained to a new collaborator.
4. **One thread per issue, which may edit code, with subagents for the parts.** Rejected: a
   coordinator that never edits code and starts a separate top-level thread per part. That needed
   messages relayed between threads, watches handed over, and a subagent for every CI failure.
5. **One entry point, `implement`.** Rejected: separate `coordinate` and `implement` skills. A
   small issue is a large one with a single part.
6. **No stacked pull requests.** A stack meant "review these one by one, in order", which this
   workflow gives up. Rejected along with it: a stack that another thread watches in order to
   build on an unmerged part.
7. **No design skill.** Design discussions stay free in form. Their ending is scripted by
   `record-decisions`, and the form of an issue is defined once, in `issue_tracking.md`.
8. **Milestones are capabilities, and a release is a list of them.** Rejected: one milestone per
   release, which held 95 issues for 0.2.0 and said nothing about progress on any capability.
   Rejected too: a release field on each issue, since the project works on one release at a time.
9. **No new word for a group of work.** "Lane" was tried and dropped. In Scaly it already means a
   vector lane, and the roadmap uses it for its order of work.
10. **Status is GitHub's built-in issue status, and the GitHub Project is retired.** An open issue
    is in Backlog, Todo, In progress or In review, and closing it makes it Done, Not planned or
    Duplicate. GitHub moves it on assignment and when a linked pull request opens or becomes
    ready, so a thread rarely sets it. There is no status for postponed or unassessed work: both
    stay in Backlog, which is acceptable for two maintainers. Rejected: keeping the Project, whose
    status had to be kept in step with the issues. Rejected on 2026-11-25, two days after GitHub
    released the built-in statuses: a custom `workflow status` field of the organization, which
    was set on every issue for a day, was hidden from outside contributors and moved with nothing.
11. **High risk names what a change does, not where it is.** A change to semantics, code
    generation or differentiation is high risk. A refactor in the same directories that keeps the
    generated C byte for byte is not. Rejected: every edit under `ir/`, `ad/` or `passes/` as high
    risk, which gave a rename the review for bugs and a main review at raised effort.
12. **Consent is a rule, not a lock.** Merges, pushes to the default branch and release or
    deployment workflows need a maintainer's explicit consent, and nothing technical asks for it.
    Rejected: a more restrictive repository ruleset, and deny rules in the agents' settings.
13. **A fix is checked by the reviewer that asked for it.** Rejected: a check from every reviewer
    after every fix.
