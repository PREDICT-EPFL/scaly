---
name: design-bakeoff
description: Settle an architecture question with several plausible answers by having two or three models build small working slices with checkable measurements and cross-critique each other's proposals. Use only when a maintainer asks for it by name, never on your own initiative.
---

# Design bakeoff

Use a bakeoff for an architecture decision that is hard to undo and has several plausible answers,
where a working slice settles what an argument on paper cannot.

## Procedure

1. **Frame the question.** Write down the architecture question, the shared evidence, and what
   every prototype must show or measure so the other architects can check it. Keep briefs and
   memos in gitignored `internal/scratch/<topic>_<date>/`, never only in `/tmp`.

2. **Build competing slices.** Launch two or three architects on different models (chosen from the
   maintainer's private instructions — for example, the reviewer for taste, the big-picture
   reviewer, and the reviewer for bugs or the second reviewer for taste), each in its own worktree
   via `delegate_task` with `isolation: "worktree"`. Give every architect the exact same question
   and evidence. Each builds a small working slice of its own design with a measurement the others
   can reproduce, and writes its summary to `internal/scratch/<topic>_<date>/`. The coordinating
   thread proposes no design of its own. Ask each architect to send its results and critiques
   only to the coordinator. Keep preliminary measurements and rankings out of chat.

3. **Cross-critique.** Give each architect the other proposals — their diffs and measurements —
   never its own. Nobody reviews its own design. Ask each what holds up, what breaks, and whether
   it withdraws or narrows its own proposal on the evidence.

4. **Synthesize for the maintainer.** Once the critiques are in, send one comparison covering
   where the architects agree, what each withdrew, what each critique found and the trade-offs
   between the remaining designs. Let the maintainer choose.

5. **Record the outcome.** Record the synthesis in the relevant issue or pull request. Commit a
   note under `internal/notes/` only when the outcome is a durable design document that
   `internal/notes/core_compiler_roadmap.md` does not cover.

The prototype slices are evidence and are never merged.
