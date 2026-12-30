---
name: fresh-eyes
description: Audit a multi-part compiler branch with a fresh reviewer that sees only the diff and AGENTS.md, looking for anything to delete, merge, or replace with an existing general step. Use only when a maintainer asks for it by name, never on your own initiative.
---

# Fresh-eyes audit

Use a fresh-eyes audit on a compiler branch built from several parts, before its regular
`cross-review`. A reviewer that has read the reasons for each part tends to accept each part, and
the thread that built them has the same blind spot.

## Procedure

1. **Prepare the diff.** Make the branch's changes reachable as a commit or full diff against
   `origin/main`. Keep any scratch notes in gitignored `internal/scratch/<topic>_<date>/`, never
   only in `/tmp`.

2. **Launch one context-free reviewer.** Start the reviewer for taste (from the maintainer's
   private instructions) via `delegate_task` with `role: "review"`. Give it only:
   - the diff and read access to the branch,
   - `AGENTS.md` (its standards and the compiler mantra) and
     `internal/notes/compiler_maintenance_context.md`.

   Give it no issue text, no pull request description, no design notes, no prior decisions, and no
   conversation history.

3. **Ask one question.** What here could be deleted, merged, or replaced by a general step that
   already exists?

4. **Sort and report.** Sort every finding into "act on" or "note" before reporting. For a
   standalone audit, send the maintainer one synthesis. During implementation, fold accepted
   simplifications into the branch before `cross-review` and raise only decisions that need
   the maintainer. During implementation, record the synthesis in the pull request description
   even when nothing changes. For a standalone audit that changes the branch, record it in the
   issue or pull request.
