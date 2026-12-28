---
name: update-issues
description: Create or update Scaly GitHub issues, their classification, dependencies, status, and progress or handoff records within an authorized task. Not for choosing tasks or resolving ownership conflicts. Use only when the user or another skill asks for it by name, never on your own initiative.
---

# Update Scaly issues

Read [the tracking conventions](../../../docs/dev/issue_tracking.md) and the issue's live
metadata, discussion, dependencies and related pull requests before changing it. GitHub Issues is
the actionable list. Pass `gh` the repository explicitly, `-R PREDICT-EPFL/scaly` unless the task
names another. Old todo IDs are not issue numbers: resolve one by searching issue bodies for it,
and do not create a duplicate task.

Apply only updates authorized by the current task. Using this skill does not authorize publishing
the backlog, choosing work, taking over an issue assigned to someone else, changing an issue's
examples, or committing and pushing code. Report missing access or conflicting ownership without
guessing a replacement.

Preserve unrelated labels, assignments and body content: add or remove the specific item
(`--add-label`, `--remove-label`, `--add-blocked-by`, `--add-assignee`, `--milestone`), and pass
multiline text with `--body-file`.

When writing an issue, follow *What an issue states* in the tracking conventions, and also:

- describe one coherent result, not a step toward one, and do not plan sub-issues
- write each example so that a reviewer can check it: target code with its Pin and Leave free
  lists, a command and its result, or an observable behaviour
- link the roadmap section or design note the issue implements, by its heading anchor, so that a
  revised decision can find every issue depending on it

Use kind labels and leave native issue types unset. Record prerequisites with dependency fields.
Origin describes where the report came from, not its priority or who implements it. An issue an
agent files on its own carries `source:agent` and stays in Backlog.

The status is GitHub's built-in issue status: Backlog, Todo, In progress or In review while the
issue is open. GitHub sets it by itself when someone is assigned (Todo), when a draft pull request
that says `Closes #N` is opened (In progress), and when that pull request is marked ready (In
review). Read the status first, and set it only when it is not what it should be, for example for
a pull request that says `Part of #N`, which does not link the issue. Closing an issue gives it
its closed status, so never set Done, Not planned or Duplicate by hand. The first command lists
the statuses with their ids:

```bash
gh api graphql -f query='{ repository(owner: "PREDICT-EPFL", name: "scaly") { planningStatuses(first: 20) { nodes { id name } } } }'
gh api graphql -f query='mutation($issue: ID!, $status: ID!) { setIssueStatus(input: {issueId: $issue, statusId: $status}) { clientMutationId } }' \
  -f issue="$(gh api repos/PREDICT-EPFL/scaly/issues/ISSUE -q .node_id)" -f status=STATUS_ID
```

A pull request says `Closes #N` when it completes the issue and `Part of #N` when it lands a part
early, and the issue stays open during implementation and review. Postponed work stays open in
Backlog. Declined or duplicate work is closed with that reason and an explanation, and an issue
folded into a larger one is closed as a duplicate with a comment naming the issue that carries
its content.

A progress or handoff note identifies the session by its branch or draft pull request and states
what is done, what remains, the validation run and the blockers. It does not replace the
contributor's own decisions about conflicts with a claiming protocol.

Re-read the issue and its status after updating. Before retrying a failed creation or comment,
check whether the first request succeeded, to avoid duplicates. Report what changed and any
unfinished update, without claiming success from the command alone.
