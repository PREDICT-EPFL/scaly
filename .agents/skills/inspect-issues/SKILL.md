---
name: inspect-issues
description: Inspect Scaly GitHub issues, their status, dependencies, ownership, and overlapping work before planning or starting a task. Makes no tracker updates. Use only when the user or another skill asks for it by name, never on your own initiative.
---

# Inspect Scaly issues

[The tracking conventions](../../../docs/dev/issue_tracking.md) define the form of an issue and the
meaning of labels, statuses, assignment and milestones. GitHub Issues is the actionable list. Pass
`gh` the repository explicitly, `-R PREDICT-EPFL/scaly` unless the user names another repository
or issue URL. Old todo IDs are not issue numbers: resolve one by searching issue bodies for it.

Read an issue with its comments, its `blockedBy`, `blocking` and
`closedByPullRequestsReferences` fields, and the open pull requests, drafts included, with the
files they touch (`gh pr diff PR --name-only`). Many threads share one GitHub account and its
hourly API allowance, so read once and keep the result. Raise `--limit` above the default 30 when
completeness matters.

The status is GitHub's built-in issue status, which `gh issue view` does not return. Backlog also
holds what nobody has assessed yet, and a closed issue is Done, Not planned or Duplicate. In a
search, the qualifier takes the field's name with a hyphen.

```bash
gh api repos/PREDICT-EPFL/scaly/issues/ISSUE -q .status.name
gh api graphql --paginate -f query='query($endCursor: String) { repository(owner: "PREDICT-EPFL", name: "scaly") {
  issues(first: 100, states: OPEN, after: $endCursor) { pageInfo { hasNextPage endCursor }
    nodes { number title status { name } } } } }' \
  -q '.data.repository.issues.nodes[] | "\(.status.name)\t\(.number)\t\(.title)"'
```

How to read what you find:

- Read each prerequisite issue for its state and outcome. One closed as not planned does not
  prove that the behaviour exists, and an issue depends on what is on main, not on a branch. A
  mention is not a prerequisite.
- Assignment reads together with status: unassigned is free, assigned with Todo or Backlog means
  its assignee wants it soon, assigned with In progress means it is being worked on. Several agent
  sessions share one account, so the branch and the draft pull request identify the active work,
  not the assignee.
- Before recommending parallel work, read the design note and the
  [roadmap's order of work](../../../internal/notes/core_compiler_roadmap.md#order-of-work), and
  check the open pull requests for shared files, snapshot changes and shared contracts.

Return a concise briefing: the goal and examples, the planning metadata, unresolved prerequisites,
active work, overlap risks and the next useful action, with verified facts set apart from missing
information. Inspecting never claims work and never changes an issue or an authorization scope.
