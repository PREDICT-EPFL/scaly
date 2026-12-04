The local branch is `part-f-index-division`. Runtime gathers now use a clamped read position in
both modes, so the existing symbolic bounds remove redundant coordinate divisions without
changing int64 arithmetic or removing guarded-read bounds checks. The new regression covers
inlined and staged 3-by-3 gathers, both modes and extreme invalid int64 indices in fill mode.
Before the fix its two promised-index cases failed and its two fill cases passed. The initial full
suites reported `4 failed, 5562 passed, 148 skipped in 165.91s` through Range IR, with exactly the
four assigned Cortex-M sparse failures, and `5698 passed, 16 skipped in 239.01s` through the default
compiler. After the fix all 30 Rangeify and embedded checks pass, including all four failures.
Ruff formatting, lint and ty pass. All 70 slow index-map cases pass. The first Range/IR group ran
beside both full suites and reported `1 failed, 512 passed in 75.12s`. Its sole failure was the
existing linear-growth timing assertion, with 1.462 seconds for depth 2,000 and 0.081 seconds for
depth 200. This construct has no gathers. Both full runs also failed only this timing assertion,
reporting `1 failed, 5569 passed, 148 skipped in 307.09s` for Range IR and
`1 failed, 5701 passed, 16 skipped in 227.05s` for the default compiler. The Range/IR group then
passed on its own, `513 passed in 23.61s`. The Range full suite then passed on its own,
`5570 passed, 148 skipped in 165.56s`. The final default suite passed on its own,
`5702 passed, 16 skipped in 136.32s`. All requested checks have passed, with no remaining failures.
The sparse solves retain only modulo-two integer arithmetic after this fix. Logs and generated C
in this directory are untracked and must not be committed.
