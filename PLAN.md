# Prepare the Scaly 0.2 alpha packages

[Issue 675](https://github.com/PREDICT-EPFL/scaly/issues/675) calls for two clean wheel installs, a core rollout, four solver runs, and stable resolution without a prerelease opt-in. The compatibility policy is in `docs/dev/versioning.md`.

- [x] Pin the release planner's coverage in `tests/test_release_workflow.py`. The test failed on the missing Fatrop entry.
- [x] Update the five manifests, `uv.lock`, and the planner in `.github/scripts/release.py`. All five alpha wheels built and resolved on macOS.
- [x] Extend the installed-wheel smoke programs to cover the core rollout and Fatrop. [Delegated smoke programs](t3-thread://v2/ff95a115-995d-4f2b-9975-21237915c575/thread:delegated-task:command%3Amcp%3A64eb6262-436c-464d-a446-dbebf3758895%3Adelegate-task%3Ac058e02e-6f53-46ec-aa1e-a70932f13236) started on December 28 on `ted/exercise-core-rollout-and-fatrop-in` and were integrated.
- [ ] Run clean dependency resolution from local wheels in CI and from staged TestPyPI wheels in release verification. The local stable `scaly[solvers]` check resolved `scaly==0.1.1` and its stable plugins with the alpha wheels visible.
- [ ] Run the branch checks and independent review, then remove this plan.

## Decisions

- Use `0.2.0a1` for the core and all four compatible plugins. The shared version identifies this batch while each distribution keeps an independent version and a compatible range in its metadata.
- Let pip resolve each install from a wheel directory and the ordinary index. Release verification downloads the selected TestPyPI wheels into that directory. The clean environments and the install report cover both the requirements and the wheel source.

## Left out

- Publication, tagging, and deployment. [Issue 674](https://github.com/PREDICT-EPFL/scaly/issues/674) covers GitHub prerelease visibility and Pages.
- The existing Platforms failure in the just-in-time compilation index check is tracked in [issue 740](https://github.com/PREDICT-EPFL/scaly/issues/740).
