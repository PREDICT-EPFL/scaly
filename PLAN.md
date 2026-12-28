# Prepare the Scaly 0.2 alpha packages

[Issue 675](https://github.com/PREDICT-EPFL/scaly/issues/675) calls for two clean wheel installs, a core rollout, four solver runs, and stable resolution without a prerelease opt-in. The compatibility policy is in `docs/dev/versioning.md`.

- [ ] Pin the release planner's coverage in `tests/test_release_workflow.py`.
- [ ] Update the five manifests, `uv.lock`, and the planner in `.github/scripts/release.py`. Build and resolve the candidate wheels locally.
- [ ] Extend the installed-wheel smoke programs to cover the core rollout and Fatrop. This can run alongside metadata and installer work.
- [ ] Run clean dependency resolution from local wheels in CI and from staged TestPyPI wheels in release verification. Check installed versions, dependencies, and stable resolution.
- [ ] Run the branch checks and independent review, then remove this plan.

## Decisions

- Use `0.2.0a1` for the core and all four compatible plugins. The shared version identifies this batch while each distribution keeps an independent version and a compatible range in its metadata.

## Left out

- Publication, tagging, and deployment. [Issue 674](https://github.com/PREDICT-EPFL/scaly/issues/674) covers GitHub prerelease visibility and Pages.
- The existing Platforms failure in the just-in-time compilation index check is tracked in [issue 740](https://github.com/PREDICT-EPFL/scaly/issues/740).
