# Personal VR deployment branch

The maintained branch is `personal/blindpeg-vr` in
<https://github.com/wuhongwei-szu/AIRSEAI-2.0/tree/personal/blindpeg-vr>.
It starts at the original PR18 commit
`c214a247337dcf8c6d3eb1862d4e025320446d60`; the upstream history and `main`
remain available. No upstream pull request is part of this integration.

This branch contains the deployed OpenXR controller/head-camera fixes,
durable recording and recovery support, and the blind-peg VR physics fix.
The latter uses the existing TGS position-iteration setting (128 iterations)
only for VR collection of `blind_peg_insertion`. Gains, force limits, jaw
closure, simulation timestep, and expert/evaluation physics are preserved.
The effective physics settings are written to each collection report.

Native replay of recorded left/right controller inputs reduced stationary
grasp wrist drift from about 3 degrees to about 0.46 degrees. A controlled
50 mm forward move after a recorded grasp reached about 49.94 mm on both
arms while retaining the peg. Releasing the clutch still produced about
1.3 mm lateral drift. These measurements come from a simulation replay of recorded inputs.
The project page also shows [how arm, starting pose and success criteria affect the result](https://wuhongwei-szu.github.io/wuhongwei-szu/p/blindpeg/).

Use `origin` for development and pushes. `upstream` is for explicitly
reviewed source updates only. Server and local checkouts should have the
same commit and no tracked-file differences after synchronization.
Runtime data, generated assets, Python environments and network/TLS
configuration stay outside the tracked source tree and are not part of
the equality claim. Never publish private access files in this fork.

For future updates: inspect local and server changes, commit and push to
the personal branch, deploy that exact commit, then verify tracked-file
hashes and relevant behavior. Preserve active collection and local data.


## Changes in this fork

| Area | What to inspect |
| --- | --- |
| OpenXR input | [Controller mapping](../src/sim/teleop_openxr.py) keeps the last accepted gripper command across a pause or rejected input. |
| Recording | [Recovery](../src/sim/collection_recovery.py) checks each episode against its original attempt before publishing a rebuilt dataset. |
| Tactile startup | [Process cleanup](../src/sensors/tactile_process.py) releases shared memory and process references after failed initialization. [Tests](../tests/test_openarms_record.py) distinguish a sensor error from a worker that never answers. |
| Evaluation | [Shared cursor](../src/gym_airseai/env.py) publishes the next state before releasing the file lock so sibling workers can take turns. |

## Offline recovery checks

When raw attempts are available, recovery compares the original merge's
`meta/source_episodes.json` against each retained recording in attempt order.
A missing or inconsistent source list leaves the old batch in place under
`paths.original_completed`. A separate rebuild must pass the same checks
before appearing under `paths.completed`. Review any `status: error` even
when the rebuild succeeds. Interrupted clips retain empty training splits.
Recovery for an already completed session remains idempotent.

Run `python -m pytest tests/test_collection_recovery.py tests/test_gym_airseai.py`
in the CPU test environment. The Gym client uses its existing strided state
counter on systems without file locking. Linux workers flush the counter
before releasing the shared lock.
