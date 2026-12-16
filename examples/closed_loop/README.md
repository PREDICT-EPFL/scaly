# Closed-loop control examples

Each script builds a Scaly controller, solves it with IPOPT, and applies its first control to
a simulated plant. The scripts print a trajectory summary. Pass `--record` with an MCAP path
to record the scene, controls and solver telemetry.

| Example | Episode |
| --- | --- |
| [Chain of masses](chain.py) | Five masses, a 12-step prediction horizon and 90 plant steps |
| [Race car](race_car.py) | A 50-step prediction horizon and one lap of `fsds_competition_1` |
| [Neural-process MPC](neural_mpc.py) | A 12-step prediction horizon and 100 steps of Furuta pendulum swing-up and hold |
| [Unbumpercars](unbumpercars.py) | Eight cars and 200 steps with a hyperbolic control barrier filter |

## Run and record

From the repository root, run the examples with the development dependencies and IPOPT
installed. The Foxglove SDK and Pydantic are needed for recording.

```sh
uv run examples/closed_loop/chain.py --record chain.mcap
uv run examples/closed_loop/race_car.py --record race_car.mcap
uv run examples/closed_loop/neural_mpc.py --record neural_mpc.mcap
uv run examples/closed_loop/unbumpercars.py --record unbumpercars.mcap
```

The race track and the two trained model checkpoints come from the data directories under
`benchmarks/problems/`. Keep those directories in the checkout when running the scripts.

## Open a recording in Foxglove Desktop

1. In the Layouts menu, import the matching layout from this directory.
   For example, use `chain.foxglove-layout.json` with `chain.mcap`.
2. Select the imported layout.
3. Open the MCAP with **Cmd/Ctrl+O**, or pass its absolute path to `foxglove-studio`.
