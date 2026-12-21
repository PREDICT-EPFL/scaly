# Closed-loop control examples

Each script runs a controller written with Scaly against a simulated plant. At every step it solves
an optimization problem, applies the first control to the plant and starts again from the new
state. The controllers solve with IPOPT, except the oscillating masses, which use the PIQP solver
that Scaly generates in [`piqp_scaly`](../piqp_scaly). At the end, each script prints a one-line
summary of the episode. The docstring at the top of each script describes its problem.

| Example | Controller | Episode |
| --- | --- | --- |
| [Chain of masses](chain.py) | Model predictive control (MPC) of five masses joined by springs, 12 steps ahead | 90 steps |
| [Race car](race_car.py) | MPC of a bicycle model, 50 steps ahead, that keeps the car's front corners near the center line | One lap of the `fsds_competition_1` track |
| [Neural-process MPC](neural_mpc.py) | MPC of a Furuta pendulum with a trained network as its model, 12 steps ahead | 100 steps of swinging up and holding |
| [Unbumpercars](unbumpercars.py) | A safety filter for eight cars, built on a control barrier function | 200 steps |
| [Oscillating masses](oscillating_masses.py) | MPC of two masses on springs, 10 steps ahead, whose states start close to their bounds. The generated solver is set up once and updated with the new state at every step | 40 steps |

The race track and the two trained networks are in [`data/`](data).

## Run and record

Run the scripts from the repository root, with the development dependencies installed:

```sh
uv run examples/closed_loop/chain.py
```

Pass `--record` with a file name to write a Foxglove recording of the episode: the scene, the
applied controls and the solver's statistics at every step. `oscillating_masses.py` does not record.

```sh
uv run examples/closed_loop/race_car.py --record race_car.mcap
```

The drawing code the four scripts that record share is in [`recording.py`](recording.py).

## Open a recording

In Foxglove Desktop:

1. In the Layouts menu, import the layout named after the script, such as
   `race_car.foxglove-layout.json`, and select it.
2. Open the recording with **Cmd/Ctrl+O**, or pass its absolute path to `foxglove-studio`.
