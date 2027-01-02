# Crazyflie RRT Gate Navigation

Autonomous flight of a [Crazyflie](https://www.bitcraze.io/products/crazyflie-2-1-plus/) nano-quadrotor through a course of gates, while avoiding pillars whose exact positions are uncertain. The gate order is not fixed: the planner adapts to any sequence, including repeated gates.

A Rapidly-exploring Random Tree (RRT) planner computes the path before take-off. The flight controller then streams it to the drone through the same command interface in simulation ([PyBullet](https://pybullet.org/) with the real Crazyflie firmware in the loop) and on hardware.

<img src="docs/images/simulation_overview.png" alt="PyBullet simulation of a quadrotor flying through four square gates between pillars" width="700">

*The simulated course. Image from the AER1217 course material.*

## How it works

1. **Gate crossing.** Each gate gets an entry point, its center and an exit point along the gate's normal, so the drone crosses the 40 cm opening head-on.
2. **RRT search.** A random tree connects the exit of one gate to the entry of the next. It stays 0.36 m away from pillars and 0.40 m away from gate frames.
3. **Shortcuts.** Random shortcuts remove needless detours. Their number is kept low because long straight lines with sharp corners are hard for the drone to track.
4. **Trajectory.** The path is interpolated at 0.4 m/s into one reference point per control step (30 Hz), at a constant altitude of 1.0 m.
5. **Flight.** Take-off, hover, trajectory tracking (`cmdFullState`), hover at the target, landing and stop.

All tuning parameters are documented in `PlannerConfig` in [`gate_navigation/rrt_planner.py`](gate_navigation/rrt_planner.py).

## Repository structure

```
├── run_simulation.py            # Entry point: runs one flight in PyBullet
├── config/
│   └── four_gate_course.yaml    # Gate order, course layout, noise, simulation settings
├── gate_navigation/             # This project's code
│   ├── rrt_planner.py           # RRT planner and trajectory interpolation
│   ├── flight_controller.py     # Flight phases and drone commands
│   └── sim_utils.py             # Command types, debugging PID controller, plotting
├── tests/                       # Unit tests of the planner and the controller
├── docs/images/
└── safe_control_gym/            # Simulation framework (third-party, see Credits)
```

## Installation

Requires Python 3.8 and a C compiler. Ubuntu 20.04 or 22.04 is recommended.

```bash
git clone https://github.com/thefranticbeing/crazyflie-rrt-gate-navigation.git
cd crazyflie-rrt-gate-navigation

conda create -n gate-navigation python=3.8
conda activate gate-navigation
pip install --upgrade pip
pip install -e ".[test]"
```

Then build [`pycffirmware`](https://github.com/utiasDSL/pycffirmware), the Python bindings of the Crazyflie firmware, next to this repository:

```bash
cd ..
git clone https://github.com/utiasDSL/pycffirmware.git
cd pycffirmware
git submodule update --init --recursive
sudo apt update && sudo apt -y install swig build-essential
cd wrapper
chmod +x build_linux.sh
./build_linux.sh
```

<details>
<summary>Building pycffirmware on macOS</summary>

Use SWIG 4.0, because the bindings do not compile with recent versions, and relax two checks of newer Clang versions. In `pycffirmware/wrapper`, with the `gate-navigation` environment active:

```bash
conda install -c conda-forge "swig=4.0"
export CSW_PYTHON=python
export CFLAGS="-Wno-implicit-function-declaration -Wno-int-conversion"
make CC=clang
python -m pip install -e .
```

</details>

## Usage

```bash
python run_simulation.py
```

This opens the PyBullet window, shows the planned trajectory, flies the course and prints a summary (gates passed, collisions, flight time).

| Goal | Command |
|---|---|
| Run without a window | `python run_simulation.py --kv_overrides quadrotor_config.gui=False` |
| Repeat the same path | `python run_simulation.py --kv_overrides planner_seed=0` |
| Move the pillars differently | `python run_simulation.py --kv_overrides quadrotor_config.seed=42` |
| Use another configuration | `python run_simulation.py --overrides path/to/config.yaml` |
| Run the tests | `pytest` |

### Choosing the gate order

Set `gate_sequence` in the configuration file to any order of the gates listed there. Gates may be repeated or left out, and the planner computes a new path for every sequence.

The simulator's own counter only follows the order in which the gates are listed in the configuration file. For any other sequence the drone still flies the requested order, but ignore "Gates passed" and "Target point reached" in the printed summary.

<details>
<summary>Running without pycffirmware</summary>

A simple Python PID controller can replace the firmware for debugging:

```bash
python run_simulation.py --kv_overrides use_firmware=False quadrotor_config.ctrl_freq=60 quadrotor_config.pyb_freq=240 quadrotor_config.episode_len_sec=40
```

It tracks the path less accurately than the firmware and often clips a gate or pillar (3 of 5 test flights), so do not use it to judge the planner.

</details>

## Results

**Simulation.** Both settings were tested on the same 60 randomized flights with the firmware in the loop. Each flight has its own planner seed, pillar offsets (up to ±0.2 m in x and y) and random force disturbances:

| Obstacle clearance | Successful flights* | Median flight time | Position RMSE |
|---|---|---|---|
| 0.36 m (default, as flown on hardware) | 58 of 60 | 33 s | 0.17 m |
| 0.45 m | 60 of 60 | 34 s | 0.17 m |

*\*All gates passed in the requested order, target reached, no collision. Flight time includes take-off and landing.*

Both failed flights hit a pillar that a large random offset had moved into the path. To use the wider margin, change `obstacle_clearance_radius` in `PlannerConfig`.

These flights used the default gate sequence. To check that the planner adapts, each of the 24 possible orders of the four gates was also flown once at the default clearance. All 24 flights were successful.

<img src="docs/images/planned_vs_flown.png" alt="Top view of the course with the planned path and the flown path through the gates" width="480">

*Top view of one simulated flight (planner seed 0, course seed 0).*

**Hardware.** An earlier version was flown on a real Crazyflie with a sequence of six gate passes. The drone completed the first four gate passes, with a position RMSE of 0.19 m, before its battery ran low.

### Limitations and next steps

- The reference contains positions only. Adding velocity and acceleration references would reduce the tracking lag.
- RRT finds a feasible path, not the shortest one. RRT* would give shorter and more consistent paths.
- The path is planned once, from nominal pillar positions. Replanning in flight from measured positions would remove the need for large safety margins.

## Changes to the original project files

This repository is a cleaned-up version of a course submission. Besides renaming and documentation, it fixes these problems:

- **Course height in the simulator.** The simulator added the height of a gate or pillar twice: gates were centered at 2.0 m and pillars floated 1.3 m above the ground, so the drone flew underneath them. Gates and pillars now stand at their specified heights, and pillars have their specified size (1.3 m tall, 12 cm in diameter).
- **Planning altitude.** The RRT could route a path over a pillar that was then flown at 1.0 m, through the pillar. The search now takes place at the flight altitude.
- **Skipped commands.** A rounding error could skip single commands such as landing. Every command is now sent exactly once.
- **Failed searches.** If no path is found, the planner now stops with an error instead of returning a partial path.

## Credits

Project by [thefranticbeing](https://github.com/thefranticbeing) for the course AER1217 *Development of Autonomous Unmanned Aerial Systems* at the University of Toronto (winter 2026).

The simulation framework in `safe_control_gym/`, `run_simulation.py` and `gate_navigation/sim_utils.py` are based on [safe-control-gym](https://github.com/utiasDSL/safe-control-gym) by the Dynamic Systems Lab and on the [AER1217 project template](https://github.com/FSC-Lab/AER1217_2026). If you use the framework in research, please cite the paper in [`safe_control_gym/CITATION.cff`](safe_control_gym/CITATION.cff).

## License

Released under the [MIT License](LICENSE).
