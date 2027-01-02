"""Tests of the RRT planner on the real course layout. They only need NumPy and PyYAML."""
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest
import yaml

from gate_navigation.rrt_planner import (
    PlannerConfig, PlanningError, RRTGatePlanner, interpolate_path)

CONFIG_FILE = Path(__file__).resolve().parents[1] / "config" / "four_gate_course.yaml"
CONFIG = yaml.safe_load(CONFIG_FILE.read_text())
COURSE = CONFIG["quadrotor_config"]
GATES = np.array(COURSE["gates"], dtype=float)
OBSTACLES = np.array(COURSE["obstacles"], dtype=float)
ALL_GATES = list(range(1, len(GATES) + 1))
START = (COURSE["init_state"]["init_x"], COURSE["init_state"]["init_y"])
GOAL = COURSE["task_info"]["stabilization_goal"]


def plan(sequence, seed=0, **kwargs):
    return RRTGatePlanner(GATES, OBSTACLES, seed=seed, **kwargs).plan(START, GOAL, sequence)


def crossed_gates(waypoints):
    """Gate numbers in the order in which the path visits their centers."""
    return [number for point in waypoints for number, gate in enumerate(GATES, start=1)
            if np.allclose(point[:2], gate[:2])]


def test_configured_sequence_only_uses_existing_gates():
    assert set(CONFIG["gate_sequence"]) <= set(ALL_GATES)


REPEATED_GATES = [(1, 3, 4, 2, 1, 4), (2, 2), (3,)]


@pytest.mark.parametrize("sequence", [*permutations(ALL_GATES), *REPEATED_GATES])
def test_gates_are_crossed_in_the_requested_order(sequence):
    waypoints = plan(sequence)
    assert crossed_gates(waypoints) == list(sequence)
    np.testing.assert_allclose(waypoints[0], [*START, 1.0])
    np.testing.assert_allclose(waypoints[-1], [GOAL[0], GOAL[1], 1.0])


@pytest.mark.parametrize("seed", range(20))
def test_path_keeps_clear_of_pillars_and_frames(seed):
    path = interpolate_path(plan(ALL_GATES, seed), speed=0.4, ctrl_freq=30)
    config = PlannerConfig()

    distances = np.linalg.norm(path[:, None, :2] - OBSTACLES[None, :, :2], axis=2)
    # 1 cm tolerance: segments are checked at discrete points.
    assert distances.min() > config.obstacle_clearance_radius - 0.01

    # Near a gate, the path must follow the gate's normal through its center.
    for x, y, _, _, _, yaw, _ in GATES:
        offset = path[:, :2] - (x, y)
        near = np.linalg.norm(offset, axis=1) < config.gate_clearance_radius - 0.01
        sideways = offset[near] @ np.array([np.cos(yaw), np.sin(yaw)])
        assert near.any()
        assert np.abs(sideways).max() < 0.01


def test_same_seed_gives_the_same_path():
    np.testing.assert_array_equal(plan(ALL_GATES, seed=7), plan(ALL_GATES, seed=7))


def test_reference_has_constant_speed_and_no_jumps():
    path = interpolate_path(plan(ALL_GATES), speed=0.4, ctrl_freq=30)
    assert np.linalg.norm(np.diff(path, axis=0), axis=1).max() <= 0.4 / 30 + 1e-9


@pytest.mark.parametrize("number", [0, 5])
def test_unknown_gate_is_rejected(number):
    with pytest.raises(ValueError, match="does not exist"):
        plan([1, number])


def test_gate_at_another_height_is_rejected():
    gates = GATES.copy()
    gates[1, 2] = 1.2
    with pytest.raises(ValueError, match="hit the frame"):
        RRTGatePlanner(gates, OBSTACLES).plan(START, GOAL, ALL_GATES)


def test_unreachable_goal_raises_instead_of_returning_a_partial_path():
    config = PlannerConfig(rrt_iterations=200, rrt_attempts=1)
    with pytest.raises(PlanningError):
        RRTGatePlanner(GATES, OBSTACLES, config, seed=0).connect(START, OBSTACLES[0, :2])
