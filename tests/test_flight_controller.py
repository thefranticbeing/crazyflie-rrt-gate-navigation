"""Tests of the command sequence sent to the drone. They need PyBullet, but not the firmware."""
import numpy as np
import pytest

pytest.importorskip("pybullet")

from gate_navigation.flight_controller import Controller  # noqa: E402
from gate_navigation.sim_utils import Command  # noqa: E402
from tests.test_rrt_planner import GATES, GOAL, OBSTACLES, START, crossed_gates  # noqa: E402

CTRL_FREQ = 30


def make_controller(use_firmware=True, **kwargs):
    initial_obs = [START[0], 0, START[1], 0, 0.03, 0, 0, 0, 0, 0, 0, 0]
    info = {
        "ctrl_timestep": 1 / CTRL_FREQ,
        "ctrl_freq": CTRL_FREQ,
        "nominal_gates_pos_and_type": GATES.tolist(),
        "nominal_obstacles_pos": OBSTACLES.tolist(),
        "x_reference": [GOAL[0], 0, GOAL[1], 0, GOAL[2], 0, 0, 0, 0, 0, 0, 0],
        "quadrotor_kf": 3.16e-10,
    }
    return Controller(initial_obs, info, use_firmware, **kwargs)


@pytest.mark.parametrize("seed", range(10))
def test_every_phase_command_is_sent_exactly_once_and_in_order(seed):
    controller = make_controller(planner_seed=seed)
    # Same time computation as the simulation loop, including its rounding errors.
    commands = [controller.cmdFirmware(i * (1 / CTRL_FREQ), None)[0]
                for i in range(controller.stop_step + 60)]

    phases = [c for c in commands if c not in (Command.NONE, Command.FULLSTATE)]
    assert phases == [Command.TAKEOFF, Command.GOTO, Command.NOTIFYSETPOINTSTOP,
                      Command.GOTO, Command.LAND, Command.STOP]
    assert commands.count(Command.FULLSTATE) == len(controller.ref_x)


def test_every_reference_point_is_tracked():
    controller = make_controller(planner_seed=0)
    sent = [controller.cmdFirmware(i * (1 / CTRL_FREQ), None) for i in range(controller.stop_step)]
    positions = np.array([args[0] for command, args in sent if command == Command.FULLSTATE])
    np.testing.assert_array_equal(
        positions, np.column_stack([controller.ref_x, controller.ref_y, controller.ref_z]))


def test_controller_flies_the_requested_sequence():
    sequence = [3, 1, 4, 2, 3]
    controller = make_controller(planner_seed=0, gate_sequence=sequence)
    assert crossed_gates(controller.waypoints) == sequence


def test_interface_must_match_the_selected_mode():
    with pytest.raises(RuntimeError):
        make_controller(use_firmware=True, planner_seed=0).cmdSimOnly(0.0, None)
    with pytest.raises(RuntimeError):
        make_controller(use_firmware=False, planner_seed=0).cmdFirmware(0.0, None)
