"""Flight controller: plans the course once, then streams commands to the drone.

The trajectory is computed when the controller is created. During flight,
`cmdFirmware` is called once per control step and returns the command for that
step through the same interface that Crazyswarm exposes for a real Crazyflie.

Flight phases at the default settings:

    take-off (4.0 s) -> settle (0.5 s) -> go to start (1.0 s) -> settle (0.5 s)
    -> track the trajectory (one reference point per control step)
    -> hover at the target (1.5 s) -> land (3.0 s) -> settle (0.5 s) -> stop
"""
from collections import deque

import numpy as np

from gate_navigation.rrt_planner import RRTGatePlanner, interpolate_path
from gate_navigation.sim_utils import Command, PIDController

# Used when the configuration does not set a sequence. Any order works, and gates may repeat.
DEFAULT_GATE_SEQUENCE = (1, 2, 3, 4)

# Duration of the flight phases, in seconds.
TAKEOFF_DURATION = 4.0
HOVER_DURATION = 1.0
LANDING_DURATION = 3.0
SETTLE_TIME = 0.5  # Pause between phases that lets the drone stabilize.


class Controller:
    """Plans a trajectory through the gates and converts it into drone commands."""

    def __init__(self,
                 initial_obs,
                 initial_info,
                 use_firmware: bool = False,
                 buffer_size: int = 100,
                 verbose: bool = False,
                 gate_sequence=DEFAULT_GATE_SEQUENCE,
                 planner_config=None,
                 planner_seed=None,
                 ):
        """Plan the full trajectory before take-off.

        Args:
            initial_obs (ndarray): Initial state of the quadrotor,
                [x, x_dot, y, y_dot, z, z_dot, phi, theta, psi, p, q, r].
            initial_info (dict): A priori information from the environment, with keys
                such as 'nominal_gates_pos_and_type' and 'nominal_obstacles_pos'.
            use_firmware (bool, optional): True to command the Crazyflie firmware
                (`cmdFirmware`), False for the Python PID controller (`cmdSimOnly`).
            buffer_size (int, optional): Size of the data buffers.
            verbose (bool, optional): Turn additional printouts on or off.
            gate_sequence (sequence of int, optional): Gate numbers in flight order.
            planner_config (PlannerConfig, optional): Planner tuning parameters.
            planner_seed (int, optional): Seed for a repeatable trajectory.
        """
        # Environment and control parameters.
        self.CTRL_TIMESTEP = initial_info["ctrl_timestep"]
        self.CTRL_FREQ = initial_info["ctrl_freq"]
        self.initial_obs = initial_obs
        self.VERBOSE = verbose
        self.BUFFER_SIZE = buffer_size

        # Course layout. The obstacle positions are nominal: the simulated pillars
        # are shifted randomly, which the planner's clearance radius accounts for.
        self.NOMINAL_GATES = initial_info["nominal_gates_pos_and_type"]
        self.NOMINAL_OBSTACLES = initial_info["nominal_obstacles_pos"]
        self.gate_sequence = tuple(gate_sequence)

        if use_firmware:
            self.ctrl = None
        else:
            # Simple PID controller, for debugging without pycffirmware.
            self.ctrl = PIDController()
            self.KF = initial_info["quadrotor_kf"]

        self.reset()
        self.interEpisodeReset()

        self.planner = RRTGatePlanner(
            self.NOMINAL_GATES, self.NOMINAL_OBSTACLES, planner_config, planner_seed)
        self._plan_trajectory(initial_info)
        self._schedule_phases()

    def _plan_trajectory(self, initial_info):
        """Compute the waypoints and the reference position for every control step."""
        # Both states are ordered [x, x_dot, y, y_dot, ...].
        start = (self.initial_obs[0], self.initial_obs[2])
        goal = (initial_info["x_reference"][0], initial_info["x_reference"][2])

        self.waypoints = self.planner.plan(start, goal, self.gate_sequence)
        reference = interpolate_path(self.waypoints, self.planner.config.speed, self.CTRL_FREQ)
        self.ref_x, self.ref_y, self.ref_z = reference.T
        self.ref_time = np.arange(len(reference)) / self.CTRL_FREQ

    def _schedule_phases(self):
        """Compute the control step at which each flight phase starts."""
        def steps(seconds):
            return int(round(seconds * self.CTRL_FREQ))

        self.goto_start_step = steps(TAKEOFF_DURATION + SETTLE_TIME)
        self.tracking_step = self.goto_start_step + steps(HOVER_DURATION + SETTLE_TIME)
        self.tracking_end_step = self.tracking_step + len(self.ref_x)
        self.hover_step = self.tracking_end_step + 1
        self.landing_step = self.hover_step + steps(HOVER_DURATION + SETTLE_TIME)
        self.stop_step = self.landing_step + steps(LANDING_DURATION + SETTLE_TIME)

    def _control_step(self, time):
        """Convert elapsed time to the index of the control step.

        The value is rounded, not truncated. Truncation is off by one whenever
        `time * CTRL_FREQ` lands just below an integer (e.g. 30.999999 for step 31),
        which could skip one of the single-step commands such as landing.
        """
        return int(round(time * self.CTRL_FREQ))

    def cmdFirmware(self, time, obs, reward=None, done=None, info=None):
        """Return the command to send to the Crazyflie at the current control step.

        Args:
            time (float): Elapsed time of the episode, in seconds.
            obs (ndarray): Vicon measurement [x, 0, y, 0, z, 0, phi, theta, psi, 0, 0, 0].
            reward (float, optional): Reward of the last step.
            done (bool, optional): Whether the episode has ended.
            info (dict, optional): Information about the last step.

        Returns:
            Command: Type of command (see `Command` in `sim_utils.py`).
            list: Arguments of the command.
        """
        if self.ctrl is not None:
            raise RuntimeError(
                "[ERROR] Using method 'cmdFirmware' but Controller was created with 'use_firmware' = False.")

        step = self._control_step(time)

        if step == 0:
            return Command.TAKEOFF, [self.planner.config.flight_altitude, TAKEOFF_DURATION]

        if step == self.goto_start_step:
            return Command.GOTO, self._goto_args(0)

        if self.tracking_step <= step < self.tracking_end_step:
            k = step - self.tracking_step
            position = np.array([self.ref_x[k], self.ref_y[k], self.ref_z[k]])
            # Velocity and acceleration references stay at zero and the heading is
            # fixed: turning while translating made the real drone unstable.
            velocity, acceleration, yaw, body_rates = np.zeros(3), np.zeros(3), 0.0, np.zeros(3)
            return Command.FULLSTATE, [position, velocity, acceleration, yaw, body_rates]

        if step == self.tracking_end_step:
            # Required before switching from low-level (cmdFullState) back to
            # high-level commands (goTo, land).
            return Command.NOTIFYSETPOINTSTOP, []

        if step == self.hover_step:
            return Command.GOTO, self._goto_args(-1)

        if step == self.landing_step:
            return Command.LAND, [0.0, LANDING_DURATION]

        if step == self.stop_step:
            return Command.STOP, []

        # Between phases the firmware keeps executing the previous command.
        return Command.NONE, []

    def _goto_args(self, index):
        """Arguments of a goTo command to one reference point: position, yaw, duration, relative."""
        position = [float(self.ref_x[index]), float(self.ref_y[index]), float(self.ref_z[index])]
        return [position, 0.0, HOVER_DURATION, False]

    def cmdSimOnly(self, time, obs, reward=None, done=None, info=None):
        """Return the target for the Python PID controller (debugging without firmware).

        Args:
            time (float): Elapsed time of the episode, in seconds.
            obs (ndarray): State [x, x_dot, y, y_dot, z, z_dot, phi, theta, psi, p, q, r].
            reward (float, optional): Reward of the last step.
            done (bool, optional): Whether the episode has ended.
            info (dict, optional): Information about the last step.

        Returns:
            ndarray: Target position.
            ndarray: Target velocity.
        """
        if self.ctrl is None:
            raise RuntimeError(
                "[ERROR] Attempting to use method 'cmdSimOnly' but Controller was created with 'use_firmware' = True.")

        # Hold the last reference point once the trajectory is finished.
        k = min(self._control_step(time), len(self.ref_x) - 1)
        return np.array([self.ref_x[k], self.ref_y[k], self.ref_z[k]]), np.zeros(3)

    def reset(self):
        """Initialize the data buffers and counters."""
        self.action_buffer = deque([], maxlen=self.BUFFER_SIZE)
        self.obs_buffer = deque([], maxlen=self.BUFFER_SIZE)
        self.reward_buffer = deque([], maxlen=self.BUFFER_SIZE)
        self.done_buffer = deque([], maxlen=self.BUFFER_SIZE)
        self.info_buffer = deque([], maxlen=self.BUFFER_SIZE)

        self.interstep_counter = 0
        self.interepisode_counter = 0

    def interEpisodeReset(self):
        """Initialize the learning timers that the episode summary reports.

        This controller does not learn between steps or episodes, so they stay at zero.
        """
        self.interstep_learning_time = 0
        self.interstep_learning_occurrences = 0
        self.interepisode_learning_time = 0
