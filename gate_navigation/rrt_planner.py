"""RRT path planner for flying a quadrotor through gates in any requested order.

Pipeline
--------
1. For every gate, build an entry point, the gate center and an exit point that
   lie on the gate's normal, so the drone crosses the opening head-on.
2. Connect consecutive gates (exit -> next entry) with a Rapidly-exploring
   Random Tree (RRT) that avoids inflated obstacles and gate frames.
3. Shorten each RRT path with random shortcuts.
4. Interpolate the waypoints at constant speed into one reference point per
   control step.

The whole flight takes place at a single altitude, so the search runs in the
horizontal plane at that altitude. Collision checks therefore describe exactly
the path that is flown.

This module only depends on NumPy and can be used and tested without PyBullet.
"""
from dataclasses import dataclass

import numpy as np


class PlanningError(RuntimeError):
    """Raised when no collision-free path can be found."""


@dataclass(frozen=True)
class PlannerConfig:
    """Tuning parameters of the planner (SI units)."""

    # Flight region (the lab's usable space).
    x_bounds: tuple = (-3.5, 3.5)
    y_bounds: tuple = (-3.5, 3.5)

    # Constant altitude of the whole trajectory.
    flight_altitude: float = 1.0
    # Largest accepted offset between a gate center and the flight altitude. The
    # opening is only 0.40 m tall, so a larger offset would clip the frame.
    max_gate_altitude_error: float = 0.10

    # Obstacle clearance, measured from the nominal pillar axis. It leaves room for
    # the pillar radius (0.06 m), the drone and most of the position noise. It does
    # not cover the worst case: with +/- 0.2 m of noise in both x and y, a pillar
    # can be 0.28 m from its nominal position (see "Results" in README.md).
    obstacle_clearance_radius: float = 0.36
    # Vertical margin above a pillar before the drone may fly over it.
    obstacle_clearance_margin: float = 0.05

    # Keep-out radius around every gate center. It must be smaller than
    # `gate_offset`, otherwise the entry and exit points would be invalid.
    gate_clearance_radius: float = 0.40
    # Distance from the gate center to its entry and exit points.
    gate_offset: float = 0.41

    # RRT parameters.
    rrt_step: float = 0.12  # Length of one tree extension.
    goal_probability: float = 0.12  # Chance of sampling the goal itself.
    goal_distance_threshold: float = 0.12  # Distance at which to try to connect.
    rrt_iterations: int = 5000  # Samples per attempt.
    rrt_attempts: int = 3  # Fresh trees to grow before giving up.

    # Number of random shortcuts to try. Kept low on purpose: heavy smoothing
    # creates long straight lines joined by sharp turns, which the Crazyflie
    # tracks poorly.
    smoothing_attempts: int = 10

    # Points checked along a segment during collision checking.
    segment_samples: int = 20

    # Reference speed along the path.
    speed: float = 0.40


class RRTGatePlanner:
    """Plans a collision-free path through the gates in any requested order."""

    def __init__(self, gates, obstacles, config=None, seed=None):
        """Store the course layout and validate it.

        Args:
            gates (array-like): One row per gate, [x, y, z, roll, pitch, yaw, type],
                where z is the height of the gate center.
            obstacles (array-like): One row per pillar, [x, y, z, roll, pitch, yaw],
                where z is the height of the top of the pillar.
            config (PlannerConfig, optional): Tuning parameters.
            seed (int, optional): Seed for the random sampling. Use a fixed value
                to get the same path on every run.
        """
        self.config = config if config is not None else PlannerConfig()
        self.gates = np.array(gates, dtype=float)
        self.obstacles = np.array(obstacles, dtype=float)
        # A private generator keeps the planner reproducible and independent of
        # any other code that uses NumPy's global random state.
        self.rng = np.random.RandomState(seed)

        cfg = self.config
        if cfg.gate_clearance_radius >= cfg.gate_offset:
            raise ValueError("gate_clearance_radius must be smaller than gate_offset.")

        # Pillars that end below the flight altitude can be flown over.
        tall_enough = self.obstacles[:, 2] + cfg.obstacle_clearance_margin >= cfg.flight_altitude
        self._obstacles_xy = self.obstacles[tall_enough, :2]
        self._gates_xy = self.gates[:, :2]

    # ------------------------------------------------------------------
    # Gate geometry
    # ------------------------------------------------------------------
    def gate_points(self, gate):
        """Return the (x, y) entry, center and exit points of one gate.

        The normal of a gate with yaw angle psi is [-sin(psi), cos(psi)]. The entry
        and exit points sit `gate_offset` before and after the center along it.
        """
        center = np.array(gate[:2], dtype=float)
        yaw = gate[5]
        normal = np.array([-np.sin(yaw), np.cos(yaw)])

        entry_point = center - self.config.gate_offset * normal
        exit_point = center + self.config.gate_offset * normal
        return entry_point, center, exit_point

    # ------------------------------------------------------------------
    # Collision checking
    # ------------------------------------------------------------------
    def points_are_valid(self, points):
        """Return True if every (x, y) point is in bounds and clear of all objects."""
        cfg = self.config
        points = np.atleast_2d(points)

        in_bounds = (
            (points[:, 0] >= cfg.x_bounds[0]) & (points[:, 0] <= cfg.x_bounds[1]) &
            (points[:, 1] >= cfg.y_bounds[0]) & (points[:, 1] <= cfg.y_bounds[1])
        )
        if not in_bounds.all():
            return False

        for centers, radius in (
                (self._obstacles_xy, cfg.obstacle_clearance_radius),
                (self._gates_xy, cfg.gate_clearance_radius)):
            # Distance from every point to every object, shape (points, objects).
            distances = np.linalg.norm(points[:, None, :] - centers[None, :, :], axis=2)
            if (distances <= radius).any():
                return False
        return True

    def segment_is_valid(self, start, end):
        """Return True if the straight line from `start` to `end` is collision-free."""
        alphas = np.linspace(0.0, 1.0, self.config.segment_samples)[:, None]
        return self.points_are_valid((1.0 - alphas) * start + alphas * end)

    # ------------------------------------------------------------------
    # RRT
    # ------------------------------------------------------------------
    def _sample_point(self, goal):
        """Sample a random point, or the goal itself with probability `goal_probability`."""
        cfg = self.config
        if self.rng.rand() < cfg.goal_probability:
            return goal.copy()
        return np.array([self.rng.uniform(*cfg.x_bounds), self.rng.uniform(*cfg.y_bounds)])

    def _steer(self, node, target):
        """Move from `node` towards `target` by at most one RRT step."""
        direction = target - node
        distance = np.linalg.norm(direction)
        if distance < 1e-9:
            return node.copy()
        return node + (min(self.config.rrt_step, distance) / distance) * direction

    @staticmethod
    def _extract_path(nodes, parents, index):
        """Walk from a node back to the root and return the path in flight order."""
        path = []
        while index != -1:  # The root's parent is -1.
            path.append(nodes[index].copy())
            index = parents[index]
        path.reverse()
        return path

    def _grow_tree(self, start, goal):
        """Grow one RRT from `start`. Return a path to `goal`, or None on failure."""
        cfg = self.config
        nodes = np.empty((cfg.rrt_iterations + 2, 2))
        nodes[0] = start
        parents = [-1]

        for _ in range(cfg.rrt_iterations):
            sample = self._sample_point(goal)

            # Extend the tree from the node that is closest to the sample.
            count = len(parents)
            nearest = int(np.argmin(np.linalg.norm(nodes[:count] - sample, axis=1)))
            new_point = self._steer(nodes[nearest], sample)
            if not self.segment_is_valid(nodes[nearest], new_point):
                continue
            nodes[count] = new_point
            parents.append(nearest)

            # Finish as soon as the goal is close and directly reachable.
            if (np.linalg.norm(new_point - goal) <= cfg.goal_distance_threshold
                    and self.segment_is_valid(new_point, goal)):
                nodes[count + 1] = goal
                parents.append(count)
                return self._extract_path(nodes, parents, count + 1)
        return None

    def connect(self, start, goal):
        """Return a collision-free list of points from `start` to `goal`.

        Raises:
            PlanningError: If every attempt fails. Flying a partial path could hit
                an obstacle, so the planner never returns one.
        """
        start, goal = np.array(start, dtype=float), np.array(goal, dtype=float)
        if self.segment_is_valid(start, goal):
            return [start, goal]

        for _ in range(self.config.rrt_attempts):
            path = self._grow_tree(start, goal)
            if path is not None:
                return self._smooth(path)
        raise PlanningError(f"RRT found no path from {start.round(2)} to {goal.round(2)}.")

    def _smooth(self, path):
        """Shorten a path by directly joining random pairs of non-adjacent points."""
        for _ in range(self.config.smoothing_attempts):
            if len(path) <= 2:
                break
            i = self.rng.randint(0, len(path) - 2)
            j = self.rng.randint(i + 2, len(path))
            if self.segment_is_valid(path[i], path[j]):
                path = path[:i + 1] + path[j:]
        return path

    # ------------------------------------------------------------------
    # Full course
    # ------------------------------------------------------------------
    def plan(self, start, goal, gate_sequence):
        """Plan a path from `start` to `goal` through the gates in order.

        Args:
            start (array-like): Start position; only x and y are used.
            goal (array-like): Final position; only x and y are used.
            gate_sequence (sequence of int): Gate numbers in flight order, counted
                from 1 as on the course map. A gate may appear more than once.

        Returns:
            ndarray: Waypoints of shape (N, 3) at the flight altitude.
        """
        self._check_sequence(gate_sequence)

        waypoints = [np.array(start[:2], dtype=float)]
        for gate_number in gate_sequence:
            entry_point, center, exit_point = self.gate_points(self.gates[gate_number - 1])
            # Skip the first point of each new piece: it is already in the list.
            waypoints.extend(self.connect(waypoints[-1], entry_point)[1:])
            # The crossing itself is a straight line through the opening. It is
            # inside the gate's keep-out zone, so it is added without a check.
            waypoints.extend([center, exit_point])
        waypoints.extend(self.connect(waypoints[-1], goal[:2])[1:])

        altitude = np.full(len(waypoints), self.config.flight_altitude)
        return np.column_stack([waypoints, altitude])

    def _check_sequence(self, gate_sequence):
        """Reject unknown gate numbers and gates the flight altitude would miss."""
        cfg = self.config
        for number in gate_sequence:
            if not 1 <= number <= len(self.gates):
                raise ValueError(f"Gate {number} does not exist; use 1 to {len(self.gates)}.")
            height = self.gates[number - 1, 2]
            if abs(height - cfg.flight_altitude) > cfg.max_gate_altitude_error:
                raise ValueError(
                    f"Gate {number} is centered at {height:.2f} m, but the flight altitude is "
                    f"{cfg.flight_altitude:.2f} m. The drone would hit the frame.")


def interpolate_path(waypoints, speed, ctrl_freq):
    """Turn waypoints into a constant-speed reference with one point per control step.

    Args:
        waypoints (ndarray): Path of shape (N, 3).
        speed (float): Flight speed in m/s.
        ctrl_freq (int): Control frequency in Hz.

    Returns:
        ndarray: Reference positions of shape (T, 3).
    """
    reference = [waypoints[0]]
    for start, end in zip(waypoints[:-1], waypoints[1:]):
        length = np.linalg.norm(end - start)
        if length < 1e-9:  # Repeated waypoint.
            continue
        duration = max(length / speed, 1.0 / ctrl_freq)
        steps = max(int(np.ceil(duration * ctrl_freq)), 1)
        for k in range(1, steps + 1):
            alpha = k / steps
            reference.append((1.0 - alpha) * start + alpha * end)
    return np.array(reference)
