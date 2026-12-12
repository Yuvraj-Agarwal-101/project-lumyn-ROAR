import bisect
import json
import math
from pathlib import Path
import numpy as np


class FixedPathSpeedProfile:

    def __init__(self, solution, model_path=None, acceleration_scale=0.9):
        if not 0 < acceleration_scale <= 1:
            raise ValueError("Acceleration scale must be in (0, 1].")
        model_path = (
            Path(model_path)
            if model_path
            else Path(__file__).with_name("speed_model.json")
        )
        self.model = json.loads(model_path.read_text())
        self.speed_knots = self.model["speed_knots_mps"]
        self.acceleration_knots = self.model["observed_acceleration_mps2"]
        if (
            len(self.speed_knots) < 2
            or len(self.speed_knots) != len(self.acceleration_knots)
            or any(
                (
                    not math.isfinite(v)
                    for v in self.speed_knots + self.acceleration_knots
                )
            )
            or any((a >= b for a, b in zip(self.speed_knots, self.speed_knots[1:])))
            or (min(self.acceleration_knots) <= 0)
            or any(
                (
                    a < b
                    for a, b in zip(
                        self.acceleration_knots, self.acceleration_knots[1:]
                    )
                )
            )
        ):
            raise ValueError(
                "Model needs increasing speed knots and positive, nonincreasing acceleration."
            )
        self.acceleration_scale = acceleration_scale
        self.braking_limit = (
            solution.braking_deceleration / solution.braking_distance_gain
        )
        self.lateral_limit = solution.max_lateral_acceleration
        if self.braking_limit <= 0 or self.lateral_limit <= 0:
            raise ValueError("Braking and lateral limits must be positive.")
        self.lengths = np.asarray(solution.segment_lengths, dtype=float)
        self.curvature = np.asarray(solution.path_curvature, dtype=float)
        self.track_length = solution.track_length
        self.path_distances = np.concatenate(([0.0], np.cumsum(self.lengths[:-1])))
        self.edge_curvature = 0.5 * (self.curvature + np.roll(self.curvature, -1))
        self.lateral_limits = np.asarray(
            getattr(
                solution,
                "path_lateral_acceleration_limits",
                np.full(len(self.lengths), self.lateral_limit),
            ),
            dtype=float,
        ).copy()
        if (
            self.lateral_limits.shape != self.lengths.shape
            or not np.all(np.isfinite(self.lateral_limits))
            or np.any(self.lateral_limits <= 0)
        ):
            raise ValueError(
                "Per-node lateral allowances must be finite, positive and match the path."
            )
        self.edge_lateral_limits = np.minimum(
            self.lateral_limits, np.roll(self.lateral_limits, -1)
        )
        self.braking_limits = np.asarray(
            getattr(
                solution,
                "path_braking_limits",
                np.full(len(self.lengths), self.braking_limit),
            ),
            dtype=float,
        ).copy()
        if (
            self.braking_limits.shape != self.lengths.shape
            or not np.all(np.isfinite(self.braking_limits))
            or np.any(self.braking_limits <= 0)
        ):
            raise ValueError(
                "Per-node braking limits must be finite, positive and match the path."
            )
        self.edge_braking_limits = np.minimum(
            self.braking_limits, np.roll(self.braking_limits, -1)
        )
        squared = np.asarray(solution.corner_speed_limits, dtype=float) ** 2
        if not all(
            (np.all(np.isfinite(v)) for v in (self.lengths, self.curvature, squared))
        ):
            raise ValueError("Profile inputs must be finite.")
        if np.any(self.lengths < 0) or np.any(self.curvature < 0):
            raise ValueError("Lengths and curvature magnitudes must be nonnegative.")
        for sweep in range(100):
            before = squared.copy()
            for i in range(len(squared)):
                j = (i + 1) % len(squared)
                squared[j] = self._reachable(squared[i], squared[j], i, False)
            for i in range(len(squared) - 1, -1, -1):
                j = (i + 1) % len(squared)
                squared[i] = self._reachable(squared[j], squared[i], i, True)
            if np.max(before - squared) <= 1e-05:
                break
        else:
            raise ValueError("Closed-lap speed profile did not converge in 100 sweeps.")
        self.sweeps = sweep + 1
        self.squared = squared
        self.speeds = np.sqrt(squared)
        launch = squared.copy()
        launch[0] = 0.0
        for i in range(len(launch) - 1):
            launch[i + 1] = self._reachable(launch[i], launch[i + 1], i, False)
        self.launch_squared = launch
        self.launch_active = True
        self.previous_s = None
        self.previous_position = None
        self.previous_collisions = None

    def engine_acceleration(self, speed):
        j = bisect.bisect_right(self.speed_knots, speed)
        if j == 0:
            value = self.acceleration_knots[0]
        elif j == len(self.speed_knots):
            value = self.acceleration_knots[-1]
        else:
            t = (speed - self.speed_knots[j - 1]) / (
                self.speed_knots[j] - self.speed_knots[j - 1]
            )
            value = (1 - t) * self.acceleration_knots[
                j - 1
            ] + t * self.acceleration_knots[j]
        return self.acceleration_scale * value

    def available_acceleration(self, mean_squared_speed, edge, braking):
        lateral_ratio = (
            mean_squared_speed
            * self.edge_curvature[edge]
            / self.edge_lateral_limits[edge]
        )
        grip_fraction = math.sqrt(max(0.0, 1.0 - lateral_ratio * lateral_ratio))
        base = (
            self.edge_braking_limits[edge]
            if braking
            else self.engine_acceleration(math.sqrt(max(0, mean_squared_speed)))
        )
        return base * grip_fraction

    def _reachable(self, fixed, upper, edge, braking):
        if self.lengths[edge] <= 1e-09:
            return min(fixed, upper)
        if upper <= fixed:
            return upper
        distance = self.lengths[edge]

        def feasible(candidate):
            capacity = self.available_acceleration(
                0.5 * (fixed + candidate), edge, braking
            )
            return candidate - fixed <= 2 * distance * capacity

        if feasible(upper):
            return upper
        lower = fixed
        for _ in range(30):
            middle = 0.5 * (lower + upper)
            if feasible(middle):
                lower = middle
            else:
                upper = middle
        return lower

    def _sample_squared(self, progress):
        if self.launch_active and progress < 0:
            return float(self.launch_squared[0])
        values = (
            self.launch_squared
            if self.launch_active and progress < self.track_length
            else self.squared
        )
        wrapped = progress % self.track_length
        i = int(np.searchsorted(self.path_distances, wrapped, side="right") - 1)
        i = max(0, min(i, len(values) - 1))
        fraction = (wrapped - self.path_distances[i]) / max(self.lengths[i], 1e-09)
        following = self.squared[0] if i + 1 == len(values) else values[i + 1]
        return float((1 - fraction) * values[i] + fraction * following)

    def reference_acceleration(self, progress, preview_distance=0.0, smoothing_m=5.0):
        if not math.isfinite(smoothing_m) or smoothing_m <= 0:
            raise ValueError(
                "Acceleration reference window must be finite and positive."
            )
        half = min(smoothing_m, self.track_length / 4.0) / 2.0
        lower = progress - half
        if self.launch_active:
            lower = max(0.0, lower)
        upper = progress + half
        preview = min(max(0.0, preview_distance), self.track_length)

        def reference_squared(s):
            return min(self._sample_squared(s), self._sample_squared(s + preview))

        acceleration = (
            0.5
            * (reference_squared(upper) - reference_squared(lower))
            / (upper - lower)
        )
        local_speed = math.sqrt(max(0.0, reference_squared(progress)))
        local_braking = float(
            np.interp(
                progress % self.track_length, self.path_distances, self.braking_limits
            )
        )
        return float(
            max(
                -local_braking, min(self.engine_acceleration(local_speed), acceleration)
            )
        )

    def target_squared(
        self,
        segment,
        fraction,
        progress,
        position,
        collision_count=None,
        preview_distance=0.0,
    ):
        position = np.asarray(position, dtype=float)
        collision_reset = (
            self.previous_collisions is not None
            and collision_count is not None
            and (collision_count != self.previous_collisions)
        )
        teleport = (
            self.previous_position is not None
            and np.linalg.norm(position - self.previous_position) > 20.0
        )
        if collision_reset or teleport:
            self.launch_active = True
        elif (
            self.previous_s is not None
            and self.previous_s > 0.75 * self.track_length
            and (progress < 0.25 * self.track_length)
        ):
            self.launch_active = False
        self.previous_s = progress
        self.previous_position = position.copy()
        self.previous_collisions = collision_count
        values = self.launch_squared if self.launch_active else self.squared
        j = (segment + 1) % len(values)
        next_squared = self.squared[0] if j == 0 else values[j]
        current = float((1 - fraction) * values[segment] + fraction * next_squared)
        future = progress + min(max(0.0, preview_distance), self.track_length)
        future_values = self.squared if future >= self.track_length else values
        wrapped = future % self.track_length
        k = int(np.searchsorted(self.path_distances, wrapped, side="right") - 1)
        k = max(0, min(k, len(values) - 1))
        t = (wrapped - self.path_distances[k]) / max(self.lengths[k], 1e-09)
        next_value = self.squared[0] if k + 1 == len(values) else future_values[k + 1]
        ahead = float((1 - t) * future_values[k] + t * next_value)
        return min(current, ahead)
