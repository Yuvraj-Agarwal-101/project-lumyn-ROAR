import numpy as np


class HybridSteering:

    def __init__(self, distances, curvature, length):
        self.distances = np.asarray(distances, dtype=float)
        self.curvature = np.asarray(curvature, dtype=float)
        self.length = float(length)
        self.reset()

    def reset(self):
        self.selected = "pure_pursuit"
        self.weight = 0.0
        self.previous_progress = self.previous_time = self.previous_collisions = None

    def update(
        self,
        progress,
        speed,
        sim_time,
        collisions,
        enter,
        exit,
        minimum,
        preview_time,
        maximum,
        clearance,
        transition,
    ):
        values = (
            progress,
            speed,
            sim_time,
            enter,
            exit,
            minimum,
            preview_time,
            maximum,
            clearance,
            transition,
        )
        if (
            not np.all(np.isfinite(values))
            or not 0 <= exit < enter
            or minimum <= 0
            or (maximum < minimum)
            or (preview_time < 0)
            or (clearance < 0)
            or (transition < 0)
        ):
            raise ValueError("Invalid hybrid steering thresholds or preview settings.")
        horizon = min(
            self.length * 0.49,
            float(np.clip(minimum + max(0.0, speed) * preview_time, minimum, maximum)),
        )
        back = min(clearance, self.length * 0.49)
        start = progress - back
        span = back + horizon
        relative = (self.distances - start) % self.length
        query = np.r_[0.0, relative[relative <= span], span] + start
        curvature = np.interp(query, self.distances, self.curvature, period=self.length)
        peak = float(np.max(np.abs(curvature)))
        dt = (
            0.05
            if self.previous_time is None
            else max(0.0, sim_time - self.previous_time)
        )
        jump = (
            0.0
            if self.previous_progress is None
            else abs(
                (progress - self.previous_progress + self.length / 2) % self.length
                - self.length / 2
            )
        )
        reset = (
            self.previous_time is None
            or sim_time < self.previous_time
            or (
                collisions is not None
                and self.previous_collisions is not None
                and (collisions != self.previous_collisions)
            )
            or (jump > max(50.0, 4.0 * speed * min(dt, 0.2) + 10.0))
        )
        if reset:
            self.selected = "stanley" if peak >= enter else "pure_pursuit"
        elif self.selected == "pure_pursuit" and peak >= enter:
            self.selected = "stanley"
        elif self.selected == "stanley" and peak <= exit:
            self.selected = "pure_pursuit"
        desired = float(self.selected == "stanley")
        if reset or transition == 0:
            self.weight = desired
        else:
            self.weight += float(
                np.clip(
                    desired - self.weight,
                    -min(dt, 0.1) / transition,
                    min(dt, 0.1) / transition,
                )
            )
        self.previous_progress, self.previous_time, self.previous_collisions = (
            progress,
            sim_time,
            collisions,
        )
        active = (
            self.selected if self.weight in (0.0, 1.0) else "blend_to_" + self.selected
        )
        return dict(
            selected=self.selected,
            active=active,
            weight=self.weight,
            peak=peak,
            horizon=horizon,
        )
