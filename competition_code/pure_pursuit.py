import numpy as np


class PurePursuit:

    def __init__(self, points):
        self._set_path(points)

    def _set_path(self, points):
        points = np.asarray(points, dtype=float)
        segments = np.roll(points, -1, axis=0) - points
        lengths = np.linalg.norm(segments, axis=1)
        valid = lengths > 1e-08
        if not np.all(np.isfinite(points)) or np.count_nonzero(valid) < 3:
            raise ValueError(
                "Pure pursuit requires a finite, nondegenerate closed path."
            )
        self.points = points[valid].copy()
        self.segments = np.roll(self.points, -1, axis=0) - self.points
        self.lengths = np.linalg.norm(self.segments, axis=1)
        self.distances = np.r_[0.0, np.cumsum(self.lengths[:-1])]
        self.length = float(np.sum(self.lengths))

    def command(
        self,
        position,
        yaw,
        speed,
        front_offset,
        wheelbase,
        minimum,
        time_gain,
        maximum,
        gain=1.0,
    ):
        values = (
            yaw,
            speed,
            front_offset,
            wheelbase,
            minimum,
            time_gain,
            maximum,
            gain,
        )
        if (
            not np.all(np.isfinite(values))
            or wheelbase <= 0
            or minimum <= 0
            or (maximum < minimum)
            or (time_gain < 0)
            or (gain <= 0)
        ):
            raise ValueError("Invalid pure pursuit geometry or lookahead settings.")
        forward = np.array([np.cos(yaw), np.sin(yaw)])
        left = np.array([-forward[1], forward[0]])
        rear = (
            np.asarray(position, dtype=float)[:2] + (front_offset - wheelbase) * forward
        )
        if not np.all(np.isfinite(rear)):
            raise ValueError("Pure pursuit received a nonfinite position.")
        fraction = np.clip(
            np.sum((rear - self.points) * self.segments, axis=1) / self.lengths**2,
            0.0,
            1.0,
        )
        projected = self.points + fraction[:, None] * self.segments
        index = int(np.argmin(np.sum((projected - rear) ** 2, axis=1)))
        progress = self.distances[index] + fraction[index] * self.lengths[index]
        lookahead = float(
            np.clip(minimum + time_gain * max(0.0, speed), minimum, maximum)
        )
        lookahead = min(lookahead, self.length * 0.49)
        target_s = (progress + lookahead) % self.length
        target = np.array(
            [
                np.interp(
                    target_s, self.distances, self.points[:, axis], period=self.length
                )
                for axis in (0, 1)
            ]
        )
        delta = target - rear
        x, y = (float(np.dot(delta, forward)), float(np.dot(delta, left)))
        squared = float(np.dot(delta, delta))
        recovery = x <= 0.0 and squared > 1e-08
        if recovery:
            angle = gain * np.arctan2(y, x)
        else:
            angle = gain * np.arctan(wheelbase * 2.0 * y / max(squared, 1e-08))
        return dict(
            angle=float(angle),
            lookahead=lookahead,
            target=target,
            rear=rear,
            chord=float(np.sqrt(squared)),
            recovery=recovery,
            rear_cross_track=float(np.dot(left, projected[index] - rear)),
        )
