import numpy as np


class LocalFeedforwardWindow:

    def __init__(self, path_distances, track_length, segment_window):
        indices = tuple(segment_window)
        if (
            len(indices) != 4
            or any((int(i) != i for i in indices))
            or (
                not 0
                <= indices[0]
                < indices[1]
                < indices[2]
                < indices[3]
                < len(path_distances)
            )
        ):
            raise ValueError(
                "Local FF window needs four increasing waypoint indices on this path."
            )
        self.boundaries = np.asarray(path_distances)[list(indices)].astype(float)
        self.length = float(track_length)
        if (
            not np.all(np.isfinite(self.boundaries))
            or np.any(np.diff(self.boundaries) <= 0)
            or (not np.isfinite(self.length))
            or (self.length <= self.boundaries[-1])
        ):
            raise ValueError(
                "Local FF window needs positive spatial spans within a closed lap."
            )

    def scale(self, progress, minimum_scale, enabled=True):
        if (
            not np.isfinite(progress)
            or not np.isfinite(minimum_scale)
            or (not 0 < minimum_scale <= 1)
        ):
            raise ValueError("Local FF multiplier must be in (0, 1].")
        if not enabled:
            return 1.0
        s = progress % self.length
        start, full, release, end = self.boundaries
        if s <= start or s >= end:
            return 1.0
        if s < full:
            u = (s - start) / (full - start)
        elif s <= release:
            u = 1.0
        else:
            u = (end - s) / (end - release)
        weight = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
        return float(1.0 - (1.0 - minimum_scale) * weight)
