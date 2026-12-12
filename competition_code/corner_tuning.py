import numpy as np
from local_feedforward import LocalFeedforwardWindow

MULTIPLIERS = ("ff_scale", "xt_scale", "preview_scale")


class CornerTuning:

    def __init__(self, table, path_distances, track_length):
        self.table = {name: dict(spec) for name, spec in table.items()}
        self.tapers = {}
        for name, spec in self.table.items():
            for key in MULTIPLIERS:
                value = float(spec.get(key, 1.0))
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f"Corner {name}: {key} must be positive.")
                spec[key] = value
            limit = spec.get("limit")
            if limit is not None and (not np.isfinite(limit) or limit <= 0):
                raise ValueError(f"Corner {name}: limit must be positive or None.")
            self.tapers[name] = LocalFeedforwardWindow(
                path_distances, track_length, spec["window"]
            )
        self.path_distances = np.asarray(path_distances, dtype=float)

    def weight(self, name, progress):
        return (1.0 - self.tapers[name].scale(float(progress), 0.5)) / 0.5

    def multiplier(self, progress, key):
        result = 1.0
        for name, spec in self.table.items():
            if spec[key] != 1.0:
                result *= 1.0 + (spec[key] - 1.0) * self.weight(name, progress)
        return result

    def apply_limits(self, limits):
        limits = np.asarray(limits, dtype=float).copy()
        for name, spec in self.table.items():
            if spec.get("limit") is None:
                continue
            weight = np.array([self.weight(name, s) for s in self.path_distances])
            limits = limits + weight * (float(spec["limit"]) - limits)
        return limits
