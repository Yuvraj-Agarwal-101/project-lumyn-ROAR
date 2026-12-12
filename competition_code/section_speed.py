import numpy as np
from local_feedforward import LocalFeedforwardWindow


def lateral_budget(
    distances, track_length, global_limit, section_limit, window, enabled
):
    if (
        not np.all(np.isfinite([global_limit, section_limit]))
        or min(global_limit, section_limit) <= 0
    ):
        raise ValueError("Lateral planning allowances must be finite and positive.")
    distances = np.asarray(distances, dtype=float)
    if not enabled:
        return np.full(len(distances), global_limit)
    section_limit = min(section_limit, global_limit)
    taper = LocalFeedforwardWindow(distances, track_length, window)
    return global_limit * np.array(
        [taper.scale(float(s), section_limit / global_limit) for s in distances]
    )
