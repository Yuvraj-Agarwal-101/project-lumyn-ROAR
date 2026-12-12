import numpy as np
from local_feedforward import LocalFeedforwardWindow


def raise_lateral_budget(
    limits, distances, track_length, raised_limit, window, enabled
):
    """Blend limits up to raised_limit inside window (fade-in, full, release, fade-out end).

    Never lowers a limit. Fades use the same quintic smoothstep as the other local windows.
    """
    limits = np.asarray(limits, dtype=float).copy()
    if not enabled:
        return limits
    if not np.isfinite(raised_limit) or raised_limit <= 0:
        raise ValueError("Raised corner allowance must be finite and positive.")
    taper = LocalFeedforwardWindow(distances, track_length, window)
    weight = np.array([(1.0 - taper.scale(float(s), 0.5)) / 0.5 for s in distances])
    return np.maximum(limits, limits + weight * (raised_limit - limits))
