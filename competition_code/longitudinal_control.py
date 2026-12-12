import math


def pedal_command(
    reference_acceleration,
    speed_error,
    full_throttle_acceleration,
    assumed_full_brake_deceleration,
    speed_gain,
    feedforward_gain,
):
    values = (
        reference_acceleration,
        speed_error,
        full_throttle_acceleration,
        assumed_full_brake_deceleration,
        speed_gain,
        feedforward_gain,
    )
    if not all((math.isfinite(v) for v in values)):
        raise ValueError("Longitudinal controller values must be finite.")
    if full_throttle_acceleration <= 0 or assumed_full_brake_deceleration <= 0:
        raise ValueError("Pedal acceleration scales must be positive.")
    if speed_gain < 0 or feedforward_gain < 0:
        raise ValueError("Longitudinal gains must be nonnegative.")
    scale = (
        full_throttle_acceleration
        if reference_acceleration >= 0
        else assumed_full_brake_deceleration
    )
    feedforward = feedforward_gain * reference_acceleration / scale
    feedback = speed_gain * speed_error
    raw = feedforward + feedback
    if speed_error < 0 and feedforward > 0:
        raw = min(raw, feedback)
    pedal = max(-1.0, min(1.0, raw))
    return (pedal, feedforward, feedback, raw)
