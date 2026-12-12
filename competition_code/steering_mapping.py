import hashlib
import json
import math
from pathlib import Path
import numpy as np


class SteeringMapping:

    def __init__(self, filename=None):
        filename = (
            Path(filename)
            if filename
            else Path(__file__).with_name("steering_model.json")
        )
        raw = filename.read_bytes()
        self.model = json.loads(raw)
        self.sha256 = hashlib.sha256(raw).hexdigest()
        if (
            self.model.get("schema_version") != 1
            or self.model.get("model_type") != "static_carla_wheel_angle_curve"
            or self.model.get("speed_unit") != "kmh"
            or (self.model.get("command_sign") != "positive_right")
            or (self.model.get("internal_angle_sign") != "positive_left")
        ):
            raise ValueError("Unsupported steering model conventions.")
        self.curve = np.asarray(self.model["steering_curve"], dtype=float)
        self.maximum = math.radians(float(self.model["maximum_front_wheel_angle_deg"]))
        if (
            self.curve.ndim != 2
            or self.curve.shape[1] != 2
            or len(self.curve) < 2
            or (not np.all(np.isfinite(self.curve)))
            or np.any(np.diff(self.curve[:, 0]) <= 0)
            or (self.curve[0, 0] < 0)
            or np.any(self.curve[:, 1] <= 0)
            or np.any(self.curve[:, 1] > 1)
            or (not math.isfinite(self.maximum))
            or (self.maximum <= 0)
        ):
            raise ValueError("Invalid steering curve or maximum angle.")

    def convert(self, angle, speed):
        if not math.isfinite(angle) or not math.isfinite(speed):
            raise ValueError("Steering conversion needs finite angle and speed.")
        factor = float(np.interp(abs(speed) * 3.6, self.curve[:, 0], self.curve[:, 1]))
        maximum = self.maximum * factor
        raw = -float(angle) / maximum
        command = float(np.clip(raw, -1.0, 1.0))
        return dict(
            command=command,
            factor=factor,
            effective_max_angle_rad=maximum,
            unclipped_command=raw,
            saturated=abs(raw) > 1.0,
            expected_wheel_angle_rad=-command * maximum,
        )
