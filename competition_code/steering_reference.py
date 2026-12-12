import numpy as np


class SteeringReference:

    def __init__(self, points, distances, signed_curvature, track_length):
        self.points = np.asarray(points, dtype=float)
        self.distances = np.asarray(distances, dtype=float)
        self.signed_curvature = np.asarray(signed_curvature, dtype=float)
        self.track_length = float(track_length)

    def tangent(self, progress, window_m, fallback):
        if window_m <= 0:
            return fallback
        half = min(window_m, self.track_length / 4) / 2
        positions = np.array([progress - half, progress + half])
        endpoints = np.column_stack(
            [
                np.interp(
                    positions,
                    self.distances,
                    self.points[:, axis],
                    period=self.track_length,
                )
                for axis in (0, 1)
            ]
        )
        chord = endpoints[1] - endpoints[0]
        norm = float(np.linalg.norm(chord))
        return chord / norm if norm > 1e-08 else fallback

    def curvature(self, progress, window_m):
        if window_m <= 0:
            return float(
                np.interp(
                    progress,
                    self.distances,
                    self.signed_curvature,
                    period=self.track_length,
                )
            )
        half = min(window_m, self.track_length / 4) / 2
        samples = np.interp(
            progress + np.linspace(-half, half, 7),
            self.distances,
            self.signed_curvature,
            period=self.track_length,
        )
        return float((0.5 * samples[0] + np.sum(samples[1:-1]) + 0.5 * samples[-1]) / 6)
