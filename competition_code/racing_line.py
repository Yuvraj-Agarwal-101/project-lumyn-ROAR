import hashlib
import json
from pathlib import Path
import numpy as np


def path_hash(points):
    return hashlib.sha256(
        np.ascontiguousarray(points, dtype="<f8").tobytes()
    ).hexdigest()


def geometry(points, window_m):
    points = np.asarray(points, dtype=float)
    segments = np.roll(points, -1, axis=0) - points
    lengths_squared = np.sum(segments**2, axis=1)
    lengths = np.sqrt(lengths_squared)
    distances = np.r_[0.0, np.cumsum(lengths[:-1])]
    total = float(sum(lengths))
    valid = lengths_squared > 1e-09
    if np.count_nonzero(valid) < 3 or not np.all(np.isfinite(points)):
        raise ValueError(
            "Racing-line geometry needs a finite closed route with three valid segments."
        )
    window = min(window_m, total / 8.0)
    before = np.column_stack(
        [
            np.interp(
                distances - window, distances[valid], points[valid, axis], period=total
            )
            for axis in (0, 1)
        ]
    )
    after = np.column_stack(
        [
            np.interp(
                distances + window, distances[valid], points[valid, axis], period=total
            )
            for axis in (0, 1)
        ]
    )
    incoming, outgoing = (points - before, after - points)
    change = (
        np.arctan2(outgoing[:, 1], outgoing[:, 0])
        - np.arctan2(incoming[:, 1], incoming[:, 0])
        + np.pi
    ) % (2 * np.pi) - np.pi
    span = 0.5 * (np.linalg.norm(incoming, axis=1) + np.linalg.norm(outgoing, axis=1))
    signed = change / np.maximum(span, 1e-06)
    return (segments, lengths, distances, total, signed)


def reference_normals(points):
    _, lengths, s, total, _ = geometry(points, 3.0)
    valid = lengths > 1e-08
    before = np.column_stack(
        [
            np.interp(s - 3.0, s[valid], points[valid, axis], period=total)
            for axis in (0, 1)
        ]
    )
    after = np.column_stack(
        [
            np.interp(s + 3.0, s[valid], points[valid, axis], period=total)
            for axis in (0, 1)
        ]
    )
    tangent = after - before
    norm = np.linalg.norm(tangent, axis=1)
    if np.any(norm < 1e-08):
        raise ValueError("Reference tangent is ambiguous.")
    tangent /= norm[:, None]
    return np.column_stack([-tangent[:, 1], tangent[:, 0]])


def load_optimized_path(original_points, maximum_offset_m):
    filename = Path(__file__).with_name("racing_lines") / "monza.npz"
    original = np.asarray(original_points, dtype=float)
    if not np.isfinite(maximum_offset_m) or maximum_offset_m <= 0:
        raise ValueError("Optimized-line maximum offset must be finite and positive.")
    with np.load(str(filename), allow_pickle=False) as data:
        points = np.asarray(data["points"], dtype=float)
        offsets = np.asarray(data["offsets"], dtype=float)
        left = np.asarray(data["left_bounds"], dtype=float)
        right = np.asarray(data["right_bounds"], dtype=float)
        metadata = json.loads(str(data["metadata_json"].item()))
    if metadata.get("schema_version") != 1 or metadata.get(
        "source_path_sha256"
    ) != path_hash(original):
        raise ValueError(
            "Optimized line does not match this source route/version. Regenerate it."
        )
    if (
        points.shape != original.shape
        or offsets.shape != (len(original),)
        or left.shape != offsets.shape
        or (right.shape != offsets.shape)
    ):
        raise ValueError("Optimized line must retain one point per original waypoint.")
    if not all((np.all(np.isfinite(a)) for a in (points, offsets, left, right))):
        raise ValueError("Optimized line contains nonfinite coordinates or bounds.")
    if np.any(left < 0) or np.any(right < 0):
        raise ValueError("Corridor limits must be nonnegative.")
    if np.any(offsets > np.minimum(left, maximum_offset_m) + 1e-07) or np.any(
        -offsets > np.minimum(right, maximum_offset_m) + 1e-07
    ):
        raise ValueError(
            "Optimized line exceeds its saved corridor or runtime offset limit."
        )
    expected = original + offsets[:, None] * reference_normals(original)
    if not np.allclose(points, expected, rtol=0, atol=1e-06):
        raise ValueError(
            "Saved line is inconsistent with the documented lateral-offset convention."
        )
    segments = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(segments, axis=1)
    original_lengths = np.linalg.norm(np.roll(original, -1, axis=0) - original, axis=1)
    if np.any(lengths < 1e-06) or np.max(lengths) > max(
        30.0, 3 * np.max(original_lengths)
    ):
        raise ValueError("Saved line has duplicate points or an excessive segment gap.")
    if (
        metadata.get("preserve_original_start", True)
        and np.linalg.norm(points[0] - original[0]) > 1e-07
    ):
        raise ValueError("Saved line must preserve the original start position.")
    return points.copy()
