from typing import List
import roar_py_interface
import numpy as np
from steering_mapping import SteeringMapping
from racing_line import load_optimized_path
from local_feedforward import LocalFeedforwardWindow
from steering_reference import SteeringReference
from section_speed import lateral_budget
from corner_speed_raise import raise_lateral_budget
from corner_tuning import CornerTuning
from corner_speed_raise import raise_lateral_budget as raise_in_window
from fixed_path_speed import FixedPathSpeedProfile
from pure_pursuit import PurePursuit
from hybrid_steering import HybridSteering
from longitudinal_control import pedal_command


def normalize_rad(rad: float):
    return (rad + np.pi) % (2 * np.pi) - np.pi


class RoarCompetitionSolution:

    def __init__(
        self,
        maneuverable_waypoints: List[roar_py_interface.RoarPyWaypoint],
        vehicle: roar_py_interface.RoarPyActor,
        camera_sensor: roar_py_interface.RoarPyCameraSensor = None,
        location_sensor: roar_py_interface.RoarPyLocationInWorldSensor = None,
        velocity_sensor: roar_py_interface.RoarPyVelocimeterSensor = None,
        rpy_sensor: roar_py_interface.RoarPyRollPitchYawSensor = None,
        occupancy_map_sensor: roar_py_interface.RoarPyOccupancyMapSensor = None,
        collision_sensor: roar_py_interface.RoarPyCollisionSensor = None,
    ) -> None:
        self.maneuverable_waypoints = maneuverable_waypoints
        self.vehicle = vehicle
        self.location_sensor = location_sensor
        self.velocity_sensor = velocity_sensor
        self.rpy_sensor = rpy_sensor

    async def initialize(self) -> None:
        self.pure_pursuit_min_lookahead_m = 3.0
        self.pure_pursuit_lookahead_time_s = 0.8
        self.pure_pursuit_max_lookahead_m = 100.0
        self.pure_pursuit_steering_gain = 2.4
        self.hybrid_enter_curvature = 0.006
        self.hybrid_exit_curvature = 0.005
        self.hybrid_min_lookahead_m = 12.0
        self.hybrid_lookahead_time_s = 0.5
        self.hybrid_max_lookahead_m = 60.0
        self.hybrid_exit_clearance_m = 8.0
        self.hybrid_transition_time_s = 0.2
        self.hybrid_stanley_weight = float(True)
        self.target_speed = 120.0
        self.speed_gain = 1.5
        self.front_axle_offset = 1.618
        self.stanley_gain = 1.9
        self.stanley_softening_speed = 3.0
        self.stanley_gain_multiplier = 1.0
        self.stanley_exit_relax = 0.5
        self.stanley_exit_relax_windows = (
            (708, 716, 740, 755),
            (880, 886, 905, 915),
            (1374, 1380, 1405, 1420),
        )
        self.corner_tuning_table = {
            "880": dict(
                window=(838, 848, 892, 905),
                limit=None,
                ff_scale=1.0,
                xt_scale=1.0,
                preview_scale=2.0,
            ),
            "1373": dict(
                window=(1335, 1345, 1392, 1405),
                limit=37.0,
                ff_scale=1.0,
                xt_scale=1.0,
                preview_scale=1.8,
            ),
            "hairpin": dict(
                window=(2716, 2724, 2765, 2772),
                limit=None,
                ff_scale=1.1,
                xt_scale=1.0,
                preview_scale=1.0,
            ),
        }
        self.stanley_heading_window_m = 3.0
        self.steering_curvature_window_m = 7.0
        self.corner1373_ff_curvature_window_m = 15.0
        self.corner1373_ff_curvature_segments = (1341, 1347, 1382, 1389)
        self.corner880_stanley_heading_window_m = 11.0
        self.corner880_stanley_heading_segments = (868, 875, 893, 900)
        if any(
            (
                not np.isfinite(value) or value < 0
                for value in (
                    self.stanley_heading_window_m,
                    self.steering_curvature_window_m,
                    self.corner1373_ff_curvature_window_m,
                    self.corner880_stanley_heading_window_m,
                )
            )
        ):
            raise ValueError(
                "Steering reference windows must be finite and nonnegative."
            )
        self.curvature_feedforward_gain = 3.5
        self.local_feedforward_min_scale = 0.6
        self.local_feedforward_segment_window = (2685, 2700, 2720, 2735)
        self.local_feedforward_multiplier = 1.0
        self.effective_curvature_feedforward_gain = self.curvature_feedforward_gain
        self.final_turn_segment_window = (2685, 2700, 2750, 2765)
        self.final_turn_preview_scale = 0.6
        self.final_turn_feedforward_scale = 0.8
        self.final_turn_applied_preview_scale = self.final_turn_applied_ff_scale = 1.0
        self.effective_steering_preview_m = 0.0
        self.wheelbase = 3.00465
        self.curvature_feedforward_preview_m = 0.0
        self.preview_gain = 0.22
        if not np.isfinite(self.preview_gain) or self.preview_gain < 0:
            raise ValueError("Steering preview gain must be finite and nonnegative.")
        if (
            not np.isfinite(self.curvature_feedforward_gain)
            or self.curvature_feedforward_gain < 0
            or (not np.isfinite(self.wheelbase))
            or (self.wheelbase <= 0)
            or (not np.isfinite(self.curvature_feedforward_preview_m))
            or (self.curvature_feedforward_preview_m < 0)
        ):
            raise ValueError(
                "Steering FF gain/preview must be nonnegative; wheelbase positive."
            )
        self.steering_feedback_angle = 0.0
        self.steering_signed_curvature = 0.0
        self.max_steer_angle = np.deg2rad(70.0)
        self.steering_mapping = SteeringMapping()
        if len(self.maneuverable_waypoints) < 2:
            raise ValueError("Stanley needs at least two waypoints.")
        self.path_points = np.array(
            [waypoint.location[:2] for waypoint in self.maneuverable_waypoints],
            dtype=float,
        )
        if not np.all(np.isfinite(self.path_points)):
            raise ValueError("Waypoint coordinates must be finite.")
        self.optimized_racing_line_max_offset_m = 6.0
        self.path_points = load_optimized_path(
            self.path_points, self.optimized_racing_line_max_offset_m
        )
        self.path_segments = np.roll(self.path_points, -1, axis=0) - self.path_points
        self.segment_lengths_squared = np.sum(self.path_segments**2, axis=1)
        self.valid_segments = self.segment_lengths_squared > 1e-09
        if not np.any(self.valid_segments):
            raise ValueError("Stanley needs at least one nonzero-length path segment.")
        self.current_waypoint_idx = 0
        self.curvature_window_m = 6.0
        self.max_lateral_acceleration = 32.58
        self.section_lateral_acceleration = 31.0
        self.section_speed_segment_window = (1860, 1910, 2010, 2070)
        self.corner_raise_lateral_acceleration = 35.0
        self.corner_raise_segment_window = (480, 500, 900, 920)
        self.corner_raise_1373_lateral_acceleration = 35.0
        self.corner_raise_1373_segment_window = (1340, 1360, 1440, 1460)
        self.braking_deceleration = 12.0
        self.braking_distance_gain = 1.0155783
        if (
            not np.isfinite(self.braking_distance_gain)
            or self.braking_distance_gain <= 0
        ):
            raise ValueError("Braking-distance gain must be finite and positive.")
        self.braking_response_time = 0.03
        if (
            self.target_speed <= 0
            or self.max_lateral_acceleration <= 0
            or self.braking_deceleration <= 0
        ):
            raise ValueError("Speed and acceleration limits must be positive.")
        self.segment_lengths = np.sqrt(self.segment_lengths_squared)
        self.path_distances = np.concatenate(
            ([0.0], np.cumsum(self.segment_lengths[:-1]))
        )
        self.track_length = float(np.sum(self.segment_lengths))
        self.corner880_stanley_heading_taper = LocalFeedforwardWindow(
            self.path_distances,
            self.track_length,
            self.corner880_stanley_heading_segments,
        )
        self.corner1373_ff_curvature_taper = LocalFeedforwardWindow(
            self.path_distances,
            self.track_length,
            self.corner1373_ff_curvature_segments,
        )
        self.local_feedforward_window = LocalFeedforwardWindow(
            self.path_distances,
            self.track_length,
            self.local_feedforward_segment_window,
        )
        self.stanley_exit_relax_tapers = [
            LocalFeedforwardWindow(self.path_distances, self.track_length, window)
            for window in self.stanley_exit_relax_windows
        ]
        self.final_turn_window = LocalFeedforwardWindow(
            self.path_distances, self.track_length, self.final_turn_segment_window
        )
        for scale in (self.final_turn_preview_scale, self.final_turn_feedforward_scale):
            self.final_turn_window.scale(0.0, scale, True)
        self.local_feedforward_window.scale(0.0, self.local_feedforward_min_scale, True)
        if np.count_nonzero(self.valid_segments) < 3:
            raise ValueError(
                "The closed-track speed planner needs three nonzero path segments."
            )
        sample_distances = self.path_distances[self.valid_segments]
        sample_points = self.path_points[self.valid_segments]
        window = min(self.curvature_window_m, self.track_length / 8.0)
        before = np.column_stack(
            [
                np.interp(
                    self.path_distances - window,
                    sample_distances,
                    sample_points[:, axis],
                    period=self.track_length,
                )
                for axis in (0, 1)
            ]
        )
        after = np.column_stack(
            [
                np.interp(
                    self.path_distances + window,
                    sample_distances,
                    sample_points[:, axis],
                    period=self.track_length,
                )
                for axis in (0, 1)
            ]
        )
        incoming = self.path_points - before
        outgoing = after - self.path_points
        incoming_heading = np.arctan2(incoming[:, 1], incoming[:, 0])
        outgoing_heading = np.arctan2(outgoing[:, 1], outgoing[:, 0])
        heading_change = normalize_rad(outgoing_heading - incoming_heading)
        heading_distance = 0.5 * (
            np.linalg.norm(incoming, axis=1) + np.linalg.norm(outgoing, axis=1)
        )
        self.path_signed_curvature = heading_change / np.maximum(
            heading_distance, 1e-06
        )
        self.path_curvature = np.abs(self.path_signed_curvature)
        self.steering_reference = SteeringReference(
            self.path_points[self.valid_segments],
            self.path_distances[self.valid_segments],
            self.path_signed_curvature[self.valid_segments],
            self.track_length,
        )
        self.path_lateral_acceleration_limits = lateral_budget(
            self.path_distances,
            self.track_length,
            self.max_lateral_acceleration,
            self.section_lateral_acceleration,
            self.section_speed_segment_window,
            True,
        )
        self.path_lateral_acceleration_limits = raise_lateral_budget(
            self.path_lateral_acceleration_limits,
            self.path_distances,
            self.track_length,
            self.corner_raise_lateral_acceleration,
            self.corner_raise_segment_window,
            True,
        )
        self.path_lateral_acceleration_limits = raise_lateral_budget(
            self.path_lateral_acceleration_limits,
            self.path_distances,
            self.track_length,
            self.corner_raise_1373_lateral_acceleration,
            self.corner_raise_1373_segment_window,
            True,
        )
        self.corner_tuning = CornerTuning(
            self.corner_tuning_table, self.path_distances, self.track_length
        )
        self.path_lateral_acceleration_limits = self.corner_tuning.apply_limits(
            self.path_lateral_acceleration_limits
        )
        self.corner_speed_limits = np.minimum(
            self.target_speed,
            np.sqrt(
                self.path_lateral_acceleration_limits
                / np.maximum(self.path_curvature, 1e-06)
            ),
        )
        self.current_target_speed = float(self.corner_speed_limits[0])
        self.local_braking_zones = (
            (16.0, (400, 420, 495, 505)),
            (13.5, (1260, 1280, 1360, 1372)),
            (14.0, (1850, 1870, 1930, 1945)),
            (14.0, (2590, 2610, 2710, 2725)),
        )
        self.path_braking_limits = np.full(
            len(self.segment_lengths),
            self.braking_deceleration / self.braking_distance_gain,
        )
        for deceleration, window in self.local_braking_zones:
            self.path_braking_limits = raise_in_window(
                self.path_braking_limits,
                self.path_distances,
                self.track_length,
                deceleration / self.braking_distance_gain,
                window,
                True,
            )
        self.speed_profile_acceleration_scale = 1.0
        self.fixed_speed_profile = FixedPathSpeedProfile(
            self, acceleration_scale=self.speed_profile_acceleration_scale
        )
        self.acceleration_feedforward_gain = 0.8
        self.acceleration_reference_window_m = 10.0
        if (
            not np.isfinite(self.acceleration_feedforward_gain)
            or self.acceleration_feedforward_gain < 0
            or (not np.isfinite(self.acceleration_reference_window_m))
            or (self.acceleration_reference_window_m <= 0)
        ):
            raise ValueError(
                "Feedforward gain must be nonnegative and reference window positive."
            )
        self.pure_pursuit = PurePursuit(self.path_points)
        self.hybrid_steering = HybridSteering(
            self.path_distances[self.valid_segments],
            self.path_signed_curvature[self.valid_segments],
            self.track_length,
        )
        self.stanley_step_count = 0

    async def step(self) -> None:
        vehicle_location = self.location_sensor.get_last_gym_observation()
        vehicle_rotation = self.rpy_sensor.get_last_gym_observation()
        vehicle_velocity = self.velocity_sensor.get_last_gym_observation()
        vehicle_velocity_norm = float(np.linalg.norm(vehicle_velocity))
        yaw = float(vehicle_rotation[2])
        self.curvature_feedforward_preview_m = self.preview_gain * vehicle_velocity_norm
        reaction_distance = vehicle_velocity_norm * self.braking_response_time
        x_front = vehicle_location[0] + self.front_axle_offset * np.cos(yaw)
        y_front = vehicle_location[1] + self.front_axle_offset * np.sin(yaw)
        front = np.array([x_front, y_front])
        from_start = front - self.path_points
        projection = np.sum(from_start * self.path_segments, axis=1)
        projection /= np.maximum(self.segment_lengths_squared, 1e-09)
        projection = np.clip(projection, 0.0, 1.0)
        closest_points = self.path_points + projection[:, None] * self.path_segments
        distances_squared = np.sum((front - closest_points) ** 2, axis=1)
        distances_squared[~self.valid_segments] = np.inf
        self.current_waypoint_idx = int(np.argmin(distances_squared))
        segment = self.path_segments[self.current_waypoint_idx]
        closest_point = closest_points[self.current_waypoint_idx]
        tangent = segment / np.sqrt(
            self.segment_lengths_squared[self.current_waypoint_idx]
        )
        heading_progress = (
            self.path_distances[self.current_waypoint_idx]
            + projection[self.current_waypoint_idx]
            * self.segment_lengths[self.current_waypoint_idx]
        )
        tangent = self.steering_reference.tangent(
            heading_progress, self.stanley_heading_window_m, tangent
        )
        path_heading = np.arctan2(tangent[1], tangent[0])
        heading_weight = 2.0 * (
            1.0 - self.corner880_stanley_heading_taper.scale(heading_progress, 0.5)
        )
        if heading_weight > 0.0:
            heading_window_m = self.stanley_heading_window_m + heading_weight * (
                self.corner880_stanley_heading_window_m - self.stanley_heading_window_m
            )
            heading_tangent = self.steering_reference.tangent(
                heading_progress, heading_window_m, tangent
            )
            path_heading = np.arctan2(heading_tangent[1], heading_tangent[0])
        self.heading_error = float(normalize_rad(path_heading - yaw))
        left_normal = np.array([-tangent[1], tangent[0]])
        self.cross_track_error = float(np.dot(left_normal, closest_point - front))
        self.stanley_gain_multiplier = 1.0
        weight = max(
            (
                (1.0 - taper.scale(heading_progress, 0.5)) / 0.5
                for taper in self.stanley_exit_relax_tapers
            )
        )
        self.stanley_gain_multiplier *= 1.0 + (self.stanley_exit_relax - 1.0) * weight
        self.stanley_gain_multiplier *= self.corner_tuning.multiplier(
            heading_progress, "xt_scale"
        )
        self.steering_feedback_angle = self.heading_error + np.arctan2(
            self.stanley_gain * self.stanley_gain_multiplier * self.cross_track_error,
            vehicle_velocity_norm + self.stanley_softening_speed,
        )
        steering_progress = (
            self.path_distances[self.current_waypoint_idx]
            + float(projection[self.current_waypoint_idx])
            * self.segment_lengths[self.current_waypoint_idx]
        )
        self.final_turn_applied_preview_scale = self.final_turn_window.scale(
            steering_progress, self.final_turn_preview_scale, True
        )
        self.final_turn_applied_ff_scale = self.final_turn_window.scale(
            steering_progress, self.final_turn_feedforward_scale, True
        )
        self.effective_steering_preview_m = (
            self.curvature_feedforward_preview_m * self.final_turn_applied_preview_scale
        )
        self.effective_steering_preview_m *= self.corner_tuning.multiplier(
            steering_progress, "preview_scale"
        )
        corner1373_weight = 2.0 * (
            1.0 - self.corner1373_ff_curvature_taper.scale(steering_progress, 0.5, True)
        )
        steering_curvature_window_m = (
            self.steering_curvature_window_m
            + corner1373_weight
            * (self.corner1373_ff_curvature_window_m - self.steering_curvature_window_m)
        )
        self.steering_signed_curvature = self.steering_reference.curvature(
            steering_progress + self.effective_steering_preview_m,
            steering_curvature_window_m,
        )
        self.local_feedforward_multiplier = self.local_feedforward_window.scale(
            steering_progress, self.local_feedforward_min_scale, True
        )
        self.effective_curvature_feedforward_gain = (
            self.curvature_feedforward_gain
            * self.local_feedforward_multiplier
            * self.final_turn_applied_ff_scale
        )
        self.effective_curvature_feedforward_gain *= self.corner_tuning.multiplier(
            steering_progress, "ff_scale"
        )
        self.steering_feedforward_angle = (
            self.effective_curvature_feedforward_gain
            * np.arctan(self.wheelbase * self.steering_signed_curvature)
        )
        stanley_angle = self.steering_feedback_angle + self.steering_feedforward_angle
        pursuit = self.pure_pursuit.command(
            vehicle_location,
            yaw,
            vehicle_velocity_norm,
            self.front_axle_offset,
            self.wheelbase,
            self.pure_pursuit_min_lookahead_m,
            self.pure_pursuit_lookahead_time_s,
            self.pure_pursuit_max_lookahead_m,
            self.pure_pursuit_steering_gain,
        )
        selection = self.hybrid_steering.update(
            steering_progress,
            vehicle_velocity_norm,
            self.stanley_step_count * 0.05,
            None,
            self.hybrid_enter_curvature,
            self.hybrid_exit_curvature,
            self.hybrid_min_lookahead_m,
            self.hybrid_lookahead_time_s,
            self.hybrid_max_lookahead_m,
            self.hybrid_exit_clearance_m,
            self.hybrid_transition_time_s,
        )
        self.hybrid_stanley_weight = selection["weight"]
        weight = self.hybrid_stanley_weight
        pursuit_angle = float(
            np.clip(pursuit["angle"], -self.max_steer_angle, self.max_steer_angle)
        )
        bounded_stanley = float(
            np.clip(stanley_angle, -self.max_steer_angle, self.max_steer_angle)
        )
        self.steering_angle = (1.0 - weight) * pursuit_angle + weight * bounded_stanley
        mapped = self.steering_mapping.convert(
            float(self.steering_angle), vehicle_velocity_norm
        )
        steer_control = mapped["command"]
        i = self.current_waypoint_idx
        A = self.path_points[i]
        seg = self.path_segments[i]
        P = np.array([x_front, y_front])
        lsq = self.segment_lengths_squared[i]
        t = 0.0
        if lsq > 1e-09:
            t = float(np.clip(np.dot(P - A, seg) / lsq, 0.0, 1.0))
        s_car = self.path_distances[i] + t * self.segment_lengths[i]
        target_squared = self.fixed_speed_profile.target_squared(
            i, t, s_car, vehicle_location, None, reaction_distance
        )
        self.current_target_speed = min(
            self.target_speed, float(np.sqrt(max(0.0, target_squared)))
        )
        self.profile_acceleration = self.fixed_speed_profile.reference_acceleration(
            s_car, reaction_distance, self.acceleration_reference_window_m
        )
        full_throttle_acceleration = (
            self.fixed_speed_profile.engine_acceleration(vehicle_velocity_norm)
            / self.fixed_speed_profile.acceleration_scale
        )
        throttle_control, _, _, _ = pedal_command(
            self.profile_acceleration,
            self.current_target_speed - vehicle_velocity_norm,
            full_throttle_acceleration,
            self.braking_deceleration,
            self.speed_gain,
            self.acceleration_feedforward_gain,
        )
        control = {
            "throttle": np.clip(throttle_control, 0.0, 1.0),
            "steer": steer_control,
            "brake": np.clip(-throttle_control, 0.0, 1.0),
            "hand_brake": 0.0,
            "reverse": 0,
            "target_gear": 0,
        }
        self.stanley_step_count += 1
        await self.vehicle.apply_action(control)
        return control
