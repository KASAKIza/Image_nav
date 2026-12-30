"""Goal-image localization, visual/odometry reference, and static route planning."""
from dataclasses import dataclass
import math
import numpy as np
from .geometry import inverse,pose,wrap
from .localization import VisualDatabase
from .navigation_map import NavigationMap
from .control import RouteFollower


@dataclass(frozen=True)
class ImageGoal:
    # Position of the photograph's camera projected to the navigable floor.
    image_position_xy:np.ndarray
    navigation_position_xy:np.ndarray
    localization:object

    @classmethod
    def from_photo(cls, database, grid, rgb, K, tolerance=.5):
        localize = getattr(database, "localize_goal", database.localize)
        estimate = localize(rgb, K)
        xy = estimate.T_navigation_camera[:2, 3].copy()
        if not np.isfinite(xy).all():
            raise ValueError("照片定位未返回有效坐标。")
        return cls(xy, grid.nearest(xy, tolerance=tolerance), estimate)


class PoseTracker:
    """SE(2) EKF: onboard odometry predicts, verified image poses correct."""
    INNOVATION_LIMIT = 11.345
    yaw_process_sigma_per_sqrt_rad = .04

    def __init__(self, T_base_camera, *, position_process_sigma_per_sqrt_m=.03):
        self.T_base_camera = np.asarray(T_base_camera)
        self.position_process_sigma_per_sqrt_m = position_process_sigma_per_sqrt_m
        self.epoch = None
        self.reset()

    def reset(self):
        self.x = self.P = self.last_odometry = None

    def predict(self, T_odometry_base, epoch):
        if self.epoch != epoch:
            self.reset()
            self.epoch = epoch
        previous = self.last_odometry
        self.last_odometry = np.array(T_odometry_base, dtype=float, copy=True)
        if self.x is None:
            return None
        delta = inverse(previous) @ self.last_odometry
        dx, dy = delta[:2, 3]
        turn = math.atan2(delta[1, 0], delta[0, 0])
        yaw = self.x[2]
        c, s = math.cos(yaw), math.sin(yaw)
        tx, ty = c*dx - s*dy, s*dx + c*dy
        self.x[:2] += [tx, ty]
        self.x[2] = wrap(yaw + turn)

        F = np.eye(3)
        F[:2, 2] = [-ty, tx]
        distance_var = self.position_process_sigma_per_sqrt_m**2 * math.hypot(dx, dy) + .001**2
        turn_var = self.yaw_process_sigma_per_sqrt_rad**2 * abs(turn) + .001**2
        self.P = F @ self.P @ F.T + np.diag([distance_var, distance_var, turn_var])
        return self.x.copy()

    def measurement(self, estimate, T_odometry_base):
        # Propagate a delayed image from capture to now without rewinding the tracker.
        base = estimate.T_navigation_camera @ inverse(self.T_base_camera)
        # A synchronous image needs no propagation. Even roundoff from
        # inv(T) @ T can change how a boundary-length segment is sampled.
        if not np.array_equal(T_odometry_base, self.last_odometry):
            base = base @ (inverse(T_odometry_base) @ self.last_odometry)
        return np.r_[base[:2, 3], math.atan2(base[1, 0], base[0, 0])]

    @staticmethod
    def measurement_covariance(estimate):
        position = float(getattr(estimate, "position_sigma_m", .05))
        yaw = float(getattr(estimate, "yaw_sigma_rad", .04))
        return np.diag([position**2, position**2, yaw**2])

    def correct(self, estimate, T_odometry_base, epoch):
        if self.epoch is not None and epoch != self.epoch:
            return False
        if self.last_odometry is None:
            self.predict(T_odometry_base, epoch)
        measurement = self.measurement(estimate, T_odometry_base)
        R = self.measurement_covariance(estimate)
        if not np.isfinite(measurement).all() or not np.isfinite(R).all() or np.min(R.diagonal()) <= 0:
            return False
        if self.x is None:
            self.x, self.P = measurement, R
            return True
        error, S = self.innovation(measurement, R)
        # Standard 99% chi-square innovation test (3 degrees of freedom).
        if error @ np.linalg.solve(S, error) > self.INNOVATION_LIMIT:
            return False
        gain = np.linalg.solve(S.T, self.P.T).T
        self.x += gain @ error
        self.x[2] = wrap(self.x[2])
        residual = np.eye(3) - gain
        self.P = residual @ self.P @ residual.T + gain @ R @ gain.T
        return True

    def innovation(self, measurement, covariance):
        error = measurement - self.x
        error[2] = float(wrap(error[2]))
        return error, self.P + covariance

    def matrix(self,z=.31):
        if self.x is None:raise ValueError('robot has not visually localized in the Gaussian map')
        # Keep sub-micrometre frame-conversion roundoff out of pixel matching.
        # The filter state and relative odometry retain full precision.
        return pose(*self.x.round(8), z=z)


class ImageGoalNavigator:
    def __init__(self,prepared,T_base_camera,robot,decision=None,*,position_process_sigma_per_sqrt_m=.03,
                 navigation=None):
        self.database=VisualDatabase(str(prepared)+'/views')
        self.map = navigation if navigation is not None else NavigationMap.load(str(prepared)+'/navigation.npz')
        self.tracker=PoseTracker(T_base_camera,
            position_process_sigma_per_sqrt_m=position_process_sigma_per_sqrt_m)
        self.robot=robot
        self.decision=decision or {'backend':'static'}
        self.goal=self.follower=self.route=None

    def set_image_goal(self,rgb,K):
        self.goal = ImageGoal.from_photo(self.database, self.map, rgb, K)
        self.follower=self.route=None
        return self.goal

    def observe_odometry(self,frame):
        previous=self.tracker.epoch
        result=self.tracker.predict(frame.T_odometry_base,frame.odometry_epoch)
        if previous!=frame.odometry_epoch:self.follower=self.route=None
        return result

    def observe_image(self,frame):
        prior=None if self.tracker.x is None else self.tracker.matrix()@self.tracker.T_base_camera
        estimate=self.database.localize(frame.rgb,frame.K,prior=prior)
        return self.apply_image_pose(frame,estimate)

    def apply_image_pose(self,frame,estimate):
        accepted=self.tracker.correct(estimate,frame.T_odometry_base,frame.odometry_epoch)
        if accepted and self.goal is not None and self.route is None:self.plan()
        return estimate,accepted

    def plan(self):
        if self.goal is None:raise ValueError('select an image goal first')
        if self.tracker.x is None:raise ValueError('initial image localization required')
        self.route=self.map.path(self.tracker.x[:2],self.goal.navigation_position_xy)
        self.follower=RouteFollower(self.route,maximum_speed=self.robot['maximum_speed'],
            maximum_turn=self.robot['maximum_turn'],goal_radius_m=self.robot['goal_radius_m'])
        return self.route

    def reference(self):
        if self.follower is None or self.tracker.x is None:return np.zeros(2)
        return self.follower.reference(self.tracker.x)
