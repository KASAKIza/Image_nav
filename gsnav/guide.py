"""External-map visual guidance for data collection and simulation."""
import math
from functools import cached_property
import numpy as np
from ..geometry import pose
from ..visual_route import ExternalRoutePlanner


def along(route, distance):
    target = np.asarray(route[0]).copy()
    for end in route[1:]:
        delta = end-target; length = np.linalg.norm(delta)
        if length >= distance: return target+delta*distance/max(length, 1e-9)
        distance -= length; target = end.copy()
    return target


def rank_actions(pose_xyyaw, target, velocities, probabilities, *, horizon_s, weight):
    """Reweight visual action proposals using progress to the external subgoal."""
    v, w = np.asarray(velocities).T
    turn = w*horizon_s
    midpoint = pose_xyyaw[2]+.5*turn
    travel = v*horizon_s*np.sinc(turn/(2.*np.pi))
    end = pose_xyyaw[:2]+travel[:,None]*np.c_[np.cos(midpoint),np.sin(midpoint)]
    delta = target-end
    error = np.arctan2(delta[:,1],delta[:,0])-pose_xyyaw[2]-turn
    # Penalize pointing away from the route so a turn in place can make
    # progress before a forward step is feasible.
    distance = np.linalg.norm(delta,axis=1)
    heading = (1.-np.cos(error))*np.minimum(distance/horizon_s,1.)
    cost = distance+.45*heading
    visual = np.log(.95*np.asarray(probabilities)+.05/len(probabilities))
    score = visual-weight*(cost-cost.min())
    probability = np.exp(score-score.max())
    return probability/probability.sum()


def follow_candidate(pose_xyyaw, route, velocities, probabilities):
    """Account for the next bend of the path, even when the rendered view is farther away."""
    xy = pose_xyyaw[:2]
    closest = np.argmin(np.linalg.norm(route - xy, axis=1))
    dx, dy = along(route[closest:], .32) - xy
    difference = math.atan2(dy, dx) - pose_xyyaw[2]
    error = math.atan2(math.sin(difference), math.cos(difference))
    v, w = velocities.T
    # The actor chooses among feasible actions. Prefer turning before driving
    # across a bend, then allow one yaw bin of deviation around the route tangent.
    preferred = (v == 0) & (w * error > 0) if abs(error) > .34 else v > 0
    if (preferred & (probabilities > 0)).any():
        probabilities = np.where(preferred, probabilities, 0.)
    desired = np.clip(1.6 * error, -1., 1.)
    return probabilities * np.exp(-.5 * ((w - desired) / .25)**2)


class VisualGuide:
    def __init__(self, navigation, config):
        self.map, self.config = navigation, config
        self.on_refresh = None
        self.reset()

    @cached_property
    def planner(self):
        return ExternalRoutePlanner(self.map)

    def reset(self, fixed_route=None):
        self.target = self.origin = self.heading = None
        self.route = self.fixed_route = fixed_route
        self.serial = self.progress = 0

    def update(self, current_xy, final_xy):
        p = np.asarray(current_xy)
        options = self.config['local_policy']
        if (self.target is not None and np.linalg.norm(p-self.origin) < options['subgoal_refresh_m']
                and np.linalg.norm(p-self.target) > options['subgoal_radius_m']): return False
        if self.on_refresh is not None:
            triggers = []
            if self.target is None:
                triggers.append("initial")
            else:
                if np.linalg.norm(p-self.origin) >= options["subgoal_refresh_m"]:
                    triggers.append("displacement")
                if np.linalg.norm(p-self.target) <= options["subgoal_radius_m"]:
                    triggers.append("subgoal_radius")
        if self.fixed_route is None:
            route = self.planner.path(p, final_xy)
        else:
            # Refresh the view along the selected candidate, never a new shortest path.
            remaining = self.fixed_route[self.progress:]
            self.progress += int(np.argmin(np.linalg.norm(remaining - p, axis=1)))
            route = np.vstack((p, self.fixed_route[self.progress:]))
        self.route = route
        target = along(route, options['lookahead_m'])
        start = route[0]
        if not (self.map.line_clear(start, target) or
                (self.fixed_route is None and self.planner.footprint_line_clear(start, target))):
            candidates = [q for q in route if np.linalg.norm(q-start) <= options['lookahead_m']]
            visible = [q for q in candidates if self.map.line_clear(start, q)]
            if visible: target = visible[-1].copy()
        self.target = target; self.origin = p.copy()
        # Render along the local route direction. No scene coordinates, view
        # lookup tables or learned absolute-pose round-trip scoring are used.
        delta = target-p
        self.heading = math.atan2(delta[1], delta[0])
        self.serial += 1
        if self.on_refresh is not None:
            self.on_refresh(route, triggers)
        return True


def relative_path(route, current, horizon=5, spacing=.14):
    xy = np.stack([along(route, spacing*(i+1)) for i in range(horizon)])
    c, s = math.cos(current[2]), math.sin(current[2])
    return ((xy-current[:2])@np.array([[c, -s], [s, c]])).astype(np.float32)
