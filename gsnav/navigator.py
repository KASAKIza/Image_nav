"""Combine external map guidance with a temporal visual policy."""
from types import SimpleNamespace
import numpy as np
from ..geometry import pose, wrap
from .guide import along, follow_candidate
from .layout_navigation import LayoutNavigator
from .passages import approach_windows, sustained_bends
from .selection import choose


def with_atlas(database, scene_root, renderer, mount, config):
    """Share the goal association settings between photo navigation and the editor."""
    options = config["gsnav"].get("localization", {})
    if not options.get("gaussian_atlas"):
        return database
    from .atlas import GaussianAtlas, HybridDatabase
    return HybridDatabase(database, GaussianAtlas(scene_root, renderer, mount, config), **options)


class TemporalNavigator(LayoutNavigator):
    """Use an image-conditioned controller on either the selected or the single route."""

    def __init__(self, scene, *, options):
        super().__init__(scene, options=options)
        config = self.config
        from .model import TemporalPolicy
        self.K, self.renderer = scene.K, scene.renderer
        self.policy = TemporalPolicy(config['local_policy']['checkpoint'], robot=config['robot'],
                                      camera=config['camera'], device=config['local_policy']['device'],
                                      inference=config['gsnav'].get('inference'))
        self.frame = None
        self.route_action_prior=config['gsnav'].get('route_action_prior')
        self.turn_continuity=config['gsnav'].get('turn_continuity_log_weight',0.)

    def follow(self, route):
        self.aligned_route = False
        self.final_pivot = route.final_pivot
        self.on_final_leg = False
        self.route = route.points
        self.guide.reset(self.route if self.options.planner == "multi" else None)
        self.gate_windows = []
        self.gate_progress = 0
        lookahead = self.config["local_policy"]["lookahead_m"]
        tight = None
        if route.aligned and self.options.align_single:
            gaps = self.map.clearance[tuple(self.map.cells(self.route).T)]
            tight = gaps < sum((self.safety["body_half_size_m"][1], self.safety["margin_m"], .14))
            if route.final_pivot is not None:
                pivot = np.argmin(np.linalg.norm(self.route-route.final_pivot, axis=1))
                tight[pivot:] = True
        elif self.options.planner == "single" and self.options.align_single:
            # A room may be wide but still contain a sharp corner. Stop
            # refreshing shortcuts across the bend until its exit is clear.
            tight = sustained_bends(self.route, lookahead, self.safety["body_half_size_m"][1])
        if tight is not None and tight.any():
            self.arc, self.gate_windows = approach_windows(
                self.route, tight, lookahead,
                recovering=self.plan_trigger != "layout")
        self.policy.reset()
        self.forward_shield = self.shield if self.config["gsnav"].get("forward_when_aligned") else None
        self.last_key = self.subgoal_rgb = None
        self.blocked = 0
        self.shield_pivot = 0.
        self.last_command = np.zeros(2)
        self.aligning_to_path = True
        self.preferred_forward = False
        self.follower = SimpleNamespace(completed=False)

    @property
    def remaining_route(self):
        if self.guide.fixed_route is not None:
            return self.route[self.guide.progress:]
        return self.guide.route if self.guide.route is not None else self.route

    def observe_rgbd(self, frame):
        from .camera import canonical_rgbd
        self.frame=frame
        self.actor_rgb,self.actor_depth=canonical_rgbd(frame.rgb,frame.depth_m,frame.valid,frame.K,self.K,
            (self.config['camera']['width'],self.config['camera']['height']))

    def reference(self, *, applied_command=None):
        if self.frame is None or self.follower is None or self.tracker.x is None: return np.zeros(2)
        stopping_radius=getattr(self,'braking_radius',self.robot['goal_radius_m'])
        if np.linalg.norm(self.tracker.x[:2]-self.goal.navigation_position_xy) <= stopping_radius:
            self.follower.completed = True
            return np.zeros(2)
        if self.last_key == self.frame.frame_id: return self.last_command.copy()
        if getattr(self, "gate_windows", ()):
            # Commit to the checked approach before the turn into a narrow
            # section. Do not jump to a later leg across a nearby wall.
            i = self.gate_progress
            end = np.searchsorted(self.arc, self.arc[i]+1.25, side="right")
            self.gate_progress += int(np.argmin(np.linalg.norm(self.route[i:end]-self.tracker.x[:2], axis=1)))
            position = self.arc[self.gate_progress]
            aligned = any(lo <= position <= hi for lo, hi in self.gate_windows)
            if aligned != self.aligned_route:
                self.aligned_route = aligned
                if self.options.planner == "single":
                    self.guide.target = None
                    self.guide.fixed_route = self.route if aligned else None
                    self.guide.progress = self.gate_progress if aligned else 0
        changed = self.guide.update(self.tracker.x[:2], self.goal.navigation_position_xy)
        if changed:
            camera = self.config["camera"]
            body = pose(*self.guide.target, self.guide.heading, z=camera["body_height_m"])
            self.subgoal_rgb = self.renderer.render(body @ self.tracker.T_base_camera, self.K,
                                                    camera["width"], camera["height"]).rgb
        color=getattr(self,'actor_rgb',self.frame.rgb)
        depth=getattr(self,'actor_depth',np.where(self.frame.valid,self.frame.depth_m,0.))
        result = self.policy.predict(color, depth, self.subgoal_rgb)
        continuity = getattr(self,'turn_continuity',0.)
        previous_turn = self.last_command[1] if continuity else 0.
        self.last_command = result['velocity']; self.last_key = self.frame.frame_id
        prior=getattr(self,'route_action_prior',None)
        probabilities=result.get('action_probabilities')
        quantile=result.get('sampling_quantile')
        if prior is not None:
            from .guide import rank_actions
            probabilities=rank_actions(self.tracker.x,self.guide.target,
                result['candidate_velocities'],probabilities,**prior)
            quantile=None
        forward_shield = getattr(self, "forward_shield", None)
        check_actions = getattr(self, "constrain_motion", False)
        if prior is not None or continuity or forward_shield is not None or check_actions:
            # Penalize a sign flip when visual and route scores are close.
            velocities = result['candidate_velocities']
            if continuity and abs(previous_turn)>=.15:
                reverses = velocities[:,1]*previous_turn < -.15*abs(previous_turn)
                probabilities = probabilities*np.exp(-continuity*reverses)
            safe = None
            if check_actions:
                # Keep the network's ranking among actions whose swept bodies are clear.
                safe = self.shield.feasible(self.tracker.x, velocities, measured_velocity=applied_command,
                                            applied_command=applied_command)
                if (safe & (probabilities > 0.)).any():
                    probabilities = np.where(safe, probabilities, 0.)
                probabilities = follow_candidate(self.tracker.x, self.remaining_route, velocities, probabilities)
            if forward_shield is not None:
                preferred = self.aligned_forward_actions(velocities, applied_command, safe)
                preferred &= probabilities > 0.
                self.preferred_forward = bool(preferred.any())
                if self.preferred_forward:
                    probabilities = np.where(preferred, probabilities, 0.)
            self.last_command = velocities[choose(probabilities,quantile)]
        return self.last_command.copy()

    def aligned_forward_actions(self, velocities, applied_command, safe=None):
        """Prefer a safe forward action once facing a short section of the route."""
        estimate = self.tracker.x
        route = self.guide.route
        nearest = np.argmin(np.linalg.norm(route - estimate[:2], axis=1))
        direction = along(route[nearest:], .45) - estimate[:2]
        heading_error = abs(wrap(np.arctan2(direction[1], direction[0]) - estimate[2]))
        # Use separate thresholds so small heading changes do not restart alignment.
        threshold = np.deg2rad(15 if self.aligning_to_path else 35)
        self.aligning_to_path = heading_error > threshold
        preferred = np.zeros(len(velocities), dtype=bool)
        if self.aligning_to_path:
            return preferred
        forward = (velocities[:, 0] > 0.) & (abs(velocities[:, 1]) <= .5)
        if safe is not None:
            return forward & safe
        # The applied command approximates current velocity without simulator truth.
        preferred[forward] = self.forward_shield.feasible(
            estimate, velocities[forward], measured_velocity=applied_command,
            applied_command=applied_command)
        return preferred
