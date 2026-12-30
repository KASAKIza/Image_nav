"""Simulation velocity controller and static route following."""
import math
import numpy as np
from .geometry import wrap
from .velocity_controller import VelocityController


def make_controller(config):
    return VelocityController(maximum_speed=config['maximum_speed'],maximum_yaw_rate=config['maximum_turn'],
        linear_acceleration=.35,yaw_acceleration=1.,step_s=.2,
        minimum_speed=config['minimum_speed'],minimum_stationary_yaw_rate=config['minimum_turn'])


class RouteFollower:
    def __init__(self,route,*,maximum_speed=.35,maximum_turn=1.,goal_radius_m=.35,lookahead_m=.55,
                 pivot_threshold=.7):
        self.route=np.asarray(route,float)
        if self.route.ndim!=2 or self.route.shape[1]!=2 or len(self.route)<2 or not np.isfinite(self.route).all():
            raise ValueError('route must have at least two finite XY points')
        self.maximum_speed,self.maximum_turn=maximum_speed,maximum_turn
        self.arrival = self.route[-1]
        self.radius,self.lookahead=goal_radius_m,lookahead_m
        self.progress=0
        self.completed=False
        self.pivot_threshold = pivot_threshold
        self.target = self.route[0]

    def reference(self, xyyaw, *, follow_chord=False):
        p=np.asarray(xyyaw[:2]);yaw=float(xyyaw[2])
        if np.linalg.norm(self.arrival-p)<=self.radius:
            self.completed=True;return np.zeros(2)
        while self.progress<len(self.route)-2:
            a,b=self.route[self.progress:self.progress+2]
            if (p-b)@(b-a)>=0 or np.linalg.norm(p-b)<min(.2, np.linalg.norm(b-a)*.5):self.progress+=1
            else:break
        a,b=self.route[self.progress:self.progress+2]
        delta=b-a;length=np.linalg.norm(delta)
        t=np.clip((p-a)@delta/max(length**2,1e-9),0.,1.)
        target=a+t*delta;remaining=self.lookahead
        index=self.progress
        while True:
            to_end=self.route[index+1]-target;distance=np.linalg.norm(to_end)
            if distance>=remaining:
                target+=to_end*remaining/max(distance,1e-9);break
            remaining-=distance;target=self.route[index+1].copy();index+=1
            if index==len(self.route)-1:break
        self.target = target
        def heading_error(origin):
            dx, dy = target - origin
            return float(wrap(math.atan2(dy, dx) - yaw))

        error = heading_error(p)
        v = 0. if abs(error) > self.pivot_threshold else self.maximum_speed
        if v and follow_chord:
            error = heading_error(a)
        w = float(np.clip(1.6*error, -self.maximum_turn, self.maximum_turn))
        return np.array([v,w])
