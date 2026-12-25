"""Estimate forward odometry scale from accepted camera pairs at capture time."""
from collections import deque

import numpy as np

from ..geometry import inverse


class ForwardScale:
    def __init__(self, min_samples=3):
        self.min_samples = min_samples
        self.previous = None
        self.ratios = deque(maxlen=9)
        self.scale = 1.

    def observe(self, frame, estimate):
        visual = estimate.T_navigation_camera @ inverse(frame.T_base_camera)
        odom = frame.T_odometry_base
        previous = self.previous
        self.previous = (frame.timestamp, frame.odometry_epoch, visual, odom.copy())
        if previous is None:
            return
        timestamp, epoch, old_visual, old_odom = previous
        if epoch != frame.odometry_epoch:
            self.ratios.clear()
            self.scale = 1.
            return
        if not 0 < frame.timestamp - timestamp <= 2.5:
            return
        for start, end in ((old_odom, odom), (old_visual, visual)):
            yaw = np.arctan2(start[1, 0], start[0, 0])
            heading = np.array([np.cos(yaw), np.sin(yaw)])
            delta = end[:2, 3] - start[:2, 3]
            if (heading @ delta < .4 or heading @ delta < .94 * np.linalg.norm(delta)
                    or np.cos(np.arctan2(end[1, 0], end[0, 0]) - yaw) < .94):
                return
        ratio = (np.linalg.norm(visual[:2, 3] - old_visual[:2, 3]) /
                 np.linalg.norm(odom[:2, 3] - old_odom[:2, 3]))
        if .75 <= ratio <= 1.30:
            self.ratios.append(ratio)
            if len(self.ratios) >= self.min_samples:
                self.scale = float(np.median(self.ratios))
