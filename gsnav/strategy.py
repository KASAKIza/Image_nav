"""Navigation choices independent of how the destination was obtained."""
from copy import deepcopy
from dataclasses import dataclass, field


STRATEGIES = {
    "geometric": "几何跟踪",
    "temporal": "时序视觉",
    "robust": "时序视觉 · 增强定位",
    "aligned": "增强定位 + 对准前进",
    "efficient": "综合导航",
    "recovery": "综合导航 + 主动脱困",
}
PLANNERS = {"multi": "多候选", "single": "单路线"}


@dataclass(frozen=True)
class NavigationOptions:
    strategy: str = "geometric"
    planner: str = "multi"
    start_mode: str = field(default="visual", init=False)  # Trace metadata, never a pose source switch.

    def __post_init__(self):
        for name, choices in (("strategy", STRATEGIES), ("planner", PLANNERS)):
            if getattr(self, name) not in choices:
                raise ValueError(f"invalid {name}: {getattr(self, name)}")

    @property
    def temporal(self):
        return self.strategy != "geometric"

    @property
    def align_single(self):
        return not self.temporal or self.strategy in ("efficient", "recovery")

    def configure(self, base):
        """Always start from the original map config when switching presets."""
        config = deepcopy(base)
        nav = config["gsnav"]
        if self.align_single:
            nav["localization"]["track_view"] = True
            config["rates"]["visual_hz"] = config["rates"]["sensor_hz"]
        if self.strategy != "temporal":
            nav["localization"]["position_process_sigma_per_sqrt_m"] = .15
        if self.strategy in ("aligned", "efficient", "recovery"):
            nav["forward_when_aligned"] = True
        if self.strategy in ("efficient", "recovery"):
            nav.update(adaptive_speed=True, local_speed=True, depth_guard=True, stuck_recovery=True,
                       precision_approach=True, center_passages=True,
                       sustain_cruise=True, direct_finish=True, smooth_finish=True)
        if self.strategy == "recovery":
            nav["active_recovery"] = True
        return config


def add_navigation_options(parser):
    parser.add_argument("--strategy", choices=STRATEGIES,
                        help="local navigation strategy, independent of coordinates or photo input")
    parser.add_argument("--planner", choices=PLANNERS, help="multi-candidate or original single-route planning")
