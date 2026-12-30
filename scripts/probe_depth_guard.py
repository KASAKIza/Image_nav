"""Isolate RGB-D braking with a MuJoCo wall absent from the planner's map."""
import json
from types import SimpleNamespace

import numpy as np

from go2_gs_image_nav.configuration import DEFAULT_CONFIG, intrinsics, load_config, rig
from go2_gs_image_nav.control import make_controller
from go2_gs_image_nav.gsnav.live_sim import navigation_config
from go2_gs_image_nav.gsnav.motion import MotionSupervisor
from go2_gs_image_nav.gsnav.quadruped import Go2Plant
from go2_gs_image_nav.navigation_map import MapConfig, NavigationMap


def observe_wall(base, frame):
    # Truth is confined to the simulated depth sensor and evaluation. The
    # camera sees an ideal wall at world x=4, and no texture or stereo errors.
    camera = base @ frame.T_base_camera
    y, x = np.indices((240, 320))
    K = frame.K
    rays = np.stack(((x-K[0, 2])/K[0, 0], (y-K[1, 2])/K[1, 1], np.ones_like(x)), -1)
    world = rays @ camera[:3, :3].T
    depth = (4. - camera[0, 3]) / np.maximum(world[..., 0], .01)
    z = camera[2, 3] + depth * world[..., 2]
    frame.depth_m = np.where((z >= 0.) & (z <= .8), depth, 6.)
    frame.valid = frame.depth_m > .2


def main():
    config = load_config(DEFAULT_CONFIG)
    config['gsnav'].update(adaptive_speed=True, local_speed=True)
    floor = np.ones((260, 160), bool)
    obstacles = np.zeros_like(floor)
    grid = MapConfig(resolution_m=.05)
    empty = NavigationMap(floor, obstacles.copy(), [-2., -4.], grid)
    obstacles[120:124, :] = True
    plant = Go2Plant(NavigationMap(floor, obstacles, [-2., -4.], grid), [0., 0., 0.])
    plant.controller.forward_limit = 1.
    frame = SimpleNamespace(K=intrinsics(config), T_base_camera=rig(config), T_odometry_base=np.eye(4))
    # Identical robot-relative straight route throughout. No global localization.
    nav = SimpleNamespace(frame=frame, guide=SimpleNamespace(route=np.array([[0., 0.], [6., 0.]])),
                          tracker=SimpleNamespace(x=np.zeros(3), P=np.eye(3)*.001), map=empty)
    for guard in (False, True):
        config['gsnav']['depth_guard'] = guard
        plant.initialise()
        motion = MotionSupervisor(nav, navigation_config(config))
        controller = make_controller(dict(config['robot'], maximum_speed=1.))
        command = np.zeros(2)
        closest = 4.
        first_stop = None
        for i in range(30*10):
            if i % 6 == 0:
                frame.frame_id = i
                observe_wall(plant.transform, frame)
            target = motion.update(nav, np.array([.35, 0.]), command, i/30.)
            if target[0] == 0 and first_stop is None:
                first_stop = i/30.
            if target[0] == 0:
                controller.reset()
            command = controller.preview(target, i/30.)
            command[0] = min(target[0], command[0])
            controller.commit(command, i/30.)
            plant.step(command, 1./30.)
            closest = min(closest, 4. - plant.xyyaw[0])
            if plant.contact or (first_stop is not None and i/30. >= first_stop+1.):
                break
        print(json.dumps(dict(guard=guard, contact=plant.contact, fallen=plant.fallen,
                              first_stop_s=first_stop, min_center_to_wall_m=closest)))


if __name__ == '__main__':
    main()
