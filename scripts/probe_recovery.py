"""MuJoCo recovery probe with a box absent from the navigation map."""
import argparse
import json
from types import SimpleNamespace

import numpy as np

from go2_gs_image_nav.configuration import DEFAULT_CONFIG, intrinsics, load_config, rig
from go2_gs_image_nav.control import make_controller
from go2_gs_image_nav.geometry import inverse, wrap
from go2_gs_image_nav.gsnav.live_sim import motion_command, navigation_config
from go2_gs_image_nav.gsnav.motion import MotionSupervisor
from go2_gs_image_nav.gsnav.quadruped import Go2Plant
from go2_gs_image_nav.gsnav.sim_sensors import FieldSensors
from go2_gs_image_nav.navigation_map import MapConfig, NavigationMap


def render_box(base, frame, rays, half_width):
    # Ray-box intersection for the simulated depth sensor only.
    camera = base @ frame.T_base_camera
    direction = rays @ camera[:3, :3].T
    bounds = np.array([[2., -half_width, 0.], [2.25, half_width, .8]])
    with np.errstate(divide='ignore', invalid='ignore'):
        a, b = (bounds[:, None, None] - camera[:3, 3]) / direction
    near = np.minimum(a, b).max(axis=-1)
    far = np.maximum(a, b).min(axis=-1)
    return np.where((near > .20) & (far >= near), near, 6.)


def trial(case, active, seed):
    config = load_config(DEFAULT_CONFIG)
    config['gsnav'].update(depth_guard=True, stuck_recovery=True, active_recovery=active)
    grid = MapConfig(resolution_m=.05)
    floor = np.ones((160, 120), bool)
    empty = np.zeros_like(floor)
    world = empty.copy()
    width = 60 if case == 'wall' else 5
    world[80:85, 60-width:60+width] = True
    plant = Go2Plant(NavigationMap(floor, world, [-2., -3.], grid), [0., 0., 0.])
    plant.initialise()
    sensors = FieldSensors(intrinsics(config), config['gsnav']['sim2real'], seed)
    sensors.reset(plant.xyyaw)
    frame = SimpleNamespace(K=sensors.K, T_base_camera=rig(config), odometry_epoch=1)
    y, x = np.indices((240, 320))
    rays = np.stack(((x-frame.K[0, 2])/frame.K[0, 0], (y-frame.K[1, 2])/frame.K[1, 1], np.ones_like(x)), -1)
    goal = np.array([5., 0.])
    nav = SimpleNamespace(frame=frame, guide=SimpleNamespace(),
                          goal=SimpleNamespace(navigation_position_xy=goal),
                          tracker=SimpleNamespace(x=None, P=np.eye(3)*.005),
                          map=NavigationMap(floor, empty, [-2., -3.], grid))

    def replan():
        nav.guide.route = np.linspace(nav.tracker.x[:2], goal, 101)

    nav.plan = replan
    origin = None
    motion = MotionSupervisor(nav, navigation_config(config))
    controller = make_controller(config['robot'])
    cmd = np.zeros(2)
    events = []
    trace = []
    reason = 'timeout'
    for i in range(30*45):
        now = i/30
        if i % 6 == 0:
            frame.frame_id = i
            depth = render_box(plant.transform, frame, rays, width*.05)
            if case == 'blind':
                depth.fill(6.)  # Physical obstacle invisible to depth.
            view = SimpleNamespace(rgb=np.full((240, 320, 3), 100, np.uint8),
                                   depth_m=depth, alpha=np.ones_like(depth))
            _, frame.depth_m, frame.valid, odom = sensors.observe(view, plant.transform, plant.xyyaw, .2)
            frame.T_odometry_base = odom
            # This isolated test commands a relative five-metre walk.
            if origin is None:
                origin = inverse(odom)
            relative = origin @ odom
            nav.tracker.x = np.r_[relative[:2, 3], np.arctan2(relative[1, 0], relative[0, 0])]
            if i == 0:
                replan()
            delta = goal - nav.tracker.x[:2]
            angle = wrap(np.arctan2(delta[1], delta[0]) - nav.tracker.x[2])
            ref = np.array([.35 if abs(angle) < .45 else 0., np.clip(1.5 * angle, -.8, .8)])
        try:
            target = motion.update(nav, ref, cmd, now)
        except ValueError as error:
            reason = str(error)
            break
        if not events or motion.mode != events[-1][1]:
            events.append([round(now, 2), motion.mode, *plant.xyyaw[:2].round(3)])
        cmd = motion_command(controller, motion, target, now, 1./30)
        motion.monitor.commanded += max(cmd[0], 0.)/30
        plant.step(cmd, 1./30)
        trace.append((motion.mode, *plant.xyyaw[:2]))
        if plant.fallen:
            reason = 'fallen'
            break
        if plant.xyyaw[0] >= 3.5:
            reason = 'passed'
            break
    print(json.dumps(dict(case=case, active=active, seed=seed, reason=reason,
                          time_s=round(now, 2), contact=plant.contact, fallen=plant.fallen,
                          attempts=motion.attempts, events=events)), flush=True)


    return trace, reason


def plot(rows, seed, filename):
    from PIL import Image, ImageDraw
    image = Image.new("RGB", (1120, 68+360*len(rows)), "white")
    draw = ImageDraw.Draw(image)
    draw.text((24, 14), f"Go2  /  MuJoCo obstacle trials     Seed {seed}     True body center, 30 Hz", fill="#112d44")
    colors = dict(reverse="#be3859", detour="#008976")
    draw.text((24, 38), "Gray: original recovery     Blue: active recovery     Red: reverse     Green: detour     Dark rectangle: obstacle", fill="#33445b")
    for i, (case, baseline, active) in enumerate(rows):
        top = 68 + 360*i
        draw.text((24, top), f"{case.upper()}     Original: {baseline[1]}      Active: {active[1]}", fill="#112d44")
        for side in range(2):
            origin = 95 + side*546
            cy = top + 184
            for x in range(5):
                draw.line((origin+x*108, cy-145, origin+x*108, cy+145), fill="#e1e9ef")
                draw.text((origin+x*108-6, cy+147), f"{x}m", fill="#526477")
            draw.line((origin-36, cy, origin+432, cy), fill="#b6c9d5")
            height = 145 if case == "wall" else 27
            draw.rectangle((origin+216, cy-height, origin+243, cy+height), fill="#28384b")
            trace = (baseline, active)[side][0]
            last = None
            for mode, x, y in trace:
                pt = (origin+108*x, cy-108*y)
                if last:
                    draw.line((last, pt), fill=colors.get(mode, "#196fc4") if side else "#758295", width=4)
                last = pt
            draw.ellipse((pt[0]-5, pt[1]-5, pt[0]+5, pt[1]+5), fill="#ff941b")
    image.save(filename)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=9101)
    parser.add_argument('--cases', nargs='+', choices=['box', 'blind', 'wall'], default=['box', 'blind', 'wall'])
    parser.add_argument('--plot', help='optional output PNG of measured trajectories')
    args = parser.parse_args()
    rows = []
    for case in args.cases:
        rows.append((case, trial(case, False, args.seed), trial(case, True, args.seed)))
    if args.plot:
        plot(rows, args.seed, args.plot)
