"""Deterministic flat-ground MuJoCo probe, bypassing the navigation controller."""
import argparse
import json
from types import SimpleNamespace

import numpy as np

from go2_gs_image_nav.gsnav.quadruped import Go2Plant


def extended_probe(plant, smooth_stop):
    # Only this isolated probe instance may exceed the normal forward limit.
    controller = plant.controller
    controller.forward_limit = 1.5
    dt = plant.model.opt.timestep
    for speed in (.35, .5, .65, .8, 1., 1.25, 1.5):
        for profile in ("step", "ramp"):
            for extra_s in (0., .08, .16):
                plant.initialise()
                start = plant.xyyaw
                ramp_s = (speed - .35) / .35 if profile == "ramp" else 0.
                warm_steps = round((ramp_s + 1.) / dt)
                run_steps = warm_steps + round((5. + extra_s) / dt)
                peak = np.zeros(2)
                brake = 0.
                fallen_at = None
                # Compare hard stops to 1 m/s² braking down to the 0.35 m/s deadband.
                decel_steps = round((speed - .35) / dt) if smooth_stop else 0
                for i in range(run_steps + decel_steps + round(2. / dt)):
                    vx = min(speed, .35 + .35*i*dt) if profile == "ramp" else speed
                    if i >= run_steps:
                        elapsed = i - run_steps
                        vx = speed - elapsed*dt if elapsed < decel_steps else 0.
                    plant.step([vx, 0.], dt)
                    if plant.fallen and fallen_at is None:
                        fallen_at = (i+1)*dt
                    if i+1 == warm_steps:
                        warm = plant.xyyaw
                    if i+1 == run_steps:
                        end = plant.xyyaw
                        applied = float(controller.command[0])
                    if i < run_steps:
                        r = plant.transform[:3, :3]
                        angles = [np.arctan2(r[2, 1], r[2, 2]), np.arcsin(np.clip(-r[2, 0], -1., 1.))]
                        peak = np.maximum(peak, np.abs(angles))
                    else:
                        brake = max(brake, plant.transform[0, 3] - end[0])
                if abs(applied - speed) > 1e-8:
                    raise RuntimeError("Test command was clipped")
                print(json.dumps(dict(request_m_s=speed, applied_m_s=applied, profile=profile,
                    run_s=run_steps*dt, decel_s=decel_steps*dt, steady_s=5.+extra_s,
                    steady_x_m_s=(end[0]-warm[0])/(5.+extra_s),
                    drift_y_m=end[1]-start[1], yaw_rad=end[2],
                    peak_roll_deg=np.degrees(peak[0]), peak_pitch_deg=np.degrees(peak[1]),
                    max_stop_dx_m=brake, fallen_at_s=fallen_at, fallen=plant.fallen)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true",
                        help="test forward commands through 1.5 m/s only on the empty test plane")
    parser.add_argument("--smooth-stop", action="store_true",
                        help="with --extended, decelerate at 1 m/s² before stopping")
    args = parser.parse_args()
    if args.smooth_stop and not args.extended:
        parser.error("--smooth-stop requires --extended")
    empty = SimpleNamespace(config=SimpleNamespace(resolution_m=.05),
                            obstacles=np.zeros((1, 1), bool))
    plant = Go2Plant(empty, [0., 0., 0.])
    if args.extended:
        return extended_probe(plant, args.smooth_stop)
    for speed in (.2, .25, .35, .45, .50, .55, .65, .75):
        plant.initialise()
        start = plant.xyyaw
        plant.step([speed, 0.], 1.)
        warm = plant.xyyaw
        plant.step([speed, 0.], 5.)
        end = plant.xyyaw
        applied = float(plant.controller.command[0])
        plant.step([0., 0.], 1.)
        print(json.dumps(dict(request_m_s=speed, applied_m_s=applied,
                              steady_x_m_s=(end[0]-warm[0])/5.,
                              drift_y_m=end[1]-start[1], yaw_rad=end[2],
                              stop_dx_m=plant.xyyaw[0]-end[0], fallen=plant.fallen)))


if __name__ == "__main__":
    main()
