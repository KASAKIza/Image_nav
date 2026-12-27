import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

import numpy as np
from PIL import Image

from go2_gs_image_nav.gsnav.fault_snapshot import FaultRecorder
from go2_gs_image_nav.rgbd import RGBDFrame


class SnapshotTest(unittest.TestCase):
    def test_pause_contact_history_and_reset(self):
        # The first wall extends into view despite its distant centre.
        plant = NS(obstacles={0, 1}, obstacle_contacts={(0, 2)}, start=np.zeros(3),
                   xyyaw=np.zeros(3), twist=np.zeros(3),
                   data=NS(geom_xpos=np.array([[6., 1., .4], [8., 2., .4]])),
                   model=NS(geom_size=np.array([[6., .1, .4], [.1, .1, .4]]),
                            geom=lambda i: NS(name=str(i))))
        frame = RGBDFrame('sim:1:0', 1000., np.zeros((1, 2, 3), np.uint8),
                          np.array([[1., np.nan]]), np.array([[True, False]]),
                          np.eye(3), np.eye(4), np.eye(4), 'sim:1', {})
        nav = NS(route=None, tracker=NS(x=None, P=None), goal=None, subgoal_rgb=None)
        session = NS(plant=plant, frame=frame, navigator=nav, epoch=1, seed=7,
                     control_period=.1, status='running', command=np.array([.35, 0.]),
                     visual_counts={}, visual_issue=None, reason=None, goal_rgb=None,
                     goal_K=None, goal_marker=None, trace=[], motion=None)
        recorder = FaultRecorder(session)
        for session.step_index in range(60):
            recorder.record()
        session.command[:] = 0
        session.status = 'paused'
        with TemporaryDirectory() as tmp:
            folder = recorder.save('原走廊', Path(tmp))
            data = json.loads((folder / 'metadata.json').read_text())
            self.assertEqual(len(data['history']), 50)
            self.assertEqual(data['history'][-1]['command_vx_wz'], [.35, 0.])
            self.assertEqual(data['current']['command_vx_wz'], [0., 0.])
            self.assertEqual([b['id'] for b in data['nearby_boxes']], [0])
            with Image.open(folder / 'map.png') as image:
                self.assertEqual(image.getpixel((330, 180)), (255, 99, 71))
            with np.load(folder / 'sensor.npz') as raw:
                np.testing.assert_equal(raw['depth_m'], frame.depth_m)
            session.epoch += 1
            recorder.record()
            self.assertEqual(len(recorder.history), 1)
