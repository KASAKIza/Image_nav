"""Composite the simulated Go2 into a third-person view of the scanned scene."""
import mujoco
import numpy as np

from ..map import GaussianMap
from ..rendering import GaussianRenderer, HeightSlice
from .ground_pick import ground_xy, project_xy


class SceneView:
    def __init__(self, session, width=640, height=416):
        self.plant = session.plant
        self.scene = session.scene
        self.scan = session.scene.renderer
        self.scan_path = session.config["map"]["ply"]
        self.cutaway = None
        self.preview_data = None
        self.projection = None
        self.width, self.height = width, height
        self.renderer = mujoco.Renderer(self.plant.model, width=width, height=height)
        self.camera = mujoco.MjvCamera()
        self.camera.distance, self.camera.azimuth, self.camera.elevation = 3.8, 135, -60
        if session.layout is not None:
            self.camera.azimuth = 72 + np.degrees(session.layout.start[2])
            self.camera.elevation = -64
        self.options = mujoco.MjvOption()
        # Group 2 is the visual mesh in the Go2 MJCF. Hide all physics geoms
        # from this camera without touching their simulation state.
        self.options.geomgroup[:] = 0
        self.options.geomgroup[2] = 1

    def pixel(self, xy, z=0.):
        if self.projection is not None:
            return project_xy(*self.projection, xy[:2], z)

    def ground(self, pixel, *, visible=True, height=0.):
        x, y = pixel
        if self.projection is None or not (0 <= x < self.width and 0 <= y < self.height):
            return None
        point = ground_xy(*self.projection, pixel, height)
        if point is None or not visible:
            return point
        # Wall/ceiling pixels must not create hidden objects behind the scan.
        camera = self.projection[0]
        depth = (np.r_[point, height] - camera[:3, 3]) @ camera[:3, 2]
        scan_z = self.scan_depth[int(y), int(x)]
        if self.scan_alpha[int(y), int(x)] > .85 and 0. < scan_z < depth - .28:
            return None
        return point

    def render(self, *, show_ceiling=False, center=None, start=None, boxes=None):
        scan = self.scan
        if not show_ceiling:
            if self.cutaway is None:
                sliced = HeightSlice(GaussianMap(self.scan_path), scan.frame, max_height=1.55)
                self.cutaway = GaussianRenderer(sliced, scan.frame)
            scan = self.cutaway

        data = self.plant.data
        if start is not None:
            if self.preview_data is None:
                self.preview_data = mujoco.MjData(self.plant.model)
            data = self.preview_data
            self.plant.place(data, start)
        self.camera.lookat[:] = data.xpos[self.plant.base_id] if center is None else center
        self.renderer.update_scene(data, camera=self.camera, scene_option=self.options)
        # Use the exact pose and projection of the MuJoCo render for 3DGS too.
        camera = mujoco.mjv_averageCamera(*self.renderer.scene.camera)
        camera_pose = np.eye(4)
        right = np.cross(camera.forward, camera.up)
        camera_pose[:3, :3] = np.column_stack((right, -camera.up, camera.forward))
        camera_pose[:3, 3] = camera.pos
        vertical = camera.frustum_top - camera.frustum_bottom
        focal = self.height * camera.frustum_near / vertical
        intrinsics = np.array([[focal, 0., self.width / 2],
                               [0., focal, self.height * camera.frustum_top / vertical],
                               [0., 0., 1.]])
        self.projection = camera_pose, intrinsics
        background = scan.render(camera_pose, intrinsics, self.width, self.height)
        self.scan_depth, self.scan_alpha = background.depth_m, background.alpha
        background = self.scene.composite(background, boxes)

        robot = self.renderer.render()
        self.renderer.enable_depth_rendering()
        try:
            robot_depth = self.renderer.render()
        finally:
            self.renderer.disable_depth_rendering()
        visible = robot_depth < .99 * camera.frustum_far
        # Expected depth from the scan is a soft surface estimate. Use it for
        # occlusion only where coverage is strong, with some tolerance at edges.
        occluded = (background.alpha > .85) & (background.depth_m + .05 < robot_depth)
        visible &= ~occluded
        image = background.rgb
        image[visible] = robot[visible]
        return image

    def close(self):
        self.renderer.close()

    def replace(self, session):
        # Creating the new OSMesa context before closing this one corrupts
        # its colour and depth buffers. The cutaway belongs to the static scan.
        self.close()
        view = SceneView(session, self.width, self.height)
        if view.scan is self.scan:
            view.cutaway = self.cutaway
        return view
