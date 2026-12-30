"""Conservative 3D separation of the Go2 collision shapes from obstacle boxes."""
import mujoco
import numpy as np


class CollisionBounds:
    """Measure distances between enclosing world-axis boxes at physics steps.

    A positive distance is a lower bound on separation for those sampled poses.
    A zero value requires the MuJoCo contacts to distinguish touching from overlap
    of just the bounding boxes. The support plane is intentionally excluded.
    """

    def __init__(self):
        self.model = None
        self.nearest = None

    def _prepare(self, plant):
        model = self.model = plant.model
        self.solid = np.array(sorted(plant.obstacles), dtype=int)
        if not len(self.solid):
            return
        ids = self.solid
        if (np.any(model.geom_bodyid[ids] != 0)
                or np.any(model.geom_type[ids] != mujoco.mjtGeom.mjGEOM_BOX)
                or np.any(model.geom_quat[ids, 1:] != 0)
                or np.any(model.geom_contype[ids] != model.geom_contype[ids[0]])
                or np.any(model.geom_conaffinity[ids] != model.geom_conaffinity[ids[0]])):
            raise ValueError("expected map boxes with identical filters and world-aligned axes")
        masks = ((model.geom_contype & model.geom_conaffinity[ids[0]]) |
                 (model.geom_conaffinity & model.geom_contype[ids[0]]))
        self.moving = np.flatnonzero((model.geom_bodyid > 0) & (masks != 0))
        if not len(self.moving):
            raise ValueError("robot has no active collision shapes")
        local = model.geom_aabb[self.moving]
        self.centers = local[:, :3, None]
        self.half = local[:, 3:, None]
        if not np.isfinite(local).all() or np.any(self.half <= 0):
            raise ValueError("invalid local collision bounds")
        self.fixed = model.geom_pos[ids]
        self.boxes = model.geom_size[ids]

    def integrated(self, plant, step):
        # A private data object avoids changing the solver or the replay clock.
        final = mujoco.MjData(plant.model)
        final.qpos[:] = plant.data.qpos
        mujoco.mj_forward(plant.model, final)
        self.observe(plant, step, data=final)

    def observe(self, plant, step, *, data=None):
        if self.model is not plant.model:
            self._prepare(plant)
        if not len(self.solid) or (self.nearest and not self.nearest[0]):
            return
        if data is None:
            data = plant.data
        axes = data.geom_xmat[self.moving].reshape(-1, 3, 3)
        pos = data.geom_xpos[self.moving] + (axes @ self.centers).squeeze(2)
        ext = (np.abs(axes) @ self.half).squeeze(2)
        # First bound the whole robot so distant map boxes need no pair tests.
        lo, hi = (pos - ext).min(axis=0), (pos + ext).max(axis=0)
        gap = np.maximum(np.abs(self.fixed - (lo+hi)/2) - self.boxes - (hi-lo)/2, 0.)
        d2 = np.einsum("ij,ij->i", gap, gap)
        if self.nearest is None:
            # A candidate pair at the nearest coarse box gives a finite upper bound.
            k = int(np.argmin(d2))
            delta = np.maximum(np.abs(self.fixed[k]-pos) - self.boxes[k] - ext, 0.)
            limit = np.einsum("ij,ij->i", delta, delta).min()
        else:
            limit = self.nearest[0]**2
        ids = np.flatnonzero(d2 <= limit + 1e-12)
        if not len(ids):
            return
        delta = np.maximum(np.abs(self.fixed[ids, None] - pos) - self.boxes[ids, None] - ext, 0.)
        distance2 = np.einsum("ijk,ijk->ij", delta, delta)
        a, b = np.unravel_index(distance2.argmin(), distance2.shape)
        value = float(np.sqrt(distance2[a, b]))
        if self.nearest is None or value < self.nearest[0]:
            model = self.model
            i = int(self.moving[b])
            o = int(self.solid[ids[a]])
            self.nearest = (value, step, model.body(model.geom_bodyid[i]).name,
                            model.geom(i).name or str(i), model.geom(o).name)
