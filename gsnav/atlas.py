"""External Gaussian render/compare localization for low-feature goal images.

Inspired by inverse-render localization (iComMa), with a derivative-free SE(2)
refinement suited to the existing calibrated single-floor Go2 camera. Sparse
PnP remains the fast geometric estimator; this adapter is outside the actor.
"""
import argparse
from dataclasses import dataclass, replace
from functools import lru_cache
import json
from pathlib import Path
import time
import cv2
import numpy as np
from scipy.optimize import minimize
from ..configuration import load_config, load_prepared, verify_prepared
from ..geometry import inverse, pixels_to_world, pose, wrap
from ..localization import verified_pose


def _thumbnail(rgb):
    return cv2.resize(rgb, (32, 24), interpolation=cv2.INTER_AREA)


def _weak_alignment(photo, options):
    """Without matching landmarks, require a tighter fit to the reference image."""
    return not 0. <= photo <= options["maximum_photometric_mae"] / 4


def descriptor(rgb):
    if rgb.shape[:2] != (24, 32):
        rgb = _thumbnail(rgb)
    x=rgb.astype(np.float32)/255.
    x=(x-x.mean((0,1),keepdims=True))/(.05+x.std((0,1),keepdims=True))
    return x.ravel()


@dataclass
class RenderPose:
    T_navigation_camera: np.ndarray
    inliers: int
    matches: int
    reprojection_median_px: object
    reference_view: int
    elapsed_ms: float
    photometric_mae: float
    method: str='Gaussian_render_compare_SE2'
    position_sigma_m: float=.15
    yaw_sigma_rad: float=.10
    depth_relative_mae: object=None


def verify_atlas(metadata, manifest, config):
    if metadata["source_sha256"] != manifest["source_sha256"] or metadata["camera"] != config["camera"]:
        raise ValueError("Gaussian atlas source / camera differs from prepared scene")
    if metadata.get("map_frame", manifest["map_frame"]) != manifest["map_frame"]:
        raise ValueError("Gaussian atlas orientation differs from prepared scene")


@lru_cache(maxsize=1)
def _atlas_index(path, revision):
    """Keep only small reference thumbnails and their normalized descriptors."""
    with np.load(path, allow_pickle=False) as data:
        thumbs = np.stack([_thumbnail(rgb) for rgb in data["rgb"]])
        features = np.stack([descriptor(rgb) for rgb in thumbs])
        poses = data["poses"]
        poses.setflags(write=False)
        features.setflags(write=False)
        thumbs.setflags(write=False)
        return poses, features, thumbs, json.loads(str(data["metadata"]))


class GaussianAtlas:
    def __init__(self,root,renderer,mount,config):
        path = (Path(root) / "gaussian_atlas.npz").resolve()
        self.poses, self.features, self.thumbs, self.metadata = _atlas_index(path, path.stat().st_mtime_ns)
        verify_atlas(self.metadata, json.loads((Path(root)/"manifest.json").read_text()), config)
        self.renderer,self.mount,self.config=renderer,mount,config

    def _planar(self, camera):
        base = camera @ inverse(self.mount)
        return np.r_[base[:2, 3], np.arctan2(base[1, 0], base[0, 0])]

    def localize(self, rgb, K, *, prior=None, candidates=None, depth_m=None, valid=None,
                 refinement_evaluations=None, goal=False, seed=None):
        options=self.config['gsnav']['localization'];started=time.perf_counter()
        initial=[]
        if prior is not None:
            initial.append(self._planar(prior))
        else:
            count=options['refinement_candidates'] if candidates is None else candidates
            for index in np.argsort(np.mean((self.features - descriptor(rgb))**2, axis=1)):
                p=self.poses[index]
                if all(np.linalg.norm(p[:2]-q[:2])>.25 or abs(wrap(p[2]-q[2]))>.25 for q in initial):
                    initial.append(p)
                if len(initial)>=count:break
        subdivisions=int(options.get('orientation_subdivisions',1))
        if prior is None and subdivisions>1:
            # Densify the atlas orientation cell before nonlinear refinement;
            # translation must not compensate for coarse heading quantization.
            interval=2.*np.pi/self.metadata['yaw_views']
            offsets=np.linspace(-interval*.5,interval*.5,subdivisions)
            initial=[p+np.array([0.,0.,offset]) for p in initial for offset in offsets]
        width,height=self.config['camera']['width'],self.config['camera']['height']
        query=cv2.resize(rgb,(96,72),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
        query_depth=None
        if depth_m is not None:
            query_depth=cv2.resize(np.asarray(depth_m,dtype=np.float32),(96,72),interpolation=cv2.INTER_NEAREST)
            query_valid=np.isfinite(query_depth)&(query_depth>.1)&(query_depth<10.)
            if valid is not None:query_valid&=cv2.resize(np.asarray(valid,np.uint8),(96,72),interpolation=cv2.INTER_NEAREST).astype(bool)
        targetK=np.asarray(K,float).copy();targetK[0]*=width/rgb.shape[1];targetK[1]*=height/rgb.shape[0]
        gradient=np.abs(cv2.Sobel(query.mean(-1),cv2.CV_32F,1,0))+np.abs(cv2.Sobel(query.mean(-1),cv2.CV_32F,0,1))
        weight=(1.+4.*gradient)[...,None]
        axes = (0, 1)

        def errors(q, *, raw=False):
            view=self.renderer.render(pose(*q,z=self.config['camera']['body_height_m'])@self.mount,targetK,width,height)
            prediction=cv2.resize(view.rgb,(96,72),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
            if raw:
                return float(np.abs(prediction-query).mean())
            mean = prediction.mean(axes, keepdims=True)
            target_mean = query.mean(axes, keepdims=True)
            gain=(((prediction-mean)*(query-target_mean)).mean(axes,keepdims=True)/
                  ((prediction-mean)**2).mean(axes,keepdims=True).clip(1e-5)).clip(.7,1.3)
            adjusted=(prediction-mean)*gain+target_mean
            photo=float(np.mean(np.abs(adjusted-query)*weight))
            relative_depth=0.
            if query_depth is not None:
                depth=cv2.resize(view.depth_m,(96,72),interpolation=cv2.INTER_NEAREST)
                alpha=cv2.resize(view.alpha,(96,72),interpolation=cv2.INTER_NEAREST)
                good=query_valid&(alpha>.7)&np.isfinite(depth)&(depth>.1)
                if good.sum()<64:return photo,1.
                residual=np.abs(np.log(depth[good]/query_depth[good]))
                relative_depth=float(np.minimum(residual,.5).mean())
            return photo,relative_depth

        budget = 'tracking_evaluations' if prior is not None else 'refinement_evaluations'
        evaluations = options[budget] if refinement_evaluations is None else refinement_evaluations
        rotation_first = options.get('rotation_first', False)

        def refine(p, rotate=rotation_first):
            step=np.array([.1,.1,.05]); origin=np.zeros(3)
            def objective(delta):
                photo,depth=errors(p+delta*step)
                return photo+options.get('depth_alignment_weight',.5)*depth
            initial_error=objective(origin)
            optimizer_options=dict(maxfev=evaluations,xtol=.03,ftol=1e-4)
            if rotate:optimizer_options['direc']=np.eye(3)[[2,1,0]]
            optimized=minimize(objective,origin,method='Powell',bounds=[(-4,4),(-4,4),(-5,5)],
                options=optimizer_options)
            return (float(optimized.fun),p+optimized.x*step) if optimized.fun<initial_error else (initial_error,p)

        limit = options['maximum_photometric_mae']
        results = [refine(p) for p in initial]

        def best():
            return min(results, key=lambda item: item[0])

        def uncertain():
            error, q = best()
            return _weak_alignment(error, options) or errors(q, raw=True) > limit

        # A pooled PnP result is a hypothesis. Require a match to the scan.
        expand = goal and prior is None and uncertain()
        if expand and seed is not None:
            results.append(refine(self._planar(seed.T_navigation_camera)))
            expand = uncertain()
        retry = 0
        if expand:
            # Normalization can make unrelated walls look alike. Compare colour
            # thumbnails and keep one shared exposure gain on low-contrast photos.
            residual = np.abs(self.thumbs - _thumbnail(rgb).astype(np.int16)).mean(axis=(1, 2, 3))
            order = np.argsort(residual)[:options.get('extended_refinement_candidates', options['refinement_candidates'])]
            if query.std(axis=(0, 1)).max() < limit:
                axes = (0, 1, 2)
                results = [refine(best()[1])]
            results.extend(refine(self.poses[i]) for i in order)
            retry = 3
        elif prior is None and options.get('refine_global_rejection') and errors(best()[1])[0] > limit:
            retry = 2
        results.sort(key=lambda item: item[0])
        if retry:
            results.extend(refine(p, not rotation_first) for _, p in results[:retry])
            results.sort(key=lambda item: item[0])
        error, q = results[0]
        photo, depth_error = errors(q)
        if photo > limit:
            raise ValueError(f'Gaussian image association rejected: photometric residual {photo:.4f}')
        weights=np.exp(-(np.array([r[0] for r in results])-error)/.005);weights/=weights.sum()
        hypotheses=np.array([r[1] for r in results])
        position_sigma=max(options.get('minimum_position_sigma_m',.05),float(np.sqrt(np.sum(weights*np.sum((hypotheses[:,:2]-q[:2])**2,axis=1)))))
        yaw_sigma=max(.05,float(np.sqrt(np.sum(weights*wrap(hypotheses[:,2]-q[2])**2))))
        return RenderPose(pose(*q,z=self.config['camera']['body_height_m'])@self.mount,
                          0,0,None,-1,(time.perf_counter()-started)*1000.,photo,
                          position_sigma_m=position_sigma,yaw_sigma_rad=yaw_sigma,
                          depth_relative_mae=depth_error if query_depth is not None else None,
                          method='Gaussian_RGBD_render_compare_SE2' if query_depth is not None else 'Gaussian_render_compare_SE2')


def track_view(renderer, rgb, K, prior, depth=None, valid=None):
    """Register the measured image to the static scan at the predicted pose."""
    started = time.perf_counter()
    h, w = rgb.shape[:2]
    view = renderer.render(prior, K, w, h)
    contrast = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 6))
    src, dst = (contrast.apply(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)) for img in (view.rgb, rgb))
    mask = (view.alpha > .7) & np.isfinite(view.depth_m) & (view.depth_m > 0)
    corners = cv2.goodFeaturesToTrack(src, 400, .001, 5., mask=mask.astype(np.uint8))
    if corners is None or len(corners) < 12:
        return None
    # Forward/backward consistency and measured depth reject occluders.
    moved, a, _ = cv2.calcOpticalFlowPyrLK(src, dst, corners, None, maxLevel=2)
    back, b, _ = cv2.calcOpticalFlowPyrLK(dst, src, moved, None, maxLevel=2)
    xy, uv = corners[:, 0], moved[:, 0]
    good = (a & b).ravel().astype(bool) & (np.linalg.norm(back[:, 0]-xy, axis=1) < 1.)
    x, y = np.rint(uv).astype(int).T
    good &= (x >= 0) & (y >= 0) & (x < w) & (y < h)
    x, y = x.clip(0, w-1), y.clip(0, h-1)
    z = view.depth_m[tuple(xy.astype(int).T[::-1])]
    if depth is not None:
        good &= ~valid[y, x] | (abs(depth[y, x]-z) < .1+.1*z)
    world = pixels_to_world(xy[good], z[good], K, prior)
    estimate = verified_pose(world, uv[good].astype(float), K, started)
    if (estimate is None or estimate.inliers < .5 * estimate.matches
            or estimate.reprojection_median_px > 1.5):
        return None
    sigma = np.clip((1.+estimate.reprojection_median_px) / np.sqrt(estimate.inliers), .05, .5)
    return replace(estimate, method="render_LK_PnP", position_sigma_m=.12*sigma, yaw_sigma_rad=.06*sigma)


class HybridDatabase:
    def __init__(self, sparse, atlas, **options):
        self.sparse, self.atlas, self.options = sparse, atlas, options

    def _global(self, rgb, K, depth_m, valid, **options):
        try:
            return self.atlas.localize(rgb, K, depth_m=depth_m, valid=valid, **options)
        except ValueError:
            count = self.options.get("extended_refinement_candidates")
            if count is None:
                raise
            return self.atlas.localize(rgb, K, candidates=count, depth_m=depth_m, valid=valid, **options)

    def localize_goal(self, rgb, K):
        if not np.ptp(rgb, axis=(0, 1)).any():
            raise ValueError("目标照片没有可区分的位置特征。")
        if not self.options.get("refine_goal"):
            return self.localize(rgb, K)
        try:
            seed = self.sparse.localize(rgb, K, pool=True)
        except ValueError:
            seed = None
        if seed is None or seed.reference_view < 0:
            estimate = self._global(rgb, K, None, None, goal=True, seed=seed)
        else:
            try:
                estimate = self.atlas.localize(rgb, K, prior=seed.T_navigation_camera,
                                               refinement_evaluations=self.options["refinement_evaluations"])
            except ValueError:
                estimate = seed
        refined = track_view(self.atlas.renderer, rgb, K, estimate.T_navigation_camera)
        if refined is not None and refined.inliers >= 25:
            return refined
        if isinstance(estimate, RenderPose) and _weak_alignment(estimate.photometric_mae, self.options):
            raise ValueError("目标照片缺少可核验的特征，渲染匹配不可靠。请换一张能看清周边结构的照片。")
        return estimate

    def localize_frame(self, frame, *, prior=None):
        rgb, K = frame.rgb, frame.K
        depth, valid = (frame.depth_m, frame.valid) if self.options.get("rgbd_alignment") else (None, None)
        if prior is None:
            try:
                seed = self.sparse.localize(rgb, K, pool=True)
            except ValueError:
                return self._global(rgb, K, depth, valid)
            if seed.reference_view >= 0 and seed.inliers >= 25:
                return seed
            # Pooled matches only propose a view. Verify it against a fresh rendering.
            refined = track_view(self.atlas.renderer, rgb, K, seed.T_navigation_camera, depth, valid)
            if refined is not None:
                return refined
            return seed if seed.reference_view >= 0 else self._global(rgb, K, depth, valid)
        if self.options.get("track_view"):
            estimate = track_view(self.atlas.renderer, rgb, K, prior, depth, valid)
            if estimate is not None:
                return estimate
        return self.localize(rgb, K, prior=prior, depth_m=depth, valid=valid)

    def localize(self,rgb,K,*,prior=None,candidates=None,depth_m=None,valid=None):
        if prior is not None and candidates is None:
            candidates = self.options.get("tracking_candidates")
        try:estimate=self.sparse.localize(rgb,K,prior=prior,candidates=candidates)
        except ValueError:
            if prior is None:
                return self._global(rgb, K, depth_m, valid)
            if depth_m is None or not self.options.get("track_view"):
                raise
            # A blank wall may have no reliable keypoints. Align RGB-D
            # locally to the static scan and reject inconsistent depths.
            match = self.atlas.localize(rgb, K, prior=prior, depth_m=depth_m, valid=valid)
            if not 0. <= match.depth_relative_mae <= .10:
                raise
            # Convert relative depth residuals to metres at the observed range.
            distance = np.median(depth_m[valid])
            if not np.isfinite(distance) or distance <= 0.:
                raise
            sigma = max(.025, match.depth_relative_mae * distance)
            return replace(match, position_sigma_m=float(sigma))
        if self.options.get("refine_sparse") and (prior is None or self.options.get("refine_tracking")):
            try:return self.atlas.localize(rgb,K,prior=estimate.T_navigation_camera)
            except ValueError:pass
        return estimate


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path(__file__).resolve().parents[1]/'config/baseline.json')
    p.add_argument('--spacing',type=float,default=.3);p.add_argument('--yaw-views',type=int,default=24)
    args=p.parse_args(argv);config=load_config(args.config)
    if not (Path(config['prepared'])/'manifest.json').exists():
        from ..prepare import main as prepare
        prepare(['--config',str(args.config)])
    file=Path(config['prepared'])/'gaussian_atlas.npz'
    if file.exists():
        # A map switch immediately creates its own Scene. Check the cache
        # without loading GPU tensors and extracting all view descriptors twice.
        _, manifest, _ = load_prepared(config["prepared"])
        verify_prepared(config, manifest)
        with np.load(file, allow_pickle=False) as data:
            verify_atlas(json.loads(str(data["metadata"])), manifest, config)
            views = len(data["poses"])
            if "rgb" not in data.files or not views:
                raise ValueError("Incomplete Gaussian atlas")
        print(json.dumps(dict(atlas=str(file), views=views, cached=True)))
        return
    from .scene import Scene
    scene=Scene(config)
    positions=scene.map.anchors(args.spacing)
    poses=np.array([[*xy,yaw] for xy in positions for yaw in np.linspace(-np.pi,np.pi,args.yaw_views,endpoint=False)])
    images=[];started=time.perf_counter()
    for i,p0 in enumerate(poses):
        images.append(cv2.resize(scene.render(p0).rgb,(96,72),interpolation=cv2.INTER_AREA))
        if (i+1)%250==0:print(json.dumps(dict(rendered=i+1,total=len(poses),wall_s=time.perf_counter()-started)),flush=True)
    metadata=dict(source_sha256=scene.manifest['source_sha256'],map_frame=scene.manifest['map_frame'],
                  camera=config['camera'],spacing=args.spacing,
                  yaw_views=args.yaw_views,sensor_render_size=list(scene.size))
    np.savez_compressed(file,poses=poses.astype(np.float32),rgb=np.array(images,np.uint8),metadata=np.array(json.dumps(metadata)))
    print(json.dumps(dict(atlas=str(file),views=len(poses))),flush=True)


if __name__=='__main__':main()
