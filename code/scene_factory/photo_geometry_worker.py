"""Private subprocess for feature tracks, COLMAP, and compact photo evidence.

Torch and COLMAP have separate OpenMP runtimes on macOS. Never import them
in the same process. Only the COLMAP process sees or writes the sparse model.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import itertools
from pathlib import Path
import shutil
import subprocess
import sys

from batch import atomic_json, file_sha256, read_json
from photo_geometry import EVIDENCE_FILE, WEIGHTS


def feature_stage(folder, inputs):
    import numpy as np
    import torch
    sys.modules['pycolmap'] = None  # Disable the unused LightGlue SIFT backend.
    from lightglue import LightGlue, SuperPoint
    from lightglue.utils import load_image, rbd

    # We only load receipt-bound local weights, never trigger an implicit fetch.
    def load_weights(url, *args, file_name=None, **kwargs):
        name = file_name or url.rsplit('/', 1)[-1]
        if name not in WEIGHTS:
            raise ValueError('Unexpected photo feature weight name')
        weight = inputs['runtime']['weights'][name]
        if file_sha256(weight['path']) != weight['sha256']:
            raise ValueError('Photo feature weights changed during the run')
        return torch.load(weight['path'], map_location='cpu', weights_only=True)

    torch.hub.load_state_dict_from_url = load_weights
    settings = inputs['options']
    torch.set_num_threads(settings['threads'])
    torch.manual_seed(inputs['seed'])
    device = settings['feature_device']
    if device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('Photo geometry is configured for MPS, but MPS is unavailable')
    with torch.inference_mode():
        extractor = SuperPoint(max_num_keypoints=settings['max_keypoints']).eval().to(device)
        matcher = LightGlue(features='superpoint', flash=False, depth_confidence=-1,
                            width_confidence=-1).eval().to(device)
        cached, arrays = {}, {}
        for path in sorted((folder/'images').glob('*.png')):
            cached[path.name] = extractor.extract(load_image(path).to(device))
            arrays[path.name] = cached[path.name]['keypoints'][0].cpu().numpy()
            print('EXTRACT', path.name, len(arrays[path.name]), flush=True)
        for left, right in itertools.combinations(cached, 2):
            result = rbd(matcher({'image0': cached[left], 'image1': cached[right]}))
            name = left + '__' + right
            arrays[name] = result['matches'].cpu().numpy().astype(np.uint32)
            print('MATCH', left, right, len(arrays[name]), flush=True)
        np.savez_compressed(folder/'features.npz', **arrays)


def prepare_images(folder, inputs):
    from PIL import Image
    images = folder/'images'
    images.mkdir()
    result = {}
    for index, photo in enumerate(inputs['photos'], 1):
        path = Path(photo['reference'])  # Already correctly EXIF-oriented.
        if file_sha256(path) != photo['reference_sha256']:
            raise ValueError('Normalized reference changed before matching')
        name = f'frame_{index:02d}.png'
        w, h = photo['size']
        scale = min(1.0, inputs['options']['max_edge']/max(w, h))
        size = (max(1, round(w*scale)), max(1, round(h*scale)))
        with Image.open(path) as image:
            image.convert('RGB').resize(size, Image.Resampling.LANCZOS).save(images/name)
        result[name] = {'view_id': photo['view_id'], 'matching_size': list(size)}
    atomic_json(folder/'matching_images.json', result)
    return result


def _models(folder, inputs, photos):
    import numpy as np
    import pycolmap as pc

    settings = inputs['options']
    pc.set_random_seed(inputs['seed'])
    database = folder/'database.db'
    pairs = []
    with np.load(folder/'features.npz') as data, pc.Database.open(database) as db:
        cameras, ids = {}, {}
        for name, photo in photos.items():
            w, h = photo['matching_size']
            # Pixel-ratio grouping is an explicit self-calibration assumption.
            # Different resolutions/aspect groups do not share focal or radial parameters.
            if (w, h) not in cameras:
                camera = pc.Camera(model='SIMPLE_RADIAL', width=w, height=h,
                                   params=[.72*max(w,h), w/2, h/2, 0.])
                cameras[w, h] = db.write_camera(camera)
            ids[name] = db.write_image(pc.Image(name=name, camera_id=cameras[w, h]))
            # LightGlue uses index centres, COLMAP centres are offset by 0.5 px.
            db.write_keypoints(ids[name], np.asarray(data[name] + .5, dtype=np.float32))
        for left, right in itertools.combinations(photos, 2):
            matches = data[left+'__'+right]
            if len(matches) >= 15:
                db.write_matches(ids[left], ids[right], matches)
                pairs.append(left + ' ' + right)
    pairs_file = folder/'pairs.txt'
    pairs_file.write_text(''.join(pair+'\n' for pair in pairs), encoding='utf-8')
    sparse = folder/'sparse'
    sparse.mkdir()
    if not pairs:
        return []
    pc.verify_matches(database, pairs_file)
    options = pc.IncrementalPipelineOptions(num_threads=settings['threads'], min_model_size=3,
        max_num_models=4, random_seed=inputs['seed'], structure_less_registration_fallback=False)
    options.mapper.init_min_tri_angle = 3
    options.mapper.init_min_num_inliers = 45
    options.mapper.abs_pose_min_num_inliers = 28
    options.mapper.abs_pose_min_inlier_ratio = .15
    options.triangulation.min_angle = 1.2
    options.triangulation.ignore_two_view_tracks = False
    options.ba_global_max_num_iterations = 100
    options.ba_use_gpu = False
    options.extract_colors = False
    models = pc.incremental_mapping(database, folder/'images', sparse, options=options)
    return sorted(models.values(), key=lambda m: (-m.num_reg_images(), -m.num_points3D(),
                   tuple(sorted(im.name for im in m.images.values() if im.has_pose))))


def _line_observations(images, image_directory):
    """Back-project long near-vertical image segments to bearing planes."""
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    frames = []
    for image in images:
        pixels = cv2.imread(str(image_directory/image.name), cv2.IMREAD_GRAYSCALE)
        lines = detector.detect(pixels)[0] if pixels is not None else None
        if lines is None:
            continue
        lines = lines.reshape(-1, 2, 2) + .5
        delta = lines[:, 1]-lines[:, 0]
        lengths = np.linalg.norm(delta, axis=1)
        keep = (lengths >= .058*max(pixels.shape)) & (abs(delta[:,1]) > .75*lengths)
        lines, lengths = lines[keep], lengths[keep]
        if len(lines) < 5:
            continue
        order = np.argsort(-lengths, kind='stable')[:80]
        rays = image.camera.cam_from_img(lines[order].reshape(-1,2)).reshape(-1,2,2)
        valid = np.isfinite(rays).all(axis=(1,2))
        rays = np.concatenate((rays[valid], np.ones((sum(valid),2,1))), axis=2)
        normals = np.cross(rays[:,0], rays[:,1]); midpoints = rays.mean(axis=1)
        norm = np.linalg.norm(normals, axis=1)
        keep = norm > 1e-8
        if sum(keep) < 5:
            continue
        world_to_cam = image.cam_from_world().matrix()[:,:3]
        frames.append((image.name, (normals[keep]/norm[keep,None])@world_to_cam,
            (midpoints[keep]/np.linalg.norm(midpoints[keep],axis=1)[:,None])@world_to_cam,
            np.minimum(lengths[order][valid][keep], .18*max(pixels.shape))))
    return frames


def _fit_line_vertical(frames, camera_up, seed):
    """Estimate one direction from lines in distinct registered views."""
    import numpy as np

    if len(frames) < 3:
        return None, {}
    normals = np.concatenate([row[1] for row in frames]); midpoints = np.concatenate([row[2] for row in frames])
    groups = np.repeat(np.arange(len(frames)), [len(row[1]) for row in frames])
    weights = np.concatenate([row[3]/sum(row[3]) for row in frames])
    random = np.random.default_rng(seed)
    # Bound vote cost for many views; avoid materializing all O(lines^2) pairs.
    picks = random.integers(len(normals), size=(16000,2))
    picks = picks[groups[picks[:,0]] != groups[picks[:,1]]]
    crosses = np.cross(normals[picks[:,0]], normals[picks[:,1]])
    length = np.linalg.norm(crosses, axis=1)
    candidates = crosses[length > .14]/length[length > .14,None]
    candidates *= np.sign(candidates@camera_up)[:,None]
    candidates = np.vstack((candidates[candidates@camera_up > .825], camera_up))

    def errors(directions):
        # Segment alignment is an angular constraint at its central ray.
        return np.abs(directions@normals.T)/np.sqrt(np.maximum(.1, 1-(directions@midpoints.T)**2))

    votes = np.concatenate([np.maximum(0.,1.-(errors(c)/.06)**2)@weights
                            for c in np.array_split(candidates, 1+len(candidates)//256)])
    up = candidates[int(np.argmax(votes))]
    for _ in range(3):
        residual = errors(up[None,:])[0]
        strength = weights*np.maximum(0., 1.-(residual/.06)**2)
        values, basis = np.linalg.eigh((normals*strength[:,None]).T@normals)
        up = basis[:,0]*np.sign(basis[:,0]@camera_up)
    residual = errors(up[None,:])[0]
    by_view = np.bincount(groups, weights=weights*(residual < .06), minlength=len(frames))
    supporting = [row[0] for i,row in enumerate(frames) if by_view[i] >= .25 and
                  np.count_nonzero((groups==i) & (residual < .06)) >= 5]
    competing = votes[candidates@up < np.cos(np.radians(8.))]
    margin = 1.-float(competing.max(initial=0))/max(1e-8, float(votes.max()))
    verified = (len(supporting) >= max(3, int(np.ceil(.55*len(frames)))) and
                margin > .15 and values[1] > max(.05, 8.*values[0]) and up@camera_up > .825)
    diagnostics = {'candidate_views': len(frames), 'supporting_frames': supporting,
                   'alternative_direction_margin': round(margin, 4), 'passed': bool(verified)}
    return (up if verified else None), diagnostics


def _relative_frame(centres, rotations, frames=(), seed=166):
    import numpy as np

    right, camera_up = rotations[:, 0, :], -rotations[:, 1, :]
    mean_up = camera_up.mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_up))
    if mean_norm < .65:
        return None
    mean_up /= mean_norm
    line_up, diagnostics = _fit_line_vertical(frames, mean_up, seed)
    values, axes = np.linalg.eigh(right.T@right/len(right))
    up = axes[:, 0].copy()
    if up@mean_up < 0:
        up *= -1
    reliable = bool(values[1] >= .035 and values[0] <= .012 and up@mean_up > .8)
    method = 'common_horizontal_camera_right' if reliable else 'approximate_mean_camera_up'
    if line_up is not None:
        up, reliable, method = line_up, True, 'multiview_vertical_lines'
    elif not reliable:
        up = mean_up
    horizontal = centres - (centres@up)[:, None]*up
    a, b = max(itertools.combinations(range(len(centres)), 2),
               key=lambda pair: np.linalg.norm(horizontal[pair[1]]-horizontal[pair[0]]))
    travel = horizontal[b] - horizontal[a]
    baseline = float(np.linalg.norm(travel))
    if not np.isfinite(baseline) or baseline < 1e-7:
        return None
    along = travel/baseline
    across = np.cross(along, up)
    basis = np.array([across, along, up]).T
    origin = centres.mean(axis=0)
    record = {'unit': 'longest horizontal camera baseline', 'origin': 'centroid of the main component',
              'up_method': method, 'vertical_lines': diagnostics,
              'up_usable_for_metric_alignment': reliable,
              'image_right_up_rms_sine': round(float(np.sqrt(np.mean((right@up)**2))), 5)}
    return origin, basis, baseline, record


def _pinhole_priors(model, images):
    """Fit the renderer's centred, square-pixel pinhole to measured tracks."""
    import numpy as np

    groups, observations = defaultdict(list), {}
    for image in images:
        points = [p for p in image.points2D if p.has_point3D() and p.point3D_id in model.points3D]
        if len(points) < 25:
            continue
        camera = image.camera
        w, h = camera.width, camera.height
        xyz = np.asarray([model.points3D[p.point3D_id].xyz for p in points])
        pixels = np.asarray([p.xy for p in points])
        matrix = image.cam_from_world().matrix()
        cam = xyz@matrix[:, :3].T + matrix[:, 3]
        valid = (cam[:, 2] > 1e-8) & np.isfinite(cam).all(axis=1) & np.isfinite(pixels).all(axis=1)
        rays, pixels = cam[valid,:2]/cam[valid,2:3], pixels[valid]
        if len(rays) < 25:
            continue
        observations[image.image_id] = (rays, pixels - [w/2, h/2])
        groups[image.camera_id].append(image)
    result = {}
    for group in groups.values():
        # A denser view should not dominate the shared calibration.
        numerator = denominator = 0.
        for image in group:
            rays, pixels = observations[image.image_id]
            numerator += np.sum(rays*pixels)/len(rays)
            denominator += np.sum(rays*rays)/len(rays)
        if denominator < 1e-8:
            continue
        focal = float(numerator/denominator)
        for image in group:
            rays, pixels = observations[image.image_id]
            w, h = image.camera.width, image.camera.height
            lens = 36*focal/max(w, h)
            p90 = float(np.percentile(np.linalg.norm(rays*focal-pixels, axis=1), 90))
            span = (np.percentile(pixels, 90, axis=0)-np.percentile(pixels, 10, axis=0))/[w,h]
            result[image.image_id] = {'lens_mm': round(lens, 5), 'pinhole_p90_px': round(p90, 3),
                'pinhole_p90_edge_fraction': round(p90/max(w,h), 6),
                'lens_usable_for_render': bool(12 <= lens <= 85 and p90 <= .025*max(w,h)
                                               and min(span) >= .16),
                'feature_span_xy_fraction': np.round(span, 4).tolist()}
    return result


def _plane_candidates(model, transform, view_ids, seed, max_error):
    import numpy as np

    origin, basis, baseline, _ = transform
    points = [p for _, p in sorted(model.points3D.items())
              if p.error <= max_error and len(p.track.elements) >= 3 and np.isfinite(p.xyz).all()]
    if len(points) < 45:
        return []
    random = np.random.default_rng(seed)
    if len(points) > 5000:
        points = [points[i] for i in sorted(random.choice(len(points), 5000, replace=False))]
    xyz = (np.asarray([p.xyz for p in points])-origin)@basis/baseline
    # Very distant points from weak triangulation must not dominate extents.
    remaining = np.flatnonzero(np.linalg.norm(xyz, axis=1) <= 4)
    candidates = []
    for _ in range(5):
        if len(remaining) < 45:
            break
        cloud = xyz[remaining]
        best = np.empty(0, dtype=int)
        for _ in range(260):
            a,b,c = cloud[random.choice(len(cloud), 3, replace=False)]
            normal = np.cross(b-a,c-a)
            length = np.linalg.norm(normal)
            if length < .003:
                continue
            mask = np.flatnonzero(np.abs((cloud-a)@(normal/length)) < .012)
            if len(mask) > len(best):
                best = mask
        if len(best) < 45:
            break
        support = remaining[best]
        remaining = np.delete(remaining, best)
        center = np.median(xyz[support], axis=0)
        _, _, axes = np.linalg.svd(xyz[support]-center, full_matrices=False)
        spread = np.percentile((xyz[support]-center)@axes[:2].T, 90, axis=0) - np.percentile(
            (xyz[support]-center)@axes[:2].T, 10, axis=0)
        if min(spread) < .06:
            continue
        votes = Counter(view_ids[e.image_id] for i in support for e in points[i].track.elements
                        if e.image_id in view_ids)
        supported = sorted(key for key, count in votes.items() if count >= 12)
        if len(supported) < 3:
            continue
        normal = axes[2]
        if normal[np.argmax(np.abs(normal))] < 0:
            normal *= -1
        candidates.append({'center': np.round(center, 4).tolist(), 'normal': np.round(normal, 4).tolist(),
            'in_plane_extents_p10_to_p90': np.round(spread, 4).tolist(), 'track_count': len(support),
            'supported_views': supported,
            'orientation_hint': 'horizontal' if abs(normal[2]) > .9 else
                                'vertical' if abs(normal[2]) < .2 else 'oblique'})
    return candidates


def summarize(models, photos, inputs, image_directory):
    import numpy as np

    options = inputs['options']
    components, images_per_model = [], []
    for i, model in enumerate(models):
        images = sorted((image for image in model.images.values() if image.has_pose), key=lambda im: im.name)
        images_per_model.append(images)
        error = float(model.compute_mean_reprojection_error())
        components.append({'id': i, 'views': [photos[im.name]['view_id'] for im in images],
            'sparse_points': model.num_points3D(), 'mean_reprojection_error_px': round(error, 4) if np.isfinite(error) else None})
    # Other reconstructions are not in this coordinate system even if they
    # contain some of the same frames. Never stitch them by view numbering.
    primary = next((c for c in components if len(c['views']) >= options['min_registered_views'] and
        c['sparse_points'] >= options['min_points3d'] and c['mean_reprojection_error_px'] is not None and
        c['mean_reprojection_error_px'] <= options['max_reprojection_error_px']), None)
    registered = primary['views'] if primary else []
    result = {'schema_version': 1, 'scene_id': inputs['scene_id'], 'components': components,
        'selected_component': primary['id'] if primary else None, 'metric_scale_known': False,
        'status': 'usable' if primary else 'needs_review', 'registered_views': registered,
        'unregistered_views': [p['view_id'] for p in photos.values() if p['view_id'] not in registered],
        'camera_priors': [], 'plane_candidates': [], 'shared_intrinsics': [],
        'limits': ['Component coordinates are independent until aligned to physical landmarks.',
                   'EXIF-oriented photos are matched on a reduced image; residuals are in matching-image pixels.',
                   'Feature reprojection is not a measure of layout or render fidelity.',
                   'Same matching dimensions share focal and radial parameters; mixed lenses can violate this assumption.',
                   'Sparse planes may be fixture or merchandise surfaces. No plane is identified as floor or wall.']}
    if primary is None:
        result['reason'] = 'no_component_passed_registration_quality'
        return result
    index = primary['id']
    model, images = models[index], images_per_model[index]
    centres = np.asarray([im.projection_center() for im in images])
    rotations = np.asarray([im.cam_from_world().matrix()[:, :3] for im in images])
    transform = _relative_frame(centres, rotations, _line_observations(images, image_directory), inputs['seed'])
    fitted = _pinhole_priors(model, images)
    groups = defaultdict(list)
    if transform:
        origin, basis, baseline, record = transform
        if 'supporting_frames' in record['vertical_lines']:
            record['vertical_lines']['supporting_views'] = [photos[name]['view_id']
                for name in record['vertical_lines'].pop('supporting_frames')]
        result['relative_frame'] = record
        centres = (centres-origin)@basis/baseline
        rotations = rotations@basis
    else:
        result['limits'].append('No stable approximate vertical frame; only intrinsics are supplied.')
    for i, im in enumerate(images):
        view = photos[im.name]['view_id']
        groups[im.camera_id].append(view)
        camera = {'view_id': view, 'observations_3d': im.num_points3D, **fitted.get(im.image_id, {})}
        if transform:
            forward, right = rotations[i, 2], rotations[i, 0]
            horizontal_right = np.cross(forward, (0.,0.,1.))
            if np.linalg.norm(horizontal_right) > .05:
                horizontal_right /= np.linalg.norm(horizontal_right)
                roll = np.degrees(np.arctan2(right@np.cross(horizontal_right, forward), right@horizontal_right))
                camera.update(center=np.round(centres[i], 6).tolist(), forward=np.round(forward, 6).tolist(),
                              roll_degrees=round(float(roll), 4))
        result['camera_priors'].append(camera)
    for camera_id, views in sorted(groups.items()):
        c = model.cameras[camera_id]
        result['shared_intrinsics'].append({'views': views, 'model': c.model_name,
            'matching_size': [c.width,c.height], 'params': np.round(c.params, 6).tolist()})
    if transform and options['use_layout_evidence']:
        result['plane_candidates'] = _plane_candidates(model, transform,
            {im.image_id: photos[im.name]['view_id'] for im in images}, inputs['seed'], options['max_reprojection_error_px'])
    return result


def main():
    folder = Path(sys.argv[1]).resolve()
    inputs = read_json(folder/'inputs.json')
    if len(sys.argv) == 3 and sys.argv[2] == '--features':
        feature_stage(folder, inputs)
        return
    photos = prepare_images(folder, inputs)
    subprocess.run([sys.executable, __file__, str(folder), '--features'], check=True)
    report = summarize(_models(folder, inputs, photos), photos, inputs, folder/'images')
    atomic_json(folder/EVIDENCE_FILE, report)
    # The exact derived matching sizes, original inputs, feature and COLMAP
    # data are enough to recreate these disposable matching-image copies.
    shutil.rmtree(folder/'images')
    print('STATUS', report['status'], 'REGISTERED_VIEWS', report['registered_views'], flush=True)


if __name__ == '__main__':
    main()
