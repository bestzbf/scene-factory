"""Fit one upright similarity from measured relative poses to a room hypothesis."""
from __future__ import annotations

import copy
import math

from schema import obj, vector

ROOM_FRAME_SCHEMA = obj({'apply': {'type': 'boolean'},
    'scale_m_per_baseline': {'type': 'number', 'minimum': .25, 'maximum': 80},
    'yaw_degrees': {'type': 'number', 'minimum': -180, 'maximum': 180},
    'translation_m': vector(3, -100, 100)})


def _room_side(position, room, front_open):
    x, y, z = position
    if z < .35 or z > room['height']-.04 or abs(x) >= room['width']/2-.015:
        return None
    if -2 <= y < 0 and front_open:
        return 'outside_open_front'
    return 'inside' if 0 <= y < room['depth']-.015 else None


def _inside_fixture(position, objects):
    for item in objects:
        dx, dy, dz = (a-b for a,b in zip(position, item['position']))
        w, d, h = item['dimensions']
        rad = math.radians(item['rotation_z_deg'])
        c, s = math.cos(rad), math.sin(rad)
        if .025 < dz < h-.025 and abs(c*dx+s*dy) < w/2-.025 and abs(c*dy-s*dx) < d/2-.025:
            return True
    return False


def align(bundle, context, layout=None):
    """Apply all registered poses together or keep every original room camera.

    The layout hypotheses determine scale, room origin and yaw. The relative
    measurements have no independent evidence about those metric quantities.
    Unregistered views are never translated into the SfM coordinate frame.
    """
    if context is None or not context[2]['use_camera_priors']:
        return bundle, None
    import numpy as np

    evidence, reference, options = context
    report = {'schema_version': 1, 'method': 'single_upright_similarity_all_registered_views',
              'evidence_sha256': reference['sha256'], 'status': 'rejected',
              'registered_views': evidence['registered_views'],
              'unregistered_views': evidence['unregistered_views'],
              'applied_views': [], 'metric_scale_measured': False}

    def reject(reason):
        report['reason'] = reason
        return bundle, report

    if evidence['status'] != 'usable':
        return reject('no_usable_component')
    if not evidence.get('relative_frame', {}).get('up_usable_for_metric_alignment'):
        return reject('ambiguous_room_vertical')
    priors = {p['view_id']: p for p in evidence['camera_priors']}
    registered = set(evidence['registered_views'])
    pairs = [(view['camera'], priors[view['id']]) for view in bundle['views'] if view['id'] in registered]
    if (len(pairs) != len(registered) or len(pairs) < options['min_registered_views'] or
            any(not {'center','forward','roll_degrees'} <= prior.keys() for _, prior in pairs)):
        return reject('missing_registered_pose')
    photo_c = np.asarray([prior['center'] for _, prior in pairs], dtype=float)
    photo_f = np.asarray([prior['forward'] for _, prior in pairs], dtype=float)
    room_c = np.asarray([camera['position'] for camera, _ in pairs], dtype=float)
    room_f = np.asarray([camera['target'] for camera, _ in pairs], dtype=float)-room_c
    room_f /= np.linalg.norm(room_f, axis=1)[:,None]
    photo_f /= np.linalg.norm(photo_f, axis=1)[:,None]
    proposal = (layout or {}).get('photo_room_frame')
    if proposal is None:
        # Compatibility for callers with only independent camera hypotheses.
        # Derive yaw from directions, without selecting a subset of the poses.
        photo_xy, room_xy = photo_f[:,:2], room_f[:,:2]
        weights = np.linalg.norm(photo_xy, axis=1)*np.linalg.norm(room_xy, axis=1)
        crosses = photo_xy[:,0]*room_xy[:,1]-photo_xy[:,1]*room_xy[:,0]
        dots = np.sum(photo_xy*room_xy, axis=1)
        cross, dot = map(float, (crosses.sum(), dots.sum()))
        coherence = math.hypot(cross,dot)/max(1e-8, float(weights.sum()))
        report['yaw_alignment'] = {'coherence': round(coherence,4),
            'required_world_yaw_deg_by_view': {prior['view_id']: round(math.degrees(math.atan2(c,d)),3)
                for (_,prior), c,d,w in zip(pairs,crosses,dots,weights) if w > .10}}
        if weights.sum() < 1.5 or coherence < .85:
            return reject('registered_views_disagree_on_room_yaw')
        yaw = math.atan2(cross, dot)
    else:
        if not proposal['apply']:
            return reject('layout_could_not_locate_photo_frame')
        yaw = math.radians(proposal['yaw_degrees'])
        report['method'] = 'photo_relative_poses_with_single_model_estimated_room_frame'
    c,s = math.cos(yaw), math.sin(yaw)
    rotate = np.asarray([[c,-s,0],[s,c,0],[0,0,1]])
    projected_c, projected_f = photo_c@rotate.T, photo_f@rotate.T
    angle = np.degrees(np.arccos(np.clip(np.sum(projected_f*room_f, axis=1), -1, 1)))
    report['direction_difference_degrees'] = [round(float(a),3) for a in angle]
    if proposal is None and (max(angle) > 24 or np.median(angle) > 14):
        return reject('measured_directions_conflict_with_room_hypothesis')
    a = projected_c[:,:2] - projected_c[:,:2].mean(axis=0)
    b = room_c[:,:2] - room_c[:,:2].mean(axis=0)
    if np.sum(a*a) < .05:
        return reject('insufficient_camera_baseline')
    scale = float(proposal['scale_m_per_baseline']) if proposal else float(np.sum(a*b)/np.sum(a*a))
    base = bundle['shared_scene']['base_scene']
    room = base['room']
    if not .25 <= scale <= 1.25*math.hypot(room['width'], room['depth']):
        return reject('invalid_estimated_scale')
    translation = np.asarray(proposal['translation_m']) if proposal else (room_c - scale*projected_c).mean(axis=0)
    target_c = scale*projected_c + translation
    errors = target_c-room_c
    report['alignment'] = {'scale_m_per_baseline': round(scale,5), 'yaw_degrees': round(math.degrees(yaw),4),
                           'translation_m': translation.round(5).tolist(),
                           'position_delta_m': np.linalg.norm(errors, axis=1).round(4).tolist()}
    horizontal = np.linalg.norm(errors[:,:2], axis=1)
    if proposal is None and (max(horizontal) > min(.85, max(.40, scale*.17)) or np.median(horizontal) > .42 or
                              max(abs(errors[:,2])) > .35):
        return reject('measured_centres_conflict_with_room_hypothesis')
    front_open = not bundle['architecture']['front_wall']
    structures = [{'position': [*s['center_m'][:2], s['center_m'][2]-s['size_m'][2]/2],
                   'dimensions': s['size_m'], 'rotation_z_deg':s['rotation_z_deg']}
                  for s in (layout or {}).get('retail_details', {}).get('structures', [])]
    updates = {}
    for (prior_camera, measured), position, direction in zip(pairs, target_c, projected_f):
        identifier = measured['view_id']
        before_side = _room_side(prior_camera['position'], room, front_open)
        after_side = _room_side(position, room, front_open)
        def fail(reason):
            report['conflicting_view'] = identifier
            return reject(reason)
        if after_side is None or after_side != before_side or (after_side == 'outside_open_front' and direction[1] <= 0):
            return fail('camera_would_leave_room_or_change_entrance_side')
        if _inside_fixture(position, base['objects']) or _inside_fixture(position, structures):
            return fail('camera_would_be_inside_a_fixture')
        target_distance = float(np.linalg.norm(np.asarray(prior_camera['target'])-prior_camera['position']))
        lens = measured.get('lens_mm')
        apply_lens = bool(measured.get('lens_usable_for_render') and lens and
                          (proposal or abs(lens-prior_camera['lens_mm']) <= max(5., prior_camera['lens_mm']*.38)))
        roll = measured['roll_degrees']
        if proposal is None and abs((roll-prior_camera['roll_degrees']+180)%360-180) > 18:
            return fail('measured_roll_conflicts_with_room_hypothesis')
        updates[identifier] = {'position': position.round(6).tolist(),
            'target': (position + target_distance*direction).round(6).tolist(),
            'lens_mm': lens if apply_lens else prior_camera['lens_mm'], 'roll_degrees': roll}
    result = copy.deepcopy(bundle)
    for view in result['views']:
        if view['id'] in updates:
            view['camera'] = updates[view['id']]
    first = result['views'][0]['camera']
    result['shared_scene']['base_scene']['camera'] = {key: copy.deepcopy(first[key]) for key in ('position','target','lens_mm')}
    result['shared_scene']['camera']['roll_degrees'] = first['roll_degrees']
    report.update(status='applied', applied_views=list(updates),
                  changed_lens_views=[measured['view_id'] for current, measured in pairs
                                      if updates[measured['view_id']]['lens_mm'] != current['lens_mm']])
    return result, report
