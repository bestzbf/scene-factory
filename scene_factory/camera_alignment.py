"""Bounded camera fitting to photo landmarks identified by the vision model.

Only cameras change. All observations and reprojection diagnostics stay in the
selection report. Sparse, inconsistent, or boundary-hitting fits are rejected.
"""
import copy
import math

from schema import obj, vector

CORNERS = {
    'bottom_center': (0,0,0), 'top_center': (0,0,1),
    'bottom_front_left': (-.5,-.5,0), 'bottom_front_right': (.5,-.5,0),
    'bottom_back_left': (-.5,.5,0), 'bottom_back_right': (.5,.5,0),
    'top_front_left': (-.5,-.5,1), 'top_front_right': (.5,-.5,1),
    'top_back_left': (-.5,.5,1), 'top_back_right': (.5,.5,1),
}
SCHEMA = {'type':'array','maxItems':240,'items':obj({
    'view_id':{'type':'string','minLength':1,'maxLength':80},
    'object_id':{'type':'string','minLength':1,'maxLength':80},
    'corner':{'type':'string','enum':list(CORNERS)},
    'image_xy':vector(2,0,1),
    'confidence':{'type':'number','minimum':0,'maximum':1},
})}
CONTRACT = '''
CAMERA LANDMARKS: Report 6–12 correspondences per view only when identifiable. Each is a visible physical point corresponding to a named object's bounding corner in its local axes, with image_xy normalized by the original photo width and height from the upper left. Front is local -Y before rotation_z_deg; back is local +Y. Select a visible face using the object's orientation and the camera position. Left and right refer to the object's local X axis. Use at least three objects across the image and at different depths. Skip hidden, ambiguous or unstable bounding corners, including irregular piles of stock. Omit anchors for a view if there are too few reliable observations. These correspondences are estimates; the local solver rejects inconsistent fits.
Prefer matching the same physical frame corners across two or more photographs: the exposed cooler columns, end of a shelf run or counter, or a rigid entrance jamb. If only two such objects are reliably visible, return four or more distributed correspondences rather than inventing a third. For narrow rear and side aisles include near and far landmarks, keep the original portrait dimensions, and use the same IDs even from the opposite direction. Set confidence from visible corner evidence.
'''


def project(points, parameters, width, height):
    import numpy as np
    x,y,z,yaw,pitch,roll,lens=parameters
    yaw,pitch,roll=np.radians([yaw,pitch,roll])
    forward=np.array([math.sin(yaw)*math.cos(pitch),math.cos(yaw)*math.cos(pitch),-math.sin(pitch)])
    right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right)
    up=np.cross(right,forward)
    rr=right*math.cos(roll)+up*math.sin(roll)
    uu=up*math.cos(roll)-right*math.sin(roll)
    delta=np.asarray(points)-[x,y,z];depth=delta@forward
    safe=np.where(depth>.05,depth,.05)
    # Blender AUTO sensor fit uses the longer image edge for square pixels.
    focal=max(width,height)*lens/36
    return np.column_stack([width/2+focal*(delta@rr)/safe,height/2-focal*(delta@uu)/safe]),depth


def parameters(camera):
    import numpy as np
    pos=np.array(camera['position']);direction=np.array(camera['target'])-pos
    return np.r_[pos, math.degrees(math.atan2(direction[0],direction[1])),
                 math.degrees(math.atan2(-direction[2],np.linalg.norm(direction[:2]))),
                 camera.get('roll_degrees',0),camera['lens_mm']]


def _anchor_point(entry, corner):
    x,y,z=CORNERS[corner]
    w,d,h=entry['dimensions']
    yaw=math.radians(entry['rotation_z_deg'])
    x,y=x*w,y*d
    return [entry['position'][0]+x*math.cos(yaw)-y*math.sin(yaw),
            entry['position'][1]+x*math.sin(yaw)+y*math.cos(yaw),
            entry['position'][2]+z*h]


def fit_shared_layout(bundle, layout):
    """Fit one bounded shift per shared fixture with independent pixel holdouts."""
    import numpy as np
    from scipy.optimize import least_squares

    report = {'method':'shared_fixture_offsets_and_camera_aim', 'status':'skipped'}
    entries = {o['id']:o for o in bundle['shared_scene']['base_scene']['objects']}
    objects = {o['id']:o for o in layout['objects']}
    views = {v['id']:v for v in bundle['views']}
    anchors = {}
    for row in layout.get('camera_anchors', ()):
        if row['confidence'] >= .70 and row['object_id'] in entries and row['view_id'] in views:
            anchors.setdefault(row['view_id'], []).append(row)

    held, training = {}, {}
    for view_id, rows in anchors.items():
        if (len(rows)<4 or len({a['object_id'] for a in rows})<2
                or np.any(np.ptp([a['image_xy'] for a in rows], axis=0)<[.22,.14])):
            continue
        # Withhold a corner without making the training set single-object.
        for index in sorted(range(len(rows)), key=lambda i: -rows[i]['confidence']):
            train = rows[:index]+rows[index+1:]
            if len({a['object_id'] for a in train})>=2:
                training[view_id], held[view_id] = train, [rows[index]]
                break
    from retail_refinement import is_stock_fixture
    shared = {}
    for view_id, rows in training.items():
        for a in rows:
            oid = a['object_id']
            category = objects[oid]['category']
            if (objects[oid]['support_id']=='floor'
                    and (is_stock_fixture(oid, category) or category.endswith('_counter')
                         or category == 'double_sided_peg_shelf')):
                shared.setdefault(oid,set()).add(view_id)
    fixtures = sorted((oid for oid, ids in shared.items() if len(ids)>=2),
                      key=lambda oid: (-len(shared[oid]), oid))[:6]
    if not fixtures or len(training)<2:
        return layout, {**report, 'reason':'insufficient_shared_photo_anchors'}

    view_order = sorted(training)
    camera_params = {v:parameters(views[v]['camera']) for v in view_order}
    object_slots = {oid:2*(len(view_order)+i) for i,oid in enumerate(fixtures)}
    walls = [part for part in layout.get('retail_details', {}).get('structures', ())
             if part['role']=='wall_segment']

    def pack(rows_by_view):
        packed = []
        for view_id in view_order:
            view = views[view_id]
            width, height = view['width'], view['height']
            rows = rows_by_view[view_id]
            packed.append((view_id, width, height,
                np.asarray([_anchor_point(entries[a['object_id']],a['corner']) for a in rows]),
                [object_slots.get(a['object_id']) for a in rows],
                np.asarray([a['image_xy'] for a in rows])*[width,height],
                np.sqrt([a['confidence'] for a in rows])))
        return packed

    training_pack, held_pack = pack(training), pack(held)
    limits = np.r_[np.tile([13.,12.],len(view_order)), np.full(2*len(fixtures),.28)]

    def evaluate(values, packs):
        for index, (view_id, width, height, base, slots, target, weights) in enumerate(packs):
            camera = camera_params[view_id].copy()
            camera[3:5] += values[2*index:2*index+2]
            points = base.copy()
            for point, slot in zip(points,slots):
                if slot is not None:
                    point[:2] += values[slot:slot+2]
            pixels, depth = project(points,camera,width,height)
            yield (pixels-target)*720/max(width,height), depth, weights, points

    def residual(values):
        parts = []
        for error, depth, weights, _ in evaluate(values,training_pack):
            parts.extend(((error*weights[:,None]).ravel(),np.minimum(depth-.12,0)*700))
        return np.concatenate([*parts,4*values/limits])

    start = np.zeros(len(limits))
    fit = least_squares(residual,start,bounds=(-limits,limits),loss='soft_l1',f_scale=9,max_nfev=130)
    def errors(values, packs):
        return np.concatenate([np.linalg.norm(e,axis=1) for e,_,_,_ in evaluate(values,packs)])
    before, after = errors(start,held_pack), errors(fit.x,held_pack)
    initial_train, fitted_train = errors(start,training_pack), errors(fit.x,training_pack)
    report.update(status='rejected', shared_fixtures=fixtures, views=view_order,
                  holdout_count=len(before), holdout_before_px720=before.round(2).tolist(),
                  holdout_after_px720=after.round(2).tolist())
    if (not fit.success or np.any(fit.active_mask)
            or np.median(fitted_train)>np.median(initial_train)*.85
            or np.median(after)>min(38.,np.median(before)*.82)
            or np.any(after>before+5.)
            or any(np.any(d<=.12) for _,d,_,_ in evaluate(fit.x,training_pack))
            or any(np.any(d<=.12) for _,d,_,_ in evaluate(fit.x,held_pack))):
        return layout, {**report, 'reason':'held_out_constraints_do_not_support_change'}

    if walls:
        for i, (_, _, _, points) in enumerate(evaluate(fit.x,training_pack)):
            position = views[view_order[i]]['camera']['position']
            if _occluded_anchor_count(position, points, walls)>_occluded_anchor_count(
                    position, training_pack[i][3], walls):
                return layout,{**report,'reason':'fixture_shift_hides_observed_landmarks'}
    shifts = {oid:fit.x[slot:slot+2] for oid,slot in object_slots.items()}
    result = copy.deepcopy(layout)
    for obj in result['objects']:
        root = obj['id']
        while objects[root]['support_id']!='floor':
            root = objects[root]['support_id']
        if root in shifts:
            obj['xy'] = (np.asarray(obj['xy'])+shifts[root]).round(6).tolist()
    for row in result['views']:
        if row['id'] not in training:
            continue
        i = view_order.index(row['id'])
        camera = row['camera']
        params = camera_params[row['id']]
        yaw,pitch = np.radians(params[3:5]+fit.x[2*i:2*i+2])
        direction = np.array([math.sin(yaw)*math.cos(pitch), math.cos(yaw)*math.cos(pitch), -math.sin(pitch)])
        camera['target'] = (params[:3]+math.dist(camera['position'],camera['target'])*direction).round(6).tolist()
    report.update(status='applied', fixture_shifts_m={oid: values.round(4).tolist() for oid,values in shifts.items()})
    return result, report


def _occluded_anchor_count(position, anchors, walls):
    """Count visible-at-capture landmarks hidden by known opaque wall boxes."""
    hidden = set()
    for wall in walls:
        center = wall['center_m']
        half_extents = [extent / 2 for extent in wall['size_m']]
        angle = math.radians(wall['rotation_z_deg'])
        c, s = math.cos(angle), math.sin(angle)
        def local(point):
            x, y, z = (a - b for a, b in zip(point, center))
            return (c * x + s * y, -s * x + c * y, z)

        origin = local(position)
        for index, anchor in enumerate(anchors):
            if index in hidden:
                continue
            length = math.dist(position, anchor)
            if length <= .03:
                continue
            # Ignore the final 3 cm so a landmark on a wall face is still visible.
            enter, leave = 0., 1. - .03 / length
            for start, end, extent in zip(origin, local(anchor), half_extents):
                direction = end - start
                if abs(direction) < 1e-9:
                    if abs(start) > extent:
                        break
                    continue
                near, far = sorted(((-extent - start) / direction, (extent - start) / direction))
                enter, leave = max(enter, near), min(leave, far)
                if enter >= leave:
                    break
            else:
                hidden.add(index)
    return len(hidden)


def fit_camera(camera, world, image_xy, confidence, room, width, height, *, front_open=False):
    try:
        import numpy as np
        from scipy.optimize import least_squares
    except ImportError:
        return None, {'status': 'skipped', 'reason': 'camera_solver_dependency_unavailable'}
    p0=parameters(camera);points=np.array(world);target=np.array(image_xy)*[width,height]
    weights=np.sqrt(confidence)
    # A camera is refined on its original side of the entrance. A failed
    # estimate never changes which photograph the camera represents.
    exterior_front=front_open and p0[1]<0 and camera['target'][1]>camera['position'][1]
    y_min, y_max=(-math.inf, 0.) if exterior_front else (0. if front_open else .03, room['depth']-.03)
    lower=np.maximum(p0-[1.25,1.25,.6,40,35,8,18],[-room['width']/2+.03,y_min,.4,p0[3]-40,-10,-45,12])
    upper=np.minimum(p0+[1.25,1.25,.6,40,35,8,18],[room['width']/2-.03,y_max,room['height']-.03,p0[3]+40,85,45,85])
    if np.any(lower>=upper) or np.any(p0<lower) or np.any(p0>upper):
        return None,{'status':'rejected','reason':'initial_camera_outside_supported_fit_bounds'}
    prior=np.array([.65,.65,.3,15,15,4,9])
    def residual(p):
        pixels,depth=project(points,p,width,height)
        return np.r_[((pixels-target)*weights[:,None]).ravel(),
                     (p-p0)/prior*3,np.minimum(depth-.1,0)*1000]
    result=least_squares(residual,np.clip(p0,lower+1e-6,upper-1e-6),bounds=(lower,upper),
                         loss='soft_l1',f_scale=12,max_nfev=400)
    before=np.linalg.norm(project(points,p0,width,height)[0]-target,axis=1)
    after,depth=project(points,result.x,width,height);errors=np.linalg.norm(after-target,axis=1)
    record={'status':'rejected','before_median_px':float(np.median(before)),
            'after_median_px':float(np.median(errors)),'after_p90_px':float(np.percentile(errors,90)),
            'solver_success':bool(result.success),'parameters_at_bounds':bool(any(result.active_mask)),
            'anchor_count':len(world),'scope':'photo-estimated landmarks; independent render review still required'}
    edge=max(width,height)
    if not result.success:
        record['reason']='solver_did_not_converge'
    elif any(result.active_mask):
        record['reason']='camera_parameter_hit_bound'
    elif min(depth)<=.1:
        record['reason']='anchor_behind_camera'
    elif record['after_median_px']>edge*.035 or record['after_p90_px']>edge*.09:
        record['reason']='reprojection_error_above_limit'
    elif record['after_median_px']>=record['before_median_px']*.8:
        record['reason']='insufficient_reprojection_improvement'
    if 'reason' in record:
        return None,record
    p=result.x;yaw,pitch=np.radians(p[3:5])
    direction=np.array([math.sin(yaw)*math.cos(pitch),math.cos(yaw)*math.cos(pitch),-math.sin(pitch)])
    record['status']='applied'
    return {'position':p[:3].tolist(),'target':(p[:3]+direction*5).tolist(),
            'lens_mm':float(p[6]),'roll_degrees':float(p[5])},record


def align(bundle, layout):
    result=copy.deepcopy(bundle);records={}
    anchors=layout.get('camera_anchors',[])
    if not anchors:return result,records
    front_open=not result['architecture']['front_wall']
    entries={o['id']:o for o in result['shared_scene']['base_scene']['objects']}
    walls = [part for part in layout.get('retail_details', {}).get('structures', [])
             if part['role'] == 'wall_segment']
    for view in result['views']:
        observations=[a for a in anchors if a['view_id']==view['id'] and a['confidence']>=.8
                      and a['object_id'] in entries]
        keys={(a['object_id'],a['corner']) for a in observations}
        if len(keys)!=len(observations):raise ValueError('Duplicate camera anchor')
        if len(observations)<6 or len({a['object_id'] for a in observations})<3:
            records[view['id']]={'status':'skipped','reason':'at_least_6_anchors_on_3_objects_required'};continue
        pixels=[a['image_xy'] for a in observations]
        if (max(p[0] for p in pixels)-min(p[0] for p in pixels)<.3
                or max(p[1] for p in pixels)-min(p[1] for p in pixels)<.2):
            records[view['id']]={'status':'skipped','reason':'anchors_not_spread_across_image'};continue
        world=[]
        for anchor in observations:
            world.append(_anchor_point(entries[anchor['object_id']], anchor['corner']))
        camera,record=fit_camera(view['camera'],world,pixels,[a['confidence'] for a in observations],
                                result['shared_scene']['base_scene']['room'],view['width'],view['height'],
                                front_open=front_open)
        if camera and walls:
            before = _occluded_anchor_count(view['camera']['position'], world, walls)
            after = _occluded_anchor_count(camera['position'], world, walls)
            record.update(initial_occluded_anchors=before, fitted_occluded_anchors=after)
            if after > before and 2 * after >= len(world):
                record.update(status='rejected', reason='fitted_camera_hides_landmarks_behind_wall')
                camera = None
        records[view['id']]=record
        if camera:view['camera']=camera
    first=result['views'][0]['camera']
    result['shared_scene']['base_scene']['camera']={k:copy.deepcopy(first[k]) for k in ('position','target','lens_mm')}
    result['shared_scene']['camera']['roll_degrees']=first['roll_degrees']
    return result,records
