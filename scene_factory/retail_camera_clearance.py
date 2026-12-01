"""Clear proved camera intrusions into photo-inferred retail partitions."""

from mathutils import Vector


_CLEARANCE = .025
_MAX_STEPS = 15
_STEP_M = .02


def _structure_bounds(handles):
    bounds = []
    for root in handles['custom_roots']:
        for obj in root.children_recursive:
            if (obj.type != 'MESH' or obj.hide_render or obj.get('part_type') != 'box'
                    or not obj.get('custom_group_id', '').startswith('photo_structure_')):
                continue
            # The semantic retail expander emits opaque boxes for structures.
            # Restrict the local recovery to thin partitions, jambs and beams.
            measurements = [obj.matrix_world.to_3x3().col[i].length for i in range(3)]
            if min(measurements) <= 0 or min(obj.dimensions) > .36:
                continue
            corners = obj.bound_box
            low = [min(p[i] for p in corners) for i in range(3)]
            high = [max(p[i] for p in corners) for i in range(3)]
            bounds.append((obj, obj.matrix_world.inverted(), low, high, measurements))
    return bounds


def _inside(bound, point, margin):
    _, transform, low, high, scales = bound
    local = transform @ point
    return all(lo - margin / scale <= p <= hi + margin / scale
               for p, lo, hi, scale in zip(local, low, high, scales))


def _camera_rays(camera, view, depsgraph):
    rotation = camera.matrix_world.to_quaternion()
    inverse = camera.calc_matrix_camera(depsgraph, x=view['width'], y=view['height']).inverted()
    samples = ((0, 0), (-.62,-.55), (.62,-.55), (-.62,.55), (.62,.55))
    return [(rotation @ (inverse @ Vector((x, y, -1, 1))).to_3d()).normalized()
            for x, y in samples]


def _front_clear(scene, depsgraph, origin, rays):
    hits = [scene.ray_cast(depsgraph, origin, direction, distance=.24)[0] for direction in rays]
    return not hits[0] and sum(hits) <= 1


def correct_camera_clearance(bundle, handles):
    """Retain the lens and viewing direction while moving a camera out of a solid.

    Only intrusions confirmed by a mesh exit hit are recovered automatically.
    Every candidate is checked on the inward side, inside the retained room,
    with an evaluated front-ray test. Unresolved collisions go to preflight.
    """
    import bpy

    bpy.context.view_layer.update()
    bounds = _structure_bounds(handles)
    if not bounds:
        return []
    scene = handles['scene']
    depsgraph = bpy.context.evaluated_depsgraph_get()
    room = handles['base']['room']
    width, depth, height = (room[key] for key in ('width','depth','height'))
    low, high = (-width/2, 0, 0), (width/2, depth, height)
    records = []
    for view in bundle['views']:
        camera = handles['cameras'][view['id']]
        original = camera.matrix_world.translation
        colliders = {bound[0].name for bound in bounds if _inside(bound, original, 0)}
        if not colliders:
            continue
        rays = _camera_rays(camera, view, depsgraph)
        exits = []
        for direction in rays:
            hit, point, normal, _, obj, _ = scene.ray_cast(depsgraph, original, direction, distance=.45)
            if hit and obj.name in colliders and direction.dot(normal) > .05:
                exits.append((point-original).length)
        if len(exits) < 2:
            continue
        row = {'view_id':view['id'], 'position_before_m':list(original),
               'structures':sorted(colliders), 'near_mesh_exit_rays':len(exits),
               'status':'unresolved', 'maximum_shift_m':round(_MAX_STEPS*_STEP_M,3)}
        records.append(row)
        forward = rays[0]
        horizontal = Vector((forward.x, forward.y, 0))
        directions = ([horizontal.normalized()] if horizontal.length > .2 else []) + [forward]
        shift = None
        for step in range(1, _MAX_STEPS+1):
            for direction in directions:
                delta = direction * (_STEP_M*step)
                proposed = original + delta
                if (not all(a+_CLEARANCE < v < b-_CLEARANCE for v,a,b in zip(proposed,low,high))
                        or any(_inside(bound,proposed,_CLEARANCE) for bound in bounds)
                        or not _front_clear(scene,depsgraph,proposed,rays)):
                    continue
                shift = delta
                break
            if shift is not None:
                break
        if shift is None:
            continue
        camera.location += shift
        values = view['camera']
        for key in ('position','target'):
            values[key] = list(Vector(values[key])+shift)
        if view is bundle['views'][0]:
            for base in (bundle['shared_scene']['base_scene'],handles['base']):
                base['camera'].update({key:values[key] for key in ('position','target')})
        row.update(status='corrected',position_after_m=list(camera.location),shift_m=round(shift.length,4))
    bpy.context.view_layer.update()
    return records
