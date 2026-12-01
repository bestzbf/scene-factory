"""Shared ceiling and refrigerated-case lighting for photo-reconstructed retail interiors."""

import math

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Quaternion, Vector
import numpy as np


SOFT_SHARE = .32


def _footprint(rotation, size_x, size_y):
    """XY half extents of the actual rotated emitter plane."""
    x_axis = rotation @ Vector((size_x / 2, 0, 0))
    y_axis = rotation @ Vector((0, size_y / 2, 0))
    return tuple(abs(x_axis[i]) + abs(y_axis[i]) for i in range(2))


def _crosses_wall(position, extents, room, architecture):
    width, depth = room['width'], room['depth']
    violations = {
        'left': -width / 2 - (position.x - extents[0]),
        'right': position.x + extents[0] - width / 2,
        'back': position.y + extents[1] - depth,
    }
    if architecture['front_wall']:
        violations['front'] = extents[1] - position.y
    omitted = set(architecture['omit_surfaces'])
    return any(gap > .02 for surface, gap in violations.items() if surface not in omitted)


def _add_diffuse_component(scene, lamp, rotation, room):
    """Approximate nearby diffuse spread using part of the same lamp budget."""
    data = lamp.data
    larger = min(.80, room['height'] * .27)
    size_x, size_y = ((data.size, larger) if data.size > data.size_y else (larger, data.size_y))
    hx, hy = _footprint(rotation, size_x, size_y)
    # Keep the larger source clear of walls. A panel that almost touches a
    # wall concentrates energy on the upper wall instead of softening it.
    x_limit = room['width'] / 2 - hx - .15
    y_min, y_max = hy + .15, room['depth'] - hy - .15
    if min(size_x / data.size, size_y / data.size_y) < 1 or x_limit <= 0 or y_min >= y_max:
        return None
    position = lamp.location.copy()
    position.x = max(-x_limit, min(x_limit, position.x))
    position.y = max(y_min, min(y_max, position.y))
    if (position - lamp.location).length > .40:
        return None
    position.z -= .035

    soft = bpy.data.lights.new(lamp.name + '_Diffuse', 'AREA')
    soft.shape, soft.size, soft.size_y = 'RECTANGLE', size_x, size_y
    soft.color = data.color
    soft.spread = math.radians(150)
    soft.specular_factor = 0
    soft.transmission_factor = 0
    soft.volume_factor = 0
    obj = bpy.data.objects.new(soft.name, soft)
    scene.collection.objects.link(obj)
    obj.location, obj.rotation_euler = position, rotation.to_euler()
    obj['retail_diffuse_component'] = True
    obj['lighting_source'] = 'shared_ceiling_strip_diffuse_spread'
    watts = float(data.energy)
    data.energy = watts * (1 - SOFT_SHARE)
    soft.energy = watts * SOFT_SHARE
    # Keep the components together when the shared meter or a Blender user
    # changes the editable fixture power. The fitter discovers the driver and
    # does not assign an independent multiplier to the secondary emitter.
    driver = soft.driver_add('energy').driver
    driver.type = 'SCRIPTED'
    variable = driver.variables.new()
    variable.name = 'watts'
    variable.type = 'SINGLE_PROP'
    variable.targets[0].id_type = 'LIGHT'
    variable.targets[0].id = data
    variable.targets[0].data_path = 'energy'
    driver.expression = 'watts * ' + repr(SOFT_SHARE / (1 - SOFT_SHARE))
    obj.visible_transmission = False
    return {'object': obj.name, 'initial_watts': watts * SOFT_SHARE,
            'size_m': [size_x, size_y], 'position_m': list(position)}


def prepare_ceiling_lights(scene, room, architecture, fixture_faces):
    """Correct unsupported in-plane rotations and soften broad strip shadows.

    The source position and aim stay fixed. Real backing wins over the wall
    heuristic. Only downward, near-ceiling rectangular strip sources qualify.
    """
    matched = {row['light'] for row in fixture_faces}
    records = []
    for lamp in list(scene.objects):
        if (lamp.type != 'LIGHT' or lamp.hide_render or lamp.get('exterior_illumination_proxy')
                or lamp.get('lighting_source') != 'photo_interpretation_unmeasured'):
            continue
        data = lamp.data
        if data.type != 'AREA' or data.shape != 'RECTANGLE' or data.energy <= 0:
            continue
        major, minor = sorted((data.size, data.size_y), reverse=True)
        if minor <= 0 or not (.35 <= major and .025 <= minor <= .30 and major >= 3 * minor):
            continue
        position = lamp.location
        rotation = lamp.matrix_world.to_quaternion()
        down = rotation @ Vector((0, 0, -1))
        if not (.015 <= room['height'] - position.z <= .52 and down.z <= -.87):
            continue
        original = float(data.energy)
        extents = _footprint(rotation, data.size, data.size_y)
        crossing = _crosses_wall(position, extents, room, architecture)
        rotation_change = 0
        if crossing and lamp.name not in matched:
            sideways = rotation @ Quaternion((0, 0, 1), math.pi / 2)
            alternate = _footprint(sideways, data.size, data.size_y)
            if not _crosses_wall(position, alternate, room, architecture):
                rotation = sideways
                lamp.rotation_euler = rotation.to_euler()
                crossing = False
                rotation_change = 90
        soft = None if crossing else _add_diffuse_component(scene, lamp, rotation, room)
        records.append({'light': lamp.name, 'rotation_about_aim_degrees': rotation_change,
                        'wall_intersection_remaining': crossing, 'estimated_total_watts': original,
                        'direct_initial_watts': float(data.energy), 'diffuse': soft})
    bpy.context.view_layer.update()
    return records


def _case_frame(root):
    origin = root.matrix_world.translation
    rotation = root.matrix_world.to_quaternion()
    inverse = rotation.inverted()
    corners = [inverse @ (mesh.matrix_world @ Vector(corner) - origin)
               for mesh in root.children_recursive if mesh.type == 'MESH' and not mesh.hide_render
               for corner in mesh.bound_box]
    if not corners:
        return None
    low = Vector([min(point[i] for point in corners) for i in range(3)])
    high = Vector([max(point[i] for point in corners) for i in range(3)])
    width, depth, height = high - low
    if not (.4 <= width <= 3.5 and .28 <= depth <= 1.45 and 1.15 <= height <= 2.8):
        return None
    return origin, rotation, low, high


def _case_projection(scene, camera, frame):
    origin, rotation, low, high = frame
    local_camera = rotation.inverted() @ (camera.matrix_world.translation - origin)
    centre = (low + high) / 2
    centre.y = low.y
    direction = local_camera - centre
    if direction.length < .02 or direction.normalized().y >= -.15:
        return None
    width, _, height = high - low
    left, right = low.x + .05*width, high.x - .05*width
    bottom, top = low.z + .19*height, high.z - .095*height
    corners = ((left, low.y, bottom), (right, low.y, bottom),
               (right, low.y, top), (left, low.y, top))
    return [world_to_camera_view(scene, camera, origin + rotation @ Vector(point)) for point in corners]


def measure_case_strip(rgb, projected):
    """Find a narrow bright line running along a projected cabinet front.

    RGB is encoded display RGB with the bottom row first. Meter parallel
    lines in the projected plane so a camera roll or a steep camera pose does
    not turn the search into a generic screen-vertical bright-pixel detector.
    """
    corners = np.asarray(projected, dtype=float)
    height, width = rgb.shape[:2]
    span = (corners[[1, 2], :2] - corners[[0, 3], :2]) * [width, height]
    if corners[:, 2].min() <= .02 or np.linalg.norm(span, axis=1).mean() < 24:
        return None
    u = np.linspace(-.11, 1.11, 97)[None, :, None]
    v = np.linspace(.035, .965, 72)[:, None, None]
    # Undo the perspective division before interpolating, then divide once.
    homogeneous = corners.copy()
    homogeneous[:, :2] *= homogeneous[:, 2, None]
    bottom = homogeneous[0]*(1-u) + homogeneous[1]*u
    top = homogeneous[3]*(1-u) + homogeneous[2]*u
    screen = bottom*(1-v) + top*v
    x, y = np.moveaxis(screen[:, :, :2] / screen[:, :, 2, None], 2, 0)
    visible = (x >= 0) & (x < 1) & (y >= 0) & (y < 1)
    pixels = rgb[np.clip((y*height).astype(int), 0, height-1),
                 np.clip((x*width).astype(int), 0, width-1)]
    gray = pixels @ [.2126, .7152, .0722]
    bright = (gray > .83) & (pixels.min(axis=2) > .69) & (np.ptp(pixels, axis=2) < .23)
    best = None
    for column in range(10, 87):
        valid = visible[:, column] & visible[:, column-10] & visible[:, column+10]
        count = int(valid.sum())
        if count < 26:
            continue
        left = np.median(gray[:, column-10:column-3], axis=1)
        right = np.median(gray[:, column+4:column+11], axis=1)
        local = gray[:, column]
        hits = int((valid & bright[:, column] & (local - np.maximum(left, right) > .05)
                    & (local - np.minimum(left, right) > .10)).sum())
        support = hits / count
        if best is None or support > best['support']:
            best = {'support': support, 'rows': hits, 'visible_rows': count}
    return best


def _case_has_light(root, frame, lamps):
    if any(slot.material and slot.material.name.startswith('PhotoCoolerCoolStrip')
           for mesh in root.children_recursive for slot in mesh.material_slots):
        return True
    origin, rotation, low, high = frame
    inverse = rotation.inverted()
    for lamp in lamps:
        local = inverse @ (lamp.matrix_world.translation - origin)
        if (low.x - .06 <= local.x <= high.x + .06 and low.y - .05 <= local.y <= high.y
                and low.z + .18 <= local.z <= high.z):
            return True
    return False


def _add_case_diffusers(root, frame):
    from generate_scene import box, material

    origin, rotation, low, high = frame
    width, depth, height = high - low
    inset = min(.09, max(.047, width * .085))
    opal = material('ObservedCaseLightDiffuser', (.89, .95, 1), .42, emission=30)
    names = []
    for side, x in (('L', low.x + inset), ('R', high.x - inset)):
        local = Vector((x, low.y + min(.082, depth*.14), low.z + height*.53))
        diffuser = box(None, f'CaseLight_{root.name}_{side}', origin + rotation @ local,
                       (.014, .012, height*.70), opal, .001)
        diffuser.rotation_euler = rotation.to_euler()
        diffuser['photo_referenced_case_emitter'] = root.name
        # Keep metres independent of the catalog import scale and parent
        # afterwards so the diffuser follows the editable cabinet.
        bpy.context.view_layer.update()
        transform = diffuser.matrix_world.copy()
        diffuser.parent = root
        diffuser.matrix_world = transform
        names.append(diffuser.name)
    return names


def add_case_lighting(layout, handles, views, sources, set_view):
    """Add shared physical LED diffusers when two original views corroborate them."""
    from calibrate_reference import read_display_rgb

    scene = handles['scene']
    categories = {'glass_door_refrigerator', 'glass_display_refrigerator'}
    identifiers = {row['id'] for row in layout['objects'] if row['category'] in categories}
    cases, records = {}, []
    lamps = [obj for obj in scene.objects if obj.type == 'LIGHT' and obj.data.energy > 0
             and obj.get('lighting_source') == 'photo_interpretation_unmeasured'
             and not obj.get('exterior_illumination_proxy')]
    for root in handles['roots']:
        if root.name not in identifiers:
            continue
        frame = _case_frame(root)
        row = {'object_id': root.name, 'status': 'unsupported_case_geometry'}
        records.append(row)
        if frame is None:
            continue
        if _case_has_light(root, frame, lamps):
            row['status'] = 'existing_case_light'
            continue
        row.update(status='insufficient_photo_evidence', views={})
        cases[root] = (frame, row)
    if not cases:
        return records

    original = scene.camera, scene.render.resolution_x, scene.render.resolution_y
    try:
        for view in views:
            identifier = view['id']
            camera = handles['cameras'][identifier]
            set_view(scene, camera, view, 480)
            projections = {root: _case_projection(scene, camera, frame)
                           for root, (frame, _) in cases.items()}
            if all(value is None for value in projections.values()):
                continue
            rgb = read_display_rgb(sources[identifier])
            for root, projected in projections.items():
                if projected is not None:
                    evidence = measure_case_strip(rgb, projected)
                    if evidence:
                        cases[root][1]['views'][identifier] = evidence
    finally:
        scene.camera, scene.render.resolution_x, scene.render.resolution_y = original
    for root, (frame, row) in cases.items():
        supported = [view for view, value in row['views'].items()
                     if value['support'] >= .20 and value['rows'] >= 12]
        strong = [view for view in supported if row['views'][view]['support'] >= .60
                  and row['views'][view]['rows'] >= 30]
        if len(supported) >= 2 and strong:
            row.update(status='added', corroborating_views=supported, strong_views=strong,
                       emitters=_add_case_diffusers(root, frame),
                       transport='emissive_diffuser_mesh')
    return records
