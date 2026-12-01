"""Build photo-observed appearance on the shared scene and imported assets."""

import bpy
from mathutils import Vector

import generate_scene as g
from appearance_lighting import add_fixture_faces


def add_strip_housings(ids, handles):
    scene, lighting = handles['scene'], handles['lighting']
    room = handles['base']['room']
    matched = {row['light'] for row in lighting['visible_fixture_faces']}
    rows = []
    new_mounts = {}
    for identifier in dict.fromkeys(ids):
        lamp = scene.objects.get(identifier)
        row = {'light': identifier, 'status': 'unsupported_strip_geometry'}
        rows.append(row)
        if not lamp or lamp.type != 'LIGHT' or lamp.data.type != 'AREA':
            row['status'] = 'missing_area_light'
            continue
        if lamp.get('exterior_illumination_proxy'):
            continue
        if identifier in matched:
            row['status'] = 'existing_fixture'
            continue
        data = lamp.data
        if data.shape != 'RECTANGLE' or data.energy <= 0:
            continue
        x, y, z = lamp.location
        normal = lamp.matrix_world.to_quaternion() @ Vector((0, 0, -1))
        long_edge, short_edge = sorted((data.size, data.size_y), reverse=True)
        gap = room['height'] - z
        if (long_edge < .35 or short_edge < .035 or short_edge > .34
                or long_edge < 2.75 * short_edge or not .015 <= gap <= .5
                or abs(x) >= room['width']/2 or not 0 < y < room['depth'] or normal.z > -.82):
            continue
        thickness = min(.045, .65 * gap)
        housing = g.material('ObservedStripHousing', (.52, .54, .55), .34, .42)
        mount = g.box(None, 'ObservedStripHousing_' + identifier,
                      lamp.location - normal * (thickness/2 + .002),
                      (data.size*1.04, data.size_y*1.12, thickness), housing, .002)
        mount.rotation_euler = lamp.rotation_euler.copy()
        mount['photo_observed_strip_housing'] = identifier
        new_mounts[identifier] = mount
    if new_mounts:
        lighting['visible_fixture_faces'] = add_fixture_faces(scene)
        faces = {row['light']: row for row in lighting['visible_fixture_faces']}
        for row in rows:
            mount = new_mounts.get(row['light'])
            if mount is None:
                continue
            face = faces.get(row['light'])
            if face:
                row.update(status='added', face=face['face'])
            else:
                bpy.data.objects.remove(mount, do_unlink=True)
                row['status'] = 'diffuser_could_not_bind'
    return rows


def apply_metal_floor(spec, room):
    floor = next((item for item in room.children if item.get('surface_id') == 'floor'), None)
    if floor is None:
        return {'status': 'floor_absent'}
    metal = g.material('PhotoObservedMetalFloor', spec['base_color'], spec['roughness'], .72)
    nodes, links = metal.node_tree.nodes, metal.node_tree.links
    shader = next(node for node in nodes if node.type == 'BSDF_PRINCIPLED')
    position = nodes.new('ShaderNodeNewGeometry').outputs['Position']
    bump = nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value = .28
    bump.inputs['Distance'].default_value = .003
    links.new(bump.outputs['Normal'], shader.inputs['Normal'])
    if spec['finish'] == 'tread_plate':
        def math_node(operation, left, right=0):
            node = nodes.new('ShaderNodeMath')
            node.operation = operation
            for index, operand in enumerate((left, right)):
                if isinstance(operand, (float, int)):
                    node.inputs[index].default_value = operand
                else:
                    links.new(operand, node.inputs[index])
            return node.outputs[0]

        pitch = nodes.new('ShaderNodeVectorMath')
        pitch.operation = 'SCALE'
        pitch.inputs['Scale'].default_value = 17
        links.new(position, pitch.inputs[0])
        xy = nodes.new('ShaderNodeSeparateXYZ')
        links.new(pitch.outputs['Vector'], xy.inputs[0])
        x = math_node('SUBTRACT', math_node('FRACT', xy.outputs['X']), .5)
        y = math_node('SUBTRACT', math_node('FRACT', xy.outputs['Y']), .5)
        diagonal = math_node('ABSOLUTE', math_node('ADD', x, y))
        cross = math_node('ABSOLUTE', math_node('SUBTRACT', x, y))
        pattern_a = math_node('ADD', diagonal, math_node('MULTIPLY', cross, 3.1))
        pattern_b = math_node('ADD', cross, math_node('MULTIPLY', diagonal, 3.1))
        checker = nodes.new('ShaderNodeTexChecker')
        checker.inputs['Scale'].default_value = 1
        links.new(pitch.outputs['Vector'], checker.inputs['Vector'])
        parity = checker.outputs['Fac']
        profile = math_node('ADD', math_node('MULTIPLY', parity, pattern_a),
                            math_node('MULTIPLY', math_node('SUBTRACT', 1, parity), pattern_b))
        height = math_node('MAXIMUM', 0, math_node('SUBTRACT', .72, profile))
    else:
        stretch = nodes.new('ShaderNodeVectorMath')
        stretch.operation = 'MULTIPLY'
        stretch.inputs[1].default_value = (15, 135, 1)
        links.new(position, stretch.inputs[0])
        grain = nodes.new('ShaderNodeTexNoise')
        grain.inputs['Scale'].default_value = 1
        grain.inputs['Detail'].default_value = 2
        links.new(stretch.outputs['Vector'], grain.inputs['Vector'])
        height = grain.outputs['Fac']
    links.new(height, bump.inputs['Height'])
    floor.material_slots[0].material = metal
    floor['photo_observed_floor_finish'] = spec['finish']
    return {'status': 'applied', **spec}


def add_glass_lid(root, fixture, scene, depsgraph):
    if not root.get('geometry_source', '').startswith('external_catalog_'):
        return {'status': 'no_native_cabinet'}
    meshes = [obj for obj in root.children_recursive if obj.type == 'MESH']
    if not meshes:
        return {'status': 'native_mesh_absent'}
    materials = {slot.material for obj in meshes for slot in obj.material_slots if slot.material}
    if any(node.type == 'BSDF_PRINCIPLED' and node.inputs['Transmission Weight'].default_value > .35
           for material in materials if material.use_nodes and material.node_tree
           for node in material.node_tree.nodes):
        return {'status': 'native_transmission_present'}
    transform = root.matrix_world
    inverse = transform.inverted_safe()
    corners = [inverse @ obj.matrix_world @ Vector(corner) for obj in meshes for corner in obj.bound_box]
    low = [min(v[i] for v in corners) for i in range(3)]
    high = [max(v[i] for v in corners) for i in range(3)]
    width, depth, height = [hi-lo for lo, hi in zip(low, high)]
    if min(width, depth) < .32 or height < .33:
        return {'status': 'unsupported_cabinet_bounds'}
    x, y = [(low[i]+high[i])/2 for i in range(2)]
    top = high[2]
    direction = transform.to_3x3() @ Vector((0, 0, -1))
    # Check several positions just below the rim. A native opaque lid or any
    # object already occupying the cover height wins over the optional patch.
    for u, v in ((0, 0), (-.19, -.17), (.19, -.17), (-.19, .17), (.19, .17)):
        start = transform @ Vector((x+width*u, y+depth*v, top+.006))
        if scene.ray_cast(depsgraph, start, direction.normalized(), distance=.025*direction.length)[0]:
            return {'status': 'top_surface_already_occupied'}
    glass = g.material('ObservedFreezerLidGlass', (.94, .98, .99), .065)
    shader = next(node for node in glass.node_tree.nodes if node.type == 'BSDF_PRINCIPLED')
    shader.inputs['Transmission Weight'].default_value = .95
    shader.inputs['IOR'].default_value = 1.46
    rail = g.material('ObservedFreezerRail_' + root.name,
                      fixture.get('rail_color', (.42, .46, .48)), .30, .21)
    clear_span = width - .107
    for side in (-1, 1):
        pane = g.box(root, 'ObservedSlidingGlass_' + root.name,
                     (x+side*clear_span*.25, y, top-.007),
                     (clear_span*.495, depth-.106, .006), glass, .0004)
        pane['photo_observed_glass_lid'] = root.name
        g.box(root, 'ObservedFreezerRail_' + root.name,
              (x, y+side*(depth/2-.044), top-.009), (width-.044, .021, .016), rail, .0012)
        g.box(root, 'ObservedFreezerRail_' + root.name,
              (x+side*(width/2-.036), y, top-.009), (.021, depth-.087, .016), rail, .0012)
    return {'status': 'added', 'pane_count': 2}


def apply_photo_appearance(layout, handles, *, use_metal_floor=True):
    detail = layout['retail_details']
    appearance = detail['appearance']
    rows = add_strip_housings(appearance['visible_strip_lights'], handles)
    floor = None
    if use_metal_floor and appearance['metal_floor']:
        floor = apply_metal_floor(appearance['metal_floor'][0], handles['room'])
    chest_ids = {o['id'] for o in layout['objects'] if o['category'] == 'chest_freezer'}
    roots = {root.name: root for root in handles['roots']}
    fixtures = {fixture['object_id']: fixture for fixture in detail['fixtures']}
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    lids = []
    for identifier in dict.fromkeys(appearance['glass_lid_freezers']):
        if identifier in chest_ids and identifier in roots:
            row = add_glass_lid(roots[identifier], fixtures.get(identifier, {}),
                                handles['scene'], depsgraph)
        else:
            row = {'status': 'no_retained_chest_freezer'}
        lids.append({'object_id': identifier, **row})
    return {'strip_lights': rows, 'metal_floor': floor, 'glass_lids': lids}
